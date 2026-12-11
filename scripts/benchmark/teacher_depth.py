"""启动真实 VBAS 隔离实例，执行教师增强的端到端验收矩阵。"""

import argparse
import asyncio
import base64
from collections import Counter
from contextlib import asynccontextmanager
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import httpx

from .config import private_config
from .load import percentile

ROOT = Path(__file__).resolve().parents[2]
OLD_ROUTE = "/ImageDetect/teacher/v1.0.0"
ROUTE = "/ImageDetect/teacher/v1.0.1"
MATRIX_INSTANCES = (1, 2, 4, 8)
MATRIX_CONCURRENCY = (4, 8, 16, 32, 64)
SEGMENTATION = "TeacherSegmentationResult"
DEPTH = "TeacherDepthResult"
SMOKE_IMAGE = "image1/00000001-ddna.jpg"
HEADERS = {"Content-Type": "application/json"}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def nvidia_query(query, fields):
    value = subprocess.check_output(
        ["nvidia-smi", f"--query-{query}={','.join(fields)}", "--format=csv,noheader,nounits"],
        text=True, timeout=6,
    )
    return [dict(zip(fields, (cell.strip() for cell in row))) for row in csv.reader(value.splitlines()) if row]


def process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"ppid": int(fields[1]), "pgid": int(fields[2]), "start_ticks": int(fields[19])}
    except (FileNotFoundError, ProcessLookupError):
        return {}


def gpu_snapshot():
    processes = nvidia_query("compute-apps", ("gpu_uuid", "pid", "process_name", "used_gpu_memory"))
    for process in processes:
        process["pid"] = int(process["pid"])
        process.update(process_identity(process["pid"]))
    return {
        "unix_time": time.time(),
        "devices": nvidia_query("gpu", ("uuid", "index", "name", "driver_version", "memory.used", "memory.total")),
        "processes": processes,
    }


def request_body(images, enhanced=None):
    rows = [{"ImageId": image_id, "StoragePath": base64.b64encode(raw).decode("ascii")} for image_id, raw in images]
    payload = {"ImageList": rows}
    if enhanced is not None:
        payload["ReturnTeacherDepth"] = enhanced
    return json.dumps(payload, separators=(",", ":")).encode()


def discover_payloads(directory, output, *, limit=None):
    paths = sorted(p for p in directory.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg"})
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"No JPEGs in {directory}")
    inputs = []
    payloads = []
    for path in paths:
        name = path.relative_to(directory).as_posix()
        raw = path.read_bytes()
        inputs.append({"image_id": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        plain = request_body([(name, raw)])
        payloads.append((name, plain[:-1] + b',"ReturnTeacherDepth":true}', plain))
    dump(output / "inputs.json", inputs)
    return payloads


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@dataclass
class Server:
    instance: str
    port: int
    gpu: str
    child_gpu: str | None
    process: subprocess.Popen
    identity: dict

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"


def find_gpu_roles(server, snapshot):
    # 按进程号或父进程号及显卡 UUID 核对本实例的检测进程与增强进程。
    expected = (
        (f"vbas-api-{server.instance}", server.gpu, "pid"),
        (f"vbas-teacher-depth-{server.instance}", server.child_gpu, "ppid"),
    )
    processes = snapshot["processes"]
    return [
        row for name, gpu, parent_key in expected if gpu is not None
        for row in processes if row.get(parent_key) == server.process.pid and row["gpu_uuid"] == gpu
        and row["process_name"] == name
    ]


def launch_server(args, directory, index, count, enabled, child_override):
    port = free_port()
    instance = f"td-{port}"
    gpu = args.gpus[index % len(args.gpus)]
    config = directory / f"{instance}.toml"
    private_config(
        args.config, config,
        root=dict(INSTANCE_COUNT=count, WORKERS_PER_INSTANCE=1,
                  Device="cuda:0", InferenceHalf=True, InferenceBackend="tensorrt",
                  EngineRoot=str(args.engine_root), SAVE_RESULT_IMAGE=0),
        VBAS=dict(InstanceId=instance, BaseUrl=f"http://127.0.0.1:{port}", Port=port,
                  VisionOrchestratorBaseUrl="", MaxConcurrentBatches=1, MaxQueueSize=args.queue_size,
                  VbasExposeLegacySyncTasks=False),
        ModelProtection=dict(Enabled=False),
        TeacherDepth=dict(Enabled=enabled, Device=child_override or "",
                          Manifest=str(args.manifest if enabled else directory / "absent.json")),
    )
    environment = {**os.environ, "CONFIG_PATH": str(config), "CUDA_VISIBLE_DEVICES": gpu,
                   "VBAS_PROCESS_INSTANCE_LABEL": instance, "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "OPENCV_FOR_THREADS_NUM": "1"}
    command = [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port",
               str(port), "--workers", "1", "--no-access-log"]
    with (directory / f"{instance}.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    return Server(instance, port, gpu, (child_override or gpu) if enabled else None,
                  process, process_identity(process.pid))


async def await_server(client, server, sample):
    until = time.monotonic() + 90
    while server.process.poll() is None and time.monotonic() < until:
        try:
            response = await client.get(server.url + "/AE/Health", timeout=1)
            if response.status_code == 200 and response.json()["instance_id"] == server.instance:
                break
        except httpx.TransportError:
            pass
        await asyncio.sleep(0.25)
    else:
        raise RuntimeError(f"{server.instance} failed HTTP startup, see its log")
    await warmup(client, server, sample, seconds=30 if server.child_gpu else 5)


async def warmup(client, server, sample, seconds=8):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        response = await client.post(server.url + ROUTE, content=sample, headers=HEADERS)
        outcome = response.json()
        data = outcome.get("DataList", [])
        if response.status_code == 200 and len(data) == 1:
            result = data[0]
            if result["StatusObject"]["StatusCode"] == 0 and (
                not server.child_gpu or all(result[key]["Status"] == "ok" for key in (SEGMENTATION, DEPTH))
            ):
                return
        await asyncio.sleep(0.25)
    reasons = [{key: item.get(key, {}).get("Reason") for key in (SEGMENTATION, DEPTH)} for item in data]
    raise RuntimeError(f"{server.instance} warmup failed with HTTP {response.status_code} {reasons}")


def stop_servers(servers, before):
    for server in servers:
        if server.process.poll() is None:
            server.process.terminate()
    escalated = []
    for server in servers:
        try:
            server.process.wait(timeout=12)
        except subprocess.TimeoutExpired:
            escalated.append(server.instance)
            os.killpg(server.process.pid, signal.SIGKILL)
            server.process.wait(timeout=8)

    groups = {server.process.pid for server in servers}
    after = gpu_snapshot()
    leftovers = [row for row in after["processes"] if row.get("pgid") in groups]
    for group in {row["pgid"] for row in leftovers}:
        # 只清理本轮验收创建的进程组。
        os.killpg(group, signal.SIGKILL)
        escalated.append(f"gpu-group-{group}")
    before_used = {row["uuid"]: int(row["memory.used"]) for row in before["devices"]}
    assigned = {gpu for server in servers for gpu in (server.gpu, server.child_gpu) if gpu}
    for _ in range(8):
        after = gpu_snapshot()
        leftovers = [row for row in after["processes"] if row["pid"] in groups or row.get("pgid") in groups]
        increased = [row for row in after["devices"] if row["uuid"] in assigned
                     and int(row["memory.used"]) > before_used[row["uuid"]] + 16]
        if not leftovers and not increased:
            break
        time.sleep(0.5)
    listening = []
    for server in servers:
        with socket.socket() as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", server.port)) == 0:
                listening.append(server.port)
    return {"pass": not (leftovers or increased or listening or escalated),
            "after": after, "gpu_leftovers": leftovers, "devices_above_baseline": increased,
            "listening_ports": listening, "escalated": escalated,
            "servers": [{"instance": server.instance, "pid": server.process.pid,
                         "exit_code": server.process.returncode, "port": server.port, **server.identity}
                        for server in servers]}


@asynccontextmanager
async def deployment(args, client, directory, count, sample, *, enabled=True, child_override=None):
    directory.mkdir(parents=True)
    before = await asyncio.to_thread(gpu_snapshot)
    dump(directory / "before.json", before)
    servers = []
    try:
        for index in range(count):
            servers.append(launch_server(args, directory, index, count, enabled, child_override))
            # 各实例错峰初始化 CUDA，避免冷启动显存峰值叠加。
            await await_server(client, servers[-1], sample)
        running = await asyncio.to_thread(gpu_snapshot)
        dump(directory / "ready.json", running)
        for server in servers:
            expected = 2 if enabled else 1
            roles = find_gpu_roles(server, running)
            if len(roles) != expected:
                raise RuntimeError(f"{server.instance}: wanted {expected} NVIDIA role names, got {roles}")
            if not enabled and any(row.get("ppid") == server.process.pid for row in running["processes"]):
                raise RuntimeError(f"{server.instance}: unexpected GPU child while disabled")
        yield servers
    finally:
        cleanup = await asyncio.to_thread(stop_servers, servers, before)
        dump(directory / "cleanup.json", cleanup)
        if not cleanup["pass"]:
            raise RuntimeError(f"Cleanup failed, see {directory / 'cleanup.json'}")


def metrics(records, elapsed, concurrency, active_peak):
    base_success = [r for r in records if r["base_success"]]
    depth_success = [r for r in base_success if r.get("depth") == "ok"]
    both_success = [r for r in depth_success if r.get("segmentation") == "ok"]

    def latencies(rows):
        values = [record["latency_ms"] for record in rows]
        return {name: percentile(values, q) for name, q in (("p50", .5), ("p95", .95), ("p99", .99))}

    return {
        "requests": len(records), "elapsed_s": elapsed, "concurrency": concurrency, "inflight_peak": active_peak,
        "http": Counter(str(r["http"]) for r in records), "instances": Counter(r["instance"] for r in records),
        "base_success": len(base_success), "depth_success": len(depth_success), "both_success": len(both_success),
        "throughput": {"all": len(records) / elapsed, "base": len(base_success) / elapsed,
                       "depth": len(depth_success) / elapsed, "both": len(both_success) / elapsed},
        "latency_ms": {"all": latencies(records), "base": latencies(base_success), "both": latencies(both_success)},
        "segmentation": Counter(f"{r['segmentation']}/{r.get('segmentation_reason')}" for r in records if "segmentation" in r),
        "depth": Counter(f"{r['depth']}/{r.get('depth_reason')}" for r in records if "depth" in r),
        "response_bytes": sum(r.get("response_bytes", 0) for r in records),
        "unexpected_errors": sum(r.get("unexpected", False) for r in records),
    }


def response_record(response, expected_enhanced):
    data = response.json().get("DataList", [])
    http = response.status_code
    base_success = (http == 200 and len(data) == 1 and data[0]["StatusObject"]["StatusCode"] == 0)
    record = {"http": http, "base_success": base_success, "response_bytes": len(response.content),
              "unexpected": not base_success and http not in {429, 503}}
    if base_success:
        for key, label in ((SEGMENTATION, "segmentation"), (DEPTH, "depth")):
            result = data[0].get(key)
            if (result is not None) != expected_enhanced:
                record["unexpected"] = True
            if result is not None:
                record[label], record[f"{label}_reason"] = result["Status"], result["Reason"]
    return record


async def measure(client, directory, servers, payloads, concurrency, mode="enabled"):
    directory.mkdir()
    sequence, inflight, peak = 0, 0, 0
    records = []
    start = asyncio.Event()

    async def sender(out):
        nonlocal sequence, inflight, peak
        await start.wait()
        while sequence < len(payloads):
            number = sequence
            sequence += 1
            # 全局序号轮转实例，保证并发数小于实例数时仍覆盖每个实例。
            server = servers[number % len(servers)]
            name, enhanced, plain = payloads[number]
            use_enhancement = mode == "enabled" or (mode == "mixed" and number % 2 == 0)
            beginning = time.perf_counter()
            inflight += 1
            peak = max(peak, inflight)
            try:
                response = await client.post(server.url + (OLD_ROUTE if mode == "v1.0.0" else ROUTE),
                                             content=enhanced if use_enhancement else plain, headers=HEADERS)
                record = response_record(response, use_enhancement)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                record = {"http": None, "base_success": False, "unexpected": True, "error": repr(exc)}
            finally:
                inflight -= 1
            record.update(sequence=number, image_id=name, instance=server.instance,
                          latency_ms=(time.perf_counter() - beginning) * 1000)
            records.append(record)
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def sample_gpu():
        with (directory / "gpu.jsonl").open("w") as out:
            while True:
                began = time.monotonic()
                snapshot = await asyncio.to_thread(gpu_snapshot)
                out.write(json.dumps(snapshot) + "\n")
                out.flush()
                if finished.is_set():
                    return
                try:
                    await asyncio.wait_for(finished.wait(), timeout=max(0.01, 1 - (time.monotonic() - began)))
                except TimeoutError:
                    pass

    finished = asyncio.Event()
    sampler = asyncio.create_task(sample_gpu())
    with (directory / "requests.jsonl").open("w") as out:
        clients = [asyncio.create_task(sender(out)) for _ in range(concurrency)]
        beginning = time.perf_counter()
        start.set()
        try:
            await asyncio.gather(*clients)
        finally:
            elapsed = time.perf_counter() - beginning
            finished.set()
            await sampler
    summary = metrics(records, elapsed, concurrency, peak)
    summary["status"] = ("measured" if len(records) == len(payloads) and peak == concurrency
                         and len(summary["instances"]) == len(servers) and not summary["unexpected_errors"]
                         else "failed")
    dump(directory / "summary.json", summary)
    return summary


async def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    initial = await asyncio.to_thread(gpu_snapshot)
    compute_gpus = {row["gpu_uuid"] for row in initial["processes"]}
    args.gpus = args.gpu or [row["uuid"] for row in initial["devices"]
                             if "RTX 4090" in row["name"] and row["uuid"] not in compute_gpus]
    if not args.gpus:
        raise RuntimeError("No idle RTX 4090 found")
    dump(output / "environment.json", {
        "initial": initial, "selected_gpus": args.gpus, "python": sys.executable,
        "command": sys.argv, "cwd": str(ROOT), "queue_size": args.queue_size,
        "max_concurrent_batches": 1, "http_timeout_s": 10, "workers_per_instance": 1,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "files": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).splitlines(),
        "manifests": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (args.manifest, args.engine_root / "manifest.json")},
        "net_namespace": os.readlink("/proc/self/ns/net"),
    })
    sample = request_body([(SMOKE_IMAGE, (args.images / SMOKE_IMAGE).read_bytes())], True)
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=128)
    errors = []
    report = {}
    async with httpx.AsyncClient(timeout=10, limits=limits, trust_env=False) as client:
        if args.phase in ("all", "smoke"):
            from .teacher_depth_smoke import check_http
            try:
                report["smoke"] = await check_http(args, client, output, sample)
            except (AssertionError, RuntimeError, OSError, httpx.HTTPError) as exc:
                errors.append(f"Smoke: {exc!r}")
        if args.phase in ("all", "matrix"):
            payloads = discover_payloads(args.images, output, limit=args.limit)
            report["matrix"] = results = {}
            for count in args.instances:
                directory = output / f"i{count}"
                try:
                    async with deployment(args, client, directory, count, sample) as servers:
                        for concurrency in args.concurrency:
                            await asyncio.gather(*(warmup(client, server, sample) for server in servers))
                            key = f"i{count}/c{concurrency}"
                            results[key] = await measure(client, directory / f"c{concurrency}", servers, payloads, concurrency)
                            print(f"{key}: {results[key]['status']} ({results[key]['requests']} requests)", flush=True)
                            dump(output / "summary.json", report)
                        if count == 1 and 4 in args.concurrency:
                            for mode in ("v1.0.0", "off", "mixed"):
                                await warmup(client, servers[0], sample)
                                report[mode] = await measure(client, directory / mode, servers, payloads, 4, mode)
                except (RuntimeError, OSError, httpx.HTTPError) as exc:
                    errors.append(f"INSTANCE_COUNT={count}: {exc!r}")
                    for concurrency in args.concurrency:
                        results.setdefault(f"i{count}/c{concurrency}", {"status": "blocked", "error": str(exc)})
    report["errors"] = errors
    report["final"] = await asyncio.to_thread(gpu_snapshot)
    dump(output / "summary.json", report)
    return 1 if errors or any(row["status"] != "measured" for row in report.get("matrix", {}).values()) else 0


async def run_with_shutdown(args):
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        return await run(args)
    except asyncio.CancelledError:
        return 143
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--images", type=Path, default=ROOT / "tests/teacher_test_img")
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml.example")
    parser.add_argument("--engine-root", type=Path, default=ROOT / "model")
    parser.add_argument("--manifest", type=Path, default=ROOT / "model/teacher-depth.manifest.json")
    parser.add_argument("--gpu", action="append", help="Limit to these GPU UUIDs. By default select idle RTX 4090s.")
    parser.add_argument("--phase", choices=("all", "smoke", "matrix"), default="all")
    parser.add_argument("--instances", type=int, nargs="+", choices=MATRIX_INSTANCES, default=MATRIX_INSTANCES)
    parser.add_argument("--concurrency", type=int, nargs="+", choices=MATRIX_CONCURRENCY, default=MATRIX_CONCURRENCY)
    parser.add_argument("--queue-size", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Limit pictures for a diagnostic run.")
    args = parser.parse_args()
    for key in ("images", "config", "engine_root", "manifest"):
        setattr(args, key, getattr(args, key).resolve())
    if args.queue_size < 0 or (args.limit is not None and args.limit < max(args.concurrency)):
        parser.error("queue-size may not be negative and limit must cover peak concurrency")
    sys.exit(asyncio.run(run_with_shutdown(args)))


if __name__ == "__main__":
    main()
