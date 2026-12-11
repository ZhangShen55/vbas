import asyncio
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from services import teacher_depth_supervisor as supervision
from services.teacher_depth_ipc import ProtocolError, read_message


_PROJECT = Path(__file__).resolve().parents[2]
_BOX = {"X": 0, "Y": 0, "Width": 2, "Height": 2}
# 通过真实子进程与套接字验证协议，用模型替身注入特定故障。
_FIXTURE = r"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import socket
import sys
import time
import numpy
from services.teacher_depth_ipc import PROTOCOL_VERSION, read_message, write_message
from services.teacher_depth_worker import _Worker, _watch_parent

class Error(Exception):
    def __init__(self, status, reason):
        self.status = status
        self.reason = reason

class Models:
    pipeline_version = "test-v1"
    stages = {role: {"status": "ready", "reason": None} for role in ("segmentation", "depth", "focal")}

    def segment(self, image, box):
        case = image[0, 0, 0]
        if case == 4:
            raise Error("needs_review", "insufficient_person_mask")
        return box, case

    def encode_mask(self, mask, budget):
        box, case = mask
        if case == 2:
            raise Error("unavailable", "mask_encoding_failed")
        return {"Status": "ok", "Reason": None, "MaskBox": box}, b"YQ=="

    def depth(self, image, mask, focal):
        case = image[0, 0, 0]
        if case == 3:
            os._exit(9)
        if case == 5:
            time.sleep(1.0)
        return {
            "Status": "ok", "Reason": None, "DepthZM": 1.25,
            "SamplePoint": {"X": 0, "Y": 0}, "SamplePixelCount": 1,
            "FocalSource": "estimated", "PipelineVersion": self.pipeline_version,
        }

async def run():
    mode = sys.argv[3]
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        sock.setblocking(False)
        reader, writer = await asyncio.open_connection(sock=sock)
        if mode == "invalid":
            write_message(writer, {"kind": "ready", "error": "enhancement_config_invalid"})
            await writer.drain()
            return
        models = Models()
        write_message(writer, {
            "kind": "ready", "protocol_version": PROTOCOL_VERSION,
            "pipeline_version": models.pipeline_version, "stages": models.stages,
        })
        await writer.drain()
        if mode == "bad-version":
            metadata, _ = await read_message(reader)
            association = {key: metadata[key] for key in ("request_id", "frame_index", "pipeline_version")}
            write_message(writer, {"kind": "accepted", **association})
            mask = {"Status": "ok", "Reason": None, "MaskBox": metadata["box"]}
            write_message(writer, {"kind": "segmentation", "result": mask, **association}, b"YQ==")
            write_message(writer, {"kind": "depth", **association, "pipeline_version": "wrong"})
            await writer.drain()
            return
        with ThreadPoolExecutor(max_workers=1) as executor:
            await _Worker(models, executor, writer, Error).serve(reader)

_watch_parent(int(sys.argv[2]))
asyncio.run(run())
"""


class _Supervisor(supervision.TeacherDepthSupervisor):
    def __init__(self, *, enabled=True, mode="normal"):
        config = SimpleNamespace(enabled=enabled, error=None, instance_id="testing")
        super().__init__(config, _PROJECT / "config.toml")
        self.mode = mode
        self.processes = []

    def _launch(self, child_socket):
        process = subprocess.Popen(
            [sys.executable, "-c", _FIXTURE, str(child_socket.fileno()), str(os.getpid()), self.mode],
            pass_fds=(child_socket.fileno(),),
            cwd=_PROJECT,
        )
        self.processes.append(process)
        return process

    async def request(self, case, *, request_id=None, timeout=1.4):
        return await self.infer(
            request_id=request_id or f"case-{case}", frame_index=0,
            image=np.full((2, 2, 3), case, dtype=np.uint8),
            box=_BOX, focal_px=None, deadline=time.monotonic() + timeout,
            mask_base64_budget_bytes=128,
        )


async def _wait_until(fn):
    async def check():
        while not fn():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(check(), 5)


def test_disabled_does_not_spawn():
    async def run():
        supervisor = _Supervisor(enabled=False)
        supervisor.start()
        assert supervisor.reason == "enhancement_disabled"
        assert not supervisor.processes
        assert (await supervisor.request(1))[0]["Reason"] == "enhancement_disabled"
        await supervisor.stop()

    asyncio.run(run())


def test_invalid_configuration_is_reported_and_child_reaped():
    async def run():
        supervisor = _Supervisor(mode="invalid")
        supervisor.start()
        try:
            await _wait_until(lambda: supervisor.reason == "enhancement_config_invalid")
        finally:
            await supervisor.stop()
        assert len(supervisor.processes) == 1
        assert supervisor.processes[0].poll() is not None

    asyncio.run(run())


def test_real_socket_exchange_and_independent_results():
    async def run():
        supervisor = _Supervisor()
        supervisor.start()
        try:
            await _wait_until(lambda: supervisor.reason is None)
            segmentation, depth = await supervisor.request(1)
            assert segmentation["MaskPngBase64"] == "YQ=="
            assert depth["DepthZM"] == 1.25
            segmentation, depth = await supervisor.request(2)
            assert segmentation["Reason"] == "mask_encoding_failed"
            assert depth["Status"] == "ok"
            segmentation, depth = await supervisor.request(4)
            assert segmentation["Reason"] == depth["Reason"] == "insufficient_person_mask"
            assert segmentation["Status"] == depth["Status"] == "needs_review"
        finally:
            await supervisor.stop()
        assert len(supervisor.processes) == 1
        assert supervisor.processes[0].poll() is not None

    asyncio.run(run())


def test_protocol_mismatch_preserves_valid_mask():
    async def run():
        supervisor = _Supervisor(mode="bad-version")
        supervisor.start()
        try:
            await _wait_until(lambda: supervisor.reason is None)
            segmentation, depth = await supervisor.request(1)
            assert segmentation["Status"] == "ok"
            assert depth["Reason"] == "enhancement_protocol_error"
        finally:
            await supervisor.stop()

    asyncio.run(run())


def test_worker_exit_after_mask_recovers():
    async def run():
        supervisor = _Supervisor()
        supervisor.start()
        try:
            await _wait_until(lambda: supervisor.reason is None)
            old = supervisor.processes[0]
            segmentation, depth = await supervisor.request(3)
            assert segmentation["Status"] == "ok"
            assert depth["Reason"] == "enhancement_worker_unavailable"
            await _wait_until(lambda: supervisor.reason is None and len(supervisor.processes) == 2)
            assert old.poll() == 9
            assert (await supervisor.request(1))[1]["Status"] == "ok"
        finally:
            await supervisor.stop()

    asyncio.run(run())


def test_cancel_queued_frame_retains_active_gpu_slot_until_hard_stop(monkeypatch):
    monkeypatch.setattr(supervision, "HARD_TIMEOUT", 0.4)

    async def run():
        supervisor = _Supervisor()
        supervisor.start()
        try:
            await _wait_until(lambda: supervisor.reason is None)
            slow = asyncio.create_task(supervisor.request(5, timeout=0.13))
            await _wait_until(lambda: supervisor._frames.get(("case-5", 0)) is not None
                              and supervisor._frames[("case-5", 0)].segmentation is not None)
            cancelled = asyncio.create_task(supervisor.request(1, request_id="cancel"))
            await _wait_until(lambda: ("cancel", 0) in supervisor._frames)
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled
            await _wait_until(lambda: ("cancel", 0) not in supervisor._frames)
            segmentation, depth = await slow
            assert segmentation["Status"] == "ok"
            assert depth["Reason"] == "enhancement_timeout"
            assert ("case-5", 0) in supervisor._frames
            assert (await supervisor.request(1))[0]["Reason"] == "enhancement_queue_timeout"
            await _wait_until(lambda: supervisor.reason is None and len(supervisor.processes) == 2)
            assert supervisor.processes[0].poll() is not None
            assert (await supervisor.request(1))[1]["Status"] == "ok"
        finally:
            await supervisor.stop()

    asyncio.run(run())


@pytest.mark.parametrize("metadata_size,payload_size", [(0, 0), (4097, 0), (5, 10_000_000)])
def test_protocol_rejects_length_before_reading_body(metadata_size, payload_size):
    async def run():
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack("!II", metadata_size, payload_size))
        with pytest.raises(ProtocolError):
            await asyncio.wait_for(read_message(reader), 0.05)

    asyncio.run(run())
