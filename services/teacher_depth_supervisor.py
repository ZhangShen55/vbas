"""由每个 VBAS 实例监管一个教师增强子进程。"""

import asyncio
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from services.teacher_depth_ipc import (
    DEPTH_TIMEOUT,
    FRAME_PIXELS,
    HARD_TIMEOUT,
    MASK_LIMIT,
    PROTOCOL_VERSION,
    READY_TIMEOUT,
    STATUSES,
    ProtocolError,
    depth_result,
    read_message,
    segmentation_result,
    unavailable_results,
    write_message,
)


logger = logging.getLogger(__name__)
_UNAVAILABLE = "enhancement_worker_unavailable"
_CONFIG_INVALID = "enhancement_config_invalid"
_PROTOCOL_ERROR = "enhancement_protocol_error"
_TIMEOUT = "enhancement_timeout"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class _Frame:
    future: asyncio.Future
    deadline: float
    mask_budget: int
    box: dict
    segmentation: dict | None = None
    segmentation_received: bool = False
    accepted: bool = False
    hard_timer: asyncio.TimerHandle | None = None
    depth_timer: asyncio.TimerHandle | None = None


class TeacherDepthSupervisor:
    def __init__(self, config, config_path, *, worker_count=1):
        self._config = config
        self._config_path = Path(config_path).resolve()
        self._static_reason = None
        if config.error or (config.enabled and worker_count != 1):
            self._static_reason = _CONFIG_INVALID
            logger.error("teacher depth configuration invalid: %s", config.error or "one worker per instance required")
        elif not config.enabled:
            self._static_reason = "enhancement_disabled"
        self._ready = False
        self._closing = False
        self._pipeline_version = None
        self._task = None
        self._writer = None
        self._process = None
        self._frames = {}

    @property
    def reason(self):
        return self._static_reason or (None if self._ready and not self._closing else _UNAVAILABLE)

    @property
    def pipeline_version(self):
        return self._pipeline_version

    def start(self):
        if self._static_reason is None and self._task is None:
            self._task = asyncio.create_task(self._supervise(), name="teacher-depth-supervisor")

    async def stop(self):
        self._closing = True
        if self._task is None:
            return
        futures = [frame.future for frame in self._frames.values() if not frame.future.done()]
        if futures:
            await asyncio.wait(futures, timeout=HARD_TIMEOUT)
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        finally:
            self._task = None

    def _launch(self, child_socket):
        # Cython 运行镜像中的模块只能导入，需显式调用子进程入口。
        if (_PROJECT_ROOT / "services/teacher_depth_worker.py").is_file():
            entry = ["-m", "services.teacher_depth_worker"]
        else:
            entry = ["-c", "from services.teacher_depth_worker import main; main()"]
        return subprocess.Popen(
            [
                sys.executable, *entry,
                "--socket-fd", str(child_socket.fileno()),
                "--parent-pid", str(os.getpid()),
                "--config", str(self._config_path),
            ],
            cwd=_PROJECT_ROOT,
            pass_fds=(child_socket.fileno(),),
            env=self._config.child_environment(os.environ),
        )

    async def _supervise(self):
        restart_delay = 0.25
        while not self._closing:
            reason = _UNAVAILABLE
            parent_socket = None
            process = None
            writer = None
            try:
                parent_socket, child_socket = socket.socketpair()
                with child_socket:
                    process = self._launch(child_socket)
                self._process = process
                parent_socket.setblocking(False)
                reader, writer = await asyncio.open_connection(sock=parent_socket)
                self._writer = writer
                metadata, payload = await asyncio.wait_for(read_message(reader), READY_TIMEOUT)
                if metadata == {"kind": "ready", "error": _CONFIG_INVALID}:
                    self._static_reason = _CONFIG_INVALID
                    return
                self._register_ready(metadata, payload)
                logger.info(
                    "teacher depth ready instance=%s pid=%s version=%s stages=%s",
                    self._config.instance_id, process.pid, self._pipeline_version, metadata["stages"],
                )
                restart_delay = 0.25
                while True:
                    self._event(*await read_message(reader))
            except ProtocolError as exc:
                reason = _PROTOCOL_ERROR
                logger.warning("teacher depth protocol error: %s", exc)
            except (OSError, ValueError, asyncio.TimeoutError, asyncio.IncompleteReadError) as exc:
                if not self._closing:
                    logger.warning("teacher depth worker disconnected instance=%s reason=%r", self._config.instance_id, exc)
            finally:
                self._ready = False
                self._writer = None
                self._process = None
                for key in tuple(self._frames):
                    self._finish(key, reason)
                cleanup = asyncio.create_task(self._disconnect(process, writer, parent_socket))
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    await cleanup
                    raise
            if not self._closing:
                await asyncio.sleep(restart_delay)
                restart_delay = min(4.0, restart_delay * 2)

    @staticmethod
    async def _reap(process):
        if process is None:
            return
        # 套接字关闭后先等待子进程正常退出，再处理 CUDA 卡住的情况。
        for action in (None, process.terminate, process.kill):
            if process.poll() is not None:
                return
            if action is not None:
                try:
                    action()
                except ProcessLookupError:
                    pass
            for _ in range(15):
                if process.poll() is not None:
                    return
                await asyncio.sleep(0.02)
        await asyncio.to_thread(process.wait)

    async def _disconnect(self, process, writer, parent_socket):
        if writer is not None:
            writer.close()
        elif parent_socket is not None:
            parent_socket.close()
        await self._reap(process)
        if writer is not None:
            try:
                await asyncio.wait_for(writer.wait_closed(), 0.2)
            except (OSError, asyncio.TimeoutError):
                pass

    def _register_ready(self, metadata, payload):
        stages = metadata.get("stages")
        version = metadata.get("pipeline_version")
        if (
            metadata.get("kind") != "ready"
            or metadata.get("protocol_version") != PROTOCOL_VERSION
            or not isinstance(version, str)
            or not version
            or payload
            or not isinstance(stages, dict)
            or set(stages) != {"segmentation", "depth", "focal"}
            or any(
                not isinstance(value, dict)
                or value.get("status") not in ("ready", "unavailable")
                or (value.get("status") == "ready" and value.get("reason") is not None)
                or (value.get("status") == "unavailable" and not isinstance(value.get("reason"), str))
                for value in stages.values()
            )
        ):
            raise ProtocolError("invalid ready handshake")
        self._pipeline_version = version
        self._ready = True

    async def infer(self, *, request_id, frame_index, image, box, focal_px, deadline, mask_base64_budget_bytes):
        reason = self.reason
        if reason:
            return unavailable_results(reason, self._pipeline_version)
        started = time.monotonic()
        if deadline <= started:
            return unavailable_results(_TIMEOUT, self._pipeline_version)
        height, width = image.shape[:2]
        if height * width > FRAME_PIXELS:
            return unavailable_results("image_size_limit", self._pipeline_version)
        if len(self._frames) >= 2:  # 一个执行槽和一个等待槽。
            return unavailable_results("enhancement_busy", self._pipeline_version)
        writer = self._writer
        key = request_id, frame_index
        if key in self._frames:
            return unavailable_results(_PROTOCOL_ERROR, self._pipeline_version)
        mask_budget = max(0, min(mask_base64_budget_bytes, MASK_LIMIT))
        frame = _Frame(asyncio.get_running_loop().create_future(), deadline, mask_budget, box)
        self._frames[key] = frame
        try:
            if writer.is_closing():
                raise ConnectionError("teacher depth socket is closing")
            write_message(writer, {
                "kind": "infer",
                "request_id": request_id,
                "frame_index": frame_index,
                "pipeline_version": self._pipeline_version,
                "width": width,
                "height": height,
                "box": box,
                "focal_px": focal_px,
                "budget_ms": (deadline - started) * 1000,
                "mask_base64_budget_bytes": mask_budget,
            }, memoryview(image).cast("B"))
            frame.hard_timer = asyncio.get_running_loop().call_later(
                HARD_TIMEOUT, self._hard_timeout, self._process, key,
            )
            # 两个槽限制待发送的数据量。单独等待结果，调用取消时仍保留在执行任务所占用的槽。
            done, _ = await asyncio.wait((frame.future,), timeout=max(0, deadline - time.monotonic()))
            if done:
                return frame.future.result()
            self._cancel(key, writer)
            return self._partial(frame, _TIMEOUT)
        except asyncio.CancelledError:
            self._cancel(key, writer)
            raise
        except (TypeError, ValueError, OSError) as exc:
            logger.warning("teacher depth dispatch failed request=%s frame=%s reason=%r", *key, exc)
            reason = _UNAVAILABLE if isinstance(exc, OSError) else _PROTOCOL_ERROR
            self._finish(key, reason)
            return self._partial(frame, reason)

    def _cancel(self, key, writer):
        if key in self._frames and writer is not None and self._writer is writer and not writer.is_closing():
            try:
                write_message(writer, {
                    "kind": "cancel",
                    "request_id": key[0],
                    "frame_index": key[1],
                    "pipeline_version": self._pipeline_version,
                })
            except OSError:
                pass

    def _partial(self, frame, reason):
        return (
            frame.segmentation or segmentation_result(reason),
            depth_result(reason, self._pipeline_version),
        )

    def _finish(self, key, reason, result=None):
        frame = self._frames.pop(key, None)
        if frame is None:
            return
        if frame.hard_timer:
            frame.hard_timer.cancel()
        if frame.depth_timer:
            frame.depth_timer.cancel()
        if not frame.future.done():
            frame.future.set_result(result if result is not None else self._partial(frame, reason))

    def _hard_timeout(self, process, key):
        frame = self._frames.get(key)
        if process is not None and process is self._process and frame is not None:
            logger.error(
                "teacher depth hard timeout pid=%s request=%s frame=%s accepted=%s",
                process.pid, *key, frame.accepted,
            )
            self._ready = False
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def _depth_timeout(self, key, frame):
        if key not in self._frames or frame.future.done():
            return
        frame.future.set_result(self._partial(frame, "depth_timeout"))
        self._cancel(key, self._writer)

    def _event(self, metadata, payload):
        request_id = metadata.get("request_id")
        frame_index = metadata.get("frame_index")
        if (
            not isinstance(request_id, str)
            or type(frame_index) is not int
            or metadata.get("pipeline_version") != self._pipeline_version
        ):
            raise ProtocolError("invalid response association or version")
        key = request_id, frame_index
        frame = self._frames.get(key)
        if frame is None:
            raise ProtocolError("response references an unknown frame")
        kind = metadata.get("kind")
        loop = asyncio.get_running_loop()
        if kind == "accepted" and not frame.accepted and not payload:
            frame.accepted = True
            frame.hard_timer.cancel()
            frame.hard_timer = loop.call_later(HARD_TIMEOUT, self._hard_timeout, self._process, key)
            return
        if kind == "rejected" and not frame.accepted and not payload:
            reason = metadata.get("reason")
            if reason not in (_PROTOCOL_ERROR, _UNAVAILABLE, _TIMEOUT, "enhancement_busy", "enhancement_queue_timeout"):
                raise ProtocolError("invalid rejection reason")
            self._finish(key, reason)
            return
        if kind == "segmentation" and frame.accepted and not frame.segmentation_received:
            segmentation = self._segmentation_event(metadata.get("result"), payload, frame)
            frame.segmentation_received = True
            if time.monotonic() <= frame.deadline:
                frame.segmentation = segmentation
            if not frame.future.done() and time.monotonic() + DEPTH_TIMEOUT < frame.deadline:
                frame.depth_timer = loop.call_later(DEPTH_TIMEOUT, self._depth_timeout, key, frame)
            return
        if kind == "depth" and frame.accepted and frame.segmentation_received and not payload:
            result = self._depth_event(metadata.get("result"), frame.box)
            if frame.segmentation is None or time.monotonic() > frame.deadline:
                self._finish(key, _TIMEOUT)
            else:
                self._finish(key, None, (frame.segmentation, result))
            return
        raise ProtocolError("invalid response phase order")

    @staticmethod
    def _validate_result(result):
        if (
            not isinstance(result, dict)
            or result.get("Status") not in STATUSES
            or (result["Status"] == "ok" and result.get("Reason") is not None)
            or (result["Status"] != "ok" and not isinstance(result.get("Reason"), str))
        ):
            raise ProtocolError("invalid phase result")

    def _segmentation_event(self, result, payload, frame):
        self._validate_result(result)
        if result["Status"] != "ok":
            if payload:
                raise ProtocolError("failed segmentation has a mask payload")
            return segmentation_result(result["Reason"], result["Status"])
        if result.get("MaskBox") != frame.box or not 0 < len(payload) <= frame.mask_budget or not payload.isascii():
            raise ProtocolError("invalid segmentation mask payload")
        return {
            "Status": "ok", "Reason": None,
            "MaskBox": frame.box, "MaskPngBase64": payload.decode("ascii"),
        }

    def _depth_event(self, result, box):
        self._validate_result(result)
        if result.get("PipelineVersion") != self._pipeline_version:
            raise ProtocolError("invalid depth result version")
        if result["Status"] != "ok":
            return depth_result(result["Reason"], self._pipeline_version, result["Status"])
        depth = result.get("DepthZM")
        point = result.get("SamplePoint")
        count = result.get("SamplePixelCount")
        source = result.get("FocalSource")
        if (
            type(depth) not in (int, float) or not 0 < depth <= sys.float_info.max
            or not isinstance(point, dict) or type(point.get("X")) is not int or type(point.get("Y")) is not int
            or not box["X"] <= point["X"] < box["X"] + box["Width"]
            or not box["Y"] <= point["Y"] < box["Y"] + box["Height"]
            or type(count) is not int or not 0 < count <= box["Width"] * box["Height"]
            or source not in ("estimated", "exif", "calibrated")
        ):
            raise ProtocolError("invalid successful depth result")
        return {
            "Status": "ok", "Reason": None, "DepthZM": depth, "SamplePoint": point,
            "SamplePixelCount": count, "FocalSource": source, "PipelineVersion": self._pipeline_version,
        }
