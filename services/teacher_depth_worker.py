"""教师增强子进程入口，只通过继承的套接字接收任务。"""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
from functools import partial
import logging
import os
import signal
import socket
import time

from services.teacher_depth_ipc import (
    DEPTH_TIMEOUT,
    ENCODING_TIMEOUT,
    FRAME_PIXELS,
    MASK_LIMIT,
    PROTOCOL_VERSION,
    QUEUE_TIMEOUT,
    REQUEST_TIMEOUT,
    SEGMENTATION_TIMEOUT,
    ProtocolError,
    depth_result,
    read_message,
    segmentation_result,
    write_message,
)


logger = logging.getLogger(__name__)
_TIMEOUT = "enhancement_timeout"
_PROTOCOL_ERROR = "enhancement_protocol_error"


@dataclass
class _Job:
    key: tuple
    width: int
    height: int
    box: dict
    focal_px: float | None
    mask_budget: int
    deadline: float
    payload: bytes
    cancelled: bool = False


class _Worker:
    def __init__(self, models, executor, writer, stage_error):
        self.models = models
        self.executor = executor
        self.writer = writer
        self.stage_error = stage_error
        self.loop = asyncio.get_running_loop()
        self.active = None
        self.queued = None
        self.queue_deadline = 0.0
        self.queue_timer = None
        self.task = None
        self.closing = False

    def _message(self, kind, key, **fields):
        return {
            "kind": kind,
            "request_id": key[0],
            "frame_index": key[1],
            "pipeline_version": self.models.pipeline_version,
            **fields,
        }

    def _reject(self, key, reason):
        write_message(self.writer, self._message("rejected", key, reason=reason))

    def _job(self, metadata, payload, started_at, key):
        width, height = metadata.get("width"), metadata.get("height")
        box = metadata.get("box")
        focal = metadata.get("focal_px")
        budget = metadata.get("budget_ms")
        mask_budget = metadata.get("mask_base64_budget_bytes")
        if (
            metadata.get("pipeline_version") != self.models.pipeline_version
            or type(width) is not int or type(height) is not int
            or width <= 0 or height <= 0 or width * height > FRAME_PIXELS
            or len(payload) != width * height * 3
            or not isinstance(box, dict) or set(box) != {"X", "Y", "Width", "Height"}
            or any(type(value) is not int for value in box.values())
            or box["X"] < 0 or box["Y"] < 0 or box["Width"] <= 0 or box["Height"] <= 0
            or box["X"] + box["Width"] > width or box["Y"] + box["Height"] > height
            or (focal is not None and (type(focal) not in (int, float) or not 0 < focal <= 1e308))
            or type(budget) not in (int, float) or not 0 < budget <= REQUEST_TIMEOUT * 1000
            or type(mask_budget) is not int or not 0 <= mask_budget <= MASK_LIMIT
        ):
            return None
        return _Job(key, width, height, box, focal, mask_budget, started_at + budget / 1000, payload)

    async def serve(self, reader):
        try:
            while True:
                metadata, payload, started_at = await read_message(reader, with_started_at=True)
                request_id, frame_index = metadata.get("request_id"), metadata.get("frame_index")
                if not isinstance(request_id, str) or not 0 < len(request_id) <= 128 or type(frame_index) is not int or frame_index < 0:
                    raise ProtocolError("invalid job association")
                key = request_id, frame_index
                kind = metadata.get("kind")
                if kind == "cancel":
                    if metadata.get("pipeline_version") != self.models.pipeline_version:
                        raise ProtocolError("invalid cancel version")
                    self._cancel(key)
                elif kind == "infer":
                    self._submit(self._job(metadata, payload, started_at, key), key)
                else:
                    raise ProtocolError("unexpected request message")
                await self.writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self.closing = True
            if self.queue_timer:
                self.queue_timer.cancel()
            self.queued = None
            if self.active:
                self.active.cancelled = True
                self.task.cancel()

    def _submit(self, job, key):
        # 增强子进程只保留一个执行槽和一个等待槽。等待时间同时受任务截止时间约束。
        if job is None:
            self._reject(key, _PROTOCOL_ERROR)
        elif job.deadline <= time.monotonic():
            self._reject(key, _TIMEOUT)
        elif self.active is None:
            self._start(job)
        elif self.queued is None:
            self.queued = job
            self.queue_deadline = time.monotonic() + QUEUE_TIMEOUT
            self.queue_timer = self.loop.call_later(
                min(self.queue_deadline, job.deadline) - time.monotonic(), self._expire_queue,
            )
        else:
            self._reject(key, "enhancement_busy")

    def _cancel(self, key):
        if self.queued and self.queued.key == key:
            self.queue_timer.cancel()
            self.queued = None
            self._reject(key, _TIMEOUT)
        elif self.active and self.active.key == key:
            self.active.cancelled = True

    def _expire_queue(self):
        job = self.queued
        if job:
            self.queued = None
            self._reject(job.key, _TIMEOUT if job.deadline <= time.monotonic() else "enhancement_queue_timeout")

    def _start(self, job):
        self.active = job
        self.task = self.loop.create_task(self._run_job(job))
        self.task.add_done_callback(self._done)

    def _done(self, task):
        self.active = None
        self.task = None
        if task.cancelled() or self.closing:
            return
        failed = task.exception()
        if failed:
            logger.error("teacher depth aborted execution", exc_info=failed)
            self.writer.close()
            return
        if self.queued:
            next_job = self.queued
            self.queued = None
            self.queue_timer.cancel()
            if next_job.deadline <= time.monotonic():
                self._reject(next_job.key, _TIMEOUT)
            elif self.queue_deadline <= time.monotonic():
                self._reject(next_job.key, "enhancement_queue_timeout")
            else:
                self._start(next_job)

    async def _stage(self, job, limit, timeout_reason, failure_reason, target, *args):
        start = time.monotonic()
        if job.cancelled or start >= job.deadline:
            raise self.stage_error("unavailable", _TIMEOUT)
        error = None
        try:
            result = await self.loop.run_in_executor(self.executor, partial(target, *args))
        except self.stage_error as exc:
            error = exc
        except Exception:
            logger.exception("teacher depth stage failed request=%s frame=%s stage=%s", *job.key, failure_reason)
            error = self.stage_error("unavailable", failure_reason)
        end = time.monotonic()
        logger.debug(
            "teacher depth stage request=%s frame=%s stage=%s time_ms=%.2f error=%s",
            *job.key, failure_reason, (end - start) * 1000, error,
        )
        if job.cancelled:
            raise self.stage_error("unavailable", _TIMEOUT)
        if end >= min(start + limit, job.deadline):
            reason = timeout_reason if start + limit < job.deadline else _TIMEOUT
            raise self.stage_error("unavailable", reason)
        if error:
            raise error
        return result

    async def _run_job(self, job):
        import numpy as np

        if job.cancelled or job.deadline <= time.monotonic():
            self._reject(job.key, _TIMEOUT)
            await self.writer.drain()
            return
        write_message(self.writer, self._message("accepted", job.key))
        await self.writer.drain()
        image = np.frombuffer(job.payload, dtype=np.uint8).reshape(job.height, job.width, 3)
        mask = None
        mask_payload = b""
        segmentation_error = None
        try:
            mask = await self._stage(
                job, SEGMENTATION_TIMEOUT, "segmentation_timeout", "segmentation_inference_failed",
                self.models.segment, image, job.box,
            )
        except self.stage_error as exc:
            segmentation_error = exc
        if segmentation_error:
            segmentation = segmentation_result(segmentation_error.reason, segmentation_error.status)
        else:
            try:
                segmentation, mask_payload = await self._stage(
                    job, ENCODING_TIMEOUT, "mask_encoding_timeout", "mask_encoding_failed",
                    self.models.encode_mask, mask, job.mask_budget,
                )
            except self.stage_error as exc:
                segmentation = segmentation_result(exc.reason, exc.status)
        write_message(self.writer, self._message("segmentation", job.key, result=segmentation), mask_payload)
        await self.writer.drain()
        # PNG 编码失败只影响掩膜输出，深度阶段仍可使用有效的人体分割结果。
        if segmentation_error:
            depth = depth_result(segmentation_error.reason, self.models.pipeline_version, segmentation_error.status)
        else:
            try:
                depth = await self._stage(
                    job, DEPTH_TIMEOUT, "depth_timeout", "depth_inference_failed",
                    self.models.depth, image, mask, job.focal_px,
                )
            except self.stage_error as exc:
                depth = depth_result(exc.reason, self.models.pipeline_version, exc.status)
        write_message(self.writer, self._message("depth", job.key, result=depth))
        await self.writer.drain()


def _watch_parent(pid):
    # 主进程意外退出时，由内核通知子进程，避免其继续占用 GPU。
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "cannot set worker parent-death signal")
    if os.getppid() != pid:
        raise RuntimeError("VBAS parent exited before teacher depth startup")


async def _serve(sock, config_path):
    from core.process_name import name_gpu_process
    from core.teacher_depth_config import load_teacher_depth_config

    reader, writer = await asyncio.open_connection(sock=sock)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="teacher-depth-gpu")
    try:
        config = load_teacher_depth_config(config_path)
        if config.error or not config.enabled:
            write_message(writer, {"kind": "ready", "error": "enhancement_config_invalid"})
            await writer.drain()
            return
        name_gpu_process("vbas-teacher-depth", config.instance_id)

        from core.teacher_depth_assets import ManifestError
        from services.teacher_depth_models import StageError, TeacherDepthModels
        try:
            models = await asyncio.get_running_loop().run_in_executor(executor, TeacherDepthModels, config.manifest)
        except ManifestError:
            logger.exception("teacher depth manifest invalid")
            write_message(writer, {"kind": "ready", "error": "enhancement_config_invalid"})
            await writer.drain()
            return
        write_message(writer, {
            "kind": "ready",
            "protocol_version": PROTOCOL_VERSION,
            "pipeline_version": models.pipeline_version,
            "stages": models.readiness,
        })
        await writer.drain()
        await _Worker(models, executor, writer, StageError).serve(reader)
    finally:
        writer.close()
        executor.shutdown(wait=False, cancel_futures=True)
        try:
            await asyncio.wait_for(writer.wait_closed(), 0.2)
        except (ConnectionError, asyncio.TimeoutError):
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-fd", type=int, required=True)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    _watch_parent(args.parent_pid)
    with socket.socket(fileno=args.socket_fd) as sock:
        sock.setblocking(False)
        asyncio.run(_serve(sock, args.config))


if __name__ == "__main__":
    main()
