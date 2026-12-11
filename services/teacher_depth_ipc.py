"""教师增强主进程与子进程共用的有界消息协议。"""

import asyncio
import json
import struct
import time

from core.teacher_depth_assets import PROTOCOL_VERSION

FRAME_PIXELS = 2_073_600
FRAME_BYTES = FRAME_PIXELS * 3
MASK_LIMIT = 2 * 1024 * 1024
REQUEST_LIMIT = 2
FRAME_LIMIT = 4
REQUEST_TIMEOUT = 1.5
RESPONSE_RESERVE = 0.1
QUEUE_TIMEOUT = 0.100
SEGMENTATION_TIMEOUT = 0.250
ENCODING_TIMEOUT = 0.080
DEPTH_TIMEOUT = 0.600
READY_TIMEOUT = 15.0
HARD_TIMEOUT = 3.0

_HEADER = struct.Struct("!II")
_METADATA_LIMIT = 4 * 1024
_PAYLOAD_LIMITS = {"infer": FRAME_BYTES, "segmentation": MASK_LIMIT}
STATUSES = ("ok", "no_box", "needs_review", "unavailable")


class ProtocolError(ValueError):
    """消息超出协议约定的格式、长度或时限。"""


def segmentation_result(reason, status="unavailable"):
    return {"Status": status, "Reason": reason, "MaskBox": None, "MaskPngBase64": None}


def depth_result(reason, pipeline_version=None, status="unavailable"):
    return {
        "Status": status,
        "Reason": reason,
        "DepthZM": None,
        "SamplePoint": None,
        "SamplePixelCount": None,
        "FocalSource": None,
        "PipelineVersion": pipeline_version,
    }


def unavailable_results(reason, pipeline_version=None):
    return segmentation_result(reason), depth_result(reason, pipeline_version)


def _payload_limit(metadata):
    kind = metadata.get("kind")
    if not isinstance(kind, str):
        raise ProtocolError("message kind must be a string")
    return _PAYLOAD_LIMITS.get(kind, 0)


def write_message(writer, metadata, payload=b""):
    """一次写入完整消息，避免并发发送时交错写入。"""
    body = json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(body) > _METADATA_LIMIT or len(payload) > _payload_limit(metadata):
        raise ProtocolError("outbound message exceeds its bounds")
    writer.writelines((_HEADER.pack(len(body), len(payload)), body, payload))


async def read_message(reader, *, with_started_at=False):
    first = await reader.readexactly(1)
    started_at = time.monotonic()
    try:
        metadata, payload = await asyncio.wait_for(_read_body(reader, first), REQUEST_TIMEOUT)
    except asyncio.TimeoutError as exc:
        raise ProtocolError("IPC frame did not arrive within its transfer limit") from exc
    if with_started_at:
        return metadata, payload, started_at
    return metadata, payload


async def _read_body(reader, first):
    header = first + await reader.readexactly(_HEADER.size - 1)
    metadata_size, payload_size = _HEADER.unpack(header)
    # 先校验协议上限，再按消息类型校验负载上限，避免无界读取。
    if not 0 < metadata_size <= _METADATA_LIMIT or payload_size > FRAME_BYTES:
        raise ProtocolError("invalid IPC lengths")
    body = await reader.readexactly(metadata_size)
    try:
        metadata = json.loads(body, parse_constant=_invalid_constant)
    except (ValueError, RecursionError) as exc:
        raise ProtocolError("malformed IPC metadata") from exc
    if not isinstance(metadata, dict) or payload_size > _payload_limit(metadata):
        raise ProtocolError("invalid IPC message or payload bounds")
    payload = await reader.readexactly(payload_size)
    return metadata, payload


def _invalid_constant(value):
    raise ValueError(f"non-finite JSON value {value}")
