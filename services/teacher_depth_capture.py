from dataclasses import dataclass, field
import logging
import time

import numpy as np

from core.teacher_depth_assets import focal_from_jpeg
from schemas.stu_tea_behavior import ObjectPosition
from services.teacher_depth_ipc import FRAME_LIMIT, FRAME_PIXELS


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TeacherFrame:
    image: np.ndarray
    box: dict[str, int]
    focal_px: float | None


@dataclass(frozen=True)
class SkippedTeacherFrame:
    status: str
    reason: str


@dataclass
class TeacherFrameCapture:
    """在基础检测时按张记录增强所需的原图、教师框及降级状态。"""

    reserved: bool
    deadline: float
    frames: dict[int, TeacherFrame | SkippedTeacherFrame] = field(default_factory=dict)
    retained: int = 0

    def wants_jpeg_header(self) -> bool:
        return self.reserved and self.retained < FRAME_LIMIT and time.monotonic() < self.deadline

    def record(
        self, index: int, image: np.ndarray, boxes: list[ObjectPosition], jpeg_header: bytes,
    ) -> None:
        try:
            self.frames[index] = self._select_frame(image, boxes, jpeg_header)
        except Exception:
            logger.exception("无法保留教师增强帧 frame_index=%s", index)
            self.frames[index] = SkippedTeacherFrame("unavailable", "enhancement_protocol_error")

    def _select_frame(
        self, image: np.ndarray, boxes: list[ObjectPosition], jpeg_header: bytes,
    ) -> TeacherFrame | SkippedTeacherFrame:
        if not boxes:
            return SkippedTeacherFrame("no_box", "no_object_type_100")
        if len(boxes) > 1:
            return SkippedTeacherFrame("needs_review", "multiple_teacher_boxes")
        height, width = image.shape[:2]
        box = boxes[0]
        left, top = max(0, box.LeftTopX), max(0, box.LeftTopY)
        right, bottom = min(width, box.RightBtmX), min(height, box.RightBtmY)
        if right <= left or bottom <= top:
            return SkippedTeacherFrame("needs_review", "invalid_teacher_box")
        if width * height > FRAME_PIXELS:
            return SkippedTeacherFrame("unavailable", "image_size_limit")
        if self.retained >= FRAME_LIMIT:
            return SkippedTeacherFrame("unavailable", "frame_limit_exceeded")
        if not self.reserved:
            return SkippedTeacherFrame("unavailable", "enhancement_busy")
        if time.monotonic() >= self.deadline:
            return SkippedTeacherFrame("unavailable", "enhancement_timeout")
        # 仅在增强请求通过配额和时限检查后保留原图，限制请求占用的内存。
        focal_px = focal_from_jpeg(jpeg_header, width, height)
        self.retained += 1
        return TeacherFrame(
            image, {"X": left, "Y": top, "Width": right - left, "Height": bottom - top}, focal_px,
        )
