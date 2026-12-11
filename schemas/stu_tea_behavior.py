# schemas/student_behavior.py
from pydantic import BaseModel, Field, StrictBool, field_serializer
from typing import List, Literal, Optional
from .geometry import Point
from .error_codes import AppErrCode

class ImageItem(BaseModel):
    StoragePath: str
    ImageId: str
    Points: Optional[List[Point]] = None
    frame_id: Optional[str] = None
    frame_index: Optional[int] = None
    timestamp_seconds: Optional[float] = None

class TeacherBehaviorThresholds(BaseModel):
    sit: Optional[float] = None
    stand: Optional[float] = None
    bbwriting: Optional[float] = None
    teach: Optional[float] = None

class StudentBehaviorThresholds(BaseModel):
    phone: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    hand: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    sleep: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stand: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    read: Optional[float] = Field(default=None, ge=0.0, le=1.0)

class Stu_Tea_BehaviorRequest(BaseModel):
    ImageList: List[ImageItem]
    Teacher_Behavior_Thresd: Optional[TeacherBehaviorThresholds] = None

class StudentBehaviorRequest(BaseModel):
    ImageList: List[ImageItem]
    Student_Thresd: Optional[StudentBehaviorThresholds] = None
    task_id: Optional[str] = None
    batch_id: Optional[str] = None
    stream_type: Optional[str] = None

class TeacherBehaviorRequest(Stu_Tea_BehaviorRequest):
    task_id: Optional[str] = None
    batch_id: Optional[str] = None
    stream_type: Optional[str] = None


class TeacherBehaviorEnhancedRequest(TeacherBehaviorRequest):
    ReturnTeacherDepth: StrictBool = Field(
        default=False, description="同时请求教师人体分割和光轴深度"
    )

class ObjectPosition(BaseModel):
    LeftTopX: int
    LeftTopY: int
    RightBtmX: int
    RightBtmY: int
    Confidence: Optional[float] = None
    SuspectedSitting: Optional[bool] = None # 疑似坐
    PostureFallback: Optional[bool] = None #坐站都低于阈值，使用主体位置作为站

class ResultItem(BaseModel):
    ObjectType: int
    ObjectCount: int
    ObjectPostList: Optional[List[ObjectPosition]] = None

class ImageResult(BaseModel):
    StatusObject: dict
    ResultList: List[ResultItem]

class Stu_Tea_BehaviorResponse(BaseModel):
    StatusObject: dict
    DataList: List[ImageResult]

class TeacherBehaviorImageResult(ImageResult):
    pass

class TeacherBehaviorResponse(BaseModel):
    StatusObject: dict
    DataList: List[TeacherBehaviorImageResult]


class TeacherMaskBox(Point):
    Width: int = Field(gt=0)
    Height: int = Field(gt=0)


class TeacherEnhancementResult(BaseModel):
    Status: Literal["ok", "no_box", "needs_review", "unavailable"]
    Reason: str | None = None


class TeacherSegmentationPayload(TeacherEnhancementResult):
    MaskBox: TeacherMaskBox | None = None
    MaskPngBase64: str | None = None


class TeacherDepthPayload(TeacherEnhancementResult):
    DepthZM: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    SamplePoint: Point | None = None
    SamplePixelCount: int | None = Field(default=None, gt=0)
    FocalSource: Literal["exif", "estimated", "calibrated"] | None = None
    PipelineVersion: str | None = None


class TeacherBehaviorEnhancedImageResult(TeacherBehaviorImageResult):
    TeacherSegmentationResult: TeacherSegmentationPayload | None = None
    TeacherDepthResult: TeacherDepthPayload | None = None

    @field_serializer("TeacherSegmentationResult", "TeacherDepthResult", when_used="unless-none")
    def serialize_enhancement(self, result):
        # 旧字段省略空值，已返回的增强对象保留内部空值。
        return result.model_dump(mode="json")


class TeacherBehaviorEnhancedResponse(TeacherBehaviorResponse):
    DataList: List[TeacherBehaviorEnhancedImageResult]
