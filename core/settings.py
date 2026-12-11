# core/settings.py
from pydantic import Field
from pydantic_settings import BaseSettings
from typing import Any, Dict, Union, Literal
from .config_loader import load_config
from .inference_runtime import (
    configure_detection_device, load_models, resolve_engine_root, validate_detection_uuid, validate_runtime_options,
)
from .model_protection import ModelPathResolver, ModelProtectionConfig
from .process_name import name_gpu_process
from .teacher_depth_config import config_path

CONFIG_PATH = str(config_path())
_cfg = load_config(CONFIG_PATH)
# 每个实例等待基础检测的批次上限，实际运行中的批次单独计数。
DEFAULT_MAX_QUEUE_SIZE = 128

class Settings(BaseSettings):
    IMAGE_ROOT: str = "/mnt/ias-images"
    RESULT_IMAGE_ROOT: str = "/data/result_images"
    SAVE_RESULT_IMAGE: int = 0
    InferenceHalf: bool = True
    InferenceBackend: Literal["pytorch", "tensorrt"] = "tensorrt"
    EngineRoot: str = ""
    Port: int = 8881
    GPU_ID: Union[int, str, None] = None
    Device: str | None = None
    Person_Thresd: Dict[str, float]
    Face_Thresd: Dict[str, float]
    Student_Thresd: Dict[str, float]  # 新增学生行为阈值
    Teacher_Behavior_Thresd: Dict[str, Any] = Field(default_factory=lambda: {
        "MergeIoU": 0.8,
        "ImageSize": 640,
        "sit": 0.4,
        "stand": 0.4,
        "bbwriting": 0.25,
        "teach": 0.25,
        "KeepOnlyMainSubject": True,
        "MainSubjectStrategy": "posture_confidence",
        "SubjectClusterIoU": 0.45,
        "PostureConflictRatio": 0.10,
        "PostureConflictDefault": "stand",
        "ForcePostureWhenMissing": True
    })
    INSTANCE_COUNT: int = 1  # nginx实例个数
    WORKERS_PER_INSTANCE: int = 1 # 每实例workers数量，默认1
    VBAS: Dict[str, Any] = Field(default_factory=dict)
    VbasExposeLegacySyncTasks: bool = False
    InstanceId: str = "vbas-8981"
    BaseUrl: str = "http://127.0.0.1:8981"
    VisionOrchestratorBaseUrl: str = "http://127.0.0.1:9000"
    MaxConcurrentBatches: int = 1
    MaxQueueSize: int = DEFAULT_MAX_QUEUE_SIZE
    HeartbeatIntervalSeconds: int = 5
    HeartbeatTimeoutSeconds: int = 15
    RegisterRetryIntervalSeconds: int = 5
    ModelProtection: Dict[str, Any] = Field(default_factory=lambda: {
        "Enabled": False,
        "EncryptedModelRoot": "models-encrypted",
        "DecryptedTempRoot": "/dev/shm/vbas-models",
        "KeyFile": "/dev/shm/vbas_model_key",
        "CleanupAfterLoad": True
    })

    model_config = {"env_file": None, "extra": "ignore"}

_vbas_config = _cfg.get("VBAS", {})
if not isinstance(_vbas_config, dict):
    _vbas_config = {}
_cfg = {
    **_cfg,
    "VbasExposeLegacySyncTasks": bool(_vbas_config.get("VbasExposeLegacySyncTasks", False)),
    "InstanceId": str(_vbas_config.get("InstanceId", "vbas-8981")),
    "BaseUrl": str(_vbas_config.get("BaseUrl", "http://127.0.0.1:8981")),
    "VisionOrchestratorBaseUrl": str(
        _vbas_config.get("VisionOrchestratorBaseUrl", "http://127.0.0.1:9000")
    ),
    "MaxConcurrentBatches": int(_vbas_config.get("MaxConcurrentBatches", 1)),
    "MaxQueueSize": int(_vbas_config.get("MaxQueueSize", DEFAULT_MAX_QUEUE_SIZE)),
    "HeartbeatIntervalSeconds": int(_vbas_config.get("HeartbeatIntervalSeconds", 5)),
    "HeartbeatTimeoutSeconds": int(_vbas_config.get("HeartbeatTimeoutSeconds", 15)),
    "RegisterRetryIntervalSeconds": int(_vbas_config.get("RegisterRetryIntervalSeconds", 5)),
}
settings = Settings(**_cfg)

validate_runtime_options(settings)
_expected_device_uuid = configure_detection_device(_cfg, settings.GPU_ID)
name_gpu_process("vbas-api", settings.InstanceId)
# 先确定外部单卡映射，再导入 GPU 依赖和加载模型。
import torch
if not torch.cuda.is_available():
    raise RuntimeError("TensorRT requires an available CUDA device")
if _expected_device_uuid:
    validate_detection_uuid(_expected_device_uuid, torch.cuda.get_device_properties(0).uuid)
device = torch.device("cuda:0")
use_half = settings.InferenceHalf

APP_VER = "V4.1_20251222"
ADP_VER = "V4.1_20251222"
ALG_VER = "person_count_20251222_1920p/face_count(20251212)/student(20250819)"
#已经处理任务总数
Total_HaveProcess_Tasks = {"val": 0}

_engine_root = resolve_engine_root(settings.EngineRoot)
PERSON_MODEL_PATH = str(_engine_root / 'person_count.engine')
FACE_MODEL_PATH = str(_engine_root / 'face_count.engine')
STUDENT_MODEL_PATH = str(_engine_root / 'student.engine')
TEACHER_BEHAVIOR_MODEL_PATH = str(_engine_root / 'teacher_behavior.engine')

model_protection_config = ModelProtectionConfig.from_mapping(settings.ModelProtection)
model_path_resolver = ModelPathResolver(model_protection_config)
try:
    _models = load_models(settings, model_path_resolver)
    yolo_person_model = _models['person_count']
    yolo_face_model = _models['face_count']
    yolo_student_model = _models['student']
    yolo_teacher_behavior_model = _models['teacher_behavior']
finally:
    if model_protection_config.cleanup_after_load:
        model_path_resolver.cleanup()
