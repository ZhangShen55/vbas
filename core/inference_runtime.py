"""TensorRT 推理运行时，在加载 GPU 依赖前设置 CUDA 可见设备。"""
import os
from pathlib import Path
import re
from threading import RLock
from .engine_artifacts import MODEL_SPECS, validate_bundle
from .teacher_depth_config import GPU_UUID

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERIFIED_AMPERE_PLUS_GPUS = {
    'NVIDIA GeForce RTX 3090': [8, 6],
    'NVIDIA GeForce RTX 4090': [8, 9],
}


def resolve_engine_root(value=''):
    path = Path(value).expanduser() if value else PROJECT_ROOT / 'model'
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def configure_device(gpu_id, environ=None):
    environ = os.environ if environ is None else environ
    configured = str(gpu_id)
    if configured.lower() == 'cpu':
        raise ValueError('TensorRT requires CUDA; CPU fallback is disabled')
    if 'CUDA_VISIBLE_DEVICES' in environ:
        visible = environ['CUDA_VISIBLE_DEVICES']
        if not visible or visible == '-1' or ',' in visible:
            raise ValueError('TensorRT requires exactly one visible CUDA device')
        if configured.startswith('GPU-') and configured != visible:
            raise ValueError('GPU_ID conflicts with CUDA_VISIBLE_DEVICES')
    else:
        environ['CUDA_VISIBLE_DEVICES'] = configured


def configure_detection_device(config, legacy_gpu_id, environ=None):
    """在加载 CUDA 前解析设备，必要时返回待核验的物理 GPU UUID。"""
    if 'Device' not in config:
        if legacy_gpu_id is None:
            raise ValueError('Configure Device or legacy GPU_ID')
        configure_device(legacy_gpu_id, environ)
        return

    environ = os.environ if environ is None else environ
    configured = config['Device']
    if not isinstance(configured, str) or not (
        re.fullmatch(r'cuda:(?:0|[1-9]\d*)', configured) or GPU_UUID.fullmatch(configured)
    ):
        raise ValueError('Device must be cuda:N or a GPU UUID')

    if 'CUDA_VISIBLE_DEVICES' not in environ:
        environ['CUDA_VISIBLE_DEVICES'] = configured.removeprefix('cuda:')
        if configured.startswith('cuda:'):
            environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        return

    visible = environ['CUDA_VISIBLE_DEVICES']
    if not (re.fullmatch(r'(?:0|[1-9]\d*)', visible) or GPU_UUID.fullmatch(visible)):
        raise ValueError('Device requires exactly one valid CUDA_VISIBLE_DEVICES entry')
    if configured == 'cuda:0':
        return
    if configured.startswith('GPU-'):
        if visible.isdecimal():
            # CUDA 默认枚举顺序可能不同于 PCI 序号，加载模型前核验外部映射的实际设备。
            return configured
        if visible.lower() == configured.lower():
            return
    raise ValueError('Device conflicts with CUDA_VISIBLE_DEVICES')


def validate_detection_uuid(expected, actual):
    if str(actual).lower().removeprefix('gpu-') != expected.lower().removeprefix('gpu-'):
        raise ValueError(f'Device {expected} conflicts with CUDA_VISIBLE_DEVICES (GPU-{actual})')


def isolate_predictions(model, shape):
    """Protect YOLO's mutable predictor args across interfaces and warmup."""
    original = model.predict
    lock = RLock()

    def predict(*args, **kwargs):
        if kwargs.get('stream'):
            raise ValueError('Streaming prediction is unsupported by the synchronous service')
        kwargs.setdefault('agnostic_nms', False)
        kwargs['imgsz'] = tuple(shape[2:])
        kwargs['half'] = True
        with lock:
            return original(*args, **kwargs)

    model.predict = predict
    return model


def validate_runtime_options(settings):
    if settings.InferenceBackend != 'tensorrt' or not settings.InferenceHalf:
        raise ValueError('This service requires InferenceBackend=tensorrt and InferenceHalf=true; use the old release for PyTorch')
    value = getattr(settings, 'Teacher_Behavior_Thresd', {}).get('ImageSize', 640)
    try:
        supported = float(value) == 640
    except (TypeError, ValueError):
        supported = False
    if not supported:
        raise ValueError('Teacher_Behavior_Thresd.ImageSize must be 640 for the fixed TensorRT Engine; input image resolution may vary')


def validate_runtime_environment(root, manifest, actual):
    level = manifest.get('hardware_compatibility_level', 'NONE')
    expected_environment = manifest['environment']
    if level == 'AMPERE_PLUS':
        gpu_name = actual['gpu_name']
        capability = actual['compute_capability']
        if VERIFIED_AMPERE_PLUS_GPUS.get(gpu_name) != capability:
            raise ValueError(f'{root}: AMPERE_PLUS has not been validated on {gpu_name!r} with compute capability {capability}')
        expected_environment = {**expected_environment, 'gpu_name': gpu_name, 'compute_capability': capability}
    for key, value in actual.items():
        expected = expected_environment[key]
        if expected != value:
            raise ValueError(f'{root}: incompatible runtime {key}: expected {expected!r}, got {value!r}; rebuild or validate the target environment')
    return level


def validate_engine(name, engine, model_manifest, level, trt):
    actual_level = getattr(engine, 'hardware_compatibility_level', None)
    actual_level = actual_level.name if actual_level is not None else 'NONE'
    if actual_level != level:
        raise ValueError(f'{name}: Engine hardware compatibility is {actual_level}, expected {level}')
    tensors = []
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        if engine.get_tensor_dtype(tensor_name) != trt.float16:
            raise ValueError(f'{name}: actual I/O must be HALF')
        tensors.append({'name': tensor_name, 'dtype': 'float16', 'shape': list(engine.get_tensor_shape(tensor_name)),
                        'mode': 'INPUT' if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT else 'OUTPUT'})
    if tensors != model_manifest['io_tensors']:
        raise ValueError(f'{name}: actual I/O differs from manifest')
    return tensors


def load_models(settings, resolver):
    try:
        return _load_models(settings, resolver)
    except BaseException:
        # Keeping plaintext after a successful load must never keep a failed release.
        resolver.cleanup()
        raise


def _load_models(settings, resolver):
    validate_runtime_options(settings)
    root = resolve_engine_root(settings.EngineRoot)
    paths = {name: resolver.prepare_model_path(root / f'{name}.engine') for name in MODEL_SPECS}
    manifest = validate_bundle(root, prepared_paths=paths)
    import torch
    if not torch.cuda.is_available():
        raise ValueError('TensorRT requires available CUDA; no CPU fallback')
    import platform
    import numpy as np
    import tensorrt as trt
    import ultralytics
    from ultralytics import YOLO
    device = torch.device('cuda:0')
    actual = {'os': platform.system(), 'machine': platform.machine(), 'tensorrt': trt.__version__,
        'torch': torch.__version__, 'ultralytics': ultralytics.__version__, 'cuda': torch.version.cuda,
        'gpu_name': torch.cuda.get_device_name(device), 'compute_capability': list(torch.cuda.get_device_capability(device))}
    level = validate_runtime_environment(root, manifest, actual)
    models = {}
    for name, spec in MODEL_SPECS.items():
        model = isolate_predictions(YOLO(str(paths[name]), task='detect'), spec['shape'])
        height, width = spec['shape'][2:]
        model.predict(np.zeros((height, width, 3), dtype=np.uint8), device=device, verbose=False)
        backend = model.predictor.model
        if not backend.engine or not backend.fp16:
            raise ValueError(f'{name}: actual TensorRT FP16 backend required')
        validate_engine(name, backend.model, manifest['models'][name], level, trt)
        models[name] = model
    return models
