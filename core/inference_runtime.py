"""TensorRT-only runtime; CUDA binding is established before GPU imports."""
import os
from pathlib import Path
from threading import RLock
from .engine_artifacts import MODEL_SPECS, validate_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE_GPU_MODEL = '3090'


def resolve_engine_root(value='', gpu_model=None):
    path = Path(value).expanduser() if value else PROJECT_ROOT / 'model'
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if gpu_model is not None or not value:
        path = path / (gpu_model or DEFAULT_ENGINE_GPU_MODEL)
    return path.resolve()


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


def load_models(settings, resolver):
    try:
        return _load_models(settings, resolver)
    except BaseException:
        # Keeping plaintext after a successful load must never keep a failed release.
        resolver.cleanup()
        raise


def _load_models(settings, resolver):
    validate_runtime_options(settings)
    gpu_model = getattr(settings, 'EngineGPUModel', None)
    root = resolve_engine_root(settings.EngineRoot, gpu_model)
    if not settings.EngineRoot:
        gpu_model = gpu_model or DEFAULT_ENGINE_GPU_MODEL
    paths = {name: resolver.prepare_model_path(root / f'{name}.engine') for name in MODEL_SPECS}
    manifest = validate_bundle(root, prepared_paths=paths)
    import torch
    if not torch.cuda.is_available():
        raise ValueError('TensorRT requires available CUDA; no CPU fallback')
    gpu_name = torch.cuda.get_device_name(0)
    if gpu_model is not None and gpu_name != f'NVIDIA GeForce RTX {gpu_model}':
        raise ValueError(
            f'EngineGPUModel={gpu_model!r} requires RTX {gpu_model}, but the visible GPU is {gpu_name!r}; '
            f'model directory: {root}'
        )
    import platform
    import numpy as np
    import tensorrt as trt
    import ultralytics
    from ultralytics import YOLO
    actual = {'os': platform.system(), 'machine': platform.machine(), 'tensorrt': trt.__version__,
        'torch': torch.__version__, 'ultralytics': ultralytics.__version__, 'cuda': torch.version.cuda,
        'gpu_name': gpu_name, 'compute_capability': list(torch.cuda.get_device_capability(0))}
    for key, value in actual.items():
        expected = manifest['environment'][key]
        if expected != value:
            raise ValueError(f'{root}: incompatible runtime {key}: expected {expected!r}, got {value!r}; rebuild or validate the target environment')
    models = {}
    for name, spec in MODEL_SPECS.items():
        model = isolate_predictions(YOLO(str(paths[name]), task='detect'), spec['shape'])
        height, width = spec['shape'][2:]
        model.predict(np.zeros((height, width, 3), dtype=np.uint8), device=0, verbose=False)
        backend = model.predictor.model
        if not backend.engine or not backend.fp16:
            raise ValueError(f'{name}: actual TensorRT FP16 backend required')
        engine = backend.model
        tensors = []
        for i in range(engine.num_io_tensors):
            tensor_name = engine.get_tensor_name(i)
            if engine.get_tensor_dtype(tensor_name) != trt.float16:
                raise ValueError(f'{name}: actual I/O must be HALF')
            tensors.append({'name': tensor_name, 'dtype': 'float16',
                'shape': list(engine.get_tensor_shape(tensor_name)),
                'mode': 'INPUT' if engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT else 'OUTPUT'})
        if tensors != manifest['models'][name]['io_tensors']:
            raise ValueError(f'{name}: actual I/O differs from manifest')
        models[name] = model
    return models
