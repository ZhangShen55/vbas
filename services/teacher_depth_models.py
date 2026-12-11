"""教师增强子进程内同步执行的分割和深度推理阶段。"""

import base64
import logging
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.teacher_depth_assets import TRT_IO, driver_version, load_manifest


log = logging.getLogger(__name__)
_UNAVAILABLE = {
    'segmentation': 'segmentation_unavailable',
    'depth': 'depth_backend_unavailable',
    'focal': 'focal_unavailable',
}


class StageError(Exception):
    """可降级的阶段异常，携带对外稳定的状态和原因。"""

    def __init__(self, status, reason):
        super().__init__(reason)
        self.status = status
        self.reason = reason


@dataclass
class PersonMask:
    box: tuple[int, int, int, int]
    probability: np.ndarray
    component: np.ndarray
    body_top: int
    body_height: int

    @property
    def slices(self):
        x0, y0, x1, y1 = self.box
        return slice(y0, y1), slice(x0, x1)


def _clip_box(box, width, height):
    x0, y0 = max(0, box['X']), max(0, box['Y'])
    x1, y1 = min(width, box['X'] + box['Width']), min(height, box['Y'] + box['Height'])
    if x1 <= x0 or y1 <= y0:
        raise StageError('needs_review', 'invalid_teacher_box')
    return x0, y0, x1, y1


def _expand_box(box, width, height):
    x0, y0, x1, y1 = box
    dx, dy = max(8, round(0.10 * (x1 - x0))), max(8, round(0.10 * (y1 - y0)))
    return max(0, x0 - dx), max(0, y0 - dy), min(width, x1 + dx), min(height, y1 + dy)


def _select_person(probability, box):
    height, width = probability.shape
    area = height * width
    strength = (probability >= 0.50).astype(np.uint8)
    size = 3 if min(height, width) < 160 else 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    opened = cv2.morphologyEx(strength, cv2.MORPH_OPEN, kernel)
    count, labels, metadata, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    # 用检测框上部的前景置信度选择教师人体连通域。
    top, bottom = round(0.04 * height), max(1, round(0.55 * height))
    evidence = np.bincount(
        labels[top:bottom].ravel(),
        weights=np.maximum(probability[top:bottom] - 0.50, 0).ravel(),
        minlength=count,
    )
    evidence[0] = 0
    evidence[metadata[:, cv2.CC_STAT_AREA] < max(32, 0.011 * area)] = 0
    winner = int(evidence.argmax())
    support = evidence[winner]
    if winner == 0 or support < max(12, 0.004 * area):
        raise StageError('needs_review', 'insufficient_person_mask')
    evidence[winner] = 0
    if evidence.max() >= 0.68 * support:
        raise StageError('needs_review', 'competing_person_regions')
    body_top = int(metadata[winner, cv2.CC_STAT_TOP])
    body_height = int(metadata[winner, cv2.CC_STAT_HEIGHT])
    return PersonMask(box, probability, labels == winner, body_top, body_height)


def _sample_depth(mask, z):
    probability, component = mask.probability, mask.component
    height, width = probability.shape
    body_top, body_height = mask.body_top, mask.body_height
    if body_height < max(12, 0.24 * height):
        raise StageError('needs_review', 'short_person_component')
    band_start = max(round(0.07 * height), body_top + round(0.13 * body_height))
    band_end = min(round(0.61 * height), body_top + round(0.55 * body_height))
    if band_end <= band_start:
        raise StageError('needs_review', 'no_upper_body_band')

    distance = cv2.distanceTransform(np.pad(component.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    target_y = min(band_end - 1, max(band_start, body_top + 0.32 * body_height))
    ys = np.arange(height, dtype=np.float32)
    prior = 1 - 0.40 * np.minimum(np.abs(ys - target_y) / (band_end - band_start), 1)
    interior = component & (probability >= 0.66) & np.isfinite(z) & (z > 0)
    # 在上身内部选择采样点，优先取远离人体边缘且置信度较高的像素。
    score = distance * prior[:, None] * (0.75 + 0.25 * probability) * interior
    score[:band_start] = 0
    score[band_end:] = 0
    _, maximum, _, (sx, sy) = cv2.minMaxLoc(score)
    clearance = float(distance[sy, sx]) if maximum > 0 else 0
    if clearance < max(3, 0.023 * min(width, height)):
        raise StageError('needs_review', 'no_confident_interior_body_pixel')

    radius = int(np.clip(round(clearance * 0.28), 3, 12))
    neighborhood = (
        slice(max(0, sy - radius), min(height, sy + radius + 1)),
        slice(max(0, sx - radius), min(width, sx + radius + 1)),
    )
    patch = interior[neighborhood]
    values = z[neighborhood][patch]
    if values.size < 0.62 * patch.size:
        raise StageError('needs_review', 'insufficient_valid_interior_depth')
    p10, median, p90 = map(float, np.percentile(values, [10, 50, 90]))
    if p90 - p10 > max(0.38, 0.11 * median):
        raise StageError('needs_review', 'interior_depth_discontinuity')
    depth = round(median, 4)
    if depth <= 0:
        raise StageError('needs_review', 'insufficient_valid_interior_depth')
    return depth, {'X': mask.box[0] + sx, 'Y': mask.box[1] + sy}, int(values.size)


def _gpu_driver():
    try:
        text = Path('/proc/driver/nvidia/version').read_text()
    except OSError:
        text = ''
    match = re.search(r'Kernel Module\s+(\d+\.\d+\.\d+)', text)
    if match:
        return driver_version(match[1])
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
        text=True, timeout=2,
    )
    return driver_version(output.splitlines()[0].strip())


def _validate_gpu(runtime, torch, trt):
    device = torch.device('cuda:0')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('teacher enhancement requires exactly one CUDA device')
    actual = {
        'gpu_name': torch.cuda.get_device_name(device),
        'compute_capability': list(torch.cuda.get_device_capability(device)),
        'tensorrt': trt.__version__,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
    }
    for key, value in actual.items():
        if value != runtime[key]:
            raise RuntimeError(f'enhancement runtime {key}: expected {runtime[key]!r}, got {value!r}')
    if not driver_version(runtime['driver_min']) <= _gpu_driver() <= driver_version(runtime['driver_max']):
        raise RuntimeError('NVIDIA driver is outside the enhancement manifest range')
    return device


class _FixedEngine:
    """持有单个引擎、执行上下文和输出缓冲区，校验固定的 FP32 张量接口。"""

    def __init__(self, path, role, torch, trt, device, logger):
        self.torch = torch
        self.device = device
        self.runtime = trt.Runtime(logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'failed to deserialize {role} engine')
        expected = TRT_IO[role]
        names = {self.engine.get_tensor_name(idx) for idx in range(self.engine.num_io_tensors)}
        if names != expected.keys():
            raise ValueError(f'{role}: unexpected TensorRT tensor names')
        for name, (mode, shape) in expected.items():
            if (self.engine.get_tensor_mode(name) != getattr(trt.TensorIOMode, mode)
                    or self.engine.get_tensor_dtype(name) != trt.float32
                    or tuple(self.engine.get_tensor_shape(name)) != shape):
                raise ValueError(f'{role}: unexpected TensorRT shape, mode or dtype for {name}')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f'could not create {role} execution context')
        self.context.nvtx_verbosity = trt.ProfilingVerbosity.NONE
        self.output_name = next(name for name, (mode, _) in expected.items() if mode == 'OUTPUT')
        self.output = torch.empty(expected[self.output_name][1], device=device, dtype=torch.float32)
        self.input_shape = expected['image'][1]
        if not self.context.set_tensor_address(self.output_name, self.output.data_ptr()):
            raise RuntimeError(f'could not bind {role} output tensor')

    def infer(self, image):
        if (image.shape != self.input_shape or image.device != self.device
                or image.dtype != self.torch.float32 or not image.is_contiguous()):
            raise ValueError('TensorRT image must match the fixed contiguous FP32 CUDA binding')
        if not self.context.set_tensor_address('image', image.data_ptr()):
            raise RuntimeError('could not bind TensorRT image tensor')
        stream = self.torch.cuda.current_stream(self.device)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError('TensorRT execution failed')
        return self.output

    def warm(self):
        image = self.torch.zeros(self.input_shape, device=self.device, dtype=self.torch.float32)
        if not bool(self.torch.isfinite(self.infer(image)).all().item()):
            raise RuntimeError('TensorRT warmup returned non-finite values')


class TeacherDepthModels:
    """在同一模型线程内完成初始化和推理。"""

    def __init__(self, manifest_path):
        manifest = load_manifest(manifest_path)
        self.pipeline_version = manifest.pipeline_version
        self.readiness = {
            role: {'status': 'unavailable', 'reason': reason}
            for role, reason in _UNAVAILABLE.items()
        }
        self.engines = {}
        self.fov = None
        for role, reason in manifest.artifact_errors.items():
            log.warning('teacher enhancement %s asset unavailable: %s', role, reason)
        if not manifest.artifacts:
            return
        try:
            import tensorrt as trt
            import torch
            self.device = _validate_gpu(manifest.runtime, torch, trt)
        except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError):
            log.exception('teacher enhancement GPU environment is unavailable')
            return
        self.torch = torch
        self.stream = torch.cuda.Stream(device=self.device)
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.trt_logger, '')
        with torch.inference_mode(), torch.cuda.stream(self.stream):
            self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)
            for role in TRT_IO:
                if path := manifest.artifacts.get(role):
                    try:
                        engine = _FixedEngine(path, role, torch, trt, self.device, self.trt_logger)
                        engine.warm()
                    except (OSError, RuntimeError, ValueError):
                        log.exception('teacher enhancement %s engine unavailable', role)
                    else:
                        self.engines[role] = engine
                        self.readiness[role] = {'status': 'ready', 'reason': None}
            if path := manifest.artifacts.get('focal'):
                try:
                    self._load_fov(path, manifest.runtime['timm'])
                except (ImportError, OSError, RuntimeError, ValueError):
                    log.exception('teacher enhancement FoV unavailable')
                else:
                    self.readiness['focal'] = {'status': 'ready', 'reason': None}

    def _load_fov(self, path, timm_version):
        import timm
        from depth_pro_2.network.fov import FOVEstimator

        if timm.__version__ != timm_version:
            raise RuntimeError(f'FoV timm version mismatch: expected {timm_version}, got {timm.__version__}')
        torch = self.torch
        with torch.device(self.device):
            model = FOVEstimator(precision=torch.bfloat16)
        weights = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        model.load_state_dict(weights, strict=True)
        model.eval()
        warm = torch.zeros(TRT_IO['depth']['image'][1], device=self.device, dtype=torch.float32)
        focal = float(model.focal_length_px(warm).item())
        if not math.isfinite(focal) or focal <= 0:
            raise RuntimeError('FoV warmup returned an invalid focal length')
        self.fov = model

    def _to_rgb_tensor(self, image):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return (
            self.torch.from_numpy(rgb).to(self.device)
            .permute(2, 0, 1).unsqueeze(0).contiguous().to(self.torch.float32)
        )

    def segment(self, frame, box):
        if 'segmentation' not in self.engines:
            raise StageError('unavailable', _UNAVAILABLE['segmentation'])
        height, width = frame.shape[:2]
        mask_box = _clip_box(box, width, height)
        x0, y0, x1, y1 = mask_box
        left, top, right, bottom = _expand_box(mask_box, width, height)
        try:
            with self.torch.inference_mode(), self.torch.cuda.stream(self.stream):
                roi = cv2.resize(frame[top:bottom, left:right], (192, 192), interpolation=cv2.INTER_LINEAR)
                tensor = self._to_rgb_tensor(roi).div_(127.5).sub_(1)
                probability = self.engines['segmentation'].infer(tensor)[0, 1].cpu().numpy()
            if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
                raise ValueError('segmentation produced invalid probabilities')
            restored = cv2.resize(probability, (right - left, bottom - top), interpolation=cv2.INTER_LINEAR)
            return _select_person(restored[y0 - top:y1 - top, x0 - left:x1 - left], mask_box)
        except (RuntimeError, ValueError, cv2.error) as exc:
            log.exception('teacher segmentation inference failed')
            raise StageError('unavailable', 'segmentation_inference_failed') from exc

    @staticmethod
    def encode_mask(mask, mask_budget_bytes):
        try:
            ok, png = cv2.imencode('.png', mask.component.astype(np.uint8) * 255)
            if not ok:
                raise ValueError('PNG encoder did not produce output')
        except (ValueError, cv2.error) as exc:
            log.exception('teacher mask encoding failed')
            raise StageError('unavailable', 'mask_encoding_failed') from exc
        if 4 * ((png.nbytes + 2) // 3) > mask_budget_bytes:
            raise StageError('unavailable', 'mask_response_limit')
        x0, y0, x1, y1 = mask.box
        return {
            'Status': 'ok', 'Reason': None,
            'MaskBox': {'X': x0, 'Y': y0, 'Width': x1 - x0, 'Height': y1 - y0},
        }, base64.b64encode(png)

    def depth(self, frame, mask, focal_px):
        if frame.shape[:2] != (1080, 1920):
            raise StageError('unavailable', 'unsupported_depth_resolution')
        if 'depth' not in self.engines:
            raise StageError('unavailable', _UNAVAILABLE['depth'])
        source = 'exif' if focal_px is not None else 'estimated'
        if focal_px is None and self.fov is None:
            raise StageError('unavailable', 'focal_unavailable')
        try:
            with self.torch.inference_mode(), self.torch.cuda.stream(self.stream):
                tensor = self._to_rgb_tensor(frame).div_(255).sub_(self.mean).div_(self.std)
                if focal_px is None:
                    try:
                        focal_px = float(self.fov.focal_length_px(tensor).item())
                    except RuntimeError as exc:
                        log.exception('teacher FoV inference failed')
                        raise StageError('unavailable', 'focal_unavailable') from exc
                if not math.isfinite(focal_px) or focal_px <= 0:
                    raise StageError('unavailable', 'focal_unavailable')
                inverse = self.engines['depth'].infer(tensor)[0, 0][mask.slices]
                # 将按输入宽度归一化的逆深度转换为以米为单位的光轴深度。
                z = (focal_px / (1920 * inverse)).cpu().numpy()
        except (RuntimeError, ValueError, cv2.error) as exc:
            log.exception('teacher depth inference failed')
            raise StageError('unavailable', 'depth_inference_failed') from exc
        depth, point, count = _sample_depth(mask, z)
        return {
            'Status': 'ok', 'Reason': None, 'DepthZM': depth,
            'SamplePoint': point, 'SamplePixelCount': count,
            'FocalSource': source, 'PipelineVersion': self.pipeline_version,
        }
