"""教师增强工件的离线清单和有界 JPEG 元数据读取。"""

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from core.engine_artifacts import sha256
from core.teacher_depth_config import DEFAULT_MANIFEST


PROTOCOL_VERSION = 1
JPEG_HEADER_LIMIT = 256 * 1024
PIPELINE_VERSION = 'teacher-depth-pilot-20261210.1'
APPLE_FOV_COMMIT = 'aa389cbb0b74341664ed663a0966c859905cd6c0'
PILOT_DIRECTORY = 'teacher-depth/pilot-20261210-01'
DEFAULT_FILES = {
    'segmentation': f'{PILOT_DIRECTORY}/segmentation/pp-humansegv2-mobile-192.fp16.engine',
    'depth': f'{PILOT_DIRECTORY}/depth/depth-pro-s-1080p.fp16-first-bf16.engine',
    'focal': f'{PILOT_DIRECTORY}/focal/model.pt',
}
EXPECTED_HASHES = {
    'segmentation': '05aa392804c938d1631b017c44b9ea357ea9bc3eac29a8141fc0bea8db96eca9',
    'depth': '1d188763fde8a854fc6f213239f90dd71d3da98c2b2a96e9677af02cedf99a39',
    'focal': '37fd480f30883879bfed412716fc26e6f5fdd1dbc22fe7a3e37fa659a0a817c4',
}
PROVENANCE = {
    'segmentation': {
        'upstream': 'PaddleSeg PP-HumanSegV2-Mobile 192×192 with Softmax',
        'license': 'https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.10/contrib/PP-HumanSeg',
        'license_scope': 'Record release-specific permission for the pretrained weights before product deployment.',
    },
    'depth': {
        'upstream': f'Apple Depth Pro 2 S @ {APPLE_FOV_COMMIT}',
        'license': f'https://github.com/apple-aiml-research/ml-depth-pro-2/blob/{APPLE_FOV_COMMIT}/LICENSE_MODEL',
        'license_scope': 'Noncommercial research pilot. Product use requires separate authorization.',
    },
    'focal': {
        'upstream': f'Apple Depth Pro 2 FoV @ {APPLE_FOV_COMMIT}',
        'license': f'https://github.com/apple-aiml-research/ml-depth-pro-2/blob/{APPLE_FOV_COMMIT}/LICENSE_MODEL',
        'license_scope': 'Noncommercial research pilot. Product use requires separate authorization.',
    },
}
TRT_IO = {
    'segmentation': {
        'image': ('INPUT', (1, 3, 192, 192)),
        'probabilities': ('OUTPUT', (1, 2, 192, 192)),
    },
    'depth': {
        'image': ('INPUT', (1, 3, 1080, 1920)),
        'inverse_depth': ('OUTPUT', (1, 1, 1080, 1920)),
    },
}
FOCAL_IO = {
    'image': ('INPUT', (1, 3, 1080, 1920)),
    'focal_px': ('OUTPUT', ()),
}
PREPROCESS = {
    'segmentation': 'rgb-192-value-div-127.5-minus-1',
    'depth': 'rgb-1920x1080-imagenet',
    'focal': 'exif-35mm-then-apple-fov-bf16',
    'coordinates': 'decoded-image-xyxy-half-open',
    'sampling': 'pp-upper-interior-median-v1',
}
PILOT_RUNTIME = {
    'gpu_name': 'NVIDIA GeForce RTX 4090',
    'compute_capability': [8, 9],
    'driver_min': '580.126.09',
    'driver_max': '580.126.09',
    'tensorrt': '10.13.3.9',
    'torch': '2.12.1+cu130',
    'cuda': '13.0',
    'timm': '1.0.31',
}


class ManifestError(ValueError):
    """发布清单无效，无法初始化增强流程。"""


@dataclass(frozen=True)
class Manifest:
    pipeline_version: str
    protocol_version: int
    runtime: dict
    artifacts: dict[str, Path]
    artifact_errors: dict[str, str]


def _asset_path(base, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('artifact path must be relative to the manifest')
    path = (base / name).resolve()
    if path == base or not path.is_relative_to(base) or not path.is_file():
        raise ValueError('artifact must be a regular file inside the manifest directory')
    return path


def tensor_description(role):
    io = TRT_IO.get(role, FOCAL_IO)
    return [
        {'name': name, 'mode': mode, 'shape': list(shape), 'dtype': 'float32'}
        for name, (mode, shape) in io.items()
    ]


def driver_version(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d+\.\d+\.\d+', value):
        raise ValueError('invalid NVIDIA driver version')
    return tuple(map(int, value.split('.')))


def _validate_runtime(runtime):
    if not isinstance(runtime, dict):
        raise ValueError('runtime must be an object')
    for name in ('gpu_name', 'tensorrt', 'torch', 'cuda', 'timm'):
        if not isinstance(runtime.get(name), str) or not runtime[name].strip():
            raise ValueError(f'runtime.{name} is missing')
    capability = runtime.get('compute_capability')
    if (not isinstance(capability, list) or len(capability) != 2
            or any(type(value) is not int or value < 0 for value in capability)):
        raise ValueError('invalid runtime.compute_capability')
    if driver_version(runtime.get('driver_min')) > driver_version(runtime.get('driver_max')):
        raise ValueError('invalid driver range')


def _validate_artifact(directory, role, row):
    if not isinstance(row, dict):
        raise ValueError('role declaration is missing')
    if any(not isinstance(row.get(key), str) or not row[key].strip()
           for key in ('upstream', 'license', 'license_scope')):
        raise ValueError('missing origin or license metadata')
    if row.get('tensors') != tensor_description(role):
        raise ValueError('unexpected manifest tensor contract')
    digest, size = row.get('sha256'), row.get('bytes')
    if not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise ValueError('invalid SHA-256')
    path = _asset_path(directory, row.get('path'))
    if type(size) is not int or size <= 0 or size != path.stat().st_size:
        raise ValueError('asset size mismatch')
    if sha256(path) != digest:
        raise ValueError('asset SHA-256 mismatch')
    return path


def load_manifest(path):
    """先校验发布级配置，再分别校验各角色工件，以支持按阶段降级。"""
    path = Path(path).resolve()
    try:
        with path.open('rb') as stream:
            data = stream.read(64 * 1024 + 1)
        if len(data) > 64 * 1024:
            raise ValueError('manifest exceeds 64 KiB')
        manifest = json.loads(data)
        if not isinstance(manifest, dict):
            raise ValueError('manifest must be an object')
        version = manifest.get('pipeline_version')
        if not isinstance(version, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}', version):
            raise ValueError('invalid pipeline_version')
        if type(manifest.get('protocol_version')) is not int or manifest['protocol_version'] != PROTOCOL_VERSION:
            raise ValueError('unsupported protocol_version')
        if manifest.get('preprocess') != PREPROCESS:
            raise ValueError('unsupported preprocessing or sampling contract')
        _validate_runtime(manifest.get('runtime'))
        rows = manifest.get('artifacts')
        if not isinstance(rows, dict) or rows.keys() - DEFAULT_FILES.keys():
            raise ValueError('invalid artifact role mapping')
    except (OSError, UnicodeError, ValueError) as exc:
        raise ManifestError(f'{path}: {exc}') from exc

    artifacts, errors = {}, {}
    for role in DEFAULT_FILES:
        try:
            artifacts[role] = _validate_artifact(path.parent, role, rows.get(role))
        except (OSError, RuntimeError, ValueError) as exc:
            errors[role] = str(exc)
    return Manifest(version, PROTOCOL_VERSION, manifest['runtime'], artifacts, errors)


def pilot_manifest(directory, files):
    """仅为哈希值与已验证试验工件一致的文件生成清单。"""
    directory = Path(directory).resolve()
    rows = {}
    for role, name in files.items():
        path = _asset_path(directory, name)
        digest = sha256(path)
        if digest != EXPECTED_HASHES[role]:
            raise ValueError(f'{role}: asset differs from the validated pilot')
        rows[role] = {
            'path': name, 'sha256': digest, 'bytes': path.stat().st_size,
            'tensors': tensor_description(role), **PROVENANCE[role],
        }
    return {
        'pipeline_version': PIPELINE_VERSION, 'protocol_version': PROTOCOL_VERSION,
        'runtime': PILOT_RUNTIME, 'preprocess': PREPROCESS, 'artifacts': rows,
    }


def _jpeg_headers(data):
    """仅读取 JPEG 元数据段，遇到图像压缩数据即停止。"""
    limit = min(len(data), JPEG_HEADER_LIMIT)
    if data[:2] != b'\xff\xd8':
        return
    position = 2
    while position < limit and data[position] == 0xff:
        while position < limit and data[position] == 0xff:
            position += 1
        if position + 3 > limit:
            return
        marker = data[position]
        if marker in (0xd9, 0xda):
            return
        length = int.from_bytes(data[position + 1:position + 3], 'big')
        end = position + 1 + length
        if length < 2 or end > limit:
            return
        yield marker, position + 3, end
        position = end


def focal_from_jpeg(data, width, height):
    """通过原图元数据读取可信的 35 毫米等效焦距，省去重复解码。"""
    from PIL import Image

    exif_data = None
    encoded_size = None
    for marker, start, end in _jpeg_headers(data):
        if marker == 0xe1 and data[start:start + 6] == b'Exif\x00\x00':
            if exif_data is not None:
                return None
            exif_data = data[start:end]
        if marker in (0xc0, 0xc1, 0xc2) and end - start >= 6:
            encoded_size = (
                int.from_bytes(data[start + 3:start + 5], 'big'),
                int.from_bytes(data[start + 1:start + 3], 'big'),
            )
    if exif_data is None or encoded_size is None or min(encoded_size) <= 0:
        return None
    try:
        exif = Image.Exif()
        exif.load(exif_data)
        orientation = exif.get(0x0112, 1)
        if type(orientation) is not int or not 1 <= orientation <= 8:
            return None
        if orientation in (5, 6, 7, 8):
            encoded_size = encoded_size[::-1]
        if encoded_size != (width, height):
            return None
        raw_focal = exif.get_ifd(0x8769).get(0xa405, exif.get(0xa405))
        focal_35mm = float(raw_focal)
    except (IndexError, KeyError, OSError, OverflowError, SyntaxError, TypeError,
            ValueError, ZeroDivisionError, struct.error):
        return None
    focal_px = focal_35mm * math.hypot(width, height) / math.hypot(36, 24)
    return focal_px if math.isfinite(focal_px) and focal_px > 0 else None
