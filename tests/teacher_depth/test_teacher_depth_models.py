import base64
import io
import json
import math

import cv2
import numpy as np
import pytest
from PIL import Image

from core.engine_artifacts import sha256
from core.teacher_depth_assets import (
    DEFAULT_FILES, PIPELINE_VERSION, PILOT_RUNTIME, PREPROCESS, PROTOCOL_VERSION, ManifestError,
    focal_from_jpeg, load_manifest, tensor_description,
)
from services.teacher_depth_models import (
    StageError, TeacherDepthModels, _clip_box, _sample_depth, _select_person,
)


@pytest.fixture
def release(tmp_path):
    # 模拟资产用于独立验证清单、散列和张量契约。
    artifacts = {}
    for role in DEFAULT_FILES:
        checkpoint = tmp_path / role
        checkpoint.write_bytes(role.encode())
        artifacts[role] = {
            'path': role, 'bytes': checkpoint.stat().st_size, 'sha256': sha256(checkpoint),
            'tensors': tensor_description(role),
            'upstream': 'test', 'license': 'test', 'license_scope': 'test',
        }
    manifest = {
        'pipeline_version': PIPELINE_VERSION, 'protocol_version': PROTOCOL_VERSION,
        'runtime': PILOT_RUNTIME, 'preprocess': PREPROCESS, 'artifacts': artifacts,
    }
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(manifest))
    return path, manifest


def test_manifest_validates_assets_independently(release, tmp_path):
    path, _ = release
    result = load_manifest(path)
    assert set(result.artifacts) == set(DEFAULT_FILES)
    assert result.artifact_errors == {}

    (tmp_path / 'focal').write_bytes(b'xxxxx')
    (tmp_path / 'depth').unlink()
    result = load_manifest(path)
    assert set(result.artifacts) == {'segmentation'}
    assert 'SHA-256' in result.artifact_errors['focal']
    assert 'regular file' in result.artifact_errors['depth']


def test_manifest_rejects_directory_escape_and_binding_changes(release, tmp_path):
    path, manifest = release
    outside = tmp_path.parent / f'{tmp_path.name}-outside'
    outside.write_bytes(b'focal')
    (tmp_path / 'focal').unlink()
    (tmp_path / 'focal').symlink_to(outside)
    manifest['artifacts']['depth']['tensors'][0]['dtype'] = 'float16'
    manifest['artifacts']['segmentation']['path'] = '../segmentation'
    path.write_text(json.dumps(manifest))
    result = load_manifest(path)
    assert result.artifacts == {}
    assert 'regular file' in result.artifact_errors['focal']
    assert 'tensor contract' in result.artifact_errors['depth']
    assert 'relative' in result.artifact_errors['segmentation']


@pytest.mark.parametrize('field,value', [
    ('protocol_version', 2), ('protocol_version', True), ('runtime', {}),
    ('pipeline_version', 'invalid version'), ('preprocess', {}),
])
def test_invalid_manifest_release_stops_before_asset_resolution(release, field, value):
    path, manifest = release
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ManifestError):
        load_manifest(path)


def test_full_mask_and_depth_anchor_aligned_to_original():
    box = _clip_box({'X': -5, 'Y': 20, 'Width': 85, 'Height': 105}, 90, 120)
    probability = np.full((100, 80), 0.01, dtype=np.float32)
    probability[5:96, 20:58] = 0.96
    mask = _select_person(probability, box)
    result, payload = TeacherDepthModels.encode_mask(mask, 2 * 1024 ** 2)
    png = cv2.imdecode(np.frombuffer(base64.b64decode(payload), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert result['MaskBox'] == {'X': 0, 'Y': 20, 'Width': 80, 'Height': 100}
    assert png.shape == (100, 80)
    assert set(np.unique(png)) == {0, 255}
    assert png[90, 37] == 255

    z = np.full(probability.shape, 3.25, dtype=np.float32)
    depth, point, count = _sample_depth(mask, z)
    assert depth == 3.25
    assert png[point['Y'] - box[1], point['X'] - box[0]] == 255
    assert 20 < point['Y'] < 81
    assert count > 0
    with pytest.raises(StageError, match='mask_response_limit'):
        TeacherDepthModels.encode_mask(mask, 3)
    assert _sample_depth(mask, z)[0] == 3.25


def test_person_selection_and_depth_can_fail_independently():
    box = (0, 0, 80, 100)
    probability = np.zeros((100, 80), dtype=np.float32)
    with pytest.raises(StageError, match='insufficient_person_mask'):
        _select_person(probability, box)
    probability[6:94, 6:29] = probability[6:94, 48:71] = 0.9
    with pytest.raises(StageError, match='competing_person_regions'):
        _select_person(probability, box)
    probability[:, 40:] = 0
    mask = _select_person(probability, box)
    z = np.zeros_like(probability)
    with pytest.raises(StageError, match='no_confident_interior_body_pixel'):
        _sample_depth(mask, z)
    z[:] = 1 + np.arange(80, dtype=np.float32) * 0.5
    with pytest.raises(StageError, match='interior_depth_discontinuity'):
        _sample_depth(mask, z)
    assert TeacherDepthModels.encode_mask(mask, 4096)[0]['Status'] == 'ok'


def test_png_encoding_failure_does_not_modify_internal_mask(monkeypatch):
    probability = np.full((100, 80), 0.95, dtype=np.float32)
    mask = _select_person(probability, (0, 0, 80, 100))
    monkeypatch.setattr(cv2, 'imencode', lambda *args: (False, None))
    with pytest.raises(StageError, match='mask_encoding_failed'):
        TeacherDepthModels.encode_mask(mask, 4096)
    assert _sample_depth(mask, np.full_like(probability, 5.0))[0] == 5


def jpeg(width, height, orientation, focal):
    output = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = orientation
    if focal is not None:
        exif[0x8769] = {0xa405: focal}
    Image.new('RGB', (width, height)).save(output, format='JPEG', exif=exif)
    return output.getvalue()


def test_bounded_exif_uses_decoded_orientation_and_geometry():
    data = jpeg(120, 80, 6, 50)
    focal = focal_from_jpeg(data, 80, 120)
    assert focal == pytest.approx(50 * math.hypot(120, 80) / math.hypot(36, 24))
    assert focal_from_jpeg(data, 120, 80) is None
    assert focal_from_jpeg(jpeg(120, 80, 1, None), 120, 80) is None
    assert focal_from_jpeg(jpeg(120, 80, 1, 0), 120, 80) is None
    assert focal_from_jpeg(data[:16], 80, 120) is None
    assert focal_from_jpeg(b'not a JPEG', 80, 120) is None
