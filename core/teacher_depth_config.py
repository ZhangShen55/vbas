"""在导入和初始化 CUDA 前读取教师增强配置。"""

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Mapping

from .config_loader import load_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "model/teacher-depth.manifest.json"
GPU_UUID = re.compile(r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}")


def config_path() -> Path:
    return Path(os.getenv("CONFIG_PATH", PROJECT_ROOT / "config.toml")).resolve()


@dataclass(frozen=True)
class TeacherDepthConfig:
    enabled: bool = False
    manifest: Path = DEFAULT_MANIFEST
    device: str = ""
    instance_id: str = "vbas-8981"
    error: str | None = None

    def child_environment(self, parent: Mapping[str, str] | None = None) -> dict[str, str]:
        # 默认沿用 VBAS 实例的 GPU 绑定，显式指定后仅覆盖子进程的环境变量。
        environment = dict(os.environ if parent is None else parent)
        if self.device:
            environment["CUDA_VISIBLE_DEVICES"] = self.device
        return environment


def load_teacher_depth_config(path: str | Path | None = None) -> TeacherDepthConfig:
    path = Path(path) if path is not None else config_path()
    data = load_config(str(path))
    instance = data.get("VBAS", {})
    instance_id = str(instance.get("InstanceId", "vbas-8981")) if isinstance(instance, dict) else "vbas-8981"
    section = data.get("TeacherDepth", {})
    if not isinstance(section, dict) or type(section.get("Enabled", False)) is not bool:
        return TeacherDepthConfig(instance_id=instance_id, error="TeacherDepth.Enabled must be a boolean")
    if not section.get("Enabled", False):
        return TeacherDepthConfig(instance_id=instance_id)

    manifest = section.get("Manifest", str(DEFAULT_MANIFEST))
    device = section.get("Device", "")
    if not isinstance(manifest, str) or not manifest.strip() or "\0" in manifest:
        return TeacherDepthConfig(enabled=True, instance_id=instance_id, error="TeacherDepth.Manifest must be a path")
    if not isinstance(device, str) or (device and not GPU_UUID.fullmatch(device)):
        return TeacherDepthConfig(enabled=True, instance_id=instance_id, error="TeacherDepth.Device must be a GPU UUID")
    return TeacherDepthConfig(
        enabled=True, manifest=PROJECT_ROOT / Path(manifest).expanduser(),
        device=device, instance_id=instance_id,
    )
