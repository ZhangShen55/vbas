"""为 NVIDIA 计算进程列表设置可辨认的角色和实例名称。"""

import logging
import os
import re


def name_gpu_process(role: str, instance_id: str) -> None:
    try:
        from setproctitle import setproctitle
    except ImportError:
        logging.getLogger(__name__).warning("setproctitle missing; GPU process name is unavailable")
        return

    # 区分同一张卡上的基础检测和增强进程，便于监控各实例的显存占用。
    label = os.environ.get("VBAS_PROCESS_INSTANCE_LABEL") or instance_id
    safe_label = re.sub(r"[^a-zA-Z0-9_.-]", "-", label).strip("-")
    setproctitle(f"{role}-{safe_label or os.getpid()}")
