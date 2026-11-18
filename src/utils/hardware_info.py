"""
Hardware and environment inspection utility for pothole detection project.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path
import torch
import ultralytics
import transformers


def get_hardware_info() -> dict:
    info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_memory_gb": None,
        "cpu_count": os.cpu_count(),
    }

    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    return info


def save_environment_report(output_path: str | Path = "results/environment_report.json") -> dict:
    info = get_hardware_info()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(info, f, indent=4)
    return info


if __name__ == "__main__":
    report = save_environment_report()
    print("Environment report generated:", json.dumps(report, indent=2))
