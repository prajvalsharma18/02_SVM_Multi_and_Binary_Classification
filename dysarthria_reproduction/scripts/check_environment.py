from __future__ import annotations

import importlib.metadata as metadata
import json
import platform
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging_config import configure_logging


def package_version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def main() -> int:
    report = {
        "python_version": platform.python_version(),
        "pytorch_version": package_version("torch"),
        "transformers_version": package_version("transformers"),
        "torchaudio_version": package_version("torchaudio"),
        "operating_system": platform.platform(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_memory_bytes": None,
        "disk_free_bytes": shutil.disk_usage(PROJECT_ROOT).free,
        "model_id": "facebook/wav2vec2-base-960h",
        "model_revision": "main",
        "known_remote_commit_sha": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        "downloaded_revision": None,
        "commit_sha": None,
        "model_status": "not_downloaded",
    }

    try:
        import torch
        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            report["gpu_name"] = torch.cuda.get_device_name(0)
            report["gpu_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except Exception as exc:
        report["torch_runtime_error"] = f"{type(exc).__name__}: {exc}"

    output_dir = PROJECT_ROOT / "results" / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "environment_check.json"
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    logger = configure_logging("INFO", PROJECT_ROOT / "logs")
    logger.info("Environment check written to %s", output_path)
    logger.info("Python=%s PyTorch=%s Transformers=%s Torchaudio=%s CUDA=%s",
                report["python_version"], report["transformers_version"],
                report["pytorch_version"], report["torchaudio_version"],
                report["cuda_available"])

    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"Environment report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
