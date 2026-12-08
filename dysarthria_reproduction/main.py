from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import load_config
from src.utils.reproducibility import set_random_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="Dysarthria reproduction project initialization entry point.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "config.yaml"))
    args = parser.parse_args()

    config = load_config(args.config)
    set_random_seed(int(config["reproducibility"]["random_seed"]))

    print("Project initialized. No embedding extraction, LOSO splitting, or model training is performed.")
    print("Audit: .venv/bin/python scripts/audit_dataset.py --raw-directory /absolute/or/configured/path")
    print("Environment: .venv/bin/python scripts/check_environment.py")
    print("Exact model: facebook/wav2vec2-base-960h")
    print("Evaluation protocol: LOSO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
