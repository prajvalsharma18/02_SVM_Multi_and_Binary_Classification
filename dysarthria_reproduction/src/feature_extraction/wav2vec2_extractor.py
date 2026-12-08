from __future__ import annotations

import csv
import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
import torch


MODEL_ID = "facebook/wav2vec2-base-960h"
MODEL_REVISION = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
SAMPLING_RATE = 16000
HIDDEN_SIZE = 768
SELECTED_LAYERS = (1, 4, 7, 12)
MICROPHONES = ("M3", "M5", "M6", "M7")


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def preflight(project_root: Path, log: logging.Logger) -> dict:
    metadata = {
        row["speaker_id"]: row
        for row in read_csv(project_root / "data" / "metadata" / "speaker_metadata.csv")
    }
    manifests = {}
    failures: list[dict] = []

    for mic in MICROPHONES:
        manifest_path = project_root / "data" / "metadata" / f"recording_manifest_{mic}.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Required microphone manifest missing: {manifest_path}")
        rows = read_csv(manifest_path)
        manifests[mic] = rows

        paths = [row["relative_file_path"] for row in rows]
        if len(paths) != len(set(paths)):
            failures.append({"microphone_id": mic, "recording_id": "", "failure_type": "duplicate_paths", "error": "Duplicate relative_file_path values"})

        for row in rows:
            filename = Path(row["relative_file_path"]).name
            recording_id = row["recording_id"]
            if filename.startswith("._"):
                failures.append({"microphone_id": mic, "recording_id": recording_id, "failure_type": "appledouble_artifact", "error": "Filename begins with ._"})
                continue
            if row["microphone_id"] != mic:
                failures.append({"microphone_id": mic, "recording_id": recording_id, "failure_type": "microphone_mismatch", "error": row["microphone_id"]})
                continue
            if row["speaker_id"] not in metadata:
                failures.append({"microphone_id": mic, "recording_id": recording_id, "failure_type": "invalid_speaker", "error": row["speaker_id"]})
                continue

            audio_path = project_root / row["relative_file_path"]
            if not audio_path.exists():
                failures.append({"microphone_id": mic, "recording_id": recording_id, "failure_type": "missing_file", "error": str(audio_path)})
                continue
            try:
                info = sf.info(str(audio_path))
                if info.channels != 1:
                    failures.append({"microphone_id": mic, "recording_id": recording_id, "failure_type": "not_mono", "error": f"channels={info.channels}"})
                if int(info.samplerate) != SAMPLING_RATE:
                    failures.append({"microphone_id": mic, "recording_id": recording_id, "failure_type": "wrong_sample_rate", "error": str(info.samplerate)})
            except Exception as exc:
                failures.append({"microphone_id": mic, "recording_id": recording_id, "failure_type": "unreadable_audio", "error": f"{type(exc).__name__}: {exc}"})

    log.info("Preflight complete: M3=%d M5=%d M6=%d M7=%d failures=%d",
             len(manifests["M3"]), len(manifests["M5"]), len(manifests["M6"]), len(manifests["M7"]), len(failures))
    return {"manifests": manifests, "metadata": metadata, "failures": failures}


def load_waveform(project_root: Path, relative_path: str) -> tuple[np.ndarray, int, float]:
    path = project_root / relative_path
    waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if waveform.ndim != 1:
        raise ValueError(f"Audio is not mono: shape={waveform.shape}")
    if int(sample_rate) != SAMPLING_RATE:
        raise ValueError(f"Unexpected sample rate {sample_rate}; expected {SAMPLING_RATE}")
    duration = float(len(waveform) / float(sample_rate))
    if len(waveform) == 0:
        raise ValueError("Empty waveform")
    if not np.isfinite(waveform).all():
        raise ValueError("Waveform contains non-finite values")
    return waveform, sample_rate, duration


def mean_pool_hidden(hidden: "torch.Tensor", valid_lengths: "torch.Tensor") -> "torch.Tensor":
    batch, time_steps, hidden_size = hidden.shape
    positions = hidden.new_ones((batch, time_steps), dtype=torch.bool)
    positions = positions & (torch.arange(time_steps, device=hidden.device).unsqueeze(0) < valid_lengths.unsqueeze(1))
    mask = positions.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts
