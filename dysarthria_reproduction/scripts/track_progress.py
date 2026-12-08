#!/usr/bin/env python3

import os
import re
import csv
import time
import shutil
import argparse
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]

RESULT_DIRS = [
    ROOT / "results" / "paper_reproduction",
    ROOT / "results" / "svm",
]

FEATURE_DIRS = [
    ROOT / "features" / "wav2vec2_base_960h",
    ROOT / "features" / "distilalhubert",
    ROOT / "features" / "distilALHuBERT",
]

PROCESS_MARKERS = [
    "run_additional_wav2vec2_loso.py",
    "run_complete_paper_reproduction.py",
    "run_svm_loso.py",
    "extract_distil",
]

def heading(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def find_processes():
    found = []

    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue

        try:
            pid = int(proc.name)
            cmd = (proc / "cmdline").read_bytes().replace(
                b"\0", b" "
            ).decode(errors="ignore")

            comm = (proc / "comm").read_text().strip()

            if not comm.startswith("python"):
                continue

            if any(marker in cmd for marker in PROCESS_MARKERS):
                result = subprocess.run(
                    ["ps", "-p", str(pid),
                     "-o", "pid,etime,%cpu,%mem,stat,args"],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    found.append(result.stdout.strip())

        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue

    return found


def gpu_status():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader"
            ],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            print(result.stdout.strip())
        else:
            print("GPU information unavailable")

    except Exception as exc:
        print("GPU check error:", exc)


def feature_status():
    heading("FEATURE EXTRACTION STATUS")

    for folder in FEATURE_DIRS:
        if not folder.exists():
            continue

        print(f"\n{folder.name}")

        mic_dirs = sorted(
            p for p in folder.iterdir()
            if p.is_dir() and re.fullmatch(r"M\d+", p.name, re.I)
        )

        for mic in mic_dirs:
            metadata = mic / "metadata.csv"

            if metadata.exists():
                try:
                    with metadata.open(
                        encoding="utf-8-sig",
                        newline=""
                    ) as f:
                        rows = max(0, sum(1 for _ in csv.reader(f)) - 1)

                    npy_count = len(list(mic.glob("*.npy")))

                    print(
                        f"  {mic.name}: {rows:,} recordings | "
                        f"{npy_count} NPY files"
                    )

                except Exception:
                    print(f"  {mic.name}: metadata present")

            else:
                print(f"  {mic.name}: folder exists, metadata missing")

    distil_exists = any(
        p.exists() for p in FEATURE_DIRS[1:]
    )

    if not distil_exists:
        print("\nDistilALHuBERT feature directory: NOT FOUND")


def classify_result(path):
    full = str(path).lower()

    mic_match = re.search(r"(?<![a-z0-9])m([2-8])(?![a-z0-9])", full)
    layer_match = re.search(r"layer[_-]?(\d+)", full)

    mic = "M" + mic_match.group(1) if mic_match else "Unknown mic"
    layer = "L" + layer_match.group(1) if layer_match else "Unknown layer"

    if "binary" in full or "detection" in full:
        task = "Binary"
    elif "severity" in full:
        task = "Severity"
    else:
        task = "Unknown task"

    return task, mic, layer


def result_status():
    heading("SAVED EXPERIMENT RESULTS")

    all_files = []

    for folder in RESULT_DIRS:
        if folder.exists():
            all_files.extend(
                p for p in folder.rglob("*") if p.is_file()
            )

    print("Total result files:", f"{len(all_files):,}")

    metric_files = [
        p for p in all_files
        if p.suffix.lower() == ".json"
        and "metric" in p.name.lower()
    ]

    prediction_files = [
        p for p in all_files
        if p.suffix.lower() == ".csv"
        and ("prediction" in p.name.lower()
             or "pred" in p.name.lower())
    ]

    print("Metric JSON files:", len(metric_files))
    print("Prediction CSV files:", len(prediction_files))

    completed = set()

    for p in metric_files:
        task, mic, layer = classify_result(p)

        if task != "Unknown task" and mic != "Unknown mic" and layer != "Unknown layer":
            completed.add((task, mic, layer))

    if completed:
        print("\nDetected completed configurations:")
        for task, mic, layer in sorted(completed):
            print(f"  [SAVED] {task:8} {mic:3} {layer}")
    elif metric_files:
        print("\nMetric files found, but configuration names could not be inferred.")
    else:
        print("\nNo metric JSON files detected yet.")

    heading("LATEST GENERATED FILES")

    latest = sorted(
        all_files,
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )[:15]

    if not latest:
        print("No result files found.")
    else:
        for p in latest:
            modified = datetime.fromtimestamp(
                p.stat().st_mtime
            ).strftime("%H:%M:%S")

            print(f"{modified}  {p.relative_to(ROOT)}")


def log_status():
    heading("LATEST LOG FILES")

    logs = []

    for folder in RESULT_DIRS:
        if folder.exists():
            logs.extend(folder.rglob("*.log"))

    logs = sorted(
        logs,
        key=lambda p: p.stat().st_mtime,
        reverse=True
    )[:2]

    if not logs:
        print("No .log files found.")
        return

    for log in logs:
        print(f"\n{log.relative_to(ROOT)}")
        try:
            lines = log.read_text(
                encoding="utf-8",
                errors="ignore"
            ).splitlines()

            for line in lines[-8:]:
                print(" ", line)

        except Exception as exc:
            print("  Cannot read log:", exc)


def show_once():
    os.system("clear")

    print("=" * 75)
    print("UA-SPEECH EXPERIMENT PROGRESS TRACKER")
    print(datetime.now().strftime("%A, %d %B %Y | %H:%M:%S"))
    print("=" * 75)

    heading("ACTIVE EXPERIMENT PROCESSES")

    processes = find_processes()

    if processes:
        for process in processes:
            print(process)
    else:
        print("No matching Python experiment process detected.")

    heading("GPU STATUS")
    gpu_status()

    heading("DISK SPACE")
    usage = shutil.disk_usage(ROOT)

    print(f"Total:     {usage.total / 1024**3:.2f} GB")
    print(f"Used:      {usage.used / 1024**3:.2f} GB")
    print(f"Free:      {usage.free / 1024**3:.2f} GB")

    feature_status()
    result_status()
    log_status()

    print("\n" + "=" * 75)
    print("Refresh interval: 10 seconds | Press CTRL+C to exit tracker")
    print("This tracker does NOT stop or modify your training process.")
    print("=" * 75)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=10)
    args = parser.parse_args()

    try:
        while True:
            show_once()

            if args.once:
                break

            time.sleep(max(3, args.interval))

    except KeyboardInterrupt:
        print("\nTracker closed. Experiment process is unaffected.")


if __name__ == "__main__":
    main()
