#!/usr/bin/env python3
import argparse
import glob
import json
import os
import re
from pathlib import Path


COFI_TARGETS = {
    "chair_chairs": 18.1,
    "chair_chairi": 6.1,
    "chair_recall": 65.2,
    "chair_length": 55.7,
    "pope_random_acc": 90.33,
    "pope_popular_acc": 87.67,
    "pope_adversarial_acc": 81.67,
}


def load_chair(result_path: str):
    if not result_path or not os.path.exists(result_path):
        return {}
    with open(result_path, "r") as f:
        data = json.load(f)
    metrics = data.get("overall_metrics", {})
    if not metrics:
        return {}
    return {
        "CHAIRs": round(float(metrics.get("CHAIRs", 0.0)) * 100, 3),
        "CHAIRi": round(float(metrics.get("CHAIRi", 0.0)) * 100, 3),
        "Recall": round(float(metrics.get("Recall", 0.0)) * 100, 3),
        "Length": round(float(metrics.get("Len", metrics.get("Length", 0.0))) * 100, 3),
    }


def load_pope(log_path: str):
    if not log_path or not os.path.exists(log_path):
        return {}
    text = Path(log_path).read_text(errors="ignore")
    matches = re.findall(
        r"acc: ([0-9.]+), precision: ([0-9.]+), recall: ([0-9.]+), f1: ([0-9.]+), yes_ratio: ([0-9.]+)",
        text,
    )
    if not matches:
        return {}
    acc, precision, recall, f1, yes_ratio = matches[-1]
    return {
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "yes_ratio": float(yes_ratio),
    }


def find_latest_pope_logs(run_dir: str):
    logs = {}
    for split in ("random", "popular", "adversarial"):
        candidates = sorted(glob.glob(os.path.join(run_dir, f"pope_{split}*.log")))
        if candidates:
            logs[split] = candidates[-1]
    return logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--chair_result", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    summary = {
        "run_dir": args.run_dir,
        "cofi_targets": COFI_TARGETS,
        "chair": load_chair(args.chair_result),
        "pope": {},
    }
    for split, log_path in find_latest_pope_logs(args.run_dir).items():
        summary["pope"][split] = load_pope(log_path)
        summary["pope"][split]["log_path"] = log_path

    verdict = {}
    chair = summary["chair"]
    if chair:
        verdict["chair_chairs_beats_cofi"] = chair.get("CHAIRs", 1e9) < COFI_TARGETS["chair_chairs"]
        verdict["chair_chairi_beats_cofi"] = chair.get("CHAIRi", 1e9) <= COFI_TARGETS["chair_chairi"]
        verdict["chair_recall_beats_cofi"] = chair.get("Recall", -1.0) >= COFI_TARGETS["chair_recall"]
        verdict["chair_length_beats_cofi"] = chair.get("Length", -1.0) >= COFI_TARGETS["chair_length"]
    for split in ("random", "popular", "adversarial"):
        metrics = summary["pope"].get(split, {})
        if metrics:
            verdict[f"pope_{split}_acc_beats_cofi"] = metrics.get("acc", -1.0) > COFI_TARGETS[f"pope_{split}_acc"]
    summary["verdict"] = verdict

    out = args.out or os.path.join(args.run_dir, "summary.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
