#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from degf_utils.clip_text_risk import (
    load_clip_risk_bundle,
    prepare_clip_image_feature,
    score_text_grounding_risk,
)


def extract_pope_object_phrase(question):
    text = str(question).strip().rstrip("?")
    match = re.search(r"\b(?:a|an|the)\s+(.+?)\s+in\s+the\s+image\b", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match = re.search(r"\bthere\s+(?:is|are)\s+(.+?)\s+in\s+the\s+image\b", text, flags=re.IGNORECASE)
    if match:
        phrase = match.group(1).strip()
        phrase = re.sub(r"^(?:a|an|the)\s+", "", phrase, flags=re.IGNORECASE)
        return phrase
    return ""


def load_rows(pope_path, data_path):
    rows = []
    with open(pope_path, "r") as f:
        for line in f:
            item = json.loads(line)
            label = 0 if item["label"] == "no" else 1
            rows.append(
                {
                    "image_path": os.path.join(data_path, item["image"]),
                    "question": item["text"],
                    "phrase": extract_pope_object_phrase(item["text"]),
                    "label": label,
                }
            )
    return rows


def metrics(preds, labels):
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    acc = (tp + tn) / max(len(labels), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    yes_ratio = sum(preds) / max(len(preds), 1)
    return {
        "acc": acc * 100,
        "precision": precision * 100,
        "recall": recall * 100,
        "f1": f1 * 100,
        "yes_ratio": yes_ratio * 100,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pope_root", default="/home/ciram25-liurp/dataset/POPE/coco")
    parser.add_argument("--data_path", default="/home/ciram25-liurp/dataset/coco/val2014")
    parser.add_argument("--clip_model_path", default="/home/ciram25-liurp/models/clip-vit-base-patch32")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="analysis/pope_clip_object_risk/summary.json")
    parser.add_argument("--threshold_min", type=float, default=0.65)
    parser.add_argument("--threshold_max", type=float, default=0.90)
    parser.add_argument("--threshold_step", type=float, default=0.005)
    args = parser.parse_args()

    bundle = load_clip_risk_bundle(args.clip_model_path, device=args.device)
    image_feature_cache = {}
    summary = {}

    for split in ("random", "popular", "adversarial"):
        rows = load_rows(os.path.join(args.pope_root, f"coco_pope_{split}.json"), args.data_path)
        risks = []
        labels = []
        by_label = defaultdict(list)
        for idx, row in enumerate(rows, 1):
            image_path = row["image_path"]
            image_feature = image_feature_cache.get(image_path)
            if image_feature is None:
                image = Image.open(image_path).convert("RGB")
                image_feature = prepare_clip_image_feature(bundle, image)
                image_feature_cache[image_path] = image_feature
            risk = score_text_grounding_risk(bundle, image_feature, row["phrase"])
            risks.append(float(risk))
            labels.append(int(row["label"]))
            by_label[int(row["label"])].append(float(risk))
            if idx % 500 == 0:
                print(f"[{split}] {idx}/{len(rows)}")

        best = None
        thresholds = np.arange(args.threshold_min, args.threshold_max + 1e-12, args.threshold_step)
        for thr in thresholds:
            preds = [0 if r >= float(thr) else 1 for r in risks]
            m = metrics(preds, labels)
            row = {"threshold": round(float(thr), 4), **{k: round(v, 3) for k, v in m.items()}}
            if best is None or row["acc"] > best["acc"]:
                best = row
        summary[split] = {
            "n": len(rows),
            "risk_yes_mean": float(np.mean(by_label[1])),
            "risk_no_mean": float(np.mean(by_label[0])),
            "risk_yes_median": float(np.median(by_label[1])),
            "risk_no_median": float(np.median(by_label[0])),
            "best_threshold_by_acc": best,
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
