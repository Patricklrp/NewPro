#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from degf_utils.sd_feedback_scoring import (
    load_sd_pipeline_for_feedback,
    prepare_sd_feedback_context,
    score_prompts_with_sd_contexts,
)


def _parse_timesteps(value: str) -> List[int]:
    steps = []
    for part in str(value).split(","):
        part = part.strip()
        if part:
            steps.append(int(part))
    if not steps:
        raise ValueError("at least one timestep is required")
    return steps


def _image_path(image_dir: str, image_id: int) -> str:
    return os.path.join(image_dir, f"COCO_val2014_{int(image_id):012d}.jpg")


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _median(xs: Sequence[float]) -> float:
    return float(np.median(np.asarray(xs, dtype=np.float64))) if xs else float("nan")


def _auc_probability(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(pos > neg) + 0.5 * P(tie), where higher MSE is the positive hypothesis."""
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    total = 0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
            total += 1
    return float(wins / total)


def _bootstrap_ci_delta(
    pos: Sequence[float],
    neg: Sequence[float],
    rng: np.random.Generator,
    rounds: int = 2000,
) -> List[float]:
    if not pos or not neg:
        return [float("nan"), float("nan")]
    pos_arr = np.asarray(pos, dtype=np.float64)
    neg_arr = np.asarray(neg, dtype=np.float64)
    deltas = []
    for _ in range(rounds):
        pos_sample = rng.choice(pos_arr, size=len(pos_arr), replace=True)
        neg_sample = rng.choice(neg_arr, size=len(neg_arr), replace=True)
        deltas.append(float(pos_sample.mean() - neg_sample.mean()))
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def _iter_eval_items(sentences: Iterable[Dict], max_sentences: int) -> Iterable[Dict]:
    used = 0
    for sent in sentences:
        hallucinated_pairs = sent.get("mscoco_hallucinated_words") or []
        generated_words = sent.get("mscoco_generated_words") or []
        if not hallucinated_pairs or not generated_words:
            continue
        hallucinated_nodes = {pair[1] for pair in hallucinated_pairs if len(pair) >= 2}
        grounded_nodes = [w for w in generated_words if w not in hallucinated_nodes]
        if not hallucinated_nodes or not grounded_nodes:
            continue
        yield sent
        used += 1
        if max_sentences > 0 and used >= max_sentences:
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chair_result", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--sd_model_path", required=True)
    parser.add_argument("--timesteps", default="800")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max_sentences", type=int, default=0)
    parser.add_argument("--unet_batch_size", type=int, default=0)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    timesteps = _parse_timesteps(args.timesteps)
    with open(args.chair_result, "r") as f:
        chair_data = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = load_sd_pipeline_for_feedback(
        model_path=args.sd_model_path,
        device=device,
        torch_dtype=torch.float16,
    )

    rows: List[Dict] = []
    eval_items = list(_iter_eval_items(chair_data.get("sentences", []), args.max_sentences))
    total = len(eval_items)
    for idx, sent in enumerate(eval_items, start=1):
        image_id = int(sent["image_id"])
        img_path = _image_path(args.image_dir, image_id)
        image = Image.open(img_path).convert("RGB")

        hallucinated_pairs = sent.get("mscoco_hallucinated_words") or []
        hallucinated_nodes = {pair[1] for pair in hallucinated_pairs if len(pair) >= 2}
        generated_nodes = list(dict.fromkeys(sent.get("mscoco_generated_words") or []))
        candidate_nodes = [w for w in generated_nodes if w in hallucinated_nodes or w not in hallucinated_nodes]
        prompts = [f"a photo of {w}" for w in candidate_nodes]

        contexts = [
            prepare_sd_feedback_context(pipe, image, noise_timestep=t, seed=args.seed)
            for t in timesteps
        ]
        scored = score_prompts_with_sd_contexts(
            pipe=pipe,
            contexts=contexts,
            candidate_prompts=prompts,
            unet_batch_size=args.unet_batch_size,
            guidance_scale=args.guidance_scale,
        )
        mse_by_prompt = {row["prompt"]: float(row["mse"]) for row in scored}

        for node in candidate_nodes:
            label = "hallucinated" if node in hallucinated_nodes else "grounded"
            prompt = f"a photo of {node}"
            if prompt not in mse_by_prompt:
                continue
            rows.append(
                {
                    "image_id": image_id,
                    "word": node,
                    "label": label,
                    "mse": mse_by_prompt[prompt],
                    "prompt": prompt,
                    "caption": sent.get("caption", ""),
                }
            )

        if idx == 1 or idx % 20 == 0 or idx == total:
            print(f"[progress] {idx}/{total} images, rows={len(rows)}", flush=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "word", "label", "mse", "prompt", "caption"],
        )
        writer.writeheader()
        writer.writerows(rows)

    pos = [float(r["mse"]) for r in rows if r["label"] == "hallucinated"]
    neg = [float(r["mse"]) for r in rows if r["label"] == "grounded"]

    per_image = defaultdict(lambda: {"hallucinated": [], "grounded": []})
    for r in rows:
        per_image[int(r["image_id"])][r["label"]].append(float(r["mse"]))
    paired_deltas = [
        _mean(v["hallucinated"]) - _mean(v["grounded"])
        for v in per_image.values()
        if v["hallucinated"] and v["grounded"]
    ]
    paired_auc_values = [
        _auc_probability(v["hallucinated"], v["grounded"])
        for v in per_image.values()
        if v["hallucinated"] and v["grounded"]
    ]

    rng = np.random.default_rng(0)
    summary = {
        "chair_result": args.chair_result,
        "sd_model_path": args.sd_model_path,
        "timesteps": timesteps,
        "seed": args.seed,
        "guidance_scale": args.guidance_scale,
        "num_images": len(per_image),
        "num_rows": len(rows),
        "num_hallucinated_words": len(pos),
        "num_grounded_words": len(neg),
        "hallucinated_mse_mean": _mean(pos),
        "grounded_mse_mean": _mean(neg),
        "mean_delta_hallucinated_minus_grounded": _mean(pos) - _mean(neg),
        "mean_delta_bootstrap_ci95": _bootstrap_ci_delta(pos, neg, rng),
        "hallucinated_mse_median": _median(pos),
        "grounded_mse_median": _median(neg),
        "auc_p_hallucinated_mse_greater": _auc_probability(pos, neg),
        "paired_num_images": len(paired_deltas),
        "paired_delta_mean": _mean(paired_deltas),
        "paired_delta_median": _median(paired_deltas),
        "paired_auc_mean": _mean([x for x in paired_auc_values if not math.isnan(x)]),
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
