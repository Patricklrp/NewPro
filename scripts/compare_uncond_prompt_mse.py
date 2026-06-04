#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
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
    timesteps = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not timesteps:
        raise ValueError("at least one timestep is required")
    return timesteps


def _image_path(image_dir: str, image_id: int) -> str:
    return os.path.join(image_dir, f"COCO_val2014_{int(image_id):012d}.jpg")


def _iter_items(sentences: Iterable[Dict], max_images: int) -> Iterable[Dict]:
    used = 0
    for sent in sentences:
        generated_words = list(dict.fromkeys(sent.get("mscoco_generated_words") or []))
        if not generated_words:
            continue
        yield sent
        used += 1
        if max_images > 0 and used >= max_images:
            break


def _safe_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) < 2 or len(ys) < 2:
        return float("nan")
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if float(x.std()) == 0.0 or float(y.std()) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chair_result", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--sd_model_path", required=True)
    parser.add_argument("--timesteps", default="800")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max_images", type=int, default=50)
    parser.add_argument("--unet_batch_size", type=int, default=0)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--empty_prompt", type=str, default="")
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    timesteps = _parse_timesteps(args.timesteps)
    with open(args.chair_result, "r") as f:
        chair_data = json.load(f)
    items = list(_iter_items(chair_data.get("sentences", []), args.max_images))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = load_sd_pipeline_for_feedback(
        model_path=args.sd_model_path,
        device=device,
        torch_dtype=torch.float16,
    )

    rows: List[Dict] = []
    for idx, sent in enumerate(items, start=1):
        image_id = int(sent["image_id"])
        image = Image.open(_image_path(args.image_dir, image_id)).convert("RGB")
        generated_words = list(dict.fromkeys(sent.get("mscoco_generated_words") or []))
        prompt_texts = [f"a photo of {word}" for word in generated_words]
        candidate_prompts = [args.empty_prompt] + prompt_texts

        contexts = [
            prepare_sd_feedback_context(pipe, image, noise_timestep=t, seed=args.seed)
            for t in timesteps
        ]
        scored = score_prompts_with_sd_contexts(
            pipe=pipe,
            contexts=contexts,
            candidate_prompts=candidate_prompts,
            unet_batch_size=args.unet_batch_size,
            guidance_scale=args.guidance_scale,
        )
        mse_by_prompt = {row["prompt"]: float(row["mse"]) for row in scored}
        uncond_mse = mse_by_prompt[args.empty_prompt]
        prompt_mses = [mse_by_prompt[prompt] for prompt in prompt_texts if prompt in mse_by_prompt]
        prompt_mean = float(np.mean(prompt_mses))
        prompt_std = float(np.std(prompt_mses))

        rows.append(
            {
                "image_id": image_id,
                "num_prompts": len(prompt_mses),
                "uncond_mse": uncond_mse,
                "prompt_mean_mse": prompt_mean,
                "prompt_std_mse": prompt_std,
                "uncond_minus_prompt_mean": uncond_mse - prompt_mean,
                "prompt_min_mse": float(np.min(prompt_mses)),
                "prompt_max_mse": float(np.max(prompt_mses)),
                "prompt_range_mse": float(np.max(prompt_mses) - np.min(prompt_mses)),
                "caption": sent.get("caption", ""),
                "generated_words": "|".join(generated_words),
            }
        )

        if idx == 1 or idx % 10 == 0 or idx == len(items):
            print(f"[progress] {idx}/{len(items)}", flush=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "num_prompts",
                "uncond_mse",
                "prompt_mean_mse",
                "prompt_std_mse",
                "uncond_minus_prompt_mean",
                "prompt_min_mse",
                "prompt_max_mse",
                "prompt_range_mse",
                "caption",
                "generated_words",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    uncond = [float(r["uncond_mse"]) for r in rows]
    prompt_mean = [float(r["prompt_mean_mse"]) for r in rows]
    prompt_std = [float(r["prompt_std_mse"]) for r in rows]
    diffs = [float(r["uncond_minus_prompt_mean"]) for r in rows]
    ranges = [float(r["prompt_range_mse"]) for r in rows]
    summary = {
        "chair_result": args.chair_result,
        "sd_model_path": args.sd_model_path,
        "timesteps": timesteps,
        "seed": args.seed,
        "guidance_scale": args.guidance_scale,
        "empty_prompt": args.empty_prompt,
        "num_images": len(rows),
        "uncond_mse_mean": float(np.mean(uncond)),
        "prompt_mean_mse_mean": float(np.mean(prompt_mean)),
        "uncond_minus_prompt_mean_mean": float(np.mean(diffs)),
        "uncond_minus_prompt_mean_median": float(np.median(diffs)),
        "abs_uncond_minus_prompt_mean_mean": float(np.mean(np.abs(diffs))),
        "prompt_std_mse_mean": float(np.mean(prompt_std)),
        "prompt_range_mse_mean": float(np.mean(ranges)),
        "corr_uncond_prompt_mean": _safe_corr(uncond, prompt_mean),
        "corr_uncond_prompt_std": _safe_corr(uncond, prompt_std),
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
