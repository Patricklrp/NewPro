#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from diffusers.models.attention_processor import Attention
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from degf_utils.sd_feedback_scoring import (  # noqa: E402
    _encode_prompts,
    load_sd_pipeline_for_feedback,
    prepare_sd_feedback_context,
)


class CrossAttentionCaptureProcessor:
    def __init__(self, store: List[torch.Tensor], target_token_indices: Sequence[int]):
        self.store = store
        self.target_token_indices = [int(i) for i in target_token_indices]

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        is_cross = encoder_hidden_states is not None
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)
        if is_cross and self.target_token_indices:
            token_indices = [i for i in self.target_token_indices if i < attention_probs.shape[-1]]
            if token_indices:
                target_map = attention_probs[:, :, token_indices].sum(dim=-1).detach().float().cpu()
                self.store.append(target_map)

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        return hidden_states / attn.rescale_output_factor


def _parse_timesteps(value: str) -> List[int]:
    timesteps = [int(x.strip()) for x in str(value).split(",") if x.strip()]
    if not timesteps:
        raise ValueError("at least one timestep is required")
    return timesteps


def _image_path(image_dir: str, image_id: int) -> str:
    return os.path.join(image_dir, f"COCO_val2014_{int(image_id):012d}.jpg")


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _median(xs: Sequence[float]) -> float:
    return float(np.median(np.asarray(xs, dtype=np.float64))) if xs else float("nan")


def _auc_probability(pos: Sequence[float], neg: Sequence[float]) -> float:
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


def _iter_eval_items(sentences: Iterable[Dict[str, Any]], max_sentences: int) -> Iterable[Dict[str, Any]]:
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


def _find_subsequence(xs: Sequence[int], ys: Sequence[int]) -> List[int]:
    if not ys:
        return []
    for start in range(0, len(xs) - len(ys) + 1):
        if list(xs[start : start + len(ys)]) == list(ys):
            return list(range(start, start + len(ys)))
    return []


def _target_token_indices(pipe: Any, prompt: str, word: str) -> List[int]:
    prompt_ids = pipe.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids[0].tolist()
    word_ids = pipe.tokenizer(word, add_special_tokens=False).input_ids
    found = _find_subsequence(prompt_ids, word_ids)
    if found:
        return found

    # CLIP BPE can encode a word differently with context; token text fallback is useful for phrases.
    tokens = pipe.tokenizer.convert_ids_to_tokens(prompt_ids)
    pieces = [p.lower().replace("</w>", "") for p in tokens]
    wanted = [p for p in word.lower().replace("-", " ").split() if p]
    matched = []
    for idx, piece in enumerate(pieces):
        if piece in wanted:
            matched.append(idx)
    return matched


def _summarize_attention_maps(maps: Sequence[torch.Tensor]) -> Dict[str, float]:
    if not maps:
        return {
            "attn_mass": float("nan"),
            "attn_peak": float("nan"),
            "attn_focus": float("nan"),
            "attn_top10_mass": float("nan"),
            "attn_layer_std": float("nan"),
            "num_cross_layers": 0,
        }

    masses = []
    peaks = []
    focuses = []
    top10s = []
    for tensor in maps:
        # tensor: [heads, spatial_tokens], already summed over target text tokens.
        attn_map = tensor.mean(dim=0)
        masses.append(float(attn_map.mean().item()))
        peaks.append(float(attn_map.max().item()))

        denom = float(attn_map.sum().item())
        if denom <= 0:
            focuses.append(float("nan"))
            top10s.append(float("nan"))
            continue
        prob = (attn_map / denom).double()
        entropy = float(-(prob * torch.log(prob.clamp_min(1e-12))).sum().item())
        max_entropy = math.log(max(int(prob.numel()), 2))
        focuses.append(float(1.0 - entropy / max_entropy))
        k = max(1, int(math.ceil(0.1 * prob.numel())))
        top10s.append(float(torch.topk(prob, k=k).values.sum().item()))

    return {
        "attn_mass": _mean(masses),
        "attn_peak": _mean(peaks),
        "attn_focus": _mean([x for x in focuses if not math.isnan(x)]),
        "attn_top10_mass": _mean([x for x in top10s if not math.isnan(x)]),
        "attn_layer_std": float(np.std(np.asarray(masses, dtype=np.float64))) if masses else float("nan"),
        "num_cross_layers": len(maps),
    }


def _score_prompt_attention(
    pipe: Any,
    context: Dict[str, Any],
    prompt: str,
    target_indices: Sequence[int],
) -> Dict[str, float]:
    store: List[torch.Tensor] = []
    original_processors = dict(pipe.unet.attn_processors)
    processor = CrossAttentionCaptureProcessor(store, target_indices)
    pipe.unet.set_attn_processor({name: processor for name in original_processors})
    try:
        prompt_embeds = _encode_prompts(pipe, [prompt], device=context["zt"].device)
        with torch.no_grad():
            pipe.unet(
                context["zt"],
                context["timestep"],
                encoder_hidden_states=prompt_embeds,
                return_dict=True,
            )
    finally:
        pipe.unet.set_attn_processor(original_processors)
    return _summarize_attention_maps(store)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chair_result", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--sd_model_path", required=True)
    parser.add_argument("--timesteps", default="800")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max_sentences", type=int, default=0)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    with open(args.chair_result, "r") as f:
        chair_data = json.load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = load_sd_pipeline_for_feedback(
        model_path=args.sd_model_path,
        device=device,
        torch_dtype=torch.float16,
    )

    rows: List[Dict[str, Any]] = []
    timesteps = _parse_timesteps(args.timesteps)
    eval_items = list(_iter_eval_items(chair_data.get("sentences", []), args.max_sentences))
    total = len(eval_items)
    for idx, sent in enumerate(eval_items, start=1):
        image_id = int(sent["image_id"])
        image = Image.open(_image_path(args.image_dir, image_id)).convert("RGB")
        hallucinated_nodes = {
            pair[1] for pair in (sent.get("mscoco_hallucinated_words") or []) if len(pair) >= 2
        }
        generated_nodes = list(dict.fromkeys(sent.get("mscoco_generated_words") or []))

        contexts = [prepare_sd_feedback_context(pipe, image, noise_timestep=t, seed=args.seed) for t in timesteps]
        for node in generated_nodes:
            prompt = f"a photo of {node}"
            target_indices = _target_token_indices(pipe, prompt, node)
            if not target_indices:
                continue
            per_step = [_score_prompt_attention(pipe, context, prompt, target_indices) for context in contexts]
            row = {
                "image_id": image_id,
                "word": node,
                "label": "hallucinated" if node in hallucinated_nodes else "grounded",
                "prompt": prompt,
                "target_token_indices": " ".join(str(i) for i in target_indices),
                "caption": sent.get("caption", ""),
            }
            for key in ["attn_mass", "attn_peak", "attn_focus", "attn_top10_mass", "attn_layer_std"]:
                row[key] = _mean([float(x[key]) for x in per_step if not math.isnan(float(x[key]))])
            row["num_cross_layers"] = int(max(x["num_cross_layers"] for x in per_step))
            rows.append(row)

        if idx == 1 or idx % 10 == 0 or idx == total:
            print(f"[progress] {idx}/{total} images, rows={len(rows)}", flush=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "word",
        "label",
        "attn_mass",
        "attn_peak",
        "attn_focus",
        "attn_top10_mass",
        "attn_layer_std",
        "num_cross_layers",
        "target_token_indices",
        "prompt",
        "caption",
    ]
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    metrics: Dict[str, Any] = {
        "chair_result": args.chair_result,
        "sd_model_path": args.sd_model_path,
        "timesteps": timesteps,
        "seed": args.seed,
        "num_rows": len(rows),
    }
    rng = np.random.default_rng(0)
    for key in ["attn_mass", "attn_peak", "attn_focus", "attn_top10_mass", "attn_layer_std"]:
        hall = [float(r[key]) for r in rows if r["label"] == "hallucinated" and not math.isnan(float(r[key]))]
        grd = [float(r[key]) for r in rows if r["label"] == "grounded" and not math.isnan(float(r[key]))]
        metrics[f"hallucinated_{key}_mean"] = _mean(hall)
        metrics[f"grounded_{key}_mean"] = _mean(grd)
        metrics[f"delta_grounded_minus_hallucinated_{key}"] = _mean(grd) - _mean(hall)
        metrics[f"delta_ci95_grounded_minus_hallucinated_{key}"] = _bootstrap_ci_delta(grd, hall, rng)
        metrics[f"auc_p_grounded_{key}_greater"] = _auc_probability(grd, hall)

    per_image = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per_image[int(r["image_id"])][r["label"]].append(r)
    for key in ["attn_mass", "attn_peak", "attn_focus", "attn_top10_mass", "attn_layer_std"]:
        paired = []
        aucs = []
        for labels in per_image.values():
            hall = [float(r[key]) for r in labels["hallucinated"] if not math.isnan(float(r[key]))]
            grd = [float(r[key]) for r in labels["grounded"] if not math.isnan(float(r[key]))]
            if hall and grd:
                paired.append(_mean(grd) - _mean(hall))
                aucs.append(_auc_probability(grd, hall))
        metrics[f"paired_delta_grounded_minus_hallucinated_{key}_mean"] = _mean(paired)
        metrics[f"paired_auc_p_grounded_{key}_greater_mean"] = _mean([x for x in aucs if not math.isnan(x)])

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
