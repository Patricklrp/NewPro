import copy
import inspect
import json
import math
import os
import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist
from torch import nn

from transformers.generation.logits_process import (
    LogitsProcessorList,
)
from transformers.generation.stopping_criteria import (
    StoppingCriteria,
    StoppingCriteriaList,
    validate_stopping_criteria,
)
import transformers
from transformers.generation.utils import SampleOutput


_QUANTIFIER_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "some", "many", "much", "few", "several",
    "all", "each", "every", "any", "both", "either", "neither", "another", "other", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten",
}
_COMMON_ADJECTIVES = {
    "red", "green", "blue", "yellow", "white", "black", "gray", "brown", "orange", "pink", "purple",
    "small", "large", "big", "tiny", "young", "old", "new", "wooden", "metal", "plastic", "glass",
}
_ADJECTIVE_SUFFIXES = ("y", "ive", "ous", "ful", "less", "al", "ic", "ish", "ary", "ate", "ed", "ing")
_NON_NOUN_STOPWORDS = {
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "have", "has", "had",
    "to", "for", "from", "with", "without", "by", "on", "in", "at", "into", "onto", "over", "under", "after",
    "before", "while", "because", "if", "then", "than", "as", "or", "but", "so", "very",
}

_DEFAULT_CLIP_MODEL_PATH = "/home/ciram25-liurp/models/clip-vit-base-patch32"


def _decode_single_token(tokenizer: Any, token_id: int) -> str:
    if tokenizer is None:
        return ""
    try:
        return tokenizer.decode([token_id], skip_special_tokens=True)
    except Exception:
        return ""


def _get_runtime_context(model: Any) -> Dict[str, Any]:
    ctx = getattr(model, "_degf_runtime_context", None)
    if not isinstance(ctx, dict):
        ctx = {}
        setattr(model, "_degf_runtime_context", ctx)
    return ctx


def _get_degf_option(model: Any, model_kwargs: Dict[str, Any], key: str, default: Any) -> Any:
    if key in model_kwargs:
        return model_kwargs[key]

    ctx = _get_runtime_context(model)
    if key in ctx:
        return ctx[key]

    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is not None and hasattr(gen_cfg, key):
        return getattr(gen_cfg, key)

    return default


def _parse_sd_timesteps(model: Any, model_kwargs: Dict[str, Any]) -> List[int]:
    raw_timesteps = _get_degf_option(model, model_kwargs, "degf_sd_timesteps", None)
    if raw_timesteps is None or raw_timesteps == "":
        return [int(_get_degf_option(model, model_kwargs, "degf_sd_timestep", 500))]

    if isinstance(raw_timesteps, str):
        parts = [p.strip() for p in raw_timesteps.split(",")]
        timesteps = [int(p) for p in parts if p]
    elif isinstance(raw_timesteps, (list, tuple)):
        timesteps = [int(p) for p in raw_timesteps]
    else:
        timesteps = [int(raw_timesteps)]

    return timesteps or [int(_get_degf_option(model, model_kwargs, "degf_sd_timestep", 500))]


def _token_to_candidate_phrase(token_text: str) -> str:
    normalized = _normalize_piece(token_text)
    if not normalized:
        return ""
    cleaned = normalized.lower().strip("\"'`()[]{}")
    cleaned = cleaned.strip("\.,;:!?")
    if not cleaned or not any(ch.isalpha() for ch in cleaned):
        return ""
    return cleaned


def _compute_clip_grounding_risk_for_phrase(
    model: Any,
    model_kwargs: Dict[str, Any],
    phrase: str,
) -> Optional[float]:
    if not phrase:
        return None

    raw_image = _get_degf_option(model, model_kwargs, "degf_raw_image", None)
    if raw_image is None:
        return None

    runtime_ctx = _get_runtime_context(model)
    clip_bundle = _get_degf_option(model, model_kwargs, "degf_clip_bundle", None)

    if clip_bundle is None:
        clip_bundle = runtime_ctx.get("degf_clip_bundle_fallback")

    if clip_bundle is None:
        from degf_utils.clip_text_risk import load_clip_risk_bundle

        clip_model_path = _get_degf_option(model, model_kwargs, "degf_clip_model_path", _DEFAULT_CLIP_MODEL_PATH)
        clip_device = _get_degf_option(model, model_kwargs, "degf_clip_device", "cuda")
        clip_bundle = load_clip_risk_bundle(model_path=clip_model_path, device=clip_device)
        runtime_ctx["degf_clip_bundle_fallback"] = clip_bundle

    local_verify = bool(_get_degf_option(model, model_kwargs, "degf_clip_local_verify", False))
    local_grid = max(1, int(_get_degf_option(model, model_kwargs, "degf_clip_local_grid", 2)))
    include_center = bool(_get_degf_option(model, model_kwargs, "degf_clip_local_include_center", True))

    image_cache_key = id(raw_image)
    image_feature = runtime_ctx.get("degf_clip_image_feature", None)
    image_feature_key = runtime_ctx.get("degf_clip_image_feature_key", None)

    if image_feature is None or image_cache_key != image_feature_key:
        from degf_utils.clip_text_risk import prepare_clip_image_feature

        image_feature = prepare_clip_image_feature(clip_bundle, raw_image)
        runtime_ctx["degf_clip_image_feature"] = image_feature
        runtime_ctx["degf_clip_image_feature_key"] = image_cache_key

    from degf_utils.clip_text_risk import score_text_grounding_risk

    clip_prompt_template = _get_degf_option(model, model_kwargs, "degf_clip_prompt_template", "a photo of {}")
    full_risk = score_text_grounding_risk(
        bundle=clip_bundle,
        image_feature=image_feature,
        phrase=phrase,
        prompt_template=clip_prompt_template,
    )
    if not local_verify:
        return full_risk

    local_key = (image_cache_key, local_grid, include_center)
    local_cache = runtime_ctx.get("degf_clip_local_image_features")
    if not isinstance(local_cache, dict) or local_cache.get("key") != local_key:
        from degf_utils.clip_text_risk import prepare_clip_image_feature

        width, height = raw_image.size
        crops = []
        for gy in range(local_grid):
            for gx in range(local_grid):
                left = int(round(width * gx / local_grid))
                upper = int(round(height * gy / local_grid))
                right = int(round(width * (gx + 1) / local_grid))
                lower = int(round(height * (gy + 1) / local_grid))
                if right > left and lower > upper:
                    crops.append(raw_image.crop((left, upper, right, lower)))
        if include_center:
            scale = 0.68
            crop_w = max(1, int(round(width * scale)))
            crop_h = max(1, int(round(height * scale)))
            left = max(0, (width - crop_w) // 2)
            upper = max(0, (height - crop_h) // 2)
            crops.append(raw_image.crop((left, upper, min(width, left + crop_w), min(height, upper + crop_h))))
        features = [prepare_clip_image_feature(clip_bundle, crop) for crop in crops]
        local_cache = {"key": local_key, "features": features}
        runtime_ctx["degf_clip_local_image_features"] = local_cache

    risks = [full_risk]
    for feature in local_cache.get("features", []):
        risks.append(
            score_text_grounding_risk(
                bundle=clip_bundle,
                image_feature=feature,
                phrase=phrase,
                prompt_template=clip_prompt_template,
            )
        )
    return min(risks)


def _compute_clip_grounding_risk_for_token_id(
    model: Any,
    model_kwargs: Dict[str, Any],
    tokenizer: Any,
    token_id: int,
) -> Optional[float]:
    token_text = _decode_single_token(tokenizer, token_id)
    phrase = _token_to_candidate_phrase(token_text)
    return _compute_clip_grounding_risk_for_phrase(model, model_kwargs, phrase)


def _estimate_top1_clip_grounding_risk(
    model: Any,
    model_kwargs: Dict[str, Any],
    tokenizer: Any,
    next_token_logits: torch.Tensor,
) -> Optional[float]:
    if tokenizer is None:
        return None
    if next_token_logits.ndim != 2 or next_token_logits.shape[0] != 1:
        return None
    top_token_id = int(torch.argmax(next_token_logits[0], dim=-1).item())
    return _compute_clip_grounding_risk_for_token_id(model, model_kwargs, tokenizer, top_token_id)


def _maybe_apply_sd_logit_intervention(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    if not bool(_get_degf_option(model, model_kwargs, "degf_enable_sd_logit_intervention", False)):
        return next_token_scores, False

    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    degf_tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    sd_pipe = _get_degf_option(model, model_kwargs, "degf_sd_pipe", None)
    raw_image = _get_degf_option(model, model_kwargs, "degf_raw_image", None)
    if degf_tokenizer is None or sd_pipe is None or raw_image is None:
        return next_token_scores, False

    topk = int(_get_degf_option(model, model_kwargs, "degf_sd_topk", 8))
    if topk <= 0:
        return next_token_scores, False
    topk = min(topk, int(next_token_scores.shape[-1]))

    sd_lambda = float(_get_degf_option(model, model_kwargs, "degf_sd_lambda", 1.0))
    sd_score_norm = str(_get_degf_option(model, model_kwargs, "degf_sd_score_norm", "raw")).lower()
    sd_score_schedule = str(_get_degf_option(model, model_kwargs, "degf_sd_score_schedule", "constant")).lower()
    sd_timesteps = _parse_sd_timesteps(model, model_kwargs)
    sd_unet_batch = int(_get_degf_option(model, model_kwargs, "degf_sd_unet_batch_size", 0))
    sd_seed = _get_degf_option(model, model_kwargs, "degf_sd_seed", None)
    sd_guidance_scale = float(_get_degf_option(model, model_kwargs, "degf_sd_guidance_scale", 1.0))

    try:
        # Lazy import to avoid diffusers overhead when this feature is disabled.
        from degf_utils.sd_feedback_scoring import prepare_sd_feedback_context, score_prompts_with_sd_contexts

        runtime_ctx = _get_runtime_context(model)
        context_cache = runtime_ctx.get("degf_sd_contexts")
        if not isinstance(context_cache, dict):
            context_cache = {}
            runtime_ctx["degf_sd_contexts"] = context_cache
        contexts = []
        for sd_timestep in sd_timesteps:
            context = context_cache.get(int(sd_timestep))
            if context is None or int(context.get("noise_timestep", -1)) != int(sd_timestep):
                context = prepare_sd_feedback_context(
                    pipe=sd_pipe,
                    image=raw_image,
                    noise_timestep=int(sd_timestep),
                    seed=sd_seed,
                )
                context_cache[int(sd_timestep)] = context
            contexts.append(context)

        _, top_indices = torch.topk(next_token_scores[0], k=topk)

        prompt_to_token_ids: Dict[str, List[int]] = {}
        prefix_tokens = runtime_ctx.get("degf_sd_prefix_tokens", [])
        if not isinstance(prefix_tokens, list):
            prefix_tokens = []
        for token_id in top_indices.tolist():
            token_text = _decode_single_token(degf_tokenizer, int(token_id))
            role, token = _classify_token_role(token_text)
            if role != "noun" or not token:
                continue
            phrase_tokens = [t for t in prefix_tokens if t]
            phrase_tokens.append(token)
            phrase = " ".join(phrase_tokens).strip()
            if not phrase:
                continue
            prompt = f"a photo of {phrase}"
            if prompt not in prompt_to_token_ids:
                prompt_to_token_ids[prompt] = []
            prompt_to_token_ids[prompt].append(int(token_id))

        if len(prompt_to_token_ids) == 0:
            return next_token_scores, False

        uncond_norms = {"uncond", "unconditional", "empty", "empty_prompt", "uncond_clamp", "unconditional_clamp", "empty_clamp"}
        feedback_prompts = list(prompt_to_token_ids.keys())
        if sd_score_norm in uncond_norms:
            feedback_prompts = [""] + feedback_prompts

        feedback_rows = score_prompts_with_sd_contexts(
            pipe=sd_pipe,
            contexts=contexts,
            candidate_prompts=feedback_prompts,
            unet_batch_size=sd_unet_batch,
            guidance_scale=sd_guidance_scale,
        )
        if sd_score_norm in uncond_norms and len(feedback_rows) > 0:
            uncond_rows = [row for row in feedback_rows if row["prompt"] == ""]
            if len(uncond_rows) > 0:
                uncond_mse = float(uncond_rows[0]["mse"])
                uncond_score_mse = uncond_mse
                norm_name = "uncond"
                if sd_score_norm in {"uncond_clamp", "unconditional_clamp", "empty_clamp"}:
                    clamp_min = float(_get_degf_option(model, model_kwargs, "degf_sd_uncond_min", 0.012))
                    clamp_max = float(_get_degf_option(model, model_kwargs, "degf_sd_uncond_max", 0.022))
                    lo = min(clamp_min, clamp_max)
                    hi = max(clamp_min, clamp_max)
                    uncond_score_mse = min(max(uncond_mse, lo), hi)
                    norm_name = "uncond_clamp"
                feedback_rows = [
                    {
                        **row,
                        "raw_score": float(row["score"]),
                        "score": -uncond_score_mse,
                        "score_norm": norm_name,
                        "uncond_mse": uncond_mse,
                        "uncond_score_mse": uncond_score_mse,
                    }
                    for row in feedback_rows
                    if row["prompt"] in prompt_to_token_ids
                ]
        elif sd_score_norm in {"mean", "mean_center", "mean_centered", "mean_only", "mean_mse", "common", "z", "zscore", "z_score"} and len(feedback_rows) > 0:
            mses = [float(row["mse"]) for row in feedback_rows]
            mean_mse = sum(mses) / len(mses)
            if sd_score_norm in {"mean_only", "mean_mse", "common"}:
                feedback_rows = [
                    {
                        **row,
                        "raw_score": float(row["score"]),
                        "score": -float(mean_mse),
                        "score_norm": "mean_only",
                    }
                    for row in feedback_rows
                ]
            elif sd_score_norm in {"z", "zscore", "z_score"}:
                variance = sum((mse - mean_mse) ** 2 for mse in mses) / max(len(mses), 1)
                scale = max(variance ** 0.5, 1e-6)
                norm_name = "zscore"
                feedback_rows = [
                    {
                        **row,
                        "raw_score": float(row["score"]),
                        "score": float((mean_mse - float(row["mse"])) / scale),
                        "score_norm": norm_name,
                    }
                    for row in feedback_rows
                ]
            else:
                scale = 1.0
                norm_name = "mean_center"
                feedback_rows = [
                    {
                        **row,
                        "raw_score": float(row["score"]),
                        "score": float((mean_mse - float(row["mse"])) / scale),
                        "score_norm": norm_name,
                    }
                    for row in feedback_rows
                ]

        if bool(_get_degf_option(model, model_kwargs, "degf_debug_sd_logit_intervention", False)):
            debug_count = int(runtime_ctx.get("degf_sd_debug_count", 0))
            if debug_count < 8:
                token_rows = []
                for row in feedback_rows:
                    prompt = row["prompt"]
                    score = float(row["score"])
                    mse = float(row.get("mse", -score))
                    for token_id in prompt_to_token_ids.get(prompt, []):
                        token_rows.append(
                            {
                                "token_id": int(token_id),
                                "token": _decode_single_token(degf_tokenizer, int(token_id)),
                                "prompt": prompt,
                                "logit": float(next_token_scores[0, token_id].detach().float().cpu()),
                                "mse": mse,
                                "score": score,
                            }
                        )
                print(f"[DeGF SD debug] intervention={debug_count + 1}, topk={topk}, lambda={sd_lambda}, norm={sd_score_norm}")
                for row in token_rows[:8]:
                    print(
                        "[DeGF SD debug] "
                        f"token={row['token']!r} id={row['token_id']} "
                        f"logit={row['logit']:.6f} mse={row['mse']:.8f} score={row['score']:.8f} "
                        f"delta@lambda={sd_lambda * row['score']:.8f} prompt={row['prompt']!r}"
                    )
                runtime_ctx["degf_sd_debug_count"] = debug_count + 1

        schedule_scale = 1.0
        if sd_score_schedule not in {"constant", "none"}:
            gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
            if sd_score_schedule in {"exp", "exp_decay", "exponential", "exponential_decay"}:
                tau = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_sd_score_decay_tau", 32.0)))
                schedule_scale = math.exp(-float(gen_step) / tau)
            elif sd_score_schedule in {"linear_decay", "decay"}:
                steps = max(1, int(_get_degf_option(model, model_kwargs, "degf_sd_score_decay_steps", 32)))
                schedule_scale = max(0.0, 1.0 - float(gen_step) / float(steps))

        adjusted_scores = next_token_scores.clone()
        for row in feedback_rows:
            prompt = row["prompt"]
            score = float(row["score"])
            for token_id in prompt_to_token_ids.get(prompt, []):
                adjusted_scores[0, token_id] = adjusted_scores[0, token_id] + schedule_scale * sd_lambda * score

        return adjusted_scores, True
    except Exception as e:
        if bool(_get_degf_option(model, model_kwargs, "degf_debug_sd_logit_intervention", False)):
            print(f"[DeGF SD intervene] skipped due to error: {e}")
        return next_token_scores, False


def _get_sd_uncond_penalty_base(
    model: Any,
    model_kwargs: Dict[str, Any],
) -> Optional[float]:
    sd_pipe = _get_degf_option(model, model_kwargs, "degf_sd_pipe", None)
    raw_image = _get_degf_option(model, model_kwargs, "degf_raw_image", None)
    if sd_pipe is None or raw_image is None:
        return None

    sd_timesteps = _parse_sd_timesteps(model, model_kwargs)
    sd_unet_batch = int(_get_degf_option(model, model_kwargs, "degf_sd_unet_batch_size", 0))
    sd_seed = _get_degf_option(model, model_kwargs, "degf_sd_seed", None)
    sd_guidance_scale = float(_get_degf_option(model, model_kwargs, "degf_sd_guidance_scale", 1.0))
    sd_lambda = float(_get_degf_option(model, model_kwargs, "degf_sd_lambda", 1.0))
    sd_score_norm = str(_get_degf_option(model, model_kwargs, "degf_sd_score_norm", "uncond_clamp")).lower()

    runtime_ctx = _get_runtime_context(model)
    cache_key = (
        id(raw_image),
        tuple(int(t) for t in sd_timesteps),
        str(sd_seed),
        float(sd_guidance_scale),
        sd_score_norm,
        float(_get_degf_option(model, model_kwargs, "degf_sd_uncond_min", 0.012)),
        float(_get_degf_option(model, model_kwargs, "degf_sd_uncond_max", 0.022)),
    )
    cached = runtime_ctx.get("degf_sd_uncond_penalty_base")
    if isinstance(cached, dict) and cached.get("cache_key") == cache_key:
        return float(cached["base"])

    try:
        from degf_utils.sd_feedback_scoring import prepare_sd_feedback_context, score_prompts_with_sd_contexts

        contexts = [
            prepare_sd_feedback_context(
                pipe=sd_pipe,
                image=raw_image,
                noise_timestep=int(sd_timestep),
                seed=sd_seed,
            )
            for sd_timestep in sd_timesteps
        ]
        rows = score_prompts_with_sd_contexts(
            pipe=sd_pipe,
            contexts=contexts,
            candidate_prompts=[""],
            unet_batch_size=sd_unet_batch,
            guidance_scale=sd_guidance_scale,
        )
        if not rows:
            return None

        uncond_mse = float(rows[0]["mse"])
        score_mse = uncond_mse
        if sd_score_norm in {"uncond_clamp", "unconditional_clamp", "empty_clamp"}:
            clamp_min = float(_get_degf_option(model, model_kwargs, "degf_sd_uncond_min", 0.012))
            clamp_max = float(_get_degf_option(model, model_kwargs, "degf_sd_uncond_max", 0.022))
            lo = min(clamp_min, clamp_max)
            hi = max(clamp_min, clamp_max)
            score_mse = min(max(uncond_mse, lo), hi)

        base = abs(sd_lambda) * abs(score_mse)
        runtime_ctx["degf_sd_uncond_penalty_base"] = {
            "cache_key": cache_key,
            "base": base,
            "uncond_mse": uncond_mse,
            "score_mse": score_mse,
        }
        return base
    except Exception as e:
        if bool(_get_degf_option(model, model_kwargs, "degf_debug_sd_logit_intervention", False)):
            print(f"[DeGF SD uncond margin] skipped due to error: {e}")
        return None


def _normalize_piece(text: str) -> str:
    if not text:
        return ""
    t = text.replace("▁", " ").replace("Ġ", " ").replace("Ċ", " ")
    return t.strip()


def _classify_token_role(text: str) -> Tuple[str, str]:
    normalized = _normalize_piece(text)
    if not normalized:
        return "other", ""

    cleaned = normalized.lower().strip("\"'`()[]{}")
    if not cleaned:
        return "other", ""

    if re.fullmatch(r"[\.,;:!?]+", cleaned):
        return "boundary", cleaned

    alpha = cleaned.strip("\.,;:!?")
    if not alpha:
        return "boundary", cleaned

    if any(ch.isdigit() for ch in alpha) or alpha in _QUANTIFIER_WORDS:
        return "quant", alpha

    if alpha in _COMMON_ADJECTIVES or alpha.endswith(_ADJECTIVE_SUFFIXES):
        return "adj", alpha

    if alpha in _NON_NOUN_STOPWORDS:
        return "other", alpha

    if alpha.isalpha():
        return "noun", alpha

    return "other", alpha


def _object_word_variants(text: str) -> set:
    words = re.findall(r"[a-zA-Z][a-zA-Z-]+", str(text).lower())
    variants = set()
    for word in words:
        word = word.strip("-")
        if not word or word in _NON_NOUN_STOPWORDS or word in _QUANTIFIER_WORDS:
            continue
        variants.add(word)
        if len(word) > 3 and word.endswith("ies"):
            variants.add(word[:-3] + "y")
        if len(word) > 3 and word.endswith("es"):
            variants.add(word[:-2])
        if len(word) > 3 and word.endswith("s"):
            variants.add(word[:-1])
    return variants


def _object_allowed_by_self_ledger(token: str, allowed_objects: Any) -> bool:
    if not allowed_objects:
        return False
    if isinstance(allowed_objects, str):
        allowed = _object_word_variants(allowed_objects)
    else:
        allowed = set()
        try:
            for item in allowed_objects:
                allowed.update(_object_word_variants(str(item)))
        except TypeError:
            allowed = _object_word_variants(str(allowed_objects))
    return bool(_object_word_variants(token) & allowed)


def _maybe_log_attention_diagnostic(
    model: Any,
    input_ids: torch.LongTensor,
    outputs: Any,
    next_token_scores: torch.Tensor,
    next_tokens: torch.LongTensor,
    model_kwargs: Dict[str, Any],
) -> None:
    if not bool(_get_degf_option(model, model_kwargs, "degf_enable_attention_diagnostic", False)):
        return
    log_path = str(_get_degf_option(model, model_kwargs, "degf_attention_diagnostic_path", "") or "").strip()
    if not log_path:
        return
    tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if tokenizer is None or next_tokens.numel() != 1:
        return

    token_id = int(next_tokens[0].item())
    token_text = _decode_single_token(tokenizer, token_id)
    role, token = _classify_token_role(token_text)
    if role != "noun" or not token:
        return

    attentions = getattr(outputs, "attentions", None)
    if not attentions:
        return
    last_layer = attentions[-1]
    if last_layer is None or last_layer.ndim != 4:
        return

    runtime_ctx = _get_runtime_context(model)
    try:
        key_len = int(last_layer.shape[-1])
        if "degf_attention_image_start" not in runtime_ctx:
            image_positions = (input_ids[0] == -200).nonzero(as_tuple=False)
            if image_positions.numel() == 0:
                return
            image_start = int(image_positions[0].item())
            image_tokens = max(0, key_len - int(input_ids.shape[-1]) + 1)
            if image_tokens <= 0:
                return
            runtime_ctx["degf_attention_image_start"] = image_start
            runtime_ctx["degf_attention_image_tokens"] = image_tokens
        image_start = int(runtime_ctx["degf_attention_image_start"])
        image_tokens = int(runtime_ctx["degf_attention_image_tokens"])
        image_end = min(key_len, image_start + image_tokens)
        if image_start < 0 or image_start >= image_end:
            return

        attn = last_layer[0, :, -1, :].detach().float()
        mean_attn = attn.mean(dim=0)
        total_mass = float(mean_attn.sum().cpu())
        if total_mass <= 0.0:
            return
        image_mass = float(mean_attn[image_start:image_end].sum().cpu()) / total_mass
        non_image = torch.cat([mean_attn[:image_start], mean_attn[image_end:]], dim=0)
        max_non_image = float(non_image.max().cpu()) / total_mass if non_image.numel() else 0.0
        top_values, _ = torch.topk(next_token_scores[0].detach().float(), k=min(2, int(next_token_scores.shape[-1])))
        margin = float((top_values[0] - top_values[1]).cpu()) if top_values.numel() >= 2 else 0.0

        row = {
            "sample_id": runtime_ctx.get("degf_attention_sample_id"),
            "step": max(0, int(runtime_ctx.get("degf_generation_step", 0))),
            "token": token,
            "token_text": token_text,
            "token_id": token_id,
            "noun_count_before": int(runtime_ctx.get("degf_generated_noun_count", 0)),
            "image_attention_mass": round(image_mass, 6),
            "max_non_image_attention": round(max_non_image, 6),
            "attention_ratio": round(image_mass / max(max_non_image, 1e-8), 6),
            "top2_margin": round(margin, 6),
            "key_len": key_len,
            "image_start": image_start,
            "image_tokens": image_tokens,
        }
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        return


def _sample_from_scores(
    scores: torch.Tensor,
    fallback_scores: Optional[torch.Tensor] = None,
) -> torch.LongTensor:
    probs = nn.functional.softmax(scores, dim=-1)
    prob_sums = probs.sum(dim=-1)
    valid = torch.isfinite(probs).all(dim=-1) & (probs >= 0).all(dim=-1) & torch.isfinite(prob_sums) & (prob_sums > 0)
    if bool(valid.all()):
        return torch.multinomial(probs, num_samples=1).squeeze(1)
    if fallback_scores is not None:
        fallback_probs = nn.functional.softmax(fallback_scores, dim=-1)
        fallback_sums = fallback_probs.sum(dim=-1)
        fallback_valid = (
            torch.isfinite(fallback_probs).all(dim=-1)
            & (fallback_probs >= 0).all(dim=-1)
            & torch.isfinite(fallback_sums)
            & (fallback_sums > 0)
        )
        if bool(fallback_valid.all()):
            return torch.multinomial(fallback_probs, num_samples=1).squeeze(1)
    return torch.argmax(torch.nan_to_num(scores, nan=-float("inf")), dim=-1)


def _argmax_from_scores(
    scores: torch.Tensor,
    fallback_scores: Optional[torch.Tensor] = None,
) -> torch.LongTensor:
    finite = torch.isfinite(scores).any(dim=-1)
    if bool(finite.all()):
        return torch.argmax(scores, dim=-1)
    if fallback_scores is not None and bool(torch.isfinite(fallback_scores).any(dim=-1).all()):
        return torch.argmax(fallback_scores, dim=-1)
    return torch.argmax(torch.nan_to_num(scores, nan=-float("inf")), dim=-1)


def _maybe_apply_noun_logit_penalty(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    if not bool(_get_degf_option(model, model_kwargs, "degf_enable_noun_logit_penalty", False)):
        return next_token_scores, False

    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    degf_tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if degf_tokenizer is None:
        return next_token_scores, False

    topk = int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_topk", 0))
    if topk <= 0:
        topk = int(_get_degf_option(model, model_kwargs, "degf_sd_topk", 8))
    if topk <= 0:
        return next_token_scores, False
    topk = min(topk, int(next_token_scores.shape[-1]))

    penalty_delta = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_delta", 0.0))
    dynamic_mode = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
    if dynamic_mode in {"logit_std", "std", "topk_std"}:
        top_values, _ = torch.topk(next_token_scores[0].detach().float(), k=topk)
        top_values = top_values[torch.isfinite(top_values)]
        if top_values.numel() < 2:
            return next_token_scores, False
        top_std = float(torch.std(top_values, unbiased=False).cpu())
        gamma = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_gamma", 0.01))
        penalty_delta = -abs(gamma) * top_std
    hybrid_clip_modes = {"clip_floor_gate", "hybrid_clip_gate", "hybrid_evidence_gate"}
    residual_clip_modes = {"topk_clip_linear_residual", "clip_linear_residual", "evidence_residual"}
    late_novel_clip_modes = {
        "late_novel_clip_gate",
        "late_novel_evidence_gate",
        "length_novel_clip_gate",
        "length_conditioned_novel_gate",
    }
    noun_clip_modes = {
        "clip_gate",
        "clip_margin_gate",
        "evidence_gate",
        "evidence_margin_gate",
        "clip_evidence_margin_gate",
        *hybrid_clip_modes,
        *residual_clip_modes,
    }
    use_noun_clip_gate = dynamic_mode in noun_clip_modes
    if dynamic_mode in {"sd_uncond_margin_gate", "sd_margin_gate", "margin_gate"} or (
        use_noun_clip_gate and dynamic_mode not in residual_clip_modes
    ):
        base = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_base_mse", 0.0154931640625))
        if dynamic_mode in {"sd_uncond_margin_gate", "sd_margin_gate"}:
            sd_base = _get_sd_uncond_penalty_base(model, model_kwargs)
            if sd_base is not None:
                base = sd_base
        margin_gate = 1.0
        if dynamic_mode not in {"clip_gate", "evidence_gate", *hybrid_clip_modes}:
            tau_margin = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_tau", 0.5))
            temp_margin = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_temp", 0.2)))
            top_values, _ = torch.topk(next_token_scores[0].detach().float(), k=min(2, int(next_token_scores.shape[-1])))
            margin = float((top_values[0] - top_values[1]).cpu()) if top_values.numel() >= 2 else 0.0
            margin_gate = 1.0 / (1.0 + math.exp((margin - tau_margin) / temp_margin))
        penalty_delta = -abs(base) * margin_gate
    schedule = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_schedule", "constant")).lower()
    if schedule not in {"constant", "none"}:
        runtime_ctx = _get_runtime_context(model)
        gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
        schedule_steps = int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_schedule_steps", 32))
        schedule_steps = max(1, schedule_steps)
        if schedule in {"early_decay", "linear_decay", "decay"}:
            scale = max(0.0, 1.0 - float(gen_step) / float(schedule_steps))
        elif schedule in {"early_hold_decay", "hold_decay"}:
            hold_steps = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_hold_steps", 8)))
            if gen_step <= hold_steps:
                scale = 1.0
            else:
                scale = max(0.0, 1.0 - float(gen_step - hold_steps) / float(schedule_steps))
        elif schedule in {"late_warmup", "linear_warmup", "warmup"}:
            scale = min(1.0, float(gen_step) / float(schedule_steps))
        elif schedule in {"progressive", "length_progressive", "risk_accumulation", "late_sigmoid"}:
            start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 36.0))
            temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 6.0)))
            min_scale = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_min_scale", 0.0)))
            max_scale = max(min_scale, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_max_scale", 1.5)))
            object_scale = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_object_scale", 0.0)))
            noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
            length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - start) / temp))
            scale = min_scale + (max_scale - min_scale) * length_gate
            scale *= 1.0 + object_scale * float(noun_count)
            scale = min(max(scale, min_scale), max_scale)
        elif schedule in {"object_progressive", "commitment_progressive", "noun_progressive", "object_count_sigmoid"}:
            start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 2.5))
            temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 1.0)))
            min_scale = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_min_scale", 0.0)))
            max_scale = max(min_scale, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_max_scale", 1.5)))
            noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
            commitment_gate = 1.0 / (1.0 + math.exp(-(float(noun_count) - start) / temp))
            scale = min_scale + (max_scale - min_scale) * commitment_gate
            scale = min(max(scale, min_scale), max_scale)
        elif schedule in {"exp", "exp_decay", "exponential", "exponential_decay"}:
            tau = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_decay_tau", 32.0)))
            scale = math.exp(-float(gen_step) / tau)
        else:
            scale = 1.0
        penalty_delta *= scale
    if penalty_delta == 0.0:
        return next_token_scores, False

    raw_roles = _get_degf_option(model, model_kwargs, "degf_noun_penalty_roles", "noun")
    if isinstance(raw_roles, str):
        penalty_roles = {role.strip().lower() for role in raw_roles.split(",") if role.strip()}
    elif isinstance(raw_roles, (list, tuple, set)):
        penalty_roles = {str(role).strip().lower() for role in raw_roles if str(role).strip()}
    else:
        penalty_roles = {"noun"}
    if "content" in penalty_roles:
        penalty_roles.update({"noun", "adj", "quant"})
    if "all" in penalty_roles:
        penalty_roles.update({"noun", "adj", "quant", "other"})
    if not penalty_roles:
        penalty_roles = {"noun"}

    raw_prior_words = _get_degf_option(model, model_kwargs, "degf_noun_penalty_prior_words", "")
    if isinstance(raw_prior_words, str):
        prior_words = {word.strip().lower() for word in raw_prior_words.split(",") if word.strip()}
    elif isinstance(raw_prior_words, (list, tuple, set)):
        prior_words = {str(word).strip().lower() for word in raw_prior_words if str(word).strip()}
    else:
        prior_words = set()
    prior_extra_delta = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_prior_extra_delta", 0.0))
    prior_start_after = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_prior_start_after", 0)))
    novel_extra_delta = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_extra_delta", 0.0))
    novel_start_after = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_start_after", 0)))
    novel_gate_start = _get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_gate_start", None)
    novel_gate_temp = _get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_gate_temp", None)

    _, top_indices = torch.topk(next_token_scores[0], k=topk)
    adjusted_scores = next_token_scores.clone()
    applied = False
    for token_id in top_indices.tolist():
        token_text = _decode_single_token(degf_tokenizer, int(token_id))
        role, token = _classify_token_role(token_text)
        if role not in penalty_roles or not token:
            continue
        token_penalty_delta = penalty_delta
        if dynamic_mode in hybrid_clip_modes or dynamic_mode in late_novel_clip_modes:
            token_penalty_delta = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_floor_delta", -0.01))
        later_only_modes = {"later_object", "later_noun", "later_object_friction"}
        later_floor_modes = {"floor_later_object", "constant_later_object", "later_object_floor"}
        if role == "noun" and dynamic_mode in later_only_modes | later_floor_modes:
            runtime_ctx = _get_runtime_context(model)
            noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
            start_after = int(_get_degf_option(model, model_kwargs, "degf_later_object_start_after", 1))
            if noun_count < start_after:
                if dynamic_mode in later_only_modes:
                    continue
            else:
                later_scale = float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 1.0))
                token_penalty_delta *= max(0.0, later_scale)
        if role == "noun" and dynamic_mode in {
            "early_protected_late_novel_budget",
            "protected_late_novel_budget",
            "recall_protected_late_novel_budget",
        }:
            runtime_ctx = _get_runtime_context(model)
            noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
            protect_until = int(_get_degf_option(model, model_kwargs, "degf_later_object_start_after", 1))
            if noun_count < protect_until:
                protection_scale = max(
                    0.0,
                    float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 0.5)),
                )
                token_penalty_delta *= protection_scale
        if role == "noun" and dynamic_mode in late_novel_clip_modes:
            runtime_ctx = _get_runtime_context(model)
            noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
            generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
            if not isinstance(generated_nouns, set):
                generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
            if noun_count >= novel_start_after and token.lower() not in generated_nouns:
                clip_threshold = float(_get_degf_option(
                    model,
                    model_kwargs,
                    "degf_noun_penalty_clip_threshold",
                    _get_degf_option(model, model_kwargs, "degf_yes_no_clip_threshold", 0.78),
                ))
                clip_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_temp", 0.03)))
                clip_scale = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_scale", 1.0))
                try:
                    risk = _compute_clip_grounding_risk_for_phrase(model, model_kwargs, token)
                except Exception:
                    risk = None
                if risk is not None:
                    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
                    start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 36.0))
                    temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 6.0)))
                    object_scale = max(
                        0.0,
                        float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_object_scale", 0.0)),
                    )
                    evidence_gate = 1.0 / (1.0 + math.exp((clip_threshold - float(risk)) / clip_temp))
                    length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - start) / temp))
                    extra_delta = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_extra_delta", -0.01))
                    token_penalty_delta += (
                        extra_delta
                        * evidence_gate
                        * length_gate
                        * clip_scale
                        * (1.0 + object_scale * float(noun_count))
                    )
        elif use_noun_clip_gate:
            clip_threshold = float(_get_degf_option(
                model,
                model_kwargs,
                "degf_noun_penalty_clip_threshold",
                _get_degf_option(model, model_kwargs, "degf_yes_no_clip_threshold", 0.78),
            ))
            clip_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_temp", 0.03)))
            clip_scale = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_scale", 1.0))
            try:
                risk = _compute_clip_grounding_risk_for_phrase(model, model_kwargs, token)
            except Exception:
                risk = None
            if risk is None:
                continue
            evidence_gate = 1.0 / (1.0 + math.exp((clip_threshold - float(risk)) / clip_temp))
            if dynamic_mode in hybrid_clip_modes:
                extra_delta = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_extra_delta", -0.01))
                token_penalty_delta += extra_delta * evidence_gate * clip_scale
            elif dynamic_mode in residual_clip_modes:
                extra_delta = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_extra_delta", -0.004))
                token_penalty_delta += extra_delta * evidence_gate * clip_scale
            else:
                token_penalty_delta *= evidence_gate * clip_scale
        if role == "noun" and prior_words and prior_extra_delta != 0.0 and token.lower() in prior_words:
            runtime_ctx = _get_runtime_context(model)
            noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
            if noun_count < prior_start_after:
                adjusted_scores[0, int(token_id)] = adjusted_scores[0, int(token_id)] + token_penalty_delta
                applied = True
                continue
            token_penalty_delta += prior_extra_delta
        if role == "noun" and dynamic_mode in {
            "novel_object_budget",
            "novel_noun_budget",
            "object_budget",
            "late_novel_budget",
            "length_novel_budget",
            "context_novel_budget",
            "accelerated_late_novel_budget",
            "tail_accelerated_novel_budget",
            "late_novel_margin_gate",
            "uncertain_late_novel_budget",
            "commitment_boosted_late_novel_budget",
            "hazard_boosted_late_novel_budget",
            "early_protected_late_novel_budget",
            "protected_late_novel_budget",
            "recall_protected_late_novel_budget",
            "unique_late_novel_budget",
            "novel_commitment_late_budget",
            "unique_commitment_late_budget",
            "commitment_novel_budget",
            "object_commitment_budget",
            "survival_novel_budget",
            "hazard_novel_budget",
            "calibrated_risk_novel_budget",
            "precision_balanced_novel_budget",
        } and novel_extra_delta != 0.0:
            runtime_ctx = _get_runtime_context(model)
            noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
            generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
            if not isinstance(generated_nouns, set):
                generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
            budget_count = noun_count
            if dynamic_mode in {
                "unique_late_novel_budget",
                "novel_commitment_late_budget",
                "unique_commitment_late_budget",
            }:
                budget_count = len(generated_nouns)
            if budget_count >= novel_start_after and token.lower() not in generated_nouns:
                if dynamic_mode in {
                    "late_novel_budget",
                    "length_novel_budget",
                    "context_novel_budget",
                    "accelerated_late_novel_budget",
                    "tail_accelerated_novel_budget",
                    "late_novel_margin_gate",
                    "uncertain_late_novel_budget",
                    "commitment_boosted_late_novel_budget",
                    "hazard_boosted_late_novel_budget",
                    "early_protected_late_novel_budget",
                    "protected_late_novel_budget",
                    "recall_protected_late_novel_budget",
                    "unique_late_novel_budget",
                    "novel_commitment_late_budget",
                    "unique_commitment_late_budget",
                }:
                    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
                    parsed_start = float(novel_gate_start) if novel_gate_start is not None else float("nan")
                    if not math.isfinite(parsed_start):
                        parsed_start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 36.0))
                    parsed_temp = float(novel_gate_temp) if novel_gate_temp is not None else float("nan")
                    if not math.isfinite(parsed_temp):
                        parsed_temp = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 6.0))
                    start = parsed_start
                    temp = max(
                        1e-6,
                        parsed_temp,
                    )
                    length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - start) / temp))
                    gate = length_gate
                    if dynamic_mode in {"accelerated_late_novel_budget", "tail_accelerated_novel_budget"}:
                        gate = length_gate * length_gate
                    elif dynamic_mode in {"late_novel_margin_gate", "uncertain_late_novel_budget"}:
                        tau_margin = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_tau", 1.0))
                        temp_margin = max(
                            1e-6,
                            float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_temp", 0.4)),
                        )
                        top_values, _ = torch.topk(
                            next_token_scores[0].detach().float(),
                            k=min(2, int(next_token_scores.shape[-1])),
                        )
                        margin = float((top_values[0] - top_values[1]).cpu()) if top_values.numel() >= 2 else 0.0
                        uncertainty_gate = 1.0 / (1.0 + math.exp((margin - tau_margin) / temp_margin))
                        gate = length_gate * uncertainty_gate
                    elif dynamic_mode in {"commitment_boosted_late_novel_budget", "hazard_boosted_late_novel_budget"}:
                        commitment_start = float(novel_start_after)
                        commitment_temp = 1.0
                        commitment_gate = 1.0 / (
                            1.0 + math.exp(-(float(noun_count) - commitment_start) / max(1e-6, commitment_temp))
                        )
                        boost = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 1.0)))
                        gate = length_gate * max(0.0, 1.0 - 0.5 * boost + boost * commitment_gate)
                    token_penalty_delta += novel_extra_delta * gate
                elif dynamic_mode in {
                    "commitment_novel_budget",
                    "object_commitment_budget",
                    "survival_novel_budget",
                    "hazard_novel_budget",
                    "calibrated_risk_novel_budget",
                    "precision_balanced_novel_budget",
                }:
                    if dynamic_mode in {"calibrated_risk_novel_budget", "precision_balanced_novel_budget"}:
                        parsed_start = float(novel_start_after)
                        parsed_temp = 1.0
                    else:
                        parsed_start = float(novel_gate_start) if novel_gate_start is not None else float("nan")
                        if not math.isfinite(parsed_start):
                            parsed_start = float(novel_start_after)
                        parsed_temp = float(novel_gate_temp) if novel_gate_temp is not None else float("nan")
                        if not math.isfinite(parsed_temp):
                            parsed_temp = 1.0
                    commitment_gate = 1.0 / (
                        1.0 + math.exp(-(float(noun_count) - parsed_start) / max(1e-6, parsed_temp))
                    )
                    gate = commitment_gate
                    if dynamic_mode in {"survival_novel_budget", "hazard_novel_budget"}:
                        gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
                        length_start = float(_get_degf_option(
                            model,
                            model_kwargs,
                            "degf_noun_penalty_progressive_start",
                            36.0,
                        ))
                        length_temp = max(1e-6, float(_get_degf_option(
                            model,
                            model_kwargs,
                            "degf_noun_penalty_progressive_temp",
                            6.0,
                        )))
                        length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - length_start) / length_temp))
                        gate *= length_gate
                    elif dynamic_mode in {"calibrated_risk_novel_budget", "precision_balanced_novel_budget"}:
                        gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
                        length_start = float(_get_degf_option(
                            model,
                            model_kwargs,
                            "degf_noun_penalty_progressive_start",
                            36.0,
                        ))
                        length_temp = max(1e-6, float(_get_degf_option(
                            model,
                            model_kwargs,
                            "degf_noun_penalty_progressive_temp",
                            6.0,
                        )))
                        length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - length_start) / length_temp))
                        risk_threshold = float(novel_gate_start) if novel_gate_start is not None else float("nan")
                        if not math.isfinite(risk_threshold):
                            risk_threshold = 1.05
                        risk_temp = float(novel_gate_temp) if novel_gate_temp is not None else float("nan")
                        if not math.isfinite(risk_temp):
                            risk_temp = 0.20
                        object_weight = max(
                            0.0,
                            float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 0.8)),
                        )
                        interaction_weight = max(
                            0.0,
                            float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_object_scale", 0.0)),
                        )
                        risk_score = (
                            length_gate
                            + object_weight * commitment_gate
                            + interaction_weight * length_gate * commitment_gate
                        )
                        gate = 1.0 / (1.0 + math.exp(-(risk_score - risk_threshold) / max(1e-6, risk_temp)))
                    token_penalty_delta += novel_extra_delta * gate
                else:
                    token_penalty_delta += novel_extra_delta
        adjusted_scores[0, int(token_id)] = adjusted_scores[0, int(token_id)] + token_penalty_delta
        applied = True

    return adjusted_scores, applied


def _maybe_apply_object_commitment_deferral(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    mode = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
    if mode not in {
        "selective_late_object_deferral",
        "object_commitment_deferral",
        "late_object_deferral",
        "selective_object_rerank",
        "risk_calibrated_object_rerank",
    }:
        return next_token_scores, False
    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if tokenizer is None:
        return next_token_scores, False

    runtime_ctx = _get_runtime_context(model)
    noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
    generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
    if not isinstance(generated_nouns, set):
        generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()

    start_after = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_start_after", 0)))
    budget_count = len(generated_nouns)
    if budget_count < start_after:
        return next_token_scores, False

    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
    length_start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 36.0))
    length_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 6.0)))
    length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - length_start) / length_temp))

    top2_values, _ = torch.topk(next_token_scores[0].detach().float(), k=min(2, int(next_token_scores.shape[-1])))
    margin = float((top2_values[0] - top2_values[1]).cpu()) if top2_values.numel() >= 2 else 0.0
    tau_margin = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_tau", 1.2))
    temp_margin = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_temp", 0.4)))
    uncertainty_gate = 1.0 / (1.0 + math.exp((margin - tau_margin) / temp_margin))

    commitment_start = float(start_after)
    commitment_gate = 1.0 / (1.0 + math.exp(-(float(budget_count) - commitment_start) / 1.0))
    object_weight = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 0.8)))
    risk_gate = length_gate * uncertainty_gate * (1.0 + object_weight * commitment_gate)

    risk_threshold = max(
        0.0,
        float(_get_degf_option(model, model_kwargs, "degf_object_deferral_risk_threshold", 0.25)),
    )
    if risk_gate < risk_threshold:
        return next_token_scores, False

    topk = int(_get_degf_option(model, model_kwargs, "degf_object_deferral_topk", 1))
    if topk <= 0:
        topk = 1
    topk = min(topk, int(next_token_scores.shape[-1]))
    _, top_indices = torch.topk(next_token_scores[0], k=topk)

    adjusted = next_token_scores.clone()
    hard_deferral = mode in {"selective_late_object_deferral", "object_commitment_deferral", "late_object_deferral"}
    delta = abs(float(_get_degf_option(model, model_kwargs, "degf_object_deferral_delta", 25.0)))
    applied = False
    vocab_size = int(adjusted.shape[-1])
    for token_id in top_indices.tolist():
        token_text = _decode_single_token(tokenizer, int(token_id))
        role, token = _classify_token_role(token_text)
        if role != "noun" or not token:
            continue
        if token.lower() in generated_nouns:
            continue
        if hard_deferral:
            adjusted[0, int(token_id)] = -float("inf")
        else:
            adjusted[0, int(token_id)] = adjusted[0, int(token_id)] - delta * risk_gate
        applied = True

    if not applied:
        return next_token_scores, False
    if not bool(torch.isfinite(adjusted).any(dim=-1).all()):
        return next_token_scores, False

    eos_token_ids = _get_degf_option(model, model_kwargs, "degf_stop_token_ids", None)
    if eos_token_ids is not None and mode in {"late_object_deferral", "risk_calibrated_object_rerank"}:
        if isinstance(eos_token_ids, int):
            eos_ids = [eos_token_ids]
        else:
            eos_ids = [int(token_id) for token_id in eos_token_ids if token_id is not None]
        eos_bonus = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_eos_logit_bias", 0.0)))
        for eos_id in eos_ids:
            if 0 <= eos_id < vocab_size and eos_bonus > 0:
                adjusted[0, eos_id] = adjusted[0, eos_id] + eos_bonus * risk_gate

    return adjusted, True


def _maybe_apply_object_commitment_evidence_bias(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    mode = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
    if mode not in {
        "object_commitment_controller",
        "precision_balanced_object_commitment",
        "evidence_object_commitment_controller",
    }:
        return next_token_scores, False
    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if tokenizer is None:
        return next_token_scores, False

    topk = int(_get_degf_option(model, model_kwargs, "degf_object_deferral_topk", 0))
    if topk <= 0:
        topk = int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_topk", 4))
    topk = max(1, min(topk, int(next_token_scores.shape[-1])))

    runtime_ctx = _get_runtime_context(model)
    noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
    generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
    if not isinstance(generated_nouns, set):
        generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
    unique_count = len(generated_nouns)
    start_after = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_start_after", 0)))

    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
    length_start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 36.0))
    length_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 6.0)))
    length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - length_start) / length_temp))

    top2_values, _ = torch.topk(next_token_scores[0].detach().float(), k=min(2, int(next_token_scores.shape[-1])))
    margin = float((top2_values[0] - top2_values[1]).cpu()) if top2_values.numel() >= 2 else 0.0
    tau_margin = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_tau", 1.2))
    temp_margin = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_temp", 0.5)))
    uncertainty_gate = 1.0 / (1.0 + math.exp((margin - tau_margin) / temp_margin))

    commitment_gate = 1.0 / (1.0 + math.exp(-(float(unique_count) - float(start_after)) / 1.0))
    object_weight = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 0.8)))
    sequential_gate = 0.5 + length_gate * uncertainty_gate * (1.0 + object_weight * commitment_gate)

    alpha = abs(float(_get_degf_option(model, model_kwargs, "degf_object_deferral_delta", 42.0)))
    threshold = float(_get_degf_option(
        model,
        model_kwargs,
        "degf_noun_penalty_clip_threshold",
        _get_degf_option(model, model_kwargs, "degf_yes_no_clip_threshold", 0.78),
    ))
    scale = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_scale", 1.0))
    max_abs = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_object_commitment_max_abs_bias", 2.0)))

    _, top_indices = torch.topk(next_token_scores[0], k=topk)
    adjusted = next_token_scores.clone()
    applied = False
    for token_id in top_indices.tolist():
        token_text = _decode_single_token(tokenizer, int(token_id))
        role, token = _classify_token_role(token_text)
        if role != "noun" or not token:
            continue
        try:
            risk = _compute_clip_grounding_risk_for_phrase(model, model_kwargs, token)
        except Exception:
            risk = None
        if risk is None:
            continue
        novel_gate = 1.0
        if token.lower() not in generated_nouns and unique_count >= start_after:
            novel_gate += 0.5 * commitment_gate
        bias = 0.5 * alpha * scale * (threshold - float(risk)) * sequential_gate * novel_gate
        if max_abs > 0.0:
            bias = max(-max_abs, min(max_abs, bias))
        if bias == 0.0:
            continue
        adjusted[0, int(token_id)] = adjusted[0, int(token_id)] + bias
        applied = True

    return (adjusted, True) if applied else (next_token_scores, False)


def _maybe_apply_visual_object_ledger(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    mode = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
    if mode not in {
        "visual_object_ledger",
        "object_acceptance_ledger",
        "evidence_competition_ledger",
        "object_evidence_ledger",
    }:
        return next_token_scores, False
    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if tokenizer is None:
        return next_token_scores, False

    topk = int(_get_degf_option(model, model_kwargs, "degf_object_deferral_topk", 0))
    if topk <= 0:
        topk = int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_topk", 6))
    topk = max(1, min(topk, int(next_token_scores.shape[-1])))

    threshold = float(_get_degf_option(
        model,
        model_kwargs,
        "degf_noun_penalty_clip_threshold",
        _get_degf_option(model, model_kwargs, "degf_yes_no_clip_threshold", 0.78),
    ))
    clip_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_temp", 0.03)))
    scale = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_scale", 1.0))
    alpha = abs(float(_get_degf_option(model, model_kwargs, "degf_object_deferral_delta", 36.0)))
    max_abs = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_object_commitment_max_abs_bias", 2.0)))
    relative_scale = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_object_ledger_relative_scale", 0.7)))
    memory_scale = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_object_ledger_memory_scale", 0.35)))

    _, top_indices = torch.topk(next_token_scores[0], k=topk)
    candidates = []
    for token_id in top_indices.tolist():
        token_text = _decode_single_token(tokenizer, int(token_id))
        role, token = _classify_token_role(token_text)
        if role != "noun" or not token:
            continue
        try:
            risk = _compute_clip_grounding_risk_for_phrase(model, model_kwargs, token)
        except Exception:
            risk = None
        if risk is None:
            continue
        candidates.append((int(token_id), token.lower(), float(risk)))

    if not candidates:
        return next_token_scores, False

    runtime_ctx = _get_runtime_context(model)
    generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
    if not isinstance(generated_nouns, set):
        generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
    unique_count = len(generated_nouns)
    start_after = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_start_after", 0)))

    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
    length_start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 36.0))
    length_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 6.0)))
    length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - length_start) / length_temp))

    top2_values, _ = torch.topk(next_token_scores[0].detach().float(), k=min(2, int(next_token_scores.shape[-1])))
    margin = float((top2_values[0] - top2_values[1]).cpu()) if top2_values.numel() >= 2 else 0.0
    tau_margin = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_tau", 1.2))
    temp_margin = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_temp", 0.5)))
    uncertainty_gate = 1.0 / (1.0 + math.exp((margin - tau_margin) / temp_margin))

    commitment_gate = 1.0 / (1.0 + math.exp(-(float(unique_count) - float(start_after)) / 1.0))
    object_weight = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 0.8)))
    hazard_gate = 0.5 + length_gate * uncertainty_gate * (1.0 + object_weight * commitment_gate)

    risks = [risk for _, _, risk in candidates]
    mean_risk = sum(risks) / max(1, len(risks))

    ledger = runtime_ctx.get("degf_visual_object_ledger")
    if not isinstance(ledger, dict):
        ledger = {}
        runtime_ctx["degf_visual_object_ledger"] = ledger

    adjusted = next_token_scores.clone()
    applied = False
    for token_id, token, risk in candidates:
        visual_support = threshold - risk
        relative_support = mean_risk - risk
        entry = ledger.get(token, {})
        prev_support = float(entry.get("support", -1.0)) if isinstance(entry, dict) else -1.0
        accepted_before = bool(entry.get("accepted", False)) if isinstance(entry, dict) else False

        acceptance_score = visual_support + relative_scale * relative_support
        if prev_support > 0.0:
            acceptance_score += memory_scale * prev_support

        if acceptance_score >= 0.0:
            bias = 0.5 * alpha * scale * acceptance_score
            if accepted_before:
                bias += min(max_abs, 0.25 * alpha * scale * max(prev_support, 0.0))
        else:
            novel_gate = 1.0
            if token not in generated_nouns and unique_count >= start_after:
                novel_gate += 0.5 * commitment_gate
            bias = 0.5 * alpha * scale * acceptance_score * hazard_gate * novel_gate
            if accepted_before:
                bias *= 0.35

        if max_abs > 0.0:
            bias = max(-max_abs, min(max_abs, bias))
        if bias != 0.0:
            adjusted[0, token_id] = adjusted[0, token_id] + bias
            applied = True

        support_to_store = max(prev_support, visual_support)
        ledger[token] = {
            "risk": risk,
            "support": support_to_store,
            "accepted": bool(support_to_store >= 0.0),
            "seen": int(entry.get("seen", 0)) + 1 if isinstance(entry, dict) else 1,
        }

    return (adjusted, True) if applied else (next_token_scores, False)


def _maybe_apply_visual_delta_object_commitment(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
    visual_logits: Optional[torch.Tensor],
    ablated_logits: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, bool]:
    noun_mode = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
    yes_no_mode = str(_get_degf_option(model, model_kwargs, "degf_yes_no_bias_mode", "constant")).lower()
    visual_delta_modes = {
        "visual_delta_object_commitment",
        "causal_visual_delta",
        "visual_dependence_commitment",
        "precision_mismatch_commitment",
        "source_localized_visual_commitment",
        "selective_visual_commitment",
        "semantic_uncertainty_visual_commitment",
    }
    if noun_mode not in visual_delta_modes and yes_no_mode not in visual_delta_modes:
        return next_token_scores, False
    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False
    if visual_logits is None or ablated_logits is None:
        return next_token_scores, False
    if visual_logits.shape != ablated_logits.shape or visual_logits.ndim != 2:
        return next_token_scores, False

    tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if tokenizer is None:
        return next_token_scores, False

    runtime_ctx = _get_runtime_context(model)
    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
    tau = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_tau", 0.0))
    temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_margin_temp", 0.75)))
    alpha = abs(float(_get_degf_option(model, model_kwargs, "degf_object_deferral_delta", 2.0)))
    scale = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_scale", 1.0))
    max_abs = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_object_commitment_max_abs_bias", 2.0)))
    source_localized_modes = {"source_localized_visual_commitment", "selective_visual_commitment"}
    uncertainty_modes = {"semantic_uncertainty_visual_commitment"}
    use_source_localized = noun_mode in source_localized_modes or yes_no_mode in source_localized_modes
    visual_log_probs = None
    ablated_log_probs = None
    if use_source_localized:
        visual_log_probs = torch.log_softmax(visual_logits.float(), dim=-1)
        ablated_log_probs = torch.log_softmax(ablated_logits.float(), dim=-1)

    adjusted = next_token_scores.clone()
    applied = False

    if (
        bool(_get_degf_option(model, model_kwargs, "degf_enable_yes_no_logit_bias", False))
        and yes_no_mode in visual_delta_modes
        and gen_step == 0
    ):
        yes_ids = set()
        no_ids = set()
        for text in ("Yes", " yes", "YES"):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                yes_ids.add(int(ids[0]))
        for text in ("No", " no", "NO"):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                no_ids.add(int(ids[0]))
        visual_yes_source = visual_log_probs if yes_no_mode in source_localized_modes and visual_log_probs is not None else visual_logits
        visual_no_source = visual_yes_source
        ablated_yes_source = ablated_log_probs if yes_no_mode in source_localized_modes and ablated_log_probs is not None else ablated_logits
        ablated_no_source = ablated_yes_source
        yes_logits = [float(visual_yes_source[0, token_id].detach().float().cpu()) for token_id in yes_ids if 0 <= token_id < visual_logits.shape[-1]]
        no_logits = [float(visual_no_source[0, token_id].detach().float().cpu()) for token_id in no_ids if 0 <= token_id < visual_logits.shape[-1]]
        yes_ablated = [float(ablated_yes_source[0, token_id].detach().float().cpu()) for token_id in yes_ids if 0 <= token_id < ablated_logits.shape[-1]]
        no_ablated = [float(ablated_no_source[0, token_id].detach().float().cpu()) for token_id in no_ids if 0 <= token_id < ablated_logits.shape[-1]]
        if yes_logits and no_logits and yes_ablated and no_ablated:
            visual_margin = max(yes_logits) - max(no_logits)
            ablated_margin = max(yes_ablated) - max(no_ablated)
            delta = visual_margin - ablated_margin
            evidence = math.tanh((delta - tau) / temp)
            if yes_no_mode in uncertainty_modes:
                margin = abs(visual_margin)
                tau_margin = float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_tau", 1.0))
                temp_margin = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_temp", 0.5)))
                uncertainty_gate = 1.0 / (1.0 + math.exp((margin - tau_margin) / temp_margin))
                evidence *= 0.5 + uncertainty_gate
            bias = 0.5 * alpha * scale * evidence
            if max_abs > 0.0:
                bias = max(-max_abs, min(max_abs, bias))
            vocab_size = int(adjusted.shape[-1])
            for token_id in yes_ids:
                if 0 <= token_id < vocab_size:
                    adjusted[0, token_id] = adjusted[0, token_id] + bias
                    applied = True
            for token_id in no_ids:
                if 0 <= token_id < vocab_size:
                    adjusted[0, token_id] = adjusted[0, token_id] - bias
                    applied = True

    if noun_mode not in visual_delta_modes:
        return (adjusted, True) if applied else (next_token_scores, False)

    topk = int(_get_degf_option(model, model_kwargs, "degf_object_deferral_topk", 0))
    if topk <= 0:
        topk = int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_topk", 6))
    topk = max(1, min(topk, int(next_token_scores.shape[-1])))

    generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
    if not isinstance(generated_nouns, set):
        generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
    unique_count = len(generated_nouns)
    start_after = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_start_after", 0)))

    length_start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 36.0))
    length_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 6.0)))
    length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - length_start) / length_temp))
    commitment_gate = 1.0 / (1.0 + math.exp(-(float(unique_count) - float(start_after)) / 1.0))
    object_weight = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 0.8)))
    hazard_gate = 0.5 + length_gate * (1.0 + object_weight * commitment_gate)
    top2_values, _ = torch.topk(next_token_scores[0].detach().float(), k=min(2, int(next_token_scores.shape[-1])))
    top2_margin = float((top2_values[0] - top2_values[1]).cpu()) if top2_values.numel() >= 2 else 0.0
    tau_margin = float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_tau", 1.0))
    temp_margin = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_temp", 0.5)))
    uncertainty_gate = 1.0 / (1.0 + math.exp((top2_margin - tau_margin) / temp_margin))

    _, top_indices = torch.topk(next_token_scores[0], k=topk)
    eos_ids = set()
    for eos_token_ids in (
        _get_degf_option(model, model_kwargs, "degf_eos_token_ids", None),
        _get_degf_option(model, model_kwargs, "degf_stop_token_ids", None),
    ):
        if eos_token_ids is None:
            continue
        if isinstance(eos_token_ids, int):
            eos_ids.add(int(eos_token_ids))
        else:
            eos_ids.update(int(token_id) for token_id in eos_token_ids if token_id is not None)
    for token_id in top_indices.tolist():
        token_text = _decode_single_token(tokenizer, int(token_id))
        role, token = _classify_token_role(token_text)
        if role != "noun" or not token:
            continue
        if noun_mode in source_localized_modes and visual_log_probs is not None and ablated_log_probs is not None:
            visual_value = float(visual_log_probs[0, int(token_id)].detach().float().cpu())
            ablated_value = float(ablated_log_probs[0, int(token_id)].detach().float().cpu())
        else:
            visual_value = float(visual_logits[0, int(token_id)].detach().float().cpu())
            ablated_value = float(ablated_logits[0, int(token_id)].detach().float().cpu())
        delta = visual_value - ablated_value
        evidence = math.tanh((delta - tau) / temp)
        if evidence >= 0.0:
            bias = 0.5 * alpha * scale * evidence
        else:
            novel_gate = 1.0
            if token.lower() not in generated_nouns and unique_count >= start_after:
                novel_gate += 0.5 * commitment_gate
            if noun_mode in uncertainty_modes:
                novel_gate *= 0.5 + uncertainty_gate
            bias = alpha * scale * evidence * hazard_gate * novel_gate
        if max_abs > 0.0:
            bias = max(-max_abs, min(max_abs, bias))
        if bias != 0.0:
            adjusted[0, int(token_id)] = adjusted[0, int(token_id)] + bias
            applied = True
            if noun_mode == "selective_visual_commitment" and bias < 0.0:
                safe_topk = max(topk + 4, 12)
                safe_topk = min(safe_topk, int(next_token_scores.shape[-1]))
                _, safe_indices = torch.topk(next_token_scores[0], k=safe_topk)
                safe_boost = min(0.35 * abs(bias), 0.5 * alpha * abs(scale))
                for safe_id in safe_indices.tolist():
                    if int(safe_id) == int(token_id) or int(safe_id) in eos_ids:
                        continue
                    safe_text = _decode_single_token(tokenizer, int(safe_id))
                    safe_role, _ = _classify_token_role(safe_text)
                    if safe_text.strip() and safe_role != "noun":
                        adjusted[0, int(safe_id)] = adjusted[0, int(safe_id)] + safe_boost
                        applied = True
                        break

    return (adjusted, True) if applied else (next_token_scores, False)


def _maybe_apply_self_object_ledger_commitment(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    mode = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
    self_ledger_modes = {
        "self_object_ledger",
        "self_ledger_object_commitment",
        "vlm_object_ledger",
        "self_object_ledger_visual_rescue",
        "active_self_object_ledger",
        "ledger_active_rescue",
    }
    if mode not in self_ledger_modes:
        return next_token_scores, False
    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    allowed_objects = _get_degf_option(model, model_kwargs, "degf_allowed_object_words", set())
    if not allowed_objects:
        return next_token_scores, False
    tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if tokenizer is None:
        return next_token_scores, False

    runtime_ctx = _get_runtime_context(model)
    generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
    if not isinstance(generated_nouns, set):
        generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
    unique_count = len(generated_nouns)
    start_after = max(0, int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_novel_start_after", 0)))

    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
    length_start = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_start", 30.0))
    length_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_progressive_temp", 7.0)))
    length_gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - length_start) / length_temp))
    commitment_gate = 1.0 / (1.0 + math.exp(-(float(unique_count) - float(start_after)) / 1.0))
    object_weight = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_later_object_scale", 0.8)))
    hazard_gate = 0.5 + length_gate * (1.0 + object_weight * commitment_gate)

    top2_values, _ = torch.topk(next_token_scores[0].detach().float(), k=min(2, int(next_token_scores.shape[-1])))
    margin = float((top2_values[0] - top2_values[1]).cpu()) if top2_values.numel() >= 2 else 0.0
    tau_margin = float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_tau", 1.0))
    temp_margin = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_temp", 0.5)))
    uncertainty_gate = 1.0 / (1.0 + math.exp((margin - tau_margin) / temp_margin))

    alpha = abs(float(_get_degf_option(model, model_kwargs, "degf_object_deferral_delta", 2.0)))
    scale = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_scale", 1.0))
    max_abs = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_object_commitment_max_abs_bias", 2.0)))
    rescue_modes = {"self_object_ledger_visual_rescue", "active_self_object_ledger", "ledger_active_rescue"}
    use_visual_rescue = mode in rescue_modes
    rescue_threshold = float(_get_degf_option(
        model,
        model_kwargs,
        "degf_noun_penalty_clip_threshold",
        _get_degf_option(model, model_kwargs, "degf_yes_no_clip_threshold", 0.78),
    ))
    rescue_temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_temp", 0.03)))
    topk = int(_get_degf_option(model, model_kwargs, "degf_object_deferral_topk", 0))
    if topk <= 0:
        topk = int(_get_degf_option(model, model_kwargs, "degf_noun_penalty_topk", 6))
    topk = max(1, min(topk, int(next_token_scores.shape[-1])))

    adjusted = next_token_scores.clone()
    applied = False
    _, top_indices = torch.topk(next_token_scores[0], k=topk)
    for token_id in top_indices.tolist():
        token_text = _decode_single_token(tokenizer, int(token_id))
        role, token = _classify_token_role(token_text)
        if role != "noun" or not token:
            continue
        in_ledger = _object_allowed_by_self_ledger(token, allowed_objects)
        if in_ledger:
            bias = 0.25 * alpha * scale * (1.0 - 0.5 * length_gate)
        else:
            rescue_gate = 0.0
            if use_visual_rescue:
                try:
                    risk = _compute_clip_grounding_risk_for_phrase(model, model_kwargs, token)
                except Exception:
                    risk = None
                if risk is not None:
                    support = rescue_threshold - float(risk)
                    rescue_gate = 1.0 / (1.0 + math.exp(-support / rescue_temp))
                    if support >= 0.0:
                        bias = 0.15 * alpha * scale * rescue_gate
                    elif token.lower() not in generated_nouns and unique_count >= start_after:
                        bias = -alpha * scale * hazard_gate * (0.5 + uncertainty_gate) * (1.0 - 0.5 * rescue_gate)
                    else:
                        continue
                elif token.lower() not in generated_nouns and unique_count >= start_after:
                    bias = -alpha * scale * hazard_gate * (0.5 + uncertainty_gate)
                else:
                    continue
            elif token.lower() not in generated_nouns and unique_count >= start_after:
                bias = -alpha * scale * hazard_gate * (0.5 + uncertainty_gate)
            else:
                continue
        if max_abs > 0.0:
            bias = max(-max_abs, min(max_abs, bias))
        if bias != 0.0:
            adjusted[0, int(token_id)] = adjusted[0, int(token_id)] + bias
            applied = True

    return (adjusted, True) if applied else (next_token_scores, False)


def _update_generated_noun_count(model: Any, tokenizer: Any, next_tokens: torch.LongTensor) -> None:
    if tokenizer is None or next_tokens.numel() != 1:
        return
    token_text = _decode_single_token(tokenizer, int(next_tokens[0].item()))
    role, token = _classify_token_role(token_text)
    if role != "noun" or not token:
        return
    runtime_ctx = _get_runtime_context(model)
    runtime_ctx["degf_generated_noun_count"] = int(runtime_ctx.get("degf_generated_noun_count", 0)) + 1
    generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
    if not isinstance(generated_nouns, set):
        generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
    generated_nouns.add(token.lower())
    runtime_ctx["degf_generated_nouns"] = generated_nouns


def _should_apply_adaptive_stop(
    model: Any,
    tokenizer: Any,
    next_tokens: torch.LongTensor,
    model_kwargs: Dict[str, Any],
) -> bool:
    mode = str(_get_degf_option(model, model_kwargs, "degf_adaptive_stop_mode", "none")).lower()
    if mode in {"", "none", "off", "false"}:
        return False
    if tokenizer is None or next_tokens.numel() != 1:
        return False

    runtime_ctx = _get_runtime_context(model)
    generated_steps = max(0, int(runtime_ctx.get("degf_generation_step", 0))) + 1
    min_steps = max(0, int(_get_degf_option(model, model_kwargs, "degf_adaptive_stop_min_steps", 0)))
    if generated_steps < min_steps:
        return False

    min_nouns = max(0, int(_get_degf_option(model, model_kwargs, "degf_adaptive_stop_min_nouns", 0)))
    noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
    unique_hazard_modes = {
        "unique_hazard_boundary_or_cap",
        "unique_object_hazard",
        "object_set_hazard",
        "novel_commitment_hazard",
    }
    if mode in unique_hazard_modes:
        generated_nouns = runtime_ctx.get("degf_generated_nouns", set())
        if not isinstance(generated_nouns, set):
            generated_nouns = set(generated_nouns) if isinstance(generated_nouns, (list, tuple)) else set()
        noun_count = len(generated_nouns)
    if noun_count < min_nouns:
        return False

    max_steps = max(0, int(_get_degf_option(model, model_kwargs, "degf_adaptive_stop_max_steps", 0)))
    noun_slope = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_adaptive_stop_noun_slope", 0.0)))
    min_cap = max(0, int(_get_degf_option(model, model_kwargs, "degf_adaptive_stop_min_cap", 0)))
    hazard_modes = {
        "hazard_boundary_or_cap",
        "dynamic_boundary_or_cap",
        "commitment_hazard",
        "sequential_hazard",
        *unique_hazard_modes,
    }
    if max_steps > 0 and mode in hazard_modes:
        over_budget = max(0.0, float(noun_count - min_nouns))
        effective_max_steps = int(round(float(max_steps) - noun_slope * over_budget))
        if min_cap > 0:
            effective_max_steps = max(min_cap, effective_max_steps)
        if generated_steps >= effective_max_steps:
            return True

    if mode in {"risk_budget", "budget", "after_min", "length_budget"}:
        return True
    if max_steps > 0 and generated_steps >= max_steps and mode in {
        "sentence_boundary_or_cap",
        "boundary_or_cap",
        "risk_boundary_or_cap",
    }:
        return True

    token_text = _decode_single_token(tokenizer, int(next_tokens[0].item()))
    normalized = _normalize_piece(token_text)
    stripped = normalized.strip()
    if not stripped:
        return False

    if mode in {"sentence_boundary", "boundary", "punct", "period"}:
        return stripped[-1] in {".", "!", "?"}
    if mode in {
        "sentence_boundary_or_cap",
        "boundary_or_cap",
        "risk_boundary_or_cap",
        *hazard_modes,
    }:
        return stripped[-1] in {".", "!", "?"}
    if mode in {"line_boundary", "newline"}:
        return "\n" in token_text
    if mode in {"boundary_or_newline", "sentence_or_newline"}:
        return stripped[-1] in {".", "!", "?"} or "\n" in token_text

    return False


def _maybe_apply_yes_no_logit_bias(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    if not bool(_get_degf_option(model, model_kwargs, "degf_enable_yes_no_logit_bias", False)):
        return next_token_scores, False
    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    runtime_ctx = _get_runtime_context(model)
    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
    if gen_step != 0:
        return next_token_scores, False

    bias = float(_get_degf_option(model, model_kwargs, "degf_yes_no_logit_bias", 0.0))
    if bias == 0.0:
        return next_token_scores, False

    tokenizer = _get_degf_option(model, model_kwargs, "degf_tokenizer", None)
    if tokenizer is None:
        return next_token_scores, False

    yes_forms = ("Yes", " yes", "Yes", " yes", "YES")
    no_forms = ("No", " no", "No", " no", "NO")
    yes_ids = set()
    no_ids = set()
    for text in yes_forms:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids.add(int(ids[0]))
    for text in no_forms:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) == 1:
            no_ids.add(int(ids[0]))

    mode = str(_get_degf_option(model, model_kwargs, "degf_yes_no_bias_mode", "constant")).lower()
    self_ledger_modes = {
        "self_object_ledger",
        "self_ledger_object_commitment",
        "vlm_object_ledger",
        "self_object_ledger_visual_rescue",
        "active_self_object_ledger",
        "ledger_active_rescue",
    }
    if mode in self_ledger_modes:
        phrase = str(_get_degf_option(model, model_kwargs, "degf_yes_no_object_phrase", "")).strip()
        allowed_objects = _get_degf_option(model, model_kwargs, "degf_allowed_object_words", set())
        scale = float(_get_degf_option(model, model_kwargs, "degf_yes_no_clip_scale", 1.0))
        direction = 1.0 if _object_allowed_by_self_ledger(phrase, allowed_objects) else -1.0
        risk = None
        threshold = float(_get_degf_option(model, model_kwargs, "degf_yes_no_clip_threshold", 0.78))
        if direction < 0.0 and mode in {"self_object_ledger_visual_rescue", "active_self_object_ledger", "ledger_active_rescue"}:
            temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_temp", 0.03)))
            try:
                risk = _compute_clip_grounding_risk_for_phrase(model, model_kwargs, phrase)
            except Exception:
                risk = None
            if risk is not None:
                support = threshold - float(risk)
                rescue_gate = 1.0 / (1.0 + math.exp(-support / temp))
                direction = 2.0 * rescue_gate - 1.0
        bias = direction * abs(bias) * scale
        try:
            yes_logits_for_log = [
                float(next_token_scores[0, token_id].detach().float().cpu())
                for token_id in yes_ids
                if 0 <= token_id < next_token_scores.shape[-1]
            ]
            no_logits_for_log = [
                float(next_token_scores[0, token_id].detach().float().cpu())
                for token_id in no_ids
                if 0 <= token_id < next_token_scores.shape[-1]
            ]
            raw_margin_for_log = (
                max(yes_logits_for_log) - max(no_logits_for_log)
                if yes_logits_for_log and no_logits_for_log
                else None
            )
            runtime_ctx = _get_runtime_context(model)
            runtime_ctx["degf_last_yes_no_object"] = phrase
            runtime_ctx["degf_last_yes_no_mode"] = mode
            runtime_ctx["degf_last_yes_no_clip_risk"] = float(risk) if risk is not None else None
            runtime_ctx["degf_last_yes_no_raw_margin"] = raw_margin_for_log
            runtime_ctx["degf_last_yes_no_bias"] = float(bias)
            runtime_ctx["degf_last_yes_no_threshold"] = float(threshold)
            runtime_ctx["degf_last_yes_no_ledger_hit"] = bool(
                _object_allowed_by_self_ledger(phrase, allowed_objects)
            )
        except Exception:
            pass
    if mode in {
        "clip",
        "clip_object",
        "object_clip",
        "clip_margin",
        "clip_margin_gate",
        "clip_linear",
        "clip_linear_margin",
        "clip_linear_margin_gate",
        "clip_linear_signed_margin_gate",
        "directional_clip_linear",
        "ledger_supported_clip_linear",
        "object_commitment_controller",
        "precision_balanced_object_commitment",
        "evidence_object_commitment_controller",
        "overtrust_object_commitment_controller",
        "soft_overtrust_object_commitment_controller",
        "active_soft_overtrust_object_commitment_controller",
        "prior_guarded_soft_overtrust_object_commitment_controller",
        "boundary_rescue_soft_overtrust_object_commitment_controller",
        "detector_calibrated_soft_overtrust_object_commitment_controller",
        "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
        "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
        "knockoff_soft_overtrust_object_commitment_controller",
        "visual_object_ledger",
        "object_acceptance_ledger",
        "evidence_competition_ledger",
        "object_evidence_ledger",
    }:
        phrase = str(_get_degf_option(model, model_kwargs, "degf_yes_no_object_phrase", "")).strip()
        threshold = float(_get_degf_option(model, model_kwargs, "degf_yes_no_clip_threshold", 0.78))
        scale = float(_get_degf_option(model, model_kwargs, "degf_yes_no_clip_scale", 1.0))
        try:
            risk = _compute_clip_grounding_risk_for_phrase(model, model_kwargs, phrase)
        except Exception:
            risk = None
        if risk is None:
            return next_token_scores, False
        if mode in {
            "clip_linear_signed_margin_gate",
                "directional_clip_linear",
                "ledger_supported_clip_linear",
                "object_commitment_controller",
                "precision_balanced_object_commitment",
                "evidence_object_commitment_controller",
                "overtrust_object_commitment_controller",
                "soft_overtrust_object_commitment_controller",
                "active_soft_overtrust_object_commitment_controller",
                "prior_guarded_soft_overtrust_object_commitment_controller",
                "boundary_rescue_soft_overtrust_object_commitment_controller",
                "detector_calibrated_soft_overtrust_object_commitment_controller",
                "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                "knockoff_soft_overtrust_object_commitment_controller",
                "visual_object_ledger",
                "object_acceptance_ledger",
                "evidence_competition_ledger",
                "object_evidence_ledger",
            }:
            yes_logits = [float(next_token_scores[0, token_id].detach().float().cpu()) for token_id in yes_ids if 0 <= token_id < next_token_scores.shape[-1]]
            no_logits = [float(next_token_scores[0, token_id].detach().float().cpu()) for token_id in no_ids if 0 <= token_id < next_token_scores.shape[-1]]
            if not yes_logits or not no_logits:
                return next_token_scores, False
            yes_margin = max(yes_logits) - max(no_logits)
            if mode == "clip_linear_signed_margin_gate":
                tau = float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_tau", 2.0))
                temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_temp", 0.6)))
                if float(risk) <= threshold or yes_margin <= 0.0:
                    return next_token_scores, False
                uncertainty_gate = 1.0 / (1.0 + math.exp((yes_margin - tau) / temp))
                # Only push uncertain yes commitments toward no when visual evidence is weak.
                bias = -0.5 * abs(bias) * scale * (float(risk) - threshold) * uncertainty_gate
            elif mode == "directional_clip_linear":
                support = threshold - float(risk)
                if support < 0.0 and yes_margin <= 0.0:
                    try:
                        runtime_ctx = _get_runtime_context(model)
                        runtime_ctx["degf_last_yes_no_object"] = phrase
                        runtime_ctx["degf_last_yes_no_mode"] = mode
                        runtime_ctx["degf_last_yes_no_clip_risk"] = float(risk)
                        runtime_ctx["degf_last_yes_no_raw_margin"] = float(yes_margin)
                        runtime_ctx["degf_last_yes_no_bias"] = 0.0
                        runtime_ctx["degf_last_yes_no_threshold"] = float(threshold)
                    except Exception:
                        pass
                    return next_token_scores, False
                bias = 0.5 * abs(bias) * scale * support
            elif mode == "ledger_supported_clip_linear":
                support = threshold - float(risk)
                base_bias = 0.5 * abs(bias) * scale * support
                allowed_objects = _get_degf_option(model, model_kwargs, "degf_allowed_object_words", set())
                ledger_hit = _object_allowed_by_self_ledger(phrase, allowed_objects)
                ledger_bonus = min(0.45, 0.01 * abs(bias) * scale)
                if ledger_hit and float(risk) <= threshold + 0.015:
                    bias = base_bias + ledger_bonus
                else:
                    bias = base_bias
            else:
                margin = abs(yes_margin)
                tau = float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_tau", 1.2))
                temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_temp", 0.5)))
                uncertainty_gate = 1.0 / (1.0 + math.exp((margin - tau) / temp))
                if mode in {
                    "overtrust_object_commitment_controller",
                    "soft_overtrust_object_commitment_controller",
                    "active_soft_overtrust_object_commitment_controller",
                    "prior_guarded_soft_overtrust_object_commitment_controller",
                    "boundary_rescue_soft_overtrust_object_commitment_controller",
                    "detector_calibrated_soft_overtrust_object_commitment_controller",
                    "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                    "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                    "knockoff_soft_overtrust_object_commitment_controller",
                }:
                    support = threshold - float(risk)
                    if mode in {
                        "knockoff_soft_overtrust_object_commitment_controller",
                        "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                        "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                    }:
                        try:
                            runtime_ctx = _get_runtime_context(model)
                            knockoff_margin = runtime_ctx.get("degf_last_yes_no_knockoff_margin")
                            if knockoff_margin is not None:
                                knockoff_target = float(_get_degf_option(
                                    model,
                                    model_kwargs,
                                    "degf_claim_knockoff_budget_margin",
                                    0.015,
                                ))
                                knockoff_scale = float(_get_degf_option(
                                    model,
                                    model_kwargs,
                                    "degf_claim_knockoff_budget_cost",
                                    1.0,
                                ))
                                apply_knockoff = True
                                if mode == "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller":
                                    detector_score = _get_degf_option(model, model_kwargs, "degf_yes_no_detector_score", None)
                                    detector_threshold = float(_get_degf_option(
                                        model,
                                        model_kwargs,
                                        "degf_owlvit_score_threshold",
                                        0.15,
                                    ))
                                    apply_knockoff = detector_score is None or float(detector_score) <= detector_threshold
                                if apply_knockoff:
                                    support += knockoff_scale * (float(knockoff_margin) - knockoff_target)
                        except Exception:
                            pass
                    if mode in {
                        "detector_calibrated_soft_overtrust_object_commitment_controller",
                        "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                        "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                    }:
                        try:
                            detector_score = _get_degf_option(model, model_kwargs, "degf_yes_no_detector_score", None)
                            if detector_score is not None:
                                detector_threshold = float(_get_degf_option(
                                    model,
                                    model_kwargs,
                                    "degf_owlvit_score_threshold",
                                    0.15,
                                ))
                                detector_weight = float(_get_degf_option(
                                    model,
                                    model_kwargs,
                                    "degf_owlvit_score_weight",
                                    0.15,
                                ))
                                detector_support = detector_weight * (float(detector_score) - detector_threshold)
                                support += detector_support
                                runtime_ctx = _get_runtime_context(model)
                                runtime_ctx["degf_last_yes_no_detector_score"] = float(detector_score)
                                runtime_ctx["degf_last_yes_no_detector_support"] = float(detector_support)
                        except Exception:
                            pass
                    if support < 0.0 and yes_margin > 0.0:
                        overtrust_gate = 1.0 / (1.0 + math.exp(-(yes_margin - tau) / temp))
                        if mode in {
                            "soft_overtrust_object_commitment_controller",
                            "active_soft_overtrust_object_commitment_controller",
                            "prior_guarded_soft_overtrust_object_commitment_controller",
                            "boundary_rescue_soft_overtrust_object_commitment_controller",
                            "detector_calibrated_soft_overtrust_object_commitment_controller",
                            "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                            "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                            "knockoff_soft_overtrust_object_commitment_controller",
                        }:
                            overtrust_gate *= 0.35
                        uncertainty_gate = max(uncertainty_gate, overtrust_gate)
                    if (
                        mode == "active_soft_overtrust_object_commitment_controller"
                        and support < 0.0
                        and yes_margin <= 0.0
                    ):
                        # The model is already refusing the object commitment. Pushing
                        # further toward "No" mainly hurts visually true but hard objects.
                        uncertainty_gate = 0.0
                # Same object-commitment controller as CHAIR with no sequence hazard term:
                # strong evidence accepts yes, weak evidence rejects yes, uncertainty controls strength.
                effective_support = support if mode in {
                    "detector_calibrated_soft_overtrust_object_commitment_controller",
                    "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                    "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                } else (threshold - float(risk))
                bias = 0.5 * abs(bias) * scale * effective_support * uncertainty_gate
                if (
                    mode == "boundary_rescue_soft_overtrust_object_commitment_controller"
                    and yes_margin < 0.0
                ):
                    # Rescue only fragile no-side decisions whose visual risk is close to
                    # the acceptance boundary. Strong no margins still keep their negative
                    # evidence bias, avoiding the FP leak seen in the fully active variant.
                    risk_band = max(
                        0.0,
                        float(_get_degf_option(
                            model,
                            model_kwargs,
                            "degf_claim_knockoff_budget_margin",
                            0.03,
                        )),
                    )
                    clip_temp = max(
                        1e-6,
                        float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_clip_temp", 0.03)),
                    )
                    rescue_strength = max(
                        0.0,
                        float(_get_degf_option(model, model_kwargs, "degf_object_deferral_delta", 2.0)),
                    )
                    boundary_gate = 1.0 / (1.0 + math.exp((-yes_margin - tau) / temp))
                    plausible_gate = 1.0 / (1.0 + math.exp((float(risk) - (threshold + risk_band)) / clip_temp))
                    bias += 0.5 * rescue_strength * boundary_gate * plausible_gate
        elif mode in {"clip_linear", "clip_linear_margin", "clip_linear_margin_gate"}:
            # Adding +/- this amount shifts the yes-no margin by alpha * (threshold - risk).
            bias = 0.5 * abs(bias) * scale * (threshold - float(risk))
        else:
            direction = -1.0 if float(risk) >= threshold else 1.0
            bias = direction * abs(bias) * scale
        if mode in {"clip_margin", "clip_margin_gate", "clip_linear_margin", "clip_linear_margin_gate"}:
            yes_logits = [float(next_token_scores[0, token_id].detach().float().cpu()) for token_id in yes_ids if 0 <= token_id < next_token_scores.shape[-1]]
            no_logits = [float(next_token_scores[0, token_id].detach().float().cpu()) for token_id in no_ids if 0 <= token_id < next_token_scores.shape[-1]]
            if not yes_logits or not no_logits:
                return next_token_scores, False
            yes_logit = max(yes_logits)
            no_logit = max(no_logits)
            margin = abs(yes_logit - no_logit)
            tau = float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_tau", 1.0))
            temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_yes_no_margin_temp", 0.5)))
            gate = 1.0 / (1.0 + math.exp((margin - tau) / temp))
            bias *= gate
        prior_words_raw = str(_get_degf_option(model, model_kwargs, "degf_noun_penalty_prior_words", "") or "")
        if prior_words_raw.strip():
            default_prior_shift = float(_get_degf_option(model, model_kwargs, "degf_noun_penalty_prior_extra_delta", 0.0))
            prior_shifts = {}
            for entry in prior_words_raw.split(","):
                item = entry.strip()
                if not item:
                    continue
                shift = default_prior_shift
                name = item
                for sep in ("=", ":"):
                    if sep in item:
                        maybe_name, maybe_shift = item.rsplit(sep, 1)
                        try:
                            shift = float(maybe_shift.strip())
                            name = maybe_name.strip()
                        except ValueError:
                            name = item
                        break
                if name:
                    prior_shifts[name.lower()] = shift
            phrase_norm = phrase.lower().strip()
            if phrase_norm in prior_shifts:
                prior_shift = float(prior_shifts[phrase_norm])
                if mode == "prior_guarded_soft_overtrust_object_commitment_controller":
                    try:
                        raw_margin = float(yes_margin)
                        risk_value = float(risk)
                        prior_risk_band = float(threshold) - 0.0075
                        margin_cap = float(_get_degf_option(
                            model,
                            model_kwargs,
                            "degf_yes_no_margin_tau",
                            1.0,
                        )) + 2.5
                        if risk_value >= prior_risk_band and 0.0 < raw_margin < margin_cap:
                            bias += prior_shift
                    except Exception:
                        pass
                else:
                    bias += prior_shift
        try:
            yes_logits_for_log = [
                float(next_token_scores[0, token_id].detach().float().cpu())
                for token_id in yes_ids
                if 0 <= token_id < next_token_scores.shape[-1]
            ]
            no_logits_for_log = [
                float(next_token_scores[0, token_id].detach().float().cpu())
                for token_id in no_ids
                if 0 <= token_id < next_token_scores.shape[-1]
            ]
            raw_margin_for_log = (
                max(yes_logits_for_log) - max(no_logits_for_log)
                if yes_logits_for_log and no_logits_for_log
                else None
            )
            runtime_ctx = _get_runtime_context(model)
            runtime_ctx["degf_last_yes_no_object"] = phrase
            runtime_ctx["degf_last_yes_no_mode"] = mode
            runtime_ctx["degf_last_yes_no_clip_risk"] = float(risk)
            runtime_ctx["degf_last_yes_no_raw_margin"] = raw_margin_for_log
            runtime_ctx["degf_last_yes_no_bias"] = float(bias)
            runtime_ctx["degf_last_yes_no_threshold"] = float(threshold)
            if mode in {
                "knockoff_soft_overtrust_object_commitment_controller",
                "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
            }:
                runtime_ctx["degf_last_yes_no_knockoff_adjusted"] = True
            if mode == "ledger_supported_clip_linear":
                allowed_objects = _get_degf_option(model, model_kwargs, "degf_allowed_object_words", set())
                runtime_ctx["degf_last_yes_no_ledger_hit"] = bool(
                    _object_allowed_by_self_ledger(phrase, allowed_objects)
                )
        except Exception:
            pass

    adjusted = next_token_scores.clone()
    vocab_size = int(adjusted.shape[-1])
    applied = False
    for token_id in yes_ids:
        if 0 <= token_id < vocab_size:
            adjusted[0, token_id] = adjusted[0, token_id] + bias
            applied = True
    for token_id in no_ids:
        if 0 <= token_id < vocab_size:
            adjusted[0, token_id] = adjusted[0, token_id] - bias
            applied = True
    return adjusted, applied


def _maybe_apply_eos_logit_bias(
    model: Any,
    next_token_scores: torch.Tensor,
    model_kwargs: Dict[str, Any],
) -> Tuple[torch.Tensor, bool]:
    if not bool(_get_degf_option(model, model_kwargs, "degf_enable_eos_logit_bias", False)):
        return next_token_scores, False
    if next_token_scores.ndim != 2 or next_token_scores.shape[0] != 1:
        return next_token_scores, False

    eos_token_ids = _get_degf_option(model, model_kwargs, "degf_eos_token_ids", None)
    stop_token_ids = _get_degf_option(model, model_kwargs, "degf_stop_token_ids", None)
    if eos_token_ids is None:
        eos_ids = []
    elif isinstance(eos_token_ids, int):
        eos_ids = [eos_token_ids]
    else:
        eos_ids = [int(token_id) for token_id in eos_token_ids if token_id is not None]
    if stop_token_ids is None:
        stop_ids = []
    elif isinstance(stop_token_ids, int):
        stop_ids = [stop_token_ids]
    else:
        stop_ids = [int(token_id) for token_id in stop_token_ids if token_id is not None]
    eos_ids = list(dict.fromkeys(eos_ids + stop_ids))
    if not eos_ids:
        return next_token_scores, False

    runtime_ctx = _get_runtime_context(model)
    gen_step = max(0, int(runtime_ctx.get("degf_generation_step", 0)))
    noun_count = int(runtime_ctx.get("degf_generated_noun_count", 0))
    min_nouns = max(0, int(_get_degf_option(model, model_kwargs, "degf_eos_bias_min_nouns", 0)))
    if noun_count < min_nouns:
        return next_token_scores, False

    bias = float(_get_degf_option(model, model_kwargs, "degf_eos_logit_bias", 0.0))
    if bias == 0.0:
        return next_token_scores, False
    start = float(_get_degf_option(model, model_kwargs, "degf_eos_bias_start", 40.0))
    temp = max(1e-6, float(_get_degf_option(model, model_kwargs, "degf_eos_bias_temp", 6.0)))
    object_scale = max(0.0, float(_get_degf_option(model, model_kwargs, "degf_eos_bias_object_scale", 0.0)))
    gate = 1.0 / (1.0 + math.exp(-(float(gen_step) - start) / temp))
    effective_bias = abs(bias) * gate * (1.0 + object_scale * float(noun_count))
    if effective_bias <= 0.0:
        return next_token_scores, False

    adjusted = next_token_scores.clone()
    vocab_size = int(adjusted.shape[-1])
    applied = False
    for token_id in eos_ids:
        if 0 <= token_id < vocab_size:
            adjusted[0, token_id] = adjusted[0, token_id] + effective_bias
            applied = True
    return adjusted, applied


@dataclass
class NounPhraseRiskCache:
    enabled: bool
    risk_threshold: float
    max_cache_size: int = 64
    prefix_tokens: List[str] = field(default_factory=list)
    noun_phrases: List[str] = field(default_factory=list)
    delayed_trigger: bool = False
    correction_next_step: bool = False

    def consume_correction_flag(self) -> bool:
        trigger = self.correction_next_step
        self.correction_next_step = False
        return trigger

    def observe_token(self, token_text: str, token_risk: Optional[float]) -> Tuple[str, str, bool]:
        role, token = _classify_token_role(token_text)
        if not self.enabled:
            return role, "", False

        risk_is_high = token_risk is not None and token_risk >= self.risk_threshold

        if role in ("adj", "quant"):
            if token:
                self.prefix_tokens.append(token)
            if risk_is_high:
                self.delayed_trigger = True
            return role, "", False

        if role == "noun":
            phrase_tokens = [t for t in self.prefix_tokens if t]
            if token:
                phrase_tokens.append(token)
            phrase = " ".join(phrase_tokens).strip() or token
            self.prefix_tokens.clear()

            if phrase:
                self.noun_phrases.append(phrase)
                if len(self.noun_phrases) > self.max_cache_size:
                    self.noun_phrases = self.noun_phrases[-self.max_cache_size:]

            should_trigger = bool(risk_is_high or self.delayed_trigger)
            self.delayed_trigger = False
            self.correction_next_step = should_trigger
            return role, phrase, should_trigger

        if role == "boundary":
            self.prefix_tokens.clear()
            self.delayed_trigger = False
            return role, "", False

        if token not in {"of", "and"}:
            self.prefix_tokens.clear()
            self.delayed_trigger = False
        return role, "", False


@dataclass
class PhraseRollbackCache:
    enabled: bool
    risk_threshold: float
    max_rollbacks: int = 2
    ban_steps: int = 1
    debug: bool = False
    active_start_len: Optional[int] = None
    active_snapshot: Optional[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = None
    active_token_ids: List[int] = field(default_factory=list)
    active_tokens: List[str] = field(default_factory=list)
    delayed_trigger: bool = False
    rollback_count: int = 0
    banned_by_pos: Dict[int, Dict[int, int]] = field(default_factory=dict)

    def _reset_phrase(self) -> None:
        self.active_start_len = None
        self.active_snapshot = None
        self.active_token_ids.clear()
        self.active_tokens.clear()
        self.delayed_trigger = False

    def apply_bans(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        if not self.enabled or scores.ndim != 2 or scores.shape[0] != 1:
            return scores, False
        pos = int(input_ids.shape[-1])
        bans = self.banned_by_pos.get(pos)
        if not bans:
            return scores, False
        adjusted = scores.clone()
        applied = False
        vocab_size = int(adjusted.shape[-1])
        expired = []
        for token_id, remaining in list(bans.items()):
            if 0 <= int(token_id) < vocab_size:
                adjusted[0, int(token_id)] = -float("inf")
                applied = True
            remaining -= 1
            if remaining <= 0:
                expired.append(token_id)
            else:
                bans[token_id] = remaining
        for token_id in expired:
            bans.pop(token_id, None)
        if not bans:
            self.banned_by_pos.pop(pos, None)
        return adjusted, applied

    def observe_token(
        self,
        token_text: str,
        token_id: int,
        token_risk: Optional[float],
        input_len_before_token: int,
        model_kwargs_before_token: Dict[str, Any],
        model_kwargs_pos_before_token: Dict[str, Any],
        model_kwargs_neg_before_token: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None

        role, token = _classify_token_role(token_text)
        risk_is_high = token_risk is not None and token_risk >= self.risk_threshold

        if role in ("adj", "quant"):
            if self.active_start_len is None:
                self.active_start_len = input_len_before_token
                self.active_snapshot = (
                    model_kwargs_before_token.copy(),
                    model_kwargs_pos_before_token.copy(),
                    model_kwargs_neg_before_token.copy(),
                )
            if token:
                self.active_tokens.append(token)
                self.active_token_ids.append(int(token_id))
            if risk_is_high:
                self.delayed_trigger = True
            return None

        if role == "noun" and token:
            if self.active_start_len is None:
                self.active_start_len = input_len_before_token
                self.active_snapshot = (
                    model_kwargs_before_token.copy(),
                    model_kwargs_pos_before_token.copy(),
                    model_kwargs_neg_before_token.copy(),
                )
            self.active_tokens.append(token)
            self.active_token_ids.append(int(token_id))
            phrase = " ".join(t for t in self.active_tokens if t).strip()
            should_rollback = bool(risk_is_high or self.delayed_trigger)
            if should_rollback and self.rollback_count < self.max_rollbacks and self.active_snapshot is not None:
                rollback_to = int(self.active_start_len)
                first_token_id = int(self.active_token_ids[0]) if self.active_token_ids else int(token_id)
                self.banned_by_pos.setdefault(rollback_to, {})[first_token_id] = max(1, int(self.ban_steps))
                self.rollback_count += 1
                event = {
                    "rollback_to": rollback_to,
                    "snapshot": self.active_snapshot,
                    "phrase": phrase,
                    "banned_token_id": first_token_id,
                    "risk": token_risk,
                }
                self._reset_phrase()
                return event
            self._reset_phrase()
            return None

        if role == "boundary" or token not in {"of", "and"}:
            self._reset_phrase()
        return None


def sample(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    logits_warper: Optional[LogitsProcessorList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
) -> Union[SampleOutput, torch.LongTensor]:
    # init values
    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList(MaxLengthCriteria(max_length=max_length))` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    logits_warper = logits_warper if logits_warper is not None else LogitsProcessorList()
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id

    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None
    model_kwargs["degf_eos_token_ids"] = eos_token_id
    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )

    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # keep track of which sequences are already finished
    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=input_ids.device)

    this_peer_finished = False  # used by synced_gpus only

    # auto-regressive generation
    model_kwargs_pos = model_kwargs.copy()
    model_kwargs_neg = model_kwargs.copy()
    
    print("use_ritual = ", model_kwargs.get("use_ritual"))
    print("use_vcd = ", model_kwargs.get("use_vcd"))
    print("use_m3id = ", model_kwargs.get("use_m3id"))
    print("use_diffusion = ", model_kwargs.get("use_diffusion"))
    
    print("pos = ", model_kwargs.get("degf_alpha_pos"))
    print("neg = ", model_kwargs.get("degf_alpha_neg"))
    print("beta = ", model_kwargs.get("degf_beta"))    
    
    t=0
    risk_count = 0
    token_count = 0
    risk_list = []
    risk_threshold = float(_get_degf_option(self, model_kwargs, "degf_risk_threshold", 0.1))
    np_cache = NounPhraseRiskCache(
        enabled=bool(_get_degf_option(self, model_kwargs, "degf_enable_np_cache", False)),
        risk_threshold=risk_threshold,
        max_cache_size=int(_get_degf_option(self, model_kwargs, "degf_np_cache_size", 64)),
    )
    degf_tokenizer = _get_degf_option(self, model_kwargs, "degf_tokenizer", None)
    risk_metric = str(_get_degf_option(self, model_kwargs, "degf_risk_metric", "clip")).lower()
    use_clip_risk_prefilter = risk_metric == "clip"
    sd_feedback_enabled = bool(_get_degf_option(self, model_kwargs, "degf_enable_sd_logit_intervention", False))
    noun_penalty_enabled = bool(_get_degf_option(self, model_kwargs, "degf_enable_noun_logit_penalty", False))
    logit_intervention_enabled = sd_feedback_enabled or noun_penalty_enabled
    np_cache_active = np_cache.enabled and degf_tokenizer is not None and use_clip_risk_prefilter
    sd_np_cache = NounPhraseRiskCache(
        enabled=logit_intervention_enabled and degf_tokenizer is not None,
        risk_threshold=risk_threshold,
        max_cache_size=int(_get_degf_option(self, model_kwargs, "degf_np_cache_size", 64)),
    )
    phrase_rollback = PhraseRollbackCache(
        enabled=bool(_get_degf_option(self, model_kwargs, "degf_enable_phrase_rollback", False))
        and degf_tokenizer is not None
        and use_clip_risk_prefilter
        and streamer is None,
        risk_threshold=risk_threshold,
        max_rollbacks=int(_get_degf_option(self, model_kwargs, "degf_phrase_rollback_max", 2)),
        ban_steps=int(_get_degf_option(self, model_kwargs, "degf_phrase_rollback_ban_steps", 1)),
        debug=bool(_get_degf_option(self, model_kwargs, "degf_debug_np_cache", False)),
    )
    
    initial_input_len = int(input_ids.shape[-1])

    while True:
        runtime_ctx = _get_runtime_context(self)
        runtime_ctx["degf_generation_step"] = max(0, int(input_ids.shape[-1]) - initial_input_len)
        outputs_pos = None
        outputs_neg = None
        force_correction_this_step = np_cache.consume_correction_flag() if np_cache_active else False
        force_sd_intervention_this_step = sd_np_cache.delayed_trigger if sd_np_cache.enabled else False
        token_risk_value = None
        apply_sd_intervention_this_step = False
        model_kwargs_before_step = model_kwargs.copy()
        model_kwargs_pos_before_step = model_kwargs_pos.copy()
        model_kwargs_neg_before_step = model_kwargs_neg.copy()

        if synced_gpus:
            # Under synced_gpus the `forward` call must continue until all gpus complete their sequence.
            # The following logic allows an early break if all peers finished generating their sequence
            this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(input_ids.device)
            # send 0.0 if we finished, 1.0 otherwise
            dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
            # did all peers finish? the reduced sum will be 0.0 then
            if this_peer_finished_flag.item() == 0.0:
                break

        # prepare model inputs
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
        # image_size: 336x336

        # forward pass to get next token
        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions, # True
            output_hidden_states=output_hidden_states
        )

        if synced_gpus and this_peer_finished:
            continue  # don't waste resources running the code we don't need

        next_token_logits = outputs.logits[:, -1, :]
        next_token_logits_neg = None
        
        ## For complementive & contrastive decoding
        use_ritual = model_kwargs.get("use_ritual")
        use_vcd = model_kwargs.get("use_vcd")
        use_m3id = model_kwargs.get("use_m3id")
        use_diffusion = model_kwargs.get("use_diffusion")
        
        if use_ritual or use_vcd or use_m3id or use_diffusion:
            next_token_logits_pos = next_token_logits
            next_token_logits_neg = next_token_logits

            if model_kwargs["images_pos"] is not None and use_ritual:
                model_inputs_pos = self.prepare_inputs_for_generation_pos(input_ids, **model_kwargs_pos)
                outputs_pos = self(
                    **model_inputs_pos,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_pos = outputs_pos.logits[:, -1, :]

            elif model_kwargs["images_neg"] is not None and use_vcd:
                model_inputs_neg = self.prepare_inputs_for_generation_neg(input_ids, **model_kwargs_neg)
                outputs_neg = self(
                    **model_inputs_neg,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_neg = outputs_neg.logits[:, -1, :]
            elif use_m3id:
                model_inputs_neg = self.prepare_inputs_for_generation_m3id(input_ids, **model_kwargs_neg)
                outputs_neg = self(
                    **model_inputs_neg,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_neg = outputs_neg.logits[:, -1, :]
            elif model_kwargs["images_neg"] is not None and use_diffusion:
                model_inputs_neg = self.prepare_inputs_for_generation_neg(input_ids, **model_kwargs_neg)
                outputs_neg = self(
                    **model_inputs_neg,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_neg = outputs_neg.logits[:, -1, :]
                
                
            degf_alpha_pos = model_kwargs.get("degf_alpha_pos") if model_kwargs.get("degf_alpha_pos") is not None else 3
            degf_alpha_neg = model_kwargs.get("degf_alpha_neg") if model_kwargs.get("degf_alpha_neg") is not None else 1
            degf_beta = model_kwargs.get("degf_beta") if model_kwargs.get("degf_beta") is not None else 0.1

            # set cutoff for Adaptive Plausibility Constraints
            cutoff = torch.log(torch.tensor(degf_beta)) + next_token_logits.max(dim=-1, keepdim=True).values
            
            if use_ritual:
                diffs = (next_token_logits + degf_alpha_pos * next_token_logits_pos)
            elif use_vcd:
                dynamic_mode = str(_get_degf_option(self, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
                yes_no_mode = str(_get_degf_option(self, model_kwargs, "degf_yes_no_bias_mode", "constant")).lower()
                if dynamic_mode in {
                    "visual_delta_object_commitment",
                    "causal_visual_delta",
                    "visual_dependence_commitment",
                    "precision_mismatch_commitment",
                    "source_localized_visual_commitment",
                    "selective_visual_commitment",
                    "semantic_uncertainty_visual_commitment",
                } or yes_no_mode in {
                    "visual_delta_object_commitment",
                    "causal_visual_delta",
                    "visual_dependence_commitment",
                    "precision_mismatch_commitment",
                    "source_localized_visual_commitment",
                    "selective_visual_commitment",
                    "semantic_uncertainty_visual_commitment",
                }:
                    diffs = next_token_logits
                else:
                    diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
            elif use_m3id:
                gamma_t = torch.exp(torch.tensor(-0.02*t))
                diffs = next_token_logits + (next_token_logits - next_token_logits_neg)*(1-gamma_t)/gamma_t
                t += 1
            elif use_diffusion:
                if use_clip_risk_prefilter:
                    token_risk_value = _estimate_top1_clip_grounding_risk(
                        self,
                        model_kwargs,
                        degf_tokenizer,
                        next_token_logits,
                    )
                    if token_risk_value is None:
                        token_risk_value = 0.0
                    risk_list.append(format(token_risk_value, '.4f'))
                else:
                    token_risk_value = 0.0
                    risk_list.append("disabled")

                if not use_clip_risk_prefilter:
                    risk_count += 1
                    token_count += 1
                    if logit_intervention_enabled:
                        diffs = next_token_logits
                        apply_sd_intervention_this_step = True
                    else:
                        diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
                elif np_cache_active:
                    # With NP cache enabled, correction is delayed until a noun (or noun phrase end) confirms the trigger.
                    if force_correction_this_step or force_sd_intervention_this_step:
                        risk_count += 1
                        token_count += 1
                        if logit_intervention_enabled:
                            diffs = next_token_logits
                            apply_sd_intervention_this_step = True
                        else:
                            diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
                    else:
                        token_count += 1
                        diffs = next_token_logits if logit_intervention_enabled else next_token_logits + degf_alpha_pos * next_token_logits_neg
                else:
                    if token_risk_value < risk_threshold and not force_sd_intervention_this_step:
                        token_count += 1
                        diffs = next_token_logits if logit_intervention_enabled else next_token_logits + degf_alpha_pos * next_token_logits_neg
                    else:
                        risk_count += 1
                        token_count += 1
                        if logit_intervention_enabled:
                            diffs = next_token_logits
                            apply_sd_intervention_this_step = True
                        else:
                            diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
            
            logits = diffs.masked_fill(next_token_logits < cutoff, -float("inf"))

            logits = logits_processor(input_ids, logits)
            logits, _ = _maybe_apply_eos_logit_bias(self, logits, model_kwargs)
            logits = logits_warper(input_ids, logits)

            next_token_scores = logits
            fallback_token_scores = logits
            next_token_scores, _ = phrase_rollback.apply_bans(input_ids, next_token_scores)
            next_tokens = _sample_from_scores(next_token_scores, fallback_token_scores)
            
        else:
            next_token_scores = logits_processor(input_ids, next_token_logits)
            next_token_scores, _ = _maybe_apply_eos_logit_bias(self, next_token_scores, model_kwargs)
            next_token_scores = logits_warper(input_ids, next_token_scores)
            fallback_token_scores = next_token_scores
            next_token_scores, _ = phrase_rollback.apply_bans(input_ids, next_token_scores)
            next_tokens = _sample_from_scores(next_token_scores, fallback_token_scores)

        if apply_sd_intervention_this_step:
            runtime_ctx = _get_runtime_context(self)
            runtime_ctx["degf_sd_prefix_tokens"] = list(sd_np_cache.prefix_tokens)
            next_token_scores, noun_penalty_applied = _maybe_apply_noun_logit_penalty(self, next_token_scores, model_kwargs)
            next_token_scores, sd_intervened = _maybe_apply_sd_logit_intervention(self, next_token_scores, model_kwargs)
            sd_intervened = sd_intervened or noun_penalty_applied
        else:
            sd_intervened = False
        next_token_scores, yes_no_bias_applied = _maybe_apply_yes_no_logit_bias(self, next_token_scores, model_kwargs)
        next_token_scores, object_ledger_applied = _maybe_apply_visual_object_ledger(
            self,
            next_token_scores,
            model_kwargs,
        )
        next_token_scores, visual_delta_applied = _maybe_apply_visual_delta_object_commitment(
            self,
            next_token_scores,
            model_kwargs,
            next_token_logits,
            next_token_logits_neg,
        )
        next_token_scores, self_ledger_applied = _maybe_apply_self_object_ledger_commitment(
            self,
            next_token_scores,
            model_kwargs,
        )
        next_token_scores, object_evidence_applied = _maybe_apply_object_commitment_evidence_bias(
            self,
            next_token_scores,
            model_kwargs,
        )
        next_token_scores, object_deferral_applied = _maybe_apply_object_commitment_deferral(
            self,
            next_token_scores,
            model_kwargs,
        )
        sd_intervened = (
            sd_intervened
            or yes_no_bias_applied
            or object_ledger_applied
            or visual_delta_applied
            or self_ledger_applied
            or object_evidence_applied
            or object_deferral_applied
        )
        if sd_intervened:
            fallback_token_scores = next_token_scores
            next_token_scores, _ = phrase_rollback.apply_bans(input_ids, next_token_scores)
            next_tokens = _sample_from_scores(next_token_scores, fallback_token_scores)
        _maybe_log_attention_diagnostic(self, input_ids, outputs, next_token_scores, next_tokens, model_kwargs)

        if use_diffusion and sd_np_cache.enabled and next_tokens.numel() == 1:
            token_text = _decode_single_token(degf_tokenizer, int(next_tokens[0].item()))
            selected_token_risk = token_risk_value
            if use_clip_risk_prefilter:
                token_phrase = _token_to_candidate_phrase(token_text)
                selected_token_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, token_phrase)
                if selected_token_risk is None:
                    selected_token_risk = token_risk_value
            sd_np_cache.observe_token(token_text, selected_token_risk)

        if use_diffusion and np_cache_active and next_tokens.numel() == 1:
            token_text = _decode_single_token(degf_tokenizer, int(next_tokens[0].item()))
            token_phrase = _token_to_candidate_phrase(token_text)
            cached_token_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, token_phrase)
            if cached_token_risk is None:
                cached_token_risk = token_risk_value
            _, phrase, triggered = np_cache.observe_token(token_text, cached_token_risk)
            if triggered and bool(_get_degf_option(self, model_kwargs, "degf_debug_np_cache", False)):
                print(f"[DeGF NP cache] trigger next-step correction for phrase: '{phrase}'")

        if use_diffusion and phrase_rollback.enabled and next_tokens.numel() == 1:
            token_id = int(next_tokens[0].item())
            token_text = _decode_single_token(degf_tokenizer, token_id)
            role, token = _classify_token_role(token_text)
            rollback_risk = token_risk_value
            if role == "noun" and token:
                phrase_tokens = [t for t in phrase_rollback.active_tokens if t]
                phrase_tokens.append(token)
                rollback_phrase = " ".join(phrase_tokens).strip()
                rollback_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, rollback_phrase)
            elif role in ("adj", "quant") and token:
                rollback_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, token)
            if rollback_risk is None:
                rollback_risk = token_risk_value
            rollback_event = phrase_rollback.observe_token(
                token_text=token_text,
                token_id=token_id,
                token_risk=rollback_risk,
                input_len_before_token=int(input_ids.shape[-1]),
                model_kwargs_before_token=model_kwargs_before_step,
                model_kwargs_pos_before_token=model_kwargs_pos_before_step,
                model_kwargs_neg_before_token=model_kwargs_neg_before_step,
            )
            if rollback_event is not None:
                rollback_to = int(rollback_event["rollback_to"])
                input_ids = input_ids[:, :rollback_to]
                model_kwargs, model_kwargs_pos, model_kwargs_neg = rollback_event["snapshot"]
                if phrase_rollback.debug:
                    print(
                        "[DeGF phrase rollback] "
                        f"phrase={rollback_event['phrase']!r} risk={rollback_event['risk']} "
                        f"rollback_to={rollback_to} ban_token={rollback_event['banned_token_id']}"
                    )
                continue

        _update_generated_noun_count(self, degf_tokenizer, next_tokens)
        adaptive_stop_this_step = _should_apply_adaptive_stop(self, degf_tokenizer, next_tokens, model_kwargs)

        # Store scores, attentions and hidden_states when required
        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)

            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        # finished sentences should have their next token be a padding token
        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        # update generated ids, model inputs, and length for next step
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )

        if use_ritual:
            model_kwargs_pos = self._update_model_kwargs_for_generation(
                outputs_pos, model_kwargs_pos, is_encoder_decoder=self.config.is_encoder_decoder
            )
        if outputs_neg is not None:
            model_kwargs_neg = self._update_model_kwargs_for_generation(
                outputs_neg, model_kwargs_neg, is_encoder_decoder=self.config.is_encoder_decoder
            )
            
        # if eos_token was found in one sentence, set sentence to finished
        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1).ne(eos_token_id_tensor.unsqueeze(1)).prod(dim=0)
            )

            # stop when each sentence is finished
            if unfinished_sequences.max() == 0:
                this_peer_finished = True

        # stop if we exceed the maximum length
        if stopping_criteria(input_ids, scores):
            this_peer_finished = True
        if adaptive_stop_this_step:
            this_peer_finished = True

        if this_peer_finished and not synced_gpus:
            break

    print("risk_count: ", risk_count, "| token_count: ", token_count)
    
    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return SampleEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
            )
        else:
            return SampleDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
            )
    else:
        return input_ids, risk_list
    

def greedy_search(
    self,
    input_ids: torch.LongTensor,
    logits_processor: Optional[LogitsProcessorList] = None,
    stopping_criteria: Optional[StoppingCriteriaList] = None,
    max_length: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    eos_token_id: Optional[Union[int, List[int]]] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    output_scores: Optional[bool] = None,
    return_dict_in_generate: Optional[bool] = None,
    synced_gpus: bool = False,
    streamer: Optional["BaseStreamer"] = None,
    **model_kwargs,
) -> Union[SampleOutput, torch.LongTensor]:
    # init values
    logits_processor = logits_processor if logits_processor is not None else LogitsProcessorList()
    stopping_criteria = stopping_criteria if stopping_criteria is not None else StoppingCriteriaList()
    if max_length is not None:
        warnings.warn(
            "`max_length` is deprecated in this function, use"
            " `stopping_criteria=StoppingCriteriaList(MaxLengthCriteria(max_length=max_length))` instead.",
            UserWarning,
        )
        stopping_criteria = validate_stopping_criteria(stopping_criteria, max_length)
    pad_token_id = pad_token_id if pad_token_id is not None else self.generation_config.pad_token_id
    eos_token_id = eos_token_id if eos_token_id is not None else self.generation_config.eos_token_id

    if isinstance(eos_token_id, int):
        eos_token_id = [eos_token_id]
    eos_token_id_tensor = torch.tensor(eos_token_id).to(input_ids.device) if eos_token_id is not None else None
    model_kwargs["degf_eos_token_ids"] = eos_token_id
    output_scores = output_scores if output_scores is not None else self.generation_config.output_scores
    output_attentions = (
        output_attentions if output_attentions is not None else self.generation_config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.generation_config.output_hidden_states
    )

    return_dict_in_generate = (
        return_dict_in_generate
        if return_dict_in_generate is not None
        else self.generation_config.return_dict_in_generate
    )

    # init attention / hidden states / scores tuples
    scores = () if (return_dict_in_generate and output_scores) else None
    decoder_attentions = () if (return_dict_in_generate and output_attentions) else None
    cross_attentions = () if (return_dict_in_generate and output_attentions) else None
    decoder_hidden_states = () if (return_dict_in_generate and output_hidden_states) else None

    # if model is an encoder-decoder, retrieve encoder attention weights and hidden states
    if return_dict_in_generate and self.config.is_encoder_decoder:
        encoder_attentions = model_kwargs["encoder_outputs"].get("attentions") if output_attentions else None
        encoder_hidden_states = (
            model_kwargs["encoder_outputs"].get("hidden_states") if output_hidden_states else None
        )

    # keep track of which sequences are already finished
    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=input_ids.device)

    this_peer_finished = False  # used by synced_gpus only

    # auto-regressive generation
    model_kwargs_pos = model_kwargs.copy()
    model_kwargs_neg = model_kwargs.copy()
    
    print("use_ritual = ", model_kwargs.get("use_ritual"))
    print("use_vcd = ", model_kwargs.get("use_vcd"))
    print("use_m3id = ", model_kwargs.get("use_m3id"))
    print("use_diffusion = ", model_kwargs.get("use_diffusion"))
    
    print("pos = ", model_kwargs.get("degf_alpha_pos"))
    print("neg = ", model_kwargs.get("degf_alpha_neg"))
    print("beta = ", model_kwargs.get("degf_beta"))    
    
    t=0
    risk_count = 0
    token_count = 0
    risk_list = []
    risk_threshold = float(_get_degf_option(self, model_kwargs, "degf_risk_threshold", 0.1))
    np_cache = NounPhraseRiskCache(
        enabled=bool(_get_degf_option(self, model_kwargs, "degf_enable_np_cache", False)),
        risk_threshold=risk_threshold,
        max_cache_size=int(_get_degf_option(self, model_kwargs, "degf_np_cache_size", 64)),
    )
    degf_tokenizer = _get_degf_option(self, model_kwargs, "degf_tokenizer", None)
    risk_metric = str(_get_degf_option(self, model_kwargs, "degf_risk_metric", "clip")).lower()
    use_clip_risk_prefilter = risk_metric == "clip"
    sd_feedback_enabled = bool(_get_degf_option(self, model_kwargs, "degf_enable_sd_logit_intervention", False))
    noun_penalty_enabled = bool(_get_degf_option(self, model_kwargs, "degf_enable_noun_logit_penalty", False))
    logit_intervention_enabled = sd_feedback_enabled or noun_penalty_enabled
    np_cache_active = np_cache.enabled and degf_tokenizer is not None and use_clip_risk_prefilter
    sd_np_cache = NounPhraseRiskCache(
        enabled=logit_intervention_enabled and degf_tokenizer is not None,
        risk_threshold=risk_threshold,
        max_cache_size=int(_get_degf_option(self, model_kwargs, "degf_np_cache_size", 64)),
    )
    phrase_rollback = PhraseRollbackCache(
        enabled=bool(_get_degf_option(self, model_kwargs, "degf_enable_phrase_rollback", False))
        and degf_tokenizer is not None
        and use_clip_risk_prefilter
        and streamer is None,
        risk_threshold=risk_threshold,
        max_rollbacks=int(_get_degf_option(self, model_kwargs, "degf_phrase_rollback_max", 2)),
        ban_steps=int(_get_degf_option(self, model_kwargs, "degf_phrase_rollback_ban_steps", 1)),
        debug=bool(_get_degf_option(self, model_kwargs, "degf_debug_np_cache", False)),
    )
    
    initial_input_len = int(input_ids.shape[-1])

    while True:
        runtime_ctx = _get_runtime_context(self)
        runtime_ctx["degf_generation_step"] = max(0, int(input_ids.shape[-1]) - initial_input_len)
        outputs_pos = None
        outputs_neg = None
        force_correction_this_step = np_cache.consume_correction_flag() if np_cache_active else False
        force_sd_intervention_this_step = sd_np_cache.delayed_trigger if sd_np_cache.enabled else False
        token_risk_value = None
        apply_sd_intervention_this_step = False
        model_kwargs_before_step = model_kwargs.copy()
        model_kwargs_pos_before_step = model_kwargs_pos.copy()
        model_kwargs_neg_before_step = model_kwargs_neg.copy()

        if synced_gpus:
            # Under synced_gpus the `forward` call must continue until all gpus complete their sequence.
            # The following logic allows an early break if all peers finished generating their sequence
            this_peer_finished_flag = torch.tensor(0.0 if this_peer_finished else 1.0).to(input_ids.device)
            # send 0.0 if we finished, 1.0 otherwise
            dist.all_reduce(this_peer_finished_flag, op=dist.ReduceOp.SUM)
            # did all peers finish? the reduced sum will be 0.0 then
            if this_peer_finished_flag.item() == 0.0:
                break

        # prepare model inputs
        model_inputs = self.prepare_inputs_for_generation(input_ids, **model_kwargs)
        # image_size: 336x336

        # forward pass to get next token
        outputs = self(
            **model_inputs,
            return_dict=True,
            output_attentions=output_attentions, # True
            output_hidden_states=output_hidden_states
        )

        if synced_gpus and this_peer_finished:
            continue  # don't waste resources running the code we don't need

        next_token_logits = outputs.logits[:, -1, :]
        next_token_logits_neg = None
        
        ## For complementive & contrastive decoding
        use_ritual = model_kwargs.get("use_ritual")
        use_vcd = model_kwargs.get("use_vcd")
        use_m3id = model_kwargs.get("use_m3id")
        use_diffusion = model_kwargs.get("use_diffusion")
        
        if use_ritual or use_vcd or use_m3id or use_diffusion:
            next_token_logits_pos = next_token_logits
            next_token_logits_neg = next_token_logits

            if model_kwargs["images_pos"] is not None and use_ritual:
                model_inputs_pos = self.prepare_inputs_for_generation_pos(input_ids, **model_kwargs_pos)
                outputs_pos = self(
                    **model_inputs_pos,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_pos = outputs_pos.logits[:, -1, :]

            elif model_kwargs["images_neg"] is not None and use_vcd:
                model_inputs_neg = self.prepare_inputs_for_generation_neg(input_ids, **model_kwargs_neg)
                outputs_neg = self(
                    **model_inputs_neg,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_neg = outputs_neg.logits[:, -1, :]
            elif use_m3id:
                model_inputs_neg = self.prepare_inputs_for_generation_m3id(input_ids, **model_kwargs_neg)
                outputs_neg = self(
                    **model_inputs_neg,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_neg = outputs_neg.logits[:, -1, :]
            elif model_kwargs["images_neg"] is not None and use_diffusion:
                model_inputs_neg = self.prepare_inputs_for_generation_neg(input_ids, **model_kwargs_neg)
                outputs_neg = self(
                    **model_inputs_neg,
                    return_dict=True,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states
                )
                next_token_logits_neg = outputs_neg.logits[:, -1, :]
                
                
            degf_alpha_pos = model_kwargs.get("degf_alpha_pos") if model_kwargs.get("degf_alpha_pos") is not None else 3
            degf_alpha_neg = model_kwargs.get("degf_alpha_neg") if model_kwargs.get("degf_alpha_neg") is not None else 1
            degf_beta = model_kwargs.get("degf_beta") if model_kwargs.get("degf_beta") is not None else 0.1

            # set cutoff for Adaptive Plausibility Constraints
            cutoff = torch.log(torch.tensor(degf_beta)) + next_token_logits.max(dim=-1, keepdim=True).values
            
            if use_ritual:
                diffs = (next_token_logits + degf_alpha_pos * next_token_logits_pos)
            elif use_vcd:
                dynamic_mode = str(_get_degf_option(self, model_kwargs, "degf_noun_penalty_dynamic_mode", "none")).lower()
                yes_no_mode = str(_get_degf_option(self, model_kwargs, "degf_yes_no_bias_mode", "constant")).lower()
                if dynamic_mode in {
                    "visual_delta_object_commitment",
                    "causal_visual_delta",
                    "visual_dependence_commitment",
                    "precision_mismatch_commitment",
                    "source_localized_visual_commitment",
                    "selective_visual_commitment",
                    "semantic_uncertainty_visual_commitment",
                } or yes_no_mode in {
                    "visual_delta_object_commitment",
                    "causal_visual_delta",
                    "visual_dependence_commitment",
                    "precision_mismatch_commitment",
                    "source_localized_visual_commitment",
                    "selective_visual_commitment",
                    "semantic_uncertainty_visual_commitment",
                }:
                    diffs = next_token_logits
                else:
                    diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
            elif use_m3id:
                gamma_t = torch.exp(torch.tensor(-0.02*t))
                diffs = next_token_logits + (next_token_logits - next_token_logits_neg)*(1-gamma_t)/gamma_t
                t += 1
            elif use_diffusion:
                # calculate kl divergence
                # kl = nn.functional.kl_div(nn.functional.log_softmax(next_token_logits_neg, dim=-1), nn.functional.softmax(next_token_logits, dim=-1), reduction='batchmean')
                # if kl < 0.5:
                #     diffs = next_token_logits + degf_alpha_pos * next_token_logits_pos
                # else:
                #     diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
                # diffs = (1 + (kl + 0.5)) * next_token_logits - (kl + 0.5) * next_token_logits_neg
                if use_clip_risk_prefilter:
                    token_risk_value = _estimate_top1_clip_grounding_risk(
                        self,
                        model_kwargs,
                        degf_tokenizer,
                        next_token_logits,
                    )
                    if token_risk_value is None:
                        token_risk_value = 0.0
                    risk_list.append(format(token_risk_value, '.4f'))
                else:
                    token_risk_value = 0.0
                    risk_list.append("disabled")

                if not use_clip_risk_prefilter:
                    risk_count += 1
                    token_count += 1
                    if logit_intervention_enabled:
                        diffs = next_token_logits
                        apply_sd_intervention_this_step = True
                    else:
                        diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
                elif np_cache_active:
                    # With NP cache enabled, correction is delayed until a noun (or noun phrase end) confirms the trigger.
                    if force_correction_this_step or force_sd_intervention_this_step:
                        risk_count += 1
                        token_count += 1
                        if logit_intervention_enabled:
                            diffs = next_token_logits
                            apply_sd_intervention_this_step = True
                        else:
                            diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
                    else:
                        token_count += 1
                        diffs = next_token_logits if logit_intervention_enabled else next_token_logits + degf_alpha_pos * next_token_logits_neg
                else:
                    if token_risk_value < risk_threshold and not force_sd_intervention_this_step:
                        token_count += 1
                        diffs = next_token_logits if logit_intervention_enabled else next_token_logits + degf_alpha_pos * next_token_logits_neg
                    else:
                        risk_count += 1
                        token_count += 1
                        if logit_intervention_enabled:
                            diffs = next_token_logits
                            apply_sd_intervention_this_step = True
                        else:
                            diffs = (1 + degf_alpha_neg) * next_token_logits - degf_alpha_neg * next_token_logits_neg
            
            logits = diffs.masked_fill(next_token_logits < cutoff, -float("inf"))

            ## degf_comments: apply temperature warping and top-k filtering in contrastive decoding
            logits = logits_processor(input_ids, logits)
            # logits = logits_warper(input_ids, logits)

            next_token_scores = logits
            fallback_token_scores = logits
            next_token_scores, _ = phrase_rollback.apply_bans(input_ids, next_token_scores)
            next_tokens = _argmax_from_scores(next_token_scores, fallback_token_scores)
            
        else:
            next_token_scores = logits_processor(input_ids, next_token_logits)
            # next_token_scores = logits_warper(input_ids, next_token_scores)
            fallback_token_scores = next_token_scores
            next_token_scores, _ = phrase_rollback.apply_bans(input_ids, next_token_scores)
            next_tokens = _argmax_from_scores(next_token_scores, fallback_token_scores)

        if apply_sd_intervention_this_step:
            runtime_ctx = _get_runtime_context(self)
            runtime_ctx["degf_sd_prefix_tokens"] = list(sd_np_cache.prefix_tokens)
            next_token_scores, noun_penalty_applied = _maybe_apply_noun_logit_penalty(self, next_token_scores, model_kwargs)
            next_token_scores, sd_intervened = _maybe_apply_sd_logit_intervention(self, next_token_scores, model_kwargs)
            sd_intervened = sd_intervened or noun_penalty_applied
        else:
            sd_intervened = False
        next_token_scores, yes_no_bias_applied = _maybe_apply_yes_no_logit_bias(self, next_token_scores, model_kwargs)
        next_token_scores, eos_bias_applied = _maybe_apply_eos_logit_bias(self, next_token_scores, model_kwargs)
        next_token_scores, object_ledger_applied = _maybe_apply_visual_object_ledger(
            self,
            next_token_scores,
            model_kwargs,
        )
        next_token_scores, visual_delta_applied = _maybe_apply_visual_delta_object_commitment(
            self,
            next_token_scores,
            model_kwargs,
            next_token_logits,
            next_token_logits_neg,
        )
        next_token_scores, self_ledger_applied = _maybe_apply_self_object_ledger_commitment(
            self,
            next_token_scores,
            model_kwargs,
        )
        next_token_scores, object_evidence_applied = _maybe_apply_object_commitment_evidence_bias(
            self,
            next_token_scores,
            model_kwargs,
        )
        next_token_scores, object_deferral_applied = _maybe_apply_object_commitment_deferral(
            self,
            next_token_scores,
            model_kwargs,
        )
        sd_intervened = (
            sd_intervened
            or yes_no_bias_applied
            or eos_bias_applied
            or object_ledger_applied
            or visual_delta_applied
            or self_ledger_applied
            or object_evidence_applied
            or object_deferral_applied
        )
        if sd_intervened:
            fallback_token_scores = next_token_scores
            next_token_scores, _ = phrase_rollback.apply_bans(input_ids, next_token_scores)
            next_tokens = _argmax_from_scores(next_token_scores, fallback_token_scores)
        _maybe_log_attention_diagnostic(self, input_ids, outputs, next_token_scores, next_tokens, model_kwargs)

        if use_diffusion and sd_np_cache.enabled and next_tokens.numel() == 1:
            token_text = _decode_single_token(degf_tokenizer, int(next_tokens[0].item()))
            selected_token_risk = token_risk_value
            if use_clip_risk_prefilter:
                token_phrase = _token_to_candidate_phrase(token_text)
                selected_token_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, token_phrase)
                if selected_token_risk is None:
                    selected_token_risk = token_risk_value
            sd_np_cache.observe_token(token_text, selected_token_risk)

        if use_diffusion and np_cache_active and next_tokens.numel() == 1:
            token_text = _decode_single_token(degf_tokenizer, int(next_tokens[0].item()))
            token_phrase = _token_to_candidate_phrase(token_text)
            cached_token_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, token_phrase)
            if cached_token_risk is None:
                cached_token_risk = token_risk_value
            _, phrase, triggered = np_cache.observe_token(token_text, cached_token_risk)
            if triggered and bool(_get_degf_option(self, model_kwargs, "degf_debug_np_cache", False)):
                print(f"[DeGF NP cache] trigger next-step correction for phrase: '{phrase}'")

        if use_diffusion and phrase_rollback.enabled and next_tokens.numel() == 1:
            token_id = int(next_tokens[0].item())
            token_text = _decode_single_token(degf_tokenizer, token_id)
            role, token = _classify_token_role(token_text)
            rollback_risk = token_risk_value
            if role == "noun" and token:
                phrase_tokens = [t for t in phrase_rollback.active_tokens if t]
                phrase_tokens.append(token)
                rollback_phrase = " ".join(phrase_tokens).strip()
                rollback_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, rollback_phrase)
            elif role in ("adj", "quant") and token:
                rollback_risk = _compute_clip_grounding_risk_for_phrase(self, model_kwargs, token)
            if rollback_risk is None:
                rollback_risk = token_risk_value
            rollback_event = phrase_rollback.observe_token(
                token_text=token_text,
                token_id=token_id,
                token_risk=rollback_risk,
                input_len_before_token=int(input_ids.shape[-1]),
                model_kwargs_before_token=model_kwargs_before_step,
                model_kwargs_pos_before_token=model_kwargs_pos_before_step,
                model_kwargs_neg_before_token=model_kwargs_neg_before_step,
            )
            if rollback_event is not None:
                rollback_to = int(rollback_event["rollback_to"])
                input_ids = input_ids[:, :rollback_to]
                model_kwargs, model_kwargs_pos, model_kwargs_neg = rollback_event["snapshot"]
                if phrase_rollback.debug:
                    print(
                        "[DeGF phrase rollback] "
                        f"phrase={rollback_event['phrase']!r} risk={rollback_event['risk']} "
                        f"rollback_to={rollback_to} ban_token={rollback_event['banned_token_id']}"
                    )
                continue

        _update_generated_noun_count(self, degf_tokenizer, next_tokens)
        adaptive_stop_this_step = _should_apply_adaptive_stop(self, degf_tokenizer, next_tokens, model_kwargs)

        # Store scores, attentions and hidden_states when required
        if return_dict_in_generate:
            if output_scores:
                scores += (next_token_scores,)
            if output_attentions:
                decoder_attentions += (
                    (outputs.decoder_attentions,) if self.config.is_encoder_decoder else (outputs.attentions,)
                )
                if self.config.is_encoder_decoder:
                    cross_attentions += (outputs.cross_attentions,)

            if output_hidden_states:
                decoder_hidden_states += (
                    (outputs.decoder_hidden_states,)
                    if self.config.is_encoder_decoder
                    else (outputs.hidden_states,)
                )

        # finished sentences should have their next token be a padding token
        if eos_token_id is not None:
            if pad_token_id is None:
                raise ValueError("If `eos_token_id` is defined, make sure that `pad_token_id` is defined.")
            next_tokens = next_tokens * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)

        # update generated ids, model inputs, and length for next step
        input_ids = torch.cat([input_ids, next_tokens[:, None]], dim=-1)
        if streamer is not None:
            streamer.put(next_tokens.cpu())
        model_kwargs = self._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=self.config.is_encoder_decoder
        )

        if use_ritual:
            model_kwargs_pos = self._update_model_kwargs_for_generation(
                outputs_pos, model_kwargs_pos, is_encoder_decoder=self.config.is_encoder_decoder
            )
        if outputs_neg is not None:
            model_kwargs_neg = self._update_model_kwargs_for_generation(
                outputs_neg, model_kwargs_neg, is_encoder_decoder=self.config.is_encoder_decoder
            )
            
        # if eos_token was found in one sentence, set sentence to finished
        if eos_token_id_tensor is not None:
            unfinished_sequences = unfinished_sequences.mul(
                next_tokens.tile(eos_token_id_tensor.shape[0], 1).ne(eos_token_id_tensor.unsqueeze(1)).prod(dim=0)
            )

            # stop when each sentence is finished
            if unfinished_sequences.max() == 0:
                this_peer_finished = True

        # stop if we exceed the maximum length
        if stopping_criteria(input_ids, scores):
            this_peer_finished = True
        if adaptive_stop_this_step:
            this_peer_finished = True

        if this_peer_finished and not synced_gpus:
            break

    print("risk_count: ", risk_count, "| token_count: ", token_count)
    
    if streamer is not None:
        streamer.end()

    if return_dict_in_generate:
        if self.config.is_encoder_decoder:
            return SampleEncoderDecoderOutput(
                sequences=input_ids,
                scores=scores,
                encoder_attentions=encoder_attentions,
                encoder_hidden_states=encoder_hidden_states,
                decoder_attentions=decoder_attentions,
                cross_attentions=cross_attentions,
                decoder_hidden_states=decoder_hidden_states,
            )
        else:
            return SampleDecoderOnlyOutput(
                sequences=input_ids,
                scores=scores,
                attentions=decoder_attentions,
                hidden_states=decoder_hidden_states,
            )
    else:
        return input_ids, risk_list

def evolve_degf_sampling():
    transformers.generation.utils.GenerationMixin.sample = sample
    transformers.generation.GenerationMixin.greedy_search = greedy_search
