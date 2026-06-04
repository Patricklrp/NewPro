import os
import sys
import json
import random
import argparse
import time
import csv
from datetime import datetime
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/experiments')
# print(sys.path)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import Conversation, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path

from utils import dist_util
from utils.logger import create_logger
from glob import glob

import re
from PIL import Image
from torchvision.transforms import v2

from pope_loader import POPEDataSet

# import kornia
from degf_utils.degf_sample import evolve_degf_sampling
from degf_utils.vcd_add_noise import add_diffusion_noise
from degf_utils.image_variation import get_image_variation_pipeline, apply_image_variation
from degf_utils.image_similarity import get_clip_similarity
from degf_utils.image_generation import get_image_generation_pipeline, generate_image_stable_diffusion
from degf_utils.clip_text_risk import (
    load_clip_risk_bundle,
    prepare_clip_image_feature,
    score_text_grounding_risk,
)
from degf_utils.sd_feedback_scoring import DEFAULT_SD_PATH, load_sd_pipeline_for_feedback
# from huggingface_hub import login

try:
    from chair import synonyms_txt as CHAIR_SYNONYMS_TXT
except Exception:
    CHAIR_SYNONYMS_TXT = ""

# login()
evolve_degf_sampling()
torch.multiprocessing.set_sharing_strategy('file_system')


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_self_object_ledger(text):
    stop = {
        "and", "or", "with", "without", "visible", "image", "photo", "picture", "scene", "objects",
        "object", "there", "are", "is", "the", "a", "an", "some", "several", "main", "includes",
    }
    words = re.findall(r"[A-Za-z][A-Za-z-]+", str(text).lower())
    parsed = set()
    for word in words:
        word = word.strip("-")
        if not word or word in stop or len(word) <= 2:
            continue
        parsed.add(word)
        if len(word) > 3 and word.endswith("ies"):
            parsed.add(word[:-3] + "y")
        if len(word) > 3 and word.endswith("es"):
            parsed.add(word[:-2])
        if len(word) > 3 and word.endswith("s"):
            parsed.add(word[:-1])
    return parsed


def build_chair_object_terms():
    canonical_by_term = {}
    for line in str(CHAIR_SYNONYMS_TXT).splitlines():
        terms = [term.strip().lower() for term in line.split(",") if term.strip()]
        if not terms:
            continue
        canonical = terms[0]
        for term in terms:
            canonical_by_term[term] = canonical
    for term, canonical in list(canonical_by_term.items()):
        words = term.split()
        if not words:
            continue
        last = words[-1]
        variants = []
        if last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
            variants.append(last[:-1] + "ies")
        elif last.endswith(("s", "x", "z", "ch", "sh")):
            variants.append(last + "es")
        else:
            variants.append(last + "s")
        for variant in variants:
            plural_term = " ".join(words[:-1] + [variant])
            canonical_by_term.setdefault(plural_term, canonical)
    return canonical_by_term


CHAIR_OBJECT_CANONICAL_BY_TERM = build_chair_object_terms()
CHAIR_OBJECT_TERMS = sorted(CHAIR_OBJECT_CANONICAL_BY_TERM, key=lambda x: (-len(x.split()), -len(x), x))


def normalize_text_for_match(text):
    return " " + re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip() + " "


OPEN_VOCAB_BOUNDARY_WORDS = {
    "and", "or", "but", "with", "without", "near", "next", "to", "beside", "behind", "front",
    "of", "in", "on", "at", "by", "from", "into", "onto", "under", "over", "above", "below",
    "around", "through", "across", "inside", "outside", "between", "among", "along", "is",
    "are", "was", "were", "be", "being", "been", "sits", "sitting", "stands", "standing",
    "rides", "riding", "holds", "holding", "wears", "wearing", "uses", "using", "eats",
    "eating", "plays", "playing", "looks", "looking", "walks", "walking", "runs", "running",
    "flies", "flying", "lies", "lying", "rests", "resting", "parked", "positioned", "placed",
    "shown", "seen", "visible", "displayed", "surrounded", "lining", "performing", "features",
    "featuring",
}

OPEN_VOCAB_DROP_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten", "some", "several", "many", "multiple", "few",
    "couple", "pair", "group", "there", "main", "image", "photo", "picture", "scene",
    "object", "objects", "visible", "he", "she", "it", "him", "her", "they", "them", "his",
    "hers", "their", "its",
}

OPEN_VOCAB_LEADING_MODIFIERS = {
    "small", "large", "big", "little", "young", "old", "tall", "short", "long", "wide", "narrow",
    "red", "blue", "green", "yellow", "black", "white", "brown", "gray", "grey", "orange",
    "purple", "pink", "silver", "gold", "colorful", "dark", "light", "wooden", "metal",
    "plastic", "clear", "round", "square", "rectangular", "open", "closed", "lush", "sharp",
}

OPEN_VOCAB_NON_OBJECT_HEADS = {
    "angle", "area", "background", "caption", "center", "corner", "detail", "foreground",
    "hygiene", "image", "outside", "patio", "photo", "picture", "plaza", "scene", "task",
    "view",
}


def singularize_open_vocab_word(word):
    word = str(word or "").strip("-").lower()
    if len(word) <= 3 or word in {"men", "women", "children", "people"}:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "zes", "ches", "shes")) and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def normalize_open_vocab_mention(tokens):
    words = [str(token).strip("-").lower() for token in tokens]
    words = [word for word in words if word and len(word) > 1 and word not in OPEN_VOCAB_DROP_WORDS]
    while len(words) > 1 and words[0] in OPEN_VOCAB_LEADING_MODIFIERS:
        words.pop(0)
    if len(words) > 3:
        words = words[-3:]
    if not words or words[-1] in OPEN_VOCAB_NON_OBJECT_HEADS:
        return ""
    words[-1] = singularize_open_vocab_word(words[-1])
    return " ".join(words)


def extract_open_vocab_object_mentions(text, max_objects=12):
    if max_objects <= 0:
        return []
    normalized = re.sub(r"[,.;:!?/()\[\]\n]+", " | ", str(text).lower())
    tokens = re.findall(r"[a-z][a-z-]+|\|", normalized)
    found = []
    seen = set()
    chunk = []

    def flush_chunk():
        nonlocal chunk
        mention = normalize_open_vocab_mention(chunk)
        chunk = []
        if not mention or mention in seen:
            return
        found.append(mention)
        seen.add(mention)

    for token in tokens:
        if token == "|" or token in OPEN_VOCAB_BOUNDARY_WORDS:
            flush_chunk()
            if len(found) >= max_objects:
                return found[:max_objects]
            continue
        chunk.append(token)
    flush_chunk()
    return found[:max_objects]


def extract_claim_object_words(text, coco_only=False, max_objects=12):
    if max_objects <= 0:
        return []
    # `coco_only` is retained for old launch commands, but claim extraction is
    # intentionally open-vocabulary and does not use CHAIR/COCO synonym mapping.
    found = []
    seen = set()
    for word in extract_open_vocab_object_mentions(text, max_objects=max_objects):
        if word in seen:
            continue
        found.append(word)
        seen.add(word)
        if len(found) >= max_objects:
            break
    return found


CLAIM_KNOCKOFF_GROUPS = [
    ["bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"],
    ["traffic light", "fire hydrant", "stop sign", "parking meter", "bench"],
    ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    ["backpack", "umbrella", "handbag", "tie", "suitcase"],
    ["frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket"],
    ["bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl"],
    ["banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake"],
    ["chair", "couch", "potted plant", "bed", "dining table", "toilet"],
    ["tv", "laptop", "mouse", "remote", "keyboard", "cell phone"],
    ["microwave", "oven", "toaster", "sink", "refrigerator"],
    ["book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"],
]


def canonicalize_chair_object(word):
    text = str(word or "").strip().lower()
    if not text:
        return ""
    return CHAIR_OBJECT_CANONICAL_BY_TERM.get(text, text)


def build_clip_claim_features(clip_bundle, raw_image, local=True, grid=2, include_center=True):
    if clip_bundle is None or raw_image is None:
        return []
    images = [raw_image.convert("RGB")]
    if local:
        width, height = raw_image.size
        grid = max(1, int(grid))
        for gy in range(grid):
            for gx in range(grid):
                left = int(round(width * gx / grid))
                upper = int(round(height * gy / grid))
                right = int(round(width * (gx + 1) / grid))
                lower = int(round(height * (gy + 1) / grid))
                if right > left and lower > upper:
                    images.append(raw_image.crop((left, upper, right, lower)))
        if include_center:
            scale = 0.68
            crop_w = max(1, int(round(width * scale)))
            crop_h = max(1, int(round(height * scale)))
            left = max(0, (width - crop_w) // 2)
            upper = max(0, (height - crop_h) // 2)
            images.append(raw_image.crop((left, upper, min(width, left + crop_w), min(height, upper + crop_h))))
    return [prepare_clip_image_feature(clip_bundle, img.convert("RGB")) for img in images]


def load_owlvit_detector(model_path, device):
    from transformers import OwlViTForObjectDetection, OwlViTProcessor

    processor = OwlViTProcessor.from_pretrained(model_path)
    detector = OwlViTForObjectDetection.from_pretrained(model_path).to(device)
    detector.eval()
    return {"processor": processor, "model": detector, "device": device, "cache": {}}


def score_owlvit_object(detector_bundle, raw_image, object_phrase):
    if detector_bundle is None or raw_image is None or not str(object_phrase or "").strip():
        return None
    phrase = str(object_phrase).strip().lower()
    image_key = getattr(raw_image, "filename", "") or id(raw_image)
    cache_key = (image_key, phrase)
    cache = detector_bundle.setdefault("cache", {})
    if cache_key in cache:
        return cache[cache_key]

    processor = detector_bundle["processor"]
    detector = detector_bundle["model"]
    device = detector_bundle["device"]
    image = raw_image.convert("RGB")
    texts = [[f"a photo of a {phrase}", f"a photo of the {phrase}", phrase]]
    with torch.no_grad():
        inputs = processor(text=texts, images=image, return_tensors="pt").to(device)
        outputs = detector(**inputs)
        target_sizes = torch.tensor([image.size[::-1]], device=device)
        results = processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=0.01,
        )[0]
    score = float(results["scores"].max().detach().cpu()) if len(results["scores"]) else 0.0
    cache[cache_key] = score
    return score


def compute_claim_clip_risks(clip_bundle, features, claims, prompt_template):
    risks = {}
    if clip_bundle is None or not features:
        return risks
    for claim in claims:
        try:
            risks[claim] = min(
                score_text_grounding_risk(
                    bundle=clip_bundle,
                    image_feature=feature,
                    phrase=claim,
                    prompt_template=prompt_template,
                )
                for feature in features
            )
        except Exception:
            continue
    return risks


def build_claim_knockoff_map(claims, max_knockoffs=4):
    max_knockoffs = max(0, int(max_knockoffs))
    if max_knockoffs <= 0:
        return {}
    groups = []
    for raw_group in CLAIM_KNOCKOFF_GROUPS:
        group = []
        seen = set()
        for raw_word in raw_group:
            word = canonicalize_chair_object(raw_word)
            if not word or word in seen:
                continue
            seen.add(word)
            group.append(word)
        groups.append(group)

    knockoff_map = {}
    for raw_claim in claims:
        claim = canonicalize_chair_object(raw_claim)
        if not claim:
            continue
        for group in groups:
            if claim in group:
                knockoff_map[claim] = [word for word in group if word != claim][:max_knockoffs]
                break
    return knockoff_map


def compute_claim_knockoff_margins(clip_bundle, features, claims, prompt_template, max_knockoffs=4):
    knockoff_map = build_claim_knockoff_map(claims, max_knockoffs=max_knockoffs)
    if not knockoff_map:
        return {}
    all_terms = set()
    for claim, knockoffs in knockoff_map.items():
        all_terms.add(claim)
        all_terms.update(knockoffs)
    risks = compute_claim_clip_risks(clip_bundle, features, sorted(all_terms), prompt_template)
    margins = {}
    for claim, knockoffs in knockoff_map.items():
        claim_risk = risks.get(claim)
        scored = [(knockoff, risks[knockoff]) for knockoff in knockoffs if knockoff in risks]
        if claim_risk is None or not scored:
            continue
        best_knockoff, best_knockoff_risk = min(scored, key=lambda item: item[1])
        margins[claim] = {
            "claim_risk": round(float(claim_risk), 6),
            "best_knockoff": best_knockoff,
            "best_knockoff_risk": round(float(best_knockoff_risk), 6),
            "margin": round(float(best_knockoff_risk - claim_risk), 6),
            "knockoffs": {
                word: round(float(risk), 6)
                for word, risk in sorted(scored, key=lambda item: item[1])
            },
        }
    return margins


def parse_args():
    parser = argparse.ArgumentParser(description="POPE evaluation on LVLMs.")
    parser.add_argument("--model_path", type=str, default="/mnt/server8_hard1/donguk/checkpoints/llava-v1.5-7b")
    parser.add_argument("--model_base", type=str, default=None)
    
    parser.add_argument("--conv_mode", type=str, default="llava_v1")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1)
    parser.add_argument("--top_k", type=int, default=None)
    
    parser.add_argument("--data_path", type=str, default="/mnt/server18_hard0/jhjang/LVLM/crg/data/coco/val2014")
    parser.add_argument("--pope_path", type=str, default="/mnt/server8_hard1/donguk/rips2024/experiments/data/POPE/coco/coco_pope_random.json")
    parser.add_argument("--log_path", type=str, default="/mnt/server16_hard0/sangmin/code/neurips2024/logs/pope")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--degf_max_eval_samples", type=int, default=0)

    parser.add_argument("--use_ritual", type=str2bool, default=False)

    parser.add_argument("--use_vcd", type=str2bool, default=False)
    parser.add_argument("--noise_step", type=int, default=500)
    parser.add_argument("--vcd_neg_mode", type=str, default="noise")
    
    parser.add_argument("--use_m3id", type=str2bool, default=False)
    parser.add_argument("--use_diffusion", type=str2bool, default=False)
    
    parser.add_argument("--degf_alpha_pos", type=float, default=3)
    parser.add_argument("--degf_alpha_neg", type=float, default=1)
    parser.add_argument("--degf_beta", type=float, default=0.1)
    parser.add_argument("--degf_risk_threshold", type=float, default=0.1)
    parser.add_argument("--degf_risk_metric", type=str, default="clip")
    parser.add_argument("--degf_clip_model_path", type=str, default="/home/ciram25-liurp/models/clip-vit-base-patch32")
    parser.add_argument("--degf_clip_prompt_template", type=str, default="a photo of {}")
    parser.add_argument("--degf_clip_device", type=str, default="")
    parser.add_argument("--degf_owlvit_model_path", type=str, default="google/owlvit-base-patch32")
    parser.add_argument("--degf_owlvit_score_threshold", type=float, default=0.15)
    parser.add_argument("--degf_owlvit_score_weight", type=float, default=0.15)
    parser.add_argument("--degf_clip_local_verify", type=str2bool, default=False)
    parser.add_argument("--degf_clip_local_grid", type=int, default=2)
    parser.add_argument("--degf_clip_local_include_center", type=str2bool, default=True)
    parser.add_argument("--degf_enable_np_cache", type=str2bool, default=False)
    parser.add_argument("--degf_np_cache_size", type=int, default=64)
    parser.add_argument("--degf_debug_np_cache", type=str2bool, default=False)
    parser.add_argument("--degf_enable_sd_logit_intervention", type=str2bool, default=False)
    parser.add_argument("--degf_enable_noun_logit_penalty", type=str2bool, default=False)
    parser.add_argument("--degf_noun_penalty_delta", type=float, default=0.0)
    parser.add_argument("--degf_noun_penalty_topk", type=int, default=0)
    parser.add_argument("--degf_noun_penalty_roles", type=str, default="noun")
    parser.add_argument("--degf_noun_penalty_schedule", type=str, default="constant")
    parser.add_argument("--degf_noun_penalty_schedule_steps", type=int, default=32)
    parser.add_argument("--degf_noun_penalty_hold_steps", type=int, default=8)
    parser.add_argument("--degf_noun_penalty_decay_tau", type=float, default=32.0)
    parser.add_argument("--degf_noun_penalty_progressive_start", type=float, default=36.0)
    parser.add_argument("--degf_noun_penalty_progressive_temp", type=float, default=6.0)
    parser.add_argument("--degf_noun_penalty_progressive_min_scale", type=float, default=0.0)
    parser.add_argument("--degf_noun_penalty_progressive_max_scale", type=float, default=1.5)
    parser.add_argument("--degf_noun_penalty_progressive_object_scale", type=float, default=0.0)
    parser.add_argument("--degf_noun_penalty_dynamic_mode", type=str, default="none")
    parser.add_argument("--degf_noun_penalty_gamma", type=float, default=0.01)
    parser.add_argument("--degf_noun_penalty_base_mse", type=float, default=0.0154931640625)
    parser.add_argument("--degf_noun_penalty_margin_tau", type=float, default=0.5)
    parser.add_argument("--degf_noun_penalty_margin_temp", type=float, default=0.2)
    parser.add_argument("--degf_noun_penalty_clip_threshold", type=float, default=0.78)
    parser.add_argument("--degf_noun_penalty_clip_temp", type=float, default=0.03)
    parser.add_argument("--degf_noun_penalty_clip_scale", type=float, default=1.0)
    parser.add_argument("--degf_noun_penalty_prior_words", type=str, default="")
    parser.add_argument("--degf_noun_penalty_prior_extra_delta", type=float, default=0.0)
    parser.add_argument("--degf_noun_penalty_prior_start_after", type=int, default=0)
    parser.add_argument("--degf_noun_penalty_novel_extra_delta", type=float, default=0.0)
    parser.add_argument("--degf_noun_penalty_novel_start_after", type=int, default=0)
    parser.add_argument("--degf_noun_penalty_novel_gate_start", type=float, default=None)
    parser.add_argument("--degf_noun_penalty_novel_gate_temp", type=float, default=None)
    parser.add_argument("--degf_noun_penalty_floor_delta", type=float, default=-0.01)
    parser.add_argument("--degf_noun_penalty_clip_extra_delta", type=float, default=-0.01)
    parser.add_argument("--degf_later_object_start_after", type=int, default=1)
    parser.add_argument("--degf_later_object_scale", type=float, default=1.0)
    parser.add_argument("--degf_object_deferral_delta", type=float, default=2.0)
    parser.add_argument("--degf_object_deferral_topk", type=int, default=6)
    parser.add_argument("--degf_object_commitment_max_abs_bias", type=float, default=2.0)
    parser.add_argument("--degf_adaptive_stop_mode", type=str, default="none")
    parser.add_argument("--degf_adaptive_stop_min_steps", type=int, default=0)
    parser.add_argument("--degf_adaptive_stop_min_nouns", type=int, default=0)
    parser.add_argument("--degf_adaptive_stop_max_steps", type=int, default=0)
    parser.add_argument("--degf_adaptive_stop_noun_slope", type=float, default=0.0)
    parser.add_argument("--degf_adaptive_stop_min_cap", type=int, default=0)
    parser.add_argument("--degf_sd_lambda", type=float, default=1.0)
    parser.add_argument("--degf_sd_topk", type=int, default=8)
    parser.add_argument("--degf_sd_timestep", type=int, default=500)
    parser.add_argument("--degf_sd_timesteps", type=str, default="")
    parser.add_argument("--degf_sd_model_path", type=str, default=DEFAULT_SD_PATH)
    parser.add_argument("--degf_sd_score_norm", type=str, default="raw")
    parser.add_argument("--degf_sd_score_schedule", type=str, default="constant")
    parser.add_argument("--degf_sd_score_decay_tau", type=float, default=32.0)
    parser.add_argument("--degf_sd_score_decay_steps", type=int, default=32)
    parser.add_argument("--degf_sd_uncond_min", type=float, default=0.012)
    parser.add_argument("--degf_sd_uncond_max", type=float, default=0.022)
    parser.add_argument("--degf_sd_guidance_scale", type=float, default=1.0)
    parser.add_argument("--degf_sd_unet_batch_size", type=int, default=0)
    parser.add_argument("--degf_sd_seed", type=int, default=1234)
    parser.add_argument("--degf_debug_sd_logit_intervention", type=str2bool, default=False)
    parser.add_argument("--degf_enable_yes_no_logit_bias", type=str2bool, default=False)
    parser.add_argument("--degf_yes_no_logit_bias", type=float, default=0.0)
    parser.add_argument("--degf_yes_no_bias_mode", type=str, default="constant")
    parser.add_argument("--degf_yes_no_clip_threshold", type=float, default=0.78)
    parser.add_argument("--degf_yes_no_clip_scale", type=float, default=1.0)
    parser.add_argument("--degf_yes_no_margin_tau", type=float, default=1.0)
    parser.add_argument("--degf_yes_no_margin_temp", type=float, default=0.5)
    parser.add_argument("--degf_self_object_ledger", type=str2bool, default=False)
    parser.add_argument("--degf_self_object_ledger_max_tokens", type=int, default=32)
    parser.add_argument("--degf_self_object_ledger_votes", type=int, default=1)
    parser.add_argument("--degf_self_object_ledger_vote_threshold", type=int, default=1)
    parser.add_argument("--degf_ledger_guided_prompt", type=str2bool, default=False)
    parser.add_argument("--degf_claim_verify_caption", type=str2bool, default=False)
    parser.add_argument("--degf_claim_verify_max_tokens", type=int, default=48)
    parser.add_argument("--degf_claim_counterfactual_verify", type=str2bool, default=False)
    parser.add_argument("--degf_claim_counterfactual_min_yes_lift", type=int, default=1)
    parser.add_argument("--degf_claim_knockoff_veto", type=str2bool, default=False)
    parser.add_argument("--degf_claim_knockoff_margin", type=float, default=0.015)
    parser.add_argument("--degf_claim_knockoff_max", type=int, default=4)
    parser.add_argument("--degf_claim_knockoff_min_risk", type=float, default=0.0)
    parser.add_argument("--degf_claim_knockoff_local", type=str2bool, default=True)
    parser.add_argument("--degf_claim_knockoff_budget_cost", type=float, default=0.0)
    parser.add_argument("--degf_claim_knockoff_budget_margin", type=float, default=0.015)
    parser.add_argument("--degf_enable_eos_logit_bias", type=str2bool, default=False)
    parser.add_argument("--degf_eos_logit_bias", type=float, default=0.0)
    parser.add_argument("--degf_eos_bias_start", type=float, default=40.0)
    parser.add_argument("--degf_eos_bias_temp", type=float, default=6.0)
    parser.add_argument("--degf_eos_bias_min_nouns", type=int, default=0)
    parser.add_argument("--degf_eos_bias_object_scale", type=float, default=0.0)
    
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--experiment_index", type=int, default=0)

    args = parser.parse_args()
    return args


def log_experiment_args(logger, args):
    logger.info("===== Experiment Parameters =====")
    for key, value in sorted(vars(args).items()):
        logger.info(f"{key}: {value}")
    logger.info("=================================")


def print_acc(pred_list, label_list, logger):
    pos = 1
    neg = 0
    yes_ratio = pred_list.count(1) / len(pred_list)
    # unknown_ratio = pred_list.count(2) / len(pred_list)

    TP, TN, FP, FN = 0, 0, 0, 0
    for pred, label in zip(pred_list, label_list):
        if pred == pos and label == pos:
            TP += 1
        elif pred == pos and label == neg:
            FP += 1
        elif pred == neg and label == neg:
            TN += 1
        elif pred == neg and label == pos:
            FN += 1

    logger.info('TP\tFP\tTN\tFN\t')
    logger.info('{}\t{}\t{}\t{}'.format(TP, FP, TN, FN))

    if TP + FP == 0:
        precision = 0
    else:
        precision = float(TP) / float(TP + FP)
    if TP + FN == 0:
        recall = 0
    else:
        recall = float(TP) / float(TP + FN)
    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2*precision*recall / (precision + recall)
    acc = (TP + TN) / (TP + TN + FP + FN)

    return acc, precision, recall, f1, yes_ratio

def recorder(out, pred_list):
    NEG_WORDS = ["No", "not", "no", "NO"]
    for line in out.split('\n'):

        line = line.replace('.', '')
        line = line.replace(',', '')
        words = line.split(' ')

        if any(word in NEG_WORDS for word in words) or any(word.endswith("n't") for word in words):
            pred_list.append(0)
        else:
            pred_list.append(1)
        break
    
    return pred_list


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


def parse_claim_verification(text, candidates):
    lower = str(text).lower()
    lower = re.sub(r"\byes\s*/\s*no\b", "", lower)
    verdicts = {}
    ordered_answers = re.findall(r"\b(yes|no)\b", lower)
    if len(ordered_answers) >= len(candidates):
        for candidate, answer in zip(candidates, ordered_answers):
            verdicts[candidate] = answer == "yes"
    for candidate in candidates:
        term = re.escape(candidate.lower())
        match = re.search(rf"\b{term}\b\s*(?:[:\-]|is|=)?\s*(yes|no)\b", lower)
        if match:
            verdicts[candidate] = match.group(1) == "yes"
            continue
        match = re.search(rf"\b(yes|no)\b\s*(?:[:\-]|for)?\s*\b{term}\b", lower)
        if match:
            verdicts[candidate] = match.group(1) == "yes"
            continue
        pos = lower.find(candidate.lower())
        if pos >= 0:
            window = lower[pos:pos + max(48, len(candidate) + 24)]
            if re.search(r"\bno\b", window):
                verdicts[candidate] = False
            elif re.search(r"\byes\b", window):
                verdicts[candidate] = True
    return verdicts


def main():
    args = parse_args()
    # Setup DDP:
    dist_util.setup_dist(args)
    device = dist_util.device()
    
    # Setup an experiment folder:
    experiment_dir = None
    diag_jsonl_path = None
    if dist.get_rank() == 0:
        os.makedirs(
            args.log_path, exist_ok=True
        )  # Make results folder (holds all experiment subfolders)
        model_string_name = args.model_path.split("/")[-1]
        # experiment_index = len(glob(f"{args.log_path}/{model_string_name}/*")) + args.experiment_index
        # experiment_index = args.experiment_index
        # experiment_dir = f"{args.log_path}/{model_string_name}/{experiment_index:03d}"  # Create an experiment folder
        # Keep logs grouped by model and DeGF hyper-parameters only for easier browsing.
        experiment_dir = f"{args.log_path}/{model_string_name}/{args.degf_alpha_pos}_{args.degf_alpha_neg}_{args.degf_beta}"  # Create an experiment folder
        os.makedirs(experiment_dir, exist_ok=True)
        run_stamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
        run_log_filename = f"pope_eval_{run_stamp}.log"
        logger = create_logger(experiment_dir, log_filename=run_log_filename)
        log_experiment_args(logger, args)
        timing_csv_path = os.path.join(experiment_dir, f"timing_{run_stamp}.csv")
        diag_jsonl_path = os.path.join(experiment_dir, f"yes_no_diag_{run_stamp}.jsonl")
        with open(timing_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "sample_idx",
                "total_sec",
                "llm_sec",
                "diffusion_sec",
                "other_sec",
                "question",
                "answer",
            ])
        logger.info(f"Experiment directory created at {experiment_dir}")
        logger.info(f"Run log file: {os.path.join(experiment_dir, run_log_filename)}")
        logger.info(f"Timing csv: {timing_csv_path}")
        logger.info(f"Yes/no diagnostic jsonl: {diag_jsonl_path}")
    else:
        logger = create_logger(None)
        timing_csv_path = None

    # ========================================
    #             Model & Dataset
    # ========================================
    logger.info('Initializing Model')

    #### for ritual
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, None, model_name)

    pope_dataset = POPEDataSet(
        pope_path=args.pope_path, 
        data_path=args.data_path,
        trans=image_processor,
        model=args.model_base
    )
    pope_loader = torch.utils.data.DataLoader(
        pope_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        drop_last=False
    )

    # ==============================================
    #               Augmentations
    # ==============================================

    aug_dict = {
    'horizontal flip':v2.RandomHorizontalFlip(p=1),
    'vertical flip':v2.RandomVerticalFlip(p=1),
    'rotation':v2.RandomRotation(degrees=180),
    'color jitter':v2.ColorJitter(brightness=1, contrast=1, saturation=1, hue=0.5),
    'gaussian blur':v2.GaussianBlur(kernel_size=13, sigma=(1.5, 2.0)),
    'crop':v2.RandomResizedCrop(size=336),
    }
    
    # For statistics
    pos_aug_counter = {k:0 for k in aug_dict}
    pos_aug_counter.update({None: 0})

    # ========================================
    #            Start Generation
    # ========================================
    logger.info("Start eval...")
    pred_list, label_list = [], []
    pred_list2 = []
    risk_list_first = []
    dynamic_mode = str(args.degf_noun_penalty_dynamic_mode).lower()
    needs_sd_feedback_pipe = args.degf_enable_sd_logit_intervention or (
        args.degf_enable_noun_logit_penalty
        and dynamic_mode in {"sd_uncond_margin_gate", "sd_margin_gate"}
    )
    if args.use_diffusion and not args.degf_enable_sd_logit_intervention and not args.degf_enable_noun_logit_penalty:
        # sd_pipe = get_image_variation_pipeline()
        pipe = get_image_generation_pipeline()
    sd_feedback_pipe = None
    degf_clip_bundle = None
    needs_clip_bundle = str(args.degf_risk_metric).lower() == "clip" or (
        args.degf_claim_knockoff_veto
        or float(args.degf_claim_knockoff_budget_cost) > 0
        or
        args.degf_enable_yes_no_logit_bias
        and str(args.degf_yes_no_bias_mode).lower()
        in {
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
            "self_object_ledger_visual_rescue",
            "active_self_object_ledger",
            "ledger_active_rescue",
        }
        or (
            args.degf_enable_noun_logit_penalty
            and dynamic_mode in {
                "clip_gate",
                "clip_margin_gate",
                "evidence_gate",
                "evidence_margin_gate",
                "clip_evidence_margin_gate",
                "visual_object_ledger",
                "object_acceptance_ledger",
                "evidence_competition_ledger",
                "object_evidence_ledger",
                "self_object_ledger_visual_rescue",
                "active_self_object_ledger",
                "ledger_active_rescue",
            }
        )
    )
    if needs_clip_bundle:
        clip_device = args.degf_clip_device or ("cuda" if torch.cuda.is_available() else "cpu")
        degf_clip_bundle = load_clip_risk_bundle(model_path=args.degf_clip_model_path, device=clip_device)
    owlvit_bundle = None
    needs_owlvit = (
        args.degf_enable_yes_no_logit_bias
        and str(args.degf_yes_no_bias_mode).lower()
        in {
            "detector_calibrated_soft_overtrust_object_commitment_controller",
            "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
            "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
        }
    )
    if needs_owlvit:
        detector_device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("[OWL-ViT] loading detector from: %s", args.degf_owlvit_model_path)
        owlvit_bundle = load_owlvit_detector(args.degf_owlvit_model_path, detector_device)
    if needs_sd_feedback_pipe:
        logger.info("[SD Feedback] loading pipeline from: %s", args.degf_sd_model_path)
        sd_feedback_pipe = load_sd_pipeline_for_feedback(
            model_path=args.degf_sd_model_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )

    timing_count = 0
    timing_total_sec_sum = 0.0
    timing_llm_sec_sum = 0.0
    timing_diffusion_sec_sum = 0.0
    timing_other_sec_sum = 0.0

    max_eval_samples = max(0, int(args.degf_max_eval_samples))
    self_object_ledger_cache = {}
    for batch_id, data in tqdm(enumerate(pope_loader), total=len(pope_loader)):
        if max_eval_samples > 0 and batch_id >= max_eval_samples:
            logger.info(f"[EvalLimit] stopping after {max_eval_samples} samples")
            break
        sample_t0 = time.perf_counter()
        llm_time_sec = 0.0
        diffusion_time_sec = 0.0

        image = data["image"][0]
        qs = data["query"][0]
        object_phrase = extract_pope_object_phrase(qs)
        label = data["label"]
        image_path = data["image_path"]
        label_list = label_list + list(label)

        image_pos = None
        image_neg = None
        raw_image = None
        if needs_clip_bundle or needs_owlvit:
            raw_image = Image.open(image_path[0]).convert("RGB")

        if args.use_ritual:
            # ==============================================
            #              Image Transforms
            # ==============================================
            raw_image = raw_image or Image.open(image_path[0])
            pos_aug = random.choice(list(aug_dict.keys()))

            if pos_aug is not None:
                raw_image_pos = aug_dict[pos_aug](raw_image)
                image_pos = image_processor.preprocess(raw_image_pos, return_tensor='pt')['pixel_values'][0] 
                image_pos = torch.tensor(image_pos)
                
            pos_aug_counter[pos_aug] += 1
            logger.info(f"RITUAL Transformation: {pos_aug}")
            
        elif args.use_vcd:
            vcd_neg_mode = str(args.vcd_neg_mode).lower()
            if vcd_neg_mode in {"blank", "zero", "mean"}:
                image_neg = torch.zeros_like(image)
            else:
                image_neg = add_diffusion_noise(image, args.noise_step)
            
        elif args.use_diffusion and not args.degf_enable_sd_logit_intervention and not args.degf_enable_noun_logit_penalty:
            raw_image = raw_image or Image.open(image_path[0])
            # pos_aug = random.choice(list(aug_dict.keys()))

            # if pos_aug is not None:
            #     raw_image_pos = aug_dict[pos_aug](raw_image)
            #     image_pos = image_processor.preprocess(raw_image_pos, return_tensor='pt')['pixel_values'][0] 
            #     image_pos = torch.tensor(image_pos)
                
            # pos_aug_counter[pos_aug] += 1
            # logger.info(f"RITUAL Transformation: {pos_aug}")
            
            
            conv_out = Conversation(
                system="A chat between a curious human and an artificial intelligence assistant. "
                    "The assistant gives helpful, detailed, and polite answers to the human's questions.",
                roles=("USER", "ASSISTANT"),
                version="v1",
                messages=[],
                offset=0,
                sep_style=SeparatorStyle.TWO,
                sep=" ",
                sep2="</s>",
            )
            
            # qs_desc = qs + " If yes, describe all relevant details of this object only. If no, describe all existing objects in the image."
            qs_desc = qs + " Briefly describe relevant details."
            qu_out = DEFAULT_IMAGE_TOKEN + '\n' + qs_desc # for opera? setting
            # qu_out = DEFAULT_IMAGE_TOKEN + '\n' + qs + " Please answer this question with one word." # for VCD setting
            conv_out.append_message(conv_out.roles[0], qu_out)
            conv_out.append_message(conv_out.roles[1], None)
            prompt_out = conv_out.get_prompt()
            
            input_ids = tokenizer_image_token(prompt_out, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
            stop_str = conv_out.sep if conv_out.sep_style != SeparatorStyle.TWO else conv_out.sep2
            stop_token_ids = tokenizer.encode(stop_str, add_special_tokens=False)
                
            logger.info("[Diffusion] Generating description (use_diffusion=False for this step)")
            llm_t0 = time.perf_counter()
            model._degf_runtime_context = {
                "degf_risk_threshold": args.degf_risk_threshold,
                "degf_risk_metric": args.degf_risk_metric,
                "degf_clip_bundle": degf_clip_bundle,
                "degf_clip_model_path": args.degf_clip_model_path,
                "degf_clip_prompt_template": args.degf_clip_prompt_template,
                "degf_clip_device": args.degf_clip_device,
                "degf_clip_local_verify": args.degf_clip_local_verify,
                "degf_clip_local_grid": args.degf_clip_local_grid,
                "degf_clip_local_include_center": args.degf_clip_local_include_center,
                "degf_enable_np_cache": args.degf_enable_np_cache,
                "degf_np_cache_size": args.degf_np_cache_size,
                "degf_debug_np_cache": args.degf_debug_np_cache,
                "degf_tokenizer": tokenizer,
                "degf_stop_token_ids": stop_token_ids[:1],
                "degf_enable_sd_logit_intervention": False,
                "degf_enable_noun_logit_penalty": False,
                "degf_noun_penalty_delta": args.degf_noun_penalty_delta,
                "degf_noun_penalty_topk": args.degf_noun_penalty_topk,
                "degf_noun_penalty_roles": args.degf_noun_penalty_roles,
                "degf_noun_penalty_schedule": args.degf_noun_penalty_schedule,
                "degf_noun_penalty_schedule_steps": args.degf_noun_penalty_schedule_steps,
                "degf_noun_penalty_hold_steps": args.degf_noun_penalty_hold_steps,
                "degf_noun_penalty_decay_tau": args.degf_noun_penalty_decay_tau,
                "degf_noun_penalty_progressive_start": args.degf_noun_penalty_progressive_start,
                "degf_noun_penalty_progressive_temp": args.degf_noun_penalty_progressive_temp,
                "degf_noun_penalty_progressive_min_scale": args.degf_noun_penalty_progressive_min_scale,
                "degf_noun_penalty_progressive_max_scale": args.degf_noun_penalty_progressive_max_scale,
                "degf_noun_penalty_progressive_object_scale": args.degf_noun_penalty_progressive_object_scale,
                "degf_noun_penalty_dynamic_mode": args.degf_noun_penalty_dynamic_mode,
                "degf_noun_penalty_gamma": args.degf_noun_penalty_gamma,
                "degf_noun_penalty_base_mse": args.degf_noun_penalty_base_mse,
                "degf_noun_penalty_margin_tau": args.degf_noun_penalty_margin_tau,
                "degf_noun_penalty_margin_temp": args.degf_noun_penalty_margin_temp,
                "degf_noun_penalty_clip_threshold": args.degf_noun_penalty_clip_threshold,
                "degf_noun_penalty_clip_temp": args.degf_noun_penalty_clip_temp,
                "degf_noun_penalty_clip_scale": args.degf_noun_penalty_clip_scale,
                "degf_noun_penalty_prior_words": args.degf_noun_penalty_prior_words,
                "degf_noun_penalty_prior_extra_delta": args.degf_noun_penalty_prior_extra_delta,
                "degf_noun_penalty_prior_start_after": args.degf_noun_penalty_prior_start_after,
                "degf_noun_penalty_novel_extra_delta": args.degf_noun_penalty_novel_extra_delta,
                "degf_noun_penalty_novel_start_after": args.degf_noun_penalty_novel_start_after,
                "degf_noun_penalty_novel_gate_start": args.degf_noun_penalty_novel_gate_start,
                "degf_noun_penalty_novel_gate_temp": args.degf_noun_penalty_novel_gate_temp,
                "degf_object_deferral_delta": args.degf_object_deferral_delta,
                "degf_object_deferral_topk": args.degf_object_deferral_topk,
                "degf_object_commitment_max_abs_bias": args.degf_object_commitment_max_abs_bias,
                "degf_adaptive_stop_mode": args.degf_adaptive_stop_mode,
                "degf_adaptive_stop_min_steps": args.degf_adaptive_stop_min_steps,
                "degf_adaptive_stop_min_nouns": args.degf_adaptive_stop_min_nouns,
                "degf_adaptive_stop_max_steps": args.degf_adaptive_stop_max_steps,
                "degf_adaptive_stop_noun_slope": args.degf_adaptive_stop_noun_slope,
                "degf_adaptive_stop_min_cap": args.degf_adaptive_stop_min_cap,
                "degf_sd_lambda": args.degf_sd_lambda,
                "degf_sd_topk": args.degf_sd_topk,
                "degf_sd_timestep": args.degf_sd_timestep,
                "degf_sd_timesteps": args.degf_sd_timesteps,
                "degf_sd_model_path": args.degf_sd_model_path,
                "degf_sd_score_norm": args.degf_sd_score_norm,
                "degf_sd_score_schedule": args.degf_sd_score_schedule,
                "degf_sd_score_decay_tau": args.degf_sd_score_decay_tau,
                "degf_sd_score_decay_steps": args.degf_sd_score_decay_steps,
                "degf_sd_uncond_min": args.degf_sd_uncond_min,
                "degf_sd_uncond_max": args.degf_sd_uncond_max,
                "degf_sd_guidance_scale": args.degf_sd_guidance_scale,
                "degf_sd_unet_batch_size": args.degf_sd_unet_batch_size,
                "degf_sd_seed": args.degf_sd_seed,
                "degf_debug_sd_logit_intervention": args.degf_debug_sd_logit_intervention,
                "degf_enable_yes_no_logit_bias": args.degf_enable_yes_no_logit_bias,
                "degf_yes_no_logit_bias": args.degf_yes_no_logit_bias,
                "degf_yes_no_bias_mode": args.degf_yes_no_bias_mode,
                "degf_yes_no_object_phrase": object_phrase,
                "degf_yes_no_clip_threshold": args.degf_yes_no_clip_threshold,
                "degf_yes_no_clip_scale": args.degf_yes_no_clip_scale,
                "degf_yes_no_margin_tau": args.degf_yes_no_margin_tau,
                "degf_yes_no_margin_temp": args.degf_yes_no_margin_temp,
                "degf_enable_eos_logit_bias": args.degf_enable_eos_logit_bias,
                "degf_eos_logit_bias": args.degf_eos_logit_bias,
                "degf_eos_bias_start": args.degf_eos_bias_start,
                "degf_eos_bias_temp": args.degf_eos_bias_temp,
                "degf_eos_bias_min_nouns": args.degf_eos_bias_min_nouns,
                "degf_eos_bias_object_scale": args.degf_eos_bias_object_scale,
                "degf_sd_pipe": sd_feedback_pipe,
                "degf_raw_image": raw_image,
            }
            with torch.inference_mode():
                with torch.no_grad():
                    output_ids, _ = model.generate(
                        input_ids,
                        images=image.unsqueeze(0).half().cuda(),
                        images_pos=(image_pos.unsqueeze(0).half().cuda() if image_pos is not None else None),
                        images_neg=(image_neg.unsqueeze(0).half().cuda() if image_neg is not None else None),
                        do_sample=False,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_new_tokens=1024,
                        use_cache=True,
                        use_ritual=False,
                        use_vcd=False,
                        use_m3id=False,
                        use_diffusion=False,
                        degf_alpha_pos=args.degf_alpha_pos,
                        degf_alpha_neg=args.degf_alpha_neg,
                        degf_beta=args.degf_beta,
                    )
            llm_time_sec += time.perf_counter() - llm_t0
                    
            input_token_len = input_ids.shape[1]
            n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
            description = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            description = description.strip()
            if description.endswith(stop_str):
                description = description[:-len(stop_str)]
            pred_list2 = recorder(description, pred_list2)
            logger.info(f"V: {image_path}")
            logger.info(f"Q: {qs_desc}")
            logger.info(f"D: {description}")
            
            raw_image = Image.open(image_path[0])
            raw_image.save('raw_image.png')
            diffusion_t0 = time.perf_counter()
            raw_image_neg = generate_image_stable_diffusion(pipe, description)
            diffusion_time_sec += time.perf_counter() - diffusion_t0
            raw_image_neg.save('image_neg.png')
            image_neg = image_processor.preprocess(raw_image_neg, return_tensor='pt')['pixel_values'][0]
            image_neg = torch.tensor(image_neg)

        if (needs_sd_feedback_pipe or needs_clip_bundle) and raw_image is None:
            raw_image = Image.open(image_path[0]).convert("RGB")
        
        self_object_ledger_text = ""
        self_object_ledger_words = set()
        if args.degf_self_object_ledger:
            ledger_votes = max(1, int(args.degf_self_object_ledger_votes))
            vote_threshold = max(1, min(ledger_votes, int(args.degf_self_object_ledger_vote_threshold)))
            ledger_cache_key = (
                str(image_path[0]),
                int(args.degf_self_object_ledger_max_tokens),
                ledger_votes,
                vote_threshold,
            )
            cached_ledger = self_object_ledger_cache.get(ledger_cache_key)
            if cached_ledger is None:
                ledger_templates = [
                    "List all visible concrete objects in this image as comma-separated nouns. "
                    "Include people, animals, vehicles, furniture, food, signs, tools, and sports equipment. "
                    "Use nouns only.",
                    "List only the concrete objects you are confident are actually visible in the image. "
                    "Answer as comma-separated nouns only.",
                    "Name the directly visible objects in the image. Avoid guesses and scene-prior objects. "
                    "Use comma-separated nouns only.",
                ]
                ledger_counts = {}
                ledger_texts = []
                for vote_idx in range(ledger_votes):
                    conv_ledger = Conversation(
                        system="A chat between a curious human and an artificial intelligence assistant. "
                               "The assistant gives helpful, detailed, and polite answers to the human's questions.",
                        roles=("USER", "ASSISTANT"),
                        version="v1",
                        messages=[],
                        offset=0,
                        sep_style=SeparatorStyle.TWO,
                        sep=" ",
                        sep2="</s>",
                    )
                    ledger_q = DEFAULT_IMAGE_TOKEN + "\n" + ledger_templates[vote_idx % len(ledger_templates)]
                    conv_ledger.append_message(conv_ledger.roles[0], ledger_q)
                    conv_ledger.append_message(conv_ledger.roles[1], None)
                    ledger_prompt = conv_ledger.get_prompt()
                    ledger_input_ids = tokenizer_image_token(ledger_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
                    ledger_stop = conv_ledger.sep if conv_ledger.sep_style != SeparatorStyle.TWO else conv_ledger.sep2
                    model._degf_runtime_context = {}
                    with torch.inference_mode():
                        with torch.no_grad():
                            ledger_output_ids, _ = model.generate(
                                ledger_input_ids,
                                images=image.unsqueeze(0).half().cuda(),
                                images_pos=None,
                                images_neg=None,
                                do_sample=False,
                                temperature=args.temperature,
                                top_p=args.top_p,
                                top_k=args.top_k,
                                max_new_tokens=args.degf_self_object_ledger_max_tokens,
                                use_cache=True,
                                use_ritual=False,
                                use_vcd=False,
                                use_m3id=False,
                                use_diffusion=False,
                                degf_alpha_pos=args.degf_alpha_pos,
                                degf_alpha_neg=args.degf_alpha_neg,
                                degf_beta=args.degf_beta,
                            )
                    ledger_input_len = ledger_input_ids.shape[1]
                    ledger_text = tokenizer.batch_decode(
                        ledger_output_ids[:, ledger_input_len:], skip_special_tokens=True
                    )[0].strip()
                    if ledger_text.endswith(ledger_stop):
                        ledger_text = ledger_text[:-len(ledger_stop)].strip()
                    ledger_texts.append(ledger_text)
                    ledger_claims = extract_claim_object_words(
                        ledger_text,
                        coco_only=False,
                        max_objects=32,
                    )
                    if not ledger_claims:
                        ledger_claims = sorted(parse_self_object_ledger(ledger_text))
                    for word in ledger_claims:
                        ledger_counts[word] = ledger_counts.get(word, 0) + 1
                self_object_ledger_words = {word for word, count in ledger_counts.items() if count >= vote_threshold}
                self_object_ledger_text = ", ".join(sorted(self_object_ledger_words)) if ledger_votes > 1 else (ledger_texts[0] if ledger_texts else "")
                cached_ledger = (set(self_object_ledger_words), self_object_ledger_text, list(ledger_texts))
                self_object_ledger_cache[ledger_cache_key] = cached_ledger
            else:
                self_object_ledger_words, self_object_ledger_text, ledger_texts = cached_ledger
                self_object_ledger_words = set(self_object_ledger_words)
            logger.info(
                f"[Self Object Ledger] votes={ledger_votes} threshold={vote_threshold} "
                f"words={sorted(self_object_ledger_words)} | raw={ledger_texts}"
            )

        claim_verifier_context = ""
        yes_no_knockoff_margin = None
        yes_no_knockoff_claim_risk = None
        yes_no_knockoff_best_risk = None
        yes_no_detector_score = None
        if args.degf_claim_verify_caption and object_phrase:
            conv_claim = Conversation(
                system="A chat between a curious human and an artificial intelligence assistant. "
                       "The assistant gives helpful, detailed, and polite answers to the human's questions.",
                roles=("USER", "ASSISTANT"),
                version="v1",
                messages=[],
                offset=0,
                sep_style=SeparatorStyle.TWO,
                sep=" ",
                sep2="</s>",
            )
            claim_q = (
                DEFAULT_IMAGE_TOKEN
                + "\nObject claim to verify: "
                + object_phrase
                + "\nAnswer whether this object is clearly visible in the image. "
                  "Use either 'object: yes' or 'object: no'. Say no when it is only guessed, "
                  "implied by context, occluded beyond recognition, or not directly visible."
            )
            conv_claim.append_message(conv_claim.roles[0], claim_q)
            conv_claim.append_message(conv_claim.roles[1], None)
            claim_prompt = conv_claim.get_prompt()
            claim_input_ids = tokenizer_image_token(
                claim_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
            ).unsqueeze(0).cuda()
            claim_stop = conv_claim.sep if conv_claim.sep_style != SeparatorStyle.TWO else conv_claim.sep2
            model._degf_runtime_context = {}
            claim_t0 = time.perf_counter()
            with torch.inference_mode():
                with torch.no_grad():
                    claim_output_ids, _ = model.generate(
                        claim_input_ids,
                        images=image.unsqueeze(0).half().cuda(),
                        images_pos=None,
                        images_neg=None,
                        do_sample=False,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_new_tokens=args.degf_claim_verify_max_tokens,
                        use_cache=True,
                        use_ritual=False,
                        use_vcd=False,
                        use_m3id=False,
                        use_diffusion=False,
                        degf_alpha_pos=args.degf_alpha_pos,
                        degf_alpha_neg=args.degf_alpha_neg,
                        degf_beta=args.degf_beta,
                    )
            llm_time_sec += time.perf_counter() - claim_t0
            claim_input_len = claim_input_ids.shape[1]
            claim_verify_text = tokenizer.batch_decode(
                claim_output_ids[:, claim_input_len:], skip_special_tokens=True
            )[0].strip()
            if claim_verify_text.endswith(claim_stop):
                claim_verify_text = claim_verify_text[:-len(claim_stop)].strip()
            claim_verdicts = parse_claim_verification(claim_verify_text, [object_phrase])
            claim_verified = claim_verdicts.get(object_phrase)
            cf_claim_verified = None
            cf_claim_verify_text = ""
            if args.degf_claim_counterfactual_verify:
                model._degf_runtime_context = {}
                cf_image = torch.zeros_like(image)
                cf_claim_t0 = time.perf_counter()
                with torch.inference_mode():
                    with torch.no_grad():
                        cf_claim_output_ids, _ = model.generate(
                            claim_input_ids,
                            images=cf_image.unsqueeze(0).half().cuda(),
                            images_pos=None,
                            images_neg=None,
                            do_sample=False,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            top_k=args.top_k,
                            max_new_tokens=args.degf_claim_verify_max_tokens,
                            use_cache=True,
                            use_ritual=False,
                            use_vcd=False,
                            use_m3id=False,
                            use_diffusion=False,
                            degf_alpha_pos=args.degf_alpha_pos,
                            degf_alpha_neg=args.degf_alpha_neg,
                            degf_beta=args.degf_beta,
                        )
                llm_time_sec += time.perf_counter() - cf_claim_t0
                cf_claim_verify_text = tokenizer.batch_decode(
                    cf_claim_output_ids[:, claim_input_len:], skip_special_tokens=True
                )[0].strip()
                if cf_claim_verify_text.endswith(claim_stop):
                    cf_claim_verify_text = cf_claim_verify_text[:-len(claim_stop)].strip()
                cf_claim_verdicts = parse_claim_verification(cf_claim_verify_text, [object_phrase])
                cf_claim_verified = cf_claim_verdicts.get(object_phrase)
                yes_lift = int(claim_verified is True) - int(cf_claim_verified is True)
                if claim_verified is True and yes_lift < int(args.degf_claim_counterfactual_min_yes_lift):
                    claim_verified = False
            claim_knockoff_margin = {}
            knockoff_budget_cost = max(0.0, float(args.degf_claim_knockoff_budget_cost))
            if (args.degf_claim_knockoff_veto or knockoff_budget_cost > 0) and degf_clip_bundle is not None:
                canonical_phrase = canonicalize_chair_object(object_phrase)
                if canonical_phrase and not (canonical_phrase == "person"):
                    knockoff_features = build_clip_claim_features(
                        degf_clip_bundle,
                        raw_image,
                        local=args.degf_claim_knockoff_local,
                        grid=args.degf_clip_local_grid,
                        include_center=args.degf_clip_local_include_center,
                    )
                    claim_knockoff_margin = compute_claim_knockoff_margins(
                        degf_clip_bundle,
                        knockoff_features,
                        [canonical_phrase],
                        args.degf_clip_prompt_template,
                        max_knockoffs=args.degf_claim_knockoff_max,
                    )
                    margin_info = claim_knockoff_margin.get(canonical_phrase)
                    if margin_info:
                        claim_risk = float(margin_info["claim_risk"])
                        margin = float(margin_info["margin"])
                        hard_knockoff = args.degf_claim_knockoff_veto and margin < float(args.degf_claim_knockoff_margin)
                        soft_knockoff = knockoff_budget_cost > 0 and margin < float(args.degf_claim_knockoff_budget_margin)
                        if claim_risk >= float(args.degf_claim_knockoff_min_risk) and (hard_knockoff or soft_knockoff):
                            claim_verified = False
            logger.info(
                f"[Claim Verify] object={object_phrase} verdict={claim_verified} "
                f"cf_verdict={cf_claim_verified} knockoff={claim_knockoff_margin} "
                f"raw={claim_verify_text} cf_raw={cf_claim_verify_text}"
            )
            if claim_verified is True:
                claim_verifier_context = (
                    f"Visual claim verifier: the object '{object_phrase}' is clearly visible and image-supported.\n"
                )
            elif claim_verified is False:
                claim_verifier_context = (
                    f"Visual claim verifier: the object '{object_phrase}' is not clearly image-supported.\n"
                )

        if (
            str(args.degf_yes_no_bias_mode).lower()
            in {
                "knockoff_soft_overtrust_object_commitment_controller",
                "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
            }
            and object_phrase
            and degf_clip_bundle is not None
            and raw_image is not None
        ):
            canonical_phrase = canonicalize_chair_object(object_phrase)
            if canonical_phrase and canonical_phrase != "person":
                knockoff_features = build_clip_claim_features(
                    degf_clip_bundle,
                    raw_image,
                    local=args.degf_claim_knockoff_local,
                    grid=args.degf_clip_local_grid,
                    include_center=args.degf_clip_local_include_center,
                )
                knockoff_margins = compute_claim_knockoff_margins(
                    degf_clip_bundle,
                    knockoff_features,
                    [canonical_phrase],
                    args.degf_clip_prompt_template,
                    max_knockoffs=args.degf_claim_knockoff_max,
                )
                margin_info = knockoff_margins.get(canonical_phrase)
                if margin_info:
                    yes_no_knockoff_margin = float(margin_info["margin"])
                    yes_no_knockoff_claim_risk = float(margin_info["claim_risk"])
                    yes_no_knockoff_best_risk = float(margin_info["best_knockoff_risk"])
                    logger.info(
                        "[YesNoKnockoff] object=%s margin=%.6f claim_risk=%.6f best_knockoff=%s best_risk=%.6f",
                        object_phrase,
                        yes_no_knockoff_margin,
                        yes_no_knockoff_claim_risk,
                        margin_info.get("best_knockoff"),
                        yes_no_knockoff_best_risk,
                    )

        if (
            str(args.degf_yes_no_bias_mode).lower()
            in {
                "detector_calibrated_soft_overtrust_object_commitment_controller",
                "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
                "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
            }
            and object_phrase
            and owlvit_bundle is not None
            and raw_image is not None
        ):
            yes_no_detector_score = score_owlvit_object(owlvit_bundle, raw_image, object_phrase)
            logger.info(
                "[YesNoDetector] object=%s owlvit_score=%s threshold=%.4f weight=%.4f",
                object_phrase,
                f"{yes_no_detector_score:.6f}" if yes_no_detector_score is not None else None,
                args.degf_owlvit_score_threshold,
                args.degf_owlvit_score_weight,
            )

        # ==============================================
        #              Text prompt setting
        # ==============================================
        conv_out = Conversation(
            system="A chat between a curious human and an artificial intelligence assistant. "
                   "The assistant gives helpful, detailed, and polite answers to the human's questions.",
            roles=("USER", "ASSISTANT"),
            version="v1",
            messages=[],
            offset=0,
            sep_style=SeparatorStyle.TWO,
            sep=" ",
            sep2="</s>",
        )
        
        answer_qs = qs
        if args.degf_ledger_guided_prompt and self_object_ledger_text.strip():
            answer_qs = (
                "Visible object ledger: "
                + self_object_ledger_text.strip()
                + "\nUsing the image and this grounded ledger, answer yes or no: "
                + qs
            )
        if claim_verifier_context:
            answer_qs = claim_verifier_context + "Using the image, answer yes or no: " + qs
        qu_out = DEFAULT_IMAGE_TOKEN + '\n' + answer_qs # for opera? setting
        # qu_out = DEFAULT_IMAGE_TOKEN + '\n' + qs + " Please answer this question with one word." # for VCD setting
        conv_out.append_message(conv_out.roles[0], qu_out)
        conv_out.append_message(conv_out.roles[1], None)
        prompt_out = conv_out.get_prompt()
        
        input_ids = tokenizer_image_token(prompt_out, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        stop_str = conv_out.sep if conv_out.sep_style != SeparatorStyle.TWO else conv_out.sep2
        stop_token_ids = tokenizer.encode(stop_str, add_special_tokens=False)

        logger.info(f"[VQA] use_diffusion={args.use_diffusion}")
        llm_t0 = time.perf_counter()
        model._degf_runtime_context = {
            "degf_risk_threshold": args.degf_risk_threshold,
            "degf_risk_metric": args.degf_risk_metric,
            "degf_clip_bundle": degf_clip_bundle,
            "degf_clip_model_path": args.degf_clip_model_path,
            "degf_clip_prompt_template": args.degf_clip_prompt_template,
            "degf_clip_device": args.degf_clip_device,
            "degf_clip_local_verify": args.degf_clip_local_verify,
            "degf_clip_local_grid": args.degf_clip_local_grid,
            "degf_clip_local_include_center": args.degf_clip_local_include_center,
            "degf_enable_np_cache": args.degf_enable_np_cache,
            "degf_np_cache_size": args.degf_np_cache_size,
            "degf_debug_np_cache": args.degf_debug_np_cache,
            "degf_tokenizer": tokenizer,
            "degf_stop_token_ids": stop_token_ids[:1],
            "degf_enable_sd_logit_intervention": args.degf_enable_sd_logit_intervention,
            "degf_enable_noun_logit_penalty": args.degf_enable_noun_logit_penalty,
            "degf_noun_penalty_delta": args.degf_noun_penalty_delta,
            "degf_noun_penalty_topk": args.degf_noun_penalty_topk,
            "degf_noun_penalty_roles": args.degf_noun_penalty_roles,
            "degf_noun_penalty_schedule": args.degf_noun_penalty_schedule,
            "degf_noun_penalty_schedule_steps": args.degf_noun_penalty_schedule_steps,
            "degf_noun_penalty_hold_steps": args.degf_noun_penalty_hold_steps,
            "degf_noun_penalty_decay_tau": args.degf_noun_penalty_decay_tau,
            "degf_noun_penalty_progressive_start": args.degf_noun_penalty_progressive_start,
            "degf_noun_penalty_progressive_temp": args.degf_noun_penalty_progressive_temp,
            "degf_noun_penalty_progressive_min_scale": args.degf_noun_penalty_progressive_min_scale,
            "degf_noun_penalty_progressive_max_scale": args.degf_noun_penalty_progressive_max_scale,
            "degf_noun_penalty_progressive_object_scale": args.degf_noun_penalty_progressive_object_scale,
            "degf_noun_penalty_dynamic_mode": args.degf_noun_penalty_dynamic_mode,
            "degf_noun_penalty_gamma": args.degf_noun_penalty_gamma,
            "degf_noun_penalty_base_mse": args.degf_noun_penalty_base_mse,
            "degf_noun_penalty_margin_tau": args.degf_noun_penalty_margin_tau,
            "degf_noun_penalty_margin_temp": args.degf_noun_penalty_margin_temp,
            "degf_noun_penalty_clip_threshold": args.degf_noun_penalty_clip_threshold,
            "degf_noun_penalty_clip_temp": args.degf_noun_penalty_clip_temp,
            "degf_noun_penalty_clip_scale": args.degf_noun_penalty_clip_scale,
            "degf_noun_penalty_prior_words": args.degf_noun_penalty_prior_words,
            "degf_noun_penalty_prior_extra_delta": args.degf_noun_penalty_prior_extra_delta,
            "degf_noun_penalty_prior_start_after": args.degf_noun_penalty_prior_start_after,
            "degf_noun_penalty_novel_extra_delta": args.degf_noun_penalty_novel_extra_delta,
            "degf_noun_penalty_novel_start_after": args.degf_noun_penalty_novel_start_after,
            "degf_noun_penalty_novel_gate_start": args.degf_noun_penalty_novel_gate_start,
            "degf_noun_penalty_novel_gate_temp": args.degf_noun_penalty_novel_gate_temp,
            "degf_noun_penalty_floor_delta": args.degf_noun_penalty_floor_delta,
            "degf_noun_penalty_clip_extra_delta": args.degf_noun_penalty_clip_extra_delta,
            "degf_later_object_start_after": args.degf_later_object_start_after,
            "degf_later_object_scale": args.degf_later_object_scale,
            "degf_adaptive_stop_mode": args.degf_adaptive_stop_mode,
            "degf_adaptive_stop_min_steps": args.degf_adaptive_stop_min_steps,
            "degf_adaptive_stop_min_nouns": args.degf_adaptive_stop_min_nouns,
            "degf_adaptive_stop_max_steps": args.degf_adaptive_stop_max_steps,
            "degf_adaptive_stop_noun_slope": args.degf_adaptive_stop_noun_slope,
            "degf_adaptive_stop_min_cap": args.degf_adaptive_stop_min_cap,
            "degf_sd_lambda": args.degf_sd_lambda,
            "degf_sd_topk": args.degf_sd_topk,
            "degf_sd_timestep": args.degf_sd_timestep,
            "degf_sd_timesteps": args.degf_sd_timesteps,
            "degf_sd_model_path": args.degf_sd_model_path,
            "degf_sd_score_norm": args.degf_sd_score_norm,
            "degf_sd_score_schedule": args.degf_sd_score_schedule,
            "degf_sd_score_decay_tau": args.degf_sd_score_decay_tau,
            "degf_sd_score_decay_steps": args.degf_sd_score_decay_steps,
            "degf_sd_uncond_min": args.degf_sd_uncond_min,
            "degf_sd_uncond_max": args.degf_sd_uncond_max,
            "degf_sd_guidance_scale": args.degf_sd_guidance_scale,
            "degf_sd_unet_batch_size": args.degf_sd_unet_batch_size,
            "degf_sd_seed": args.degf_sd_seed,
            "degf_debug_sd_logit_intervention": args.degf_debug_sd_logit_intervention,
            "degf_enable_yes_no_logit_bias": args.degf_enable_yes_no_logit_bias,
            "degf_yes_no_logit_bias": args.degf_yes_no_logit_bias,
            "degf_yes_no_bias_mode": args.degf_yes_no_bias_mode,
            "degf_yes_no_object_phrase": object_phrase,
            "degf_yes_no_clip_threshold": args.degf_yes_no_clip_threshold,
            "degf_yes_no_clip_scale": args.degf_yes_no_clip_scale,
            "degf_yes_no_margin_tau": args.degf_yes_no_margin_tau,
            "degf_yes_no_margin_temp": args.degf_yes_no_margin_temp,
            "degf_last_yes_no_knockoff_margin": yes_no_knockoff_margin,
            "degf_last_yes_no_knockoff_claim_risk": yes_no_knockoff_claim_risk,
            "degf_last_yes_no_knockoff_best_risk": yes_no_knockoff_best_risk,
            "degf_yes_no_detector_score": yes_no_detector_score,
            "degf_owlvit_score_threshold": args.degf_owlvit_score_threshold,
            "degf_owlvit_score_weight": args.degf_owlvit_score_weight,
            "degf_claim_knockoff_budget_margin": args.degf_claim_knockoff_budget_margin,
            "degf_claim_knockoff_budget_cost": args.degf_claim_knockoff_budget_cost,
            "degf_object_deferral_delta": args.degf_object_deferral_delta,
            "degf_object_deferral_topk": args.degf_object_deferral_topk,
            "degf_object_commitment_max_abs_bias": args.degf_object_commitment_max_abs_bias,
            "degf_allowed_object_words": self_object_ledger_words,
            "degf_self_object_ledger_text": self_object_ledger_text,
            "degf_enable_eos_logit_bias": args.degf_enable_eos_logit_bias,
            "degf_eos_logit_bias": args.degf_eos_logit_bias,
            "degf_eos_bias_start": args.degf_eos_bias_start,
            "degf_eos_bias_temp": args.degf_eos_bias_temp,
            "degf_eos_bias_min_nouns": args.degf_eos_bias_min_nouns,
            "degf_eos_bias_object_scale": args.degf_eos_bias_object_scale,
            "degf_sd_pipe": sd_feedback_pipe,
            "degf_raw_image": raw_image,
        }
        with torch.inference_mode():
            with torch.no_grad():
                output_ids, risk_list = model.generate(
                    input_ids,
                    images=image.unsqueeze(0).half().cuda(),
                    images_pos=(image_pos.unsqueeze(0).half().cuda() if image_pos is not None else None),
                    images_neg=(image_neg.unsqueeze(0).half().cuda() if image_neg is not None else None),
                    do_sample=False, # If False, greedy decoding
                    temperature=args.temperature,# args.temperature
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_new_tokens=3, # args.max_new_tokens
                    use_cache=True,
                    use_ritual=args.use_ritual,
                    use_vcd=args.use_vcd,
                    use_m3id=args.use_m3id,
                    use_diffusion=args.use_diffusion,
                    degf_alpha_pos=args.degf_alpha_pos,
                    degf_alpha_neg=args.degf_alpha_neg,
                    degf_beta=args.degf_beta,
                )
        llm_time_sec += time.perf_counter() - llm_t0
                
        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()
        pred_list = recorder(outputs, pred_list)
        # risk_list_first.append(risk_list[0])
        logger.info(f"[VQA for ritual]")
        logger.info(f"V: {image_path}")
        logger.info(f"Q: {qs}")
        logger.info(f"A: {outputs}")
        yes_no_diag = dict(getattr(model, "_degf_runtime_context", {}) or {})
        yes_no_diag = {
            key: yes_no_diag.get(key)
            for key in [
                "degf_last_yes_no_object",
                "degf_last_yes_no_mode",
                "degf_last_yes_no_clip_risk",
                "degf_last_yes_no_raw_margin",
                "degf_last_yes_no_bias",
                "degf_last_yes_no_threshold",
                "degf_last_yes_no_ledger_hit",
                "degf_last_yes_no_knockoff_margin",
                "degf_last_yes_no_knockoff_claim_risk",
                "degf_last_yes_no_knockoff_best_risk",
                "degf_last_yes_no_knockoff_adjusted",
                "degf_last_yes_no_detector_score",
                "degf_last_yes_no_detector_support",
            ]
        }
        label_value = int(label[0].item() if hasattr(label[0], "item") else label[0])
        pred_value = int(pred_list[-1]) if pred_list else None
        diag_row = {
            "sample_idx": batch_id + 1,
            "image_path": image_path[0] if isinstance(image_path, (list, tuple)) else image_path,
            "question": qs,
            "object": object_phrase,
            "answer": outputs,
            "pred": pred_value,
            "label": label_value,
            "split_path": args.pope_path,
            **yes_no_diag,
        }
        logger.info("[YesNoDiag] " + json.dumps(diag_row, ensure_ascii=False, sort_keys=True))
        if dist.get_rank() == 0 and diag_jsonl_path is not None:
            with open(diag_jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(diag_row, ensure_ascii=False, sort_keys=True) + "\n")

        if args.use_diffusion:
            # print each token in a list
            output_list = [tokenizer.decode([token]) for token in output_ids[:, input_token_len:].tolist()[0]]
            printout = ""
            for token, risk in zip(output_list, risk_list):
                printout += f"{token}({risk}) "
            logger.info(printout)
        if label == 1: logger.info(f"GT: Yes")
        elif label == 0: logger.info(f"GT: No")

        acc, precision, recall, f1, yes_ratio = print_acc(pred_list, label_list, logger)
        acc = round(acc*100,2)
        precision = round(precision*100,2)
        recall = round(recall*100,2)
        f1 = round(f1*100,2)
        yes_ratio = round(yes_ratio*100,2)
        logger.info(
            f"acc: {acc}, precision: {precision}, recall: {recall}, f1: {f1}, yes_ratio: {yes_ratio}"
        )

        sample_total_sec = time.perf_counter() - sample_t0
        other_time_sec = max(sample_total_sec - llm_time_sec - diffusion_time_sec, 0.0)
        timing_count += 1
        timing_total_sec_sum += sample_total_sec
        timing_llm_sec_sum += llm_time_sec
        timing_diffusion_sec_sum += diffusion_time_sec
        timing_other_sec_sum += other_time_sec
        logger.info(
            f"[Timing] sample={batch_id + 1}, total={sample_total_sec:.3f}s, "
            f"llm={llm_time_sec:.3f}s, diffusion={diffusion_time_sec:.3f}s, other={other_time_sec:.3f}s"
        )
        if dist.get_rank() == 0 and timing_csv_path is not None:
            with open(timing_csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    batch_id + 1,
                    f"{sample_total_sec:.6f}",
                    f"{llm_time_sec:.6f}",
                    f"{diffusion_time_sec:.6f}",
                    f"{other_time_sec:.6f}",
                    qs,
                    outputs,
                ])
        
        logger.info(f"="*50)
        np.save(f"{experiment_dir}/pred_list.npy", pred_list)
        np.save(f"{experiment_dir}/pred_list2.npy", pred_list2)
        np.save(f"{experiment_dir}/risk_list.npy", risk_list_first)
        np.save(f"{experiment_dir}/label_list.npy", label_list)

    if len(pred_list) != 0:
        logger.info(vars(args))
        if timing_count > 0:
            avg_total_sec = timing_total_sec_sum / timing_count
            avg_llm_sec = timing_llm_sec_sum / timing_count
            avg_diffusion_sec = timing_diffusion_sec_sum / timing_count
            avg_other_sec = timing_other_sec_sum / timing_count
            logger.info(
                f"[TimingAvg] samples={timing_count}, total={avg_total_sec:.3f}s, "
                f"llm={avg_llm_sec:.3f}s, diffusion={avg_diffusion_sec:.3f}s, other={avg_other_sec:.3f}s"
            )
            if dist.get_rank() == 0 and timing_csv_path is not None:
                with open(timing_csv_path, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        "AVG",
                        f"{avg_total_sec:.6f}",
                        f"{avg_llm_sec:.6f}",
                        f"{avg_diffusion_sec:.6f}",
                        f"{avg_other_sec:.6f}",
                        "",
                        "",
                    ])
        # logger.info("Prompt for Aug:", prompt_aug)
        # logger.info("Prompt for ritual:", prompt_out)
        acc, precision, recall, f1, yes_ratio = print_acc(pred_list, label_list, logger)
        
        acc = round(acc*100,2)
        precision = round(precision*100,2)
        recall = round(recall*100,2)
        f1 = round(f1*100,2)
        yes_ratio = round(yes_ratio*100,2)
        
        logger.info(
            f"acc: {acc}, precision: {precision}, recall: {recall}, f1: {f1}, yes_ratio: {yes_ratio}"
        )
        if args.use_ritual:
            logger.info(f"RITUAL Transformation: {pos_aug_counter}")

        np.save(f"{experiment_dir}/pred_list.npy", pred_list)
        np.save(f"{experiment_dir}/risk_list.npy", risk_list_first)

if __name__ == "__main__":
    main()
