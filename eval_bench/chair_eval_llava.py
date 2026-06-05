import os
import sys
import json
import subprocess
import random
import argparse
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
import csv
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/experiments')
# print(sys.path)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, Conversation, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria

from utils import dist_util
from utils.logger import create_logger
from glob import glob

import re
from PIL import Image
from torchvision.transforms import v2

from chair_loader import CHAIRDataset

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

try:
    from chair import synonyms_txt as CHAIR_SYNONYMS_TXT
except Exception:
    CHAIR_SYNONYMS_TXT = ""

evolve_degf_sampling()
torch.multiprocessing.set_sharing_strategy('file_system')

import warnings
warnings.filterwarnings(action='ignore')

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_int_float_map(text):
    thresholds = {}
    for item in str(text or "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            key, value = item.split(":", 1)
        elif "=" in item:
            key, value = item.split("=", 1)
        else:
            raise argparse.ArgumentTypeError(f"Expected KEY:VALUE threshold item, got {item!r}")
        thresholds[int(key.strip())] = float(value.strip())
    return thresholds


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
    "featuring", "depicts", "depicting", "showcases", "showing", "against", "can",
}

OPEN_VOCAB_DROP_WORDS = {
    "a", "an", "the", "this", "that", "these", "those", "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten", "some", "several", "many", "multiple", "few",
    "couple", "pair", "group", "there", "main", "image", "photo", "picture", "scene",
    "object", "objects", "visible", "he", "she", "it", "him", "her", "they", "them", "his",
    "hers", "their", "its", "to", "next", "and",
    "other",
}

OPEN_VOCAB_LEADING_MODIFIERS = {
    "small", "large", "big", "little", "young", "old", "tall", "short", "long", "wide", "narrow",
    "red", "blue", "green", "yellow", "black", "white", "brown", "gray", "grey", "orange",
    "purple", "pink", "silver", "gold", "colorful", "dark", "light", "wooden", "metal",
    "plastic", "clear", "round", "square", "rectangular", "open", "closed", "lush", "sharp",
    "creamy", "fake", "generated", "computer-generated", "sunny", "fast", "thick",
    "curvy", "consistent", "deliberate", "solely", "bright", "close", "closer",
    "delicious", "deliciou", "generous", "generou", "significant", "various", "wet",
}

OPEN_VOCAB_NON_OBJECT_HEADS = {
    "angle", "area", "background", "caption", "center", "corner", "detail", "foreground",
    "hygiene", "image", "outside", "patio", "photo", "picture", "plaza", "scene", "task",
    "view",
}

NATURAL_CLAIM_RELATION_WORDS = {
    "appears", "appear", "located", "positioned", "placed", "shown", "seen", "visible",
    "display", "displays", "displayed", "surrounded", "is", "are", "was", "were", "near", "nearby", "beside", "behind", "front", "inside", "outside",
    "between", "among", "along", "throughout", "within", "around", "across", "under", "with",
    "over", "above", "below", "resembles", "resemble", "made", "filled", "covered",
    "scattered", "found", "generated", "attached", "standing", "sitting", "walking", "running", "holding",
    "wearing", "looking", "observing", "interacting", "exploring", "seeking", "flying", "soaring",
    "jumping", "brushing", "riding", "tucked", "depict", "depicts", "depicting", "localize", "localized",
}

NATURAL_CLAIM_TRAILING_WORDS = {
    "up", "out", "in", "on", "off", "filled", "made", "covered", "scattered", "found",
    "located", "positioned", "placed", "shown", "seen", "visible", "displayed",
}

NATURAL_CLAIM_NON_ENTITY_HEADS = OPEN_VOCAB_NON_OBJECT_HEADS | {
    "ability", "accent", "action", "activity", "addition", "amount", "arrangement", "attention", "attribute",
    "color", "count", "curiosity", "direction", "distance", "emotion", "event",
    "expression", "grace", "height", "middle", "modifier",
    "common", "commitment", "description", "entity", "enthusiast", "intersection", "leave",
    "location", "motion", "name", "noun", "number", "outdoor", "phrase", "pitch", "point", "pose", "position",
    "quality", "region", "relation", "room", "service", "setting", "side", "siz", "size",
    "style", "surface", "top", "bottom", "left", "right", "prowess", "competition",
    "atmosphere", "entertainment", "scenery", "wind",
    "surrounding", "surroundings",
}

NATURAL_CLAIM_GENERIC_FRAGMENTS = {
    "part", "patch", "piece", "section", "portion", "shape", "item", "thing", "stuff",
    "cut", "half",
}

NATURAL_CLAIM_SCENE_HEADS = {
    "beach", "field", "ground", "lake", "ocean", "park", "road", "sidewalk", "sky",
    "street", "water", "zoo",
}

NATURAL_CLAIM_PART_HEADS = {
    "arm", "back", "eye", "finger", "hand", "head", "leg", "mouth", "tail", "tooth",
}

NATURAL_CLAIM_ING_NOUNS = {
    "building", "clothing", "flooring", "bedding", "ring", "earring",
}

NATURAL_CLAIM_ORDINAL_TOKENS = {"st", "nd", "rd", "th"}

def singularize_open_vocab_word(word):
    word = str(word or "").strip("-").lower()
    if word == "leaves":
        return "leaf"
    if len(word) <= 3 or word in {"men", "women", "children", "people"}:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("zes") and len(word) > 4:
        return word[:-1]
    if word.endswith(("ses", "xes", "ches", "shes")) and len(word) > 4:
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
    while len(words) > 1 and words[0] in OPEN_VOCAB_LEADING_MODIFIERS:
        words.pop(0)
    if not words or words[-1] in OPEN_VOCAB_NON_OBJECT_HEADS:
        return ""
    words[-1] = singularize_open_vocab_word(words[-1])
    return " ".join(words)


def tokenize_claim_phrase(text):
    return re.findall(r"[a-z]+", str(text or "").lower())


def normalize_natural_object_claim(text):
    words = [
        word for word in tokenize_claim_phrase(text)
        if word not in OPEN_VOCAB_DROP_WORDS and word not in NATURAL_CLAIM_ORDINAL_TOKENS
    ]
    if not words:
        return ""
    if any(word in {"generated", "rendered"} for word in words):
        return ""

    # If the model emits a short clause, keep only the noun phrase before the
    # first predicate/relation marker instead of turning the clause into a claim.
    for idx, word in enumerate(words):
        if word in NATURAL_CLAIM_RELATION_WORDS:
            words = words[:idx]
            break
    while words and words[-1] in NATURAL_CLAIM_TRAILING_WORDS:
        words.pop()
    if not words:
        return ""

    claim = normalize_open_vocab_mention(words)
    if not claim:
        return ""
    claim_words = claim.split()
    head = claim_words[-1]
    if len(claim_words) > 4:
        return ""
    if (
        head in NATURAL_CLAIM_NON_ENTITY_HEADS
        or head in NATURAL_CLAIM_SCENE_HEADS
        or head in NATURAL_CLAIM_PART_HEADS
        or head in NATURAL_CLAIM_GENERIC_FRAGMENTS
        or head in OPEN_VOCAB_LEADING_MODIFIERS
    ):
        return ""
    if len(claim_words) == 1:
        if head.endswith("ing") and head not in NATURAL_CLAIM_ING_NOUNS:
            return ""
        if head.endswith("ed"):
            return ""
        if head.endswith(("ly", "ous", "ive", "able", "ible", "al", "ic", "ary", "ory", "less", "ful")):
            return ""
    if any(word in NATURAL_CLAIM_RELATION_WORDS for word in claim_words):
        return ""
    return claim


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


def extract_natural_claim_object_words(text, max_objects=12):
    if max_objects <= 0:
        return []
    found = []
    seen = set()
    raw_mentions = extract_open_vocab_object_mentions(text, max_objects=max_objects * 3)
    for mention in raw_mentions:
        claim = normalize_natural_object_claim(mention)
        if not claim or claim in seen:
            continue
        found.append(claim)
        seen.add(claim)
        if len(found) >= max_objects:
            break
    return found


def parse_json_object_claims(text, max_objects=12, natural_filter=False):
    raw = str(text or "").strip()
    candidates = []
    try:
        parsed = json.loads(raw)
    except Exception:
        match = re.search(r"\[[\s\S]*?\]", raw)
        if not match:
            parsed = None
        else:
            try:
                parsed = json.loads(match.group(0))
            except Exception:
                parsed = None
    if isinstance(parsed, list):
        candidates = parsed
    elif isinstance(parsed, dict):
        for key in ("claims", "objects", "object_claims"):
            if isinstance(parsed.get(key), list):
                candidates = parsed[key]
                break
    if not candidates:
        # Some models emit a valid-looking JSON array but stop before the
        # closing bracket. Recover quoted strings instead of falling back to
        # the noisier regex chunker.
        if natural_filter:
            candidates = re.findall(r'"[^"\n]{1,80}"\s*:\s*"([^"\n]{2,120})"', raw)
        else:
            key_pattern = (
                r'"(?:claim|object|object_claim|object claim|object commitment|'
                r'commitment|entity|name)"\s*:\s*"([^"\n]{2,80})"'
            )
            candidates = re.findall(key_pattern, raw, flags=re.IGNORECASE)
        if not candidates:
            candidates = re.findall(r'"([^"\n]{2,80})"', raw)
    if not candidates:
        match = re.search(r"\[([^\[\]\n]{2,500})\]", raw)
        if match:
            unquoted = []
            for item in match.group(1).split(","):
                item = item.strip().strip("'\"")
                if re.search(r"[A-Za-z]", item):
                    unquoted.append(item)
            candidates = unquoted
    found = []
    seen = set()
    for item in candidates:
        if isinstance(item, dict):
            item_text = ""
            for key in (
                "claim", "object", "object_claim", "object claim", "object commitment",
                "commitment", "entity", "name",
            ):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    item_text = value
                    break
            if not item_text:
                for value in item.values():
                    if isinstance(value, str) and value.strip():
                        item_text = value
                        break
        elif isinstance(item, str):
            item_text = item
        else:
            continue
        if natural_filter:
            claim = normalize_natural_object_claim(item_text)
        else:
            tokens = re.findall(r"[A-Za-z][A-Za-z-]+", item_text.lower())
            claim = normalize_open_vocab_mention(tokens)
        if not claim or claim in seen:
            continue
        found.append(claim)
        seen.add(claim)
        if len(found) >= max_objects:
            break
    return found


def build_claim_extraction_prompt(caption, mode="prompt"):
    if str(mode or "").lower() == "natural":
        return (
            "Extract image-verifiable object commitments from the caption.\n\n"
            "Definition:\n"
            "- An object commitment is a short noun phrase naming a concrete, visible physical entity "
            "with its own visual boundary in the image.\n\n"
            "Rules:\n"
            "1. Keep only entity names, not actions, poses, attributes, materials, colors, counts, "
            "relations, emotions, style, broad scene labels, or spatial regions.\n"
            "2. If a phrase is a clause or description, reduce it to the shortest entity noun phrase "
            "only when a concrete entity remains.\n"
            "3. Prefer the common object name over a modified description; keep a modifier only when "
            "it is needed to identify the entity.\n"
            "4. Do not use any external category list. Use the caption wording and open vocabulary.\n"
            "5. Return values only: at most 12 claims as one compact JSON array of strings, with no explanation, keys, or rule words. "
            "If there are no object commitments, return [].\n\n"
            "Caption:\n"
            + str(caption).strip()
        )
    return (
        "Extract concrete visible physical object claims from the caption.\n\n"
        "Rules:\n"
        "1. Keep only nouns or short noun phrases that name concrete physical entities visible in the image.\n"
        "2. Prefer whole object/entity names over attributes, actions, relations, scene labels, events, or object parts.\n"
        "3. Normalize each claim to the shortest common noun phrase; remove adjectives unless needed to identify the entity.\n"
        "4. Return at most 12 claims as one compact JSON array of strings, with no explanation. If there are no object claims, return [].\n\n"
        "Caption:\n"
        + str(caption).strip()
    )


def generate_prompt_filtered_claims(model, tokenizer, image, caption, args, mode="prompt"):
    conv_extract = Conversation(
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
    extract_q = DEFAULT_IMAGE_TOKEN + "\n" + build_claim_extraction_prompt(caption, mode=mode)
    conv_extract.append_message(conv_extract.roles[0], extract_q)
    conv_extract.append_message(conv_extract.roles[1], None)
    extract_prompt = conv_extract.get_prompt()
    extract_input_ids = tokenizer_image_token(
        extract_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).cuda()
    extract_stop = conv_extract.sep if conv_extract.sep_style != SeparatorStyle.TWO else conv_extract.sep2
    model._degf_runtime_context = {}
    with torch.inference_mode():
        with torch.no_grad():
            extract_output_ids, _ = model.generate(
                extract_input_ids,
                images=image.unsqueeze(0).half().cuda(),
                images_pos=None,
                images_neg=None,
                do_sample=False,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_new_tokens=args.degf_claim_extract_max_tokens,
                output_attentions=False,
                use_cache=True,
                use_ritual=False,
                use_vcd=False,
                use_m3id=False,
                use_diffusion=False,
                degf_alpha_pos=args.degf_alpha_pos,
                degf_alpha_neg=args.degf_alpha_neg,
                degf_beta=args.degf_beta,
            )
    extract_input_len = extract_input_ids.shape[1]
    extract_text = tokenizer.batch_decode(
        extract_output_ids[:, extract_input_len:], skip_special_tokens=True
    )[0].strip()
    if extract_text.endswith(extract_stop):
        extract_text = extract_text[:-len(extract_stop)].strip()
    return parse_json_object_claims(
        extract_text,
        max_objects=args.degf_claim_verify_max_objects,
        natural_filter=str(mode or "").lower() == "natural",
    ), extract_text


def find_subsequence_start(words, phrase_words):
    if not phrase_words or len(phrase_words) > len(words):
        return None
    end = len(words) - len(phrase_words) + 1
    for idx in range(end):
        if words[idx:idx + len(phrase_words)] == phrase_words:
            return idx
    return None


def claim_word_offsets(text, claims):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    offsets = {}
    for claim in claims:
        terms = [
            term for term, canonical in CHAIR_OBJECT_CANONICAL_BY_TERM.items()
            if canonical == claim
        ]
        terms.append(claim)
        best = None
        for term in sorted(set(terms), key=lambda x: (-len(x.split()), -len(x), x)):
            phrase_words = re.findall(r"[a-z0-9]+", term.lower())
            pos = find_subsequence_start(words, phrase_words)
            if pos is not None and (best is None or pos < best):
                best = pos
        if best is not None:
            offsets[claim] = best
    return offsets


def parse_claim_verification(text, candidates):
    lower = str(text).lower()
    lower = re.sub(r"\byes\s*/\s*no\b", "", lower)
    lower = re.sub(r"\bobject\s*[:=\-]?\s*(yes|no)\b", "", lower)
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


def parse_yes_no_probe_answer(text):
    line = str(text or "").strip().splitlines()[0] if str(text or "").strip() else ""
    words = re.findall(r"[A-Za-z']+", line)
    if any(word.lower() in {"no", "not"} or word.lower().endswith("n't") for word in words):
        return False
    if any(word.lower() == "yes" for word in words):
        return True
    return None


YES_NO_EVIDENCE_BIAS_MODES = {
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


YES_NO_DETECTOR_BIAS_MODES = {
    "detector_calibrated_soft_overtrust_object_commitment_controller",
    "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
    "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
}


YES_NO_KNOCKOFF_BIAS_MODES = {
    "knockoff_soft_overtrust_object_commitment_controller",
    "detector_knockoff_calibrated_soft_overtrust_object_commitment_controller",
    "detector_gated_knockoff_calibrated_soft_overtrust_object_commitment_controller",
}


def run_pope_style_object_probe(
    model,
    tokenizer,
    image,
    raw_image,
    object_phrase,
    args,
    degf_clip_bundle=None,
    owlvit_bundle=None,
    self_object_ledger_words=None,
    self_object_ledger_text="",
    sd_feedback_pipe=None,
):
    question = args.degf_claim_probe_question_template.format(object=object_phrase)
    conv_probe = Conversation(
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
    conv_probe.append_message(conv_probe.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
    conv_probe.append_message(conv_probe.roles[1], None)
    probe_prompt = conv_probe.get_prompt()
    probe_input_ids = tokenizer_image_token(
        probe_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).cuda()
    probe_stop = conv_probe.sep if conv_probe.sep_style != SeparatorStyle.TWO else conv_probe.sep2
    stop_token_ids = tokenizer.encode(probe_stop, add_special_tokens=False)

    mode = str(args.degf_yes_no_bias_mode or "constant").lower()
    yes_no_knockoff_margin = None
    yes_no_knockoff_claim_risk = None
    yes_no_knockoff_best_risk = None
    yes_no_detector_score = None
    if mode in YES_NO_KNOCKOFF_BIAS_MODES and degf_clip_bundle is not None and raw_image is not None:
        canonical_phrase = canonicalize_chair_object(object_phrase)
        if canonical_phrase and canonical_phrase != "person":
            knockoff_features = build_clip_claim_features(
                degf_clip_bundle,
                raw_image,
                local=args.degf_claim_clip_veto_local,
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
    if mode in YES_NO_DETECTOR_BIAS_MODES and owlvit_bundle is not None and raw_image is not None:
        yes_no_detector_score = score_owlvit_object(owlvit_bundle, raw_image, object_phrase)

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
        "degf_allowed_object_words": self_object_ledger_words or set(),
        "degf_self_object_ledger_text": self_object_ledger_text,
        "degf_sd_pipe": sd_feedback_pipe,
        "degf_raw_image": raw_image,
    }
    with torch.inference_mode():
        with torch.no_grad():
            probe_output_ids, _ = model.generate(
                probe_input_ids,
                images=image.unsqueeze(0).half().cuda(),
                images_pos=None,
                images_neg=None,
                do_sample=False,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_new_tokens=args.degf_claim_probe_max_tokens,
                output_attentions=False,
                use_cache=True,
                use_ritual=False,
                use_vcd=False,
                use_m3id=False,
                use_diffusion=False,
                degf_alpha_pos=args.degf_alpha_pos,
                degf_alpha_neg=args.degf_alpha_neg,
                degf_beta=args.degf_beta,
            )
    probe_input_len = probe_input_ids.shape[1]
    probe_text = tokenizer.batch_decode(
        probe_output_ids[:, probe_input_len:], skip_special_tokens=True
    )[0].strip()
    if probe_text.endswith(probe_stop):
        probe_text = probe_text[:-len(probe_stop)].strip()
    diag = dict(getattr(model, "_degf_runtime_context", {}) or {})
    diag = {
        key: diag.get(key)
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
    return parse_yes_no_probe_answer(probe_text), probe_text, question, diag


def expand_claim_terms(claims, max_terms_per_claim=5):
    expanded = []
    for claim in claims:
        terms = [term for term, canonical in CHAIR_OBJECT_CANONICAL_BY_TERM.items() if canonical == claim]
        terms = sorted(set(terms), key=lambda x: (x != claim, len(x.split()), len(x), x))
        if not terms:
            terms = [claim]
        expanded.append("/".join(terms[:max_terms_per_claim]))
    return expanded


def forbidden_terms_for_claims(claims):
    terms = set()
    for claim in claims:
        terms.add(claim)
        for term, canonical in CHAIR_OBJECT_CANONICAL_BY_TERM.items():
            if canonical == claim:
                terms.add(term)
        for term in list(terms):
            if len(term) > 3 and not term.endswith("s"):
                terms.add(term + "s")
    return sorted(terms, key=lambda x: (-len(x.split()), -len(x), x))


def clean_enforced_caption(caption):
    caption = re.sub(r"\s+", " ", str(caption)).strip()
    caption = re.sub(r"\s+([,.;!?])", r"\1", caption)
    caption = re.sub(r"\b(?:a|an)\s+the visible area\b", "the visible area", caption, flags=re.IGNORECASE)
    caption = re.sub(r"\bthe\s+the visible area\b", "the visible area", caption, flags=re.IGNORECASE)
    caption = re.sub(r"\b(?:a|an)\s+nearby visual detail\b", "nearby visual detail", caption, flags=re.IGNORECASE)
    return caption


def locally_generalize_forbidden_claims(caption, rejected_claims, verified_claims):
    terms = forbidden_terms_for_claims(rejected_claims)
    if not terms:
        return caption
    revised = str(caption)
    quantifier = (
        r"(?:a|an|the|this|that|these|those|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"several|some|many|multiple|few|couple of|pair of|group of)"
    )
    for term in terms:
        escaped = re.escape(term).replace(r"\ ", r"\s+")
        phrase_pattern = rf"\b(?:{quantifier}\s+)?(?:[A-Za-z][A-Za-z-]*\s+){{0,2}}{escaped}\b"
        revised = re.sub(phrase_pattern, "the visible area", revised, flags=re.IGNORECASE)
    revised = clean_enforced_caption(revised)
    if revised:
        return revised
    if verified_claims:
        if len(verified_claims) == 1:
            return f"The image shows a {verified_claims[0]}."
        return "The image shows " + ", ".join(verified_claims[:-1]) + f", and {verified_claims[-1]}."
    return "The image shows a scene with no verified object claims."


def append_rescue_claims(caption, rescue_claims):
    normalized = normalize_text_for_match(caption)
    claims = []
    for claim in rescue_claims:
        if not claim:
            continue
        terms = [claim]
        terms.extend(
            term for term, canonical in CHAIR_OBJECT_CANONICAL_BY_TERM.items()
            if canonical == claim
        )
        if any(f" {term} " in normalized for term in terms):
            continue
        if claim not in claims:
            claims.append(claim)
    if not claims:
        return caption

    def with_article(word):
        article = "an" if word[:1].lower() in {"a", "e", "i", "o", "u"} else "a"
        if word == "person":
            return "a person"
        return f"{article} {word}"

    if len(claims) == 1:
        addition = f"{with_article(claims[0]).capitalize()} is also visible."
    else:
        mentions = [with_article(word) for word in claims]
        addition = "Other visible objects include " + ", ".join(mentions[:-1]) + f", and {mentions[-1]}."
    base = str(caption).strip()
    if base and base[-1] not in ".!?":
        base += "."
    return clean_enforced_caption((base + " " + addition).strip())


def enforce_forbidden_claims(caption, rejected_claims, verified_claims, mode="sentence"):
    terms = forbidden_terms_for_claims(rejected_claims)
    if not terms:
        return caption
    if mode == "local":
        return locally_generalize_forbidden_claims(caption, rejected_claims, verified_claims)
    sentences = re.split(r"(?<=[.!?])\s+", str(caption).strip())
    kept = []
    for sentence in sentences:
        normalized = normalize_text_for_match(sentence)
        if any(f" {term} " in normalized for term in terms):
            continue
        if sentence.strip():
            kept.append(sentence.strip())
    if kept:
        return " ".join(kept).strip()
    if verified_claims:
        if len(verified_claims) == 1:
            return f"The image shows a {verified_claims[0]}."
        return "The image shows " + ", ".join(verified_claims[:-1]) + f", and {verified_claims[-1]}."
    return "The image shows a scene with no verified object claims."


def build_clip_claim_features(clip_bundle, raw_image, local=False, grid=2, include_center=True):
    if clip_bundle is None or raw_image is None:
        return []
    images = [raw_image]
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
        candidates = []
        for group in groups:
            if claim not in group:
                continue
            candidates = [word for word in group if word != claim]
            break
        if not candidates:
            continue
        knockoff_map[claim] = candidates[:max_knockoffs]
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
        scored = [
            (knockoff, risks[knockoff])
            for knockoff in knockoffs
            if knockoff in risks
        ]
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


def consolidate_repeated_object_claims(caption):
    text = str(caption)
    if not text.strip() or not CHAIR_OBJECT_TERMS:
        return text
    term_to_canonical = CHAIR_OBJECT_CANONICAL_BY_TERM
    alternatives = sorted(CHAIR_OBJECT_TERMS, key=lambda x: (-len(x.split()), -len(x), x))
    pattern = re.compile(
        r"\b(?:(?:a|an|the|this|that|these|those)\s+)?("
        + "|".join(re.escape(term).replace(r"\ ", r"\s+") for term in alternatives)
        + r")\b",
        flags=re.IGNORECASE,
    )
    counts = {}

    def replacement(match):
        term = re.sub(r"\s+", " ", match.group(1).lower()).strip()
        canonical = term_to_canonical.get(term, term)
        count = counts.get(canonical, 0)
        counts[canonical] = count + 1
        if count == 0:
            return match.group(0)
        if term.endswith("s") or term in {"person", "people", "men", "women", "children"}:
            return "they"
        return "it"

    return clean_enforced_caption(pattern.sub(replacement, text))


def parse_args():
    parser = argparse.ArgumentParser(description="POPE-Adv evaluation on LVLMs.")
    parser.add_argument("--model_path", type=str, help="model")
    parser.add_argument("--model_base", type=str, default="llava")

    parser.add_argument("--conv_mode", type=str, default="llava_v1")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--degf_caption_prompt", type=str, default="")

    parser.add_argument("--data_path", type=str, default="/mnt/server17_hard1/sangmin/data/coco/val2014/", help="data path")
    parser.add_argument("--anno_path", type=str, default="/mnt/server17_hard1/sangmin/data/coco/annotations/instances_val2014.json")
    parser.add_argument("--log_path", type=str, default="/mnt/server16_hard0/sangmin/code/neurips2024/logs/chair")
    parser.add_argument("--out_path", type=str, default="/mnt/server16_hard0/sangmin/code/neurips2024/chair_results/llava", help="output path")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="num workers")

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
    parser.add_argument("--degf_clip_local_verify", type=str2bool, default=False)
    parser.add_argument("--degf_clip_local_grid", type=int, default=2)
    parser.add_argument("--degf_clip_local_include_center", type=str2bool, default=True)
    parser.add_argument("--degf_clip_evidence_prompt", type=str2bool, default=False)
    parser.add_argument("--degf_clip_evidence_threshold", type=float, default=0.72)
    parser.add_argument("--degf_clip_evidence_max_objects", type=int, default=8)
    parser.add_argument("--degf_clip_evidence_local", type=str2bool, default=True)
    parser.add_argument("--degf_claim_rescue_clip_evidence", type=str2bool, default=False)
    parser.add_argument("--degf_claim_rescue_self_ledger", type=str2bool, default=False)
    parser.add_argument("--degf_claim_rescue_vote_threshold", type=int, default=3)
    parser.add_argument("--degf_claim_rescue_max_objects", type=int, default=3)
    parser.add_argument("--degf_claim_rescue_ledger_lowrisk", type=str2bool, default=False)
    parser.add_argument("--degf_claim_rescue_ledger_lowrisk_threshold", type=float, default=0.72)
    parser.add_argument("--degf_claim_rescue_counterfactual_lift", type=str2bool, default=False)
    parser.add_argument("--degf_claim_rescue_counterfactual_min_lift", type=int, default=1)
    parser.add_argument("--degf_claim_rescue_counterfactual_apply_to", type=str, default="all",
                        choices=["all", "ledger_supported", "ledger_missing"])
    parser.add_argument("--degf_enable_np_cache", type=str2bool, default=False)
    parser.add_argument("--degf_np_cache_size", type=int, default=64)
    parser.add_argument("--degf_debug_np_cache", type=str2bool, default=False)
    parser.add_argument("--degf_enable_phrase_rollback", type=str2bool, default=False)
    parser.add_argument("--degf_phrase_rollback_max", type=int, default=2)
    parser.add_argument("--degf_phrase_rollback_ban_steps", type=int, default=1)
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
    parser.add_argument("--degf_object_deferral_delta", type=float, default=25.0)
    parser.add_argument("--degf_object_deferral_risk_threshold", type=float, default=0.25)
    parser.add_argument("--degf_object_deferral_topk", type=int, default=1)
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
    parser.add_argument("--degf_ledger_rewrite_caption", type=str2bool, default=False)
    parser.add_argument("--degf_ledger_rewrite_max_tokens", type=int, default=64)
    parser.add_argument("--degf_claim_verify_caption", type=str2bool, default=False)
    parser.add_argument("--degf_claim_verify_mode", type=str, default="batch",
                        choices=["batch", "pope_probe"],
                        help="Use batch caption verification or independent POPE-style yes/no probes per object claim.")
    parser.add_argument("--degf_claim_verify_coco_only", type=str2bool, default=False)
    parser.add_argument("--degf_claim_objectness_filter", type=str, default="none",
                        choices=["none", "prompt", "natural"],
                        help="Use a generic prompt to extract concrete visible physical object claims before verification.")
    parser.add_argument("--degf_claim_extract_max_tokens", type=int, default=96)
    parser.add_argument("--degf_claim_probe_max_tokens", type=int, default=3)
    parser.add_argument("--degf_claim_probe_question_template", type=str,
                        default="Is there a {object} in the image? Please answer with yes or no only.")
    parser.add_argument("--degf_claim_verify_max_objects", type=int, default=12)
    parser.add_argument("--degf_claim_verify_max_tokens", type=int, default=96)
    parser.add_argument("--degf_claim_verify_votes", type=int, default=1)
    parser.add_argument("--degf_claim_verify_vote_threshold", type=int, default=1)
    parser.add_argument("--degf_claim_verify_include_draft", type=str2bool, default=True)
    parser.add_argument("--degf_claim_counterfactual_verify", type=str2bool, default=False)
    parser.add_argument("--degf_claim_counterfactual_min_yes_lift", type=int, default=1)
    parser.add_argument("--degf_claim_counterfactual_apply_to", type=str, default="ledger_missing",
                        choices=["all", "ledger_missing"])
    parser.add_argument("--degf_claim_counterfactual_reject", type=str2bool, default=True)
    parser.add_argument("--degf_claim_seq_budget", type=str2bool, default=False)
    parser.add_argument("--degf_claim_seq_budget_alpha", type=float, default=2.4)
    parser.add_argument("--degf_claim_seq_budget_decision_start_rank", type=int, default=0,
                        help="Object rank before which the sequential budget only logs and never rejects.")
    parser.add_argument("--degf_claim_seq_budget_start_after", type=int, default=2)
    parser.add_argument("--degf_claim_seq_budget_missing_cost", type=float, default=0.75)
    parser.add_argument("--degf_claim_seq_budget_ledger_cost", type=float, default=0.15)
    parser.add_argument("--degf_claim_seq_budget_vote_gap_cost", type=float, default=0.35)
    parser.add_argument("--degf_claim_seq_budget_min_lift", type=int, default=-1)
    parser.add_argument("--degf_claim_seq_budget_lift_gap_cost", type=float, default=0.6)
    parser.add_argument("--degf_claim_seq_budget_late_cost", type=float, default=0.08)
    parser.add_argument("--degf_claim_seq_budget_clip_cost", type=float, default=0.0)
    parser.add_argument("--degf_claim_seq_budget_clip_threshold", type=float, default=0.78)
    parser.add_argument("--degf_claim_seq_budget_reward", type=float, default=0.1)
    parser.add_argument("--degf_claim_rescue_skip_seq_rejected", type=str2bool, default=False)
    parser.add_argument("--degf_claim_rescue_skip_seq_rejected_start_rank", type=int, default=0)
    parser.add_argument("--degf_claim_rescue_skip_seq_rejected_apply_to", type=str, default="all",
                        choices=["all", "ledger_missing", "ledger_supported"])
    parser.add_argument("--degf_claim_reject_vote_threshold", type=int, default=1)
    parser.add_argument("--degf_claim_reject_unverified", type=str2bool, default=True)
    parser.add_argument("--degf_claim_reject_late_unverified", type=str2bool, default=False)
    parser.add_argument("--degf_claim_late_unverified_start", type=int, default=32)
    parser.add_argument("--degf_claim_late_verify_vote_threshold", type=int, default=0)
    parser.add_argument("--degf_claim_clip_veto", type=str2bool, default=False)
    parser.add_argument("--degf_claim_clip_veto_threshold", type=float, default=0.76)
    parser.add_argument("--degf_claim_clip_veto_late_threshold", type=float, default=-1.0)
    parser.add_argument("--degf_claim_clip_veto_object_order_start", type=int, default=0)
    parser.add_argument("--degf_claim_clip_veto_object_order_threshold", type=float, default=-1.0)
    parser.add_argument("--degf_claim_clip_veto_nonunanimous_threshold", type=float, default=-1.0)
    parser.add_argument("--degf_claim_clip_veto_yes_count_thresholds", type=str, default="")
    parser.add_argument("--degf_claim_clip_veto_ledger_missing_threshold", type=float, default=-1.0)
    parser.add_argument("--degf_claim_clip_veto_ledger_supported_threshold", type=float, default=-1.0)
    parser.add_argument("--degf_claim_clip_veto_ledger_supported_min_yes_count", type=int, default=-1)
    parser.add_argument("--degf_claim_clip_veto_mode", type=str, default="late_or_nonunanimous",
                        choices=["all", "late", "nonunanimous", "late_or_nonunanimous"])
    parser.add_argument("--degf_claim_clip_veto_local", type=str2bool, default=True)
    parser.add_argument("--degf_claim_clip_veto_skip_person", type=str2bool, default=True)
    parser.add_argument("--degf_owlvit_model_path", type=str, default="google/owlvit-base-patch32")
    parser.add_argument("--degf_owlvit_score_threshold", type=float, default=0.15)
    parser.add_argument("--degf_owlvit_score_weight", type=float, default=0.15)
    parser.add_argument("--degf_claim_detector_rescue", type=str2bool, default=False)
    parser.add_argument("--degf_claim_detector_rescue_threshold", type=float, default=-1.0)
    parser.add_argument("--degf_claim_detector_rescue_apply_to", type=str, default="ledger_supported",
                        choices=["all", "ledger_supported", "ledger_missing", "rescue_source"])
    parser.add_argument("--degf_claim_detector_veto", type=str2bool, default=False)
    parser.add_argument("--degf_claim_detector_veto_threshold", type=float, default=-1.0)
    parser.add_argument("--degf_claim_detector_veto_apply_to", type=str, default="late_or_missing",
                        choices=["all", "ledger_missing", "nonunanimous", "late", "late_or_missing"])
    parser.add_argument("--degf_claim_detector_skip_person", type=str2bool, default=True)
    parser.add_argument("--degf_claim_knockoff_veto", type=str2bool, default=False)
    parser.add_argument("--degf_claim_knockoff_margin", type=float, default=0.015)
    parser.add_argument("--degf_claim_knockoff_max", type=int, default=4)
    parser.add_argument("--degf_claim_knockoff_apply_to", type=str, default="all",
                        choices=["all", "ledger_missing", "nonunanimous", "late", "late_or_missing"])
    parser.add_argument("--degf_claim_knockoff_skip_person", type=str2bool, default=True)
    parser.add_argument("--degf_claim_knockoff_min_risk", type=float, default=0.0)
    parser.add_argument("--degf_claim_knockoff_budget_cost", type=float, default=0.0)
    parser.add_argument("--degf_claim_knockoff_budget_margin", type=float, default=0.015)
    parser.add_argument("--degf_claim_rewrite_caption", type=str2bool, default=True)
    parser.add_argument("--degf_claim_rewrite_max_tokens", type=int, default=64)
    parser.add_argument("--degf_claim_rewrite_strict_verified_only", type=str2bool, default=True)
    parser.add_argument("--degf_claim_rewrite_preserve_length", type=str2bool, default=False)
    parser.add_argument("--degf_claim_rewrite_only_when_rejected", type=str2bool, default=False)
    parser.add_argument("--degf_claim_enforce_forbidden", type=str2bool, default=False)
    parser.add_argument("--degf_claim_enforce_mode", type=str, default="sentence", choices=["sentence", "local"])
    parser.add_argument("--degf_claim_consolidate_repeated", type=str2bool, default=False)
    parser.add_argument("--degf_enable_attention_diagnostic", type=str2bool, default=False)
    parser.add_argument("--degf_attention_diagnostic_path", type=str, default="")
    parser.add_argument("--degf_enable_eos_logit_bias", type=str2bool, default=False)
    parser.add_argument("--degf_eos_logit_bias", type=float, default=0.0)
    parser.add_argument("--degf_eos_bias_start", type=float, default=40.0)
    parser.add_argument("--degf_eos_bias_temp", type=float, default=6.0)
    parser.add_argument("--degf_eos_bias_min_nouns", type=int, default=0)
    parser.add_argument("--degf_eos_bias_object_scale", type=float, default=0.0)

    parser.add_argument("--num_eval_samples", type=int, default=500)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--experiment_index", type=int, default=0)

    parser.add_argument("--auto_eval_chair", type=str2bool, default=True)
    parser.add_argument("--chair_eval_cache", type=str, default="chair.pkl")
    parser.add_argument("--chair_eval_coco_path", type=str, default="")
    parser.add_argument("--chair_eval_save_path", type=str, default="")

    args = parser.parse_known_args()[0]
    return args


def auto_run_chair_eval(args, experiment_index, logger):
    eval_index = f"{experiment_index:03d}"
    cap_file = os.path.join(args.out_path, f"exp_{eval_index}.jsonl")
    save_path = args.chair_eval_save_path or os.path.join(args.out_path, f"exp_{eval_index}_result.jsonl")
    coco_path = args.chair_eval_coco_path or os.path.dirname(args.anno_path)

    if not os.path.exists(cap_file):
        logger.error(f"[CHAIR Eval] caption file not found: {cap_file}")
        return

    chair_cmd = [
        sys.executable,
        "eval_bench/chair.py",
        "--cap_file", cap_file,
        "--image_id_key", "image_id",
        "--caption_key", "caption",
        "--cache", args.chair_eval_cache,
        "--coco_path", coco_path,
        "--save_path", save_path,
    ]
    logger.info(f"[CHAIR Eval] running: {' '.join(chair_cmd)}")
    try:
        subprocess.run(chair_cmd, check=True)
        logger.info(f"[CHAIR Eval] saved result to: {save_path}")
    except subprocess.CalledProcessError as e:
        logger.error(f"[CHAIR Eval] failed with return code {e.returncode}")


def main():
    args = parse_args()
    args.degf_claim_clip_veto_yes_count_threshold_map = parse_int_float_map(
        args.degf_claim_clip_veto_yes_count_thresholds
    )
    # print(args)
    # Setup DDP:
    dist_util.setup_dist(args)
    device = dist_util.device()

    # Setup an experiment folder:
    if dist.get_rank() == 0:
        os.makedirs(
            args.log_path, exist_ok=True
        )  # Make results folder (holds all experiment subfolders)
        model_string_name = args.model_path.split("/")[-1]
        # experiment_index = len(glob(f"{args.log_path}/{model_string_name}/*")) + args.experiment_index
        experiment_index = args.experiment_index
        experiment_dir = f"{args.log_path}/{model_string_name}/{experiment_index}"  # Create an experiment folder
        os.makedirs(experiment_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        timing_csv_path = os.path.join(experiment_dir, f"timing_{run_stamp}.csv")
        with open(timing_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "sample_idx",
                "image_id",
                "total_sec",
                "generation_sec",
                "other_sec",
                "remain_samples",
                "eta_sec",
                "caption",
            ])
        logger.info(f"Experiment directory created at {experiment_dir}")
        logger.info(f"Timing csv: {timing_csv_path}")
    else:
        logger = create_logger(None)
        timing_csv_path = None

    if dist.get_rank() == 0:
        logger.info(f"[RunConfig] {json.dumps(vars(args), ensure_ascii=False, sort_keys=True)}")

    # ========================================
    #             Model & Dataset
    # ========================================
    logger.info('Initializing Model')

    #### for ritual
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, None, model_name)

    chair_dataset = CHAIRDataset(
        data_path=args.data_path,
        anno_path=args.anno_path,
        trans=image_processor,
        model=args.model_base
    )
    chair_loader = DataLoader(
        chair_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers,
        drop_last=False
    )

    os.makedirs(
        args.out_path, exist_ok=True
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
    pipe = None
    if args.use_diffusion and not args.degf_enable_sd_logit_intervention and not args.degf_enable_noun_logit_penalty:
        # sd_pipe = get_image_variation_pipeline()
        pipe = get_image_generation_pipeline()
    sd_feedback_pipe = None
    degf_clip_bundle = None
    owlvit_bundle = None
    dynamic_mode = str(args.degf_noun_penalty_dynamic_mode).lower()
    evidence_commitment_modes = {
        "object_commitment_controller",
        "precision_balanced_object_commitment",
        "evidence_object_commitment_controller",
        "visual_object_ledger",
        "object_acceptance_ledger",
        "evidence_competition_ledger",
        "object_evidence_ledger",
    }
    needs_clip_bundle = (
        args.degf_claim_clip_veto
        or args.degf_claim_knockoff_veto
        or float(args.degf_claim_knockoff_budget_cost) > 0
        or (
            args.degf_claim_seq_budget
            and float(args.degf_claim_seq_budget_clip_cost) > 0
        )
        or args.degf_clip_evidence_prompt
        or args.degf_claim_rescue_clip_evidence
        or (
            str(args.degf_claim_verify_mode).lower() == "pope_probe"
            and args.degf_enable_yes_no_logit_bias
            and str(args.degf_yes_no_bias_mode).lower() in YES_NO_EVIDENCE_BIAS_MODES
        )
        or str(args.degf_risk_metric).lower() == "clip"
        or (
            args.degf_enable_noun_logit_penalty
            and dynamic_mode in {
                "clip_gate",
                "clip_margin_gate",
                "evidence_gate",
                "evidence_margin_gate",
                "clip_evidence_margin_gate",
                "self_object_ledger_visual_rescue",
                "active_self_object_ledger",
                "ledger_active_rescue",
                *evidence_commitment_modes,
            }
        )
    )
    if needs_clip_bundle:
        clip_device = args.degf_clip_device or ("cuda" if torch.cuda.is_available() else "cpu")
        degf_clip_bundle = load_clip_risk_bundle(model_path=args.degf_clip_model_path, device=clip_device)
    needs_sd_feedback_pipe = args.degf_enable_sd_logit_intervention or (
        args.degf_enable_noun_logit_penalty
        and dynamic_mode in {"sd_uncond_margin_gate", "sd_margin_gate"}
    )
    if needs_sd_feedback_pipe:
        logger.info("[SD Feedback] loading pipeline from: %s", args.degf_sd_model_path)
        sd_feedback_pipe = load_sd_pipeline_for_feedback(
            model_path=args.degf_sd_model_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
    needs_owlvit = (
        args.degf_claim_detector_rescue
        or args.degf_claim_detector_veto
        or (
            str(args.degf_claim_verify_mode).lower() == "pope_probe"
            and args.degf_enable_yes_no_logit_bias
            and str(args.degf_yes_no_bias_mode).lower() in YES_NO_DETECTOR_BIAS_MODES
        )
    )
    if needs_owlvit:
        detector_device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("[OWL-ViT] loading detector from: %s", args.degf_owlvit_model_path)
        owlvit_bundle = load_owlvit_detector(args.degf_owlvit_model_path, detector_device)

    effective_total = min(args.num_eval_samples, len(chair_loader))
    progress_bar = tqdm(total=effective_total, desc="CHAIR eval", dynamic_ncols=True)
    start_time = time.time()
    last_progress_log_time = start_time
    timing_count = 0
    timing_total_sec_sum = 0.0
    timing_generation_sec_sum = 0.0
    timing_other_sec_sum = 0.0

    for batch_id, data in enumerate(chair_loader):
        sample_t0 = time.perf_counter()
        generation_time_sec = 0.0

        # early stop for debuggging purpose
        # if batch_id == 20:
        #     break
        if batch_id == args.num_eval_samples:
            break
            
        img_id = data["image_id"]
        image_path = data["image_path"]
        image = data["image"]

        raw_image = None
        if args.use_ritual or args.use_diffusion:
            raw_image = Image.open(image_path[0]).convert("RGB")
        if (args.degf_enable_sd_logit_intervention or args.degf_enable_noun_logit_penalty) and raw_image is None:
            raw_image = Image.open(image_path[0]).convert("RGB")
        if args.degf_claim_clip_veto and raw_image is None:
            raw_image = Image.open(image_path[0]).convert("RGB")
        if args.degf_claim_knockoff_veto and raw_image is None:
            raw_image = Image.open(image_path[0]).convert("RGB")
        if float(args.degf_claim_knockoff_budget_cost) > 0 and raw_image is None:
            raw_image = Image.open(image_path[0]).convert("RGB")
        if args.degf_clip_evidence_prompt and raw_image is None:
            raw_image = Image.open(image_path[0]).convert("RGB")
        if args.degf_claim_rescue_clip_evidence and raw_image is None:
            raw_image = Image.open(image_path[0]).convert("RGB")

        qs = args.degf_caption_prompt.strip() or "Please describe this image in detail."

        image_pos = None
        image_neg = None
        
        if args.use_ritual:
            # ==============================================
            #              Image Transforms
            # ==============================================
            raw_image = raw_image if raw_image is not None else Image.open(image_path[0]).convert("RGB")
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
            

            # qs_desc = "Provide a detailed description of the image, covering all visible elements and their interactions, so as to thoroughly answer any potential questions about the image."
            qs_desc = "Please describe this image in detail."
            qu_out = DEFAULT_IMAGE_TOKEN + '\n' + qs_desc # for opera? setting
            # qu_out = DEFAULT_IMAGE_TOKEN + '\n' + qs + " Please answer this question with one word." # for VCD setting
            conv_out.append_message(conv_out.roles[0], qu_out)
            conv_out.append_message(conv_out.roles[1], None)
            prompt_out = conv_out.get_prompt()
            
            input_ids = tokenizer_image_token(prompt_out, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
            stop_str = conv_out.sep if conv_out.sep_style != SeparatorStyle.TWO else conv_out.sep2
            stop_token_ids = tokenizer.encode(stop_str, add_special_tokens=False)
            keywords = [stop_str]
            stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
                
            # ==============================================
            #                ritual method
            # ==============================================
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
                "degf_enable_phrase_rollback": args.degf_enable_phrase_rollback,
                "degf_phrase_rollback_max": args.degf_phrase_rollback_max,
                "degf_phrase_rollback_ban_steps": args.degf_phrase_rollback_ban_steps,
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
                "degf_object_deferral_risk_threshold": args.degf_object_deferral_risk_threshold,
                "degf_object_deferral_topk": args.degf_object_deferral_topk,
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
                "degf_yes_no_object_phrase": "",
                "degf_yes_no_clip_threshold": args.degf_yes_no_clip_threshold,
                "degf_yes_no_clip_scale": args.degf_yes_no_clip_scale,
                "degf_yes_no_margin_tau": args.degf_yes_no_margin_tau,
                "degf_yes_no_margin_temp": args.degf_yes_no_margin_temp,
                "degf_enable_attention_diagnostic": args.degf_enable_attention_diagnostic,
                "degf_attention_diagnostic_path": args.degf_attention_diagnostic_path,
                "degf_attention_sample_id": int(img_id.item()),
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
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_new_tokens=args.max_new_tokens,
                        output_attentions=args.degf_enable_attention_diagnostic,
                        use_cache=True,
                        use_ritual=False,
                        use_vcd=False,
                        use_m3id=False,
                        use_diffusion=False,
                        degf_alpha_pos=args.degf_alpha_pos,
                        degf_alpha_neg=args.degf_alpha_neg,
                        degf_beta=args.degf_beta,
                    )
                    
            input_token_len = input_ids.shape[1]
            n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
            description = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            description = description.strip()
            if description.endswith(stop_str):
                description = description[:-len(stop_str)]
            logger.info(f"[VQA for ritual]")
            logger.info(f"V: {image_path}")
            logger.info(f"Q: {qs_desc}")
            logger.info(f"D: {description}")
            
            # raw_image = Image.open(image_path[0])
            # raw_image.save('raw_image.png')
            raw_image_neg = generate_image_stable_diffusion(pipe, description)
            # raw_image_neg.save('image_neg.png')
            image_neg = image_processor.preprocess(raw_image_neg, return_tensor='pt')['pixel_values'][0]
            image_neg = torch.tensor(image_neg)
            
        self_object_ledger_text = ""
        self_object_ledger_words = set()
        clip_evidence_objects = []
        if (
            (args.degf_clip_evidence_prompt or args.degf_claim_rescue_clip_evidence)
            and degf_clip_bundle is not None
            and raw_image is not None
        ):
            evidence_features = build_clip_claim_features(
                degf_clip_bundle,
                raw_image,
                local=args.degf_clip_evidence_local,
                grid=args.degf_clip_local_grid,
                include_center=args.degf_clip_local_include_center,
            )
            evidence_candidates = sorted(set(CHAIR_OBJECT_CANONICAL_BY_TERM.values()))
            evidence_risks = compute_claim_clip_risks(
                degf_clip_bundle,
                evidence_features,
                evidence_candidates,
                args.degf_clip_prompt_template,
            )
            ranked_evidence = sorted(
                (risk, word)
                for word, risk in evidence_risks.items()
                if risk <= float(args.degf_clip_evidence_threshold)
            )
            max_evidence = max(0, int(args.degf_clip_evidence_max_objects))
            clip_evidence_objects = [word for _, word in ranked_evidence[:max_evidence]]
            logger.info(
                f"[CLIP Evidence Prompt] objects={clip_evidence_objects} "
                f"risks={dict((word, risk) for risk, word in ranked_evidence[:max_evidence])}"
            )
        if args.degf_self_object_ledger:
            ledger_templates = [
                "List all visible concrete objects in this image as comma-separated nouns. "
                "Include people, animals, vehicles, furniture, food, signs, tools, and sports equipment. "
                "Use nouns only.",
                "List only the concrete objects you are confident are actually visible in the image. "
                "Answer as comma-separated nouns only.",
                "Name the directly visible objects in the image. Avoid guesses and scene-prior objects. "
                "Use comma-separated nouns only.",
            ]
            ledger_votes = max(1, int(args.degf_self_object_ledger_votes))
            vote_threshold = max(1, min(ledger_votes, int(args.degf_self_object_ledger_vote_threshold)))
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
                            output_attentions=False,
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
                    coco_only=args.degf_claim_verify_coco_only,
                    max_objects=args.degf_claim_verify_max_objects,
                )
                if not ledger_claims:
                    ledger_claims = sorted(parse_self_object_ledger(ledger_text))
                for word in ledger_claims:
                    ledger_counts[word] = ledger_counts.get(word, 0) + 1
            self_object_ledger_words = {word for word, count in ledger_counts.items() if count >= vote_threshold}
            self_object_ledger_text = ", ".join(sorted(self_object_ledger_words)) if self_object_ledger_words else (ledger_texts[0] if ledger_texts else "")
            logger.info(
                f"[Self Object Ledger] votes={ledger_votes} threshold={vote_threshold} "
                f"words={sorted(self_object_ledger_words)} | raw={ledger_texts}"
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
        caption_qs = qs
        if args.degf_ledger_guided_prompt and self_object_ledger_text.strip():
            caption_qs = (
                "Visible object ledger: "
                + self_object_ledger_text.strip()
                + "\nDescribe this image in detail. Use the ledger as grounded evidence for concrete "
                  "object mentions, and expand with attributes, actions, spatial relations, counts, "
                  "and scene context. Only add a new concrete object if it is clearly visible."
            )
        if clip_evidence_objects:
            caption_qs = (
                "Visual evidence candidates: "
                + ", ".join(clip_evidence_objects)
                + "\nDescribe this image in detail. Prioritize visually supported concrete objects "
                  "from the evidence candidates, including small or background objects when they are "
                  "clearly visible. Do not force a candidate that is not actually visible. Add actions, "
                  "attributes, counts, spatial relations, and scene context."
            )
        qu_out = DEFAULT_IMAGE_TOKEN + '\n' + caption_qs
        conv_out.append_message(conv_out.roles[0], qu_out)
        conv_out.append_message(conv_out.roles[1], None)
        prompt_out = conv_out.get_prompt()

        # ==============================================
        #             Image tensor setting
        # ==============================================
        input_ids = tokenizer_image_token(prompt_out, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        stop_str = conv_out.sep if conv_out.sep_style != SeparatorStyle.TWO else conv_out.sep2
        stop_token_ids = tokenizer.encode(stop_str, add_special_tokens=False)

        # ==============================================
        #                ritual method
        # ==============================================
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
            "degf_enable_phrase_rollback": args.degf_enable_phrase_rollback,
            "degf_phrase_rollback_max": args.degf_phrase_rollback_max,
            "degf_phrase_rollback_ban_steps": args.degf_phrase_rollback_ban_steps,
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
            "degf_object_deferral_delta": args.degf_object_deferral_delta,
            "degf_object_deferral_risk_threshold": args.degf_object_deferral_risk_threshold,
            "degf_object_deferral_topk": args.degf_object_deferral_topk,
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
            "degf_yes_no_object_phrase": "",
            "degf_yes_no_clip_threshold": args.degf_yes_no_clip_threshold,
            "degf_yes_no_clip_scale": args.degf_yes_no_clip_scale,
            "degf_yes_no_margin_tau": args.degf_yes_no_margin_tau,
            "degf_yes_no_margin_temp": args.degf_yes_no_margin_temp,
            "degf_enable_attention_diagnostic": args.degf_enable_attention_diagnostic,
            "degf_attention_diagnostic_path": args.degf_attention_diagnostic_path,
            "degf_attention_sample_id": int(img_id.item()),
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
        generation_t0 = time.perf_counter()
        with torch.inference_mode():
            with torch.no_grad():
                output_ids, risk_list = model.generate(
                    input_ids,
                    images=image.unsqueeze(0).half().cuda(),
                    images_pos=(image_pos.unsqueeze(0).half().cuda() if image_pos is not None else None),
                    images_neg=(image_neg.unsqueeze(0).half().cuda() if image_neg is not None else None),
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_new_tokens=args.max_new_tokens,
                    output_attentions=args.degf_enable_attention_diagnostic,
                    use_cache=True,
                    use_ritual=args.use_ritual,
                    use_vcd=args.use_vcd,
                    use_m3id=args.use_m3id,
                    use_diffusion=args.use_diffusion,
                    degf_alpha_pos=args.degf_alpha_pos,
                    degf_alpha_neg=args.degf_alpha_neg,
                    degf_beta=args.degf_beta,
                )
        generation_time_sec += time.perf_counter() - generation_t0
                
        input_token_len = input_ids.shape[1]
        n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
        if n_diff_input_output > 0:
            print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
        outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
        outputs = outputs.strip()
        if outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)]
        outputs = outputs.strip()

        if args.degf_claim_verify_caption and outputs:
            claim_extract_filter = str(args.degf_claim_objectness_filter or "none").lower()
            if claim_extract_filter in {"prompt", "natural"}:
                extract_t0 = time.perf_counter()
                generated_claim_candidates, claim_extract_text = generate_prompt_filtered_claims(
                    model, tokenizer, image, outputs, args, mode=claim_extract_filter
                )
                generation_time_sec += time.perf_counter() - extract_t0
                fallback_claim_candidates = []
                if not generated_claim_candidates:
                    if claim_extract_filter == "natural":
                        fallback_claim_candidates = []
                    else:
                        fallback_claim_candidates = extract_claim_object_words(
                            outputs,
                            coco_only=args.degf_claim_verify_coco_only,
                            max_objects=args.degf_claim_verify_max_objects,
                        )
                    generated_claim_candidates = fallback_claim_candidates
                logger.info(
                    f"[Claim Extract Prompt] candidates={generated_claim_candidates} "
                    f"fallback={bool(fallback_claim_candidates)} raw={claim_extract_text}"
                )
            else:
                generated_claim_candidates = extract_claim_object_words(
                    outputs,
                    coco_only=args.degf_claim_verify_coco_only,
                    max_objects=args.degf_claim_verify_max_objects,
                )
            claim_candidates = list(generated_claim_candidates)
            rescue_source_claims = []
            if args.degf_claim_rescue_clip_evidence and clip_evidence_objects:
                generated_set = set(generated_claim_candidates)
                for word in clip_evidence_objects:
                    if word not in generated_set and word not in claim_candidates:
                        claim_candidates.append(word)
                        rescue_source_claims.append(word)
            if args.degf_claim_rescue_self_ledger and self_object_ledger_text.strip():
                generated_set = set(generated_claim_candidates)
                ledger_claims = extract_claim_object_words(
                    self_object_ledger_text,
                    coco_only=args.degf_claim_verify_coco_only,
                    max_objects=args.degf_claim_verify_max_objects,
                )
                for word in ledger_claims:
                    if word not in generated_set and word not in claim_candidates:
                        claim_candidates.append(word)
                        rescue_source_claims.append(word)
            claim_verdicts = {}
            claim_verify_text = ""
            if claim_candidates:
                claim_templates = [
                    (
                        "For each object claim, answer whether that object is clearly visible in the image. "
                        "Write one comma-separated verdict for each item using the exact noun, such as "
                        "'dog: yes, bicycle: no'. Do not write the generic word 'object'. Say no when "
                        "the object is only guessed, implied by context, occluded beyond recognition, "
                        "or not directly visible."
                    ),
                    (
                        "For each listed object, answer yes if at least one instance is visible, even if "
                        "it is partially visible. Answer no only if the object cannot be visually confirmed. "
                        "Use comma-separated pairs with the exact nouns, for example 'dog: yes, bicycle: no'. "
                        "Do not write the generic word 'object'."
                    ),
                    (
                        "A careful captioner wants to mention these object nouns. For each noun, decide "
                        "whether the image provides enough visual evidence to support mentioning it. "
                        "Use comma-separated pairs with the exact nouns, for example 'dog: yes, bicycle: no'. "
                        "Do not write the generic word 'object'."
                    ),
                ]
                vote_count = max(1, int(args.degf_claim_verify_votes))
                vote_threshold = max(1, min(vote_count, int(args.degf_claim_verify_vote_threshold)))
                reject_threshold = max(1, min(vote_count, int(args.degf_claim_reject_vote_threshold)))
                yes_counts = {word: 0 for word in claim_candidates}
                no_counts = {word: 0 for word in claim_candidates}
                cf_yes_counts = {word: 0 for word in claim_candidates}
                cf_no_counts = {word: 0 for word in claim_candidates}
                raw_votes = []
                cf_raw_votes = []
                needs_counterfactual_votes = (
                    args.degf_claim_counterfactual_verify
                    or args.degf_claim_rescue_counterfactual_lift
                )
                if str(args.degf_claim_verify_mode).lower() == "pope_probe":
                    probe_diag_rows = []
                    for word in claim_candidates:
                        for vote_idx in range(vote_count):
                            probe_t0 = time.perf_counter()
                            verdict, probe_text, probe_question, probe_diag = run_pope_style_object_probe(
                                model,
                                tokenizer,
                                image,
                                raw_image,
                                word,
                                args,
                                degf_clip_bundle=degf_clip_bundle,
                                owlvit_bundle=owlvit_bundle,
                                self_object_ledger_words=self_object_ledger_words,
                                self_object_ledger_text=self_object_ledger_text,
                                sd_feedback_pipe=sd_feedback_pipe,
                            )
                            generation_time_sec += time.perf_counter() - probe_t0
                            raw_votes.append(f"{word}: {probe_text}")
                            if verdict is True:
                                yes_counts[word] += 1
                            elif verdict is False:
                                no_counts[word] += 1
                            probe_diag_rows.append({
                                "object": word,
                                "vote": vote_idx,
                                "question": probe_question,
                                "answer": probe_text,
                                "verdict": verdict,
                                **probe_diag,
                            })
                            if needs_counterfactual_votes:
                                cf_image = torch.zeros_like(image)
                                cf_probe_t0 = time.perf_counter()
                                cf_verdict, cf_probe_text, _, cf_probe_diag = run_pope_style_object_probe(
                                    model,
                                    tokenizer,
                                    cf_image,
                                    None,
                                    word,
                                    args,
                                    degf_clip_bundle=None,
                                    owlvit_bundle=None,
                                    self_object_ledger_words=set(),
                                    self_object_ledger_text="",
                                    sd_feedback_pipe=None,
                                )
                                generation_time_sec += time.perf_counter() - cf_probe_t0
                                cf_raw_votes.append(f"{word}: {cf_probe_text}")
                                if cf_verdict is True:
                                    cf_yes_counts[word] += 1
                                elif cf_verdict is False:
                                    cf_no_counts[word] += 1
                                probe_diag_rows.append({
                                    "object": word,
                                    "vote": vote_idx,
                                    "counterfactual": True,
                                    "answer": cf_probe_text,
                                    "verdict": cf_verdict,
                                    **cf_probe_diag,
                                })
                    logger.info("[Claim POPE Probe] " + json.dumps(probe_diag_rows, ensure_ascii=False, sort_keys=True))
                else:
                    for vote_idx in range(vote_count):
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
                        claim_context = ""
                        if args.degf_claim_verify_include_draft:
                            claim_context = "\nDraft caption: " + outputs
                        claim_q = (
                            DEFAULT_IMAGE_TOKEN
                            + claim_context
                            + "\nObject claims to verify: "
                            + ", ".join(claim_candidates)
                            + "\n"
                            + claim_templates[vote_idx % len(claim_templates)]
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
                                    output_attentions=False,
                                    use_cache=True,
                                    use_ritual=False,
                                    use_vcd=False,
                                    use_m3id=False,
                                    use_diffusion=False,
                                    degf_alpha_pos=args.degf_alpha_pos,
                                    degf_alpha_neg=args.degf_alpha_neg,
                                    degf_beta=args.degf_beta,
                                )
                        generation_time_sec += time.perf_counter() - claim_t0
                        claim_input_len = claim_input_ids.shape[1]
                        vote_text = tokenizer.batch_decode(
                            claim_output_ids[:, claim_input_len:], skip_special_tokens=True
                        )[0].strip()
                        if vote_text.endswith(claim_stop):
                            vote_text = vote_text[:-len(claim_stop)].strip()
                        raw_votes.append(vote_text)
                        vote_verdicts = parse_claim_verification(vote_text, claim_candidates)
                        for word, verdict in vote_verdicts.items():
                            if verdict is True:
                                yes_counts[word] += 1
                            elif verdict is False:
                                no_counts[word] += 1
                        if needs_counterfactual_votes:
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
                                        output_attentions=False,
                                        use_cache=True,
                                        use_ritual=False,
                                        use_vcd=False,
                                        use_m3id=False,
                                        use_diffusion=False,
                                        degf_alpha_pos=args.degf_alpha_pos,
                                        degf_alpha_neg=args.degf_alpha_neg,
                                        degf_beta=args.degf_beta,
                                    )
                            generation_time_sec += time.perf_counter() - cf_claim_t0
                            cf_vote_text = tokenizer.batch_decode(
                                cf_claim_output_ids[:, claim_input_len:], skip_special_tokens=True
                            )[0].strip()
                            if cf_vote_text.endswith(claim_stop):
                                cf_vote_text = cf_vote_text[:-len(claim_stop)].strip()
                            cf_raw_votes.append(cf_vote_text)
                            cf_vote_verdicts = parse_claim_verification(cf_vote_text, claim_candidates)
                            for word, verdict in cf_vote_verdicts.items():
                                if verdict is True:
                                    cf_yes_counts[word] += 1
                                elif verdict is False:
                                    cf_no_counts[word] += 1
                claim_verify_text = " | ".join(raw_votes)
                claim_offsets = {}
                uses_late_claim_rule = (
                    args.degf_claim_seq_budget
                    or
                    args.degf_claim_reject_late_unverified
                    or (
                        args.degf_claim_knockoff_veto
                        and str(args.degf_claim_knockoff_apply_to).lower() in {"late", "late_or_missing"}
                    )
                    or int(args.degf_claim_late_verify_vote_threshold) > 0
                    or float(args.degf_claim_clip_veto_late_threshold) >= 0
                    or (
                        int(args.degf_claim_clip_veto_object_order_start) > 0
                        and float(args.degf_claim_clip_veto_object_order_threshold) >= 0
                    )
                    or (
                        args.degf_claim_clip_veto
                        and str(args.degf_claim_clip_veto_mode).lower() in {"late", "late_or_nonunanimous"}
                    )
                    or (
                        args.degf_claim_detector_veto
                        and str(args.degf_claim_detector_veto_apply_to).lower() in {"late", "late_or_missing"}
                    )
                )
                late_start = max(0, int(args.degf_claim_late_unverified_start))
                late_vote_threshold = int(args.degf_claim_late_verify_vote_threshold)
                if uses_late_claim_rule:
                    claim_offsets = claim_word_offsets(outputs, claim_candidates)
                for word in claim_candidates:
                    word_vote_threshold = vote_threshold
                    if (
                        late_vote_threshold > 0
                        and claim_offsets.get(word, 0) >= late_start
                    ):
                        word_vote_threshold = max(
                            vote_threshold,
                            min(vote_count, late_vote_threshold),
                        )
                    if yes_counts[word] >= word_vote_threshold:
                        claim_verdicts[word] = True
                    elif no_counts[word] >= reject_threshold:
                        claim_verdicts[word] = False
                late_unverified_claims = []
                if args.degf_claim_reject_late_unverified:
                    for word in claim_candidates:
                        if claim_verdicts.get(word) is not None:
                            continue
                        if claim_offsets.get(word, 0) >= late_start:
                            claim_verdicts[word] = False
                            late_unverified_claims.append(word)
                cf_reject_claims = []
                if args.degf_claim_counterfactual_verify and args.degf_claim_counterfactual_reject:
                    min_lift = int(args.degf_claim_counterfactual_min_yes_lift)
                    cf_apply_to = str(args.degf_claim_counterfactual_apply_to).lower()
                    for word in claim_candidates:
                        is_ledger_missing_for_cf = bool(self_object_ledger_words) and word not in self_object_ledger_words
                        if cf_apply_to == "ledger_missing" and not is_ledger_missing_for_cf:
                            continue
                        yes_lift = int(yes_counts.get(word, 0)) - int(cf_yes_counts.get(word, 0))
                        if yes_counts.get(word, 0) > 0 and yes_lift < min_lift:
                            claim_verdicts[word] = False
                            cf_reject_claims.append(word)
                claim_detector_scores = {}
                if owlvit_bundle is not None and claim_candidates:
                    for word in claim_candidates:
                        if args.degf_claim_detector_skip_person and word == "person":
                            continue
                        score = score_owlvit_object(owlvit_bundle, raw_image, word)
                        if score is not None:
                            claim_detector_scores[word] = float(score)
                clip_veto_claims = []
                claim_clip_risks = {}
                seq_clip_budget_cost = max(0.0, float(args.degf_claim_seq_budget_clip_cost))
                needs_claim_clip_risk = args.degf_claim_clip_veto or seq_clip_budget_cost > 0
                if needs_claim_clip_risk and degf_clip_bundle is not None and claim_candidates:
                    claim_clip_features = build_clip_claim_features(
                        degf_clip_bundle,
                        raw_image,
                        local=args.degf_claim_clip_veto_local,
                        grid=args.degf_clip_local_grid,
                        include_center=args.degf_clip_local_include_center,
                    )
                    claim_clip_risks = compute_claim_clip_risks(
                        degf_clip_bundle,
                        claim_clip_features,
                        claim_candidates,
                        args.degf_clip_prompt_template,
                    )
                    clip_mode = str(args.degf_claim_clip_veto_mode).lower()
                    clip_threshold = float(args.degf_claim_clip_veto_threshold)
                    late_clip_threshold = float(args.degf_claim_clip_veto_late_threshold)
                    order_clip_threshold = float(args.degf_claim_clip_veto_object_order_threshold)
                    order_clip_start = max(0, int(args.degf_claim_clip_veto_object_order_start))
                    nonunanimous_clip_threshold = float(args.degf_claim_clip_veto_nonunanimous_threshold)
                    yes_count_clip_thresholds = args.degf_claim_clip_veto_yes_count_threshold_map
                    ledger_missing_clip_threshold = float(args.degf_claim_clip_veto_ledger_missing_threshold)
                    ledger_supported_clip_threshold = float(args.degf_claim_clip_veto_ledger_supported_threshold)
                    ledger_supported_min_yes_count = int(args.degf_claim_clip_veto_ledger_supported_min_yes_count)
                    ordered_claims = [
                        word for word, _ in sorted(
                            claim_offsets.items(), key=lambda item: (int(item[1]), item[0])
                        )
                    ]
                    claim_object_orders = {
                        word: idx + 1 for idx, word in enumerate(ordered_claims)
                    }
                    for word in claim_candidates:
                        if not args.degf_claim_clip_veto:
                            continue
                        if args.degf_claim_clip_veto_skip_person and word == "person":
                            continue
                        risk = claim_clip_risks.get(word)
                        is_late = claim_offsets.get(word, 0) >= late_start
                        object_order = int(claim_object_orders.get(word, 0))
                        is_nonunanimous = yes_counts[word] < vote_count
                        yes_count = int(yes_counts.get(word, 0))
                        is_ledger_missing = bool(self_object_ledger_words) and word not in self_object_ledger_words
                        is_ledger_supported = bool(self_object_ledger_words) and word in self_object_ledger_words
                        word_clip_threshold = (
                            late_clip_threshold
                            if late_clip_threshold >= 0 and is_late
                            else clip_threshold
                        )
                        if nonunanimous_clip_threshold >= 0 and is_nonunanimous:
                            word_clip_threshold = min(word_clip_threshold, nonunanimous_clip_threshold)
                        if yes_count in yes_count_clip_thresholds:
                            word_clip_threshold = float(yes_count_clip_thresholds[yes_count])
                        if ledger_missing_clip_threshold >= 0 and is_ledger_missing:
                            word_clip_threshold = min(word_clip_threshold, ledger_missing_clip_threshold)
                        if (
                            ledger_supported_clip_threshold >= 0
                            and is_ledger_supported
                            and (
                                ledger_supported_min_yes_count < 0
                                or yes_count >= ledger_supported_min_yes_count
                            )
                        ):
                            word_clip_threshold = max(word_clip_threshold, ledger_supported_clip_threshold)
                        if (
                            order_clip_threshold >= 0
                            and order_clip_start > 0
                            and object_order >= order_clip_start
                        ):
                            word_clip_threshold = min(word_clip_threshold, order_clip_threshold)
                        if risk is None or risk < word_clip_threshold:
                            continue
                        applies = (
                            clip_mode == "all"
                            or (clip_mode == "late" and is_late)
                            or (clip_mode == "nonunanimous" and is_nonunanimous)
                            or (clip_mode == "late_or_nonunanimous" and (is_late or is_nonunanimous))
                        )
                        if applies:
                            claim_verdicts[word] = False
                            clip_veto_claims.append(word)
                detector_veto_claims = []
                if args.degf_claim_detector_veto and claim_detector_scores:
                    detector_veto_threshold = float(args.degf_claim_detector_veto_threshold)
                    if detector_veto_threshold < 0:
                        detector_veto_threshold = float(args.degf_owlvit_score_threshold)
                    detector_veto_mode = str(args.degf_claim_detector_veto_apply_to).lower()
                    for word in claim_candidates:
                        if args.degf_claim_detector_skip_person and word == "person":
                            continue
                        score = claim_detector_scores.get(word)
                        if score is None or float(score) >= detector_veto_threshold:
                            continue
                        is_late = claim_offsets.get(word, 0) >= late_start
                        is_nonunanimous = yes_counts[word] < vote_count
                        is_ledger_missing = bool(self_object_ledger_words) and word not in self_object_ledger_words
                        applies = (
                            detector_veto_mode == "all"
                            or (detector_veto_mode == "ledger_missing" and is_ledger_missing)
                            or (detector_veto_mode == "nonunanimous" and is_nonunanimous)
                            or (detector_veto_mode == "late" and is_late)
                            or (detector_veto_mode == "late_or_missing" and (is_late or is_ledger_missing))
                        )
                        if applies:
                            claim_verdicts[word] = False
                            detector_veto_claims.append(word)
                knockoff_veto_claims = []
                claim_knockoff_margins = {}
                knockoff_budget_cost = max(0.0, float(args.degf_claim_knockoff_budget_cost))
                knockoff_enabled = args.degf_claim_knockoff_veto or knockoff_budget_cost > 0
                if knockoff_enabled and degf_clip_bundle is not None and claim_candidates:
                    if not claim_offsets and str(args.degf_claim_knockoff_apply_to).lower() in {"late", "late_or_missing"}:
                        claim_offsets = claim_word_offsets(outputs, claim_candidates)
                    knockoff_clip_features = build_clip_claim_features(
                        degf_clip_bundle,
                        raw_image,
                        local=args.degf_claim_clip_veto_local,
                        grid=args.degf_clip_local_grid,
                        include_center=args.degf_clip_local_include_center,
                    )
                    claim_knockoff_margins = compute_claim_knockoff_margins(
                        degf_clip_bundle,
                        knockoff_clip_features,
                        claim_candidates,
                        args.degf_clip_prompt_template,
                        max_knockoffs=args.degf_claim_knockoff_max,
                    )
                    knockoff_mode = str(args.degf_claim_knockoff_apply_to).lower()
                    knockoff_margin = float(args.degf_claim_knockoff_margin)
                    knockoff_min_risk = float(args.degf_claim_knockoff_min_risk)
                    for word in claim_candidates:
                        if not args.degf_claim_knockoff_veto:
                            continue
                        if args.degf_claim_knockoff_skip_person and word == "person":
                            continue
                        margin_info = claim_knockoff_margins.get(canonicalize_chair_object(word))
                        if not margin_info:
                            continue
                        claim_risk = float(margin_info["claim_risk"])
                        if claim_risk < knockoff_min_risk:
                            continue
                        is_late = claim_offsets.get(word, 0) >= late_start
                        is_nonunanimous = yes_counts[word] < vote_count
                        is_ledger_missing = bool(self_object_ledger_words) and word not in self_object_ledger_words
                        applies = (
                            knockoff_mode == "all"
                            or (knockoff_mode == "ledger_missing" and is_ledger_missing)
                            or (knockoff_mode == "nonunanimous" and is_nonunanimous)
                            or (knockoff_mode == "late" and is_late)
                            or (knockoff_mode == "late_or_missing" and (is_late or is_ledger_missing))
                        )
                        if applies and float(margin_info["margin"]) < knockoff_margin:
                            claim_verdicts[word] = False
                            knockoff_veto_claims.append(word)
                seq_budget_reject_claims = []
                seq_budget_trace = {}
                if args.degf_claim_seq_budget and claim_candidates:
                    if not claim_offsets:
                        claim_offsets = claim_word_offsets(outputs, claim_candidates)
                    ordered_claims = sorted(
                        enumerate(claim_candidates),
                        key=lambda item: (
                            claim_offsets.get(item[1], 10**9),
                            item[0],
                        ),
                    )
                    seq_budget_alpha = max(0.0, float(args.degf_claim_seq_budget_alpha))
                    seq_budget_spent = 0.0
                    seq_decision_start_rank = max(0, int(args.degf_claim_seq_budget_decision_start_rank))
                    seq_start_after = max(0, int(args.degf_claim_seq_budget_start_after))
                    seq_missing_cost = max(0.0, float(args.degf_claim_seq_budget_missing_cost))
                    seq_ledger_cost = max(0.0, float(args.degf_claim_seq_budget_ledger_cost))
                    seq_vote_gap_cost = max(0.0, float(args.degf_claim_seq_budget_vote_gap_cost))
                    seq_lift_gap_cost = max(0.0, float(args.degf_claim_seq_budget_lift_gap_cost))
                    seq_late_cost = max(0.0, float(args.degf_claim_seq_budget_late_cost))
                    seq_clip_cost = max(0.0, float(args.degf_claim_seq_budget_clip_cost))
                    seq_clip_threshold = float(args.degf_claim_seq_budget_clip_threshold)
                    seq_reward = max(0.0, float(args.degf_claim_seq_budget_reward))
                    seq_min_lift = int(args.degf_claim_seq_budget_min_lift)
                    knockoff_budget_margin = float(args.degf_claim_knockoff_budget_margin)
                    knockoff_mode = str(args.degf_claim_knockoff_apply_to).lower()
                    if seq_min_lift < 0:
                        seq_min_lift = int(args.degf_claim_counterfactual_min_yes_lift)
                    for claim_rank, (_, word) in enumerate(ordered_claims):
                        if claim_verdicts.get(word) is not True:
                            continue
                        is_ledger_supported = bool(self_object_ledger_words) and word in self_object_ledger_words
                        is_ledger_missing = bool(self_object_ledger_words) and word not in self_object_ledger_words
                        yes_count = int(yes_counts.get(word, 0))
                        is_nonunanimous = yes_count < vote_count
                        yes_lift = yes_count - int(cf_yes_counts.get(word, 0))
                        if claim_rank < seq_decision_start_rank:
                            clip_risk = claim_clip_risks.get(word)
                            seq_budget_trace[word] = {
                                "rank": claim_rank,
                                "ledger": is_ledger_supported,
                                "yes": yes_count,
                                "cf_yes": int(cf_yes_counts.get(word, 0)),
                                "lift": yes_lift,
                                "knockoff_margin": None,
                                "clip_risk": round(float(clip_risk), 4) if clip_risk is not None else None,
                                "cost": 0.0,
                                "spent_before": round(seq_budget_spent, 4),
                                "spent_after": round(seq_budget_spent, 4),
                                "accepted": True,
                                "decision_exempt": True,
                            }
                            continue
                        claim_cost = seq_ledger_cost if is_ledger_supported else seq_missing_cost
                        claim_cost += max(0, vote_count - yes_count) * seq_vote_gap_cost
                        if args.degf_claim_counterfactual_verify:
                            claim_cost += max(0, seq_min_lift - yes_lift) * seq_lift_gap_cost
                        clip_risk = claim_clip_risks.get(word)
                        if seq_clip_cost > 0 and clip_risk is not None:
                            claim_cost += max(0.0, float(clip_risk) - seq_clip_threshold) * seq_clip_cost
                        knockoff_info = claim_knockoff_margins.get(canonicalize_chair_object(word), {})
                        if knockoff_budget_cost > 0 and isinstance(knockoff_info, dict):
                            is_late_for_knockoff = claim_offsets.get(word, 0) >= late_start
                            knockoff_applies = (
                                knockoff_mode == "all"
                                or (knockoff_mode == "ledger_missing" and is_ledger_missing)
                                or (knockoff_mode == "nonunanimous" and is_nonunanimous)
                                or (knockoff_mode == "late" and is_late_for_knockoff)
                                or (knockoff_mode == "late_or_missing" and (is_late_for_knockoff or is_ledger_missing))
                            )
                            if knockoff_applies:
                                knockoff_margin_value = float(knockoff_info.get("margin", 0.0))
                                claim_cost += max(0.0, knockoff_budget_margin - knockoff_margin_value) * knockoff_budget_cost
                        if claim_rank >= seq_start_after:
                            claim_cost += (claim_rank - seq_start_after + 1) * seq_late_cost
                        projected_spent = seq_budget_spent + claim_cost
                        accepted = projected_spent <= seq_budget_alpha
                        seq_budget_trace[word] = {
                            "rank": claim_rank,
                            "ledger": is_ledger_supported,
                            "yes": yes_count,
                            "cf_yes": int(cf_yes_counts.get(word, 0)),
                            "lift": yes_lift,
                            "knockoff_margin": (
                                knockoff_info.get("margin")
                                if isinstance(knockoff_info, dict) and "margin" in knockoff_info
                                else None
                            ),
                            "clip_risk": round(float(clip_risk), 4) if clip_risk is not None else None,
                            "cost": round(claim_cost, 4),
                            "spent_before": round(seq_budget_spent, 4),
                            "spent_after": round(min(projected_spent, seq_budget_alpha), 4),
                            "accepted": accepted,
                        }
                        if accepted:
                            seq_budget_spent = projected_spent
                            if is_ledger_supported and yes_count >= vote_count:
                                seq_budget_spent = max(0.0, seq_budget_spent - seq_reward)
                        else:
                            claim_verdicts[word] = False
                            seq_budget_reject_claims.append(word)
                verified_claims = [word for word in claim_candidates if claim_verdicts.get(word) is True]
                rescue_verified_claims = []
                lowrisk_ledger_rescue_claims = []
                cf_lift_rescue_claims = []
                detector_rescue_claims = []
                rescue_enabled = (
                    args.degf_claim_rescue_clip_evidence
                    or args.degf_claim_rescue_self_ledger
                    or args.degf_claim_rescue_counterfactual_lift
                    or args.degf_claim_detector_rescue
                )
                if rescue_enabled and rescue_source_claims:
                    rescue_threshold = max(1, min(vote_count, int(args.degf_claim_rescue_vote_threshold)))
                    rescue_limit = max(0, int(args.degf_claim_rescue_max_objects))
                    lowrisk_threshold = float(args.degf_claim_rescue_ledger_lowrisk_threshold)
                    cf_rescue_min_lift = int(args.degf_claim_rescue_counterfactual_min_lift)
                    cf_rescue_apply_to = str(args.degf_claim_rescue_counterfactual_apply_to).lower()
                    detector_rescue_threshold = float(args.degf_claim_detector_rescue_threshold)
                    if detector_rescue_threshold < 0:
                        detector_rescue_threshold = float(args.degf_owlvit_score_threshold)
                    detector_rescue_apply_to = str(args.degf_claim_detector_rescue_apply_to).lower()
                    for word in rescue_source_claims:
                        if len(rescue_verified_claims) >= rescue_limit:
                            break
                        is_ledger_supported_for_rescue = bool(self_object_ledger_words) and word in self_object_ledger_words
                        is_ledger_missing_for_rescue = bool(self_object_ledger_words) and word not in self_object_ledger_words
                        seq_finality_start_rank = max(0, int(args.degf_claim_rescue_skip_seq_rejected_start_rank))
                        seq_reject_rank = int(seq_budget_trace.get(word, {}).get("rank", 10**9))
                        seq_finality_apply_to = str(args.degf_claim_rescue_skip_seq_rejected_apply_to).lower()
                        seq_finality_applies = (
                            seq_finality_apply_to == "all"
                            or (seq_finality_apply_to == "ledger_missing" and is_ledger_missing_for_rescue)
                            or (seq_finality_apply_to == "ledger_supported" and is_ledger_supported_for_rescue)
                        )
                        if (
                            args.degf_claim_rescue_skip_seq_rejected
                            and word in seq_budget_reject_claims
                            and seq_reject_rank >= seq_finality_start_rank
                            and seq_finality_applies
                        ):
                            continue
                        vote_rescue = claim_verdicts.get(word) is True and yes_counts[word] >= rescue_threshold
                        lowrisk_ledger_rescue = False
                        if (
                            args.degf_claim_rescue_ledger_lowrisk
                            and is_ledger_supported_for_rescue
                            and word not in clip_veto_claims
                        ):
                            risk = claim_clip_risks.get(word)
                            lowrisk_ledger_rescue = risk is not None and float(risk) < lowrisk_threshold
                        cf_lift_rescue = False
                        if (
                            args.degf_claim_rescue_counterfactual_lift
                            and word not in clip_veto_claims
                            and (
                                cf_rescue_apply_to == "all"
                                or (cf_rescue_apply_to == "ledger_supported" and is_ledger_supported_for_rescue)
                                or (cf_rescue_apply_to == "ledger_missing" and is_ledger_missing_for_rescue)
                            )
                        ):
                            yes_lift = int(yes_counts.get(word, 0)) - int(cf_yes_counts.get(word, 0))
                            cf_lift_rescue = yes_lift >= cf_rescue_min_lift
                        detector_rescue = False
                        if args.degf_claim_detector_rescue and word not in clip_veto_claims:
                            score = claim_detector_scores.get(word)
                            detector_applies = (
                                detector_rescue_apply_to == "all"
                                or detector_rescue_apply_to == "rescue_source"
                                or (detector_rescue_apply_to == "ledger_supported" and is_ledger_supported_for_rescue)
                                or (detector_rescue_apply_to == "ledger_missing" and is_ledger_missing_for_rescue)
                            )
                            detector_rescue = (
                                detector_applies
                                and score is not None
                                and float(score) >= detector_rescue_threshold
                            )
                        if vote_rescue or lowrisk_ledger_rescue or cf_lift_rescue or detector_rescue:
                            rescue_verified_claims.append(word)
                            if lowrisk_ledger_rescue and not vote_rescue:
                                lowrisk_ledger_rescue_claims.append(word)
                            if cf_lift_rescue and not vote_rescue and not lowrisk_ledger_rescue:
                                cf_lift_rescue_claims.append(word)
                            if detector_rescue and not vote_rescue and not lowrisk_ledger_rescue and not cf_lift_rescue:
                                detector_rescue_claims.append(word)
                if args.degf_claim_reject_unverified:
                    rejected_claims = [word for word in claim_candidates if claim_verdicts.get(word) is not True]
                else:
                    rejected_claims = [word for word in claim_candidates if claim_verdicts.get(word) is False]
                logger.info(
                    f"[Claim Verify] candidates={claim_candidates} verdicts={claim_verdicts} "
                    f"yes={yes_counts} no={no_counts} offsets={claim_offsets} "
                    f"cf_yes={cf_yes_counts} cf_no={cf_no_counts} cf_reject={cf_reject_claims} "
                    f"late_unverified={late_unverified_claims} clip_risks={claim_clip_risks} "
                    f"clip_veto={clip_veto_claims} detector_scores={claim_detector_scores} "
                    f"detector_veto={detector_veto_claims} knockoff={claim_knockoff_margins} "
                    f"knockoff_veto={knockoff_veto_claims} seq_budget={seq_budget_trace} "
                    f"seq_reject={seq_budget_reject_claims} "
                    f"rescue={rescue_verified_claims if rescue_enabled else []} "
                    f"lowrisk_ledger_rescue={lowrisk_ledger_rescue_claims if args.degf_claim_rescue_ledger_lowrisk else []} "
                    f"cf_lift_rescue={cf_lift_rescue_claims if args.degf_claim_rescue_counterfactual_lift else []} "
                    f"detector_rescue={detector_rescue_claims if args.degf_claim_detector_rescue else []} "
                    f"raw={claim_verify_text} cf_raw={' | '.join(cf_raw_votes)}"
                )

                should_rewrite_claims = (
                    args.degf_claim_rewrite_caption
                    and claim_verdicts
                    and (rejected_claims or not args.degf_claim_rewrite_only_when_rejected)
                )
                claim_rewrite_applied = False
                if should_rewrite_claims:
                    conv_claim_rewrite = Conversation(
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
                    verified_text = ", ".join(verified_claims) if verified_claims else "none"
                    rejected_text = ", ".join(expand_claim_terms(rejected_claims)) if rejected_claims else "none"
                    if args.degf_claim_rewrite_strict_verified_only:
                        claim_rewrite_rule = (
                            "Concrete object nouns are allowed only if they appear in the verified list. "
                            "The rejected or unverified list is forbidden: delete those words, their direct "
                            "synonyms, and clauses that depend on them. Preserve supported actions, "
                            "attributes, counts, spatial relations, and scene context from the draft when "
                            "they do not require a forbidden object."
                        )
                    else:
                        claim_rewrite_rule = (
                            "Use the verified list as high-confidence visual evidence. Remove only the "
                            "rejected or forbidden object claims, their direct synonyms, and clauses that "
                            "depend on them. Draft object claims that are not in the forbidden list may "
                            "remain if they are central and visually plausible. Preserve actions, "
                            "attributes, counts, spatial relations, and scene context from the draft."
                        )
                    claim_rewrite_q = (
                        DEFAULT_IMAGE_TOKEN
                        + "\nDraft caption: "
                        + outputs
                        + "\nVerified visible object claims: "
                        + verified_text
                        + "\nRejected or unverified object claims: "
                        + rejected_text
                        + "\nWrite only the final caption. "
                        + claim_rewrite_rule
                        + " Do not introduce new concrete object nouns. Keep the caption detailed but "
                          "grounded, and end with a complete sentence."
                    )
                    if args.degf_claim_rewrite_preserve_length:
                        claim_rewrite_q += (
                            " Do not compress the draft into a brief summary; preserve its visual detail "
                            "density and number of supported clauses whenever possible."
                        )
                    conv_claim_rewrite.append_message(conv_claim_rewrite.roles[0], claim_rewrite_q)
                    conv_claim_rewrite.append_message(conv_claim_rewrite.roles[1], None)
                    claim_rewrite_prompt = conv_claim_rewrite.get_prompt()
                    claim_rewrite_input_ids = tokenizer_image_token(
                        claim_rewrite_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
                    ).unsqueeze(0).cuda()
                    claim_rewrite_stop = (
                        conv_claim_rewrite.sep
                        if conv_claim_rewrite.sep_style != SeparatorStyle.TWO
                        else conv_claim_rewrite.sep2
                    )
                    model._degf_runtime_context = {}
                    claim_rewrite_t0 = time.perf_counter()
                    with torch.inference_mode():
                        with torch.no_grad():
                            claim_rewrite_output_ids, _ = model.generate(
                                claim_rewrite_input_ids,
                                images=image.unsqueeze(0).half().cuda(),
                                images_pos=None,
                                images_neg=None,
                                do_sample=False,
                                temperature=args.temperature,
                                top_p=args.top_p,
                                top_k=args.top_k,
                                max_new_tokens=args.degf_claim_rewrite_max_tokens,
                                output_attentions=False,
                                use_cache=True,
                                use_ritual=False,
                                use_vcd=False,
                                use_m3id=False,
                                use_diffusion=False,
                                degf_alpha_pos=args.degf_alpha_pos,
                                degf_alpha_neg=args.degf_alpha_neg,
                                degf_beta=args.degf_beta,
                            )
                    generation_time_sec += time.perf_counter() - claim_rewrite_t0
                    claim_rewrite_input_len = claim_rewrite_input_ids.shape[1]
                    claim_rewritten = tokenizer.batch_decode(
                        claim_rewrite_output_ids[:, claim_rewrite_input_len:], skip_special_tokens=True
                    )[0].strip()
                    if claim_rewritten.endswith(claim_rewrite_stop):
                        claim_rewritten = claim_rewritten[:-len(claim_rewrite_stop)].strip()
                    if claim_rewritten:
                        if args.degf_claim_enforce_forbidden and rejected_claims:
                            enforced = enforce_forbidden_claims(
                                claim_rewritten,
                                rejected_claims,
                                verified_claims,
                                mode=args.degf_claim_enforce_mode,
                            )
                            if enforced != claim_rewritten:
                                logger.info(f"[Claim Rewrite Enforced] {enforced}")
                                claim_rewritten = enforced
                        logger.info(f"[Claim Rewrite Draft] {outputs}")
                        logger.info(f"[Claim Rewrite Final] {claim_rewritten}")
                        outputs = claim_rewritten
                        claim_rewrite_applied = True
                if (
                    not claim_rewrite_applied
                    and args.degf_claim_enforce_forbidden
                    and rejected_claims
                ):
                    enforced = enforce_forbidden_claims(
                        outputs,
                        rejected_claims,
                        verified_claims,
                        mode=args.degf_claim_enforce_mode,
                    )
                    if enforced != outputs:
                        logger.info(f"[Claim Direct Enforced] {enforced}")
                        outputs = enforced
                if rescue_enabled and rescue_verified_claims:
                    rescued = append_rescue_claims(outputs, rescue_verified_claims)
                    if rescued != outputs:
                        logger.info(f"[Claim Rescue] {rescued}")
                        outputs = rescued

        if args.degf_ledger_rewrite_caption and self_object_ledger_text.strip() and outputs:
            conv_rewrite = Conversation(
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
            rewrite_q = (
                DEFAULT_IMAGE_TOKEN
                + "\nVisible object ledger: "
                + self_object_ledger_text.strip()
                + "\nDraft caption: "
                + outputs
                + "\nWrite only the revised final caption. Mention concrete objects only when they "
                  "are supported by the visible object ledger. Preserve supported actions, attributes, "
                  "spatial relations, and scene context. Remove or generalize details that depend on "
                  "unlisted concrete objects. Do not speculate, do not use words such as possibly or "
                  "maybe, and do not add new concrete objects. End with a complete sentence."
            )
            conv_rewrite.append_message(conv_rewrite.roles[0], rewrite_q)
            conv_rewrite.append_message(conv_rewrite.roles[1], None)
            rewrite_prompt = conv_rewrite.get_prompt()
            rewrite_input_ids = tokenizer_image_token(
                rewrite_prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
            ).unsqueeze(0).cuda()
            rewrite_stop = conv_rewrite.sep if conv_rewrite.sep_style != SeparatorStyle.TWO else conv_rewrite.sep2
            model._degf_runtime_context = {}
            rewrite_t0 = time.perf_counter()
            with torch.inference_mode():
                with torch.no_grad():
                    rewrite_output_ids, _ = model.generate(
                        rewrite_input_ids,
                        images=image.unsqueeze(0).half().cuda(),
                        images_pos=None,
                        images_neg=None,
                        do_sample=False,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_new_tokens=args.degf_ledger_rewrite_max_tokens,
                        output_attentions=False,
                        use_cache=True,
                        use_ritual=False,
                        use_vcd=False,
                        use_m3id=False,
                        use_diffusion=False,
                        degf_alpha_pos=args.degf_alpha_pos,
                        degf_alpha_neg=args.degf_alpha_neg,
                        degf_beta=args.degf_beta,
                    )
            generation_time_sec += time.perf_counter() - rewrite_t0
            rewrite_input_len = rewrite_input_ids.shape[1]
            rewritten = tokenizer.batch_decode(
                rewrite_output_ids[:, rewrite_input_len:], skip_special_tokens=True
            )[0].strip()
            if rewritten.endswith(rewrite_stop):
                rewritten = rewritten[:-len(rewrite_stop)].strip()
            if rewritten:
                logger.info(f"[Ledger Rewrite Draft] {outputs}")
                logger.info(f"[Ledger Rewrite Final] {rewritten}")
                outputs = rewritten

        if args.degf_claim_consolidate_repeated and outputs:
            consolidated = consolidate_repeated_object_claims(outputs)
            if consolidated != outputs:
                logger.info(f"[Claim Consolidate Repeated] {consolidated}")
                outputs = consolidated

        logger.info(f"[VQA for ritual]")
        logger.info(f"V: {image_path}")
        logger.info(f"Q: {caption_qs}")
        logger.info(f"A: {outputs}")
        # if args.use_diffusion:
        #     output_list = [tokenizer.decode([token]) for token in output_ids[:, input_token_len:].tolist()[0]]
        #     printout = ""
        #     for token, risk in zip(output_list, risk_list):
        #         printout += f"{token}({risk}) "
        #     logger.info(printout)
        logger.info(f"="*50)

        img_save = {}
        img_save["image_id"] = img_id.item()
        img_save["caption"] = outputs

        # dump metric file
        with open(os.path.join(args.out_path, f"exp_{experiment_index:03d}.jsonl"), "a") as f:
            json.dump(img_save, f)
            f.write('\n')

        sample_total_sec = time.perf_counter() - sample_t0
        other_time_sec = max(sample_total_sec - generation_time_sec, 0.0)
        timing_count += 1
        timing_total_sec_sum += sample_total_sec
        timing_generation_sec_sum += generation_time_sec
        timing_other_sec_sum += other_time_sec
        done = batch_id + 1
        remain_samples = max(effective_total - done, 0)
        avg_total_time_sec = timing_total_sec_sum / max(timing_count, 1)
        eta_seconds = int(remain_samples * avg_total_time_sec)
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        logger.info(
            f"[Timing] sample={batch_id + 1}, image_id={img_id.item()}, "
            f"total={sample_total_sec:.3f}s, generation={generation_time_sec:.3f}s, other={other_time_sec:.3f}s, "
            f"remain={remain_samples}, ETA {eta_h:02d}:{eta_m:02d}:{eta_s:02d}"
        )
        if dist.get_rank() == 0 and timing_csv_path is not None:
            with open(timing_csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    batch_id + 1,
                    img_id.item(),
                    f"{sample_total_sec:.6f}",
                    f"{generation_time_sec:.6f}",
                    f"{other_time_sec:.6f}",
                    remain_samples,
                    eta_seconds,
                    outputs,
                ])

        progress_bar.update(1)
        now = time.time()
        if (batch_id + 1) == effective_total or (now - last_progress_log_time) >= 30:
            done = batch_id + 1
            elapsed = now - start_time
            avg_time = elapsed / max(done, 1)
            remain = max(effective_total - done, 0)
            eta_seconds = int(remain * avg_time)
            eta_h, rem = divmod(eta_seconds, 3600)
            eta_m, eta_s = divmod(rem, 60)
            logger.info(
                f"[Progress] {done}/{effective_total} ({done / effective_total * 100:.1f}%) | "
                f"elapsed {elapsed:.1f}s | avg {avg_time:.2f}s/it | ETA {eta_h:02d}:{eta_m:02d}:{eta_s:02d}"
            )
            last_progress_log_time = now

    progress_bar.close()

    if timing_count > 0:
        avg_total_sec = timing_total_sec_sum / timing_count
        avg_generation_sec = timing_generation_sec_sum / timing_count
        avg_other_sec = timing_other_sec_sum / timing_count
        logger.info(
            f"[TimingAvg] samples={timing_count}, total={avg_total_sec:.3f}s, "
            f"generation={avg_generation_sec:.3f}s, other={avg_other_sec:.3f}s"
        )
        if dist.get_rank() == 0 and timing_csv_path is not None:
            with open(timing_csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "AVG",
                    "",
                    f"{avg_total_sec:.6f}",
                    f"{avg_generation_sec:.6f}",
                    f"{avg_other_sec:.6f}",
                    "",
                    "",
                    "",
                ])

    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    if dist.get_rank() == 0 and args.auto_eval_chair:
        auto_run_chair_eval(args, experiment_index, logger)
    
    logger.info(vars(args))

    if args.use_ritual:
        logger.info(f"RITUAL Transformation: {pos_aug_counter}")

if __name__ == "__main__":
    main()
