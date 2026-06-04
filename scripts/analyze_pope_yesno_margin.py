#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval_bench"))

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import Conversation, SeparatorStyle
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

from degf_utils.clip_text_risk import (
    load_clip_risk_bundle,
    prepare_clip_image_feature,
    score_text_grounding_risk,
)
from eval_bench.pope_loader import POPEDataSet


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


def token_ids_for_forms(tokenizer, forms):
    ids = set()
    for text in forms:
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 1:
            ids.add(int(encoded[0]))
    return sorted(ids)


def metric_row(preds, labels):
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


def grid_search(rows):
    labels = [int(r["label"]) for r in rows]
    margins = np.array([float(r["margin"]) for r in rows], dtype=np.float32)
    risks = np.array([float(r["clip_risk"]) for r in rows], dtype=np.float32)
    best = None
    for alpha in np.arange(0.0, 30.01, 0.5):
        for threshold in np.arange(0.60, 0.831, 0.005):
            score = margins + float(alpha) * (float(threshold) - risks)
            preds = [1 if s >= 0 else 0 for s in score]
            m = metric_row(preds, labels)
            item = {
                "alpha": round(float(alpha), 4),
                "threshold": round(float(threshold), 4),
                **{k: round(v, 3) for k, v in m.items()},
            }
            if best is None or item["acc"] > best["acc"]:
                best = item
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["random", "popular", "adversarial"], required=True)
    parser.add_argument("--model_path", default="/home/ciram25-liurp/models/llava-v1.5-7b")
    parser.add_argument("--data_path", default="/home/ciram25-liurp/dataset/coco/val2014")
    parser.add_argument("--pope_root", default="/home/ciram25-liurp/dataset/POPE/coco")
    parser.add_argument("--clip_model_path", default="/home/ciram25-liurp/models/clip-vit-base-patch32")
    parser.add_argument("--out_dir", default="analysis/pope_yesno_margin")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(args.model_path, None, model_name)
    model.eval()
    clip_bundle = load_clip_risk_bundle(args.clip_model_path, device="cuda")
    image_feature_cache = {}

    yes_ids = token_ids_for_forms(tokenizer, ("Yes", " yes", "YES"))
    no_ids = token_ids_for_forms(tokenizer, ("No", " no", "NO"))
    if not yes_ids or not no_ids:
        raise RuntimeError(f"could not resolve yes/no ids: yes={yes_ids}, no={no_ids}")

    dataset = POPEDataSet(
        pope_path=os.path.join(args.pope_root, f"coco_pope_{args.split}.json"),
        data_path=args.data_path,
        trans=image_processor,
        model="llava",
    )
    total = len(dataset) if args.limit <= 0 else min(args.limit, len(dataset))
    rows = []
    for idx in tqdm(range(total), desc=f"margin {args.split}"):
        item = dataset[idx]
        image = torch.as_tensor(item["image"]).unsqueeze(0).half().cuda()
        question = item["query"]
        label = int(item["label"])
        phrase = extract_pope_object_phrase(question)

        conv = Conversation(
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
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + question)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()
        with torch.inference_mode():
            logits = model(input_ids=input_ids, images=image, return_dict=True).logits[:, -1, :].detach().float()[0]
        yes_logit = float(torch.max(logits[yes_ids]).cpu())
        no_logit = float(torch.max(logits[no_ids]).cpu())

        image_path = item["image_path"]
        image_feature = image_feature_cache.get(image_path)
        if image_feature is None:
            raw_image = Image.open(image_path).convert("RGB")
            image_feature = prepare_clip_image_feature(clip_bundle, raw_image)
            image_feature_cache[image_path] = image_feature
        clip_risk = score_text_grounding_risk(clip_bundle, image_feature, phrase)

        rows.append(
            {
                "idx": idx,
                "question": question,
                "phrase": phrase,
                "label": label,
                "yes_logit": yes_logit,
                "no_logit": no_logit,
                "margin": yes_logit - no_logit,
                "clip_risk": float(clip_risk),
            }
        )

    csv_path = os.path.join(args.out_dir, f"{args.split}_margins.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    labels = [r["label"] for r in rows]
    base_preds = [1 if r["margin"] >= 0 else 0 for r in rows]
    summary = {
        "split": args.split,
        "n": len(rows),
        "yes_ids": yes_ids,
        "no_ids": no_ids,
        "base_margin": {k: round(v, 3) for k, v in metric_row(base_preds, labels).items()},
        "best_margin_plus_clip": grid_search(rows),
        "csv_path": csv_path,
    }
    out_path = os.path.join(args.out_dir, f"{args.split}_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
