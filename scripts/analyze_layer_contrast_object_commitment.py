#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
from PIL import Image
from nltk.tokenize import TreebankWordTokenizer
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import Conversation, SeparatorStyle
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Layer-contrast diagnostic for object commitment hallucination.")
    parser.add_argument("--model_path", default="/home/ciram25-liurp/models/llava-v1.5-7b")
    parser.add_argument("--image_root", default="/home/ciram25-liurp/dataset/coco/val2014")
    parser.add_argument("--chair_result_file", required=True)
    parser.add_argument("--question", default="Please describe this image in detail.")
    parser.add_argument("--max_samples", type=int, default=80)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layers", default="8,16,24,32")
    parser.add_argument("--out_prefix", required=True)
    return parser.parse_args()


def build_prompt_ids(tokenizer, question: str) -> torch.Tensor:
    conv = Conversation(
        system=(
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions."
        ),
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
    return tokenizer_image_token(conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)


def image_path(root: str, image_id: int) -> str:
    return os.path.join(root, f"COCO_val2014_{image_id:012d}.jpg")


def flat_hall_words(sentence: Dict) -> set:
    out = set()
    for item in sentence.get("mscoco_hallucinated_words", []) or []:
        if isinstance(item, (list, tuple)):
            out.update(str(x).lower() for x in item if x)
        elif item:
            out.add(str(item).lower())
    return out


def overlapping_object_spans(sentence: Dict) -> List[Dict]:
    caption = sentence["caption"]
    words = [str(w).lower() for w in sentence.get("words", [])]
    word_spans = list(TreebankWordTokenizer().span_tokenize(caption.lower()))
    gt_words = {str(w).lower() for w in sentence.get("mscoco_gt_words", []) or []}
    hall_words = flat_hall_words(sentence)
    hall_idxs = {int(i) for i in sentence.get("hallucination_idxs", []) or []}
    object_vocab = gt_words | hall_words
    spans = []
    for idx, word in enumerate(words):
        if word not in object_vocab or idx >= len(word_spans):
            continue
        spans.append(
            {
                "word": word,
                "idx": idx,
                "span": word_spans[idx],
                "is_hall": bool(idx in hall_idxs or (word in hall_words and word not in gt_words)),
            }
        )
    return spans


def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def auc(labels: List[int], scores: List[float]) -> float:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        for k in order[i:j]:
            ranks[k] = avg
        i = j
    sum_pos = sum(r for r, y in zip(ranks, labels) if y)
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def summarize(rows: List[Dict]) -> Dict:
    labels = [1 if r["is_hall"] else 0 for r in rows]
    keys = [
        "final_margin",
        "entropy_bits",
        "layer_logit_range",
        "final_minus_early",
        "final_minus_mid",
        "final_minus_late",
        "actual_rank",
        "object_order",
        "rel_pos",
        "order_x_rel_pos",
    ]
    out = {
        "n": len(rows),
        "hall": sum(labels),
        "hall_rate": 100.0 * sum(labels) / max(len(labels), 1),
        "feature_auc": {},
        "feature_means": {},
    }
    for key in keys:
        vals = [float(r[key]) for r in rows]
        out["feature_auc"][key] = auc(labels, vals)
        hall_vals = [v for v, y in zip(vals, labels) if y]
        ground_vals = [v for v, y in zip(vals, labels) if not y]
        out["feature_means"][key] = {
            "hall": sum(hall_vals) / len(hall_vals) if hall_vals else None,
            "grounded": sum(ground_vals) / len(ground_vals) if ground_vals else None,
        }
    return out


def main() -> None:
    args = parse_args()
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer_model, model, image_processor, _ = load_pretrained_model(args.model_path, None, model_name)
    tokenizer_fast = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if next(model.parameters()).device.type == "cpu" and device.type == "cuda":
        model = model.to(device)
    device = next(model.parameters()).device
    model.eval()

    prompt_ids = build_prompt_ids(tokenizer_model, args.question).to(device)
    data = json.loads(Path(args.chair_result_file).read_text(encoding="utf-8"))
    sentences = data.get("sentences", [])
    if args.max_samples > 0:
        sentences = sentences[: args.max_samples]

    rows: List[Dict] = []
    tokenizer_word = TreebankWordTokenizer()
    lm_head = model.get_output_embeddings()
    lm_bias = getattr(lm_head, "bias", None)

    for sample_idx, sent in enumerate(sentences, start=1):
        caption = sent["caption"]
        spans = overlapping_object_spans(sent)
        if not spans:
            continue
        img = Image.open(image_path(args.image_root, int(sent["image_id"]))).convert("RGB")
        image_tensor = image_processor.preprocess(img, return_tensors="pt")["pixel_values"][0]
        enc = tokenizer_fast(caption, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        caption_ids = enc["input_ids"].to(device)
        offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()]
        if caption_ids.shape[1] == 0:
            continue
        all_ids = torch.cat([prompt_ids, caption_ids], dim=1)
        prompt_len = prompt_ids.shape[1]
        with torch.no_grad():
            outputs = model(
                input_ids=all_ids,
                images=image_tensor.unsqueeze(0).half().to(device),
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        hidden_states = outputs.hidden_states
        max_layer = len(hidden_states) - 1
        selected_layers = [min(max(0, layer), max_layer) for layer in layers]
        seen_words = set()
        object_order = 0
        for j, offset in enumerate(offsets):
            token_text = tokenizer_fast.decode([int(caption_ids[0, j].item())], clean_up_tokenization_spaces=False)
            if not any(ch.isalpha() for ch in token_text):
                continue
            matched = [span for span in spans if overlaps(offset, span["span"])]
            if not matched:
                continue
            obj = matched[0]
            if obj["word"] not in seen_words:
                object_order += 1
                seen_words.add(obj["word"])
            step_pos = prompt_len + j - 1
            if step_pos < 0:
                continue
            actual_id = int(caption_ids[0, j].item())
            final_logits = outputs.logits[0, step_pos].float()
            top_vals = torch.topk(final_logits, k=2).values
            final_margin = float((top_vals[0] - top_vals[1]).detach().cpu())
            logp = torch.log_softmax(final_logits, dim=-1)
            p = torch.exp(logp)
            entropy_bits = float((-(p * logp).sum() / math.log(2.0)).detach().cpu())
            actual_rank = int((final_logits > final_logits[actual_id]).sum().item() + 1)
            layer_logits = []
            for layer in selected_layers:
                h = hidden_states[layer][0, step_pos].float()
                w = lm_head.weight[actual_id].float()
                val = torch.dot(h, w)
                if lm_bias is not None:
                    val = val + lm_bias[actual_id].float()
                layer_logits.append(float(val.detach().cpu()))
            early = layer_logits[0]
            mid = layer_logits[1] if len(layer_logits) > 2 else layer_logits[len(layer_logits) // 2]
            late = layer_logits[-2] if len(layer_logits) > 2 else layer_logits[-1]
            final_layer = layer_logits[-1]
            rows.append(
                {
                    "image_id": int(sent["image_id"]),
                    "sample_idx": sample_idx,
                    "token_index": j,
                    "token": token_text,
                    "word": obj["word"],
                    "is_hall": bool(obj["is_hall"]),
                    "object_order": object_order,
                    "rel_pos": float(j) / max(int(caption_ids.shape[1]) - 1, 1),
                    "order_x_rel_pos": object_order * float(j) / max(int(caption_ids.shape[1]) - 1, 1),
                    "final_margin": final_margin,
                    "entropy_bits": entropy_bits,
                    "actual_rank": actual_rank,
                    "layer_logit_range": max(layer_logits) - min(layer_logits),
                    "final_minus_early": final_layer - early,
                    "final_minus_mid": final_layer - mid,
                    "final_minus_late": final_layer - late,
                }
            )
        print(f"[{sample_idx}/{len(sentences)}] rows={len(rows)} image_id={sent.get('image_id')}")

    csv_path = out_prefix.with_suffix(".csv")
    json_path = out_prefix.with_suffix(".json")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    summary = {"config": vars(args), "summary": summarize(rows), "csv": str(csv_path)}
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["summary"], indent=2, ensure_ascii=False))
    print(f"csv={csv_path}")
    print(f"summary={json_path}")


if __name__ == "__main__":
    main()
