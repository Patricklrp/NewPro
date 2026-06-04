import argparse
import csv
import json
import math
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from nltk.tokenize import TreebankWordTokenizer
from transformers import AutoTokenizer


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "experiments"))

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import Conversation, SeparatorStyle
from llava.mm_utils import get_model_name_from_path, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


def parse_args():
    parser = argparse.ArgumentParser(description="Validate whether small top1-top2 margin indicates decoding uncertainty.")
    parser.add_argument("--model_path", type=str, default="/home/ciram25-liurp/models/llava-v1.5-7b")
    parser.add_argument("--image_root", type=str, default="/home/ciram25-liurp/dataset/coco/val2014")
    parser.add_argument("--chair_result_file", type=str, default="chair_results/llava-v1.5-7b/exp_069_result.jsonl")
    parser.add_argument("--question", type=str, default="Please describe this image in detail.")
    parser.add_argument("--max_samples", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_prefix", type=str, default="analysis/margin_uncertainty/exp069_margin_probe")
    return parser.parse_args()


def load_chair_sentences(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["sentences"]


def build_prompt_input_ids(tokenizer, question: str) -> torch.Tensor:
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


def image_path_from_id(image_root: str, image_id: int) -> str:
    return os.path.join(image_root, f"COCO_val2014_{image_id:012d}.jpg")


def build_hallucinated_char_mask(
    caption: str,
    hallucination_idxs: Sequence[int],
    hallucinated_words: Sequence[Sequence[str]],
) -> np.ndarray:
    text_lower = caption.lower()
    mask = np.zeros(len(text_lower), dtype=bool)
    word_spans = list(TreebankWordTokenizer().span_tokenize(text_lower))
    for hidx, hallu in zip(hallucination_idxs, hallucinated_words):
        hallu_word = hallu[0] if isinstance(hallu, (list, tuple)) and len(hallu) > 0 else str(hallu)
        n_words = max(1, len(str(hallu_word).split()))
        for off in range(n_words):
            widx = hidx + off
            if 0 <= widx < len(word_spans):
                s, e = word_spans[widx]
                mask[s:e] = True
    return mask


def token_is_hallucinated(offset: Tuple[int, int], mask: np.ndarray) -> bool:
    s, e = offset
    s = max(0, min(s, len(mask)))
    e = max(0, min(e, len(mask)))
    return e > s and bool(mask[s:e].any())


def is_alpha_token(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    x0 = x - x.mean()
    y0 = y - y.mean()
    denom = float(np.sqrt((x0 * x0).sum() * (y0 * y0).sum()))
    if denom <= 0:
        return float("nan")
    return float((x0 * y0).sum() / denom)


def rankdata_average_ties(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return float("nan")
    return pearson(rankdata_average_ties(x), rankdata_average_ties(y))


def auc_roc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int32)
    pos = int(labels.sum())
    neg = int(labels.shape[0] - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata_average_ties(scores)
    sum_pos = float(ranks[labels == 1].sum())
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def summarize_rows(rows: List[Dict], name: str) -> Dict:
    if not rows:
        return {"group": name, "count": 0}
    margin = np.array([r["margin"] for r in rows], dtype=np.float64)
    entropy = np.array([r["entropy_bits"] for r in rows], dtype=np.float64)
    top1_prob = np.array([r["top1_prob"] for r in rows], dtype=np.float64)
    actual_rank = np.array([r["actual_rank"] for r in rows], dtype=np.float64)
    labels = np.array([1 if r["is_hallucinated"] else 0 for r in rows], dtype=np.int32)
    return {
        "group": name,
        "count": int(len(rows)),
        "hallucinated_count": int(labels.sum()),
        "hallucination_rate": float(labels.mean()) if labels.size else float("nan"),
        "margin_mean": float(margin.mean()),
        "margin_median": float(np.median(margin)),
        "entropy_mean": float(entropy.mean()),
        "top1_prob_mean": float(top1_prob.mean()),
        "actual_rank_mean": float(actual_rank.mean()),
        "actual_is_top1_rate": float((actual_rank == 1).mean()),
        "pearson_margin_entropy": pearson(margin, entropy),
        "spearman_margin_entropy": spearman(margin, entropy),
        "pearson_margin_top1_prob": pearson(margin, top1_prob),
        "spearman_margin_top1_prob": spearman(margin, top1_prob),
        "auc_low_margin_predicts_hallucination": auc_roc(labels, -margin),
    }


def margin_bins(rows: List[Dict], n_bins: int = 5) -> List[Dict]:
    if not rows:
        return []
    margins = np.array([r["margin"] for r in rows], dtype=np.float64)
    quantiles = np.quantile(margins, np.linspace(0.0, 1.0, n_bins + 1))
    out = []
    for i in range(n_bins):
        lo, hi = float(quantiles[i]), float(quantiles[i + 1])
        if i == n_bins - 1:
            idx = np.where((margins >= lo) & (margins <= hi))[0]
        else:
            idx = np.where((margins >= lo) & (margins < hi))[0]
        bucket = [rows[j] for j in idx.tolist()]
        if not bucket:
            continue
        labels = np.array([1 if r["is_hallucinated"] else 0 for r in bucket], dtype=np.int32)
        out.append(
            {
                "bin": i + 1,
                "margin_min": lo,
                "margin_max": hi,
                "count": len(bucket),
                "mean_margin": float(np.mean([r["margin"] for r in bucket])),
                "mean_entropy_bits": float(np.mean([r["entropy_bits"] for r in bucket])),
                "mean_top1_prob": float(np.mean([r["top1_prob"] for r in bucket])),
                "mean_actual_rank": float(np.mean([r["actual_rank"] for r in bucket])),
                "actual_is_top1_rate": float(np.mean([r["actual_rank"] == 1 for r in bucket])),
                "hallucination_rate": float(labels.mean()) if labels.size else float("nan"),
            }
        )
    return out


def token_metrics_from_teacher_forcing(model, tokenizer_fast, image_tensor, prompt_ids, caption, device):
    enc = tokenizer_fast(caption, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
    caption_ids = enc["input_ids"].to(device)
    offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()]
    if caption_ids.shape[1] == 0:
        return []

    all_ids = torch.cat([prompt_ids.to(device), caption_ids], dim=1)
    prompt_len = prompt_ids.shape[1]
    with torch.no_grad():
        outputs = model(
            input_ids=all_ids,
            images=image_tensor.unsqueeze(0).half().to(device),
            use_cache=False,
            return_dict=True,
        )

    logits = outputs.logits[0]
    rows = []
    for j, offset in enumerate(offsets):
        step_pos = prompt_len + j - 1
        if step_pos < 0:
            continue
        step_logits = logits[step_pos].float()
        top_vals = torch.topk(step_logits, k=2).values
        margin = float((top_vals[0] - top_vals[1]).item())
        logp = torch.log_softmax(step_logits, dim=-1)
        p = torch.exp(logp)
        entropy = float((-(p * logp).sum() / math.log(2.0)).item())
        actual_id = int(caption_ids[0, j].item())
        actual_logit = step_logits[actual_id]
        actual_rank = int((step_logits > actual_logit).sum().item() + 1)
        token_text = tokenizer_fast.decode([actual_id], clean_up_tokenization_spaces=False)
        rows.append(
            {
                "token_index": j,
                "token": token_text,
                "char_start": offset[0],
                "char_end": offset[1],
                "margin": margin,
                "entropy_bits": entropy,
                "top1_prob": float(torch.max(p).item()),
                "actual_rank": actual_rank,
                "is_alpha": is_alpha_token(token_text),
            }
        )
    return rows


def write_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_prefix), exist_ok=True)

    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer_model, model, image_processor, _ = load_pretrained_model(args.model_path, None, model_name)
    tokenizer_fast = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if next(model.parameters()).device.type == "cpu" and device.type == "cuda":
        model = model.to(device)
    device = next(model.parameters()).device
    model.eval()

    prompt_ids = build_prompt_input_ids(tokenizer_model, args.question)
    sentences = load_chair_sentences(args.chair_result_file)
    if args.max_samples > 0:
        sentences = sentences[: args.max_samples]

    all_rows: List[Dict] = []
    for i, item in enumerate(sentences):
        image_id = int(item["image_id"])
        caption = item["caption"]
        img_path = image_path_from_id(args.image_root, image_id)
        if not os.path.exists(img_path):
            print(f"[Warning] missing image: {img_path}")
            continue
        image = Image.open(img_path).convert("RGB")
        image_tensor = image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
        mask = build_hallucinated_char_mask(
            caption,
            item.get("hallucination_idxs", []),
            item.get("mscoco_hallucinated_words", []),
        )
        rows = token_metrics_from_teacher_forcing(model, tokenizer_fast, image_tensor, prompt_ids, caption, device)
        for row in rows:
            row["image_id"] = image_id
            row["is_hallucinated"] = token_is_hallucinated((row["char_start"], row["char_end"]), mask)
            row["caption"] = caption
        all_rows.extend(rows)
        print(f"[{i + 1}/{len(sentences)}] image_id={image_id} tokens={len(rows)}")

    alpha_rows = [r for r in all_rows if r["is_alpha"]]
    summary = {
        "config": vars(args),
        "all_tokens": summarize_rows(all_rows, "all_tokens"),
        "alpha_tokens": summarize_rows(alpha_rows, "alpha_tokens"),
        "alpha_margin_quantile_bins": margin_bins(alpha_rows, n_bins=5),
    }

    csv_path = args.output_prefix + ".csv"
    summary_path = args.output_prefix + "_summary.json"
    bins_path = args.output_prefix + "_bins.csv"
    write_csv(csv_path, all_rows)
    write_csv(bins_path, summary["alpha_margin_quantile_bins"])
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n===== Margin Uncertainty Summary =====")
    print(json.dumps(summary["alpha_tokens"], indent=2, ensure_ascii=False))
    print("\n===== Alpha Token Margin Quantile Bins =====")
    for row in summary["alpha_margin_quantile_bins"]:
        print(row)
    print(f"csv={csv_path}")
    print(f"bins_csv={bins_path}")
    print(f"summary_json={summary_path}")


if __name__ == "__main__":
    main()
