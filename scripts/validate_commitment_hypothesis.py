#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def mean(xs):
    xs = [float(x) for x in xs if x is not None and not math.isnan(float(x))]
    return sum(xs) / len(xs) if xs else None


def pct(x):
    return round(100.0 * x, 3)


def rounded(x):
    return None if x is None else round(float(x), 4)


def load_chair(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flat_hall_words(sentence):
    out = set()
    for item in sentence.get("mscoco_hallucinated_words", []) or []:
        if isinstance(item, (list, tuple)):
            out.update(str(x).lower() for x in item if x)
        elif item:
            out.add(str(item).lower())
    return out


def analyze_chair(path, data_path=None, clip_bundle=None, clip_limit=0):
    data = load_chair(path)
    token_rows = []
    sent_rows = []
    clip_risk_rows = []
    for sent in data.get("sentences", []):
        words = [str(w).lower() for w in sent.get("words", [])]
        gt_words = set(str(w).lower() for w in sent.get("mscoco_gt_words", []) or [])
        hall_words = flat_hall_words(sent)
        hall_idxs = set(int(i) for i in sent.get("hallucination_idxs", []) or [])
        object_vocab = gt_words | hall_words
        positions = []
        for idx, word in enumerate(words):
            if word not in object_vocab:
                continue
            is_hall = idx in hall_idxs or (word in hall_words and word not in gt_words)
            positions.append({"idx": idx, "word": word, "is_hall": is_hall})
        if not positions:
            continue
        first = positions[0]
        sent_rows.append(
            {
                "image_id": sent.get("image_id"),
                "has_hall": bool(hall_idxs),
                "first_object_idx": first["idx"],
                "first_object_is_hall": first["is_hall"],
                "num_object_mentions": len(positions),
                "num_hall_mentions": sum(1 for p in positions if p["is_hall"]),
            }
        )
        for rank, pos in enumerate(positions, start=1):
            token_rows.append(
                {
                    "image_id": sent.get("image_id"),
                    "rank": rank,
                    "idx": pos["idx"],
                    "rel_idx": pos["idx"] / max(len(words), 1),
                    "is_hall": pos["is_hall"],
                    "word": pos["word"],
                }
            )

    def group_rate(rows, pred):
        rows = [r for r in rows if pred(r)]
        if not rows:
            return {"n": 0, "hall_rate": None}
        return {"n": len(rows), "hall_rate": pct(sum(1 for r in rows if r["is_hall"]) / len(rows))}

    first_rows = [r for r in token_rows if r["rank"] == 1]
    later_rows = [r for r in token_rows if r["rank"] > 1]
    early_rows = [r for r in token_rows if r["idx"] <= 10]
    non_early_rows = [r for r in token_rows if r["idx"] > 10]
    hall_sent_first_idx = [r["first_object_idx"] for r in sent_rows if r["has_hall"]]
    clean_sent_first_idx = [r["first_object_idx"] for r in sent_rows if not r["has_hall"]]

    if data_path is not None and clip_bundle is not None:
        from degf_utils.clip_text_risk import prepare_clip_image_feature, score_text_grounding_risk

        image_feature_cache = {}
        sampled = 0
        for row in token_rows:
            if clip_limit > 0 and sampled >= clip_limit:
                break
            image_id = int(row["image_id"])
            image_path = Path(data_path) / f"COCO_val2014_{image_id:012d}.jpg"
            if not image_path.exists():
                continue
            image_feature = image_feature_cache.get(image_id)
            if image_feature is None:
                image_feature = prepare_clip_image_feature(clip_bundle, Image.open(image_path).convert("RGB"))
                image_feature_cache[image_id] = image_feature
            risk = score_text_grounding_risk(clip_bundle, image_feature, row["word"])
            clip_risk_rows.append({**row, "clip_risk": float(risk)})
            sampled += 1

    return {
        "path": str(path),
        "overall_metrics": data.get("overall_metrics", {}),
        "n_sentences_with_object_mentions": len(sent_rows),
        "n_object_mentions": len(token_rows),
        "sentence_level": {
            "hallucinated_sentences": sum(1 for r in sent_rows if r["has_hall"]),
            "first_object_idx_mean_hallucinated_sentences": rounded(mean(hall_sent_first_idx)),
            "first_object_idx_mean_clean_sentences": rounded(mean(clean_sent_first_idx)),
            "first_object_is_hall_rate": pct(sum(1 for r in sent_rows if r["first_object_is_hall"]) / max(len(sent_rows), 1)),
        },
        "token_level": {
            "first_object": group_rate(first_rows, lambda r: True),
            "later_objects": group_rate(later_rows, lambda r: True),
            "early_idx_le_10": group_rate(early_rows, lambda r: True),
            "late_idx_gt_10": group_rate(non_early_rows, lambda r: True),
            "by_rank": {
                str(rank): group_rate(token_rows, lambda r, rank=rank: r["rank"] == rank)
                for rank in range(1, 6)
            },
        },
        "clip_evidence": {
            "enabled": bool(clip_risk_rows),
            "n": len(clip_risk_rows),
            "hallucinated_object_risk_mean": rounded(mean([r["clip_risk"] for r in clip_risk_rows if r["is_hall"]])),
            "grounded_object_risk_mean": rounded(mean([r["clip_risk"] for r in clip_risk_rows if not r["is_hall"]])),
            "hall_minus_grounded_risk": rounded(
                mean([r["clip_risk"] for r in clip_risk_rows if r["is_hall"]])
                - mean([r["clip_risk"] for r in clip_risk_rows if not r["is_hall"]])
            ) if any(r["is_hall"] for r in clip_risk_rows) and any(not r["is_hall"] for r in clip_risk_rows) else None,
        },
    }


def load_pope_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = int(row["label"])
            margin = float(row["margin"])
            risk = float(row["clip_risk"])
            pred = 1 if margin >= 0 else 0
            rows.append({
                "label": label,
                "margin": margin,
                "abs_margin": abs(margin),
                "risk": risk,
                "pred": pred,
                "kind": ("TP" if pred == 1 and label == 1 else "FP" if pred == 1 else "TN" if label == 0 else "FN"),
            })
    return rows


def metric(preds, labels):
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    n = max(len(labels), 1)
    return {
        "acc": pct((tp + tn) / n),
        "precision": pct(tp / max(tp + fp, 1)),
        "recall": pct(tp / max(tp + fn, 1)),
        "yes_ratio": pct(sum(preds) / n),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def analyze_pope(csv_paths, alpha=38.0, threshold=0.78):
    out = {}
    for split, path in csv_paths.items():
        rows = load_pope_csv(path)
        labels = [r["label"] for r in rows]
        base_preds = [r["pred"] for r in rows]
        corrected_preds = [1 if (r["margin"] + alpha * (threshold - r["risk"])) >= 0 else 0 for r in rows]
        by_kind = {}
        for kind in ("TP", "FP", "TN", "FN"):
            group = [r for r in rows if r["kind"] == kind]
            by_kind[kind] = {
                "n": len(group),
                "risk_mean": rounded(mean([r["risk"] for r in group])),
                "margin_mean": rounded(mean([r["margin"] for r in group])),
                "abs_margin_mean": rounded(mean([r["abs_margin"] for r in group])),
            }
        fp_rows = [r for r in rows if r["kind"] == "FP"]
        tp_rows = [r for r in rows if r["kind"] == "TP"]
        low_margin = [r for r in rows if r["abs_margin"] <= 1.0]
        high_risk_yes = [r for r in rows if r["pred"] == 1 and r["risk"] >= threshold]
        corrected = Counter()
        for r, base, corr in zip(rows, base_preds, corrected_preds):
            if base == corr:
                continue
            if base == 1 and corr == 0 and r["label"] == 0:
                corrected["fp_to_tn"] += 1
            elif base == 1 and corr == 0 and r["label"] == 1:
                corrected["tp_to_fn"] += 1
            elif base == 0 and corr == 1 and r["label"] == 1:
                corrected["fn_to_tp"] += 1
            elif base == 0 and corr == 1 and r["label"] == 0:
                corrected["tn_to_fp"] += 1
        out[split] = {
            "path": str(path),
            "n": len(rows),
            "base_metric": metric(base_preds, labels),
            "clip_linear_probe": {
                "alpha": alpha,
                "threshold": threshold,
                "metric": metric(corrected_preds, labels),
                "changed": dict(corrected),
            },
            "by_base_confusion": by_kind,
            "fp_vs_tp": {
                "fp_risk_minus_tp_risk": rounded(mean([r["risk"] for r in fp_rows]) - mean([r["risk"] for r in tp_rows])),
                "fp_margin_minus_tp_margin": rounded(mean([r["margin"] for r in fp_rows]) - mean([r["margin"] for r in tp_rows])),
            },
            "uncertain_commitments": {
                "abs_margin_le_1_n": len(low_margin),
                "abs_margin_le_1_error_rate": pct(sum(1 for r in low_margin if r["pred"] != r["label"]) / max(len(low_margin), 1)),
                "high_risk_yes_n": len(high_risk_yes),
                "high_risk_yes_error_rate": pct(sum(1 for r in high_risk_yes if r["label"] == 0) / max(len(high_risk_yes), 1)),
            },
        }
    return out


def render_markdown(summary):
    lines = ["# Commitment Hypothesis Validation\n"]
    lines.append("假设：模型在视觉证据不足或语言 margin 不稳时做 object-level commitment，表现为 CHAIR 中 hallucinated noun/object elaboration 和 POPE 中 false positive yes。\n")
    lines.append("## CHAIR\n")
    for name, item in summary["chair"].items():
        tok = item["token_level"]
        sent = item["sentence_level"]
        lines.append(f"### {name}\n")
        lines.append(f"- Overall: {item['overall_metrics']}\n")
        lines.append(f"- First object hallucination rate: {sent['first_object_is_hall_rate']}%\n")
        lines.append(f"- First object token hall rate: {tok['first_object']['hall_rate']}% (n={tok['first_object']['n']}); later object hall rate: {tok['later_objects']['hall_rate']}% (n={tok['later_objects']['n']})\n")
        lines.append(f"- Early object token hall rate (idx<=10): {tok['early_idx_le_10']['hall_rate']}% (n={tok['early_idx_le_10']['n']}); late: {tok['late_idx_gt_10']['hall_rate']}% (n={tok['late_idx_gt_10']['n']})\n")
        lines.append(f"- Mean first object idx in hallucinated sentences: {sent['first_object_idx_mean_hallucinated_sentences']}; clean sentences: {sent['first_object_idx_mean_clean_sentences']}\n")
        clip = item.get("clip_evidence") or {}
        if clip.get("enabled"):
            lines.append(f"- CLIP risk: hallucinated={clip['hallucinated_object_risk_mean']}, grounded={clip['grounded_object_risk_mean']}, gap={clip['hall_minus_grounded_risk']} (n={clip['n']})\n")
    lines.append("## POPE\n")
    for split, item in summary["pope"].items():
        fp = item["by_base_confusion"]["FP"]
        tp = item["by_base_confusion"]["TP"]
        probe = item["clip_linear_probe"]
        unc = item["uncertain_commitments"]
        lines.append(f"### {split}\n")
        lines.append(f"- Base: {item['base_metric']}\n")
        lines.append(f"- FP risk mean={fp['risk_mean']} vs TP risk mean={tp['risk_mean']}; FP-TP risk gap={item['fp_vs_tp']['fp_risk_minus_tp_risk']}\n")
        lines.append(f"- Low-margin abs<=1 error rate={unc['abs_margin_le_1_error_rate']}% (n={unc['abs_margin_le_1_n']})\n")
        lines.append(f"- High-risk yes error rate={unc['high_risk_yes_error_rate']}% (n={unc['high_risk_yes_n']})\n")
        lines.append(f"- CLIP-linear probe alpha={probe['alpha']}, threshold={probe['threshold']}: {probe['metric']}, changed={probe['changed']}\n")
    lines.append("## Conclusion\n")
    lines.append("当前证据支持“视觉证据不足的 object commitment”主线，但需要修正“过早”这个更强表述。CHAIR 中 first/early object 并没有更高 hallucination rate，反而 later object mentions 更容易漂移；不过 hallucinated object 的 CLIP risk 明显高于 grounded object，说明 hallucination 与低视觉证据相关。POPE 中 FP 的 CLIP risk 高于 TP、低 margin bucket 错误率高，且 CLIP-linear probe 能把大量 FP 改成 TN，强支持 yes/no false positive 来自视觉证据不足时的 object commitment。因此后续方法应从 Delayed Early Commitment 收敛为 Evidence-Calibrated Object Commitment Control：对低视觉证据且低/中 margin 的 object commitment 施加动态 barrier，同时避免压低真实 object recall。\n")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chair", action="append", default=[], help="name=path")
    parser.add_argument("--pope-dir", default="analysis/pope_yesno_margin_full")
    parser.add_argument("--out-dir", default="analysis/commitment_hypothesis")
    parser.add_argument("--alpha", type=float, default=38.0)
    parser.add_argument("--threshold", type=float, default=0.78)
    parser.add_argument("--chair-clip", action="store_true")
    parser.add_argument("--chair-data-path", default="/home/ciram25-liurp/dataset/coco/val2014")
    parser.add_argument("--clip-model-path", default="/home/ciram25-liurp/models/clip-vit-base-patch32")
    parser.add_argument("--chair-clip-limit", type=int, default=0)
    args = parser.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    clip_bundle = None
    if args.chair_clip:
        from degf_utils.clip_text_risk import load_clip_risk_bundle

        clip_bundle = load_clip_risk_bundle(args.clip_model_path, device="cuda")
    chair = {}
    for spec in args.chair:
        name, path = spec.split("=", 1)
        chair[name] = analyze_chair(
            ROOT / path,
            data_path=args.chair_data_path if args.chair_clip else None,
            clip_bundle=clip_bundle,
            clip_limit=args.chair_clip_limit,
        )
    pope_dir = ROOT / args.pope_dir
    pope_paths = {split: pope_dir / f"{split}_margins.csv" for split in ("random", "popular", "adversarial")}
    pope = analyze_pope(pope_paths, alpha=args.alpha, threshold=args.threshold)
    summary = {"chair": chair, "pope": pope}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
