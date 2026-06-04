#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path


def safe_div(num, den):
    return float(num) / float(den) if den else 0.0


def rankdata_average_ties(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        for k in order[i:j]:
            ranks[k] = avg
        i = j
    return ranks


def auc(labels, scores):
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = rankdata_average_ties(scores)
    sum_pos = sum(r for r, y in zip(ranks, labels) if y)
    return (sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def flat_words(items):
    out = set()
    for item in items or []:
        if isinstance(item, (list, tuple)):
            out.update(str(x).lower() for x in item if x)
        elif item:
            out.add(str(item).lower())
    return out


def load_chair_labels(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    labels = {}
    for sent in data.get("sentences", []):
        image_id = sent.get("image_id")
        labels[image_id] = {
            "gt": {str(w).lower() for w in sent.get("mscoco_gt_words", []) or []},
            "hall": flat_words(sent.get("mscoco_hallucinated_words", []) or []),
        }
    return labels


def load_attention(path, labels):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        token = str(row.get("token", "")).lower()
        image_id = row.get("sample_id")
        item = labels.get(image_id)
        if not token or item is None:
            continue
        is_object = token in item["gt"] or token in item["hall"]
        if not is_object:
            continue
        is_hall = token in item["hall"] and token not in item["gt"]
        row["is_hall"] = bool(is_hall)
        row["is_object"] = True
        rows.append(row)
    return rows


def mean(rows, key):
    return round(sum(float(r.get(key, 0.0)) for r in rows) / len(rows), 6) if rows else None


def summarize(name, attention_path, chair_result):
    labels = load_chair_labels(chair_result)
    rows = load_attention(attention_path, labels)
    hall = [r for r in rows if r["is_hall"]]
    grounded = [r for r in rows if not r["is_hall"]]
    y = [1 if r["is_hall"] else 0 for r in rows]
    features = {
        "image_attention_mass_low": [-float(r["image_attention_mass"]) for r in rows],
        "max_non_image_attention": [float(r["max_non_image_attention"]) for r in rows],
        "attention_ratio_low": [-float(r["attention_ratio"]) for r in rows],
        "top2_margin": [float(r["top2_margin"]) for r in rows],
        "noun_count_before": [float(r["noun_count_before"]) for r in rows],
        "step": [float(r["step"]) for r in rows],
    }
    by_order = defaultdict(list)
    for r in rows:
        order = int(r.get("noun_count_before", 0)) + 1
        key = f"{min(order, 5)}+" if order >= 5 else str(order)
        by_order[key].append(r)
    return {
        "name": name,
        "attention_path": str(attention_path),
        "chair_result": str(chair_result),
        "n_object_attention_rows": len(rows),
        "n_hall_rows": len(hall),
        "hall_rate": round(100.0 * safe_div(len(hall), len(rows)), 3),
        "means": {
            "grounded_image_attention_mass": mean(grounded, "image_attention_mass"),
            "hall_image_attention_mass": mean(hall, "image_attention_mass"),
            "grounded_max_non_image_attention": mean(grounded, "max_non_image_attention"),
            "hall_max_non_image_attention": mean(hall, "max_non_image_attention"),
            "grounded_attention_ratio": mean(grounded, "attention_ratio"),
            "hall_attention_ratio": mean(hall, "attention_ratio"),
            "grounded_top2_margin": mean(grounded, "top2_margin"),
            "hall_top2_margin": mean(hall, "top2_margin"),
        },
        "feature_auc_for_hallucination": {
            key: (round(val, 4) if val is not None else None)
            for key, val in ((k, auc(y, v)) for k, v in features.items())
        },
        "by_noun_count": {
            key: {
                "n": len(bucket),
                "hall": sum(1 for r in bucket if r["is_hall"]),
                "hall_rate": round(100.0 * safe_div(sum(1 for r in bucket if r["is_hall"]), len(bucket)), 3),
                "mean_image_attention_mass": mean(bucket, "image_attention_mass"),
                "mean_attention_ratio": mean(bucket, "attention_ratio"),
            }
            for key, bucket in sorted(by_order.items())
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs=3, action="append", metavar=("NAME", "ATTENTION_JSONL", "CHAIR_RESULT"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    summaries = [summarize(name, attn, chair) for name, attn, chair in args.run or []]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
