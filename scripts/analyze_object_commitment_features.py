#!/usr/bin/env python3
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def pct(x: float) -> float:
    return round(100.0 * float(x), 3)


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def rankdata_average_ties(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in order[i:j]:
            ranks[k] = avg_rank
        i = j
    return ranks


def auc(labels: List[int], scores: List[float]) -> float:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata_average_ties(scores)
    sum_pos = sum(r for r, y in zip(ranks, labels) if y)
    return (sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def quantile_bins(rows: List[Dict], key: str, n_bins: int = 5) -> List[Dict]:
    vals = sorted(float(r[key]) for r in rows)
    if not vals:
        return []
    edges = [vals[min(len(vals) - 1, int(round(i * (len(vals) - 1) / n_bins)))] for i in range(n_bins + 1)]
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            bucket = [r for r in rows if lo <= float(r[key]) <= hi]
        else:
            bucket = [r for r in rows if lo <= float(r[key]) < hi]
        if not bucket:
            continue
        out.append(
            {
                "bin": i + 1,
                "feature": key,
                "min": round(lo, 6),
                "max": round(hi, 6),
                "n": len(bucket),
                "hall_rate": pct(safe_div(sum(1 for r in bucket if r["is_hall"]), len(bucket))),
                "mean_object_order": round(sum(r["object_order"] for r in bucket) / len(bucket), 4),
                "mean_rel_pos": round(sum(r["rel_pos"] for r in bucket) / len(bucket), 4),
            }
        )
    return out


def ordinal_bucket(order: int) -> str:
    if order >= 5:
        return "5th+"
    return {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}.get(order, f"{order}th")


def flat_hall_words(sentence: Dict) -> set:
    out = set()
    for item in sentence.get("mscoco_hallucinated_words", []) or []:
        if isinstance(item, (list, tuple)):
            for x in item:
                if x:
                    out.add(str(x).lower())
        elif item:
            out.add(str(item).lower())
    return out


def iter_object_rows(path: Path) -> Iterable[Dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    for sent_idx, sent in enumerate(data.get("sentences", [])):
        words = [str(w).lower() for w in sent.get("words", [])]
        gt_words = {str(w).lower() for w in sent.get("mscoco_gt_words", []) or []}
        hall_words = flat_hall_words(sent)
        hall_idxs = {int(i) for i in sent.get("hallucination_idxs", []) or []}
        object_vocab = gt_words | hall_words
        seen = set()
        order = 0
        for word_idx, word in enumerate(words):
            if word not in object_vocab:
                continue
            is_novel = word not in seen
            if is_novel:
                order += 1
                seen.add(word)
            is_hall = word_idx in hall_idxs or (word in hall_words and word not in gt_words)
            yield {
                "sent_idx": sent_idx,
                "image_id": sent.get("image_id"),
                "word": word,
                "word_idx": word_idx,
                "rel_pos": safe_div(word_idx, max(len(words) - 1, 1)),
                "object_order": order,
                "is_novel": is_novel,
                "is_hall": bool(is_hall),
            }


def add_prior_features(rows: List[Dict]) -> None:
    total_by_word = Counter(r["word"] for r in rows)
    hall_by_word = Counter(r["word"] for r in rows if r["is_hall"])
    for r in rows:
        total = total_by_word[r["word"]]
        hall = hall_by_word[r["word"]]
        # Leave-one-out avoids giving a hallucinated row credit for itself.
        loo_total = max(0, total - 1)
        loo_hall = max(0, hall - (1 if r["is_hall"] else 0))
        r["word_frequency"] = total
        r["word_hall_count"] = hall
        r["prior_hall_rate_loo"] = safe_div(loo_hall, loo_total)
        r["log_word_frequency"] = math.log1p(total)
        r["order_x_rel_pos"] = float(r["object_order"]) * float(r["rel_pos"])
        r["prior_x_order"] = r["prior_hall_rate_loo"] * float(r["object_order"])


def summarize(rows: List[Dict], path: Path) -> Dict:
    add_prior_features(rows)
    labels = [1 if r["is_hall"] else 0 for r in rows]
    features = {
        "rel_pos": [r["rel_pos"] for r in rows],
        "object_order": [float(r["object_order"]) for r in rows],
        "order_x_rel_pos": [r["order_x_rel_pos"] for r in rows],
        "log_word_frequency": [r["log_word_frequency"] for r in rows],
        "prior_hall_rate_loo": [r["prior_hall_rate_loo"] for r in rows],
        "prior_x_order": [r["prior_x_order"] for r in rows],
    }
    by_order = defaultdict(list)
    by_word = defaultdict(lambda: {"total": 0, "hall": 0})
    for r in rows:
        key = ordinal_bucket(int(r["object_order"]))
        by_order[key].append(r)
        by_word[r["word"]]["total"] += 1
        by_word[r["word"]]["hall"] += int(r["is_hall"])
    top_prior_words = sorted(
        (
            {
                "word": word,
                "total": item["total"],
                "hall": item["hall"],
                "hall_rate": pct(safe_div(item["hall"], item["total"])),
            }
            for word, item in by_word.items()
            if item["total"] >= 2 or item["hall"] > 0
        ),
        key=lambda x: (x["hall"], x["hall_rate"], x["total"]),
        reverse=True,
    )[:40]
    return {
        "path": str(path),
        "n_object_mentions": len(rows),
        "n_hallucinated_mentions": sum(labels),
        "hall_rate": pct(safe_div(sum(labels), len(labels))),
        "feature_auc": {name: round(auc(labels, vals), 4) for name, vals in features.items()},
        "by_object_order": {
            key: {
                "n": len(bucket),
                "hall": sum(1 for r in bucket if r["is_hall"]),
                "hall_rate": pct(safe_div(sum(1 for r in bucket if r["is_hall"]), len(bucket))),
            }
            for key, bucket in sorted(by_order.items())
        },
        "bins": {
            "prior_hall_rate_loo": quantile_bins(rows, "prior_hall_rate_loo"),
            "prior_x_order": quantile_bins(rows, "prior_x_order"),
            "order_x_rel_pos": quantile_bins(rows, "order_x_rel_pos"),
        },
        "top_prior_hall_words": top_prior_words,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chair_results", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    summaries = []
    for path_str in args.chair_results:
        path = Path(path_str)
        rows = list(iter_object_rows(path))
        summaries.append(summarize(rows, path))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
