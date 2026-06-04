#!/usr/bin/env python3
import argparse
import json
from collections import Counter


def pct(num, den):
    if den == 0:
        return 0.0
    return round(float(num) * 100.0 / float(den), 3)


def metric_pct(value):
    return round(float(value) * 100.0, 3)


def bucket(order):
    if order <= 1:
        return "1st"
    if order == 2:
        return "2nd"
    if order == 3:
        return "3rd"
    if order == 4:
        return "4th"
    return "5th+"


def load_result(path):
    with open(path, "r") as f:
        return json.load(f)


def sentence_object_mentions(row):
    words = [str(w).lower() for w in (row.get("words") or [])]
    generated_words = [str(w).lower() for w in (row.get("mscoco_generated_words") or [])]
    hall_idxs = {int(idx) for idx in (row.get("hallucination_idxs") or [])}

    remaining = Counter(generated_words)
    mentions = []
    for idx, word in enumerate(words):
        if remaining.get(word, 0) <= 0:
            continue
        remaining[word] -= 1
        mentions.append((idx, word, idx in hall_idxs))
    return mentions


def analyze(path):
    data = load_result(path)
    mention_total = Counter()
    mention_hall = Counter()
    novel_total = Counter()
    novel_hall = Counter()

    for row in data.get("sentences", []):
        seen = set()
        novel_order = 0
        for _, word, is_hall in sentence_object_mentions(row):
            if word not in seen:
                seen.add(word)
                novel_order += 1
                key = bucket(novel_order)
                novel_total[key] += 1
                if is_hall:
                    novel_hall[key] += 1
            key = bucket(len(seen) if word in seen else 1)
            mention_total[key] += 1
            if is_hall:
                mention_hall[key] += 1

    keys = ["1st", "2nd", "3rd", "4th", "5th+"]
    metrics = (data.get("overall_metrics") or {})
    return {
        "path": path,
        "CHAIRs": metric_pct(metrics.get("CHAIRs", 0.0)) if metrics else None,
        "CHAIRi": metric_pct(metrics.get("CHAIRi", 0.0)) if metrics else None,
        "Recall": metric_pct(metrics.get("Recall", 0.0)) if metrics else None,
        "Length": metric_pct(metrics.get("Len", metrics.get("Length", 0.0))) if metrics else None,
        "novel_object_total_by_order": {k: int(novel_total[k]) for k in keys},
        "novel_object_hall_by_order": {k: int(novel_hall[k]) for k in keys},
        "novel_object_hall_rate_by_order": {k: pct(novel_hall[k], novel_total[k]) for k in keys},
        "object_mention_total_by_current_set_size": {k: int(mention_total[k]) for k in keys},
        "object_mention_hall_by_current_set_size": {k: int(mention_hall[k]) for k in keys},
        "object_mention_hall_rate_by_current_set_size": {k: pct(mention_hall[k], mention_total[k]) for k in keys},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("chair_results", nargs="+")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    rows = [analyze(path) for path in args.chair_results]
    text = json.dumps(rows, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
