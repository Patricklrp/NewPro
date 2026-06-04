#!/usr/bin/env python3
import argparse
from collections import Counter
import json
import statistics


def pct(value):
    return round(float(value) * 100.0, 3)


def analyze(path):
    with open(path, "r") as f:
        data = json.load(f)

    metrics = data.get("overall_metrics", {})
    bins = [0, 0, 0, 0]
    rel_positions = []
    hall_sentences = 0
    total_sentences = 0
    total_hallucinations = 0
    lengths = []
    gen_object_counts = []
    hall_object_counts = []
    object_bins = [0, 0, 0, 0]
    hallucinated_object_bins = [0, 0, 0, 0]
    word_bins = [0, 0, 0, 0]
    hallucinated_word_bins = [0, 0, 0, 0]

    for row in data.get("sentences", []):
        total_sentences += 1
        words = row.get("words") or []
        hallucination_idxs = row.get("hallucination_idxs") or []
        generated_words = row.get("mscoco_generated_words") or []
        hall_words = row.get("mscoco_hallucinated_words") or []
        lengths.append(len(words))
        gen_object_counts.append(len(generated_words))
        hall_object_counts.append(len(hall_words))
        if hallucination_idxs:
            hall_sentences += 1
        hallucination_idx_set = {int(idx) for idx in hallucination_idxs}
        generated_counter = Counter(str(word).lower() for word in generated_words)
        for idx in hallucination_idxs:
            if not words:
                continue
            rel = (int(idx) + 1) / float(len(words))
            rel_positions.append(rel)
            bins[min(3, int(rel * 4.0))] += 1
            total_hallucinations += 1
        for idx, word in enumerate(words):
            if not words:
                continue
            bin_idx = min(3, int(((idx + 1) / float(len(words))) * 4.0))
            word_bins[bin_idx] += 1
            if idx in hallucination_idx_set:
                hallucinated_word_bins[bin_idx] += 1
            key = str(word).lower()
            if generated_counter.get(key, 0) > 0:
                generated_counter[key] -= 1
                object_bins[bin_idx] += 1
                if idx in hallucination_idx_set:
                    hallucinated_object_bins[bin_idx] += 1

    object_rates = [
        round((hallucinated_object_bins[i] / object_bins[i]) * 100.0, 3) if object_bins[i] else 0.0
        for i in range(4)
    ]
    word_rates = [
        round((hallucinated_word_bins[i] / word_bins[i]) * 100.0, 3) if word_bins[i] else 0.0
        for i in range(4)
    ]

    return {
        "path": path,
        "CHAIRs": pct(metrics.get("CHAIRs", 0.0)),
        "CHAIRi": pct(metrics.get("CHAIRi", 0.0)),
        "Recall": pct(metrics.get("Recall", 0.0)),
        "Length": pct(metrics.get("Len", metrics.get("Length", 0.0))),
        "sentences": total_sentences,
        "hallucinated_sentences": hall_sentences,
        "hallucinated_tokens": total_hallucinations,
        "hallucination_quartile_bins": bins,
        "word_quartile_bins": word_bins,
        "hallucinated_word_rate_by_quartile": word_rates,
        "object_mention_quartile_bins": object_bins,
        "hallucinated_object_quartile_bins": hallucinated_object_bins,
        "hallucinated_object_rate_by_quartile": object_rates,
        "mean_hallucination_relative_position": round(statistics.mean(rel_positions), 4) if rel_positions else None,
        "mean_word_length": round(statistics.mean(lengths), 3) if lengths else None,
        "mean_generated_object_mentions": round(statistics.mean(gen_object_counts), 3) if gen_object_counts else None,
        "mean_hallucinated_object_mentions": round(statistics.mean(hall_object_counts), 3) if hall_object_counts else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("chair_results", nargs="+")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    result = [analyze(path) for path in args.chair_results]
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
