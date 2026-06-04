#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path


def pct(x):
    return round(100.0 * x, 3)


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def flat_hall_words(sentence):
    out = []
    for item in sentence.get("mscoco_hallucinated_words", []) or []:
        if isinstance(item, (list, tuple)):
            out.extend(str(x).lower() for x in item if x)
        elif item:
            out.append(str(item).lower())
    return out


def summarize_chair(path):
    data = json.load(open(path, "r", encoding="utf-8"))
    rows = []
    word_counter = Counter()
    hall_word_counter = Counter()
    for sent in data.get("sentences", []):
        words = [str(w).lower() for w in sent.get("words", [])]
        gt = set(str(w).lower() for w in sent.get("mscoco_gt_words", []) or [])
        hall_words = set(flat_hall_words(sent))
        object_vocab = gt | hall_words
        obj_positions = []
        hall_positions = []
        for i, w in enumerate(words):
            if w not in object_vocab:
                continue
            is_hall = w in hall_words and w not in gt
            obj_positions.append(i)
            word_counter[w] += 1
            if is_hall:
                hall_positions.append(i)
                hall_word_counter[w] += 1
        rows.append(
            {
                "image_id": sent.get("image_id"),
                "len": len(words),
                "has_hall": bool(hall_positions),
                "num_objects": len(obj_positions),
                "num_hall_objects": len(hall_positions),
                "first_object_pos": obj_positions[0] if obj_positions else None,
                "first_hall_pos": hall_positions[0] if hall_positions else None,
            }
        )
    with_obj = [r for r in rows if r["num_objects"] > 0]
    with_hall = [r for r in rows if r["has_hall"]]
    obj_counts = [r["num_objects"] for r in rows]
    hall_counts = [r["num_hall_objects"] for r in rows]
    return {
        "path": str(path),
        "overall_metrics": data.get("overall_metrics", {}),
        "n": len(rows),
        "sentence_hall_rate": pct(len(with_hall) / max(len(rows), 1)),
        "avg_caption_len_tokens": mean(r["len"] for r in rows),
        "avg_object_mentions": mean(obj_counts),
        "avg_hall_object_mentions": mean(hall_counts),
        "object_density_per_100_tokens": pct(sum(obj_counts) / max(sum(r["len"] for r in rows), 1)),
        "hall_density_per_100_tokens": pct(sum(hall_counts) / max(sum(r["len"] for r in rows), 1)),
        "first_object_pos_mean": mean(r["first_object_pos"] for r in with_obj if r["first_object_pos"] is not None),
        "first_hall_pos_mean": mean(r["first_hall_pos"] for r in with_hall if r["first_hall_pos"] is not None),
        "top_generated_objects": word_counter.most_common(15),
        "top_hallucinated_objects": hall_word_counter.most_common(15),
    }


def compare(a_name, a, b_name, b):
    def diff(key):
        av = a.get(key)
        bv = b.get(key)
        if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            return round(bv - av, 4)
        return None

    keys = [
        "sentence_hall_rate",
        "avg_caption_len_tokens",
        "avg_object_mentions",
        "avg_hall_object_mentions",
        "object_density_per_100_tokens",
        "hall_density_per_100_tokens",
        "first_object_pos_mean",
        "first_hall_pos_mean",
    ]
    return {
        "from": a_name,
        "to": b_name,
        "delta_to_minus_from": {key: diff(key) for key in keys},
    }


def render(summary, comparisons):
    lines = ["# Penalty Mechanism Analysis\n\n"]
    lines.append("目标：解释 constant/small object logit penalty 为什么有效或失效。重点看它是否只是少说 object，还是改变 object commitment 的位置、密度和后续 hallucinated elaboration。\n\n")
    for name, item in summary.items():
        lines.append(f"## {name}\n")
        lines.append(f"- Overall: {item['overall_metrics']}\n")
        lines.append(f"- Sentence hall rate: {item['sentence_hall_rate']}%\n")
        lines.append(f"- Avg caption len tokens: {item['avg_caption_len_tokens']}\n")
        lines.append(f"- Avg object mentions: {item['avg_object_mentions']}; avg hall object mentions: {item['avg_hall_object_mentions']}\n")
        lines.append(f"- Object density /100 tokens: {item['object_density_per_100_tokens']}%; hall density /100 tokens: {item['hall_density_per_100_tokens']}%\n")
        lines.append(f"- First object pos mean: {item['first_object_pos_mean']}; first hall pos mean: {item['first_hall_pos_mean']}\n")
        lines.append(f"- Top hallucinated objects: {item['top_hallucinated_objects'][:10]}\n")
    lines.append("## Comparisons\n")
    for comp in comparisons:
        lines.append(f"- {comp['from']} -> {comp['to']}: {comp['delta_to_minus_from']}\n")
    lines.append("\n## Interpretation Guide\n")
    lines.append("- 如果 object density 明显下降且 recall 下降，penalty 主要是少说物体。\n")
    lines.append("- 如果 object density 接近但 hall density 下降，说明 penalty 改变了错误 object commitment，而不是简单变保守。\n")
    lines.append("- 如果 first object pos 延后且 hall rate 下降，支持 delayed commitment。\n")
    lines.append("- 如果 first object 不延后但后续 hall density 下降，支持 suppression of elaboration drift。\n")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", action="append", required=True, help="name=path")
    parser.add_argument("--out-dir", default="analysis/penalty_mechanism")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for spec in args.result:
        name, path = spec.split("=", 1)
        summary[name] = summarize_chair(Path(path))
    names = list(summary)
    comparisons = [compare(names[i], summary[names[i]], names[j], summary[names[j]]) for i in range(len(names)) for j in range(i + 1, len(names))]
    (out_dir / "summary.json").write_text(json.dumps({"runs": summary, "comparisons": comparisons}, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "report.md").write_text(render(summary, comparisons), encoding="utf-8")
    print(json.dumps({"runs": summary, "comparisons": comparisons}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
