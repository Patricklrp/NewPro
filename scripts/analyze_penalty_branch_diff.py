#!/usr/bin/env python3
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def pct(num, den):
    return round(100.0 * num / den, 3) if den else 0.0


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


def load_result(path):
    data = json.load(open(path, "r", encoding="utf-8"))
    return {int(row["image_id"]): row for row in data.get("sentences", [])}, data.get("overall_metrics", {})


def first_diff(a_words, b_words):
    n = min(len(a_words), len(b_words))
    for i in range(n):
        if a_words[i] != b_words[i]:
            return i
    if len(a_words) != len(b_words):
        return n
    return None


def object_positions(sentence):
    gt = set(str(w).lower() for w in sentence.get("mscoco_gt_words", []) or [])
    hall = set(flat_hall_words(sentence))
    vocab = gt | hall
    positions = []
    hall_positions = []
    for i, word in enumerate(str(w).lower() for w in sentence.get("words", []) or []):
        if word in vocab:
            positions.append(i)
            if word in hall and word not in gt:
                hall_positions.append(i)
    return positions, hall_positions


def summarize_pair(base_path, cand_path, base_name, cand_name):
    base, base_metrics = load_result(base_path)
    cand, cand_metrics = load_result(cand_path)
    ids = sorted(set(base) & set(cand))
    rows = []
    transitions = Counter()
    removed_hall = Counter()
    added_hall = Counter()
    fixed_first_diff = []
    regressed_first_diff = []
    fixed_hall_after_diff = 0
    fixed_with_diff_and_hall = 0
    regressed_hall_after_diff = 0
    regressed_with_diff_and_hall = 0
    object_delta_by_transition = defaultdict(list)
    hall_delta_by_transition = defaultdict(list)

    for image_id in ids:
        b = base[image_id]
        c = cand[image_id]
        b_hall_list = flat_hall_words(b)
        c_hall_list = flat_hall_words(c)
        b_hall = set(b_hall_list)
        c_hall = set(c_hall_list)
        b_has = bool(b_hall_list)
        c_has = bool(c_hall_list)
        if b_has and not c_has:
            transition = "hall_to_clean"
        elif not b_has and c_has:
            transition = "clean_to_hall"
        elif b_has and c_has:
            transition = "hall_to_hall"
        else:
            transition = "clean_to_clean"
        transitions[transition] += 1

        b_obj_pos, b_hall_pos = object_positions(b)
        c_obj_pos, c_hall_pos = object_positions(c)
        diff = first_diff(b.get("words", []), c.get("words", []))
        removed_hall.update(b_hall - c_hall)
        added_hall.update(c_hall - b_hall)
        object_delta_by_transition[transition].append(len(c_obj_pos) - len(b_obj_pos))
        hall_delta_by_transition[transition].append(len(c_hall_pos) - len(b_hall_pos))

        if transition == "hall_to_clean" and diff is not None:
            fixed_first_diff.append(diff)
            if b_hall_pos:
                fixed_with_diff_and_hall += 1
                if min(b_hall_pos) >= diff:
                    fixed_hall_after_diff += 1
        if transition == "clean_to_hall" and diff is not None:
            regressed_first_diff.append(diff)
            if c_hall_pos:
                regressed_with_diff_and_hall += 1
                if min(c_hall_pos) >= diff:
                    regressed_hall_after_diff += 1

        rows.append(
            {
                "image_id": image_id,
                "transition": transition,
                "first_diff": diff,
                "base_hall": sorted(b_hall),
                "cand_hall": sorted(c_hall),
                "base_objects": len(b_obj_pos),
                "cand_objects": len(c_obj_pos),
                "base_hall_objects": len(b_hall_pos),
                "cand_hall_objects": len(c_hall_pos),
                "base_caption": b.get("caption", ""),
                "cand_caption": c.get("caption", ""),
            }
        )

    def transition_stats(name):
        return {
            "n": transitions[name],
            "mean_object_delta": mean(object_delta_by_transition[name]),
            "mean_hall_object_delta": mean(hall_delta_by_transition[name]),
        }

    summary = {
        "base": {"name": base_name, "path": str(base_path), "metrics": base_metrics},
        "candidate": {"name": cand_name, "path": str(cand_path), "metrics": cand_metrics},
        "matched_images": len(ids),
        "transitions": dict(transitions),
        "transition_rates": {k: pct(v, len(ids)) for k, v in transitions.items()},
        "transition_stats": {k: transition_stats(k) for k in ["hall_to_clean", "clean_to_hall", "hall_to_hall", "clean_to_clean"]},
        "removed_hallucinations_top": removed_hall.most_common(20),
        "added_hallucinations_top": added_hall.most_common(20),
        "fixed_first_diff_mean": mean(fixed_first_diff),
        "regressed_first_diff_mean": mean(regressed_first_diff),
        "fixed_base_hall_after_first_diff_rate": pct(fixed_hall_after_diff, fixed_with_diff_and_hall),
        "regressed_cand_hall_after_first_diff_rate": pct(regressed_hall_after_diff, regressed_with_diff_and_hall),
        "examples": {
            "fixed": [r for r in rows if r["transition"] == "hall_to_clean"][:8],
            "regressed": [r for r in rows if r["transition"] == "clean_to_hall"][:8],
            "hall_to_hall": [r for r in rows if r["transition"] == "hall_to_hall"][:8],
        },
    }
    return summary, rows


def render(summary):
    b = summary["base"]
    c = summary["candidate"]
    lines = ["# Penalty Branch Difference Analysis\n\n"]
    lines.append("目标：同图比较 no-penalty baseline 与 penalty run，观察 penalty 是简单少说物体，还是在 hallucinated object 分支出现前改变了解码轨迹。\n\n")
    lines.append(f"## Pair: {b['name']} -> {c['name']}\n")
    lines.append(f"- Baseline metrics: {b['metrics']}\n")
    lines.append(f"- Candidate metrics: {c['metrics']}\n")
    lines.append(f"- Matched images: {summary['matched_images']}\n")
    lines.append(f"- Transitions: {summary['transitions']}\n")
    lines.append(f"- Transition rates: {summary['transition_rates']}\n")
    lines.append(f"- Transition stats: {summary['transition_stats']}\n")
    lines.append(f"- Fixed first-diff mean: {summary['fixed_first_diff_mean']}; regressed first-diff mean: {summary['regressed_first_diff_mean']}\n")
    lines.append(f"- In fixed cases, baseline first hallucinated object appears after/at the first caption divergence in {summary['fixed_base_hall_after_first_diff_rate']}% cases.\n")
    lines.append(f"- In regressed cases, candidate first hallucinated object appears after/at the first caption divergence in {summary['regressed_cand_hall_after_first_diff_rate']}% cases.\n")
    lines.append(f"- Removed hallucinations top: {summary['removed_hallucinations_top'][:12]}\n")
    lines.append(f"- Added hallucinations top: {summary['added_hallucinations_top'][:12]}\n\n")
    lines.append("## Mechanism Reading\n")
    lines.append("- 如果 hall_to_clean 明显多于 clean_to_hall，且 fixed case 的 first-diff 早于原 hallucination 位置，说明 penalty 在错误 object 出现前改变了轨迹，而不是事后少生成。\n")
    lines.append("- 如果 mean object delta 接近 0，但 mean hall delta 明显为负，说明它更像 commitment friction，而不是 object recall suppression。\n")
    lines.append("- 如果 removed hallucinations 集中在高共现/上下文先验物体，说明 penalty 主要抑制语言先验补全，而不是提升视觉 grounding 本身。\n")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--base-name", default="baseline")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--out-dir", default="analysis/penalty_branch_diff")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary, rows = summarize_pair(Path(args.base), Path(args.candidate), args.base_name, args.candidate_name)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "rows.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(render(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
