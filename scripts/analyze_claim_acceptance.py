#!/usr/bin/env python3
import argparse
import ast
import json
import re
from collections import defaultdict


LEDGER_RE = re.compile(r"words=(\[.*?\]) \| raw=")


def load_chair_sentences(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("sentences", [])


def parse_dict_field(text, name):
    marker = f"{name}="
    start = text.find(marker)
    if start < 0:
        return {}
    start += len(marker)
    if start >= len(text) or text[start] != "{":
        return {}
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return ast.literal_eval(text[start:idx + 1])
    return {}


def parse_list_field(text, name):
    marker = f"{name}="
    start = text.find(marker)
    if start < 0:
        return []
    start += len(marker)
    if start >= len(text) or text[start] != "[":
        return []
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return ast.literal_eval(text[start:idx + 1])
    return []


def parse_claim_events(log_path):
    events = []
    current_ledger = set()
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "[Self Object Ledger]" in line:
                match = LEDGER_RE.search(line)
                if match:
                    current_ledger = set(ast.literal_eval(match.group(1)))
                continue
            if "[Claim Verify]" not in line:
                continue
            events.append({
                "ledger": set(current_ledger),
                "candidates": parse_list_field(line, "candidates"),
                "verdicts": parse_dict_field(line, "verdicts"),
                "yes": parse_dict_field(line, "yes"),
                "no": parse_dict_field(line, "no"),
                "cf_yes": parse_dict_field(line, "cf_yes"),
                "cf_no": parse_dict_field(line, "cf_no"),
                "cf_reject": set(parse_list_field(line, "cf_reject")),
                "clip_risks": parse_dict_field(line, "clip_risks"),
                "clip_veto": set(parse_list_field(line, "clip_veto")),
                "knockoff": parse_dict_field(line, "knockoff"),
                "knockoff_veto": set(parse_list_field(line, "knockoff_veto")),
                "seq_budget": parse_dict_field(line, "seq_budget"),
                "seq_reject": set(parse_list_field(line, "seq_reject")),
            })
    return events


def flatten_words(value):
    words = []
    if isinstance(value, (list, tuple, set)):
        for item in value:
            words.extend(flatten_words(item))
    elif value is not None:
        words.append(str(value))
    return words


def summarize(rows):
    groups = defaultdict(lambda: {"n": 0, "hall": 0, "gt": 0, "veto": 0})
    for row in rows:
        yes = row["yes_count"]
        risk = row["clip_risk"]
        risk_bin = "none" if risk is None else f"{int(risk * 20) / 20:.2f}"
        key = (
            "ledger" if row["ledger_supported"] else "missing",
            yes,
            risk_bin,
        )
        groups[key]["n"] += 1
        groups[key]["hall"] += int(row["hallucinated"])
        groups[key]["gt"] += int(row["grounded"])
        groups[key]["veto"] += int(row["clip_veto"])
    return [
        {
            "ledger": key[0],
            "yes_count": key[1],
            "clip_risk_bin": key[2],
            "n": val["n"],
            "hallucinated": val["hall"],
            "grounded": val["gt"],
            "clip_veto": val["veto"],
            "hall_rate": round(val["hall"] / val["n"], 4) if val["n"] else 0.0,
        }
        for key, val in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], item[0][2]))
    ]


def summarize_by_lift(rows):
    groups = defaultdict(lambda: {"n": 0, "hall": 0, "gt": 0, "cf_reject": 0, "knockoff_veto": 0, "seq_reject": 0})
    for row in rows:
        yes_lift = row["yes_count"] - row["cf_yes_count"]
        key = (
            "ledger" if row["ledger_supported"] else "missing",
            yes_lift,
            row.get("seq_accepted"),
        )
        groups[key]["n"] += 1
        groups[key]["hall"] += int(row["hallucinated"])
        groups[key]["gt"] += int(row["grounded"])
        groups[key]["cf_reject"] += int(row["cf_reject"])
        groups[key]["knockoff_veto"] += int(row["knockoff_veto"])
        groups[key]["seq_reject"] += int(row["seq_reject"])
    return [
        {
            "ledger": key[0],
            "yes_lift": key[1],
            "seq_accepted": key[2],
            "n": val["n"],
            "hallucinated": val["hall"],
            "grounded": val["gt"],
            "cf_reject": val["cf_reject"],
            "knockoff_veto": val["knockoff_veto"],
            "seq_reject": val["seq_reject"],
            "hall_rate": round(val["hall"] / val["n"], 4) if val["n"] else 0.0,
        }
        for key, val in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1], str(item[0][2])))
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--chair_result", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    events = parse_claim_events(args.log)
    sentences = load_chair_sentences(args.chair_result)
    rows = []
    for idx, event in enumerate(events[:len(sentences)]):
        sent = sentences[idx]
        hallucinated = set(flatten_words(sent.get("mscoco_hallucinated_words", [])))
        gt_words = set(flatten_words(sent.get("mscoco_gt_words", [])))
        generated = set(flatten_words(sent.get("mscoco_generated_words", [])))
        for word in event["candidates"]:
            seq_info = event["seq_budget"].get(word, {})
            knockoff_info = event["knockoff"].get(word, {})
            rows.append({
                "sample_index": idx,
                "image_id": sent.get("image_id"),
                "word": word,
                "generated": word in generated,
                "grounded": word in gt_words,
                "hallucinated": word in hallucinated,
                "ledger_supported": word in event["ledger"],
                "yes_count": int(event["yes"].get(word, 0)),
                "no_count": int(event["no"].get(word, 0)),
                "cf_yes_count": int(event["cf_yes"].get(word, 0)),
                "cf_no_count": int(event["cf_no"].get(word, 0)),
                "clip_risk": event["clip_risks"].get(word),
                "verdict": event["verdicts"].get(word),
                "cf_reject": word in event["cf_reject"],
                "clip_veto": word in event["clip_veto"],
                "knockoff_veto": word in event["knockoff_veto"],
                "knockoff_margin": knockoff_info.get("margin") if isinstance(knockoff_info, dict) else None,
                "knockoff_best": knockoff_info.get("best_knockoff") if isinstance(knockoff_info, dict) else None,
                "knockoff_best_risk": knockoff_info.get("best_knockoff_risk") if isinstance(knockoff_info, dict) else None,
                "seq_reject": word in event["seq_reject"],
                "seq_rank": seq_info.get("rank") if isinstance(seq_info, dict) else None,
                "seq_cost": seq_info.get("cost") if isinstance(seq_info, dict) else None,
                "seq_accepted": seq_info.get("accepted") if isinstance(seq_info, dict) else None,
            })

    out = {
        "log": args.log,
        "chair_result": args.chair_result,
        "num_events": len(events),
        "num_sentences": len(sentences),
        "num_claim_rows": len(rows),
        "summary": summarize(rows),
        "summary_by_lift": summarize_by_lift(rows),
        "rows": rows,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({
        "num_events": len(events),
        "num_sentences": len(sentences),
        "num_claim_rows": len(rows),
        "out": args.out,
    }, indent=2))


if __name__ == "__main__":
    main()
