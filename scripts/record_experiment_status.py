#!/usr/bin/env python3
import argparse
import datetime as dt
import json
import os
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOC = ROOT / "docs" / "experiment_iteration_log.md"


def run(cmd):
    try:
        return subprocess.check_output(cmd, cwd=ROOT, text=True, stderr=subprocess.STDOUT)
    except Exception as exc:
        return f"<command failed: {' '.join(cmd)}: {exc}>"


def tail_text(path, limit=200_000):
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
        return ""
    if len(data) > limit:
        data = data[-limit:]
    return data.decode("utf-8", errors="ignore")


def parse_chair_log(path):
    text = tail_text(path)
    progress = re.findall(r"\[Progress\]\s+(\d+)/(\d+).*?ETA\s+([0-9:]+)", text)
    timing = re.findall(
        r"\[Timing\]\s+sample=(\d+),\s+image_id=([^,]+),\s+total=([0-9.]+)s.*?ETA\s+([0-9:]+)",
        text,
    )
    result = {
        "path": str(path.relative_to(ROOT)),
        "progress": progress[-1] if progress else None,
        "timing": timing[-1] if timing else None,
    }
    return result


def parse_pope_log(path):
    text = tail_text(path)
    metrics = re.findall(
        r"acc: ([0-9.]+), precision: ([0-9.]+), recall: ([0-9.]+), f1: ([0-9.]+), yes_ratio: ([0-9.]+)",
        text,
    )
    split = None
    split_match = re.search(r"coco_pope_(random|popular|adversarial)\.json", text)
    if split_match:
        split = split_match.group(1)
    sample_match = re.findall(r"\[Timing\]\s+sample=(\d+),", text)
    return {
        "path": str(path.relative_to(ROOT)),
        "split": split,
        "samples": int(sample_match[-1]) if sample_match else len(metrics),
        "metrics": metrics[-1] if metrics else None,
    }


def latest_files(pattern, hours=12, limit=8):
    cutoff = dt.datetime.now().timestamp() - hours * 3600
    files = [p for p in ROOT.glob(pattern) if p.is_file() and p.stat().st_mtime >= cutoff]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def load_recent_summaries(limit=8):
    summaries = []
    files = sorted(
        ROOT.glob("logs/auto_iter/*/summary.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:limit]
    for path in files:
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        summaries.append((path, data))
    return summaries


def format_status():
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [f"\n## Auto Status - {now}\n"]

    lines.append("### GPU\n")
    gpu = run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]).strip()
    lines.append("```text\n" + gpu + "\n```\n")

    lines.append("### Active Experiments\n")
    ps = run(["bash", "-lc", "ps -u \"$USER\" -o pid,etime,cmd | grep -Ei 'chair_eval_llava|pope_eval_llava|run_chair|run_pope|torchrun' | grep -v grep"]).strip()
    if ps:
        compact = []
        for line in ps.splitlines():
            compact.append(line[:260])
        lines.append("```text\n" + "\n".join(compact[:12]) + "\n```\n")
    else:
        lines.append("No active CHAIR/POPE experiment process detected.\n")

    lines.append("### In-Progress CHAIR Logs\n")
    chair_logs = latest_files("logs/chair/llava-v1.5-7b/*/log_*.txt", limit=4)
    if not chair_logs:
        lines.append("No recent CHAIR log found.\n")
    else:
        for path in chair_logs:
            parsed = parse_chair_log(path)
            if parsed["progress"]:
                cur, total, eta = parsed["progress"]
                lines.append(f"- `{parsed['path']}`: {cur}/{total}, ETA {eta}\n")
            elif parsed["timing"]:
                sample, image_id, total_s, eta = parsed["timing"]
                lines.append(f"- `{parsed['path']}`: sample {sample}, image {image_id}, {total_s}s, ETA {eta}\n")
            else:
                lines.append(f"- `{parsed['path']}`: no progress line parsed yet\n")

    lines.append("### In-Progress POPE Logs\n")
    pope_logs = latest_files("logs/pope/**/*.log", limit=6)
    if not pope_logs:
        lines.append("No recent POPE log found.\n")
    else:
        for path in pope_logs:
            parsed = parse_pope_log(path)
            if parsed["metrics"]:
                acc, precision, recall, f1, yes_ratio = parsed["metrics"]
                split = parsed["split"] or "unknown"
                lines.append(
                    f"- `{parsed['path']}` ({split}, sample {parsed['samples']}): "
                    f"acc {acc}, precision {precision}, recall {recall}, f1 {f1}, yes_ratio {yes_ratio}\n"
                )
            else:
                lines.append(f"- `{parsed['path']}`: no metric line parsed yet\n")

    lines.append("### Recent Final Summaries\n")
    summaries = load_recent_summaries(limit=6)
    if not summaries:
        lines.append("No summary.json found yet.\n")
    else:
        for path, data in summaries:
            chair = data.get("chair") or {}
            pope = data.get("pope") or {}
            verdict = data.get("verdict") or {}
            parts = []
            if chair:
                parts.append(
                    "CHAIR "
                    + ", ".join(f"{k}={v}" for k, v in chair.items())
                )
            if pope:
                parts.append(
                    "POPE "
                    + ", ".join(f"{split}_acc={vals.get('acc')}" for split, vals in pope.items())
                )
            if verdict:
                parts.append("verdict " + ", ".join(f"{k}={v}" for k, v in verdict.items()))
            lines.append(f"- `{path.relative_to(ROOT)}`: {'; '.join(parts) if parts else 'empty'}\n")

    return "".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc", default=str(DEFAULT_DOC))
    args = parser.parse_args()
    doc = Path(args.doc)
    doc.parent.mkdir(parents=True, exist_ok=True)
    with doc.open("a", encoding="utf-8") as f:
        f.write(format_status())
    print(doc)


if __name__ == "__main__":
    main()

