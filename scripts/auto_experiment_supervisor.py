#!/usr/bin/env python3
import argparse
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "experiment_iteration_log.md"
STATE_PATH = ROOT / "logs" / "auto_iter" / "auto_experiment_supervisor_state.json"
SUPERVISOR_LOG = ROOT / "logs" / "auto_iter" / "auto_experiment_supervisor_events.log"
LOCK_PATH = ROOT / "logs" / "auto_iter" / "auto_experiment_supervisor.lock"

COFI = {
    "chair_chairs": 18.1,
    "chair_chairi": 6.1,
    "pope_random_acc": 90.33,
    "pope_popular_acc": 87.67,
    "pope_adversarial_acc": 81.67,
}


UNIFIED_CANDIDATES = [
    {
        "tag": "unified_eclb_mgate_a38_thr078_tau08",
        "exp": 185,
        "reason": "统一 ECLB：CHAIR noun margin gate + POPE clip_linear_margin_gate，先用 POPE 上最稳的 a38/thr0.78，并把两边 margin tau 统一到 0.8。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "margin_gate",
            "NOUN_BASE_MSE": "0.02",
            "MARGIN_TAU": "0.8",
            "MARGIN_TEMP": "0.3",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear_margin_gate",
            "YES_NO_BIAS": "38",
            "YES_NO_CLIP_THRESHOLD": "0.78",
            "YES_NO_MARGIN_TAU": "0.8",
            "YES_NO_MARGIN_TEMP": "0.3",
        },
    },
    {
        "tag": "unified_eclb_mgate_a30_thr073_tau08",
        "exp": 186,
        "reason": "统一 ECLB 的低强度版本：降低 POPE barrier，优先观察是否恢复 random/popular recall，同时保持 adversarial 优势。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "margin_gate",
            "NOUN_BASE_MSE": "0.02",
            "MARGIN_TAU": "0.8",
            "MARGIN_TEMP": "0.3",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear_margin_gate",
            "YES_NO_BIAS": "29.5",
            "YES_NO_CLIP_THRESHOLD": "0.73",
            "YES_NO_MARGIN_TAU": "0.8",
            "YES_NO_MARGIN_TEMP": "0.3",
        },
    },
    {
        "tag": "unified_selective_evidence_gate_a38_thr078",
        "exp": 187,
        "reason": "跨方向 selective/OOD risk-control 候选：CHAIR noun 只在 CLIP 视觉证据弱时加轻微 friction；POPE 用同一 CLIP evidence 控制 Yes commitment，验证 constant penalty 背后是否是低证据 object commitment friction。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "clip_gate",
            "NOUN_BASE_MSE": "0.02",
            "NOUN_CLIP_THRESHOLD": "0.78",
            "NOUN_CLIP_TEMP": "0.03",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear",
            "YES_NO_BIAS": "38",
            "YES_NO_CLIP_THRESHOLD": "0.78",
        },
    },
    {
        "tag": "unified_selective_evidence_mgate_a38_thr078",
        "exp": 188,
        "reason": "selective evidence + uncertainty gate：在 CLIP 低证据基础上再乘语言低 margin gate，检验是否能保留 fixed penalty 的平滑 friction，同时减少过度压制真实 object。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "clip_margin_gate",
            "NOUN_BASE_MSE": "0.02",
            "MARGIN_TAU": "1.0",
            "MARGIN_TEMP": "0.4",
            "NOUN_CLIP_THRESHOLD": "0.78",
            "NOUN_CLIP_TEMP": "0.03",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear_margin_gate",
            "YES_NO_BIAS": "38",
            "YES_NO_CLIP_THRESHOLD": "0.78",
            "YES_NO_MARGIN_TAU": "1.0",
            "YES_NO_MARGIN_TEMP": "0.4",
        },
    },
    {
        "tag": "unified_constnoun_cliplinear_a38_thr078_exp190",
        "exp": 190,
        "reason": "保底统一组合：保留 CHAIR 上已验证有效的 constant noun friction，同时用 POPE 上最稳的 CLIP-linear yes/no evidence correction，验证两者是否能作为统一 object commitment baseline。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "none",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear",
            "YES_NO_BIAS": "38",
            "YES_NO_CLIP_THRESHOLD": "0.78",
        },
    },
    {
        "tag": "unified_constnoun_cliplinear_a30_thr073_exp191",
        "exp": 191,
        "reason": "低强度统一组合：保留 constant noun friction，POPE 用较弱 CLIP-linear correction，检验能否恢复 random/popular recall 和 yes_ratio。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "none",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear",
            "YES_NO_BIAS": "29.5",
            "YES_NO_CLIP_THRESHOLD": "0.73",
        },
    },
    {
        "tag": "unified_hybrid_floor_evidence_a38_thr078_exp194",
        "exp": 194,
        "reason": "Hybrid Floor + Evidence Amplification：保留 constant penalty 的全局轻阻尼，同时只对低视觉证据 noun 额外加压，用于检验 pure clip_gate 失败是否源于丢掉 floor。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DYNAMIC": "hybrid_clip_gate",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_CLIP_THRESHOLD": "0.78",
            "NOUN_CLIP_TEMP": "0.04",
            "NOUN_FLOOR_DELTA": "-0.01",
            "NOUN_CLIP_EXTRA_DELTA": "-0.01",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear",
            "YES_NO_BIAS": "38",
            "YES_NO_CLIP_THRESHOLD": "0.78",
        },
    },
    {
        "tag": "unified_constnoun_cliplinear_a38_thr078_exp195_rerun",
        "exp": 195,
        "reason": "补跑 exp190 的完整统一 baseline：exp190 因 launcher 中断只得到 CHAIR，需重新获得 constant noun friction + CLIP-linear a38/thr0.78 在三套 POPE 上的统一结果。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "none",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear",
            "YES_NO_BIAS": "38",
            "YES_NO_CLIP_THRESHOLD": "0.78",
        },
    },
    {
        "tag": "unified_seq_rollback_constnoun_cliplinear_exp192",
        "exp": 192,
        "reason": "序贯证据/回滚机制：高 CLIP-risk noun phrase 触发一次轻量 rollback+ban，模拟 selective/SPRT 式 object commitment 延迟，同时 POPE 仍用同一 CLIP evidence correction。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "RISK_METRIC": "clip",
            "RISK_THRESHOLD": "0.80",
            "ENABLE_NP_CACHE": "False",
            "ENABLE_PHRASE_ROLLBACK": "True",
            "PHRASE_ROLLBACK_MAX": "1",
            "PHRASE_ROLLBACK_BAN_STEPS": "2",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "none",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear",
            "YES_NO_BIAS": "24",
            "YES_NO_CLIP_THRESHOLD": "0.76",
        },
    },
    {
        "tag": "unified_late_friction_cliplinear_exp193",
        "exp": 193,
        "reason": "机制假设验证：CHAIR hallucination 更多来自 later object elaboration，因此只对第 N 个之后的 noun commitment 施加 friction；POPE 仍使用 CLIP-linear object evidence correction。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "later_object",
            "LATER_OBJECT_START_AFTER": "2",
            "LATER_OBJECT_SCALE": "1.5",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear",
            "YES_NO_BIAS": "24",
            "YES_NO_CLIP_THRESHOLD": "0.76",
        },
    },
    {
        "tag": "unified_signed_uncertainty_cliplinear_exp196",
        "exp": 196,
        "reason": "Signed uncertainty gate：只在模型已经偏 yes、但 yes/no margin 不稳且 CLIP 证据弱时把 yes 往 no 推，避免 exp191 的 recall 坍塌，同时保留 exp195 的 FP 抑制方向。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "none",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear_signed_margin_gate",
            "YES_NO_BIAS": "26",
            "YES_NO_CLIP_THRESHOLD": "0.76",
            "YES_NO_MARGIN_TAU": "2.0",
            "YES_NO_MARGIN_TEMP": "0.6",
        },
    },
    {
        "tag": "unified_floor_late_hazard_signed_exp197",
        "exp": 197,
        "reason": "Constant floor + later hazard：exp193 证明纯 later 会丢掉早期轻阻尼并使 CHAIRs 反弹，因此保留 constant floor，只在后续 object elaboration 阶段额外增加 commitment cost。",
        "env": {
            "CHAIR_SAMPLES": "500",
            "ENABLE_NOUN_PENALTY": "True",
            "NOUN_DELTA": "-0.02",
            "NOUN_TOPK": "4",
            "NOUN_ROLES": "noun",
            "NOUN_SCHEDULE": "constant",
            "NOUN_DYNAMIC": "floor_later_object",
            "LATER_OBJECT_START_AFTER": "2",
            "LATER_OBJECT_SCALE": "1.25",
            "SD_LAMBDA": "0.0",
            "SD_SCORE_NORM": "raw",
            "ENABLE_YES_NO_BIAS": "True",
            "YES_NO_BIAS_MODE": "clip_linear_signed_margin_gate",
            "YES_NO_BIAS": "26",
            "YES_NO_CLIP_THRESHOLD": "0.76",
            "YES_NO_MARGIN_TAU": "2.0",
            "YES_NO_MARGIN_TEMP": "0.6",
        },
    },
]


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run(cmd, check=False):
    return subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=check,
    ).stdout


def log_event(message):
    SUPERVISOR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SUPERVISOR_LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{now()}] {message}\n")


def acquire_lock():
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_file = LOCK_PATH.open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log_event("another supervisor is already running; exiting")
        sys.exit(0)
    return lock_file


def load_state():
    if not STATE_PATH.exists():
        return {"seen_summaries": [], "launched_tags": [], "launches": []}
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"seen_summaries": [], "launched_tags": [], "launches": []}


def save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def active_experiment_processes():
    out = run(["bash", "-lc", "ps -u \"$USER\" -o pid,etime,cmd"])
    active = []
    patterns = ("chair_eval_llava", "pope_eval_llava", "run_chair_candidate", "run_pope_candidate", "run_chair_pope_candidate", "torchrun")
    for line in out.splitlines():
        if "auto_experiment_supervisor.py" in line:
            continue
        if any(p in line for p in patterns):
            active.append(line.strip())
    return active


def active_experiment_jobs():
    out = run(["bash", "-lc", "ps -u \"$USER\" -o pid,etime,cmd"])
    active = []
    patterns = ("bash scripts/run_chair_candidate.sh", "bash scripts/run_pope_candidate.sh", "bash scripts/run_chair_pope_candidate.sh")
    for line in out.splitlines():
        if any(p in line for p in patterns):
            active.append(line.strip())
    return active


def gpu_stats():
    out = run([
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    stats = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx, used, total, util = map(int, parts)
        stats.append({"idx": idx, "used": used, "total": total, "free": total - used, "util": util})
    return stats


def choose_gpu(min_free_mb):
    stats = gpu_stats()
    by_idx = {g["idx"]: g for g in stats}
    for idx in (1, 0, 2, 3):
        g = by_idx.get(idx)
        if g and g["free"] >= min_free_mb and g["util"] <= 20:
            return idx, g
    for idx in (1, 0, 2, 3):
        g = by_idx.get(idx)
        if g and g["free"] >= min_free_mb:
            return idx, g
    return None, None


def parse_run_info(run_dir):
    info = {}
    path = run_dir / "run.info"
    if not path.exists():
        return info
    for line in path.read_text(errors="ignore").splitlines():
        for key, value in re.findall(r"([A-Za-z0-9_]+)=([^ ]+)", line):
            info[key] = value
    return info


def maybe_finalize_missing_summaries():
    if active_experiment_processes():
        return
    for run_dir in sorted((ROOT / "logs" / "auto_iter").glob("*")):
        if not run_dir.is_dir() or not (run_dir / "run.info").exists() or (run_dir / "summary.json").exists():
            continue
        info = parse_run_info(run_dir)
        chair_result = ""
        exp = info.get("exp")
        if exp:
            candidate = ROOT / "chair_results" / "llava-v1.5-7b" / f"exp_{int(exp):03d}_result.jsonl"
            if candidate.exists() and candidate.stat().st_size > 0:
                chair_result = str(candidate.relative_to(ROOT))
        has_pope_log = any(run_dir.glob("pope_*.log"))
        if not chair_result and not has_pope_log:
            continue
        out = run([
            "python3",
            "scripts/summarize_chair_pope.py",
            "--run_dir",
            str(run_dir.relative_to(ROOT)),
            "--chair_result",
            chair_result,
            "--out",
            str((run_dir / "summary.json").relative_to(ROOT)),
        ])
        (run_dir / "summary.txt").write_text(out, encoding="utf-8")
        log_event(f"finalized summary for {run_dir.relative_to(ROOT)}")


def verdict_text(summary):
    chair = summary.get("chair") or {}
    pope = summary.get("pope") or {}
    lines = []
    if chair:
        lines.append(
            f"CHAIR: CHAIRs={chair.get('CHAIRs')} ({'过' if chair.get('CHAIRs', 999) < COFI['chair_chairs'] else '未过'}), "
            f"CHAIRi={chair.get('CHAIRi')} ({'过' if chair.get('CHAIRi', 999) <= COFI['chair_chairi'] else '未过'}), "
            f"Recall={chair.get('Recall')}, Length={chair.get('Length')}."
        )
    for split in ("random", "popular", "adversarial"):
        m = pope.get(split)
        if not m:
            continue
        target = COFI[f"pope_{split}_acc"]
        lines.append(
            f"POPE {split}: acc={m.get('acc')} ({'过' if m.get('acc', -1) > target else '未过'}), "
            f"precision={m.get('precision')}, recall={m.get('recall')}, yes_ratio={m.get('yes_ratio')}."
        )
    verdict = summary.get("verdict") or {}
    all_known = [
        "chair_chairs_beats_cofi",
        "chair_chairi_beats_cofi",
        "pope_random_acc_beats_cofi",
        "pope_popular_acc_beats_cofi",
        "pope_adversarial_acc_beats_cofi",
    ]
    known = [verdict[k] for k in all_known if k in verdict]
    if known and all(known) and len(known) == len(all_known):
        conclusion = "结论：当前统一配置已经全指标超过 CoFi，应进入复跑、消融和机制分析阶段。"
    elif pope and any((pope.get(s, {}).get("recall", 100) < 85) for s in pope):
        conclusion = "结论：POPE recall/yes_ratio 被压低，barrier 偏强；下一步优先降低 yes/no bias 或提高 gate 温度。"
    elif chair and chair.get("CHAIRi", 999) > COFI["chair_chairi"]:
        conclusion = "结论：CHAIRi 仍未过线，caption 中 object-level token 控制还不够细；下一步优先调 noun margin gate，而不是加 SD uncond。"
    else:
        conclusion = "结论：结果有局部收益但未形成全指标突破；继续在统一 evidence+uncertainty gate 上迭代。"
    lines.append(conclusion)
    return "\n".join(lines)


def append_new_conclusions(state):
    summary_paths = sorted(
        (ROOT / "logs" / "auto_iter").glob("*/summary.json"),
        key=lambda p: p.stat().st_mtime,
    )
    seen = set(state.get("seen_summaries", []))
    new_paths = [p for p in summary_paths if str(p.relative_to(ROOT)) not in seen]
    if not new_paths:
        return
    DOC.parent.mkdir(parents=True, exist_ok=True)
    with DOC.open("a", encoding="utf-8") as f:
        for path in new_paths:
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                log_event(f"failed to load summary {path}: {exc}")
                continue
            rel = str(path.relative_to(ROOT))
            run_dir = str(path.parent.relative_to(ROOT))
            info = parse_run_info(path.parent)
            f.write(f"\n## Auto Conclusion - {now()}\n")
            f.write(f"- Run: `{run_dir}`\n")
            if info:
                compact = ", ".join(f"{k}={v}" for k, v in info.items() if k in {
                    "tag", "gpu", "exp", "NOUN_DYNAMIC", "NOUN_BASE_MSE", "MARGIN_TAU", "MARGIN_TEMP",
                    "YES_NO_BIAS", "YES_NO_CLIP_THRESHOLD", "YES_NO_BIAS_MODE", "YES_NO_MARGIN_TAU", "YES_NO_MARGIN_TEMP",
                })
                if compact:
                    f.write(f"- Config: {compact}\n")
            f.write(verdict_text(summary) + "\n")
            seen.add(rel)
            log_event(f"analyzed {rel}")
    state["seen_summaries"] = sorted(seen)


def next_candidate(state):
    launched = set(state.get("launched_tags", []))
    for candidate in UNIFIED_CANDIDATES:
        if candidate["tag"] not in launched:
            return candidate
    return None


def launch_candidate(candidate, gpu):
    env = os.environ.copy()
    env.update(candidate["env"])
    env["GPU"] = str(gpu)
    env["EXP"] = str(candidate["exp"])
    log_path = ROOT / "logs" / "auto_iter" / f"{candidate['tag']}.launcher.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_file:
        proc = subprocess.Popen(
            ["bash", "scripts/run_chair_pope_candidate.sh", candidate["tag"]],
            cwd=ROOT,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return proc.pid, log_path


def maybe_launch_next(state, min_free_mb, max_concurrent, no_launch=False):
    if no_launch:
        return
    active_jobs = active_experiment_jobs()
    if len(active_jobs) >= max_concurrent:
        log_event(f"not launching; active top-level experiment jobs={len(active_jobs)} >= max_concurrent={max_concurrent}")
        return
    candidate = next_candidate(state)
    if candidate is None:
        log_event("no remaining unified candidates to launch")
        return
    cooldown = int(state.get("launch_cooldown_sec", 0) or 0)
    last_launch_ts = float(state.get("last_launch_ts", 0.0) or 0.0)
    if cooldown > 0 and time.time() - last_launch_ts < cooldown:
        remain = int(cooldown - (time.time() - last_launch_ts))
        log_event(f"queue waiting; next={candidate['tag']} cooldown_remaining={max(0, remain)}s")
        return
    gpu, stat = choose_gpu(min_free_mb)
    if gpu is None:
        queued = len(UNIFIED_CANDIDATES) - len(set(state.get("launched_tags", [])))
        log_event(f"queue waiting; next={candidate['tag']} queued={queued}, no GPU has >= {min_free_mb} MB free")
        return
    pid, log_path = launch_candidate(candidate, gpu)
    state["last_launch_ts"] = time.time()
    state.setdefault("launched_tags", []).append(candidate["tag"])
    state.setdefault("launches", []).append({
        "time": now(),
        "tag": candidate["tag"],
        "pid": pid,
        "gpu": gpu,
        "gpu_free_mb": stat["free"],
        "exp": candidate["exp"],
        "reason": candidate["reason"],
        "launcher_log": str(log_path.relative_to(ROOT)),
    })
    with DOC.open("a", encoding="utf-8") as f:
        f.write(f"\n## Auto Launch - {now()}\n")
        f.write(f"- Tag: `{candidate['tag']}`\n")
        f.write(f"- GPU: `{gpu}`，free={stat['free']}MB，优先规则已检查 GPU=1。\n")
        f.write(f"- Reason: {candidate['reason']}\n")
        f.write(f"- Launcher log: `{log_path.relative_to(ROOT)}`\n")
    log_event(f"launched {candidate['tag']} on gpu={gpu}, pid={pid}")


def supervise_once(args):
    state = load_state()
    maybe_finalize_missing_summaries()
    append_new_conclusions(state)
    maybe_launch_next(state, min_free_mb=args.min_free_mb, max_concurrent=args.max_concurrent, no_launch=args.no_launch)
    save_state(state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=600)
    parser.add_argument("--min-free-mb", type=int, default=18000)
    parser.add_argument("--max-concurrent", type=int, default=1)
    parser.add_argument("--launch-cooldown-sec", type=int, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-launch", action="store_true")
    args = parser.parse_args()
    lock_file = acquire_lock()
    state = load_state()
    state["launch_cooldown_sec"] = args.launch_cooldown_sec
    save_state(state)

    log_event(
        f"supervisor started interval={args.interval}s min_free_mb={args.min_free_mb} "
        f"max_concurrent={args.max_concurrent} launch_cooldown_sec={args.launch_cooldown_sec} no_launch={args.no_launch}"
    )
    while True:
        try:
            supervise_once(args)
        except Exception as exc:
            log_event(f"supervisor error: {exc}")
        if args.once:
            break
        time.sleep(max(30, args.interval))
    lock_file.close()


if __name__ == "__main__":
    main()
