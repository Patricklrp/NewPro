#!/usr/bin/env bash
set -euo pipefail

cd /home/ciram25-liurp/DeGF_new

tag="${1:-chair_candidate}"
gpu="${GPU:-3}"
exp="${EXP:-182}"
export CUDA_VISIBLE_DEVICES="${gpu}"
export PYTHONUNBUFFERED=1

TORCHRUN_CMD="torchrun"
CONDA_BIN="${CONDA_BIN:-/home/ciram25-liurp/anaconda3/bin/conda}"
if [ "${CONDA_DEFAULT_ENV:-}" != "DeGF" ]; then
  if [ -x "${CONDA_BIN}" ]; then
    TORCHRUN_CMD="${CONDA_BIN} run -n DeGF torchrun"
  elif command -v conda >/dev/null 2>&1; then
    TORCHRUN_CMD="conda run -n DeGF torchrun"
  fi
fi

model_path="/home/ciram25-liurp/models/llava-v1.5-7b"
data_path="/home/ciram25-liurp/dataset/coco/val2014"
anno_path="/home/ciram25-liurp/dataset/coco/annotations/instances_val2014.json"
sd_model_path="${SD_MODEL_PATH:-/home/ciram25-liurp/models/stable-diffusion-v1-5}"
run_dir="logs/auto_iter/${tag}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${run_dir}"
chair_cache="${CHAIR_EVAL_CACHE:-${run_dir}/chair.pkl}"
if [ "${COPY_CHAIR_CACHE:-False}" = "True" ] && [ "${chair_cache}" != "chair.pkl" ] && [ -f "chair.pkl" ]; then
  cp chair.pkl "${chair_cache}"
fi

free_port() {
  python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()'
}

echo "run_dir=${run_dir}" | tee "${run_dir}/run.info"
echo "gpu=${gpu} exp=${exp} tag=${tag}" | tee -a "${run_dir}/run.info"
echo "CHAIR_EVAL_CACHE=${chair_cache}" | tee -a "${run_dir}/run.info"
echo "NOUN_DELTA=${NOUN_DELTA:--0.02} NOUN_TOPK=${NOUN_TOPK:-4} NOUN_ROLES=${NOUN_ROLES:-noun} NOUN_DYNAMIC=${NOUN_DYNAMIC:-none}" | tee -a "${run_dir}/run.info"
echo "NOUN_SCHEDULE=${NOUN_SCHEDULE:-constant} NOUN_PROGRESSIVE_START=${NOUN_PROGRESSIVE_START:-36.0} NOUN_PROGRESSIVE_TEMP=${NOUN_PROGRESSIVE_TEMP:-6.0} NOUN_PROGRESSIVE_MIN_SCALE=${NOUN_PROGRESSIVE_MIN_SCALE:-0.0} NOUN_PROGRESSIVE_MAX_SCALE=${NOUN_PROGRESSIVE_MAX_SCALE:-1.5} NOUN_PROGRESSIVE_OBJECT_SCALE=${NOUN_PROGRESSIVE_OBJECT_SCALE:-0.0}" | tee -a "${run_dir}/run.info"
echo "NOUN_CLIP_THRESHOLD=${NOUN_CLIP_THRESHOLD:-${YES_NO_CLIP_THRESHOLD:-0.78}} NOUN_CLIP_TEMP=${NOUN_CLIP_TEMP:-0.03} NOUN_CLIP_SCALE=${NOUN_CLIP_SCALE:-1.0} NOUN_CLIP_EXTRA_DELTA=${NOUN_CLIP_EXTRA_DELTA:--0.01}" | tee -a "${run_dir}/run.info"
echo "NOUN_PRIOR_WORDS=${NOUN_PRIOR_WORDS:-} NOUN_PRIOR_EXTRA_DELTA=${NOUN_PRIOR_EXTRA_DELTA:-0.0} NOUN_PRIOR_START_AFTER=${NOUN_PRIOR_START_AFTER:-0}" | tee -a "${run_dir}/run.info"
echo "NOUN_NOVEL_EXTRA_DELTA=${NOUN_NOVEL_EXTRA_DELTA:-0.0} NOUN_NOVEL_START_AFTER=${NOUN_NOVEL_START_AFTER:-0} NOUN_NOVEL_GATE_START=${NOUN_NOVEL_GATE_START:-} NOUN_NOVEL_GATE_TEMP=${NOUN_NOVEL_GATE_TEMP:-}" | tee -a "${run_dir}/run.info"
echo "LATER_OBJECT_START_AFTER=${LATER_OBJECT_START_AFTER:-1} LATER_OBJECT_SCALE=${LATER_OBJECT_SCALE:-1.0}" | tee -a "${run_dir}/run.info"
echo "OBJECT_DEFERRAL_DELTA=${OBJECT_DEFERRAL_DELTA:-25.0} OBJECT_DEFERRAL_RISK_THRESHOLD=${OBJECT_DEFERRAL_RISK_THRESHOLD:-0.25} OBJECT_DEFERRAL_TOPK=${OBJECT_DEFERRAL_TOPK:-1}" | tee -a "${run_dir}/run.info"
echo "ENABLE_YES_NO_BIAS=${ENABLE_YES_NO_BIAS:-False} YES_NO_BIAS=${YES_NO_BIAS:-0.0} YES_NO_BIAS_MODE=${YES_NO_BIAS_MODE:-constant} YES_NO_CLIP_THRESHOLD=${YES_NO_CLIP_THRESHOLD:-0.78} YES_NO_CLIP_SCALE=${YES_NO_CLIP_SCALE:-1.0} YES_NO_MARGIN_TAU=${YES_NO_MARGIN_TAU:-1.0} YES_NO_MARGIN_TEMP=${YES_NO_MARGIN_TEMP:-0.5}" | tee -a "${run_dir}/run.info"
echo "ADAPTIVE_STOP_MODE=${ADAPTIVE_STOP_MODE:-none} ADAPTIVE_STOP_MIN_STEPS=${ADAPTIVE_STOP_MIN_STEPS:-0} ADAPTIVE_STOP_MIN_NOUNS=${ADAPTIVE_STOP_MIN_NOUNS:-0} ADAPTIVE_STOP_MAX_STEPS=${ADAPTIVE_STOP_MAX_STEPS:-0} ADAPTIVE_STOP_NOUN_SLOPE=${ADAPTIVE_STOP_NOUN_SLOPE:-0.0} ADAPTIVE_STOP_MIN_CAP=${ADAPTIVE_STOP_MIN_CAP:-0}" | tee -a "${run_dir}/run.info"
echo "ENABLE_EOS_BIAS=${ENABLE_EOS_BIAS:-False} EOS_BIAS=${EOS_BIAS:-0.0} EOS_BIAS_START=${EOS_BIAS_START:-40.0} EOS_BIAS_TEMP=${EOS_BIAS_TEMP:-6.0} EOS_BIAS_MIN_NOUNS=${EOS_BIAS_MIN_NOUNS:-0} EOS_BIAS_OBJECT_SCALE=${EOS_BIAS_OBJECT_SCALE:-0.0}" | tee -a "${run_dir}/run.info"
echo "ENABLE_ATTENTION_DIAGNOSTIC=${ENABLE_ATTENTION_DIAGNOSTIC:-False} ATTENTION_DIAGNOSTIC_PATH=${ATTENTION_DIAGNOSTIC_PATH:-${run_dir}/attention_diagnostic.jsonl}" | tee -a "${run_dir}/run.info"
echo "CLIP_LOCAL_VERIFY=${CLIP_LOCAL_VERIFY:-False} CLIP_LOCAL_GRID=${CLIP_LOCAL_GRID:-2} CLIP_LOCAL_INCLUDE_CENTER=${CLIP_LOCAL_INCLUDE_CENTER:-True}" | tee -a "${run_dir}/run.info"
echo "CLIP_EVIDENCE_PROMPT=${CLIP_EVIDENCE_PROMPT:-False} CLIP_EVIDENCE_THRESHOLD=${CLIP_EVIDENCE_THRESHOLD:-0.72} CLIP_EVIDENCE_MAX_OBJECTS=${CLIP_EVIDENCE_MAX_OBJECTS:-8} CLIP_EVIDENCE_LOCAL=${CLIP_EVIDENCE_LOCAL:-True}" | tee -a "${run_dir}/run.info"
echo "CLAIM_RESCUE_CLIP_EVIDENCE=${CLAIM_RESCUE_CLIP_EVIDENCE:-False} CLAIM_RESCUE_SELF_LEDGER=${CLAIM_RESCUE_SELF_LEDGER:-False} CLAIM_RESCUE_VOTE_THRESHOLD=${CLAIM_RESCUE_VOTE_THRESHOLD:-3} CLAIM_RESCUE_MAX_OBJECTS=${CLAIM_RESCUE_MAX_OBJECTS:-3}" | tee -a "${run_dir}/run.info"
echo "CLAIM_RESCUE_LEDGER_LOWRISK=${CLAIM_RESCUE_LEDGER_LOWRISK:-False} CLAIM_RESCUE_LEDGER_LOWRISK_THRESHOLD=${CLAIM_RESCUE_LEDGER_LOWRISK_THRESHOLD:-0.72}" | tee -a "${run_dir}/run.info"
echo "CLAIM_RESCUE_COUNTERFACTUAL_LIFT=${CLAIM_RESCUE_COUNTERFACTUAL_LIFT:-False} CLAIM_RESCUE_COUNTERFACTUAL_MIN_LIFT=${CLAIM_RESCUE_COUNTERFACTUAL_MIN_LIFT:-1} CLAIM_RESCUE_COUNTERFACTUAL_APPLY_TO=${CLAIM_RESCUE_COUNTERFACTUAL_APPLY_TO:-all} CLAIM_RESCUE_SKIP_SEQ_REJECTED=${CLAIM_RESCUE_SKIP_SEQ_REJECTED:-False} CLAIM_RESCUE_SKIP_SEQ_REJECTED_START_RANK=${CLAIM_RESCUE_SKIP_SEQ_REJECTED_START_RANK:-0} CLAIM_RESCUE_SKIP_SEQ_REJECTED_APPLY_TO=${CLAIM_RESCUE_SKIP_SEQ_REJECTED_APPLY_TO:-all}" | tee -a "${run_dir}/run.info"
echo "OWLVIT_MODEL_PATH=${OWLVIT_MODEL_PATH:-google/owlvit-base-patch32} OWLVIT_SCORE_THRESHOLD=${OWLVIT_SCORE_THRESHOLD:-0.15} OWLVIT_SCORE_WEIGHT=${OWLVIT_SCORE_WEIGHT:-0.15}" | tee -a "${run_dir}/run.info"
echo "CLAIM_DETECTOR_RESCUE=${CLAIM_DETECTOR_RESCUE:-False} CLAIM_DETECTOR_RESCUE_THRESHOLD=${CLAIM_DETECTOR_RESCUE_THRESHOLD:--1.0} CLAIM_DETECTOR_RESCUE_APPLY_TO=${CLAIM_DETECTOR_RESCUE_APPLY_TO:-ledger_supported}" | tee -a "${run_dir}/run.info"
echo "CLAIM_DETECTOR_VETO=${CLAIM_DETECTOR_VETO:-False} CLAIM_DETECTOR_VETO_THRESHOLD=${CLAIM_DETECTOR_VETO_THRESHOLD:--1.0} CLAIM_DETECTOR_VETO_APPLY_TO=${CLAIM_DETECTOR_VETO_APPLY_TO:-late_or_missing} CLAIM_DETECTOR_SKIP_PERSON=${CLAIM_DETECTOR_SKIP_PERSON:-True}" | tee -a "${run_dir}/run.info"
echo "SELF_OBJECT_LEDGER=${SELF_OBJECT_LEDGER:-False} SELF_OBJECT_LEDGER_MAX_TOKENS=${SELF_OBJECT_LEDGER_MAX_TOKENS:-32} SELF_OBJECT_LEDGER_VOTES=${SELF_OBJECT_LEDGER_VOTES:-1} SELF_OBJECT_LEDGER_VOTE_THRESHOLD=${SELF_OBJECT_LEDGER_VOTE_THRESHOLD:-1} LEDGER_GUIDED_PROMPT=${LEDGER_GUIDED_PROMPT:-False} LEDGER_REWRITE_CAPTION=${LEDGER_REWRITE_CAPTION:-False}" | tee -a "${run_dir}/run.info"
echo "CLAIM_SEQ_BUDGET=${CLAIM_SEQ_BUDGET:-False} CLAIM_SEQ_BUDGET_ALPHA=${CLAIM_SEQ_BUDGET_ALPHA:-2.4} CLAIM_SEQ_BUDGET_DECISION_START_RANK=${CLAIM_SEQ_BUDGET_DECISION_START_RANK:-0} CLAIM_SEQ_BUDGET_START_AFTER=${CLAIM_SEQ_BUDGET_START_AFTER:-2} CLAIM_SEQ_BUDGET_MISSING_COST=${CLAIM_SEQ_BUDGET_MISSING_COST:-0.75} CLAIM_SEQ_BUDGET_LEDGER_COST=${CLAIM_SEQ_BUDGET_LEDGER_COST:-0.15} CLAIM_SEQ_BUDGET_VOTE_GAP_COST=${CLAIM_SEQ_BUDGET_VOTE_GAP_COST:-0.35} CLAIM_SEQ_BUDGET_MIN_LIFT=${CLAIM_SEQ_BUDGET_MIN_LIFT:--1} CLAIM_SEQ_BUDGET_LIFT_GAP_COST=${CLAIM_SEQ_BUDGET_LIFT_GAP_COST:-0.6} CLAIM_SEQ_BUDGET_LATE_COST=${CLAIM_SEQ_BUDGET_LATE_COST:-0.08} CLAIM_SEQ_BUDGET_CLIP_COST=${CLAIM_SEQ_BUDGET_CLIP_COST:-0.0} CLAIM_SEQ_BUDGET_CLIP_THRESHOLD=${CLAIM_SEQ_BUDGET_CLIP_THRESHOLD:-0.78} CLAIM_SEQ_BUDGET_REWARD=${CLAIM_SEQ_BUDGET_REWARD:-0.1}" | tee -a "${run_dir}/run.info"
echo "CLAIM_KNOCKOFF_VETO=${CLAIM_KNOCKOFF_VETO:-False} CLAIM_KNOCKOFF_MARGIN=${CLAIM_KNOCKOFF_MARGIN:-0.015} CLAIM_KNOCKOFF_MAX=${CLAIM_KNOCKOFF_MAX:-4} CLAIM_KNOCKOFF_APPLY_TO=${CLAIM_KNOCKOFF_APPLY_TO:-all} CLAIM_KNOCKOFF_MIN_RISK=${CLAIM_KNOCKOFF_MIN_RISK:-0.0} CLAIM_KNOCKOFF_BUDGET_COST=${CLAIM_KNOCKOFF_BUDGET_COST:-0.0} CLAIM_KNOCKOFF_BUDGET_MARGIN=${CLAIM_KNOCKOFF_BUDGET_MARGIN:-0.015}" | tee -a "${run_dir}/run.info"
echo "CLAIM_VERIFY_CAPTION=${CLAIM_VERIFY_CAPTION:-False} CLAIM_VERIFY_MODE=${CLAIM_VERIFY_MODE:-batch} CLAIM_VERIFY_COCO_ONLY=${CLAIM_VERIFY_COCO_ONLY:-False} CLAIM_OBJECTNESS_FILTER=${CLAIM_OBJECTNESS_FILTER:-none} CLAIM_EXTRACT_MAX_TOKENS=${CLAIM_EXTRACT_MAX_TOKENS:-96} CLAIM_PROBE_MAX_TOKENS=${CLAIM_PROBE_MAX_TOKENS:-3} CLAIM_VERIFY_MAX_OBJECTS=${CLAIM_VERIFY_MAX_OBJECTS:-12} CLAIM_VERIFY_MAX_TOKENS=${CLAIM_VERIFY_MAX_TOKENS:-96} CLAIM_VERIFY_VOTES=${CLAIM_VERIFY_VOTES:-1} CLAIM_VERIFY_VOTE_THRESHOLD=${CLAIM_VERIFY_VOTE_THRESHOLD:-1} CLAIM_VERIFY_INCLUDE_DRAFT=${CLAIM_VERIFY_INCLUDE_DRAFT:-True} CLAIM_COUNTERFACTUAL_VERIFY=${CLAIM_COUNTERFACTUAL_VERIFY:-False} CLAIM_COUNTERFACTUAL_MIN_YES_LIFT=${CLAIM_COUNTERFACTUAL_MIN_YES_LIFT:-1} CLAIM_COUNTERFACTUAL_APPLY_TO=${CLAIM_COUNTERFACTUAL_APPLY_TO:-ledger_missing} CLAIM_COUNTERFACTUAL_REJECT=${CLAIM_COUNTERFACTUAL_REJECT:-True} CLAIM_REJECT_VOTE_THRESHOLD=${CLAIM_REJECT_VOTE_THRESHOLD:-1} CLAIM_REJECT_UNVERIFIED=${CLAIM_REJECT_UNVERIFIED:-True} CLAIM_REJECT_LATE_UNVERIFIED=${CLAIM_REJECT_LATE_UNVERIFIED:-False} CLAIM_LATE_UNVERIFIED_START=${CLAIM_LATE_UNVERIFIED_START:-32} CLAIM_LATE_VERIFY_VOTE_THRESHOLD=${CLAIM_LATE_VERIFY_VOTE_THRESHOLD:-0} CLAIM_CLIP_VETO=${CLAIM_CLIP_VETO:-False} CLAIM_CLIP_VETO_THRESHOLD=${CLAIM_CLIP_VETO_THRESHOLD:-0.76} CLAIM_CLIP_VETO_LATE_THRESHOLD=${CLAIM_CLIP_VETO_LATE_THRESHOLD:--1.0} CLAIM_CLIP_VETO_OBJECT_ORDER_START=${CLAIM_CLIP_VETO_OBJECT_ORDER_START:-0} CLAIM_CLIP_VETO_OBJECT_ORDER_THRESHOLD=${CLAIM_CLIP_VETO_OBJECT_ORDER_THRESHOLD:--1.0} CLAIM_CLIP_VETO_NONUNANIMOUS_THRESHOLD=${CLAIM_CLIP_VETO_NONUNANIMOUS_THRESHOLD:--1.0} CLAIM_CLIP_VETO_YES_COUNT_THRESHOLDS=${CLAIM_CLIP_VETO_YES_COUNT_THRESHOLDS:-} CLAIM_CLIP_VETO_LEDGER_MISSING_THRESHOLD=${CLAIM_CLIP_VETO_LEDGER_MISSING_THRESHOLD:--1.0} CLAIM_CLIP_VETO_LEDGER_SUPPORTED_THRESHOLD=${CLAIM_CLIP_VETO_LEDGER_SUPPORTED_THRESHOLD:--1.0} CLAIM_CLIP_VETO_LEDGER_SUPPORTED_MIN_YES_COUNT=${CLAIM_CLIP_VETO_LEDGER_SUPPORTED_MIN_YES_COUNT:--1} CLAIM_CLIP_VETO_MODE=${CLAIM_CLIP_VETO_MODE:-late_or_nonunanimous} CLAIM_CLIP_VETO_LOCAL=${CLAIM_CLIP_VETO_LOCAL:-True} CLAIM_REWRITE_CAPTION=${CLAIM_REWRITE_CAPTION:-True} CLAIM_REWRITE_STRICT_VERIFIED_ONLY=${CLAIM_REWRITE_STRICT_VERIFIED_ONLY:-True} CLAIM_REWRITE_PRESERVE_LENGTH=${CLAIM_REWRITE_PRESERVE_LENGTH:-False} CLAIM_REWRITE_ONLY_WHEN_REJECTED=${CLAIM_REWRITE_ONLY_WHEN_REJECTED:-False} CLAIM_ENFORCE_FORBIDDEN=${CLAIM_ENFORCE_FORBIDDEN:-False} CLAIM_ENFORCE_MODE=${CLAIM_ENFORCE_MODE:-sentence} CLAIM_CONSOLIDATE_REPEATED=${CLAIM_CONSOLIDATE_REPEATED:-False}" | tee -a "${run_dir}/run.info"
echo "USE_VCD=${USE_VCD:-False} USE_DIFFUSION=${USE_DIFFUSION:-True} NOISE_STEP=${NOISE_STEP:-500} VCD_NEG_MODE=${VCD_NEG_MODE:-noise} ALPHA_POS=${ALPHA_POS:-3.0} ALPHA_NEG=${ALPHA_NEG:-1.0} BETA=${BETA:-0.1}" | tee -a "${run_dir}/run.info"
echo "MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}" | tee -a "${run_dir}/run.info"
echo "CAPTION_PROMPT=${CAPTION_PROMPT:-}" | tee -a "${run_dir}/run.info"

chair_log="${run_dir}/chair.log"
chair_port="$(free_port)"
${TORCHRUN_CMD} --nnodes=1 --nproc_per_node=1 --master_port "${chair_port}" eval_bench/chair_eval_llava.py \
  --seed 42 \
  --model_path "${model_path}" \
  --model_base llava \
  --data_path "${data_path}" \
  --anno_path "${anno_path}" \
  --degf_caption_prompt "${CAPTION_PROMPT:-}" \
  --use_ritual False \
  --use_vcd "${USE_VCD:-False}" \
  --noise_step "${NOISE_STEP:-500}" \
  --vcd_neg_mode "${VCD_NEG_MODE:-noise}" \
  --use_m3id False \
  --use_diffusion "${USE_DIFFUSION:-True}" \
  --degf_alpha_pos "${ALPHA_POS:-3.0}" \
  --degf_alpha_neg "${ALPHA_NEG:-1.0}" \
  --degf_beta "${BETA:-0.1}" \
  --degf_risk_threshold 0.1 \
  --degf_risk_metric none \
  --degf_clip_local_verify "${CLIP_LOCAL_VERIFY:-False}" \
  --degf_clip_local_grid "${CLIP_LOCAL_GRID:-2}" \
  --degf_clip_local_include_center "${CLIP_LOCAL_INCLUDE_CENTER:-True}" \
  --degf_clip_evidence_prompt "${CLIP_EVIDENCE_PROMPT:-False}" \
  --degf_clip_evidence_threshold "${CLIP_EVIDENCE_THRESHOLD:-0.72}" \
  --degf_clip_evidence_max_objects "${CLIP_EVIDENCE_MAX_OBJECTS:-8}" \
  --degf_clip_evidence_local "${CLIP_EVIDENCE_LOCAL:-True}" \
  --degf_claim_rescue_clip_evidence "${CLAIM_RESCUE_CLIP_EVIDENCE:-False}" \
  --degf_claim_rescue_self_ledger "${CLAIM_RESCUE_SELF_LEDGER:-False}" \
  --degf_claim_rescue_vote_threshold "${CLAIM_RESCUE_VOTE_THRESHOLD:-3}" \
  --degf_claim_rescue_max_objects "${CLAIM_RESCUE_MAX_OBJECTS:-3}" \
  --degf_claim_rescue_ledger_lowrisk "${CLAIM_RESCUE_LEDGER_LOWRISK:-False}" \
  --degf_claim_rescue_ledger_lowrisk_threshold "${CLAIM_RESCUE_LEDGER_LOWRISK_THRESHOLD:-0.72}" \
  --degf_claim_rescue_counterfactual_lift "${CLAIM_RESCUE_COUNTERFACTUAL_LIFT:-False}" \
  --degf_claim_rescue_counterfactual_min_lift "${CLAIM_RESCUE_COUNTERFACTUAL_MIN_LIFT:-1}" \
  --degf_claim_rescue_counterfactual_apply_to "${CLAIM_RESCUE_COUNTERFACTUAL_APPLY_TO:-all}" \
  --degf_claim_rescue_skip_seq_rejected "${CLAIM_RESCUE_SKIP_SEQ_REJECTED:-False}" \
  --degf_claim_rescue_skip_seq_rejected_start_rank "${CLAIM_RESCUE_SKIP_SEQ_REJECTED_START_RANK:-0}" \
  --degf_claim_rescue_skip_seq_rejected_apply_to "${CLAIM_RESCUE_SKIP_SEQ_REJECTED_APPLY_TO:-all}" \
  --degf_self_object_ledger "${SELF_OBJECT_LEDGER:-False}" \
  --degf_self_object_ledger_max_tokens "${SELF_OBJECT_LEDGER_MAX_TOKENS:-32}" \
  --degf_self_object_ledger_votes "${SELF_OBJECT_LEDGER_VOTES:-1}" \
  --degf_self_object_ledger_vote_threshold "${SELF_OBJECT_LEDGER_VOTE_THRESHOLD:-1}" \
  --degf_ledger_guided_prompt "${LEDGER_GUIDED_PROMPT:-False}" \
  --degf_ledger_rewrite_caption "${LEDGER_REWRITE_CAPTION:-False}" \
  --degf_ledger_rewrite_max_tokens "${LEDGER_REWRITE_MAX_TOKENS:-64}" \
  --degf_claim_verify_caption "${CLAIM_VERIFY_CAPTION:-False}" \
  --degf_claim_verify_mode "${CLAIM_VERIFY_MODE:-batch}" \
  --degf_claim_verify_coco_only "${CLAIM_VERIFY_COCO_ONLY:-False}" \
  --degf_claim_objectness_filter "${CLAIM_OBJECTNESS_FILTER:-none}" \
  --degf_claim_extract_max_tokens "${CLAIM_EXTRACT_MAX_TOKENS:-96}" \
  --degf_claim_probe_max_tokens "${CLAIM_PROBE_MAX_TOKENS:-3}" \
  --degf_claim_verify_max_objects "${CLAIM_VERIFY_MAX_OBJECTS:-12}" \
  --degf_claim_verify_max_tokens "${CLAIM_VERIFY_MAX_TOKENS:-96}" \
  --degf_claim_verify_votes "${CLAIM_VERIFY_VOTES:-1}" \
  --degf_claim_verify_vote_threshold "${CLAIM_VERIFY_VOTE_THRESHOLD:-1}" \
  --degf_claim_verify_include_draft "${CLAIM_VERIFY_INCLUDE_DRAFT:-True}" \
  --degf_claim_counterfactual_verify "${CLAIM_COUNTERFACTUAL_VERIFY:-False}" \
  --degf_claim_counterfactual_min_yes_lift "${CLAIM_COUNTERFACTUAL_MIN_YES_LIFT:-1}" \
  --degf_claim_counterfactual_apply_to "${CLAIM_COUNTERFACTUAL_APPLY_TO:-ledger_missing}" \
  --degf_claim_counterfactual_reject "${CLAIM_COUNTERFACTUAL_REJECT:-True}" \
  --degf_claim_seq_budget "${CLAIM_SEQ_BUDGET:-False}" \
  --degf_claim_seq_budget_alpha "${CLAIM_SEQ_BUDGET_ALPHA:-2.4}" \
  --degf_claim_seq_budget_decision_start_rank "${CLAIM_SEQ_BUDGET_DECISION_START_RANK:-0}" \
  --degf_claim_seq_budget_start_after "${CLAIM_SEQ_BUDGET_START_AFTER:-2}" \
  --degf_claim_seq_budget_missing_cost "${CLAIM_SEQ_BUDGET_MISSING_COST:-0.75}" \
  --degf_claim_seq_budget_ledger_cost "${CLAIM_SEQ_BUDGET_LEDGER_COST:-0.15}" \
  --degf_claim_seq_budget_vote_gap_cost "${CLAIM_SEQ_BUDGET_VOTE_GAP_COST:-0.35}" \
  --degf_claim_seq_budget_min_lift "${CLAIM_SEQ_BUDGET_MIN_LIFT:--1}" \
  --degf_claim_seq_budget_lift_gap_cost "${CLAIM_SEQ_BUDGET_LIFT_GAP_COST:-0.6}" \
  --degf_claim_seq_budget_late_cost "${CLAIM_SEQ_BUDGET_LATE_COST:-0.08}" \
  --degf_claim_seq_budget_clip_cost "${CLAIM_SEQ_BUDGET_CLIP_COST:-0.0}" \
  --degf_claim_seq_budget_clip_threshold "${CLAIM_SEQ_BUDGET_CLIP_THRESHOLD:-0.78}" \
  --degf_claim_seq_budget_reward "${CLAIM_SEQ_BUDGET_REWARD:-0.1}" \
  --degf_claim_reject_vote_threshold "${CLAIM_REJECT_VOTE_THRESHOLD:-1}" \
  --degf_claim_reject_unverified "${CLAIM_REJECT_UNVERIFIED:-True}" \
  --degf_claim_reject_late_unverified "${CLAIM_REJECT_LATE_UNVERIFIED:-False}" \
  --degf_claim_late_unverified_start "${CLAIM_LATE_UNVERIFIED_START:-32}" \
  --degf_claim_late_verify_vote_threshold "${CLAIM_LATE_VERIFY_VOTE_THRESHOLD:-0}" \
  --degf_claim_clip_veto "${CLAIM_CLIP_VETO:-False}" \
  --degf_claim_clip_veto_threshold "${CLAIM_CLIP_VETO_THRESHOLD:-0.76}" \
  --degf_claim_clip_veto_late_threshold "${CLAIM_CLIP_VETO_LATE_THRESHOLD:--1.0}" \
  --degf_claim_clip_veto_object_order_start "${CLAIM_CLIP_VETO_OBJECT_ORDER_START:-0}" \
  --degf_claim_clip_veto_object_order_threshold "${CLAIM_CLIP_VETO_OBJECT_ORDER_THRESHOLD:--1.0}" \
  --degf_claim_clip_veto_nonunanimous_threshold "${CLAIM_CLIP_VETO_NONUNANIMOUS_THRESHOLD:--1.0}" \
  --degf_claim_clip_veto_yes_count_thresholds "${CLAIM_CLIP_VETO_YES_COUNT_THRESHOLDS:-}" \
  --degf_claim_clip_veto_ledger_missing_threshold "${CLAIM_CLIP_VETO_LEDGER_MISSING_THRESHOLD:--1.0}" \
  --degf_claim_clip_veto_ledger_supported_threshold "${CLAIM_CLIP_VETO_LEDGER_SUPPORTED_THRESHOLD:--1.0}" \
  --degf_claim_clip_veto_ledger_supported_min_yes_count "${CLAIM_CLIP_VETO_LEDGER_SUPPORTED_MIN_YES_COUNT:--1}" \
  --degf_claim_clip_veto_mode "${CLAIM_CLIP_VETO_MODE:-late_or_nonunanimous}" \
  --degf_claim_clip_veto_local "${CLAIM_CLIP_VETO_LOCAL:-True}" \
  --degf_claim_clip_veto_skip_person "${CLAIM_CLIP_VETO_SKIP_PERSON:-True}" \
  --degf_owlvit_model_path "${OWLVIT_MODEL_PATH:-google/owlvit-base-patch32}" \
  --degf_owlvit_score_threshold "${OWLVIT_SCORE_THRESHOLD:-0.15}" \
  --degf_owlvit_score_weight "${OWLVIT_SCORE_WEIGHT:-0.15}" \
  --degf_claim_detector_rescue "${CLAIM_DETECTOR_RESCUE:-False}" \
  --degf_claim_detector_rescue_threshold "${CLAIM_DETECTOR_RESCUE_THRESHOLD:--1.0}" \
  --degf_claim_detector_rescue_apply_to "${CLAIM_DETECTOR_RESCUE_APPLY_TO:-ledger_supported}" \
  --degf_claim_detector_veto "${CLAIM_DETECTOR_VETO:-False}" \
  --degf_claim_detector_veto_threshold "${CLAIM_DETECTOR_VETO_THRESHOLD:--1.0}" \
  --degf_claim_detector_veto_apply_to "${CLAIM_DETECTOR_VETO_APPLY_TO:-late_or_missing}" \
  --degf_claim_detector_skip_person "${CLAIM_DETECTOR_SKIP_PERSON:-True}" \
  --degf_claim_knockoff_veto "${CLAIM_KNOCKOFF_VETO:-False}" \
  --degf_claim_knockoff_margin "${CLAIM_KNOCKOFF_MARGIN:-0.015}" \
  --degf_claim_knockoff_max "${CLAIM_KNOCKOFF_MAX:-4}" \
  --degf_claim_knockoff_apply_to "${CLAIM_KNOCKOFF_APPLY_TO:-all}" \
  --degf_claim_knockoff_skip_person "${CLAIM_KNOCKOFF_SKIP_PERSON:-True}" \
  --degf_claim_knockoff_min_risk "${CLAIM_KNOCKOFF_MIN_RISK:-0.0}" \
  --degf_claim_knockoff_budget_cost "${CLAIM_KNOCKOFF_BUDGET_COST:-0.0}" \
  --degf_claim_knockoff_budget_margin "${CLAIM_KNOCKOFF_BUDGET_MARGIN:-0.015}" \
  --degf_claim_rewrite_caption "${CLAIM_REWRITE_CAPTION:-True}" \
  --degf_claim_rewrite_max_tokens "${CLAIM_REWRITE_MAX_TOKENS:-64}" \
  --degf_claim_rewrite_strict_verified_only "${CLAIM_REWRITE_STRICT_VERIFIED_ONLY:-True}" \
  --degf_claim_rewrite_preserve_length "${CLAIM_REWRITE_PRESERVE_LENGTH:-False}" \
  --degf_claim_rewrite_only_when_rejected "${CLAIM_REWRITE_ONLY_WHEN_REJECTED:-False}" \
  --degf_claim_enforce_forbidden "${CLAIM_ENFORCE_FORBIDDEN:-False}" \
  --degf_claim_enforce_mode "${CLAIM_ENFORCE_MODE:-sentence}" \
  --degf_claim_consolidate_repeated "${CLAIM_CONSOLIDATE_REPEATED:-False}" \
  --degf_enable_sd_logit_intervention "${ENABLE_SD_INTERVENTION:-True}" \
  --degf_enable_noun_logit_penalty "${ENABLE_NOUN_PENALTY:-True}" \
  --degf_noun_penalty_delta "${NOUN_DELTA:--0.02}" \
  --degf_noun_penalty_topk "${NOUN_TOPK:-4}" \
  --degf_noun_penalty_roles "${NOUN_ROLES:-noun}" \
  --degf_noun_penalty_schedule "${NOUN_SCHEDULE:-constant}" \
  --degf_noun_penalty_schedule_steps "${NOUN_SCHEDULE_STEPS:-32}" \
  --degf_noun_penalty_hold_steps "${NOUN_HOLD_STEPS:-8}" \
  --degf_noun_penalty_decay_tau "${NOUN_DECAY_TAU:-32.0}" \
  --degf_noun_penalty_progressive_start "${NOUN_PROGRESSIVE_START:-36.0}" \
  --degf_noun_penalty_progressive_temp "${NOUN_PROGRESSIVE_TEMP:-6.0}" \
  --degf_noun_penalty_progressive_min_scale "${NOUN_PROGRESSIVE_MIN_SCALE:-0.0}" \
  --degf_noun_penalty_progressive_max_scale "${NOUN_PROGRESSIVE_MAX_SCALE:-1.5}" \
  --degf_noun_penalty_progressive_object_scale "${NOUN_PROGRESSIVE_OBJECT_SCALE:-0.0}" \
  --degf_noun_penalty_dynamic_mode "${NOUN_DYNAMIC:-none}" \
  --degf_noun_penalty_gamma "${NOUN_GAMMA:-0.01}" \
  --degf_noun_penalty_base_mse "${NOUN_BASE_MSE:-0.0154931640625}" \
  --degf_noun_penalty_margin_tau "${MARGIN_TAU:-0.5}" \
  --degf_noun_penalty_margin_temp "${MARGIN_TEMP:-0.2}" \
  --degf_noun_penalty_clip_threshold "${NOUN_CLIP_THRESHOLD:-${YES_NO_CLIP_THRESHOLD:-0.78}}" \
  --degf_noun_penalty_clip_temp "${NOUN_CLIP_TEMP:-0.03}" \
  --degf_noun_penalty_clip_scale "${NOUN_CLIP_SCALE:-1.0}" \
  --degf_noun_penalty_clip_extra_delta "${NOUN_CLIP_EXTRA_DELTA:--0.01}" \
  --degf_noun_penalty_prior_words "${NOUN_PRIOR_WORDS:-}" \
  --degf_noun_penalty_prior_extra_delta "${NOUN_PRIOR_EXTRA_DELTA:-0.0}" \
  --degf_noun_penalty_prior_start_after "${NOUN_PRIOR_START_AFTER:-0}" \
  --degf_noun_penalty_novel_extra_delta "${NOUN_NOVEL_EXTRA_DELTA:-0.0}" \
  --degf_noun_penalty_novel_start_after "${NOUN_NOVEL_START_AFTER:-0}" \
  --degf_noun_penalty_novel_gate_start "${NOUN_NOVEL_GATE_START:-nan}" \
  --degf_noun_penalty_novel_gate_temp "${NOUN_NOVEL_GATE_TEMP:-nan}" \
  --degf_later_object_start_after "${LATER_OBJECT_START_AFTER:-1}" \
  --degf_later_object_scale "${LATER_OBJECT_SCALE:-1.0}" \
  --degf_object_deferral_delta "${OBJECT_DEFERRAL_DELTA:-25.0}" \
  --degf_object_deferral_risk_threshold "${OBJECT_DEFERRAL_RISK_THRESHOLD:-0.25}" \
  --degf_object_deferral_topk "${OBJECT_DEFERRAL_TOPK:-1}" \
  --degf_enable_yes_no_logit_bias "${ENABLE_YES_NO_BIAS:-False}" \
  --degf_yes_no_logit_bias "${YES_NO_BIAS:-0.0}" \
  --degf_yes_no_bias_mode "${YES_NO_BIAS_MODE:-constant}" \
  --degf_yes_no_clip_threshold "${YES_NO_CLIP_THRESHOLD:-0.78}" \
  --degf_yes_no_clip_scale "${YES_NO_CLIP_SCALE:-1.0}" \
  --degf_yes_no_margin_tau "${YES_NO_MARGIN_TAU:-1.0}" \
  --degf_yes_no_margin_temp "${YES_NO_MARGIN_TEMP:-0.5}" \
  --degf_adaptive_stop_mode "${ADAPTIVE_STOP_MODE:-none}" \
  --degf_adaptive_stop_min_steps "${ADAPTIVE_STOP_MIN_STEPS:-0}" \
  --degf_adaptive_stop_min_nouns "${ADAPTIVE_STOP_MIN_NOUNS:-0}" \
  --degf_adaptive_stop_max_steps "${ADAPTIVE_STOP_MAX_STEPS:-0}" \
  --degf_adaptive_stop_noun_slope "${ADAPTIVE_STOP_NOUN_SLOPE:-0.0}" \
  --degf_adaptive_stop_min_cap "${ADAPTIVE_STOP_MIN_CAP:-0}" \
  --degf_enable_eos_logit_bias "${ENABLE_EOS_BIAS:-False}" \
  --degf_eos_logit_bias "${EOS_BIAS:-0.0}" \
  --degf_eos_bias_start "${EOS_BIAS_START:-40.0}" \
  --degf_eos_bias_temp "${EOS_BIAS_TEMP:-6.0}" \
  --degf_eos_bias_min_nouns "${EOS_BIAS_MIN_NOUNS:-0}" \
  --degf_eos_bias_object_scale "${EOS_BIAS_OBJECT_SCALE:-0.0}" \
  --degf_enable_attention_diagnostic "${ENABLE_ATTENTION_DIAGNOSTIC:-False}" \
  --degf_attention_diagnostic_path "${ATTENTION_DIAGNOSTIC_PATH:-${run_dir}/attention_diagnostic.jsonl}" \
  --degf_sd_lambda "${SD_LAMBDA:-1.0}" \
  --degf_sd_topk "${SD_TOPK:-4}" \
  --degf_sd_timestep "${SD_TIMESTEP:-800}" \
  --degf_sd_timesteps "${SD_TIMESTEPS:-800}" \
  --degf_sd_model_path "${sd_model_path}" \
  --degf_sd_score_norm "${SD_SCORE_NORM:-uncond_clamp}" \
  --degf_sd_uncond_min "${SD_UNCOND_MIN:-0.012}" \
  --degf_sd_uncond_max "${SD_UNCOND_MAX:-0.022}" \
  --degf_sd_unet_batch_size "${SD_UNET_BATCH_SIZE:-0}" \
  --degf_sd_seed "${SD_SEED:-1234}" \
  --log_path ./logs/chair \
  --out_path ./chair_results/llava-v1.5-7b \
  --num_eval_samples "${CHAIR_SAMPLES:-500}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-64}" \
  --experiment_index "${exp}" \
  --chair_eval_cache "${chair_cache}" \
  --auto_eval_chair True 2>&1 | tee "${chair_log}"

chair_result="./chair_results/llava-v1.5-7b/exp_$(printf '%03d' "${exp}")_result.jsonl"
PYTHON_CMD="python3"
if [ "${CONDA_DEFAULT_ENV:-}" != "DeGF" ]; then
  if [ -x "${CONDA_BIN}" ]; then
    PYTHON_CMD="${CONDA_BIN} run -n DeGF python3"
  elif command -v conda >/dev/null 2>&1; then
    PYTHON_CMD="conda run -n DeGF python3"
  fi
fi
${PYTHON_CMD} scripts/summarize_chair_pope.py \
  --run_dir "${run_dir}" \
  --chair_result "${chair_result}" \
  --out "${run_dir}/summary.json" | tee "${run_dir}/summary.txt"
