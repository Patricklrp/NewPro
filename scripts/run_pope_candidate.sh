#!/usr/bin/env bash
set -euo pipefail

cd /home/ciram25-liurp/DeGF_new

tag="${1:-pope_candidate}"
gpu="${GPU:-2}"
export CUDA_VISIBLE_DEVICES="${gpu}"
export PYTHONUNBUFFERED=1

TORCHRUN_CMD="torchrun"
PYTHON_CMD="python3"
if [ "${CONDA_DEFAULT_ENV:-}" != "DeGF" ] && command -v conda >/dev/null 2>&1; then
  TORCHRUN_CMD="conda run -n DeGF torchrun"
  PYTHON_CMD="conda run -n DeGF python3"
fi

model_path="/home/ciram25-liurp/models/llava-v1.5-7b"
data_path="/home/ciram25-liurp/dataset/coco/val2014"
pope_root="/home/ciram25-liurp/dataset/POPE/coco"
sd_model_path="${SD_MODEL_PATH:-/home/ciram25-liurp/models/stable-diffusion-v1-5}"
run_dir="logs/auto_iter/${tag}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${run_dir}"

free_port() {
  python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()'
}

common_args=(
  --seed 42
  --degf_max_eval_samples "${MAX_EVAL_SAMPLES:-0}"
  --model_path "${model_path}"
  --model_base llava
  --data_path "${data_path}"
  --use_ritual False
  --use_vcd "${USE_VCD:-False}"
  --noise_step "${NOISE_STEP:-500}"
  --vcd_neg_mode "${VCD_NEG_MODE:-noise}"
  --use_m3id False
  --use_diffusion "${USE_DIFFUSION:-True}"
  --degf_alpha_pos "${ALPHA_POS:-3.0}"
  --degf_alpha_neg "${ALPHA_NEG:-1.0}"
  --degf_beta "${BETA:-0.1}"
  --degf_risk_threshold 0.1
  --degf_risk_metric none
  --degf_clip_model_path "${CLIP_MODEL_PATH:-/home/ciram25-liurp/models/clip-vit-base-patch32}"
  --degf_clip_prompt_template "${CLIP_PROMPT_TEMPLATE:-a photo of {}}"
  --degf_clip_device "${CLIP_DEVICE:-}"
  --degf_owlvit_model_path "${OWLVIT_MODEL_PATH:-google/owlvit-base-patch32}"
  --degf_owlvit_score_threshold "${OWLVIT_SCORE_THRESHOLD:-0.15}"
  --degf_owlvit_score_weight "${OWLVIT_SCORE_WEIGHT:-0.15}"
  --degf_clip_local_verify "${CLIP_LOCAL_VERIFY:-False}"
  --degf_clip_local_grid "${CLIP_LOCAL_GRID:-2}"
  --degf_clip_local_include_center "${CLIP_LOCAL_INCLUDE_CENTER:-True}"
  --degf_self_object_ledger "${SELF_OBJECT_LEDGER:-False}"
  --degf_self_object_ledger_max_tokens "${SELF_OBJECT_LEDGER_MAX_TOKENS:-32}"
  --degf_self_object_ledger_votes "${SELF_OBJECT_LEDGER_VOTES:-1}"
  --degf_self_object_ledger_vote_threshold "${SELF_OBJECT_LEDGER_VOTE_THRESHOLD:-1}"
  --degf_ledger_guided_prompt "${LEDGER_GUIDED_PROMPT:-False}"
  --degf_claim_verify_caption "${CLAIM_VERIFY_CAPTION:-False}"
  --degf_claim_verify_max_tokens "${CLAIM_VERIFY_MAX_TOKENS:-48}"
  --degf_claim_counterfactual_verify "${CLAIM_COUNTERFACTUAL_VERIFY:-False}"
  --degf_claim_counterfactual_min_yes_lift "${CLAIM_COUNTERFACTUAL_MIN_YES_LIFT:-1}"
  --degf_claim_knockoff_veto "${CLAIM_KNOCKOFF_VETO:-False}"
  --degf_claim_knockoff_margin "${CLAIM_KNOCKOFF_MARGIN:-0.015}"
  --degf_claim_knockoff_max "${CLAIM_KNOCKOFF_MAX:-4}"
  --degf_claim_knockoff_min_risk "${CLAIM_KNOCKOFF_MIN_RISK:-0.0}"
  --degf_claim_knockoff_local "${CLAIM_KNOCKOFF_LOCAL:-True}"
  --degf_claim_knockoff_budget_cost "${CLAIM_KNOCKOFF_BUDGET_COST:-0.0}"
  --degf_claim_knockoff_budget_margin "${CLAIM_KNOCKOFF_BUDGET_MARGIN:-0.015}"
  --degf_enable_sd_logit_intervention False
  --degf_enable_noun_logit_penalty "${ENABLE_NOUN_PENALTY:-True}"
  --degf_noun_penalty_delta "${NOUN_DELTA:--0.02}"
  --degf_noun_penalty_topk "${NOUN_TOPK:-4}"
  --degf_noun_penalty_roles "${NOUN_ROLES:-noun}"
  --degf_noun_penalty_schedule "${NOUN_SCHEDULE:-constant}"
  --degf_noun_penalty_schedule_steps "${NOUN_SCHEDULE_STEPS:-32}"
  --degf_noun_penalty_hold_steps "${NOUN_HOLD_STEPS:-8}"
  --degf_noun_penalty_decay_tau "${NOUN_DECAY_TAU:-32.0}"
  --degf_noun_penalty_progressive_start "${NOUN_PROGRESSIVE_START:-36.0}"
  --degf_noun_penalty_progressive_temp "${NOUN_PROGRESSIVE_TEMP:-6.0}"
  --degf_noun_penalty_progressive_min_scale "${NOUN_PROGRESSIVE_MIN_SCALE:-0.0}"
  --degf_noun_penalty_progressive_max_scale "${NOUN_PROGRESSIVE_MAX_SCALE:-1.5}"
  --degf_noun_penalty_progressive_object_scale "${NOUN_PROGRESSIVE_OBJECT_SCALE:-0.0}"
  --degf_noun_penalty_dynamic_mode "${NOUN_DYNAMIC:-none}"
  --degf_noun_penalty_gamma "${NOUN_GAMMA:-0.01}"
  --degf_noun_penalty_base_mse "${NOUN_BASE_MSE:-0.0154931640625}"
  --degf_noun_penalty_margin_tau "${MARGIN_TAU:-0.5}"
  --degf_noun_penalty_margin_temp "${MARGIN_TEMP:-0.2}"
  --degf_noun_penalty_clip_threshold "${NOUN_CLIP_THRESHOLD:-${YES_NO_CLIP_THRESHOLD:-0.78}}"
  --degf_noun_penalty_clip_temp "${NOUN_CLIP_TEMP:-0.03}"
  --degf_noun_penalty_clip_scale "${NOUN_CLIP_SCALE:-1.0}"
  --degf_noun_penalty_clip_extra_delta "${NOUN_CLIP_EXTRA_DELTA:--0.01}"
  --degf_noun_penalty_prior_words "${NOUN_PRIOR_WORDS:-}"
  --degf_noun_penalty_prior_extra_delta "${NOUN_PRIOR_EXTRA_DELTA:-0.0}"
  --degf_noun_penalty_prior_start_after "${NOUN_PRIOR_START_AFTER:-0}"
  --degf_noun_penalty_novel_extra_delta "${NOUN_NOVEL_EXTRA_DELTA:-0.0}"
  --degf_noun_penalty_novel_start_after "${NOUN_NOVEL_START_AFTER:-0}"
  --degf_noun_penalty_novel_gate_start "${NOUN_NOVEL_GATE_START:-nan}"
  --degf_noun_penalty_novel_gate_temp "${NOUN_NOVEL_GATE_TEMP:-nan}"
  --degf_later_object_start_after "${LATER_OBJECT_START_AFTER:-1}"
  --degf_later_object_scale "${LATER_OBJECT_SCALE:-1.0}"
  --degf_object_deferral_delta "${OBJECT_DEFERRAL_DELTA:-2.0}"
  --degf_object_deferral_topk "${OBJECT_DEFERRAL_TOPK:-6}"
  --degf_object_commitment_max_abs_bias "${OBJECT_COMMITMENT_MAX_ABS_BIAS:-2.0}"
  --degf_adaptive_stop_mode "${ADAPTIVE_STOP_MODE:-none}"
  --degf_adaptive_stop_min_steps "${ADAPTIVE_STOP_MIN_STEPS:-0}"
  --degf_adaptive_stop_min_nouns "${ADAPTIVE_STOP_MIN_NOUNS:-0}"
  --degf_adaptive_stop_max_steps "${ADAPTIVE_STOP_MAX_STEPS:-0}"
  --degf_adaptive_stop_noun_slope "${ADAPTIVE_STOP_NOUN_SLOPE:-0.0}"
  --degf_adaptive_stop_min_cap "${ADAPTIVE_STOP_MIN_CAP:-0}"
  --degf_enable_eos_logit_bias "${ENABLE_EOS_BIAS:-False}"
  --degf_eos_logit_bias "${EOS_BIAS:-0.0}"
  --degf_eos_bias_start "${EOS_BIAS_START:-40.0}"
  --degf_eos_bias_temp "${EOS_BIAS_TEMP:-6.0}"
  --degf_eos_bias_min_nouns "${EOS_BIAS_MIN_NOUNS:-0}"
  --degf_eos_bias_object_scale "${EOS_BIAS_OBJECT_SCALE:-0.0}"
  --degf_sd_lambda "${SD_LAMBDA:-1.0}"
  --degf_sd_topk "${SD_TOPK:-4}"
  --degf_sd_timestep "${SD_TIMESTEP:-800}"
  --degf_sd_timesteps "${SD_TIMESTEPS:-800}"
  --degf_sd_model_path "${sd_model_path}"
  --degf_sd_score_norm "${SD_SCORE_NORM:-uncond_clamp}"
  --degf_sd_uncond_min "${SD_UNCOND_MIN:-0.012}"
  --degf_sd_uncond_max "${SD_UNCOND_MAX:-0.022}"
  --degf_sd_unet_batch_size "${SD_UNET_BATCH_SIZE:-0}"
  --degf_sd_seed "${SD_SEED:-1234}"
  --temperature "${TEMPERATURE:-1.0}"
  --max_new_tokens 3
  --degf_enable_yes_no_logit_bias "${ENABLE_YES_NO_BIAS:-True}"
  --degf_yes_no_logit_bias "${YES_NO_BIAS:-1.0}"
  --degf_yes_no_bias_mode "${YES_NO_BIAS_MODE:-clip}"
  --degf_yes_no_clip_threshold "${YES_NO_CLIP_THRESHOLD:-0.78}"
  --degf_yes_no_clip_scale "${YES_NO_CLIP_SCALE:-1.0}"
  --degf_yes_no_margin_tau "${YES_NO_MARGIN_TAU:-1.0}"
  --degf_yes_no_margin_temp "${YES_NO_MARGIN_TEMP:-0.5}"
)

echo "run_dir=${run_dir}" | tee "${run_dir}/run.info"
echo "gpu=${gpu} tag=${tag}" | tee -a "${run_dir}/run.info"
echo "MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-0}" | tee -a "${run_dir}/run.info"
echo "YES_NO_BIAS=${YES_NO_BIAS:-1.0} YES_NO_CLIP_THRESHOLD=${YES_NO_CLIP_THRESHOLD:-0.78}" | tee -a "${run_dir}/run.info"
echo "CLIP_MODEL_PATH=${CLIP_MODEL_PATH:-/home/ciram25-liurp/models/clip-vit-base-patch32} CLIP_PROMPT_TEMPLATE=${CLIP_PROMPT_TEMPLATE:-a photo of {}} CLIP_DEVICE=${CLIP_DEVICE:-}" | tee -a "${run_dir}/run.info"
echo "OWLVIT_MODEL_PATH=${OWLVIT_MODEL_PATH:-google/owlvit-base-patch32} OWLVIT_SCORE_THRESHOLD=${OWLVIT_SCORE_THRESHOLD:-0.15} OWLVIT_SCORE_WEIGHT=${OWLVIT_SCORE_WEIGHT:-0.15}" | tee -a "${run_dir}/run.info"
echo "CLIP_LOCAL_VERIFY=${CLIP_LOCAL_VERIFY:-False} CLIP_LOCAL_GRID=${CLIP_LOCAL_GRID:-2} CLIP_LOCAL_INCLUDE_CENTER=${CLIP_LOCAL_INCLUDE_CENTER:-True}" | tee -a "${run_dir}/run.info"
echo "SELF_OBJECT_LEDGER=${SELF_OBJECT_LEDGER:-False} SELF_OBJECT_LEDGER_MAX_TOKENS=${SELF_OBJECT_LEDGER_MAX_TOKENS:-32} SELF_OBJECT_LEDGER_VOTES=${SELF_OBJECT_LEDGER_VOTES:-1} SELF_OBJECT_LEDGER_VOTE_THRESHOLD=${SELF_OBJECT_LEDGER_VOTE_THRESHOLD:-1} LEDGER_GUIDED_PROMPT=${LEDGER_GUIDED_PROMPT:-False}" | tee -a "${run_dir}/run.info"
echo "CLAIM_VERIFY_CAPTION=${CLAIM_VERIFY_CAPTION:-False} CLAIM_VERIFY_MAX_TOKENS=${CLAIM_VERIFY_MAX_TOKENS:-48} CLAIM_COUNTERFACTUAL_VERIFY=${CLAIM_COUNTERFACTUAL_VERIFY:-False} CLAIM_COUNTERFACTUAL_MIN_YES_LIFT=${CLAIM_COUNTERFACTUAL_MIN_YES_LIFT:-1}" | tee -a "${run_dir}/run.info"
echo "CLAIM_KNOCKOFF_VETO=${CLAIM_KNOCKOFF_VETO:-False} CLAIM_KNOCKOFF_MARGIN=${CLAIM_KNOCKOFF_MARGIN:-0.015} CLAIM_KNOCKOFF_MAX=${CLAIM_KNOCKOFF_MAX:-4} CLAIM_KNOCKOFF_MIN_RISK=${CLAIM_KNOCKOFF_MIN_RISK:-0.0} CLAIM_KNOCKOFF_LOCAL=${CLAIM_KNOCKOFF_LOCAL:-True} CLAIM_KNOCKOFF_BUDGET_COST=${CLAIM_KNOCKOFF_BUDGET_COST:-0.0} CLAIM_KNOCKOFF_BUDGET_MARGIN=${CLAIM_KNOCKOFF_BUDGET_MARGIN:-0.015}" | tee -a "${run_dir}/run.info"
echo "USE_VCD=${USE_VCD:-False} NOISE_STEP=${NOISE_STEP:-500} VCD_NEG_MODE=${VCD_NEG_MODE:-noise}" | tee -a "${run_dir}/run.info"
echo "YES_NO_BIAS_MODE=${YES_NO_BIAS_MODE:-clip} YES_NO_MARGIN_TAU=${YES_NO_MARGIN_TAU:-1.0} YES_NO_MARGIN_TEMP=${YES_NO_MARGIN_TEMP:-0.5}" | tee -a "${run_dir}/run.info"
echo "NOUN_DYNAMIC=${NOUN_DYNAMIC:-none} NOUN_CLIP_THRESHOLD=${NOUN_CLIP_THRESHOLD:-${YES_NO_CLIP_THRESHOLD:-0.78}} NOUN_CLIP_EXTRA_DELTA=${NOUN_CLIP_EXTRA_DELTA:--0.01} NOUN_PRIOR_START_AFTER=${NOUN_PRIOR_START_AFTER:-0}" | tee -a "${run_dir}/run.info"
echo "NOUN_NOVEL_EXTRA_DELTA=${NOUN_NOVEL_EXTRA_DELTA:-0.0} NOUN_NOVEL_START_AFTER=${NOUN_NOVEL_START_AFTER:-0} NOUN_NOVEL_GATE_START=${NOUN_NOVEL_GATE_START:-} NOUN_NOVEL_GATE_TEMP=${NOUN_NOVEL_GATE_TEMP:-}" | tee -a "${run_dir}/run.info"
echo "LATER_OBJECT_START_AFTER=${LATER_OBJECT_START_AFTER:-1} LATER_OBJECT_SCALE=${LATER_OBJECT_SCALE:-1.0}" | tee -a "${run_dir}/run.info"
echo "OBJECT_DEFERRAL_DELTA=${OBJECT_DEFERRAL_DELTA:-2.0} OBJECT_DEFERRAL_TOPK=${OBJECT_DEFERRAL_TOPK:-6} OBJECT_COMMITMENT_MAX_ABS_BIAS=${OBJECT_COMMITMENT_MAX_ABS_BIAS:-2.0}" | tee -a "${run_dir}/run.info"
echo "ADAPTIVE_STOP_MODE=${ADAPTIVE_STOP_MODE:-none} ADAPTIVE_STOP_MIN_STEPS=${ADAPTIVE_STOP_MIN_STEPS:-0} ADAPTIVE_STOP_MIN_NOUNS=${ADAPTIVE_STOP_MIN_NOUNS:-0} ADAPTIVE_STOP_MAX_STEPS=${ADAPTIVE_STOP_MAX_STEPS:-0} ADAPTIVE_STOP_NOUN_SLOPE=${ADAPTIVE_STOP_NOUN_SLOPE:-0.0} ADAPTIVE_STOP_MIN_CAP=${ADAPTIVE_STOP_MIN_CAP:-0}" | tee -a "${run_dir}/run.info"

for split in ${POPE_SPLITS:-random popular adversarial}; do
  pope_log="${run_dir}/pope_${split}.log"
  pope_port="$(free_port)"
  ${TORCHRUN_CMD} --nnodes=1 --nproc_per_node=1 --master_port "${pope_port}" eval_bench/pope_eval_llava.py \
    "${common_args[@]}" \
    --pope_path "${pope_root}/coco_pope_${split}.json" \
    --log_path ./logs/pope 2>&1 | tee "${pope_log}"
  latest_internal_log="$(sed -n 's/.*Run log file: //p' "${pope_log}" | tail -n1)"
  if [ -n "${latest_internal_log}" ]; then
    cp "${latest_internal_log}" "${pope_log}"
  fi
done

${PYTHON_CMD} scripts/summarize_chair_pope.py \
  --run_dir "${run_dir}" \
  --chair_result "" \
  --out "${run_dir}/summary.json" | tee "${run_dir}/summary.txt"
