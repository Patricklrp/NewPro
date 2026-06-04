#!/usr/bin/env bash
set -euo pipefail

cd /home/ciram25-liurp/DeGF_new

tag="${1:-sduncond_margin_gate_clipyn}"
gpu="${GPU:-3}"
exp="${EXP:-181}"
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
anno_path="/home/ciram25-liurp/dataset/coco/annotations/instances_val2014.json"
pope_root="/home/ciram25-liurp/dataset/POPE/coco"
sd_model_path="${SD_MODEL_PATH:-/home/ciram25-liurp/models/stable-diffusion-v1-5}"
run_dir="logs/auto_iter/${tag}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${run_dir}"

free_port() {
  python3 -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1]); s.close()'
}

common_args=(
  --seed 42
  --model_path "${model_path}"
  --model_base llava
  --use_ritual False
  --use_vcd False
  --use_m3id False
  --use_diffusion True
  --degf_alpha_pos 3.0
  --degf_alpha_neg 1.0
  --degf_beta 0.1
  --degf_risk_threshold "${RISK_THRESHOLD:-0.1}"
  --degf_risk_metric "${RISK_METRIC:-none}"
  --degf_clip_local_verify "${CLIP_LOCAL_VERIFY:-False}"
  --degf_clip_local_grid "${CLIP_LOCAL_GRID:-2}"
  --degf_clip_local_include_center "${CLIP_LOCAL_INCLUDE_CENTER:-True}"
  --degf_enable_np_cache "${ENABLE_NP_CACHE:-False}"
  --degf_np_cache_size "${NP_CACHE_SIZE:-64}"
  --degf_debug_np_cache "${DEBUG_NP_CACHE:-False}"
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
  --degf_noun_penalty_prior_words "${NOUN_PRIOR_WORDS:-}"
  --degf_noun_penalty_prior_extra_delta "${NOUN_PRIOR_EXTRA_DELTA:-0.0}"
  --degf_noun_penalty_floor_delta "${NOUN_FLOOR_DELTA:--0.01}"
  --degf_noun_penalty_clip_extra_delta "${NOUN_CLIP_EXTRA_DELTA:--0.01}"
  --degf_later_object_start_after "${LATER_OBJECT_START_AFTER:-1}"
  --degf_later_object_scale "${LATER_OBJECT_SCALE:-1.0}"
  --degf_object_deferral_delta "${OBJECT_DEFERRAL_DELTA:-25.0}"
  --degf_object_deferral_risk_threshold "${OBJECT_DEFERRAL_RISK_THRESHOLD:-0.25}"
  --degf_object_deferral_topk "${OBJECT_DEFERRAL_TOPK:-1}"
  --degf_noun_penalty_prior_start_after "${NOUN_PRIOR_START_AFTER:-0}"
  --degf_noun_penalty_novel_extra_delta "${NOUN_NOVEL_EXTRA_DELTA:-0.0}"
  --degf_noun_penalty_novel_start_after "${NOUN_NOVEL_START_AFTER:-0}"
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
)

echo "run_dir=${run_dir}" | tee "${run_dir}/run.info"
echo "gpu=${gpu} exp=${exp} tag=${tag}" | tee -a "${run_dir}/run.info"
echo "NOUN_DYNAMIC=${NOUN_DYNAMIC:-none} NOUN_BASE_MSE=${NOUN_BASE_MSE:-0.0154931640625} MARGIN_TAU=${MARGIN_TAU:-0.5} MARGIN_TEMP=${MARGIN_TEMP:-0.2}" | tee -a "${run_dir}/run.info"
echo "NOUN_SCHEDULE=${NOUN_SCHEDULE:-constant} NOUN_PROGRESSIVE_START=${NOUN_PROGRESSIVE_START:-36.0} NOUN_PROGRESSIVE_TEMP=${NOUN_PROGRESSIVE_TEMP:-6.0} NOUN_PROGRESSIVE_MIN_SCALE=${NOUN_PROGRESSIVE_MIN_SCALE:-0.0} NOUN_PROGRESSIVE_MAX_SCALE=${NOUN_PROGRESSIVE_MAX_SCALE:-1.5} NOUN_PROGRESSIVE_OBJECT_SCALE=${NOUN_PROGRESSIVE_OBJECT_SCALE:-0.0}" | tee -a "${run_dir}/run.info"
echo "NOUN_CLIP_THRESHOLD=${NOUN_CLIP_THRESHOLD:-${YES_NO_CLIP_THRESHOLD:-0.78}} NOUN_CLIP_TEMP=${NOUN_CLIP_TEMP:-0.03} NOUN_CLIP_SCALE=${NOUN_CLIP_SCALE:-1.0}" | tee -a "${run_dir}/run.info"
echo "NOUN_PRIOR_WORDS=${NOUN_PRIOR_WORDS:-} NOUN_PRIOR_EXTRA_DELTA=${NOUN_PRIOR_EXTRA_DELTA:-0.0} NOUN_PRIOR_START_AFTER=${NOUN_PRIOR_START_AFTER:-0}" | tee -a "${run_dir}/run.info"
echo "NOUN_NOVEL_EXTRA_DELTA=${NOUN_NOVEL_EXTRA_DELTA:-0.0} NOUN_NOVEL_START_AFTER=${NOUN_NOVEL_START_AFTER:-0}" | tee -a "${run_dir}/run.info"
echo "ADAPTIVE_STOP_MODE=${ADAPTIVE_STOP_MODE:-none} ADAPTIVE_STOP_MIN_STEPS=${ADAPTIVE_STOP_MIN_STEPS:-0} ADAPTIVE_STOP_MIN_NOUNS=${ADAPTIVE_STOP_MIN_NOUNS:-0} ADAPTIVE_STOP_MAX_STEPS=${ADAPTIVE_STOP_MAX_STEPS:-0} ADAPTIVE_STOP_NOUN_SLOPE=${ADAPTIVE_STOP_NOUN_SLOPE:-0.0} ADAPTIVE_STOP_MIN_CAP=${ADAPTIVE_STOP_MIN_CAP:-0}" | tee -a "${run_dir}/run.info"
echo "ENABLE_EOS_BIAS=${ENABLE_EOS_BIAS:-False} EOS_BIAS=${EOS_BIAS:-0.0} EOS_BIAS_START=${EOS_BIAS_START:-40.0} EOS_BIAS_TEMP=${EOS_BIAS_TEMP:-6.0} EOS_BIAS_MIN_NOUNS=${EOS_BIAS_MIN_NOUNS:-0} EOS_BIAS_OBJECT_SCALE=${EOS_BIAS_OBJECT_SCALE:-0.0}" | tee -a "${run_dir}/run.info"
echo "NOUN_FLOOR_DELTA=${NOUN_FLOOR_DELTA:--0.01} NOUN_CLIP_EXTRA_DELTA=${NOUN_CLIP_EXTRA_DELTA:--0.01}" | tee -a "${run_dir}/run.info"
echo "LATER_OBJECT_START_AFTER=${LATER_OBJECT_START_AFTER:-1} LATER_OBJECT_SCALE=${LATER_OBJECT_SCALE:-1.0}" | tee -a "${run_dir}/run.info"
echo "OBJECT_DEFERRAL_DELTA=${OBJECT_DEFERRAL_DELTA:-25.0} OBJECT_DEFERRAL_RISK_THRESHOLD=${OBJECT_DEFERRAL_RISK_THRESHOLD:-0.25} OBJECT_DEFERRAL_TOPK=${OBJECT_DEFERRAL_TOPK:-1}" | tee -a "${run_dir}/run.info"
echo "YES_NO_BIAS=${YES_NO_BIAS:-0.0} YES_NO_CLIP_THRESHOLD=${YES_NO_CLIP_THRESHOLD:-0.78}" | tee -a "${run_dir}/run.info"
echo "YES_NO_BIAS_MODE=${YES_NO_BIAS_MODE:-constant} YES_NO_MARGIN_TAU=${YES_NO_MARGIN_TAU:-1.0} YES_NO_MARGIN_TEMP=${YES_NO_MARGIN_TEMP:-0.5}" | tee -a "${run_dir}/run.info"
echo "CLIP_LOCAL_VERIFY=${CLIP_LOCAL_VERIFY:-False} CLIP_LOCAL_GRID=${CLIP_LOCAL_GRID:-2} CLIP_LOCAL_INCLUDE_CENTER=${CLIP_LOCAL_INCLUDE_CENTER:-True}" | tee -a "${run_dir}/run.info"
echo "RISK_METRIC=${RISK_METRIC:-none} RISK_THRESHOLD=${RISK_THRESHOLD:-0.1} ENABLE_NP_CACHE=${ENABLE_NP_CACHE:-False}" | tee -a "${run_dir}/run.info"
echo "ENABLE_PHRASE_ROLLBACK=${ENABLE_PHRASE_ROLLBACK:-False} PHRASE_ROLLBACK_MAX=${PHRASE_ROLLBACK_MAX:-2} PHRASE_ROLLBACK_BAN_STEPS=${PHRASE_ROLLBACK_BAN_STEPS:-1}" | tee -a "${run_dir}/run.info"
echo "MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}" | tee -a "${run_dir}/run.info"

chair_log="${run_dir}/chair.log"
chair_port="$(free_port)"
${TORCHRUN_CMD} --nnodes=1 --nproc_per_node=1 --master_port "${chair_port}" eval_bench/chair_eval_llava.py \
  "${common_args[@]}" \
  --data_path "${data_path}" \
  --anno_path "${anno_path}" \
  --log_path ./logs/chair \
  --out_path ./chair_results/llava-v1.5-7b \
  --num_eval_samples "${CHAIR_SAMPLES:-500}" \
  --max_new_tokens "${MAX_NEW_TOKENS:-64}" \
  --experiment_index "${exp}" \
  --degf_enable_phrase_rollback "${ENABLE_PHRASE_ROLLBACK:-False}" \
  --degf_phrase_rollback_max "${PHRASE_ROLLBACK_MAX:-2}" \
  --degf_phrase_rollback_ban_steps "${PHRASE_ROLLBACK_BAN_STEPS:-1}" \
  --auto_eval_chair True 2>&1 | tee "${chair_log}"

chair_result="./chair_results/llava-v1.5-7b/exp_$(printf '%03d' "${exp}")_result.jsonl"
if [ "${SKIP_POPE_ON_BAD_CHAIR:-True}" = "True" ] && [ -s "${chair_result}" ]; then
  chair_bad="$(python3 - "${chair_result}" "${CHAIR_SKIP_MAX_CHAIRS:-20.0}" "${CHAIR_SKIP_MAX_CHAIRI:-7.5}" <<'PY'
import json
import sys

path, max_chairs, max_chairi = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
with open(path, "r") as f:
    metrics = json.load(f).get("overall_metrics", {})
chairs = float(metrics.get("CHAIRs", 999.0)) * 100.0
chairi = float(metrics.get("CHAIRi", 999.0)) * 100.0
print("1" if chairs > max_chairs or chairi > max_chairi else "0")
PY
)"
  if [ "${chair_bad}" = "1" ]; then
    echo "[EarlyStop] CHAIR is clearly below the unified-method bar; skipping POPE to save GPU." | tee -a "${run_dir}/summary.txt"
    ${PYTHON_CMD} scripts/summarize_chair_pope.py \
      --run_dir "${run_dir}" \
      --chair_result "${chair_result}" \
      --out "${run_dir}/summary.json" | tee -a "${run_dir}/summary.txt"
    exit 0
  fi
fi

for split in random popular adversarial; do
  pope_log="${run_dir}/pope_${split}.log"
  pope_port="$(free_port)"
  ${TORCHRUN_CMD} --nnodes=1 --nproc_per_node=1 --master_port "${pope_port}" eval_bench/pope_eval_llava.py \
    "${common_args[@]}" \
    --data_path "${data_path}" \
    --pope_path "${pope_root}/coco_pope_${split}.json" \
    --log_path ./logs/pope \
    --max_new_tokens 3 \
    --degf_enable_yes_no_logit_bias "${ENABLE_YES_NO_BIAS:-False}" \
    --degf_yes_no_logit_bias "${YES_NO_BIAS:-0.0}" \
    --degf_yes_no_bias_mode "${YES_NO_BIAS_MODE:-constant}" \
    --degf_yes_no_clip_threshold "${YES_NO_CLIP_THRESHOLD:-0.78}" \
    --degf_yes_no_clip_scale "${YES_NO_CLIP_SCALE:-1.0}" \
    --degf_yes_no_margin_tau "${YES_NO_MARGIN_TAU:-1.0}" \
    --degf_yes_no_margin_temp "${YES_NO_MARGIN_TEMP:-0.5}" 2>&1 | tee "${pope_log}"
  latest_internal_log="$(sed -n 's/.*Run log file: //p' "${pope_log}" | tail -n1)"
  if [ -n "${latest_internal_log}" ]; then
    cp "${latest_internal_log}" "${pope_log}"
  fi
done

${PYTHON_CMD} scripts/summarize_chair_pope.py \
  --run_dir "${run_dir}" \
  --chair_result "${chair_result}" \
  --out "${run_dir}/summary.json" | tee "${run_dir}/summary.txt"
