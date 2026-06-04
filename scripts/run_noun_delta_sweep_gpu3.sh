#!/usr/bin/env bash
set -euo pipefail

cd /home/ciram25-liurp/DeGF_new

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export PYTHONUNBUFFERED=1

TORCHRUN_CMD="torchrun"
if [ "${CONDA_DEFAULT_ENV:-}" != "DeGF" ] && command -v conda >/dev/null 2>&1; then
  TORCHRUN_CMD="conda run -n DeGF torchrun"
fi

model_path="/home/ciram25-liurp/models/llava-v1.5-7b"
data_path="/home/ciram25-liurp/dataset/coco/val2014"
anno_path="/home/ciram25-liurp/dataset/coco/annotations/instances_val2014.json"
log_path="./logs/chair"
out_path="./chair_results/llava-v1.5-7b"

run_one() {
  local exp="$1"
  local delta="$2"
  local tag
  tag=$(printf "delta_%s" "$delta" | tr -d "-" | tr "." "p")
  local stamp
  stamp=$(date +%Y%m%d_%H%M%S)
  local exp_dir="logs/chair/llava-v1.5-7b/${exp}"
  local bglog="${exp_dir}/background_gpu${CUDA_VISIBLE_DEVICES}_sweep_${tag}_${stamp}.log"
  mkdir -p "$exp_dir"

  echo "[$(date +%F_%T)] start exp=${exp} delta=${delta} gpu=${CUDA_VISIBLE_DEVICES}" | tee -a "$bglog"

  local master_port
  master_port=$(python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

  ${TORCHRUN_CMD} --nnodes=1 --nproc_per_node=1 --master_port "$master_port" eval_bench/chair_eval_llava.py \
    --seed 42 \
    --model_path "$model_path" \
    --model_base llava \
    --data_path "$data_path" \
    --anno_path "$anno_path" \
    --log_path "$log_path" \
    --out_path "$out_path" \
    --use_ritual False \
    --use_vcd False \
    --use_m3id False \
    --use_diffusion True \
    --degf_alpha_pos 3.0 \
    --degf_alpha_neg 1.0 \
    --degf_beta 0.1 \
    --degf_risk_threshold 0.1 \
    --degf_risk_metric none \
    --degf_enable_sd_logit_intervention False \
    --degf_enable_noun_logit_penalty True \
    --degf_noun_penalty_delta "$delta" \
    --degf_noun_penalty_topk 4 \
    --degf_noun_penalty_roles noun \
    --degf_noun_penalty_schedule constant \
    --degf_sd_lambda 0.0 \
    --degf_sd_topk 4 \
    --degf_sd_timestep 800 \
    --degf_sd_timesteps 800 \
    --degf_sd_model_path /home/ciram25-liurp/models/stable-diffusion-v1-5 \
    --degf_sd_score_norm raw \
    --degf_sd_unet_batch_size 0 \
    --degf_sd_seed 1234 \
    --num_eval_samples 500 \
    --max_new_tokens 64 \
    --experiment_index "$exp" \
    --auto_eval_chair True 2>&1 | tee -a "$bglog"

  echo "[$(date +%F_%T)] done exp=${exp} delta=${delta}" | tee -a "$bglog"
}

run_one 59 -0.016
run_one 60 -0.018
run_one 61 -0.020
run_one 62 -0.022
run_one 63 -0.024
