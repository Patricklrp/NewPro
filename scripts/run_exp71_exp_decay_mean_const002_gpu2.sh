#!/usr/bin/env bash
set -euo pipefail

cd /home/ciram25-liurp/DeGF_new

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTHONUNBUFFERED=1

TORCHRUN_CMD="torchrun"
if [ "${CONDA_DEFAULT_ENV:-}" != "DeGF" ] && command -v conda >/dev/null 2>&1; then
  TORCHRUN_CMD="conda run -n DeGF torchrun"
fi

master_port=$(python3 - <<'PY'
import socket
s = socket.socket()
s.bind(("", 0))
print(s.getsockname()[1])
s.close()
PY
)

echo "[$(date +%F_%T)] start exp=71 gpu=${CUDA_VISIBLE_DEVICES} schedule=exp_decay tau=32 mean_target=0.02 delta=-0.04554535313721629 port=${master_port}"

${TORCHRUN_CMD} --nnodes=1 --nproc_per_node=1 --master_port "${master_port}" eval_bench/chair_eval_llava.py \
  --seed 42 \
  --model_path /home/ciram25-liurp/models/llava-v1.5-7b \
  --model_base llava \
  --data_path /home/ciram25-liurp/dataset/coco/val2014 \
  --anno_path /home/ciram25-liurp/dataset/coco/annotations/instances_val2014.json \
  --log_path ./logs/chair \
  --out_path ./chair_results/llava-v1.5-7b \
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
  --degf_noun_penalty_delta -0.04554535313721629 \
  --degf_noun_penalty_topk 4 \
  --degf_noun_penalty_roles noun \
  --degf_noun_penalty_schedule exp_decay \
  --degf_noun_penalty_schedule_steps 32 \
  --degf_noun_penalty_hold_steps 8 \
  --degf_noun_penalty_decay_tau 32.0 \
  --degf_noun_penalty_dynamic_mode none \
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
  --experiment_index 71 \
  --auto_eval_chair True

echo "[$(date +%F_%T)] done exp=71"
