#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=2

/home/ciram25-liurp/anaconda3/envs/DeGF/bin/torchrun \
  --nnodes=1 \
  --nproc_per_node=1 \
  --master_port 58731 \
  eval_bench/chair_eval_llava.py \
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
  --degf_enable_np_cache False \
  --degf_enable_phrase_rollback True \
  --degf_phrase_rollback_max 2 \
  --degf_phrase_rollback_ban_steps 1 \
  --degf_enable_sd_logit_intervention True \
  --degf_enable_noun_logit_penalty False \
  --degf_sd_score_norm raw \
  --degf_sd_lambda 1.0 \
  --degf_sd_topk 4 \
  --degf_sd_timestep 800 \
  --degf_sd_timesteps 800 \
  --degf_sd_model_path /home/ciram25-liurp/models/stable-diffusion-v1-5 \
  --degf_sd_guidance_scale 1.0 \
  --degf_sd_unet_batch_size 0 \
  --degf_sd_seed 1234 \
  --num_eval_samples 500 \
  --max_new_tokens 64 \
  --experiment_index 68 \
  --auto_eval_chair True
