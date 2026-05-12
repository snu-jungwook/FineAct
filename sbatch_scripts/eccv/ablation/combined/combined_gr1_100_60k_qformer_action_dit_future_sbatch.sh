#!/bin/bash
#SBATCH --job-name=groot_combined_gr1_100demos_qformer_action_dit_future_eccv_rebuttal
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --partition=sjw_alinlab
#SBATCH --output=out/%j-groot_combined_gr1_100demos_qformer_action_dit_future_eccv_rebuttal.out
#SBATCH --error=out/%j-groot_combined_gr1_100demos_qformer_action_dit_future_eccv_rebuttal.err
#SBATCH --comment "groot_combined_gr1_100demos_qformer_action_dit_future_eccv_rebuttal"

# Variant B (no-discrete-head): swx-style architecture (gr00t_n1_flare_qformer_action_dit)
#   QFormer reads future-step backbone features instead of current step.
#
# vision-token-num=0 keeps action_head.future_tokens uncreated (no future-token
# concat into DiT input). The model's forward gating was extended to compute
# the second backbone pass when qformer_input_time="future", so input_2 is
# still produced for QFormer even with vision-token-num=0.

set -ex
export PATH="$HOME/.local/bin:$PATH"
export WANDB_API_KEY="${WANDB_API_KEY:?set WANDB_API_KEY}"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"


source /sjw_alinlab1/home/jungwook/miniconda3/bin/activate gr00t

STAGE1_CKPT_DIR="checkpoints_eccv_rebuttal/stage1_qformer_action_dit/gr1_100demos_future"
STAGE2_CKPT_DIR="checkpoints_eccv_rebuttal/stage2_ft_gr1_100demos/stage1_qpt_60k_qformer_action_dit_future"
DATA_DIR=/storage1/sjw_dataset/dataset/robocasa_gr1_tabletop/sim_100demos

# ============================================================================
# Stage 1: train QFormer + DiT (DiT cross-attends to QFormer queries).
#   QFormer input  = future-step (input_2) backbone features.
#   DiT loss only (qformer-loss-lambda=0, flare-loss-lambda=0) — swx pattern.
# ============================================================================
python scripts_FINEACT/gr00t_finetune_flare_qformer_action_dit.py \
    --dataset-path $DATA_DIR \
    --output-dir $STAGE1_CKPT_DIR \
    --data-config fourier_gr1_arms_waist_flare \
    --embodiment-tag new_embodiment \
    --base-model-path "nvidia/GR00T-N1.5-3B" \
    --run-name "stage1_gr1_100_qformer_action_dit_future_GR00T_N1.5" \
    --num-gpus 2 \
    --batch-size 32 \
    --max-steps 60000 \
    --save-steps 10000 \
    --training-stage stage1 \
    --use-qformer \
    --num-qformer-queries 64 \
    --num-reasoning-tokens 0 \
    --qformer-num-layers 4 \
    --qformer-num-heads 8 \
    --qformer-dropout 0.0 \
    --qformer-mlp-ratio 4.0 \
    --qformer-align-layers 12 \
    --qformer-loss-lambda 0 \
    --flare-align-layers 12 \
    --flare-loss-lambda 0 \
    --dit-action-loss-lambda 1 \
    --vision-token-num 0 \
    --qformer-input-time future \
    --no-load-action-head \
    --video-backend "decord"

# ============================================================================
# Stage 2: fine-tune from stage1 QFormer (frozen). DiT cross-attends to backbone
#   features (current step) but QFormer reasoning tokens (computed from future)
#   are added to DiT inputs via num-reasoning-tokens=64 + qformer-loss-lambda.
# ============================================================================
python scripts_FINEACT/gr00t_finetune_flare_qformer_action_dit.py \
    --dataset-path $DATA_DIR \
    --output-dir $STAGE2_CKPT_DIR \
    --data-config fourier_gr1_arms_waist_flare \
    --embodiment-tag new_embodiment \
    --base-model-path "nvidia/GR00T-N1.5-3B" \
    --run-name "stage2_ft_gr1_100demos_qpt_60k_qformer_action_dit_future_GR00T_N1.5" \
    --num-gpus 2 \
    --batch-size 32 \
    --max-steps 60000 \
    --save-steps 10000 \
    --training-stage stage2 \
    --use-qformer \
    --num-qformer-queries 64 \
    --num-reasoning-tokens 64 \
    --qformer-num-layers 4 \
    --qformer-num-heads 8 \
    --qformer-dropout 0.0 \
    --qformer-mlp-ratio 4.0 \
    --qformer-align-layers 12 \
    --qformer-loss-lambda 0.2 \
    --flare-align-layers 12 \
    --flare-loss-lambda 0 \
    --vision-token-num 0 \
    --dit-action-loss-lambda 1 \
    --qformer-input-time future \
    --no-load-action-head \
    --freeze-qformer-stage2 \
    --qformer-checkpoint-path /sjw_alinlab1/home/jungwook/Isaac-GR00T/${STAGE1_CKPT_DIR}/checkpoint-60000 \
    --keep_pretrained_action_head_when_no_load \
    --video-backend "decord"
