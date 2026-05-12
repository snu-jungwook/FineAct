#!/bin/bash
#SBATCH --job-name=groot_combined_openarm_base_seed42_eccv_rebuttal
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --partition=sjw_alinlab,h100
#SBATCH --output=out/%j-groot_combined_openarm_base_seed42_eccv_rebuttal.out
#SBATCH --error=out/%j-groot_combined_openarm_base_seed42_eccv_rebuttal.err
#SBATCH --comment "groot_combined_openarm_base_seed42_eccv_rebuttal"

# Method 1: vanilla baseline. No QFormer, no FLARE alignment, no discrete head.
# Single-stage (stage2-only) since there is no QFormer to pretrain.
# Reference: sbatch_scripts/eccv/train/qformer/stage2_ft/swx/gr1_100/base.sh

set -ex
export PATH="$HOME/.local/bin:$PATH"
export WANDB_API_KEY="${WANDB_API_KEY:?set WANDB_API_KEY}"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"


source /sjw_alinlab1/home/jungwook/miniconda3/bin/activate gr00t

SEED=42
CKPT_DIR="checkpoints_eccv_rebuttal/stage2_ft_openarm/base_seed${SEED}"
DATA_DIR=(
    /storage1/sjw_dataset/dataset/huggingface/lerobot/openarm_teleop_v3/bottle/
    /storage1/sjw_dataset/dataset/huggingface/lerobot/openarm_teleop_v3/cup/
    /storage1/sjw_dataset/dataset/huggingface/lerobot/openarm_teleop_v3/doll/
    /storage1/sjw_dataset/dataset/huggingface/lerobot/openarm_teleop_v3/snack/
)
python scripts_FINEACT/gr00t_finetune_flare_qformer_action_dit.py \
    --dataset-path ${DATA_DIR[@]} \
    --output-dir $CKPT_DIR \
    --data-config real_open_arm_joint \
    --embodiment-tag new_embodiment \
    --base-model-path "nvidia/GR00T-N1.5-3B" \
    --run-name "stage2_ft_openarm_base_seed${SEED}_GR00T_N1.5" \
    --num-gpus 2 \
    --batch-size 32 \
    --max-steps 60000 \
    --save-steps 10000 \
    --training-stage stage2 \
    --no-use-qformer \
    --num-qformer-queries 0 \
    --num-reasoning-tokens 0 \
    --qformer-loss-lambda 0 \
    --flare-loss-lambda 0 \
    --vision-token-num 0 \
    --no-load-action-head \
    --keep_pretrained_action_head_when_no_load \
    --seed $SEED \
    --video-backend "decord"
