#!/bin/bash
#SBATCH --job-name=groot_combined_franka_open_airfryer_action_dit_discrete_ctf_seed42_eccv_rebuttal
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --partition=sjw_alinlab,h100
#SBATCH --output=out/%j-groot_combined_franka_open_airfryer_action_dit_discrete_ctf_seed42_eccv_rebuttal.out
#SBATCH --error=out/%j-groot_combined_franka_open_airfryer_action_dit_discrete_ctf_seed42_eccv_rebuttal.err
#SBATCH --comment "groot_combined_franka_open_airfryer_action_dit_discrete_ctf_seed42_eccv_rebuttal"

# Method 2: action_dit_discrete_ctf with default ctf-num-levels=3, ctf-num-bins=8.
# Combined stage1 (CTF aux loss on) -> stage2 (frozen QFormer, CTF aux loss off).

set -ex
export PATH="$HOME/.local/bin:$PATH"
export WANDB_API_KEY="${WANDB_API_KEY:?set WANDB_API_KEY}"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"


source /sjw_alinlab1/home/jungwook/miniconda3/bin/activate gr00t

SEED=42
STAGE1_CKPT_DIR="checkpoints_eccv_rebuttal/stage1_action_dit_discrete_ctf/franka_open_airfryer_seed${SEED}"
STAGE2_CKPT_DIR="checkpoints_eccv_rebuttal/stage2_ft_franka_open_airfryer/stage1_qpt_60k_action_dit_discrete_ctf_seed${SEED}"
DATA_DIR=/sjw_alinlab2/home/jimin/workspace/dataset/rldx_dataset/open_airfryer_v1_lerobot_eef_resized
# ============================================================================
# Stage 1: pretrain QFormer + DiT (discrete CTF aux loss on, l=3, m=8 default)
# ============================================================================
python scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py \
    --dataset-path $DATA_DIR \
    --output-dir $STAGE1_CKPT_DIR \
    --data-config real_franka_eef \
    --embodiment-tag new_embodiment \
    --base-model-path "nvidia/GR00T-N1.5-3B" \
    --run-name "stage1_franka_open_airfryer_action_dit_discrete_ctf_seed${SEED}_GR00T_N1.5" \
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
    --no-load-action-head \
    --video-backend "decord" \
    --openvla-discrete-action-loss-lambda 1.0 \
    --openvla-num-bins 256 \
    --openvla-discrete-head-hidden-ratio 4.0 \
    --openvla-modality-json-path "/sjw_alinlab2/home/jimin/workspace/dataset/rldx_dataset/pnp_egg_rldx_lerobot_eef_resized/meta/modality.json" \
    --openvla-discrete-action-dim 7 \
    --openvla-per-step-action-min -1 -1 -1 -1 -1 -1 0 \
    --openvla-per-step-action-max 1 1 1 1 1 1 1 \
    --ctf-num-levels 3 \
    --ctf-num-bins 8 \
    --seed $SEED

# ============================================================================
# Stage 2: fine-tune from stage1 QFormer (frozen), discrete CTF aux loss off
# ============================================================================
python scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py \
    --dataset-path $DATA_DIR \
    --output-dir $STAGE2_CKPT_DIR \
    --data-config real_franka_eef \
    --embodiment-tag new_embodiment \
    --base-model-path "nvidia/GR00T-N1.5-3B" \
    --run-name "stage2_ft_franka_open_airfryer_qpt_60k_action_dit_discrete_ctf_seed${SEED}_GR00T_N1.5" \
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
    --no-load-action-head \
    --freeze-qformer-stage2 \
    --qformer-checkpoint-path /sjw_alinlab1/home/jungwook/Isaac-GR00T/${STAGE1_CKPT_DIR}/checkpoint-60000 \
    --openvla-discrete-action-loss-lambda 0 \
    --keep_pretrained_action_head_when_no_load \
    --video-backend "decord" \
    --ctf-num-levels 3 \
    --ctf-num-bins 8 \
    --seed $SEED
