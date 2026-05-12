#!/bin/bash
#SBATCH --job-name=groot_combined_swx_action_dit_discrete_ctf_b4_eccv_rebuttal
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --partition=sjw_alinlab
#SBATCH --output=out/%j-groot_combined_swx_action_dit_discrete_ctf_b4_eccv_rebuttal.out
#SBATCH --error=out/%j-groot_combined_swx_action_dit_discrete_ctf_b4_eccv_rebuttal.err
#SBATCH --comment "groot_combined_swx_action_dit_discrete_ctf_b4_eccv_rebuttal"

set -ex
export PATH="$HOME/.local/bin:$PATH"
export WANDB_API_KEY="${WANDB_API_KEY:?set WANDB_API_KEY}"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"


source /sjw_alinlab1/home/jungwook/miniconda3/bin/activate gr00t

STAGE1_CKPT_DIR="checkpoints_eccv_rebuttal/stage1_action_dit_discrete_ctf/swx_b4"
STAGE2_CKPT_DIR="checkpoints_eccv_rebuttal/stage2_ft_swx/stage1_qpt_60k_action_dit_discrete_ctf_b4"
DATA_DIR=/storage1/sjw_dataset/dataset/huggingface/lerobot/shared/bridge_orig_lerobot

# ============================================================================
# Stage 1: pretrain QFormer + DiT (discrete CTF aux loss on)
#   ctf-num-levels=3, ctf-num-bins=4   (fine-grained=4^3=64 effective bins)
# ============================================================================
#python scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py \
#    --dataset-path $DATA_DIR \
#    --output-dir $STAGE1_CKPT_DIR \
#    --data-config bridge_flare_kty \
#    --embodiment-tag new_embodiment \
#    --base-model-path "nvidia/GR00T-N1.5-3B" \
#    --run-name "stage1_swx_action_dit_discrete_ctf_b4_GR00T_N1.5" \
#    --num-gpus 2 \
#    --batch-size 32 \
#    --max-steps 60000 \
#    --save-steps 10000 \
#    --training-stage stage1 \
#    --use-qformer \
#    --num-qformer-queries 64 \
#    --num-reasoning-tokens 0 \
#    --qformer-num-layers 4 \
#    --qformer-num-heads 8 \
#    --qformer-dropout 0.0 \
#    --qformer-mlp-ratio 4.0 \
#    --qformer-align-layers 12 \
#    --qformer-loss-lambda 0 \
#    --flare-align-layers 12 \
#    --flare-loss-lambda 0 \
#    --dit-action-loss-lambda 1 \
#    --vision-token-num 0 \
#    --no-load-action-head \
#    --video-backend "torchvision_av" \
#    --openvla-discrete-action-loss-lambda 1.0 \
#    --openvla-num-bins 256 \
#    --openvla-discrete-head-hidden-ratio 4.0 \
#    --openvla-discrete-action-dim 7 \
#    --discrete-action-indices 6 \
#    --openvla-per-step-action-min -1 -1 -1 -3.1416 -3.1416 -3.1416 0 \
#    --openvla-per-step-action-max 1 1 1 3.1416 3.1416 3.1416 1 \
#    --ctf-num-levels 3 \
#    --ctf-num-bins 4

# ============================================================================
# Stage 2: fine-tune from stage1 QFormer (frozen), discrete CTF aux loss off
#   ctf-num-levels/bins kept at (3,4) for arch parity (heads are unused at λ=0)
# ============================================================================
python scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py \
    --dataset-path $DATA_DIR \
    --output-dir $STAGE2_CKPT_DIR \
    --data-config bridge_flare_kty \
    --embodiment-tag new_embodiment \
    --base-model-path "nvidia/GR00T-N1.5-3B" \
    --run-name "stage2_ft_swx_qpt_60k_action_dit_discrete_ctf_b4_GR00T_N1.5" \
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
    --video-backend "torchvision_av" \
    --ctf-num-levels 3 \
    --ctf-num-bins 4 \
    --resume
