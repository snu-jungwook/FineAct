#!/bin/bash
#SBATCH --job-name=groot_stage2_gr1_100demos_action_dit_discrete_ctf_future_eccv_rebuttal
#SBATCH --nodes=1
#SBATCH --gpus=2
#SBATCH --partition=sjw_alinlab
#SBATCH --output=out/%j-groot_stage2_gr1_100demos_action_dit_discrete_ctf_future_eccv_rebuttal.out
#SBATCH --error=out/%j-groot_stage2_gr1_100demos_action_dit_discrete_ctf_future_eccv_rebuttal.err
#SBATCH --comment "groot_stage2_gr1_100demos_action_dit_discrete_ctf_future_eccv_rebuttal"

# Variant A (CTF, default l=3, m=8): action_dit_discrete_ctf with future-step QFormer.
# Stage2 ONLY — loads existing stage1 (current-step QFormer) checkpoint and switches to
# qformer_input_time=future. QFormer is frozen so the future-step features re-route
# through the (already-trained) QFormer weights without additional pretraining.
#
# vision-token-num=0 keeps action_head.future_tokens uncreated (no future-token concat
# to DiT input). Model.forward gating triggers second backbone pass on input_2 because
# qformer_input_time=='future'. Discrete CTF aux loss off (lambda=0) — heads are
# present from stage1 ckpt but unused for loss.

set -ex
export PATH="$HOME/.local/bin:$PATH"
export WANDB_API_KEY="${WANDB_API_KEY:?set WANDB_API_KEY}"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"


source /sjw_alinlab1/home/jungwook/miniconda3/bin/activate gr00t

SEED=42
STAGE1_CKPT=/sjw_alinlab1/home/jungwook/Isaac-GR00T/checkpoints_eccv_rebuttal/stage1_qformer_action_dit_discrete_ctf/finetune_gr1_100demos/checkpoint-60000
STAGE2_CKPT_DIR="checkpoints_eccv_rebuttal/stage2_ft_gr1_100demos/action_dit_discrete_ctf_future_seed${SEED}"
DATA_DIR=/storage1/sjw_dataset/dataset/robocasa_gr1_tabletop/sim_100demos

python scripts/gr00t_finetune_flare_qformer_action_dit_discrete_ctf.py \
    --dataset-path $DATA_DIR \
    --output-dir $STAGE2_CKPT_DIR \
    --data-config fourier_gr1_arms_waist_flare \
    --embodiment-tag new_embodiment \
    --base-model-path "nvidia/GR00T-N1.5-3B" \
    --run-name "stage2_ft_gr1_100demos_qpt_60k_action_dit_discrete_ctf_future_seed${SEED}_GR00T_N1.5" \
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
    --qformer-checkpoint-path $STAGE1_CKPT \
    --openvla-discrete-action-loss-lambda 0 \
    --keep_pretrained_action_head_when_no_load \
    --ctf-num-levels 3 \
    --ctf-num-bins 8 \
    --seed $SEED \
    --video-backend "decord"
