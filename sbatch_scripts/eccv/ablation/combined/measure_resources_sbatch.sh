#!/bin/bash
#SBATCH --job-name=measure_train_resources
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=sjw_alinlab,h100
#SBATCH --output=out/%j-measure_train_resources.out
#SBATCH --error=out/%j-measure_train_resources.err
#SBATCH --comment "stage2 param + GPU memory measurement for the three ablation variants"

# Runs each variant in a SEPARATE python process so the GPU starts cold each
# time (otherwise the previous variant's caching allocator skews the peak).
# Per-device batch size matches the training sbatch scripts (32).

set -ex
export PATH="$HOME/.local/bin:$PATH"
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"

source /sjw_alinlab1/home/jungwook/miniconda3/bin/activate gr00t

cd /sjw_alinlab1/home/jungwook/Isaac-GR00T

DATASET=/storage1/sjw_dataset/dataset/robocasa_gr1_tabletop/sim_100demos
MODALITY_JSON="${DATASET}/meta/modality.json"
OUT=/tmp/measure_train_memory_$$

for VARIANT in base action_dit ctf; do
    echo "=========================================="
    echo "Measuring variant: ${VARIANT}"
    echo "=========================================="
    python scripts/measure_train_memory.py \
        --variant "${VARIANT}" \
        --base-model-path "nvidia/GR00T-N1.5-3B" \
        --dataset-path "${DATASET}" \
        --modality-json "${MODALITY_JSON}" \
        --batch-size 32 \
        --num-steps 5 \
        --warmup-steps 1 \
        --output-dir "${OUT}/${VARIANT}"
done

echo "All variants measured. Grep 'CSV:' lines in the .out file for the table."
