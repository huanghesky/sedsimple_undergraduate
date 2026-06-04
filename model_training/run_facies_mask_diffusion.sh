#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-check}"

DATA_ROOT="${DATA_ROOT:-/home/huanghe/facies_mask_dataset}"
SOURCE_ROOT="${SOURCE_ROOT:-/home/huanghe/sedsimple_4_23/output/training_dataset_raw_java_sections_x6_16_masked_v2}"
RUN_DIR="${RUN_DIR:-/home/huanghe/facies_mask_runs}"
SAMPLE_COUNT="${SAMPLE_COUNT:-3000}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-120}"
VAL_MAX_BATCHES="${VAL_MAX_BATCHES:-12}"
DDIM_STEPS="${DDIM_STEPS:-50}"
SEISMIC_KEY="${SEISMIC_KEY:-seismic}"
RANDOM_MASK_FRACTION="${RANDOM_MASK_FRACTION:-0.0}"
GPU="${GPU:-2}"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${RUN_DIR}"

echo "[env] GPU=${GPU}"
echo "[env] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

if [[ "${MODE}" == "check" ]]; then
  python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
PY
  python -m py_compile \
    facies_diffusion_core.py \
    build_facies_mask_dataset.py \
    train_facies_diffusion.py \
    eval_facies_diffusion.py \
    visualize_facies_masks.py \
    plot_training_curves.py
elif [[ "${MODE}" == "build" ]]; then
  python build_facies_mask_dataset.py \
    --source-root "${SOURCE_ROOT}" \
    --out-root "${DATA_ROOT}" \
    --sample-count "${SAMPLE_COUNT}" \
    --random-mask-fraction "${RANDOM_MASK_FRACTION}" \
    --allow-missing
elif [[ "${MODE}" == "viz-data" ]]; then
  python visualize_facies_masks.py \
    --dataset-root "${DATA_ROOT}" \
    --sample-count "${VIZ_COUNT:-8}" \
    --seismic-key "${SEISMIC_KEY}"
elif [[ "${MODE}" == "train" ]]; then
  python train_facies_diffusion.py \
    --data-root "${DATA_ROOT}" \
    --out-dir "${RUN_DIR}" \
    --sample-count "${SAMPLE_COUNT}" \
    --seismic-key "${SEISMIC_KEY}" \
    --batch-size "${BATCH_SIZE}" \
    --epochs "${EPOCHS}" \
    --base-channels 96 \
    --prediction-type x0 \
    --schedule cosine \
    --x0-weight 1.0 \
    --aux-weight 1.0 \
    --rgt-weight 0.2 \
    --clip-x0 1.0 \
    --val-max-batches "${VAL_MAX_BATCHES}" \
    --amp
elif [[ "${MODE}" == "resume" ]]; then
  python train_facies_diffusion.py \
    --data-root "${DATA_ROOT}" \
    --out-dir "${RUN_DIR}" \
    --sample-count "${SAMPLE_COUNT}" \
    --seismic-key "${SEISMIC_KEY}" \
    --batch-size "${BATCH_SIZE}" \
    --epochs "${EPOCHS}" \
    --base-channels 96 \
    --prediction-type x0 \
    --schedule cosine \
    --x0-weight 1.0 \
    --aux-weight 1.0 \
    --rgt-weight 0.2 \
    --clip-x0 1.0 \
    --val-max-batches "${VAL_MAX_BATCHES}" \
    --amp \
    --resume "${RUN_DIR}/latest.pt"
elif [[ "${MODE}" == "eval" ]]; then
  CKPT="${CKPT:-${RUN_DIR}/best.pt}"
  python eval_facies_diffusion.py \
    --checkpoint "${CKPT}" \
    --data-root "${DATA_ROOT}" \
    --out-dir "${RUN_DIR}/eval" \
    --ddim-steps "${DDIM_STEPS}"
elif [[ "${MODE}" == "viz-eval" ]]; then
  python visualize_facies_masks.py \
    --dataset-root "${DATA_ROOT}" \
    --eval-dir "${RUN_DIR}/eval" \
    --sample-count "${VIZ_COUNT:-8}" \
    --seismic-key "${SEISMIC_KEY}"
elif [[ "${MODE}" == "plot" ]]; then
  python plot_training_curves.py \
    --run-dir "${RUN_DIR}" \
    --out-dir "${RUN_DIR}/training_plots"
else
  echo "Usage: bash run_facies_mask_diffusion.sh {check|build|viz-data|train|resume|eval|viz-eval|plot}" >&2
  exit 2
fi
