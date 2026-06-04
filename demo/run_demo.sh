#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DEMO_ROOT="${DEMO_ROOT:-${PROJECT_ROOT}/demo_runs/single_sample}"
SAMPLE_ID="${SAMPLE_ID:-0}"
TEMPLATE="${TEMPLATE:-${PROJECT_ROOT}/input/dispersion_long_left1000_highstand_v29_v27_scaled1p6.kvlp}"
KVL_ROOT="${KVL_ROOT:-${DEMO_ROOT}/sedsimple_kvl_dataset}"
WORK_ROOT="${WORK_ROOT:-${DEMO_ROOT}/work}"
SECTION_ROOT="${SECTION_ROOT:-${DEMO_ROOT}/section_dataset}"
MASK_ROOT="${MASK_ROOT:-${DEMO_ROOT}/facies_mask_dataset}"
FSM_DIR="${FSM_DIR:-}"
JAVA_BIN="${JAVA_BIN:-}"
SEED="${SEED:-20260501}"

mkdir -p "${DEMO_ROOT}"

echo "[demo] project root: ${PROJECT_ROOT}"
echo "[demo] output root:  ${DEMO_ROOT}"

echo "[demo] step 1/4: generate and run one SedSimple sample"
python "${PROJECT_ROOT}/data_initialization/generate_sedsimple_kvl_dataset.py" \
  --template "${TEMPLATE}" \
  --output-root "${KVL_ROOT}" \
  --start-id "${SAMPLE_ID}" \
  --count 1 \
  --seed "${SEED}" \
  --reuse-existing

DISPERSION_OUT="${KVL_ROOT}/${SAMPLE_ID}/output/dispersion_out.kvl"
if [[ ! -s "${DISPERSION_OUT}" ]]; then
  echo "[demo] missing SedSimple output: ${DISPERSION_OUT}" >&2
  echo "[demo] make sure Simple/sedSimple is installed and available on PATH." >&2
  exit 1
fi

if [[ -z "${FSM_DIR}" ]]; then
  echo "[demo] FSM_DIR is required for synthetic seismic generation." >&2
  echo "[demo] obtain the Java FSM module from:" >&2
  echo "[demo] https://github.com/huigcig/The-Geologically-informed-AI-workflow" >&2
  exit 1
fi

echo "[demo] step 2/4: build property volumes, synthetic seismic and one section"
POST_ARGS=(
  --dataset-root "${KVL_ROOT}"
  --work-root "${WORK_ROOT}"
  --training-root "${SECTION_ROOT}"
  --start-id "${SAMPLE_ID}"
  --end-id "${SAMPLE_ID}"
  --start-sample-index 0
  --max-sections 1
  --axis x
  --slice-spacing-m 100.0
  --wells-min 2
  --wells-max 4
  --preview-count 1
  --reuse-existing
  --fsm-dir "${FSM_DIR}"
)
if [[ -n "${JAVA_BIN}" ]]; then
  POST_ARGS+=(--java-bin "${JAVA_BIN}")
fi
python "${PROJECT_ROOT}/data_postprocessing/build_section_training_dataset.py" "${POST_ARGS[@]}"

echo "[demo] step 3/4: convert section sample to facies-mask diffusion format"
python "${PROJECT_ROOT}/data_postprocessing/build_facies_mask_dataset.py" \
  --source-root "${SECTION_ROOT}" \
  --out-root "${MASK_ROOT}" \
  --sample-count 1 \
  --overwrite

echo "[demo] step 4/4: visualize dataset sample"
python "${PROJECT_ROOT}/visualization/visualize_facies_masks.py" \
  --dataset-root "${MASK_ROOT}" \
  --sample-count 1

echo "[demo] done"
echo "[demo] section dataset: ${SECTION_ROOT}"
echo "[demo] facies-mask dataset: ${MASK_ROOT}"
