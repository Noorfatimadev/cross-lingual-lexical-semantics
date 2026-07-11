#!/usr/bin/env bash
set -euo pipefail

# Set these from Task A best configuration.
# Example:
# BEST_MODEL=/fp/projects01/ec403/hf_models/mmBERT-base \
# BEST_POOLING=target BEST_LOSS=emd_full BEST_EPOCHS=10 \
# B2_LANGS=en,de,es bash run_task_b.sh
BEST_LOSS="${BEST_LOSS:-emd_full}"
BEST_POOLING="${BEST_POOLING:-target}"
BEST_MODEL="${BEST_MODEL:-/fp/projects01/ec403/hf_models/mmBERT-base}"
BEST_EPOCHS="${BEST_EPOCHS:-10}"
BEST_BATCH_SIZE="${BEST_BATCH_SIZE:-16}"
BEST_LR="${BEST_LR:-2e-5}"
BEST_HEAD_HIDDEN="${BEST_HEAD_HIDDEN:-256}"
BEST_DROPOUT="${BEST_DROPOUT:-0.2}"
BEST_SEED="${BEST_SEED:-42}"
B2_LANGS="${B2_LANGS:-en,de,es}"

DATA_ROOT="${DATA_ROOT:-/fp/projects01/ec403/IN5550/obligatories/2}"
OUT="${OUT:-results_task_b}"
mkdir -p "${OUT}"

pick_split_file() {
  local lang="$1"
  if [[ -f "${DATA_ROOT}/${lang}/validation.jsonl" ]]; then
    echo "${DATA_ROOT}/${lang}/validation.jsonl"
    return 0
  fi
  if [[ -f "${DATA_ROOT}/${lang}/dev.jsonl" ]]; then
    echo "${DATA_ROOT}/${lang}/dev.jsonl"
    return 0
  fi
  echo "Missing validation/dev file for language: ${lang}" >&2
  exit 1
}

# Train files
EN_TRAIN="${DATA_ROOT}/en/train.jsonl"
DE_TRAIN="${DATA_ROOT}/de/train.jsonl"
ZH_TRAIN="${DATA_ROOT}/zh/train.jsonl"
ES_TRAIN="${DATA_ROOT}/es/train.jsonl"

# Dev files
EN_DEV="$(pick_split_file en)"
DE_DEV="$(pick_split_file de)"
ZH_DEV="$(pick_split_file zh)"
ES_DEV="$(pick_split_file es)"
RU_DEV="$(pick_split_file ru)"
NO_DEV="$(pick_split_file no)"

# B1: four source-language models
for SRC in en de zh es; do
  case "${SRC}" in
    en) TRAIN="${EN_TRAIN}" ;;
    de) TRAIN="${DE_TRAIN}" ;;
    zh) TRAIN="${ZH_TRAIN}" ;;
    es) TRAIN="${ES_TRAIN}" ;;
  esac

  RUN="b1_train_${SRC}"
  python3 train_wic.py \
    --train_path "${TRAIN}" \
    --dev_path "${NO_DEV}" \
    --model_name_or_path "${BEST_MODEL}" \
    --pooling "${BEST_POOLING}" \
    --loss "${BEST_LOSS}" \
    --epochs "${BEST_EPOCHS}" \
    --max_length "${BEST_MAX_LENGTH:-256}" \
    --batch_size "${BEST_BATCH_SIZE}" \
    --lr "${BEST_LR}" \
    --head_hidden "${BEST_HEAD_HIDDEN}" \
    --dropout "${BEST_DROPOUT}" \
    --seed "${BEST_SEED}" \
    --run_name "${RUN}" \
    --save_dir "${OUT}" | tee "${OUT}/${RUN}.log"

  python3 eval_multilingual.py \
    --model_ckpt "${OUT}/${RUN}/model.pt" \
    --dev_paths \
      en="${EN_DEV}" \
      de="${DE_DEV}" \
      zh="${ZH_DEV}" \
      es="${ES_DEV}" \
      ru="${RU_DEV}" \
      no="${NO_DEV}" \
    --out_csv "${OUT}/${RUN}_eval_all_langs.csv" | tee -a "${OUT}/${RUN}.log"
done

# B2: user-designed multilingual train set
declare -A TRAIN_MAP
TRAIN_MAP[en]="${EN_TRAIN}"
TRAIN_MAP[de]="${DE_TRAIN}"
TRAIN_MAP[zh]="${ZH_TRAIN}"
TRAIN_MAP[es]="${ES_TRAIN}"

B2_RUN_TAG="$(echo "${B2_LANGS}" | tr ',' '_')"
MULTI_TRAIN="${OUT}/b2_train_${B2_RUN_TAG}.jsonl"
> "${MULTI_TRAIN}"
for L in $(echo "${B2_LANGS}" | tr ',' ' '); do
  if [[ -z "${TRAIN_MAP[$L]:-}" ]]; then
    echo "Unsupported B2 language in B2_LANGS: ${L}" >&2
    exit 1
  fi
  cat "${TRAIN_MAP[$L]}" >> "${MULTI_TRAIN}"
done

B2_RUN_NAME="b2_train_${B2_RUN_TAG}"

python3 train_wic.py \
  --train_path "${MULTI_TRAIN}" \
  --dev_path "${NO_DEV}" \
  --model_name_or_path "${BEST_MODEL}" \
  --pooling "${BEST_POOLING}" \
  --loss "${BEST_LOSS}" \
  --epochs "${BEST_EPOCHS}" \
    --max_length "${BEST_MAX_LENGTH:-256}" \
  --batch_size "${BEST_BATCH_SIZE}" \
  --lr "${BEST_LR}" \
  --head_hidden "${BEST_HEAD_HIDDEN}" \
  --dropout "${BEST_DROPOUT}" \
  --seed "${BEST_SEED}" \
  --run_name "${B2_RUN_NAME}" \
  --save_dir "${OUT}" | tee "${OUT}/${B2_RUN_NAME}.log"

python3 eval_multilingual.py \
  --model_ckpt "${OUT}/${B2_RUN_NAME}/model.pt" \
  --dev_paths \
    en="${EN_DEV}" \
    de="${DE_DEV}" \
    zh="${ZH_DEV}" \
    es="${ES_DEV}" \
    ru="${RU_DEV}" \
    no="${NO_DEV}" \
  --out_csv "${OUT}/${B2_RUN_NAME}_eval_all_langs.csv" | tee -a "${OUT}/${B2_RUN_NAME}.log"

python3 summarize_task_b.py \
  --results_dir "${OUT}" \
  --b2_run_name "${B2_RUN_NAME}" | tee -a "${OUT}/task_b_summary.log"

echo "Task B experiments complete."
