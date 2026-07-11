 #!/usr/bin/env bash
set -euo pipefail

BASE=/fp/homes01/u01/ec-noorf/IN5550-Oblig1/Oblig2
BLIND_GZ=/fp/projects01/ec403/IN5550/obligatories/2/blind_test.jsonl.gz
BLIND_JSONL=$BASE/results_task_c/blind_test.jsonl

# pass model path as arg1, else default to best B2 model
MODEL_CKPT="${1:-$BASE/results_task_b_best/b2_train_en_de_es/model.pt}"
OUT_JSONL=$BASE/results_task_c/pred_blind.jsonl

mkdir -p "$BASE/results_task_c"

module purge
module load nlpl-pytorch/2.6.0-foss-2024a-cuda-12.6.0-Python-3.12.3
module load nlpl-transformers/4.55.4-foss-2024a-Python-3.12.3
module load nlpl-accelerate/1.9.0-foss-2024a-Python-3.12.3

export PYTHONNOUSERSITE=1
export NO_TORCH_COMPILE=1

gzip -cd "$BLIND_GZ" > "$BLIND_JSONL"

python3 predict.py \
  --model_ckpt "$MODEL_CKPT" \
  --input_path "$BLIND_JSONL" \
  --output_path "$OUT_JSONL"

echo "Prediction file: $OUT_JSONL"
wc -l "$OUT_JSONL"
head -n 2 "$OUT_JSONL"

