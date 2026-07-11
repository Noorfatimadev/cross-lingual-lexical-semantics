# Cross-Lingual Lexical Semantics


## Data

Assignment data path on Fox:

`/fp/projects01/ec403/IN5550/obligatories/2`

The scripts use local prepared files under:

`data_wic/<lang>/train.jsonl` and `data_wic/<lang>/validation.jsonl`

Languages used:
- train: `en`, `de`, `es`, `ru`, `zh`
- validation: `en`, `de`, `es`, `ru`, `zh`, `no`

---

## Task A
Files:
- Word_Embeddings_Baseline.py
- multilingual_wic.py
- pooling_comparison.py
- loss_comparison.py

The baseline embedding model uses Glove6b.300d as an embedding file. 



The results and the output of the experiments (statistics and plots) have been added to a report.

## Task B

### Best configuration used

- Model: `mmBERT-base`
- Pooling: `target`
- Loss: `emd_median`
- Epochs: `5`
- Batch size: `8`

### Run Task B

```bash
bash run_task_b.sh
```

or (SLURM):

```bash
sbatch run_task_b_best.slurm
```

### Main result on Norwegian (`no`)

From `results_task_b_best/task_b_b2_vs_best_b1.csv`:

- **B1 best** (single source `de`): alpha `0.481994`, acc `0.682217`
- **B2 multilingual** (`en+de+es`): alpha `0.568440`, acc `0.694996`

B2 improves over B1 on Norwegian.

---

## Task C

### Blind test file

`/fp/projects01/ec403/IN5550/obligatories/2/blind_test.jsonl.gz`

### Run prediction

```bash
bash run_task_c.sh
```

Output file:

`results_task_c/pred_blind.jsonl`

Produced output:
- `7672` lines
- JSONL format with predicted `median_label`

---

## Optional sanity check on Norwegian validation

```bash
python3 predict.py \
  --model_ckpt results_task_b_best/b2_train_en_de_es/model.pt \
  --input_path data_wic/no/validation.jsonl \
  --output_path results_task_c/pred_no_dev.jsonl

python3 evaluation.py results_task_c/pred_no_dev.jsonl data_wic/no/validation.jsonl
```

Observed score:
- Krippendorff's alpha: `0.5044`
- Accuracy: `0.6950`

---

## Model availability

### Final model on Fox

`/fp/homes01/u01/ec-noorf/Assigment2_NLP/results_task_b_best/b2_train_en_de_es/model.pt`

### Model split files

The original source archive includes split checkpoint parts, but they are not tracked in this GitHub repo because GitHub rejects files larger than 100 MB.

Included here:
- `models/b2_train_en_de_es/model.pt.sha256`
- `models/b2_train_en_de_es/reconstruct_model.sh`

Reconstruct and verify:

```bash
bash models/b2_train_en_de_es/reconstruct_model.sh
```

---

## Key files

## File-by-file description

- `train_wic.py`: Main training script for transformer-based WiC models. Handles epochs, optimizer, loss computation, validation, and checkpoint saving.
- `wic_data.py`: Dataset and collator logic. Reads JSONL WiC data, tokenizes sentence pairs, and builds target-word masks for target pooling.
- `wic_model.py`: Model definitions built on top of transformer encoders. Implements BOS pooling and target-word pooling heads.
- `wic_losses.py`: Loss implementations used in experiments (cross-entropy, MSE, EMD variants).
- `utils.py`: Utility helpers such as JSONL read/write, seed setup, and metric support functions used by scripts.
- `eval_multilingual.py`: Evaluates a trained model on multiple language validation sets and writes per-language metrics.
- `summarize_task_b.py`: Aggregates Task B outputs into summary tables/files (B1 matrix and B2 vs best B1 comparison).
- `run_task_b.sh`: End-to-end Task B runner script controlled by environment variables (model, pooling, loss, epochs, language set, output dir).
- `run_task_b_best.slurm`: SLURM launcher for the selected best Task B configuration on Fox.
- `predict.py`: Inference script. Loads checkpoint and writes predicted `median_label` for each JSONL input item.
- `run_task_c.sh`: Task C wrapper script for blind test prediction generation.
- `evaluation.py`: Provided evaluation script computing Krippendorff's alpha (ordinal) and accuracy.
- `results_task_b_best/task_b_b1_matrix.csv`: B1 cross-lingual evaluation matrix (train-language vs eval-language metrics).
- `results_task_b_best/task_b_b2_vs_best_b1.csv`: Direct Norwegian comparison: best B1 model vs B2 multilingual model.
- `results_task_b_best/task_b_summary.md`: Text summary of Task B experiment outcomes.
- `results_task_c/pred_blind.jsonl`: Final blind test predictions submitted for Task C.

---

## Minimal reproducible commands

```bash
# Task B
bash run_task_b.sh

# Task C
bash run_task_c.sh
```
