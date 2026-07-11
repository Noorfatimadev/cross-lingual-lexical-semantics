#!/bin/bash
#SBATCH --job-name=wic_task_b
#SBATCH --output=/fp/homes01/u01/ec-noorf/IN5550-Oblig1/Oblig2/results_task_b/slurm_%j.out
#SBATCH --error=/fp/homes01/u01/ec-noorf/IN5550-Oblig1/Oblig2/results_task_b/slurm_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

cd /fp/homes01/u01/ec-noorf/IN5550-Oblig1/Oblig2

module purge
module load nlpl-pytorch/2.6.0-foss-2024a-cuda-12.6.0-Python-3.12.3
module load nlpl-transformers/4.55.4-foss-2024a-Python-3.12.3
module load nlpl-accelerate/1.9.0-foss-2024a-Python-3.12.3

export PYTHONNOUSERSITE=1
export NO_TORCH_COMPILE=1
export PYTHONUNBUFFERED=1

# use smaller batch to avoid OOM kill
DATA_ROOT=$PWD/data_wic \
BEST_MODEL=/fp/projects01/ec403/hf_models/mmBERT-base \
BEST_POOLING=target \
BEST_LOSS=emd_full \
BEST_EPOCHS=10 \
BEST_BATCH_SIZE=4 \
B2_LANGS=en,de,es \
OUT=$PWD/results_task_b \
bash run_task_b.sh

