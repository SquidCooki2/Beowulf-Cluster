#!/bin/bash
#SBATCH --job-name=pipeline_cpu
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
if [[ "${SKIP_ENV_SETUP:-0}" != 1 ]]; then
    module load "${CONDA_MODULE:-anaconda3}"
    source activate "${CONDA_ENV:-beowulf}"
fi
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python3 -m hpc.pipeline "$@"
