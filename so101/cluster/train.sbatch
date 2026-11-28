#!/bin/bash
# Train a LeRobot policy on one H100 node with the so101-lerobot image (Apptainer).
#
#   sbatch cluster/train.sbatch <dataset_repo_id> [policy=act] [extra lerobot-train args...]
#   sbatch cluster/train.sbatch me/so101_pickplace_20261128_120000 act --steps=30000 --batch_size=32
#   sbatch --gpus-per-node=1 cluster/train.sbatch me/so101_pickplace_... smolvla \
#          --policy.path=lerobot/smolvla_base
#
# Env overrides: SIF (image), DATA (persistent dir, mounted at /data), RUN_NAME, HF_TOKEN.
# Adjust the #SBATCH lines to your cluster (partition/account/gres naming differs per site).
#SBATCH --job-name=so101-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=gpu
##SBATCH --account=myproject
set -euo pipefail

DATASET=${1:?usage: sbatch cluster/train.sbatch <dataset_repo_id> [policy] [args...]}
POLICY=${2:-act}
shift $(( $# >= 2 ? 2 : $# ))

SIF=${SIF:-$PWD/so101-lerobot_0.7.0.sif}
DATA=${DATA:-${SCRATCH:-$PWD}/so101-data}
RUN_NAME=${RUN_NAME:-${POLICY}_so101_${SLURM_JOB_ID:-local}}
NGPU=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
mkdir -p "$DATA" logs

echo "node=$(hostname) gpus=$NGPU sif=$SIF data=$DATA run=$RUN_NAME dataset=$DATASET policy=$POLICY"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# --cleanenv keeps host PYTHONPATH/CUDA_* etc. out; pass through only what we need.
# Compute nodes without internet: pre-fetch the dataset on the login node, export
# HF_HUB_OFFLINE=1 and pass --dataset.root=/data/datasets/<name> (see README).
apptainer exec --nv --cleanenv \
  --env HF_TOKEN="${HF_TOKEN:-}" --env HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" \
  --env USER="${USER:-so101}" --env HOME=/data/home \
  --env OMP_NUM_THREADS=8 \
  --bind "$DATA:/data" --bind "$PWD:/workspace" --pwd /workspace \
  "$SIF" bash -c 'mkdir -p /data/home && exec "$@"' _ \
  /opt/lerobot/.venv/bin/torchrun --standalone --nproc-per-node="$NGPU" \
    /opt/lerobot/.venv/bin/lerobot-train \
    --dataset.repo_id="$DATASET" \
    --policy.type="$POLICY" \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --num_workers=6 \
    --output_dir="/data/outputs/train/$RUN_NAME" \
    --job_name="$RUN_NAME" \
    "$@"

echo "done: $DATA/outputs/train/$RUN_NAME/checkpoints/last/pretrained_model"
