#!/bin/bash
# Serve a trained policy from an H100 node for remote inference. The robot computer keeps
# the motors/cameras and streams observations here over Zenoh (TCP 7447).
#
#   sbatch cluster/policy-server.sbatch <checkpoint dir under $DATA, or HF repo id> [extra args]
#   sbatch cluster/policy-server.sbatch /data/outputs/train/act_so101_123/checkpoints/last/pretrained_model
#
# Then on the robot computer (see logs/so101-serve-<jobid>.out for the exact command):
#   ssh -N -L 7447:<compute-node>:7447 <you>@<login-node>
#   make rollout-remote ENDPOINT=tcp/127.0.0.1:7447
#SBATCH --job-name=so101-serve
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=gpu
##SBATCH --account=myproject
set -euo pipefail

MODEL=${1:?usage: sbatch cluster/policy-server.sbatch <checkpoint path or repo id> [args...]}
shift
SIF=${SIF:-$PWD/so101-lerobot_0.7.0.sif}
DATA=${DATA:-${SCRATCH:-$PWD}/so101-data}
PORT=${PORT:-7447}
mkdir -p "$DATA" logs

cat <<EOF
================================================================================
policy server on $(hostname):$PORT  (job ${SLURM_JOB_ID:-?})
On the robot computer:
  ssh -N -L $PORT:$(hostname):$PORT ${USER}@<login-node>
  make rollout-remote ENDPOINT=tcp/127.0.0.1:$PORT
Plain Zenoh TCP is not authenticated - keep it behind the SSH tunnel.
================================================================================
EOF

apptainer exec --nv --cleanenv \
  --env HF_TOKEN="${HF_TOKEN:-}" --env USER="${USER:-so101}" --env HOME=/data/home \
  --bind "$DATA:/data" --bind "$PWD:/workspace" --pwd /workspace \
  "$SIF" bash -c 'mkdir -p /data/home && exec "$@"' _ \
  /opt/lerobot/.venv/bin/lerobot-policy-server \
    --config_path=/workspace/configs/policy_server.yaml \
    --model.repo_or_path="$MODEL" \
    --zenoh.listen_endpoints="[tcp/0.0.0.0:$PORT]" \
    "$@"
