#!/bin/bash
# When the ACT run (container so101-act) stops: serve its last checkpoint on :7447, then
# resume training from that checkpoint (same step count + optimizer) in container so101-act2.
cd ~/OwnProjects/hackaton-so101
docker wait so101-act >/dev/null
C=$(readlink data/outputs/act_carton/checkpoints/last)
echo "[$(date +%T)] serving checkpoint $C"
make policy-server MODEL=/data/outputs/act_carton/checkpoints/$C/pretrained_model > /tmp/policy_server.log 2>&1 &
sleep 20
docker rm -f so101-act2 >/dev/null 2>&1
docker run -d --name so101-act2 --gpus all --shm-size=8g -u "$(id -u):$(id -g)" -e HOME=/data/home -e HF_HOME=/data/hf \
  -v "$PWD/data:/data" --entrypoint /opt/lerobot/.venv/bin/lerobot-train so101-lerobot:0.7.0 \
  --config_path=/data/outputs/act_carton/checkpoints/last/pretrained_model/train_config.json --resume=true
echo "[$(date +%T)] training resumed"
