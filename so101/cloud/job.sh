#!/bin/bash
# One training job: (install LeRobot if missing) -> lerobot-train until DEADLINE -> every new
# checkpoint (save_freq) is pushed to MODEL_REPO on the HF Hub (one commit per checkpoint,
# main = latest). Then the RunPod pod deletes itself.
#
# env: HF_TOKEN DATASET MODEL_REPO DEADLINE(epoch s) TRAIN_ARGS  [DATASET_ROOT RUN_NAME OUT RP_KEY]
set -uo pipefail
export PATH=/opt/lerobot/.venv/bin:/root/.local/bin:/root/lerobot/.venv/bin:$PATH
RUN_NAME=${RUN_NAME:-run}
OUT=${OUT:-/root/out/$RUN_NAME}
log() { echo "[$(date +%H:%M:%S)] $*"; }

bye() {  # delete the pod (cloud only); on failure wait 15 min so the log can be read
  rc=$?
  [ -n "${RUNPOD_POD_ID:-}" ] || exit $rc
  [ "${FAILED:-0}" = 1 ] && { log "FAILED - pod deletes itself in 15 min"; sleep 900; }
  log "deleting pod $RUNPOD_POD_ID"
  curl -s -H "Content-Type: application/json" -H "Authorization: Bearer ${RP_KEY:-}" \
    -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$RUNPOD_POD_ID\\\"}) }\"}" \
    https://api.runpod.io/graphql || runpodctl remove pod "$RUNPOD_POD_ID"
}
trap bye EXIT
FAILED=1

if ! command -v lerobot-train >/dev/null; then
  log "installing LeRobot v0.7.0"
  (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg git >/dev/null) || true
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  git clone -q --depth 1 --branch v0.7.0 https://github.com/huggingface/lerobot.git /root/lerobot || exit 1
  cd /root/lerobot
  uv sync --locked --python 3.12 --extra training --extra smolvla --extra pi || exit 1
  # locked torch is CUDA 13; on a CUDA-12 driver swap to the cu126 build (like the Dockerfile)
  drv=$(nvidia-smi | grep -o 'CUDA Version: [0-9]*' | grep -o '[0-9]*$')
  if [ "${drv:-13}" -lt 13 ]; then
    log "driver is CUDA $drv -> torch cu126"
    cuda=$(uv pip list --format freeze | grep -o '^nvidia-[a-z0-9-]*-cu1[0-9]*' | tr '\n' ' ')
    uv pip uninstall torch torchvision $cuda
    uv pip install --torch-backend cu126 "torch>=2.7,<2.15" "torchvision>=0.22,<0.30" || exit 1
  fi
  cd /root
fi
python -c "import torch;assert torch.cuda.is_available();print('GPU',torch.cuda.get_device_name())" || exit 1

# inputs may still be arriving: wait for the dataset (version tag = push finished) and for
# gated repos in WAIT_GATED (e.g. paligemma license). Give up 10 min before the deadline.
log "waiting for inputs: ${DATASET_ROOT:+(local) }$DATASET ${WAIT_GATED:-}"
python - <<'EOF'
import os, sys, time
from huggingface_hub import HfApi, hf_hub_download
a, dl = HfApi(), int(os.environ["DEADLINE"]) - 600
def ready_dataset():
    return any(t.name.startswith("v3") for t in a.list_repo_refs(os.environ["DATASET"], repo_type="dataset").tags)
def ready_gated(r):
    hf_hub_download(r, "tokenizer_config.json"); return True
checks = [] if os.environ.get("DATASET_ROOT") else [("dataset " + os.environ["DATASET"], ready_dataset)]
checks += [("gated " + r, lambda r=r: ready_gated(r)) for r in os.environ.get("WAIT_GATED", "").split()]
for name, ok in checks:
    n = 0
    while True:
        try:
            if ok(): print("ready:", name, flush=True); break
        except Exception as e:
            if n % 6 == 0: print("not ready:", name, type(e).__name__, flush=True)
        if time.time() > dl: print("gave up waiting for", name, flush=True); sys.exit(3)
        n += 1; time.sleep(20)
EOF
rc=$?
[ $rc = 3 ] && { FAILED=0; exit 1; }   # nothing to train on: delete the pod right away
[ $rc = 0 ] || exit 1

python - <<'EOF' || exit 1
import os; from huggingface_hub import HfApi
HfApi().create_repo(os.environ["MODEL_REPO"], exist_ok=True, private=True)
print("model repo", os.environ["MODEL_REPO"])
EOF

push() {  # push checkpoint $1 (e.g. 003000)
  MODEL_DIR="$OUT/checkpoints/$1/pretrained_model" STEP="$1" python - <<'EOF'
import os; from huggingface_hub import HfApi
HfApi().upload_folder(repo_id=os.environ["MODEL_REPO"], folder_path=os.environ["MODEL_DIR"],
                      commit_message=f"step {int(os.environ['STEP'])}")
print("pushed step", int(os.environ["STEP"]), "->", os.environ["MODEL_REPO"], flush=True)
EOF
}
uploader() {
  pushed=""
  while true; do
    last=$(readlink "$OUT/checkpoints/last" 2>/dev/null)
    last=${last##*/}
    if [ -n "$last" ] && [ "$last" != "$pushed" ]; then push "$last" && pushed=$last; fi
    [ -e /tmp/train_done ] && [ "$last" = "$pushed" ] && break
    sleep 20
  done
}
rm -f /tmp/train_done
uploader & UP=$!

left=$(( DEADLINE - $(date +%s) ))
log "training until $(date -d @$DEADLINE +%H:%M) (${left}s): $TRAIN_ARGS"
eval "timeout --signal=INT --kill-after=30 $left lerobot-train \
  --dataset.repo_id=$DATASET ${DATASET_ROOT:+--dataset.root=$DATASET_ROOT} \
  --policy.device=cuda --policy.push_to_hub=false --save_freq=1000 --log_freq=100 \
  --steps=200000 --num_workers=${NUM_WORKERS:-8} --output_dir=$OUT --job_name=$RUN_NAME $TRAIN_ARGS"
rc=$?
log "lerobot-train ended rc=$rc (124 = deadline reached)"
touch /tmp/train_done
wait $UP
log "done; latest checkpoint is main of https://huggingface.co/$MODEL_REPO"
[ -e "$OUT/checkpoints/last" ] && FAILED=0
