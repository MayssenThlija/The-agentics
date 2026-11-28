# Imitation learning on the SO-101

The robot learns a task **by copying human demonstrations**. A person moves the leader arm, the
follower arm copies it, and we record what the robot sees (two cameras) and how its joints move.
A neural network is then trained to answer one question: *given these camera images and this arm
pose, which joint positions should come next?* It predicts a whole chunk of the next movements at
once (about 1-3 seconds), which keeps the motion smooth.

This is the learned counterpart of the classic controller (`scripts/serve_scripted.py`): both are
served through the same robot interface, so the arm can switch between them with one setting.

## The three policies

| | ACT | SmolVLA | pi0.5 |
|---|---|---|---|
| what it is | Action Chunking Transformer, ~52M parameters, trained from scratch | small vision-language-action model (~450M), pretrained on community robot data | Physical Intelligence's 3B vision-language-action model |
| reads the task text | no (one model per task) | yes | yes |
| trained on | RTX 4070, batch 8 | A100 80GB (RunPod), batch 32 | A100 80GB (RunPod), batch 16, bf16, gradient checkpointing |
| weights | GitHub release `so101-models-v1` (below) | HF `henrisauer/so101_smolvla` (private) | HF `henrisauer/so101_pi05` (private) |

## Trained models

| model | task (exact text) | data | training | result |
|---|---|---|---|---|
| **ACT carton** `so101_act_carton.zip` | `grab the oragne box and put it into the cartonage` | the 33 carton recordings ([`recordings/carton_30/`](../recordings/carton_30/)) | 46,000 steps (still improving) | same data as the classic controller, for a direct comparison |
| **ACT orange** `so101_act_orange.zip` | `grasp the orange box` | 10, then 15 "grasp the orange box" episodes | 20,000 + 11,000 steps | best learned policy on the robot so far |
| **SmolVLA** | 5 tasks, e.g. `grasp the orange box`, `put the orange box in the zone` | 20 episodes (2 tasks), then 44 episodes (5 tasks) | 10,000 + 5,000 steps | weaker than ACT: ~9 demos per task is too little; ~50 per task is the usual target |
| **pi0.5** | `grasp the orange box`, `grasp the black box` | the first 20 episodes | 2,000 steps (~2 s/step on an A100) | too few steps to be useful; needs 8.8 GB, tight on a 12 GB GPU |

Recordings: all 95 episodes as small videos in [`recordings/`](../recordings/) (both cameras side by side).
**Camera names**: in the 33 carton recordings `wrist` is the fixed overhead camera and `front` the
gripper camera; the earlier sessions used other placements. A model must be run with the same
cameras in the same roles as its training data.

**What we learned**: one task with many demos beats many tasks with few demos (ACT on 15 demos of
one task beat SmolVLA on 44 demos spread over 5 tasks). Restarting a run on new data resets the
learning-rate schedule and costs progress; one long run is better.

## How it runs on the robot

```
Mac (arm + cameras)                                   GPU PC (RTX 4070)
lerobot-rollout  --- camera frames + joint angles -->  policy server  (make policy-server MODEL=...)
 30 Hz servo loop <-- chunks of joint targets -------  ACT / SmolVLA / pi0.5  on tcp :7447
```

The servo loop stays on the robot computer at full speed; only images (JPEG) and joint angles go
over the network, and the answer is a chunk of future joint targets, so network delay does not
make the arm jerky. `scripts/serve_policy.py` reads the checkpoint and writes the matching server
config (camera names, rename map for SmolVLA) automatically.

### Run a model

On the GPU PC:
```bash
# ACT from the GitHub release
gh release download so101-models-v1 --repo MayssenThlija/The-agentics -p 'so101_act_carton.zip' -D data/models
unzip data/models/so101_act_carton.zip -d data/models/
make policy-server MODEL=/data/models/so101_act_carton

# SmolVLA / pi0.5 from the Hugging Face Hub (needs an HF token with access)
make policy-server MODEL=henrisauer/so101_smolvla
```
On the Mac (the arm is plugged in there), with `mac_cams.sh` streaming the cameras:
```bash
docker run --rm -it --privileged --pid=host -p 9090:9090 -v ~/so101-data:/data \
  -e ENDPOINT=tcp/<GPU PC>:7447 so101-rec rollout act "grab the oragne box and put it into the cartonage"
```
then type `/start` (`/subtask <text>` changes the instruction for SmolVLA/pi0.5, `/reset`, `/stop`).

### Train a model

Locally (`make help` lists everything):
```bash
make train POLICY=act TRAIN_DATASET=local/so101_boxes RUN_NAME=act_carton STEPS=50000 BATCH=8
```
On a rented cloud GPU (RunPod; the pod installs LeRobot, trains until DEADLINE, pushes every
1000-step checkpoint to the Hub and deletes itself):
```bash
HF_TOKEN=... DATASET=<hf_user>/<dataset> MODEL_REPO=<hf_user>/<model> DEADLINE=<epoch-seconds> \
TRAIN_ARGS="--policy.path=lerobot/smolvla_base --batch_size=32" \
  cloud/runpod.sh up smolvla "NVIDIA A100 80GB PCIe"
```
On a Slurm/H100 cluster: `cluster/train.sbatch` (see README section 5).
