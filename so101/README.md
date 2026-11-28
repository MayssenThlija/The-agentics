# SO-101 + LeRobot, dockerized

One Docker image (`so101-lerobot:0.7.0`) with [LeRobot](https://github.com/huggingface/lerobot)
v0.7.0 (the SO-101 SDK), its Feetech servo driver, cameras, recording, training (ACT,
Diffusion, SmolVLA, pi0/pi0.5) and the remote-inference policy server. The same image runs:

- **next to the robot**: USB servo boards, cameras, teleop, recording, local inference
- **on a GPU box / H100 cluster**: training (multi-GPU via `torchrun`) and policy serving

Two ways to make the arm do the task, both behind the same robot interface:

- **Imitation learning** (ACT, SmolVLA, pi0.5 trained on our demonstrations): [IMITATION_LEARNING.md](IMITATION_LEARNING.md)
- **Classic controller** (overhead camera finds the box -> nearest recorded demo -> grasp check -> verify):
  [scripts/serve_scripted.py](scripts/serve_scripted.py), run with `make scripted-server` (dashboard on :8000)

Everything you'd want to keep (HF cache, datasets, calibration, checkpoints) lives in
`./data` on the host and is mounted at `/data`. Containers are throwaway.

```
Dockerfile              image (CUDA 13 torch 2.15; `make build-cu126` for older drivers)
compose.yaml            services: so101 (robot+GPU), train (GPU), policy-server
compose.nogpu.yaml      override for a robot laptop without NVIDIA GPU (NOGPU=1)
compose.mac.yaml        override for Docker Desktop on a Mac (picked automatically on macOS)
Makefile                every workflow step - run `make help`
.env.example            ports, arm ids, cameras, HF user, task  -> copy to .env
configs/policy_server.yaml   remote-inference server config for SO-101 + 1 camera
host/usbip.sh           USB over WiFi (USB/IP) attach/detach/watch
host/mac-usbip.sh       Mac: attach boards shared by longcable into Docker Desktop's VM
host/udev-setup.sh      stable /dev/so101_follower + /dev/so101_leader names
cluster/*.sbatch        Slurm + Apptainer jobs for H100 training and policy serving
scripts/check_env.py    smoke test (GPU, driver, serial ports, cameras)
```

## 1. Build and check

```bash
make env          # creates .env with your UID/GID; edit HF_USER etc.
make build        # ~15 GB image
make check        # torch/CUDA/GPU, lerobot, feetech driver, serial ports, cameras
make train-smoke  # 200 ACT steps on the public lerobot/svla_so101_pickplace dataset
```

Requirements on the host: Docker + NVIDIA Container Toolkit, NVIDIA driver >= 580.65
(for the CUDA 12 build: `make build-cu126`, driver >= 525, set `IMAGE=...-cu126` in .env).
No GPU on the robot machine? Use `NOGPU=1 make ...`. On a Mac, see section 4b.

## 2. First-time robot setup

Plug in the servo board(s) by USB, **or** over WiFi (section 4). Then:

```bash
make find-port              # tells you which /dev/ttyACM* is which arm
make udev-install           # optional, recommended: /dev/so101_follower, /dev/so101_leader
                            # (survives replug + usbip re-attach; updates .env)
make setup-follower         # one-time motor ID/baudrate setup, one motor at a time
make setup-leader
make calibrate-follower     # move every joint through its full range when asked
make calibrate-leader
make find-cameras           # test frames land in outputs/captured_images
```

Set `CAMERAS` in `.env`, e.g.
`CAMERAS={front: {type: opencv, index_or_path: /dev/video0, width: 640, height: 480, fps: 30}}`.
Calibration is written to `./data/calibration/` and keyed by `FOLLOWER_ID`/`LEADER_ID`;
keep those ids stable.

The `so101` container mounts `/dev` with cgroup rules for tty/video devices, so a robot
plugged in (or usbip-attached) **after** the container started still works. You don't need
`chmod 666 /dev/ttyACM0`: the container runs with the `dialout` group.

## 3. Teleop, record, train, run

```bash
make teleop                                  # DISPLAY_DATA=true shows rerun (needs a display)
make hf-login                                # once, if you want to push to the Hub
make record EPISODES=30 TASK="Pick up the red cube" PUSH=true
make datasets                                # record adds a timestamp; get the full name here
make train TRAIN_DATASET=$HF_USER/so101_pickplace_20261128_120000 STEPS=30000
make rollout                                 # run the checkpoint locally on the follower
```

Anything after `ARGS=` goes straight to the LeRobot command, e.g.
`make train ARGS="--policy.type=smolvla --policy.path=lerobot/smolvla_base"`.
For anything else: `make shell`, and all `lerobot-*` commands are on the PATH.

## 4. USB over WiFi (USB/IP)

The servo board stays plugged into a small Linux machine next to the arm (Raspberry Pi,
old laptop). USB/IP forwards the raw USB device, so it shows up here as a normal
`/dev/ttyACM*` and nothing else changes. This PC already has `usbip` and `vhci_hcd`.

On the robot-side machine (once per boot):

```bash
sudo apt install usbip          # Ubuntu: linux-tools-generic
sudo modprobe usbip_host
sudo usbipd -D                  # TCP 3240, trusted network only (no auth)
usbip list -l                   # board shows as 1a86:55d3 (QinHeng CH343) or similar
sudo usbip bind -b <busid>      # once per board (follower and leader)
```

Here:

```bash
make usbip-list   USBIP_HOST=raspberrypi.local
make usbip-attach USBIP_HOST=raspberrypi.local      # then: make find-port / make check
./host/usbip.sh watch raspberrypi.local             # re-attach automatically if WiFi drops
```

**Latency caveat.** The Feetech bus is request/response, so every servo read and write in
the 30 Hz control loop pays a WiFi round trip. Good 5 GHz WiFi is usually OK for teleop and
recording. Crowded hackathon WiFi can make motion jerky. If it does, run the control loop on
the machine next to the arm and send only observations and actions over the network: put
the **policy** on the GPU with `make policy-server` and run `make rollout-remote` on the
robot-side machine. Remote inference tolerates network latency by design.

## 4b. Running on the Mac the arm is plugged into

Over the VPN, every servo read costs a ~25 ms round trip, so teleop manages about 12 Hz.
On the Mac itself the same USB/IP hop is local, so the control loop can run at full speed.

How it works: Docker on macOS runs containers inside a Linux VM, which can't see Mac USB
devices directly. Docker Desktop (>= 4.35) supports USB/IP into that VM, and longcable
already *is* a USB/IP server. `host/mac-usbip.sh` attaches the boards from longcable into the
VM via `host.docker.internal`, and the containers then see an ordinary `/dev/ttyACM*`. The
Makefile detects macOS and switches to `compose.mac.yaml`: CPU image, no NVIDIA, privileged
`so101` container, no `/dev`/X11 mounts.

Linux containers on a Mac get no GPU (neither Apple nor AMD/Intel), so the Mac runs the arms: calibrate,
teleop, record and small-policy rollouts on CPU. Training stays on the PC or the H100. For
GPU inference, run `make policy-server` on the PC and `make rollout-remote
ENDPOINT=tcp/10.66.66.10:7447` on the Mac. Remote inference tolerates the VPN latency.

**Trained policy drives the arm (ACT / SmolVLA / pi0.5), with the recorder image:**

```bash
# PC (4070): serves one checkpoint; the server config is derived from the checkpoint itself
make policy-server MODEL=henrisauer/so101_act_orange     # or so101_smolvla / so101_pi05
# Mac: same $R as for recording, cameras via mac_cams.sh as for recording; type /start
$R rollout act "grasp the orange box"                     # or: smolvla / pi05 (sets the camera rename)
```

`/subtask <text>` changes the instruction, `/reset` goes back to the start pose, `/stop` quits.
`-e ENDPOINT=tcp/<pc>:7447` if the PC isn't 10.66.66.10; `-e ENCODING=raw` sends lossless frames.
The PC's ufw must let the Mac reach tcp 7447: `sudo ufw allow from 10.66.66.0/24 to any port 7447 proto tcp`.

```bash
# on the Mac (Docker Desktop installed and running):
rsync -av --exclude data/hf --exclude data/cache --exclude data/outputs \
  <you>@10.66.66.10:OwnProjects/hackaton-so101/ ~/hackaton-so101/   # brings calibration + .env.mac
cd ~/hackaton-so101 && cp .env.mac .env
# image: Intel Mac = same amd64 image as the PC, so copy it (~4 GB) or build it (~15 min):
ssh <you>@10.66.66.10 docker save so101-lerobot:0.7.0-cpu | docker load
#   or: make build      (CPU-only torch, on any Mac)

# free the boards on the PC first, a USB/IP device can only have one client:
#   PC:  sudo usbip detach -p 0; sudo usbip detach -p 1      (ports: `usbip port`)
make usbip-attach       # longcable may ask you to "Allow" Docker's VM; fills ports in .env
make check              # both /dev/ttyACM* with their serials (+ /dev/video* if a camera is shared)
make teleop
make usbip-detach       # when done, hands the boards back to longcable
```

`make usbip-attach` picks the follower and leader ports from `FOLLOWER_SERIAL` and
`LEADER_SERIAL` in `.env`, since `ttyACM` numbers follow attach order. Keep `MOTOR_TIMEOUT_MS`
empty on the Mac; the default 50 ms is plenty locally.

Without Docker: LeRobot also runs natively on macOS
(`uv venv -p 3.12 && uv pip install 'lerobot[feetech,core_scripts]'`). There the boards are
`/dev/tty.usbmodem*` and the Apple GPU is available (`--policy.device=mps`), but longcable
must not be holding the boards.

## 5. H100 cluster

Clusters normally run Apptainer/Singularity or enroot/Pyxis instead of Docker. Both import
this image as-is.

**Get the image there**, either via a registry
```bash
make push REGISTRY=ghcr.io/<you>                  # after docker login
# cluster:  apptainer build so101-lerobot_0.7.0.sif docker://ghcr.io/<you>/so101-lerobot:0.7.0
```
or as a file
```bash
make save && rsync -P so101-lerobot.tar <login-node>:<project-dir>/
# cluster:  apptainer build so101-lerobot_0.7.0.sif docker-archive://so101-lerobot.tar
```
**Check the driver first:** `nvidia-smi` on a compute node. If the driver is below 580.65,
use `make build-cu126` and ship `so101-lerobot:0.7.0-cu126` instead.

**Copy this repo** (for `cluster/` and `configs/`) and your data:
```bash
rsync -a --exclude data ./ <login-node>:<project-dir>/
rsync -a data/hf/lerobot/<hf_user>/ <login-node>:$SCRATCH/so101-data/hf/lerobot/<hf_user>/   # local datasets
```

**Train** (single node, all GPUs, DDP via torchrun):
```bash
sbatch cluster/train.sbatch <hf_user>/so101_pickplace_20261128_120000 act --steps=30000 --batch_size=64
sbatch --gpus-per-node=1 cluster/train.sbatch <dataset> smolvla --policy.path=lerobot/smolvla_base
```
The effective batch size is `batch_size × GPUs`. LeRobot does not rescale the LR for you.
For big models add `--accelerator.mixed_precision=bf16`, or shard them with
`--parallelism.dp_shard=8`.

**Compute nodes without internet:** datasets you recorded and rsynced to
`$SCRATCH/so101-data/hf/lerobot/<hf_user>/<name>` load offline as they are. For Hub
datasets, download them on the login node and pass `--dataset.root` explicitly. Without
`--dataset.root`, LeRobot tries to re-sync a `--local-dir` download from the Hub:
```bash
apptainer exec --bind $SCRATCH/so101-data:/data so101-lerobot_0.7.0.sif \
  hf download lerobot/svla_so101_pickplace --repo-type dataset --local-dir /data/datasets/svla_so101_pickplace
export HF_HUB_OFFLINE=1
sbatch cluster/train.sbatch lerobot/svla_so101_pickplace act --dataset.root=/data/datasets/svla_so101_pickplace
```

enroot/Pyxis instead of Apptainer:
`srun --container-image=ghcr.io#<you>/so101-lerobot:0.7.0 --container-mounts=$SCRATCH/so101-data:/data ...`
followed by the same `torchrun ... lerobot-train` command as in `cluster/train.sbatch`.

**Serve a policy from the H100 to the robot here:**
```bash
sbatch cluster/policy-server.sbatch /data/outputs/train/<run>/checkpoints/last/pretrained_model
# the job log prints the node name; then on the robot computer:
ssh -N -L 7447:<compute-node>:7447 <you>@<login-node>
make remote-ping    ENDPOINT=tcp/127.0.0.1:7447            # no robot needed: checks link + turnaround
make rollout-remote ENDPOINT=tcp/127.0.0.1:7447            # type /start
```
The same works on this PC: `make policy-server` in one terminal and
`make rollout-remote` in another.

Or skip the round trip: rsync the checkpoint back (`data/outputs/train/...`) and
`make rollout MODEL=/data/outputs/train/<run>/checkpoints/last/pretrained_model`.

## Troubleshooting

- `make check` shows a port as "no read/write permission": the board was plugged in before
  udev finished, or the host has an odd tty group. `make udev-install` sets mode 0666.
- Ports swap between `ttyACM0` and `ttyACM1`: use `make udev-install`.
- Camera frames with a solid green band at the bottom: the camera is sending raw YUYV, and
  over USB/IP those frames arrive truncated. Add `fourcc: MJPG` to the camera in `CAMERAS`.
  Measured with the kit's webcam over the VPN: MJPG 640×480 ≈ 26 fps with 0% bad frames,
  YUYV 100% truncated.
- rerun / keyboard controls (`←`/`→`/`Esc` during record) need a display. Run make from a
  desktop terminal. If X refuses, run `xhost +si:localuser:$USER`.
- Training is slow on this PC: check `nvidia-smi` for other GPU users.
- Want to hack on LeRobot itself? The source is in the image at `/opt/lerobot` (installed
  editable). For persistent changes, mount a checkout over it in `compose.yaml`.
