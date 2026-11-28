# SO-101 + LeRobot in Docker.   `make help` lists everything.
# Settings come from .env (see .env.example); any of them can be overridden per call:
#   make calibrate-follower FOLLOWER_PORT=/dev/ttyACM1
#   make train TRAIN_DATASET=me/so101_pickplace_20261128_120000 ARGS="--batch_size=64"
SHELL := /bin/bash
-include .env
export

# Private checkpoints on the Hub: .env's HF_TOKEN, else cloud/.secrets, else `hf auth login`
ifeq ($(strip $(HF_TOKEN)),)
HF_TOKEN := $(shell sed -n 's/^HF_TOKEN=//p' cloud/.secrets 2>/dev/null | head -1)
endif
ifeq ($(strip $(HF_TOKEN)),)
HF_TOKEN := $(shell cat $(HOME)/.cache/huggingface/token 2>/dev/null)
endif
IMAGE         ?= so101-lerobot:0.7.0
IMAGE_CU126   ?= $(IMAGE)-cu126
IMAGE_CPU     ?= $(IMAGE)-cpu
HOST_UID      ?= $(shell id -u)
HOST_GID      ?= $(shell id -g)
DATA_DIR      ?= ./data
FOLLOWER_PORT ?= /dev/ttyACM0
LEADER_PORT   ?= /dev/ttyACM1
FOLLOWER_ID   ?= so101_follower
LEADER_ID     ?= so101_leader
CAMERAS       ?=
HF_USER       ?=
DATASET       ?= so101_pickplace
TASK          ?= Pick up the cube and put it in the box
EPISODES      ?= 20
EPISODE_S     ?= 30
RESET_S       ?= 10
PUSH          ?= false
POLICY        ?= act
STEPS         ?= 20000
BATCH         ?= 8
FPS           ?= 30
DISPLAY_DATA  ?= false
ENDPOINT      ?= tcp/127.0.0.1:7447
USBIP_HOST    ?=
USBIP_BUSID   ?=
REGISTRY      ?=
ARGS          ?=

REPO          ?= $(or $(HF_USER),local)/so101_boxes
TRAIN_DATASET ?= $(or $(HF_USER),local)/$(DATASET)

# macOS (Docker Desktop): CPU image, compose.mac.yaml, USB/IP via Docker Desktop's VM.
MAC := $(filter Darwin,$(shell uname -s))
RUN_NAME      ?= $(POLICY)_so101
MODEL         ?= /data/outputs/train/$(RUN_NAME)/checkpoints/last/pretrained_model

COMPOSE := docker compose $(if $(MAC),-f compose.yaml -f compose.mac.yaml,$(if $(NOGPU),-f compose.yaml -f compose.nogpu.yaml))
RUN     := $(COMPOSE) run --rm so101
TRAIN   := $(COMPOSE) run --rm train
ROBOT    = --robot.type=so101_follower --robot.port=$(FOLLOWER_PORT) --robot.id=$(FOLLOWER_ID) \
           $(if $(strip $(CAMERAS)),--robot.cameras='$(CAMERAS)')
TELEOP   = --teleop.type=so101_leader --teleop.port=$(LEADER_PORT) --teleop.id=$(LEADER_ID)

.DEFAULT_GOAL := help
.PHONY: help env dirs build build-cu126 build-cpu shell check hf-login find-port find-cameras \
        setup-follower setup-leader calibrate-follower calibrate-leader teleop record \
        rec replay datasets train train-smoke policy-server scripted-library scripted-server rollout rollout-remote remote-ping \
        usbip-list usbip-attach usbip-detach usbip-status udev-install save push

help: ## list targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

env: ## create .env from .env.example (with your UID/GID; Mac-ready defaults on macOS)
	@test -f .env && echo ".env exists, not touching it" || \
	  sed -e "s/^HOST_UID=.*/HOST_UID=$$(id -u)/" -e "s/^HOST_GID=.*/HOST_GID=$$(id -g)/" \
	    $(if $(MAC),-e "s/^IMAGE=.*/IMAGE=so101-lerobot:0.7.0-cpu/" -e "s/^USBIP_HOST=.*/USBIP_HOST=host.docker.internal/") \
	    .env.example > .env
	@mkdir -p $(DATA_DIR)

dirs:
	@mkdir -p $(DATA_DIR)/home $(DATA_DIR)/hf $(DATA_DIR)/calibration $(DATA_DIR)/cache $(DATA_DIR)/outputs

# ---------------------------------------------------------------- image
build: ## build the image (CUDA 13 / torch 2.15, driver >= 580.65; on a Mac: CPU-only)
	docker build -t $(IMAGE) $(if $(MAC),--build-arg TORCH_BACKEND=cpu) .

build-cu126: ## build the CUDA 12 variant (torch 2.14) for clusters with older drivers
	docker build -t $(IMAGE_CU126) --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-base-ubuntu24.04 \
	  --build-arg TORCH_BACKEND=cu126 --build-arg TORCH_SPEC="torch>=2.7,<2.15" .

build-cpu: ## build the CPU-only variant (for Docker Desktop on a Mac; no CUDA libs)
	docker build -t $(IMAGE_CPU) --build-arg TORCH_BACKEND=cpu .

shell: dirs ## interactive shell with robot + GPU access
	$(RUN) bash

check: dirs ## smoke test: torch/CUDA, lerobot, feetech driver, serial ports, cameras
	$(RUN) python /opt/so101/check_env.py

hf-login: dirs ## store a Hugging Face token in ./data/hf (needed to push datasets/policies)
	$(RUN) hf auth login

# ---------------------------------------------------------------- robot setup
find-port: dirs ## identify which /dev/tty* is which arm (unplug when asked)
	$(RUN) lerobot-find-port

find-cameras: dirs ## list cameras and save a test frame of each to outputs/captured_images
	$(RUN) lerobot-find-cameras opencv --output-dir /workspace/outputs/captured_images

setup-follower: dirs ## one-time: write motor IDs/baudrate on the FOLLOWER (one motor at a time)
	$(RUN) lerobot-setup-motors --robot.type=so101_follower --robot.port=$(FOLLOWER_PORT)

setup-leader: dirs ## one-time: write motor IDs/baudrate on the LEADER
	$(RUN) lerobot-setup-motors --teleop.type=so101_leader --teleop.port=$(LEADER_PORT)

calibrate-follower: dirs ## calibrate follower (saved to ./data/calibration)
	$(RUN) lerobot-calibrate --robot.type=so101_follower --robot.port=$(FOLLOWER_PORT) --robot.id=$(FOLLOWER_ID)

calibrate-leader: dirs ## calibrate leader
	$(RUN) lerobot-calibrate --teleop.type=so101_leader --teleop.port=$(LEADER_PORT) --teleop.id=$(LEADER_ID)

# ---------------------------------------------------------------- data
teleop: dirs ## leader -> follower teleoperation (DISPLAY_DATA=true for the rerun viewer)
	$(RUN) lerobot-teleoperate $(ROBOT) $(TELEOP) --display_data=$(DISPLAY_DATA) $(ARGS)

record: dirs ## record EPISODES demos into $HF_USER/$DATASET_<timestamp> (PUSH=true uploads)
	$(RUN) lerobot-record $(ROBOT) $(TELEOP) --display_data=$(DISPLAY_DATA) \
	  --dataset.repo_id=$(or $(HF_USER),local)/$(DATASET) --dataset.num_episodes=$(EPISODES) \
	  --dataset.single_task="$(TASK)" --dataset.episode_time_s=$(EPISODE_S) \
	  --dataset.reset_time_s=$(RESET_S) --dataset.fps=$(FPS) --dataset.push_to_hub=$(PUSH) $(ARGS)

rec: dirs ## record N demos of task T (orange|black|"text") into ONE dataset: make rec T=orange N=10
	@test -n "$(T)" || { echo 'usage: make rec T=orange|black|"task text" [N=5]'; exit 2; }
	$(COMPOSE) run --rm -e FOLLOWER_PORT -e LEADER_PORT -e FOLLOWER_ID -e LEADER_ID -e CAMERAS \
	  -e FPS -e EPISODE_S -e RESET_S -e REPO so101 bash /workspace/scripts/rec.sh "$(T)" $(or $(N),5) $(ARGS)

replay: dirs ## replay episode EP (default 0) of TRAIN_DATASET on the follower
	$(RUN) lerobot-replay $(ROBOT) --dataset.repo_id=$(TRAIN_DATASET) --dataset.episode=$(or $(EP),0) $(ARGS)

datasets: ## list locally recorded datasets (use the full name as TRAIN_DATASET)
	@find $(DATA_DIR)/hf/lerobot -mindepth 2 -maxdepth 2 -type d -not -path '*/calibration*' -not -path '*/hub*' 2>/dev/null \
	  | sed "s|$(DATA_DIR)/hf/lerobot/||" || true

# ---------------------------------------------------------------- training / inference
train: dirs ## train POLICY on TRAIN_DATASET -> ./data/outputs/train/$(RUN_NAME)
	$(TRAIN) lerobot-train --dataset.repo_id=$(TRAIN_DATASET) --policy.type=$(POLICY) \
	  --policy.device=cuda --policy.push_to_hub=false --steps=$(STEPS) --batch_size=$(BATCH) \
	  --output_dir=/data/outputs/train/$(RUN_NAME) --job_name=$(RUN_NAME) $(ARGS)

train-smoke: dirs ## 200-step ACT run on a public SO-101 dataset, proves the GPU pipeline works
	rm -rf $(DATA_DIR)/outputs/train/smoke_act
	$(TRAIN) lerobot-train --dataset.repo_id=lerobot/svla_so101_pickplace --policy.type=act \
	  --policy.device=cuda --policy.push_to_hub=false --steps=200 --batch_size=8 \
	  --log_freq=25 --save_freq=200 --num_workers=4 \
	  --output_dir=/data/outputs/train/smoke_act --job_name=smoke_act $(ARGS)

rollout: dirs ## run MODEL locally on the follower (GPU on this machine)
	$(RUN) lerobot-rollout --strategy.type=base --policy.path=$(MODEL) $(ROBOT) \
	  --task="$(TASK)" --duration=$(or $(DURATION),60) $(ARGS)

policy-server: dirs ## serve MODEL (ACT/SmolVLA/pi0.5, HF repo or path) on tcp/0.0.0.0:7447; config derived from the checkpoint
	$(COMPOSE) run --rm policy-server python /workspace/scripts/serve_policy.py $(MODEL) $(ARGS)

scripted-library: dirs ## classic controller: build the demo library from DATASETS (default /data/new30/so101_boxes)
	$(COMPOSE) run --rm policy-server python /workspace/scripts/scripted/build_library.py $(or $(DATASETS),/data/new30/so101_boxes)

scripted-server: dirs ## classic controller (detect box -> nearest demo -> verify) on tcp/0.0.0.0:7448 + dashboard on :8000
	$(COMPOSE) run --rm policy-server python /workspace/scripts/serve_scripted.py

rollout-remote: dirs ## drive the follower from a policy server at ENDPOINT (type /start)
	$(RUN) lerobot-rollout --inference.type=remote --inference.endpoint=$(ENDPOINT) \
	  --inference.deployment=so101 --inference.mode=chunk --inference.chunk_merge=aligned \
	  --inference.semantics=so101-degrees-gripper-percent-v1 $(ROBOT) \
	  --fps=$(FPS) --task="$(TASK)" --interactive=true $(ARGS)

remote-ping: dirs ## test a policy server at ENDPOINT with fake observations (no robot)
	$(RUN) python /workspace/scripts/remote_ping.py --endpoint $(ENDPOINT) --seconds $(or $(PING_S),15)

# ---------------------------------------------------------------- USB over WiFi (host side)
usbip-list: ## list USB devices exported by USBIP_HOST
	$(if $(MAC),./host/mac-usbip.sh list,./host/usbip.sh list $(USBIP_HOST))

usbip-attach: ## attach the servo boards (Linux: from USBIP_HOST; Mac: longcable -> Docker VM)
	$(if $(MAC),./host/mac-usbip.sh attach,./host/usbip.sh attach $(USBIP_HOST) $(USBIP_BUSID))

usbip-detach: ## detach all usbip-attached servo boards
	$(if $(MAC),./host/mac-usbip.sh detach,./host/usbip.sh detach)

usbip-status: ## Mac: attached boards and which /dev/ttyACM* is which serial
	$(if $(MAC),./host/mac-usbip.sh status,usbip port)

udev-install: ## install udev rules -> /dev/so101_follower + /dev/so101_leader (sudo)
	./host/udev-setup.sh

# ---------------------------------------------------------------- cluster
save: ## export the image to so101-lerobot.tar (scp to cluster, see cluster/README.md)
	docker save -o so101-lerobot.tar $(IMAGE)

push: ## push the image: make push REGISTRY=ghcr.io/<you>
	@test -n "$(REGISTRY)" || (echo "set REGISTRY=ghcr.io/<you> or docker.io/<you>"; exit 1)
	docker tag $(IMAGE) $(REGISTRY)/$(IMAGE)
	docker push $(REGISTRY)/$(IMAGE)
