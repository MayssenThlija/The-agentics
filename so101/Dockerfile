# syntax=docker/dockerfile:1.7
#
# SO-101 / LeRobot image: one image for the robot computer (USB servos, cameras,
# teleop, recording) and for GPU training / policy serving (local GPU or an H100 cluster).
#
#   docker build -t so101-lerobot:0.7.0 .                       # CUDA 13 torch 2.15 (driver >= 580.65)
#   docker build -t so101-lerobot:0.7.0-cu126 \
#     --build-arg BASE_IMAGE=nvidia/cuda:12.6.3-base-ubuntu24.04 \
#     --build-arg TORCH_BACKEND=cu126 --build-arg TORCH_SPEC="torch>=2.7,<2.15" .
#                                                               # CUDA 12 torch 2.14 (driver >= 525)
#   docker build -t so101-lerobot:0.7.0-cpu --build-arg TORCH_BACKEND=cpu .
#                                                               # CPU-only, e.g. Docker Desktop on a Mac
#
# PyTorch wheels ship their own CUDA runtime; the base image only provides the
# NVIDIA_* env vars the container toolkit / enroot use (incl. NVIDIA_REQUIRE_CUDA,
# which is why the cu126 variant also needs the CUDA 12 base image).

ARG BASE_IMAGE=nvidia/cuda:13.0.1-base-ubuntu24.04
FROM ${BASE_IMAGE}

ARG LEROBOT_REF=v0.7.0
# LeRobot extras (pyproject.toml). feetech = SO-101 servos; core_scripts = record/teleop/
# datasets/rerun; training = accelerate+trackio; remote = zenoh policy server/client.
ARG LEROBOT_EXTRAS="feetech core_scripts training remote evaluation smolvla diffusion pi"
# "default" keeps the locked CUDA 13 torch. cu126 = CUDA 12 build for older cluster drivers
# (torch 2.15 has no CUDA 12 build, so TORCH_SPEC must say <2.15). cpu = no CUDA at all,
# for Apple Silicon / Docker Desktop on a Mac, where containers can't use the GPU anyway.
ARG TORCH_BACKEND=default
ARG TORCH_SPEC="torch>=2.7,<2.16"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MUJOCO_GL=egl \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

COPY --from=ghcr.io/astral-sh/uv:0.11.30 /uv /uvx /usr/local/bin/

# python3 = 3.12 on Ubuntu 24.04 (LeRobot needs >= 3.12). python3-dev/build-essential/
# linux-libc-dev build evdev (pynput) from source. ffmpeg = video encode/decode for datasets.
# v4l-utils/usbutils/udev for camera + USB debugging, usbip for USB-over-network.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev build-essential linux-libc-dev pkg-config cmake \
        git git-lfs curl ca-certificates ffmpeg \
        libgl1 libegl1 libglib2.0-0 libxrender1 libsm6 libxext6 libxtst6 libxi6 \
        libusb-1.0-0 libgeos-dev portaudio19-dev speech-dispatcher \
        v4l-utils usbutils udev socat iproute2 less nano \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/lerobot
RUN git clone --depth 1 --branch "${LEROBOT_REF}" https://github.com/huggingface/lerobot.git . \
    && git rev-parse HEAD > /opt/lerobot/.lerobot-commit

# Locked, reproducible dependency set (the same uv.lock HF builds their own images from).
# TORCH_BACKEND != default swaps torch in the SAME layer, so the image never carries two CUDA
# stacks: the whole locked CUDA 13 stack (nvidia-*, triton, cuda-bindings; not nvidia-ml-py,
# which trackio uses for GPU stats) is removed first,
# because cu12 and cu13 wheels share file paths (nvidia/cudnn/lib/...) and uninstalling
# after installing would delete the new libraries.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python python3 .venv \
    && uv sync --locked $(for e in ${LEROBOT_EXTRAS}; do printf ' --extra %s' "$e"; done) \
    && if [ "${TORCH_BACKEND}" != "default" ]; then \
        cuda=$(uv pip list --python .venv/bin/python --format freeze \
               | sed -nE 's/^(nvidia-[A-Za-z0-9-]+|triton|cuda-bindings|cuda-pathfinder)==.*/\1/p' \
               | grep -vx nvidia-ml-py) \
        && uv pip uninstall --python .venv/bin/python torch torchvision $cuda \
        && uv pip install --python .venv/bin/python --torch-backend "${TORCH_BACKEND}" \
            "${TORCH_SPEC}" "torchvision>=0.22,<0.30" ; \
    fi \
    && chmod -R a+rX /opt/lerobot \
    && find /opt/lerobot/.venv -path '*triton/backends/nvidia/bin/*' -type f -exec chmod a+x {} +

# Everything mutable lives under /data (bind-mounted: ./data locally, scratch on a cluster).
ENV PATH=/opt/lerobot/.venv/bin:${PATH} \
    VIRTUAL_ENV=/opt/lerobot/.venv \
    HF_HOME=/data/hf \
    HF_LEROBOT_HOME=/data/hf/lerobot \
    HF_LEROBOT_CALIBRATION=/data/calibration \
    TORCH_HOME=/data/cache/torch \
    TRITON_CACHE_DIR=/data/cache/triton \
    XDG_CACHE_HOME=/data/cache \
    MPLCONFIGDIR=/data/cache/matplotlib

COPY scripts/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY scripts/check_env.py /opt/so101/check_env.py
COPY configs /opt/so101/configs
# /data and /workspace must exist as mount points for Apptainer/enroot (read-only images).
RUN chmod a+rx /usr/local/bin/entrypoint.sh && chmod -R a+rX /opt/so101 \
    && mkdir -p /data /workspace && chmod 1777 /data /workspace

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["bash"]
