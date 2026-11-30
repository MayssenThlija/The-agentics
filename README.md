# RoboRecover 🦾📦

An autonomous closed-loop manipulation system powered by imitation learning, visual verification, and automated failure recovery.

<p align="center">
  <img src="assets/demo.gif" width="480" alt="RoboRecover Demo Run" />
</p>

---

## 📌 Project Overview

Standard robotic pick-and-place pipelines typically run open-loop: once a trajectory starts, the system assumes success regardless of slips, misplacement, or external disturbances.

**RoboRecover** closes that loop. Using an SO-101 robotic arm and an OAK-D-Lite depth camera, the system picks up cups (black or orange) and places them inside a designated box. After every attempt, an automated perception server checks whether placement succeeded (`SUCCESS`, `FAILURE`, or `UNCERTAIN`). If an attempt fails, the commander automatically initiates an arm reset and retry routine.

---

## 🏗️ System Architecture

The project splits real-time motor control, visual perception, and task management across modular components connected over a local REST API:
markdown
┌─────────────────────────────────────────┐
│ OAK-D-Lite Camera │
└──────────────────┬──────────────────────┘
│ (RGB + Depth Stream)
▼
┌─────────────────────────────────────────┐
│ Perception Server (FastAPI / OpenCV) │
│ - Background subtraction │
│ - Lab-space color classification │
│ - Drop verification (/check_drop) │
└──────────────────┬──────────────────────┘
│ (JSON Telemetry & Verdicts)
▼
┌───────────────────────┐ ┌─────────────────────────────────────────┐
│ Web Dashboard │◄────────┤ Commander (State Machine) │
│ (Live UI Monitor) │ │ - Evaluates verification verdicts │
└───────────────────────┘ │ - Dispatches retry / recovery loops │
└──────────────────┬──────────────────────┘
│ (Joint Commands)
▼
┌─────────────────────────────────────────┐
│ SO-101 Manipulator (LeRobot / ACT) │
└─────────────────────────────────────────┘

text

### Core Components

1. **Manipulation Policy (LeRobot / ACT)**
   - **Framework:** Hugging Face LeRobot (PyTorch).
   - **Architecture:** Action Chunking with Transformers (ACT) with a ResNet-18 vision backbone.
   - **Method:** Imitation Learning (Behavioral Cloning) trained on human teleoperated demonstrations.
   - Predicts multi-timestep action sequences for smooth and stable grasping trajectories.

2. **Perception Server (`perception_server.py`)**
   - Streams RGB frames and spatial depth elevation (`height_mm`) via the Luxonis OAK-D-Lite.
   - Isolates objects using background subtraction against a calibrated reference frame.
   - Differentiates object types (orange cup vs. black cup) using median CIELAB color statistics.
   - Exposes REST endpoints (`/objects`, `/check_drop`, `/image.jpg`, `POST /background`).

3. **Task Commander (`commander.py`)**
   - Coordinates overall execution flow.
   - Dispatches policy rollouts, queries `/check_drop`, and executes recovery routines (homing the arm and retrying) if placement fails.

4. **Live Dashboard (`dashboard/index.html`)**
   - Web interface showing live camera feeds, target counts, and placement verdicts in real time.

---

## 🛠️ Hardware Requirements

- **Robot Arm:** SO-101 6-DOF manipulator with Feetech bus servos.
- **Vision:** Luxonis OAK-D-Lite depth camera.
- **Objects:** Orange cup, black cup, and cardboard collection container.
- **Host Laptop:** Single computer running Ubuntu 22.04+ or macOS.

---

## 🚀 Getting Started

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone [https://github.com/MayssenThlija/The-agentics.git](https://github.com/MayssenThlija/The-agentics.git)
cd The-agentics

python3 -m venv venv
source venv/bin/activate

pip install depthai opencv-python numpy fastapi uvicorn requests lerobot
```

### 2. Configure Ports

Identify your robot arm's serial port:

```bash
lerobot-find-port
```

Update `commander_config.json` with the detected serial port and policy checkpoint path:

```json
{
  "robot_port": "/dev/tty.usbmodem1101",
  "perception_url": "http://localhost:8000",
  "policy_path": "checkpoints/act_cup_sorter"
}
```

### 3. Start the Perception Server

Mount the camera facing the workspace with an empty table and run:

```bash
cd perception
python3 perception_server.py
```

*Press `b` in the preview window to capture the background reference frame.*

### 4. Run the Task Commander

In another terminal window:

```bash
python3 commander.py --config commander_config.json
```

### 5. Open the Monitoring Dashboard

Open `dashboard/index.html` in your web browser:

```bash
xdg-open dashboard/index.html   # On Linux
open dashboard/index.html       # On macOS
```

Connect to `http://localhost:8000` to monitor live system states and placement checks.


