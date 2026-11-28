"""Serve ANY trained SO-101 checkpoint (ACT, SmolVLA, pi0.5, ...) for remote inference.

Reads the checkpoint's config.json + saved rename map, writes the matching server config
(camera names exactly as the checkpoint wants them, 640x480 RGB from the robot, 6 joints)
and execs lerobot-policy-server on tcp/0.0.0.0:7447. Prints the command for the Mac.

  python scripts/serve_policy.py henrisauer/so101_smolvla [--model.revision=<commit>] [...]
  make policy-server MODEL=henrisauer/so101_pi05

Extra arguments go to lerobot-policy-server unchanged.
"""

import json
import os
import sys
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download

JOINTS = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
SEMANTICS = "so101-degrees-gripper-percent-v1"
ROBOT_CAMS = os.environ.get("ROBOT_CAMS", "front wrist").split()  # what the Mac's recorder provides
CAM_H, CAM_W = int(os.environ.get("CAM_H", 480)), int(os.environ.get("CAM_W", 640))
PORT = os.environ.get("SERVER_PORT", "7447")

if len(sys.argv) < 2:
    sys.exit(__doc__)
model, extra = sys.argv[1], sys.argv[2:]
revision = next((a.split("=", 1)[1] for a in extra if a.startswith("--model.revision=")), None)


def load_json(name):
    local = Path(model) / name
    if local.is_file():
        return json.loads(local.read_text())
    try:
        return json.loads(Path(hf_hub_download(model, name, revision=revision)).read_text())
    except Exception as exc:  # noqa: BLE001
        if name == "config.json":
            sys.exit(f"!! cannot read {name} of {model}: {exc}")
        return {}


cfg = load_json("config.json")
pre = load_json("policy_preprocessor.json")
rename = {}  # robot key -> checkpoint key, as saved by lerobot-train --rename_map
for step in pre.get("steps", []):
    if step.get("registry_name") == "rename_observations_processor":
        rename = (step.get("config") or {}).get("rename_map") or {}

robot_keys = {f"observation.images.{c}" for c in ROBOT_CAMS}
provided = {rename.get(k, k): k for k in robot_keys}  # checkpoint key -> robot key
features, missing = [], []
for name, f in (cfg.get("input_features") or {}).items():
    if f["type"] == "VISUAL":
        if name not in provided:
            missing.append(name)
            continue
        features.append({"name": name, "shape": [CAM_H, CAM_W, 3], "dtype": "uint8", "kind": "rgb",
                         "semantics": f"rgb-{provided[name].rsplit('.', 1)[-1]}-v1"})
    elif name == "observation.state":
        features.append({"name": name, "shape": list(f["shape"]), "dtype": "float32", "kind": "tensor",
                         "names": JOINTS, "semantics": SEMANTICS})
    else:
        sys.exit(f"!! checkpoint wants input {name} {f}: not something the SO-101 provides")
cams = [f["name"] for f in features if f.get("kind") == "rgb"]
if not cams:
    sys.exit(f"!! none of the checkpoint cameras {missing} come from the robot ({sorted(robot_keys)})")

server = {
    "deployment": "so101",
    "model": {"repo_or_path": model, "revision": revision, "device": "cuda"},
    "execution": {"supported_modes": ["chunk"], "action_fps": 30.0, "action_deadline_s": 10.0,
                  "idle_timeout_s": 10.0, "warmup_calls": 2},
    "language": {"enabled": False, "deadline_s": 60.0},
    "zenoh": {"mode": "peer", "listen_endpoints": [f"tcp/0.0.0.0:{PORT}"]},
    "semantics": SEMANTICS,
    "robot_type": "so101_follower",
    "features": features,
    "action_feature": {"name": "action", "shape": [6], "dtype": "float32", "names": JOINTS, "semantics": SEMANTICS},
}
out = Path(os.environ.get("SERVER_CONFIG_OUT", "/tmp/policy_server_generated.yaml"))
out.write_text(yaml.safe_dump(server, sort_keys=False))

client_rename = {k: v for k, v in rename.items() if k in robot_keys and v != k}
kind = cfg.get("type", "?")
print(f">> {model}: {kind}, chunk {cfg.get('chunk_size')}, dtype {cfg.get('dtype') or 'float32'}")
print(f">> cameras sent to the model: {', '.join(f'{provided[c].rsplit(chr(46), 1)[-1]}->{c}' for c in cams)}"
      + (f"   (left empty: {', '.join(missing)})" if missing else ""))
print(f">> server config: {out}")
print(">> on the Mac, once this says 'ready':")
print(f"   $R rollout {kind} \"grasp the orange box\"")
if client_rename:
    print(f"   (rename the Mac sends for {kind}: {json.dumps(client_rename)})")
sys.stdout.flush()
os.execvp("lerobot-policy-server", ["lerobot-policy-server", f"--config_path={out}", *extra])
