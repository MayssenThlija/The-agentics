"""Commander: language command -> perception -> grasp policy -> verification.

    PERCEIVE  ask the perception server what is on the table
    PLAN      turn the typed command into a list of targets ("orange box, then black box")
    ACT       run the trained LeRobot grasp policy (lerobot-record --policy.path=...)
    VERIFY    ask perception whether the target ended up in the drop zone; retry if not

No model is trained here: this is plain Python glue. Standard library only, so it runs in the
LeRobot environment. It needs perception_client.py in the same folder and a running perception_server.py.

Run:
    python commander.py                 # real robot (settings in commander_config.json)
    python commander.py --dry-run       # no robot: you move the object by hand, perception verifies

Example commands:
    put the black box in the drop zone
    orange box then black box
    move everything
    status | stats | background | help | quit
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

from perception_client import Perception

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "commander_config.json")
LOG_PATH = os.path.join(HERE, "trials.csv")

DEFAULT_CONFIG = {
    "perception_url": "http://localhost:8000",
    "lerobot_record": "lerobot-record",
    "robot_port": "COM3",
    "robot_id": "follower",
    "cameras": "{ wrist: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, "
               "front: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30}}",
    "episode_time_s": 25,
    "max_attempts": 2,
    "settle_time_s": 1.5,
    "policies": {
        "default": {
            "path": "outputs/train/act_pick/checkpoints/last/pretrained_model",
            "task": "Pick the box and place it in the yellow zone",
        },
    },
}

# ---------------------------------------------------------------- PLAN: command -> targets
COLOURS = ["orange", "black", "white", "grey", "gray", "green", "yellow", "red", "blue"]
TYPES = {"box": "box", "boxes": "box", "gland": "gland", "glands": "gland",
         "part": "object", "parts": "object", "object": "object", "objects": "object"}
DEFAULT_TYPE = {"orange": "box", "black": "box", "white": "gland", "grey": "gland", "gray": "gland"}


def make_target(colour, kind):
    colour = "grey" if colour == "gray" else colour
    kind = kind or DEFAULT_TYPE.get(colour, "object")
    if kind == "box":
        return {"name": f"{colour} box", "label": f"{colour}_box", "color": colour}
    return {"name": f"{colour} {kind if kind == 'gland' else 'part'}",
            "label": "gland" if kind == "gland" else None, "color": colour}


def parse_command(text):
    """'put the orange box and then the black one in the zone' -> [orange box, black box] (in order).
    Returns a list of targets, or the string 'all' for 'everything'."""
    words = re.findall(r"[a-z]+", text.lower())
    if any(w in ("all", "everything") for w in words):
        return "all"
    targets = []
    for i, w in enumerate(words):
        if w in COLOURS:
            kind = next((TYPES[n] for n in words[i + 1:i + 3] if n in TYPES), None)  # "black box", "black one"
            t = make_target(w, kind)
            if t not in targets:
                targets.append(t)
    return targets


# ---------------------------------------------------------------- helpers
def load_config():
    if not os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "w") as f:
            json.dump(DEFAULT_CONFIG, f, indent=2)
        print(f"Created {CONFIG_PATH} - edit robot_port, cameras and policy paths before using the robot.")
    with open(CONFIG_PATH) as f:
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(json.load(f))
    return cfg


def query(target, zone=None):
    return {"label": target["label"], "color": target["color"], "zone": zone}


def matches(obj, target):
    return (target["label"] is None or obj["label"] == target["label"]) and obj["color"] == target["color"]


def describe(objs):
    def name(o):
        return o["label"].replace("_", " ") if o["label"].endswith("_box") else f"{o['color']} {o['label']}"
    return ", ".join(f"{name(o)} ({o['zone']})" for o in objs) or "nothing"


def log_trial(command, target, attempt, result, seconds):
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "command", "target", "attempt", "result", "seconds"])
        w.writerow([time.strftime("%H:%M:%S"), command, target["name"], attempt, result, round(seconds, 1)])


def print_stats():
    if not os.path.exists(LOG_PATH):
        print("No trials yet.")
        return
    stats = {}
    with open(LOG_PATH) as f:
        for row in csv.DictReader(f):
            s = stats.setdefault(row["target"], [0, 0])
            s[1] += 1
            s[0] += row["result"] == "SUCCESS"
    print("Success rate per attempt (from trials.csv):")
    for name, (ok, n) in stats.items():
        print(f"  {name:<14} {ok}/{n}  ({100 * ok / n:.0f}%)")


# ---------------------------------------------------------------- ACT
class Commander:
    def __init__(self, cfg, dry_run):
        self.cfg = cfg
        self.dry_run = dry_run
        self.p = Perception(cfg["perception_url"])

    def policy_for(self, target):
        pol = self.cfg["policies"]
        return pol.get(target["label"] or "") or pol.get(target["name"].replace(" ", "_")) or pol["default"]

    def run_policy(self, target):
        """Run the grasp policy once. Returns True if the process finished normally."""
        if self.dry_run:
            input(f"   [dry-run] Move the {target['name']} into the drop zone by hand "
                  f"(or don't, to test a failure), then press Enter...")
            return True
        pol = self.policy_for(target)
        c = self.cfg
        cmd = [c["lerobot_record"],
               "--robot.type=so101_follower", f"--robot.port={c['robot_port']}", f"--robot.id={c['robot_id']}",
               f"--robot.cameras={c['cameras']}",
               f"--dataset.repo_id=local/eval_{target['name'].replace(' ', '_')}_{time.strftime('%H%M%S')}",
               f"--dataset.single_task={pol['task']}",
               "--dataset.num_episodes=1", f"--dataset.episode_time_s={c['episode_time_s']}",
               "--dataset.reset_time_s=0", "--dataset.push_to_hub=false",
               f"--policy.path={pol['path']}"]
        print(f"   ACT: running policy {pol['path']}")
        try:
            return subprocess.run(cmd, timeout=c["episode_time_s"] + 120).returncode == 0
        except FileNotFoundError:
            print(f"   ERROR: '{c['lerobot_record']}' not found. Activate the LeRobot environment "
                  f"or set the full path in commander_config.json.")
        except subprocess.TimeoutExpired:
            print("   ERROR: policy run timed out.")
        return False

    def handle_target(self, command, target):
        # PERCEIVE
        to_pick = self.p.objects(**query(target, zone="table"))
        already = self.p.objects(**query(target, zone="drop"))
        if not to_pick:
            print(f"   {target['name']}: {'already in the drop zone' if already else 'not found on the table'}.")
            return None
        others = [o for o in self.p.objects(zone="table") if not matches(o, target)]
        if others and self.policy_for(target) is self.cfg["policies"]["default"]:
            print(f"   Note: other objects on the table ({describe(others)}). "
                  f"The generic grasp policy may pick one of those instead.")
        print(f"   PERCEIVE: found {target['name']} at pixel {to_pick[0]['center_px']}")

        for attempt in range(1, self.cfg["max_attempts"] + 1):
            before = len(self.p.objects(**query(target, zone="drop")))
            t0 = time.time()
            print(f"   ACT: attempt {attempt}/{self.cfg['max_attempts']}")
            ran = self.run_policy(target)
            time.sleep(self.cfg["settle_time_s"])  # let the arm park and the perception vote settle
            # VERIFY
            after = len(self.p.objects(**query(target, zone="drop")))
            ok = ran and after > before
            result = "SUCCESS" if ok else "FAILURE"
            log_trial(command, target, attempt, result, time.time() - t0)
            print(f"   VERIFY: {result} - {target['name']} in drop zone: {before} -> {after}")
            if ok:
                return True
            if not self.p.objects(**query(target, zone="table")):
                print(f"   The {target['name']} is no longer on the table (dropped or out of view). Stopping.")
                return False
        return False

    def execute(self, text):
        targets = parse_command(text)
        if targets == "all":
            targets = []
            for o in self.p.objects(zone="table"):
                t = {"name": f"{o['color']} {o['label'].replace('_', ' ')}", "label": o["label"], "color": o["color"]}
                if t not in targets:
                    targets.append(t)
        if not targets:
            print("Did not understand which object. Try e.g. 'put the orange box in the zone' or 'help'.")
            return
        print("PLAN: " + " -> ".join(t["name"] for t in targets))
        results = []
        for t in targets:
            print(f"-- {t['name']}")
            results.append((t["name"], self.handle_target(text, t)))
        summary = ", ".join(f"{n}: {'done' if r else 'skipped' if r is None else 'FAILED'}" for n, r in results)
        print(f"DONE: {summary}")


HELP = """Commands:
  <sentence>   e.g. 'put the black box in the drop zone', 'orange box then black box', 'move everything'
  status       what perception sees right now
  stats        success rate per object (from trials.csv)
  background   capture a new background (table EMPTY, arm parked)
  quit"""


def main():
    ap = argparse.ArgumentParser(description="Language command -> perception -> grasp policy -> verification")
    ap.add_argument("--dry-run", action="store_true", help="no robot: move objects by hand")
    ap.add_argument("command", nargs="*", help="run a single command and exit")
    args = ap.parse_args()

    cfg = load_config()
    cmd = Commander(cfg, args.dry_run)
    try:
        h = cmd.p.health()
    except OSError as e:
        sys.exit(f"Cannot reach the perception server at {cfg['perception_url']} ({e}). Is perception_server.py running?")
    print(f"Perception: camera {'OK' if h['camera_ok'] else 'NOT OK'}, background "
          f"{'OK' if h['has_background'] else 'MISSING'}, drop zone {'found' if h['drop_zone_found'] else 'NOT found'}"
          f"{'   [DRY RUN]' if args.dry_run else ''}")

    if args.command:
        cmd.execute(" ".join(args.command))
        return
    print(HELP)
    while True:
        try:
            text = input("\ncommand> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        low = text.lower()
        if low in ("quit", "exit", "q"):
            break
        if low in ("help", "?"):
            print(HELP)
        elif low == "status":
            print("Perception sees:", describe(cmd.p.objects()))
        elif low == "stats":
            print_stats()
        elif low == "background":
            input("Clear the table and park the arm, then press Enter...")
            print(cmd.p.capture_background())
        elif text:
            try:
                cmd.execute(text)
            except OSError as e:
                print(f"Perception server error: {e}")


if __name__ == "__main__":
    main()
