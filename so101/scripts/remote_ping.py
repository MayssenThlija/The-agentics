"""Test a remote-inference policy server WITHOUT a robot.

Connects to the server, admits with the server's own feature contract, streams fake
observations (zeros / noise images of the right shape) at FPS and counts how many control
ticks got a fresh action vs. had to hold. Use it to check an SSH tunnel to an H100 node and
to see the real turnaround (network + inference) before the arm is involved.

  python /workspace/scripts/remote_ping.py --endpoint tcp/127.0.0.1:7447 --seconds 15
  make remote-ping ENDPOINT=tcp/127.0.0.1:7447
"""

import argparse
import logging
import statistics
import time

import numpy as np

from lerobot.inference import RemoteInferenceConfig, dispatch_tick
from lerobot.remote_inference import RemoteClient, RemoteInferenceEngine
from lerobot.utils.action_interpolator import ActionInterpolator

p = argparse.ArgumentParser()
p.add_argument("--endpoint", default="tcp/127.0.0.1:7447")
p.add_argument("--deployment", default="so101")
p.add_argument("--semantics", default="so101-degrees-gripper-percent-v1")
p.add_argument("--seconds", type=float, default=15.0)
p.add_argument("--task", default="pick up the cube")
args = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

config = RemoteInferenceConfig(endpoint=args.endpoint, deployment=args.deployment, semantics=args.semantics)
t0 = time.monotonic()
client = RemoteClient.connect(config)
caps = client.capabilities
print(f"connected in {time.monotonic() - t0:.2f}s, instance={client.instance_id}")
for f in caps.features:
    print(f"  server wants {f.name} {tuple(f.shape)} {f.dtype}")
client.admit(
    features=caps.features,
    action_feature=caps.action_feature,
    semantics=config.semantics,
    action_interval=caps.action_interval,
    mode=config.mode,
)
fps = 1.0 / caps.action_interval
rng = np.random.default_rng(0)


def fake_observation():
    obs = {}
    for f in caps.features:
        if str(f.dtype) == "uint8":
            obs[f.name] = rng.integers(0, 255, size=tuple(f.shape), dtype=np.uint8)
        else:
            obs[f.name] = np.zeros(tuple(f.shape), dtype=np.float32)
    return obs


sent, holds = [], 0


def send(target):
    sent.append(time.monotonic())


def hold():
    global holds
    holds += 1


engine = RemoteInferenceEngine(client, config, task=args.task)
interp = ActionInterpolator(multiplier=1)
engine.start()
engine.resume()
first_action = None
ticks = 0
try:
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        tick = time.monotonic()
        engine.submit_observation(fake_observation(), capture_time=tick)
        if dispatch_tick(engine, interp, send=send, hold=hold) is not None and first_action is None:
            first_action = time.monotonic() - t0
        ticks += 1
        time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - tick)))
finally:
    # (turnaround_s, timing_margin_s) of recent completed requests; private, so be defensive
    recent = [r[0] for r in list(getattr(engine, "_recent_results", []) or [])]
    engine.stop()

gaps = [b - a for a, b in zip(sent, sent[1:])]
print("\n=== remote-ping result")
print(f"  control ticks        {ticks} at {fps:.0f} Hz")
print(f"  actions dispatched   {len(sent)}  ({100 * len(sent) / max(ticks, 1):.0f}% of ticks)")
print(f"  held / starved ticks {holds}")
print(f"  first action after   {first_action:.2f}s" if first_action else "  first action after   NEVER")
if gaps:
    print(f"  action gap p50/max   {statistics.median(gaps) * 1000:.0f} / {max(gaps) * 1000:.0f} ms")
if recent:
    print(f"  turnaround mean/max  {statistics.mean(recent) * 1000:.0f} / {max(recent) * 1000:.0f} ms"
          f"  over {len(recent)} requests (network + queue + inference)")
