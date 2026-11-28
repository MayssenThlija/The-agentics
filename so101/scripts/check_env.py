"""Smoke test for the SO-101 container: python deps, GPU, serial ports, cameras.

Run inside the container:  python /opt/so101/check_env.py   (or: make check)
Exit code is non-zero only if a required piece (torch, lerobot, feetech driver) is broken.
"""

import glob
import importlib
import os
import platform
import sys

ok = True


def line(label, value, good=True):
    mark = "ok " if good else "!! "
    print(f"  {mark}{label:<22} {value}")


def section(title):
    print(f"\n== {title}")


section("python")
line("python", f"{sys.version.split()[0]} ({platform.machine()})")
line("venv", sys.prefix)

section("lerobot")
try:
    import lerobot

    commit = open("/opt/lerobot/.lerobot-commit").read().strip()[:10] if os.path.exists("/opt/lerobot/.lerobot-commit") else "?"
    line("lerobot", f"{getattr(lerobot, '__version__', '?')} (commit {commit})")
    from lerobot.robots.so_follower import SO101FollowerConfig  # noqa: F401
    from lerobot.teleoperators.so_leader import SO101LeaderConfig  # noqa: F401

    line("so101 follower/leader", "importable")
except Exception as e:  # noqa: BLE001
    ok = False
    line("lerobot", repr(e), False)

for mod, label, required in [
    ("rustypot", "feetech driver", True),
    ("serial", "pyserial", True),
    ("cv2", "opencv", True),
    ("torchcodec", "torchcodec", False),
    ("av", "pyav", False),
    ("zenoh", "zenoh (remote)", False),
    ("accelerate", "accelerate", False),
    ("transformers", "transformers", False),
    ("rerun", "rerun", False),
]:
    try:
        m = importlib.import_module(mod)
        line(label, getattr(m, "__version__", "importable"))
    except Exception as e:  # noqa: BLE001
        ok = ok and not required
        line(label, f"MISSING: {e!r}", not required)

section("torch / GPU")
try:
    import torch

    line("torch", f"{torch.__version__} (built for CUDA {torch.version.cuda})")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            line(f"cuda:{i}", f"{p.name}, sm_{p.major}{p.minor}, {p.total_memory / 2**30:.0f} GiB")
        a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        line("bf16 matmul", f"ok, |a@a|={float((a @ a).float().norm()):.1f}")
        line("arch list", " ".join(torch.cuda.get_arch_list()))
    else:
        line("cuda", "not available (fine on a robot-only machine)", False)
except Exception as e:  # noqa: BLE001
    ok = False
    line("torch", repr(e), False)

section("serial ports (SO-101 servo boards show up as ttyACM*/ttyUSB*)")
try:
    from serial.tools import list_ports

    ports = [p for p in list_ports.comports() if "ttyS" not in p.device]
    for p in ports:
        rw = os.access(p.device, os.R_OK | os.W_OK)
        line(p.device, f"{p.description} [{p.hwid}]" + ("" if rw else "  <- no read/write permission"), rw)
    links = [f for f in glob.glob("/dev/so101*")]
    for f in links:
        line(f, "-> " + os.path.realpath(f))
    if not ports:
        line("ports", "none found (robot not plugged in / usbip not attached yet)", False)
except Exception as e:  # noqa: BLE001
    line("pyserial", repr(e), False)

section("cameras")
vids = sorted(glob.glob("/dev/video*"))
line("/dev/video*", " ".join(vids) if vids else "none", bool(vids))

section("calibration / caches")
cal = os.environ.get("HF_LEROBOT_CALIBRATION", "?")
files = sorted(glob.glob(os.path.join(cal, "**", "*.json"), recursive=True))
line("calibration dir", cal)
for f in files:
    line("  calibration", os.path.relpath(f, cal))
line("HF_HOME", os.environ.get("HF_HOME", "?"))
line("DISPLAY", os.environ.get("DISPLAY") or "(unset: rerun/pynput run headless)")

print("\nRESULT:", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
