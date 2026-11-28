"""Opt-in tweaks for LeRobot inside the so101 container (loaded via PYTHONPATH).

LEROBOT_MOTOR_TIMEOUT_MS=<ms>  raise the servo-bus reply timeout (LeRobot default: 50 ms).
    Needed when the servo board is attached over USB/IP across a network: every bus
    transaction pays one network round trip, and replies slower than the timeout are
    reported as "motor does not answer". The class attribute is patched right after
    lerobot.motors.motors_bus is imported, so nothing is imported at startup otherwise.
"""

import importlib.abc
import importlib.util
import os
import sys

_TIMEOUT_MS = os.environ.get("LEROBOT_MOTOR_TIMEOUT_MS", "").strip()
_TARGET = "lerobot.motors.motors_bus"


class _PatchMotorTimeout(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TARGET:
            return None
        sys.meta_path.remove(self)  # let the normal finders locate the real module
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            module.SerialMotorsBus.default_timeout = int(_TIMEOUT_MS)

        spec.loader.exec_module = exec_and_patch
        return spec


if _TIMEOUT_MS:
    sys.meta_path.insert(0, _PatchMotorTimeout())
