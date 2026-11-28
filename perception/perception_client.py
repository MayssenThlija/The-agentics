"""Client for the perception server. Copy this ONE file to your computer — it only uses the Python
standard library, so it works inside the LeRobot environment without installing anything.

    from perception_client import Perception
    p = Perception("http://192.168.x.x:8000")     # IP of the laptop running perception_server.py

    p.health()                          # {'camera_ok': True, 'has_background': True, ...}
    p.objects()                         # all objects on the table
    p.objects(label="orange_box")       # only orange boxes
    p.objects(zone="table")             # objects NOT in the drop zone (= still to pick)
    p.in_drop(label="black_box")        # True / False
    p.wait_until_in_drop(label="orange_box", timeout=10)   # poll until it is in the drop zone
    p.capture_background()              # table must be EMPTY and the arm parked

Each object is a dict:
    {"label": "orange_box" | "black_box" | "gland" | "object",
     "color": "orange" | "black" | "white" | "green" | ...,
     "zone":  "drop" | "table",
     "center_px": [x, y], "bbox": [x, y, w, h], "area_px": int, "height_mm": int | None}

Command line test:   python perception_client.py http://192.168.x.x:8000
"""
import json
import sys
import time
import urllib.parse
import urllib.request


class Perception:
    def __init__(self, url="http://localhost:8000", timeout=25):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _req(self, path, method="GET", **params):
        params = {k: v for k, v in params.items() if v is not None}
        full = self.url + path + ("?" + urllib.parse.urlencode(params) if params else "")
        req = urllib.request.Request(full, method=method, data=b"" if method == "POST" else None)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def health(self):
        return self._req("/health")

    def objects(self, label=None, color=None, zone=None, frames=5):
        """Objects seen in at least half of the last `frames` camera frames."""
        return self._req("/objects", label=label, color=color, zone=zone, frames=frames)["objects"]

    def in_drop(self, label=None, color=None):
        return self._req("/check_drop", label=label, color=color)["in_drop"]

    def wait_until_in_drop(self, label=None, color=None, timeout=10.0, poll=0.5):
        end = time.time() + timeout
        while time.time() < end:
            if self.in_drop(label, color):
                return True
            time.sleep(poll)
        return False

    def capture_background(self):
        return self._req("/background", method="POST")

    def save_image(self, path="perception.jpg"):
        with urllib.request.urlopen(self.url + "/image.jpg", timeout=self.timeout) as r, open(path, "wb") as f:
            f.write(r.read())
        return path


if __name__ == "__main__":
    p = Perception(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000")
    print("health:", p.health())
    for o in p.objects():
        print(f"  {o['label']:<11} {o['color']:<7} zone={o['zone']:<6} center={o['center_px']} height={o['height_mm']}")
    print("something in drop zone:", p.in_drop())
