import csv
import os
from datetime import datetime

LOG_FILE = "data/attempts.csv"
FIELDS = ["time", "attempt", "box_x", "box_y", "result", "dx", "dy"]


def save_attempt(box, attempt, result, correction=None):
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "time": datetime.now().isoformat(timespec="seconds"),
            "attempt": attempt,
            "box_x": box.get("x") if box else None,
            "box_y": box.get("y") if box else None,
            "result": result,
            "dx": correction["dx"] if correction else 0,
            "dy": correction["dy"] if correction else 0,
        })