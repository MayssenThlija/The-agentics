from config import MOVE_THRESHOLD_PIXELS


def verify_pick(box_before, box_after):
    """Returns SUCCESS, PICK_FAILED or UNCERTAIN."""
    if box_before is None or not box_before.get("found"):
        return "UNCERTAIN"
    if box_after is None or not box_after.get("found"):
        return "SUCCESS"  # box left the pick zone
    moved = abs(box_after["x"] - box_before["x"]) + abs(box_after["y"] - box_before["y"])
    if moved > MOVE_THRESHOLD_PIXELS:
        return "SUCCESS"
    return "PICK_FAILED"