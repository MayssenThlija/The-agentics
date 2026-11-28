from config import MAX_CORRECTION_PIXELS


def _clamp(value, limit):
    return max(-limit, min(limit, value))


def calculate_correction(previous_box, current_box):
    """Small, bounded shift based on where the box is now vs. where we aimed."""
    if not current_box or not current_box.get("found"):
        return {"dx": 0, "dy": 0, "safe": False}
    dx = _clamp(current_box["x"] - previous_box["x"], MAX_CORRECTION_PIXELS)
    dy = _clamp(current_box["y"] - previous_box["y"], MAX_CORRECTION_PIXELS)
    return {"dx": dx, "dy": dy, "safe": True}