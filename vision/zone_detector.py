import cv2
import numpy as np
from config import (ZONE_LOWER, ZONE_UPPER, OBJECT_LOWER, OBJECT_UPPER,
                    MIN_OBJECT_AREA, MIN_ZONE_AREA, BORDER_MARGIN_PX)

KERNEL = np.ones((5, 5), np.uint8)


def _mask(frame, lower, upper):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)


def find_zone(frame):
    """Convex hull around the yellow tape, or None."""
    mask = _mask(frame, ZONE_LOWER, ZONE_UPPER)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 300]
    if not contours:
        return None
    hull = cv2.convexHull(np.vstack(contours))
    if cv2.contourArea(hull) < MIN_ZONE_AREA:
        return None
    return hull

def find_object(frame):
    mask = _mask(frame, OBJECT_LOWER, OBJECT_UPPER)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < MIN_OBJECT_AREA:
        return None
    x, y, w, h = cv2.boundingRect(c)
    return {"x": x + w // 2, "y": y + h // 2, "width": w, "height": h,
            "base": (x + w // 2, y + int(h * 0.85))}


def check_placement(frame):
    zone = find_zone(frame)
    obj = find_object(frame)
    if zone is None or obj is None:
        return {"result": "UNCERTAIN", "zone": zone, "object": obj}
    dist = cv2.pointPolygonTest(zone, obj["base"], True)  # >0 inside
    result = "SUCCESS" if dist >= -BORDER_MARGIN_PX else "FAILURE"
    return {"result": result, "zone": zone, "object": obj, "distance": dist}
