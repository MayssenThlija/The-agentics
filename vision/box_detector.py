import cv2
from config import BOX_COLOR_LOWER, BOX_COLOR_UPPER


def detect_box(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BOX_COLOR_LOWER, BOX_COLOR_UPPER)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return {"found": False, "confidence": 0.0}

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 500:
        return {"found": False, "confidence": 0.0}

    x, y, w, h = cv2.boundingRect(largest)
    return {"found": True, "x": x + w // 2, "y": y + h // 2,
            "width": w, "height": h, "confidence": 0.8}
