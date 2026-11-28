import cv2
from config import CAMERA_SOURCE
from vision.zone_detector import check_placement

cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    raise SystemExit(f"Cannot open source: {CAMERA_SOURCE}")

paused, frame, n = False, None, 0
while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            break
        n += 1

    r = check_placement(frame)
    view = frame.copy()
    if r["zone"] is not None:
        cv2.polylines(view, [r["zone"]], True, (0, 255, 255), 3)
    if r["object"] is not None:
        o = r["object"]
        cv2.circle(view, o["base"], 8, (0, 0, 255), -1)
    colour = {"SUCCESS": (0, 200, 0), "FAILURE": (0, 0, 255), "UNCERTAIN": (200, 200, 0)}[r["result"]]
    cv2.putText(view, r["result"], (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, colour, 3)

    cv2.imshow("RoboRecover", view)
    key = cv2.waitKey(30) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):
        paused = not paused
    elif key == ord("s"):
        cv2.imwrite(f"data/frame_{n}.jpg", frame)

cap.release()
cv2.destroyAllWindows()
