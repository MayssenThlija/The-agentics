import cv2
from config import CAMERA_SOURCE
from vision.box_detector import detect_box

cap = cv2.VideoCapture(CAMERA_SOURCE)
if not cap.isOpened():
    raise SystemExit(f"Cannot open source: {CAMERA_SOURCE}")

frame_id = 0
paused = False
frame = None

while True:
    if not paused:
        ret, frame = cap.read()
        if not ret:
            print("End of video / no frame")
            break
        frame_id += 1

    box = detect_box(frame)
    view = frame.copy()
    if box["found"]:
        x, y, w, h = box["x"], box["y"], box["width"], box["height"]
        cv2.rectangle(view, (x - w // 2, y - h // 2), (x + w // 2, y + h // 2), (0, 255, 0), 2)
        cv2.circle(view, (x, y), 6, (0, 0, 255), -1)
        if frame_id % 15 == 0:
            print(f"frame {frame_id}: box at ({x}, {y})")

    cv2.imshow("RoboRecover", view)
    key = cv2.waitKey(30) & 0xFF
    if key == ord("q"):
        break
    elif key == ord(" "):
        paused = not paused
    elif key == ord("s"):
        cv2.imwrite(f"data/frame_{frame_id}.jpg", frame)
        print("saved frame")

cap.release()
cv2.destroyAllWindows()