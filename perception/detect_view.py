"""Live object detection viewer.

Run:  python detect_view.py

Keys (click on the video window first):
  b  capture background  -> do this with the table EMPTY (no boxes, arm in home position)
  r  draw the workspace (ROI): left-click the corners, then press ENTER. Only objects inside are detected.
  c  clear the workspace (detect everywhere again)
  m  show/hide the debug masks (orange / dark / raised)
  p  print detections as JSON in the terminal
  s  save a snapshot into ./snapshots
  q  quit (slider values are saved to params.json)

Sliders in the "params" window change the thresholds live.
"""
import json
import os
import time

import cv2
import numpy as np

from detector import Detector
from oak_camera import OakCamera

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"orange_box": (0, 140, 255), "black_box": (255, 0, 255), "gland": (0, 255, 0), "object": (255, 255, 0)}
SLIDER_MAX = {"orange_h_lo": 179, "orange_h_hi": 179, "orange_s_min": 255, "black_v_max": 255,
              "dark_diff_min": 255, "min_height_mm": 100, "max_height_mm": 500, "min_area_px": 5000,
              "change_min": 150, "min_thickness_px": 60, "box_min_area_px": 10000, "gland_change_pct": 100,
              "color_s_min": 255, "min_color_area_px": 2000,
              "gland_h_min": 200, "gland_h_max": 200, "glare_above_median": 100}


def make_sliders(det):
    cv2.namedWindow("params", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("params", 500, 560)
    for name, mx in SLIDER_MAX.items():
        cv2.createTrackbar(name, "params", int(det.params[name]), mx, lambda v: None)


def read_sliders(det):
    for name in SLIDER_MAX:
        det.params[name] = cv2.getTrackbarPos(name, "params")


roi_edit = {"active": False, "points": []}  # state while drawing the workspace


def on_mouse(event, x, y, flags, param):
    if roi_edit["active"] and event == cv2.EVENT_LBUTTONDOWN:
        roi_edit["points"].append([x, y])


def draw_roi(view, roi):
    if roi_edit["active"]:
        pts = roi_edit["points"]
        for p in pts:
            cv2.circle(view, tuple(p), 5, (255, 255, 0), -1)
        if len(pts) > 1:
            cv2.polylines(view, [np.array(pts, np.int32)], False, (255, 255, 0), 2)
        cv2.putText(view, "Click workspace corners, ENTER = done, ESC = cancel", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    elif roi:
        cv2.polylines(view, [np.array(roi, np.int32)], True, (255, 255, 0), 2)


def draw(color, objects, has_bg, roi=None, drop_zone=None):
    view = color.copy()
    draw_roi(view, roi)
    if drop_zone:
        pts = np.array(drop_zone, np.int32)
        cv2.polylines(view, [pts], True, (0, 220, 255), 2)
        x, y = pts.min(axis=0)
        n_in = sum(o["zone"] == "drop" for o in objects)
        cv2.putText(view, f"DROP ZONE ({n_in})", (int(x), max(15, int(y) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
    for o in objects:
        x, y, w, h = o["bbox"]
        c = COLORS.get(o["label"], (255, 255, 255))
        cv2.rectangle(view, (x, y), (x + w, y + h), c, 2)
        cv2.circle(view, tuple(o["center_px"]), 4, c, -1)
        text = o["label"] + (f" ({o['color']})" if o["label"] in ("gland", "object") else "") + (f" {o['height_mm']}mm" if o["height_mm"] is not None else "")
        cv2.putText(view, text, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        if o.get("zone") == "drop":
            cv2.putText(view, "IN DROP", (x, y + h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 2)
    if not has_bg and not roi_edit["active"]:
        cv2.putText(view, "No background yet: clear the table and press 'b'", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(view, f"{len(objects)} objects", (10, view.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return view


def main():
    det = Detector(HERE)
    make_sliders(det)
    cv2.namedWindow("detection")
    cv2.setMouseCallback("detection", on_mouse)
    print(__doc__)
    while True:  # reconnect loop: if the camera drops out, wait and try again
        try:
            if run(det):
                break
        except Exception as e:
            print(time.strftime("%H:%M:%S"), f"Camera lost ({type(e).__name__}). Reconnecting in 3 s...")
            time.sleep(3)
    det.save_params()
    cv2.destroyAllWindows()


def run(det):
    """Returns True when the user pressed q."""
    show_masks = False
    with OakCamera() as cam:
        while True:
            color, depth = cam.read()
            read_sliders(det)
            objects = det.detect(color, depth)
            cv2.imshow("detection", draw(color, objects, det.has_background(), det.roi, det.drop_zone))

            if show_masks:
                orange, dark, raised, changed = det.masks(color, depth)
                dbg = np.zeros_like(color)
                dbg[changed] = (90, 90, 90)  # grey   = looks different from the empty table
                dbg[raised] = (0, 255, 0)    # green  = raised (has height)
                dbg[dark] = (255, 0, 255)    # purple = new dark pixels
                dbg[orange] = (0, 140, 255)  # orange = orange pixels
                cv2.imshow("masks (orange / purple=dark / green=raised)", dbg)

            key = cv2.waitKey(1) & 0xFF
            if roi_edit["active"]:  # while drawing the workspace, only ENTER / ESC matter
                if key == 13:  # ENTER
                    det.set_roi(roi_edit["points"])
                    roi_edit["active"] = False
                    print("Workspace saved (roi.json):", det.roi)
                elif key == 27:  # ESC
                    roi_edit["active"] = False
                    print("Workspace drawing cancelled.")
                continue
            if key == ord("q"):
                return True
            elif key == ord("r"):
                roi_edit["active"] = True
                roi_edit["points"] = []
                print("Click the corners of the workspace in the detection window, then press ENTER.")
            elif key == ord("c"):
                det.set_roi(None)
                print("Workspace cleared: detecting everywhere.")
            elif key == ord("b"):
                print("Capturing background... keep the table empty.")
                colors, depths = [], []
                for _ in range(15):
                    c, d = cam.read()
                    colors.append(c)
                    depths.append(d)
                det.set_background(colors, depths)
                print("Background saved (bg_color.png, bg_depth.png).")
                print("Drop zone (yellow tape):", "found" if det.drop_zone else "NOT found - is the tape in view?")
            elif key == ord("m"):
                show_masks = not show_masks
                if not show_masks:
                    cv2.destroyWindow("masks (orange / purple=dark / green=raised)")
            elif key == ord("p"):
                print(json.dumps(objects, indent=2))
            elif key == ord("s"):
                os.makedirs(os.path.join(HERE, "snapshots"), exist_ok=True)
                ts = time.strftime("%H%M%S")
                cv2.imwrite(os.path.join(HERE, "snapshots", f"detect_{ts}.png"), draw(color, objects, True, det.roi, det.drop_zone))
                cv2.imwrite(os.path.join(HERE, "snapshots", f"color_{ts}.png"), color)
                if depth is not None:  # 16-bit PNG in mm, for offline debugging
                    cv2.imwrite(os.path.join(HERE, "snapshots", f"depth_{ts}.png"), depth)
                print("Saved snapshot", ts)


if __name__ == "__main__":
    main()
