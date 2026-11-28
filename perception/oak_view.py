"""OAK-D-Lite preview: color image + depth, side by side.

Run:   python oak_view.py            (color + depth, USB2 mode = stable)
       python oak_view.py --usb3     (faster USB3 mode, may disconnect on weak ports)
       python oak_view.py --no-depth (color only)

Keys:  q = quit   s = save a snapshot into ./snapshots
Mouse: move over the color image to see the distance (mm) at that pixel.
If the camera disconnects, the script waits and reconnects automatically.
"""
import argparse
import os
import time

import cv2
import depthai as dai
import numpy as np

W, H = 640, 480  # color resolution (4:3, matches the IMX214 sensor)
FPS = 15

parser = argparse.ArgumentParser()
parser.add_argument("--no-depth", action="store_true", help="only show the color camera")
parser.add_argument("--usb3", action="store_true", help="allow USB3 speed (default: USB2, more stable)")
parser.add_argument("--rotate", type=int, choices=[0, 180], default=180,
                    help="rotate the image (default 180, because the camera is mounted upside down)")
args = parser.parse_args()

mouse = [W // 2, H // 2]


def on_mouse(event, x, y, flags, param):
    mouse[0], mouse[1] = min(x, W - 1), min(y, H - 1)


def run_once():
    """Open the camera and show frames. Returns True if the user pressed q."""
    speed = dai.UsbSpeed.SUPER if args.usb3 else dai.UsbSpeed.HIGH
    device = dai.Device(dai.Device.getAllAvailableDevices()[0], speed)
    print("Connected:", device.getDeviceId(), "USB speed:", device.getUsbSpeed().name)

    with dai.Pipeline(device) as pipeline:
        color_cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        q_color = color_cam.requestOutput((W, H), fps=FPS).createOutputQueue(
            maxSize=4, blocking=False)

        q_depth = None
        if not args.no_depth:
            left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
            right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
            stereo = pipeline.create(dai.node.StereoDepth).build(
                left.requestOutput((640, 480), fps=FPS),
                right.requestOutput((640, 480), fps=FPS),
                presetMode=dai.node.StereoDepth.PresetMode.ROBOTICS,
            )
            stereo.setLeftRightCheck(True)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)  # depth pixels line up with color pixels
            stereo.setOutputSize(W, H)
            q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        cv2.namedWindow("OAK color")
        cv2.setMouseCallback("OAK color", on_mouse)
        color = depth = None
        print("Running. Press q to quit, s to save a snapshot.")

        while pipeline.isRunning():
            f = q_color.tryGet()
            if f is not None:
                color = f.getCvFrame()
                if args.rotate == 180:
                    color = cv2.rotate(color, cv2.ROTATE_180)
            if q_depth is not None:
                d = q_depth.tryGet()
                if d is not None:
                    depth = d.getFrame()  # uint16, millimetres, 0 = unknown
                    if args.rotate == 180:
                        depth = cv2.rotate(depth, cv2.ROTATE_180)  # keep depth aligned with color

            if color is not None:
                view = color.copy()
                x, y = mouse
                cv2.drawMarker(view, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
                if depth is not None and depth.shape[:2] == view.shape[:2]:
                    mm = int(depth[y, x])
                    label = f"{mm} mm" if mm else "no depth"
                    cv2.putText(view, label, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("OAK color", view)

            if depth is not None:
                valid = depth[depth > 0]
                hi = np.percentile(valid, 98) if valid.size else 1000
                vis = np.clip(depth.astype(np.float32) / max(hi, 1) * 255, 0, 255).astype(np.uint8)
                vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
                vis[depth == 0] = 0  # black = no depth measured
                cv2.imshow("OAK depth (near=blue, far=red)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return True
            if key == ord("s") and color is not None:
                os.makedirs("snapshots", exist_ok=True)
                ts = time.strftime("%H%M%S")
                cv2.imwrite(f"snapshots/color_{ts}.png", color)
                if depth is not None:
                    cv2.imwrite(f"snapshots/depth_{ts}.png", depth)  # 16-bit PNG, mm
                print("Saved snapshot", ts)
    return False


while True:
    if not dai.Device.getAllAvailableDevices():
        print("Waiting for OAK camera... (check the USB cable)")
        time.sleep(2)
        continue
    try:
        if run_once():
            break
    except Exception as e:  # device lost / crashed -> retry
        print(f"Camera connection lost ({type(e).__name__}: {e}). Reconnecting in 3 s...")
        time.sleep(3)

cv2.destroyAllWindows()
