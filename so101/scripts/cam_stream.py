#!/usr/bin/env python3
"""Stream cameras from this machine to the so101-rec recorder (LeRobot `zmq` cameras).

Run NATIVELY on the Mac the cameras are plugged into (not via longcable, not in Docker):

    pip3 install opencv-python pyzmq            # + depthai if you use an OAK
    python3 cam_stream.py --list                # test picture of every webcam -> cam<N>.jpg
    python3 cam_stream.py front=1 wrist=2       # two USB webcams (indices from --list)
    python3 cam_stream.py front=1 oak           # a webcam + the OAK (Movidius / Luxonis)

Each camera gets its own port (5555, 5556, ... in the order given). The recorder container
finds them by itself and names them as given here (front, wrist, oak, ...). macOS asks for
camera access for your terminal app the first time. Leave this running while recording:
a preview window shows all cameras side by side with their frame rate (q = quit,
--no-preview to stream without it).

Frames are sent the way LeRobot's own zmq image server does it (RGB data in the JPEG), so
colours come out right in the dataset.
"""

import argparse
import base64
import json
import sys
import threading
import time

import cv2
import numpy as np
import zmq

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("cameras", nargs="*", help="name=<webcam index> | oak | name=oak | name=fake")
p.add_argument("--list", action="store_true", help="save a test picture of webcam 0..5 and exit")
p.add_argument("--width", type=int, default=640)
p.add_argument("--height", type=int, default=480)
p.add_argument("--fps", type=float, default=30)
p.add_argument("--quality", type=int, default=85, help="JPEG quality")
p.add_argument("--base-port", type=int, default=5555)
p.add_argument("--no-preview", action="store_true", help="don't open the side-by-side preview window")
args = p.parse_args()
BACKEND = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY


def open_webcam(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, BACKEND)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    return cap


if args.list:
    for i in range(6):
        cap = open_webcam(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok:
            cv2.imwrite(f"cam{i}.jpg", frame)
            print(f"  webcam {i}: {frame.shape[1]}x{frame.shape[0]}  -> cam{i}.jpg")
    try:
        import depthai as dai

        print(f"  OAK: {len(dai.Device.getAllAvailableDevices())} found")
    except ImportError:
        print("  OAK: (pip3 install depthai to check)")
    sys.exit(0)

if not args.cameras:
    p.print_help()
    sys.exit(2)


def frames_webcam(index: int):
    cap = open_webcam(index)
    if not cap.isOpened():
        raise SystemExit(f"webcam {index} can't be opened (camera permission? run --list)")
    while True:
        ok, frame = cap.read()
        if ok:
            yield frame
        else:
            time.sleep(0.01)


def frames_oak():
    import depthai as dai

    if not dai.Device.getAllAvailableDevices():
        raise SystemExit("no OAK found - plugged in? not shared in longcable?")
    with dai.Pipeline() as pipeline:
        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        out = cam.requestOutput((args.width, args.height), dai.ImgFrame.Type.BGR888i, fps=args.fps)
        queue = out.createOutputQueue(maxSize=2, blocking=False)
        pipeline.start()
        while pipeline.isRunning():
            yield queue.get().getCvFrame()


def frames_fake(name: str):
    i = 0
    while True:
        img = np.zeros((args.height, args.width, 3), np.uint8)
        img[: args.height // 2] = (0, 0, 255)  # top half pure RED (BGR) - colour test
        cv2.putText(img, f"{name} {i}", (20, args.height - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        i += 1
        time.sleep(1 / args.fps)
        yield img


latest: dict[str, np.ndarray] = {}  # newest frame per camera, for the preview window
rate: dict[str, float] = {}


def stream(name: str, port: int, frames) -> None:
    sock = zmq.Context.instance().socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, 2)  # never queue stale frames
    sock.bind(f"tcp://*:{port}")
    sent, t_report = 0, time.time() + 5
    for bgr in frames:
        if bgr.shape[1] != args.width or bgr.shape[0] != args.height:
            bgr = cv2.resize(bgr, (args.width, args.height))
        latest[name] = bgr
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # LeRobot's zmq convention: RGB data in the JPEG
        jpeg = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()
        sock.send_string(json.dumps({"timestamps": {name: time.time()},
                                     "images": {name: base64.b64encode(jpeg).decode("ascii")}}))
        sent += 1
        if time.time() >= t_report:
            rate[name] = sent / 5
            print(f"  {name:<8} {sent / 5:5.1f} fps  tcp://*:{port}", flush=True)
            sent, t_report = 0, time.time() + 5


def mosaic(names: list[str], tile_h: int = 360) -> np.ndarray:
    """All cameras side by side, each labelled with its name and stream rate."""
    tiles = []
    for name in names:
        img = latest.get(name)
        tile = (np.zeros((tile_h, tile_h * 4 // 3, 3), np.uint8) if img is None
                else cv2.resize(img, (img.shape[1] * tile_h // img.shape[0], tile_h)))
        label = f"{name}  {rate[name]:.0f} fps" if name in rate else (name if img is not None else f"{name}  waiting...")
        cv2.rectangle(tile, (0, 0), (tile.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(tile, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        tiles.append(tile)
    return cv2.hconcat(tiles)


threads, names = [], []
for i, spec in enumerate(args.cameras):
    name, _, src = spec.partition("=") if "=" in spec else (spec, "", spec)
    port = args.base_port + i
    if src == "oak":
        gen = frames_oak()
    elif src == "fake":
        gen = frames_fake(name)
    elif src.isdigit():
        gen = frames_webcam(int(src))
    else:
        raise SystemExit(f"don't understand camera '{spec}' (use name=<index>, oak, name=oak, name=fake)")
    print(f"{name}: {src} -> tcp://*:{port}")
    t = threading.Thread(target=stream, args=(name, port, gen), daemon=True)
    t.start()
    threads.append(t)
    names.append(name)

# Preview window (main thread - required for GUI on macOS). q / Esc in the window = quit.
preview = not args.no_preview
try:
    while all(t.is_alive() for t in threads):
        if preview:
            try:
                cv2.imshow("so101 cameras (q = quit)", mosaic(names))
                if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                    break
            except cv2.error:
                print("  (no preview window available here - streaming only)")
                preview = False
        else:
            time.sleep(0.5)
except KeyboardInterrupt:
    pass
