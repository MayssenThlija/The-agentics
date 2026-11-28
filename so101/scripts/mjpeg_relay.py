"""Relay a raw MJPEG-over-TCP stream (ffmpeg on the Mac, see mac_cams.sh) to a LeRobot `zmq`
camera on 127.0.0.1. Started by the recorder entrypoint, one per camera:

    python mjpeg_relay.py --host host.docker.internal --port 5600 --name wrist --zmq-port 5580

mac_cams.sh already swaps red/blue in ffmpeg (LeRobot's zmq convention: RGB data in the JPEG),
so frames are passed through without decoding - almost no CPU. --convert re-encodes instead
(for a plain, unswapped MJPEG source).
"""

import argparse
import base64
import json
import socket
import sys
import time

import cv2
import numpy as np
import zmq

p = argparse.ArgumentParser()
p.add_argument("--host", default="host.docker.internal")
p.add_argument("--port", type=int, required=True)
p.add_argument("--name", required=True)
p.add_argument("--zmq-port", type=int, required=True)
p.add_argument("--width", type=int, default=640)
p.add_argument("--height", type=int, default=480)
p.add_argument("--quality", type=int, default=85)
p.add_argument("--connect-timeout", type=float, default=4)
p.add_argument("--convert", action="store_true", help="source is a normal JPEG: decode, swap, re-encode")
args = p.parse_args()

pub = zmq.Context.instance().socket(zmq.PUB)
pub.setsockopt(zmq.SNDHWM, 2)
pub.bind(f"tcp://127.0.0.1:{args.zmq_port}")

SOI, EOI = b"\xff\xd8", b"\xff\xd9"


def connect() -> socket.socket:
    s = socket.create_connection((args.host, args.port), timeout=2)
    s.settimeout(10)
    return s


deadline = time.time() + args.connect_timeout  # ffmpeg re-opens its listener ~1 s after each run
while True:
    try:
        sock = connect()
        break
    except OSError:
        if time.time() > deadline:
            sys.exit(f"[{args.name}] nothing streaming on {args.host}:{args.port}")
        time.sleep(0.3)
print(f"[{args.name}] {args.host}:{args.port} -> zmq 127.0.0.1:{args.zmq_port}", flush=True)

buf, sent, t_report = b"", 0, time.time() + 5
while True:
    try:
        chunk = sock.recv(1 << 16)
        if not chunk:
            raise ConnectionError("stream ended")
    except OSError as e:  # ffmpeg restarted / camera hiccup: reconnect
        print(f"[{args.name}] {e} - reconnecting", flush=True)
        sock.close()
        while True:
            time.sleep(0.5)
            try:
                sock = connect()
                break
            except OSError:
                pass
        buf = b""
        continue
    buf += chunk
    # take the newest complete JPEG, drop older ones (never fall behind)
    end = buf.rfind(EOI)
    if end < 0:
        continue
    start = buf.rfind(SOI, 0, end)
    jpeg, buf = buf[start:end + 2], buf[end + 2:]
    if start < 0:
        continue
    if args.convert:
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        if bgr.shape[1] != args.width or bgr.shape[0] != args.height:
            bgr = cv2.resize(bgr, (args.width, args.height))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # LeRobot's zmq convention: RGB data in the JPEG
        out = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()
    else:
        out = jpeg
    pub.send_string(json.dumps({"timestamps": {args.name: time.time()},
                                "images": {args.name: base64.b64encode(out).decode("ascii")}}))
    sent += 1
    if time.time() >= t_report:
        print(f"[{args.name}] {sent / 5:.1f} fps", flush=True)
        sent, t_report = 0, time.time() + 5
