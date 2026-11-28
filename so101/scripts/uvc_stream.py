"""User-space webcam driver (libuvc over raw USB) -> LeRobot `zmq` camera stream.

Docker Desktop's VM kernel has no uvcvideo / video4linux, so a webcam attached over USB/IP
never becomes /dev/video*. libuvc talks UVC directly over usbfs (/dev/bus/usb), which the VM
does have, and this publishes the MJPEG frames the way LeRobot's zmq camera expects them
(RGB data in the JPEG). Started by the recorder entrypoint, one process per webcam:

    python uvc_stream.py --bus 3 --addr 2 --name wrist --port 5560
"""

import argparse
import base64
import ctypes
import json
import signal
import sys
import threading
import time

import cv2
import numpy as np
import zmq

p = argparse.ArgumentParser()
p.add_argument("--bus", type=int, required=True)
p.add_argument("--addr", type=int, required=True)
p.add_argument("--name", default="wrist")
p.add_argument("--port", type=int, default=5560)
p.add_argument("--width", type=int, default=640)
p.add_argument("--height", type=int, default=480)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--quality", type=int, default=85)
args = p.parse_args()

UVC_FRAME_FORMAT_MJPEG = 7
uvc = ctypes.CDLL("libuvc.so.0")
uvc.uvc_strerror.restype = ctypes.c_char_p
uvc.uvc_get_bus_number.restype = ctypes.c_uint8
uvc.uvc_get_device_address.restype = ctypes.c_uint8


class UvcFrame(ctypes.Structure):  # leading fields of struct uvc_frame (libuvc 0.0.7)
    _fields_ = [("data", ctypes.c_void_p), ("data_bytes", ctypes.c_size_t),
                ("width", ctypes.c_uint32), ("height", ctypes.c_uint32), ("frame_format", ctypes.c_int)]


def check(err: int, what: str) -> None:
    if err < 0:
        sys.exit(f"[{args.name}] {what} failed: {uvc.uvc_strerror(err).decode()} ({err})")


ctx = ctypes.c_void_p()
check(uvc.uvc_init(ctypes.byref(ctx), None), "uvc_init")

# find the device by USB bus number + address (several identical webcams have the same vid:pid)
dev_list = ctypes.POINTER(ctypes.c_void_p)()
check(uvc.uvc_get_device_list(ctx, ctypes.byref(dev_list)), "uvc_get_device_list")
dev, i = None, 0
while dev_list[i]:
    d = ctypes.c_void_p(dev_list[i])
    if uvc.uvc_get_bus_number(d) == args.bus and uvc.uvc_get_device_address(d) == args.addr:
        dev = d
        uvc.uvc_ref_device(dev)
    i += 1
uvc.uvc_free_device_list(dev_list, 1)
if dev is None:
    sys.exit(f"[{args.name}] no UVC device at bus {args.bus} address {args.addr}")

devh = ctypes.c_void_p()
check(uvc.uvc_open(dev, ctypes.byref(devh)), "uvc_open")
ctrl = ctypes.create_string_buffer(256)  # uvc_stream_ctrl_t (opaque here, ~40 bytes)
check(uvc.uvc_get_stream_ctrl_format_size(devh, ctrl, UVC_FRAME_FORMAT_MJPEG, args.width, args.height, args.fps),
      f"MJPEG {args.width}x{args.height}@{args.fps}")

sock = zmq.Context.instance().socket(zmq.PUB)
sock.setsockopt(zmq.SNDHWM, 2)
sock.bind(f"tcp://127.0.0.1:{args.port}")
lock = threading.Lock()
stats = {"sent": 0, "bad": 0}


@ctypes.CFUNCTYPE(None, ctypes.POINTER(UvcFrame), ctypes.c_void_p)
def on_frame(frame_p, _user):
    f = frame_p.contents
    jpeg = ctypes.string_at(f.data, f.data_bytes)
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:  # truncated/corrupt frame
        stats["bad"] += 1
        return
    if bgr.shape[1] != args.width or bgr.shape[0] != args.height:
        bgr = cv2.resize(bgr, (args.width, args.height))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # LeRobot's zmq convention: RGB data in the JPEG
    out = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, args.quality])[1].tobytes()
    with lock:
        sock.send_string(json.dumps({"timestamps": {args.name: time.time()},
                                     "images": {args.name: base64.b64encode(out).decode("ascii")}}))
        stats["sent"] += 1


check(uvc.uvc_start_streaming(devh, ctrl, on_frame, None, 0), "uvc_start_streaming")
print(f"[{args.name}] streaming bus {args.bus} addr {args.addr} -> tcp://127.0.0.1:{args.port}", flush=True)

stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *_: stop.set())
signal.signal(signal.SIGINT, lambda *_: stop.set())
while not stop.wait(5):
    with lock:
        sent, bad = stats["sent"], stats["bad"]
        stats["sent"] = stats["bad"] = 0
    print(f"[{args.name}] {sent / 5:.1f} fps" + (f" ({bad} corrupt dropped)" if bad else ""), flush=True)
uvc.uvc_stop_streaming(devh)
uvc.uvc_close(devh)
uvc.uvc_unref_device(dev)
uvc.uvc_exit(ctx)
