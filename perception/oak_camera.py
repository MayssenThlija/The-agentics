"""Small wrapper around the OAK-D-Lite: gives you (color, depth) frames.

    from oak_camera import OakCamera
    with OakCamera() as cam:
        color, depth = cam.read()   # color: BGR uint8 (H,W,3); depth: uint16 mm (H,W), 0 = unknown

Depth is aligned to the color image, so color[y, x] and depth[y, x] are the same point.
"""
import time

import cv2
import depthai as dai


class OakCamera:
    def __init__(self, size=(640, 480), fps=15, rotate180=True, usb3=False, depth=True):
        self.size = size
        self.fps = fps
        self.rotate180 = rotate180  # our camera is mounted upside down
        self.usb3 = usb3            # USB2 is slower but much more stable on laptops
        self.use_depth = depth
        self.device = None
        self.pipeline = None
        self._color = None
        self._depth = None

    def start(self):
        infos = dai.Device.getAllAvailableDevices()
        if not infos:
            raise RuntimeError("No OAK camera found. Check the USB cable.")
        speed = dai.UsbSpeed.SUPER if self.usb3 else dai.UsbSpeed.HIGH
        self.device = dai.Device(infos[0], speed)
        print("OAK connected:", self.device.getDeviceId(), "USB:", self.device.getUsbSpeed().name)

        p = dai.Pipeline(self.device)
        cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        self.q_color = cam.requestOutput(self.size, fps=self.fps).createOutputQueue(maxSize=4, blocking=False)
        self.q_depth = None
        if self.use_depth:
            left = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
            right = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
            stereo = p.create(dai.node.StereoDepth).build(
                left.requestOutput((640, 480), fps=self.fps),
                right.requestOutput((640, 480), fps=self.fps),
                presetMode=dai.node.StereoDepth.PresetMode.ROBOTICS,
            )
            stereo.setLeftRightCheck(True)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            stereo.setOutputSize(*self.size)
            self.q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)
        p.start()
        self.pipeline = p
        return self

    def _rot(self, img):
        return cv2.rotate(img, cv2.ROTATE_180) if self.rotate180 else img

    def read(self, timeout=3.0):
        """Wait for a new color frame and return (color, latest depth or None)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if not self.pipeline.isRunning():
                raise RuntimeError("OAK pipeline stopped (camera disconnected?)")
            if self.q_depth is not None:
                d = self.q_depth.tryGetAll()
                if d:
                    self._depth = self._rot(d[-1].getFrame())
            c = self.q_color.tryGetAll()
            if c:
                self._color = self._rot(c[-1].getCvFrame())
                return self._color, self._depth
            time.sleep(0.005)
        raise TimeoutError("No frame from OAK camera")

    def stop(self):
        try:
            if self.pipeline is not None:
                self.pipeline.stop()
        finally:
            if self.device is not None:
                self.device.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
