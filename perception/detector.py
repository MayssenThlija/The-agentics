"""Object detection on the table: orange box, black box, cable gland.

Idea (combine color + depth):
  1. Background = the EMPTY table (color + depth), captured once with key 'b'.
  2. orange  pixels: orange hue in HSV                           -> orange box
     dark    pixels: dark now, but NOT dark in the background    -> black box  (cables lying still are ignored)
     raised  pixels: closer to the camera than the empty table   -> anything with height (finds the white gland)
  3. Each class is grouped into blobs separately (so boxes stay tight).
     "raised" only counts where the color image also changed (depth on a white table is noisy).
     Long thin blobs (cables) are dropped.
Shadows are not orange, usually not very dark, and have no height -> ignored.
"""
import json
import os
import warnings

import cv2
import numpy as np

DEFAULT_PARAMS = {
    "orange_h_lo": 3,      # HSV hue range for orange (OpenCV hue is 0-179)
    "orange_h_hi": 22,
    "orange_s_min": 120,   # minimum saturation for orange
    "black_v_max": 70,     # a pixel darker than this counts as "black"
    "dark_diff_min": 50,   # ...and it must be at least this much darker than the background
    "min_height_mm": 8,    # a pixel at least this high above the table counts as "raised"
    "max_height_mm": 250,  # ignore things higher than this (hands, the arm)
    "min_area_px": 300,    # ignore blobs smaller than this
    "change_min": 30,      # how different from the empty table a pixel must look to count as "changed"
    "min_thickness_px": 12,  # thinner shapes are cables, not objects
    "box_min_area_px": 1200,  # orange/black blobs smaller than this are glands, not boxes
    "gland_change_pct": 30,
    "color_s_min": 70,     # coloured parts: saturation above this (table and white parts are ~0-20)
    "min_color_area_px": 100,  # coloured parts can be small  # at least this % of a gland blob must look different from the empty table
    "gland_h_min": 15,     # plausible gland height range (mm)
    "gland_h_max": 80,
    "glare_above_median": 30,  # background pixels this much brighter than the typical table = reflection
}


def colour_name(hsv_pixels):
    """Name the colour of a set of HSV pixels (N x 3)."""
    if len(hsv_pixels) == 0:
        return "unknown"
    h, s, v = np.median(hsv_pixels, axis=0)
    if v < 60:
        return "black"
    if s < 45:
        return "white" if v > 150 else "grey"
    if h < 5 or h >= 165:
        return "red"
    if h < 19:
        return "orange"
    if h < 26:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


class Detector:
    def __init__(self, folder="."):
        self.folder = folder
        self.params = dict(DEFAULT_PARAMS)
        self.bg_color = None
        self.bg_depth = None
        self.roi = None  # list of [x, y] points: only detect inside this polygon (the workspace)
        self.drop_zone = None  # polygon of the yellow-tape square, found automatically in the background
        self._load()

    # ---------- drop zone (yellow tape) ----------
    @staticmethod
    def find_drop_zone(bg_color, min_area=2000):
        """The biggest yellow area in the EMPTY-table image = the taped drop zone. Returns its outline."""
        hsv = cv2.cvtColor(bg_color, cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(hsv, (15, 90, 80), (35, 255, 255))
        yellow = cv2.morphologyEx(yellow, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            return None
        biggest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(biggest) < min_area:
            return None
        return cv2.convexHull(biggest).reshape(-1, 2).tolist()  # outer edge of the tape square

    def zone_of(self, point):
        if self.drop_zone and cv2.pointPolygonTest(np.array(self.drop_zone, np.int32),
                                                   (float(point[0]), float(point[1])), False) >= 0:
            return "drop"
        return "table"

    # ---------- region of interest ----------
    def set_roi(self, points):
        self.roi = [list(map(int, p)) for p in points] if points and len(points) >= 3 else None
        with open(self._path("roi.json"), "w") as f:
            json.dump(self.roi, f)

    def roi_mask(self, shape):
        if not self.roi:
            return np.ones(shape[:2], bool)
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillPoly(m, [np.array(self.roi, np.int32)], 255)
        return m > 0

    # ---------- background ----------
    def set_background(self, colors, depths):
        """colors/depths: lists of frames of the EMPTY table (10-20 frames is good)."""
        self.bg_color = np.median(np.stack(colors), axis=0).astype(np.uint8)
        depths = [d for d in depths if d is not None]
        if depths:
            stack = np.stack(depths).astype(np.float32)
            stack[stack == 0] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # pixels with no depth at all
                bg = np.nanmedian(stack, axis=0)
            self.bg_depth = np.nan_to_num(bg, nan=0).astype(np.uint16)
        self.drop_zone = self.find_drop_zone(self.bg_color)
        self._save()

    def has_background(self):
        return self.bg_color is not None

    # ---------- detection ----------
    def masks(self, color, depth):
        """Returns 4 boolean masks: orange, dark, raised, changed."""
        P = self.params
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        v = hsv[..., 2].astype(np.int16)
        orange_range = ((P["orange_h_lo"], P["orange_s_min"], 60), (P["orange_h_hi"], 255, 255))

        orange = cv2.inRange(hsv, *orange_range) > 0
        dark = v < P["black_v_max"]
        raised = np.zeros(dark.shape, bool)
        changed = np.ones(dark.shape, bool)
        if self.bg_color is not None:
            bg_hsv = cv2.cvtColor(self.bg_color, cv2.COLOR_BGR2HSV)
            bg_v = bg_hsv[..., 2].astype(np.int16)
            dark &= (bg_v - v) > P["dark_diff_min"]
            # orange things that were already in the background (e.g. yellow tape) are not objects
            bg_orange = cv2.dilate(cv2.inRange(bg_hsv, *orange_range), np.ones((7, 7), np.uint8)) > 0
            orange &= ~bg_orange
            # "changed" = the color image looks different from the empty table here
            diff = cv2.absdiff(cv2.GaussianBlur(color, (5, 5), 0), cv2.GaussianBlur(self.bg_color, (5, 5), 0))
            changed = diff.max(axis=2) > P["change_min"]
        if self.bg_depth is not None and depth is not None:
            ok = (depth > 0) & (self.bg_depth > 0)
            h = self.bg_depth.astype(np.int32) - depth.astype(np.int32)
            raised = ok & (h > P["min_height_mm"]) & (h < P["max_height_mm"])
            # depth on a plain white table is noisy: only trust "raised" where the image also changed
            near_change = cv2.dilate(changed.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            raised &= near_change
            if self.bg_color is not None:  # reflections on the table make depth unreliable
                bg_hsv8 = cv2.cvtColor(self.bg_color, cv2.COLOR_BGR2HSV)
                bg_v8 = bg_hsv8[..., 2]
                # bright AND colourless (so the yellow tape is not mistaken for a reflection)
                glare = (bg_v8 >= np.median(bg_v8) + P["glare_above_median"]) & (bg_hsv8[..., 1] < 60)
                glare = cv2.dilate(glare.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
                raised &= ~glare
        roi = self.roi_mask(color.shape)  # ignore everything outside the workspace
        return orange & roi, dark & roi, raised & roi, changed & roi

    def _blobs(self, mask, min_area=None, min_width=None, small=False):
        """Clean a mask and return contours that are big enough and not thin (cables).
        small=True: gentler cleaning for small, speckled objects (close holes first, tiny open)."""
        P = self.params
        min_area = P["min_area_px"] if min_area is None else min_area
        min_width = P["min_thickness_px"] if min_width is None else min_width
        m = mask.astype(np.uint8) * 255
        if small:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        else:
            k = np.ones((5, 5), np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
        out = []
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            # width = diameter of the biggest circle that fits inside the shape (robust for odd shapes)
            blob = np.zeros(m.shape, np.uint8)
            cv2.drawContours(blob, [c], -1, 255, -1)
            width = 2 * cv2.distanceTransform(blob, cv2.DIST_L2, 5).max()
            if width < min_width:
                continue  # long and thin -> cable
            out.append(c)
        return out

    def detect(self, color, depth):
        """Returns a list of dicts: label, center_px, bbox, area_px, height_mm."""
        orange, dark, raised, changed = self.masks(color, depth)
        P = self.params
        found = []
        for name, colour, mask in (("orange_box", "orange", orange), ("black_box", "black", dark)):
            for c in self._blobs(mask):
                # too small to be a box -> a gland of that colour (e.g. the black cable gland)
                found.append((name if cv2.contourArea(c) >= P["box_min_area_px"] else "gland", colour, c))
        boxes = np.zeros(raised.shape, np.uint8)
        cv2.drawContours(boxes, [c for _, _, c in found], -1, 255, -1)
        near_box = cv2.dilate(boxes, np.ones((61, 61), np.uint8)) > 0  # boxes + their shadows / depth halo

        # coloured small parts (e.g. the green one): clearly coloured now, colourless table before
        hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
        if self.bg_color is not None:
            bg_coloured = cv2.cvtColor(self.bg_color, cv2.COLOR_BGR2HSV)[..., 1] >= 60  # e.g. the tape
            bg_coloured = cv2.dilate(bg_coloured.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            tape_yellow = (hsv[..., 0] >= 19) & (hsv[..., 0] <= 25)  # same colour as the tape (e.g. tape on the gripper)
            sat_new = ((hsv[..., 1] > P["color_s_min"]) & (hsv[..., 2] > 50) & ~bg_coloured & ~orange
                       & ~tape_yellow & ~near_box & self.roi_mask(color.shape))
            for c in self._blobs(sat_new, min_area=P["min_color_area_px"], min_width=6, small=True):
                found.append(("by_colour", None, c))

        # gland: has height, but is not one of the objects found above
        taken = np.zeros(raised.shape, np.uint8)
        cv2.drawContours(taken, [c for _, _, c in found], -1, 255, -1)
        taken = cv2.dilate(taken, np.ones((15, 15), np.uint8)) > 0
        for c in self._blobs(raised & ~taken):
            g = np.zeros(raised.shape, np.uint8)
            cv2.drawContours(g, [c], -1, 255, -1)
            if (near_box & (g > 0)).any():
                continue  # touches the area around a box -> shadow or depth halo of that box
            found.append(("by_depth", None, c))

        H, W = raised.shape
        objects = []
        for label, colour, c in found:
            by_depth = label == "by_depth"
            x, y, w, h = cv2.boundingRect(c)
            if x <= 3 or y <= 3 or x + w >= W - 3 or y + h >= H - 3:
                continue  # cut off by the image border (usually a piece of the arm or a cable)
            M = cv2.moments(c)
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            blob = np.zeros(raised.shape, np.uint8)
            cv2.drawContours(blob, [c], -1, 255, -1)
            inside = blob > 0
            height = None
            if depth is not None and self.bg_depth is not None:
                sel = (cv2.dilate(blob, np.ones((9, 9), np.uint8)) > 0) & raised
                if sel.sum() > 20:
                    hh = self.bg_depth[sel].astype(np.int32) - depth[sel].astype(np.int32)
                    height = int(np.median(hh))
            if by_depth:  # found by depth only -> extra checks, then look at its real colour
                changed_pct = 100 * (changed & inside).sum() / max(inside.sum(), 1)
                if changed_pct < P["gland_change_pct"]:
                    continue  # depth says "something here" but the image looks like empty table -> noise
                if height is None or not (P["gland_h_min"] <= height <= P["gland_h_max"]):
                    continue
                obj_px = inside & changed  # pixels that really differ from the table
                colour = colour_name(hsv[obj_px] if obj_px.sum() > 20 else hsv[inside])
                label = "gland" if colour in ("white", "grey") else "object"
            elif label == "by_colour":
                colour = colour_name(hsv[(blob > 0) & (hsv[..., 1] > P["color_s_min"])])
                label = "object"
            objects.append({
                "label": label,
                "color": colour,
                "zone": self.zone_of((cx, cy)),
                "center_px": [cx, cy],
                "bbox": [x, y, w, h],
                "area_px": int(cv2.contourArea(c)),
                "height_mm": height,
            })
        objects.sort(key=lambda o: o["center_px"][0])  # left to right
        return objects

    # ---------- save / load ----------
    def _path(self, name):
        return os.path.join(self.folder, name)

    def _save(self):
        if self.bg_color is not None:
            cv2.imwrite(self._path("bg_color.png"), self.bg_color)
        if self.bg_depth is not None:
            cv2.imwrite(self._path("bg_depth.png"), self.bg_depth)
        self.save_params()

    def save_params(self):
        with open(self._path("params.json"), "w") as f:
            json.dump(self.params, f, indent=2)

    def _load(self):
        if os.path.exists(self._path("params.json")):
            with open(self._path("params.json")) as f:
                self.params.update(json.load(f))
        if os.path.exists(self._path("roi.json")):
            with open(self._path("roi.json")) as f:
                self.roi = json.load(f)
        if os.path.exists(self._path("bg_color.png")):
            self.bg_color = cv2.imread(self._path("bg_color.png"))
            self.drop_zone = self.find_drop_zone(self.bg_color)
        if os.path.exists(self._path("bg_depth.png")):
            self.bg_depth = cv2.imread(self._path("bg_depth.png"), cv2.IMREAD_UNCHANGED)
