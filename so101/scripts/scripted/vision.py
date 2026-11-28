"""Box detection on the fixed OVERHEAD camera of the SO-101 rig, by measured colour (Lab).

No "is this pixel orange?" thresholds at runtime:
  1. Normalise: the live frame is mapped onto the background through the TABLE colour measured
     in this very frame (exposure gain on L and a/b, white-balance offset on a/b).
  2. Segment: pixels that differ from the empty scene (background = recorded demos, box gone).
  3. Compare: each pixel's colour relative to the table is compared with the box colour measured
     in the demos; of the matching blobs the one CLOSEST in colour (with a box-like size) is the
     box. The black box is the darkest neutral blob.
Lab separates lightness from colour, so shadows and exposure changes mostly move L, not a/b.

From the team repo (MayssenThlija/The-agentics): background subtraction and thin-blob (cable)
rejection (perception/detector.py), yellow-zone hull and point-in-zone check (vision/zone_detector.py).
The fixed HSV thresholds survive only in find_hsv(), used once to bootstrap the library.
"""

import cv2
import numpy as np

K3, K5, K7 = (np.ones((k, k), np.uint8) for k in (3, 5, 7))
ZONE_MARGIN_PX = 12        # touching the yellow tape still counts as inside
MAX_BLOB_AREA = 30000
CABLE_WIDTH_PX = 12        # blobs thinner than this are cables


def lab(rgb):
    """float32 Lab of an RGB image (0..255): L 0..100, a/b roughly -128..127."""
    return cv2.cvtColor(np.clip(rgb.astype(np.float32), 0, 255) / 255.0, cv2.COLOR_RGB2LAB)


def pan_features(cx, cy):
    """Quadratic features of a box pixel position for the pan(at grasp) model."""
    x, y = (np.asarray(cx, float) - 320) / 320, (np.asarray(cy, float) - 240) / 240
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)


def _fill(contour, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    return mask


def _blobs(mask, min_area, min_width=CABLE_WIDTH_PX):
    """Cleaned blobs as (area, contour, bool mask), biggest first; cables (thin) dropped."""
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K7, iterations=2)
    out = []
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c)
        if not min_area <= area <= MAX_BLOB_AREA:
            continue
        filled = _fill(c, mask.shape)
        if 2 * cv2.distanceTransform(filled, cv2.DIST_L2, 5).max() >= min_width:
            out.append((area, c, filled > 0))
    return sorted(out, key=lambda b: -b[0])


def _describe(label, colour, area, outline, rel_lab=None, **extra):
    x, y, w, h = cv2.boundingRect(outline)
    centre = [int(x + w / 2), int(y + h / 2)]
    obj = {"label": label, "color": colour, "center_px": centre, "base_px": centre,
           "bbox": [int(x), int(y), int(w), int(h)], "area_px": int(area), **extra}
    if rel_lab is not None:
        obj["lab"] = [round(float(v), 1) for v in rel_lab]
        obj["chroma"] = round(float(np.hypot(rel_lab[1], rel_lab[2])), 1)
    return obj


def find_zone(rgb):
    """Convex hull of the yellow tape (team zone_detector.find_zone), measured on the background."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (18, 90, 110), (35, 255, 255))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K5)
    parts = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 150]
    if not parts:
        return None
    hull = cv2.convexHull(np.vstack(parts))
    return hull if cv2.contourArea(hull) >= 1500 else None


class Scene:
    """The overhead view of the empty workspace, and detection of boxes against it."""

    def __init__(self, bg, roi=None, ref=None, box_area=None):
        self.bg = bg                                    # RGB uint8, the scene without the box
        self.roi = roi                                  # uint8 0/255 workspace mask (the table)
        self.ref = {k: np.asarray(v, np.float32) for k, v in (ref or {}).items()}   # colour -> [dL, da, db]
        self.box_area = box_area                        # typical box blob area in px (from the demos)
        self.zone = find_zone(bg)
        self.inside = roi > 0 if roi is not None else np.ones(bg.shape[:2], bool)
        self.bg_table_rgb = self._table_rgb(bg)
        self.bg_lab = cv2.GaussianBlur(lab(bg), (5, 5), 0)
        self.bg_table = self._table(self.bg_lab)
        self.last_table = None                          # table colour of the last live frame

    def _table(self, L):
        """Table colour: median Lab of the brighter workspace pixels."""
        px = L[self.inside]
        return np.median(px[px[:, 0] >= np.percentile(px[:, 0], 40)], axis=0)

    def _table_rgb(self, rgb):
        px = rgb[self.inside].astype(np.float32)
        y = px.mean(1)
        return np.median(px[y >= np.percentile(y, 40)], axis=0)

    def normalised(self, rgb):
        """Live frame in Lab, mapped onto the background's table colour: exposure and white balance
        act as one gain per RGB channel, so first scale R, G, B until the table matches the
        background, then remove any small remaining tint in Lab."""
        gain = self.bg_table_rgb / np.maximum(self._table_rgb(rgb), 1.0)
        L = cv2.GaussianBlur(lab(rgb.astype(np.float32) * gain), (5, 5), 0)
        t = self.last_table = self._table(L)
        gain = self.bg_table[0] / max(t[0], 1.0)        # exposure scales L and a/b together
        L[..., 0] *= gain
        L[..., 1:] = (L[..., 1:] - t[1:]) * gain + self.bg_table[1:]   # white balance: remove the tint
        return L

    def _changed(self, n):
        d = n - self.bg_lab
        de = np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)   # L down-weighted (shadows)
        return (de > max(10.0, 4.0 * float(np.median(de[self.inside])))) & self.inside

    # ---------------------------------------------------------------- detection
    def objects(self, rgb, min_area=150):
        """Everything that differs from the empty scene; the boxes labelled by measured colour."""
        n = self.normalised(rgb)
        rel = n - self.bg_table                         # per pixel: [dL, da, db] relative to the table
        changed = self._changed(n)
        used = np.zeros(changed.shape, bool)
        out = []

        def add(label, colour, blob, **extra):
            area, contour, mask = blob
            out.append(_describe(label, colour, area, contour, np.median(rel[mask], axis=0), **extra))
            used[mask] = True

        ref = self.ref.get("orange")
        if ref is not None:
            ab = float(np.hypot(ref[1], ref[2]))
            dist = np.sqrt((rel[..., 1] - ref[1]) ** 2 + (rel[..., 2] - ref[2]) ** 2 + (0.3 * (rel[..., 0] - ref[0])) ** 2)
            scored = [(float(np.median(dist[b[2]])), b) for b in _blobs(((dist < 0.5 * ab) & changed).astype(np.uint8) * 255, min_area, 10)]
            if self.box_area:                           # box-like size (a chips bag is far bigger)
                scored = [s for s in scored if 0.3 * self.box_area <= s[1][0] <= 3.0 * self.box_area] or scored
            if scored:
                score, best = min(scored, key=lambda s: s[0])
                if score < 0.3 * ab:                    # else nothing really has the box colour
                    add("orange_box", "orange", best, colour_distance=round(score, 1))
        chroma = np.hypot(rel[..., 1], rel[..., 2])
        dark = (rel[..., 0] < -0.45 * float(self.bg_table[0])) & (chroma < 15) & changed & ~used
        blobs = _blobs(dark.astype(np.uint8) * 255, 450, 18)
        if blobs:
            add("black_box", "black", min(blobs[:3], key=lambda b: float(np.median(rel[b[2]][:, 0]))))
        for blob in _blobs((changed & ~used).astype(np.uint8) * 255, 400):
            add("object", "", blob)
        return out

    def find(self, colour, rgb):
        want = f"{colour}_box"
        return next((o for o in self.objects(rgb) if o["label"] == want), None)

    def in_zone(self, obj):
        if obj is None or self.zone is None:
            return False
        return cv2.pointPolygonTest(self.zone, tuple(float(v) for v in obj["base_px"]), True) >= -ZONE_MARGIN_PX

    def match(self, rgb):
        """Mean abs difference to the background (small = same camera at the same place)."""
        size = (80, 60)
        a = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.int16)
        b = cv2.resize(self.bg, size, interpolation=cv2.INTER_AREA).astype(np.int16)
        return float(np.abs(a - b).mean())

    # ---------------------------------------------------------------- library bootstrap only
    def find_hsv(self, colour, rgb):
        """Fixed-threshold HSV detection (largest blob), with its contour."""
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        m = (v < 65) if colour == "black" else ((h <= 9) | (h >= 172)) & (s >= 150) & (v >= 110)
        d = cv2.GaussianBlur(lab(rgb), (5, 5), 0) - self.bg_lab
        m &= np.sqrt((0.5 * d[..., 0]) ** 2 + (d[..., 1:] ** 2).sum(-1)) > 10
        blobs = _blobs((m & self.inside).astype(np.uint8) * 255, 220)
        if not blobs:
            return None
        area, contour, _ = blobs[0]
        return _describe(f"{colour}_box", colour, area, contour, contour=contour)

    def measure(self, rgb, contour):
        """Median colour of one region relative to the table: [dL, da, db]."""
        return np.median(self.normalised(rgb)[_fill(contour, rgb.shape[:2]) > 0], axis=0) - self.bg_table


def colour_of(task):
    return "black" if "black" in task.lower() else "orange"


def kind_of(task):
    t = task.lower()
    if "carton" in t or "throw" in t:
        return "carton"
    if "zone" in t:
        return "zone"
    return "grasp"


def annotate(rgb, objs, zone, lines, roi=None, marks=(), polys=()):
    """BGR picture with workspace, zone, extra polygons, detections, marks and status lines."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if roi is not None:
        cv2.drawContours(bgr, cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (120, 120, 120), 1)
    if zone is not None:
        cv2.polylines(bgr, [zone], True, (0, 255, 255), 2)
    for poly, col in polys:
        cv2.polylines(bgr, [poly], True, col, 2)
    for o in objs:
        x, y, w, h = o["bbox"]
        col = {"orange": (0, 140, 255), "black": (255, 0, 255)}.get(o.get("color"), (160, 160, 160))
        cv2.rectangle(bgr, (x, y), (x + w, y + h), col, 2)
        txt = (o["label"] if o["label"] != "object" else "") + (" L%+.0f a%+.0f b%+.0f" % tuple(o["lab"]) if "lab" in o else "")
        cv2.putText(bgr, txt, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    for px, col in marks:
        cv2.circle(bgr, tuple(int(v) for v in px), 9, col, 2)
    for i, t in enumerate(lines):
        for colour, width in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(bgr, t, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, width)
    return bgr
