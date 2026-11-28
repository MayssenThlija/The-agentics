"""Object detection on the fixed OVERHEAD camera of the SO-101 rig, by MEASURED colour (Lab).

No "is this pixel orange?" thresholds at runtime:
  1. Segment: pixels that differ from the empty scene (background = recorded demos, box gone).
     Before comparing, the live frame is normalised to the background through the TABLE colour
     measured in this very frame (lightness gain + a/b offset), so exposure / white-balance
     drift does not count as change.
  2. Measure: every blob's median colour in Lab, RELATIVE to the live table colour:
     dL (lighter/darker than the table), da/db (colour direction, independent of lightness).
  3. Compare objects with each other: the orange box is the blob whose measured colour is closest
     to the box colour measured in the demos (ref); the black box is the darkest neutral blob.
Lab separates lightness from colour, so a shadow or an exposure change mostly moves L, not a/b.

Team repo (MayssenThlija/The-agentics) parts kept: background subtraction + thin-blob (cable)
rejection from perception/detector.py, yellow-zone hull + base-in-zone check from vision/zone_detector.py.
The old HSV thresholds remain only as find_hsv(), used once to bootstrap the library.
"""

import cv2
import numpy as np

BORDER_MARGIN_PX = 12
K3, K5, K7 = (np.ones((k, k), np.uint8) for k in (3, 5, 7))


def lab(rgb):
    """float32 Lab: L 0..100, a/b roughly -128..127."""
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def _thin(c, shape, min_width):
    blob = np.zeros(shape, np.uint8)
    cv2.drawContours(blob, [c], -1, 255, -1)
    return 2 * cv2.distanceTransform(blob, cv2.DIST_L2, 5).max() < min_width, blob > 0


def _box(c):
    x, y, w, h = cv2.boundingRect(c)
    return [int(x + w / 2), int(y + h / 2)], [int(x), int(y), int(w), int(h)]


def find_zone(rgb, roi=None):
    """Convex hull of the yellow tape (team zone_detector.find_zone), measured on the background."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m = cv2.inRange(hsv, (18, 90, 110), (35, 255, 255))
    if roi is not None:
        m &= roi
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K5)
    cs = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 150]
    if not cs:
        return None
    hull = cv2.convexHull(np.vstack(cs))
    return hull if cv2.contourArea(hull) >= 1500 else None


class Scene:
    def __init__(self, bg=None, roi=None, ref=None, box_area=None):
        self.bg, self.roi = bg, roi
        self.ref = {k: np.asarray(v, np.float32) for k, v in (ref or {}).items()}   # colour -> [dL, da, db]
        self.zone = find_zone(bg) if bg is not None else None
        self.last_table = None
        self.box_area = box_area                       # typical box blob area in px (from the demos)
        if bg is not None:
            self.bg_lab = cv2.GaussianBlur(lab(bg), (5, 5), 0)
            self.bg_table = self._table(self.bg_lab)

    def _table(self, L):
        """Live table colour: median Lab of the bright, nearly neutral workspace pixels."""
        m = (self.roi > 0) if self.roi is not None else np.ones(L.shape[:2], bool)
        px = L[m]
        bright = px[px[:, 0] >= np.percentile(px[:, 0], 40)]
        return np.median(bright, axis=0)

    # ---------------------------------------------------------------- measured detection
    def _normalised(self, rgb):
        """Live Lab frame mapped onto the background's table colour (exposure gain + white-balance offset)."""
        L = cv2.GaussianBlur(lab(rgb), (5, 5), 0)
        t = self._table(L)
        self.last_table = t
        r = self.bg_table[0] / max(t[0], 1.0)          # exposure: Lab scales L AND a/b together
        L[..., 0] *= r
        L[..., 1:] = (L[..., 1:] - t[1:]) * r + self.bg_table[1:]   # white balance: remove the table's tint
        return L

    def _blobs(self, m, min_area, min_width=12):
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K7, iterations=2)
        out = []
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a = cv2.contourArea(c)
            if min_area <= a <= 30000:
                thin, mask = _thin(c, m.shape, min_width)
                if not thin:                          # thin = cable
                    out.append((a, c, mask))
        return sorted(out, key=lambda t: -t[0])

    def objects(self, rgb, min_area=150):
        """Everything that differs from the empty scene, each with its colour measured relative to the
        live table colour; orange / black box found by comparing pixel colours with the measured box
        colour and with the table, not with fixed thresholds."""
        if self.bg is None:
            return []
        n = self._normalised(rgb)
        rel = n - self.bg_table                        # per pixel: [dL, da, db] vs the table
        d = n - self.bg_lab
        de = np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)   # lightness down-weighted (shadows)
        inside = (self.roi > 0) if self.roi is not None else np.ones(de.shape, bool)
        changed = (de > max(10.0, 4.0 * float(np.median(de[inside])))) & inside
        used = np.zeros(de.shape, bool)
        out = []

        def add(label, colour, a, c, mask, **extra):
            centre, bbox = _box(c)
            v = np.median(rel[mask], axis=0)
            out.append({"label": label, "color": colour, "center_px": centre, "base_px": centre, "bbox": bbox,
                        "area_px": int(a), "lab": [round(float(x), 1) for x in v],
                        "chroma": round(float(np.hypot(v[1], v[2])), 1), **extra})
            used[mask] = True

        ref = self.ref.get("orange")
        if ref is not None:   # pixels whose colour is closer to the measured box colour than to the table
            ab = float(np.hypot(ref[1], ref[2]))
            dist = np.sqrt((rel[..., 1] - ref[1]) ** 2 + (rel[..., 2] - ref[2]) ** 2 + (0.3 * (rel[..., 0] - ref[0])) ** 2)
            b = self._blobs(((dist < 0.5 * ab) & changed).astype(np.uint8) * 255, min_area, 10)
            # compare the candidates with each other: the one whose MEASURED colour is closest to the box
            # (not the biggest - an orange-yellow chips bag is bigger), with a box-like size
            scored = [(float(np.median(dist[t[2]])), t) for t in b]
            if self.box_area:
                scored = [s for s in scored if 0.3 * self.box_area <= s[1][0] <= 3.0 * self.box_area] or scored
            if scored:
                score, best = min(scored, key=lambda s: s[0])
                if score < 0.3 * ab:                   # else nothing on the table really is the box colour
                    add("orange_box", "orange", *best, colour_distance=round(score, 1))
        # dark + neutral relative to the table (black box); the darkest compact blob wins
        chroma = np.hypot(rel[..., 1], rel[..., 2])
        dark = (rel[..., 0] < -0.45 * float(self.bg_table[0])) & (chroma < 15) & changed & ~used
        b = self._blobs(dark.astype(np.uint8) * 255, 450, 18)
        if b:
            add("black_box", "black", *min(b[:3], key=lambda t: float(np.median(rel[t[2]][:, 0]))))
        for a, c, mask in self._blobs((changed & ~used).astype(np.uint8) * 255, 400):
            add("object", "", a, c, mask)
        return out

    def find(self, colour, rgb):
        want = "black_box" if colour == "black" else "orange_box"
        return next((o for o in self.objects(rgb) if o["label"] == want), None)

    # ---------------------------------------------------------------- bootstrap only (fixed HSV)
    def find_hsv(self, colour, rgb):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        if colour == "black":
            m = (v < 65)
        else:
            m = ((h <= 9) | (h >= 172)) & (s >= 150) & (v >= 110)
        if self.bg is not None:
            m &= np.sqrt((0.5 * (cv2.GaussianBlur(lab(rgb), (5, 5), 0) - self.bg_lab)[..., 0]) ** 2
                         + ((cv2.GaussianBlur(lab(rgb), (5, 5), 0) - self.bg_lab)[..., 1:] ** 2).sum(-1)) > 10
        m = m.astype(np.uint8) * 255
        if self.roi is not None:
            m &= self.roi
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K7, iterations=2)
        best = None
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a = cv2.contourArea(c)
            if a >= 220 and not _thin(c, m.shape, 12)[0] and (best is None or a > best[0]):
                best = (a, c)
        if best is None:
            return None
        centre, bbox = _box(best[1])
        return {"label": f"{colour}_box", "color": colour, "center_px": centre, "base_px": centre,
                "bbox": bbox, "area_px": int(best[0]), "contour": best[1]}

    def measure(self, rgb, contour):
        """Colour of one region relative to the live table colour: [dL, da, db]."""
        L = cv2.GaussianBlur(lab(rgb), (5, 5), 0)
        t = self._table(L)
        mask = np.zeros(rgb.shape[:2], np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        n = L[mask > 0].copy()
        r = self.bg_table[0] / max(t[0], 1.0)
        n[:, 0] *= r
        n[:, 1:] = (n[:, 1:] - t[1:]) * r + self.bg_table[1:]
        return np.median(n, axis=0) - self.bg_table

    # ---------------------------------------------------------------- helpers
    def in_zone(self, obj):
        if obj is None or self.zone is None:
            return False
        return cv2.pointPolygonTest(self.zone, tuple(float(v) for v in obj["base_px"]), True) >= -BORDER_MARGIN_PX

    def match(self, rgb):
        """Mean abs difference to the background (small = same camera, same place)."""
        if self.bg is None:
            return 0.0
        a = cv2.resize(rgb, (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16)
        b = cv2.resize(self.bg, (80, 60), interpolation=cv2.INTER_AREA).astype(np.int16)
        return float(np.abs(a - b).mean())


def colour_of(task):
    return "black" if "black" in task.lower() else "orange"


def kind_of(task):
    t = task.lower()
    if "carton" in t or "throw" in t:
        return "carton"
    if "zone" in t:
        return "zone"
    return "grasp"


def annotate(rgb, objs, zone, lines, roi=None, marks=()):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if roi is not None:
        for c in cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            cv2.drawContours(bgr, [c], -1, (120, 120, 120), 1)
    if zone is not None:
        cv2.polylines(bgr, [zone], True, (0, 255, 255), 2)
    for o in objs:
        x, y, w, h = o["bbox"]
        col = {"orange": (0, 140, 255), "black": (255, 0, 255)}.get(o.get("color"), (160, 160, 160))
        cv2.rectangle(bgr, (x, y), (x + w, y + h), col, 2)
        txt = o["label"] if o["label"] != "object" else ""
        if "lab" in o:
            txt += " L%+.0f a%+.0f b%+.0f" % tuple(o["lab"])
        cv2.putText(bgr, txt, (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    for (px, col) in marks:
        cv2.circle(bgr, tuple(int(v) for v in px), 9, col, 2)
    for i, t in enumerate(lines):
        cv2.putText(bgr, t, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(bgr, t, (8, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return bgr
