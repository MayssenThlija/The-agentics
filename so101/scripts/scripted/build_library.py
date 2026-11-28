"""Build the demo library for the scripted (classic) controller from recorded LeRobot datasets.

For every episode: where the box was in the FRONT camera at frame 0 (classic colour detection),
the commanded joint trajectory, and when the gripper opened / closed on the box / released it.
Also fits pan(at grasp) = f(box pixel) so a replayed demo can be turned towards the actual box.

  python scripts/scripted/build_library.py /data/new30/so101_boxes /data/new30/so101_boxes_old
  -> /data/scripted/library.pkl  +  /data/scripted/library_sheet.jpg (check the detections!)
"""

import os
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import vision  # noqa: E402

OUT = Path("/data/scripted")
ROI_X_MAX = int(os.environ.get("ROI_X_MAX", 470))   # people sit right of this in the overhead view
K5 = np.ones((5, 5), np.uint8)


def events(a):
    """Frame indices: gripper opens, closes on the box, releases (None if absent)."""
    g = a[:, 5]
    t_open = next((t for t in range(len(g)) if g[t] > 8), None)
    if t_open is None:
        return None, None, None
    peak, t_close = 0.0, None
    for t in range(t_open, len(g)):
        peak = max(peak, g[t])
        if t > t_open + 5 and g[t] < min(8.0, 0.35 * peak):
            t_close = t
            break
    if t_close is None:
        return t_open, None, None
    t_rel = next((t for t in range(t_close + 10, len(g)) if g[t] > 10), None)
    return t_open, t_close, t_rel


def poly(cx, cy):
    x, y = (np.asarray(cx, float) - 320) / 320, (np.asarray(cy, float) - 240) / 240
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)


def _frames0(root):
    """Per episode: task, actions, first frame of every camera."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset("local/lib", root=root)
    df = ds.hf_dataset.select_columns(["episode_index", "action"]).to_pandas()
    cams = [k for k in ds.meta.features if k.startswith("observation.images.")]
    out = []
    for e in range(ds.meta.total_episodes):
        ep = ds.meta.episodes[e]
        item = ds[ep["dataset_from_index"]]
        last = ds[ep["dataset_to_index"] - 1]
        imgs = {k.rsplit(".", 1)[-1]: (item[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for k in cams}
        ends = {k.rsplit(".", 1)[-1]: (last[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for k in cams}
        a = np.stack(df[df.episode_index == e]["action"].values).astype(np.float32)
        out.append({"root": str(root), "episode": e, "task": ep["tasks"][0], "imgs": imgs, "ends": ends, "actions": a})
    return out


def main(roots, max_match=20.0):
    OUT.mkdir(parents=True, exist_ok=True)
    primary = _frames0(roots[0])
    # the fixed camera = the one whose first frames look alike across episodes
    spread = {}
    for cam in primary[0]["imgs"]:
        small = np.stack([cv2.resize(r["imgs"][cam], (80, 60), interpolation=cv2.INTER_AREA) for r in primary]).astype(np.int16)
        spread[cam] = float(np.abs(small - np.median(small, axis=0)).mean())
    cam = min(spread, key=spread.get)
    print(f">> camera spread over episodes {spread} -> fixed camera: {cam}")
    # background = last frames (box already in the carton, arm back at rest)
    bg = np.median(np.stack([r["ends"][cam] for r in primary]), axis=0).astype(np.uint8)
    scene = vision.Scene(bg)
    rows = [(r, r["imgs"][cam]) for r in primary]
    for root in roots[1:]:
        for r in _frames0(root):
            best = min(r["imgs"], key=lambda k: scene.match(r["imgs"][k]))
            if scene.match(r["imgs"][best]) <= max_match:
                rows.append((r, r["imgs"][best]))
            else:
                print(f"skip {root}#{r['episode']}: camera view differs from the current rig")
    # workspace = the white table in the background (convex hull), minus the people side
    hsv = cv2.cvtColor(bg, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 2] > 140) & (hsv[..., 1] < 70)).astype(np.uint8) * 255
    white = cv2.morphologyEx(cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), cv2.MORPH_OPEN, K5)
    n, lab, st, _ = cv2.connectedComponentsWithStats(white)
    roi = np.zeros(bg.shape[:2], np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(np.argwhere(lab == 1 + np.argmax(st[1:, 4]))[:, ::-1].astype(np.int32)), 255)
    roi = cv2.erode(roi, np.ones((9, 9), np.uint8))
    roi[:, ROI_X_MAX:] = 0
    scene = vision.Scene(bg, roi)
    lib, thumbs, refs, imgs0 = [], [], {}, []
    for r, img in rows:
        colour, kind = vision.colour_of(r["task"]), vision.kind_of(r["task"])
        det = scene.find_hsv(colour, img)            # bootstrap with fixed thresholds, once
        if det is not None:
            refs.setdefault(colour, []).append(scene.measure(img, det.pop("contour")))
            imgs0.append((img, colour, det["center_px"]))
        t_open, t_close, t_rel = events(r["actions"])
        ok = det is not None and t_close is not None
        name = f"{Path(r['root']).name}#{r['episode']}"
        thumbs.append(cv2.resize(vision.annotate(img, [det] if det else [], scene.zone,
                                                 [f"{name} {'OK' if ok else 'SKIP'}", f"{kind} {colour} close@{t_close}"],
                                                 roi=roi), (320, 240)))
        if not ok:
            print(f"skip {name} ({r['task']}): box={'ok' if det else 'not found'} grasp={t_close}")
            continue
        a = r["actions"]
        lib.append({"root": r["root"], "episode": r["episode"], "task": r["task"], "colour": colour, "kind": kind,
                    "px": det["center_px"], "bbox": det["bbox"], "actions": a,
                    "t_open": t_open, "t_close": t_close, "t_release": t_rel, "pan_grasp": float(a[t_close, 0])})
    if not lib:
        sys.exit("!! no usable episodes")
    px = np.array([d["px"] for d in lib], float)
    pan = np.array([d["pan_grasp"] for d in lib])
    X = poly(px[:, 0], px[:, 1])
    coef = np.linalg.solve(X.T @ X + 1e-3 * np.eye(6), X.T @ pan)
    loo = []
    for i in range(len(lib)):
        m = np.arange(len(lib)) != i
        c = np.linalg.solve(X[m].T @ X[m] + 1e-3 * np.eye(6), X[m].T @ pan[m])
        loo.append(X[i] @ c - pan[i])
    loo = np.abs(loo)
    # measured box colour (relative to the table) -> reference for the live Lab detection
    ref = {c: np.median(np.array(v), axis=0).round(1).tolist() for c, v in refs.items()}
    print(f">> measured box colour vs table (dL, da, db): {ref}")
    check = vision.Scene(bg, roi, ref)
    errs = []
    for img, colour, px in imgs0:
        d = check.find(colour, img)
        errs.append(np.hypot(*(np.array(d["center_px"]) - px)) if d else 999)
    errs = np.array(errs)
    print(f">> Lab detection vs bootstrap on {len(errs)} demo frames: {(errs < 15).sum()} same box, "
          f"{(errs == 999).sum()} missed, {((errs >= 15) & (errs < 999)).sum()} other blob")
    # drop region = where the box ended up in the demos (inside the carton, seen from above)
    box_area = float(np.median([0.8 * d["bbox"][2] * d["bbox"][3] for d in lib]))
    seen_end = vision.Scene(bg, roi, ref, box_area)
    ends = []
    for r, _ in rows:
        if cam in r["ends"]:
            d = seen_end.find(vision.colour_of(r["task"]), r["ends"][cam])
            if d:
                ends.append(d["center_px"])
    drop_poly = None
    if len(ends) >= 3:
        P = np.array(ends, float)
        P = P[np.hypot(*(P - np.median(P, 0)).T) < 100]           # the cluster, not stray boxes
        if len(P) >= 3:
            m = np.zeros(bg.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, cv2.convexHull(P.astype(np.int32)), 255)
            m = cv2.dilate(m, np.ones((61, 61), np.uint8))
            drop_poly = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    print(f">> drop region (box seen there at the end of {len(ends)} demos): "
          f"{cv2.boundingRect(drop_poly) if drop_poly is not None else 'none'}")
    allact = np.concatenate([d["actions"] for d in lib])
    out = {"episodes": lib, "pan_coef": coef, "lo": allact.min(0), "hi": allact.max(0),
           "cam": cam, "bg": bg, "roi": roi, "ref": ref, "drop_poly": drop_poly}
    with open(OUT / "library.pkl", "wb") as f:
        pickle.dump(out, f)
    cv2.imwrite(str(OUT / "background.jpg"), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    cols = 6
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)])
    cv2.imwrite(str(OUT / "library_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 70])
    kinds = {}
    for d in lib:
        kinds[(d["kind"], d["colour"])] = kinds.get((d["kind"], d["colour"]), 0) + 1
    print(f">> library: {len(lib)} demos {kinds}, camera '{cam}'")
    print(f">> pan(box pixel) fit: leave-one-out error median {np.median(loo):.1f} deg, 90% {np.percentile(loo, 90):.1f} deg")
    print(f">> wrote {OUT / 'library.pkl'} and {OUT / 'library_sheet.jpg'}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["/data/new30/so101_boxes", "/data/new30/so101_boxes_old"])
