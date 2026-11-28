"""Build the demo library of the classic controller from recorded LeRobot datasets.

  python scripts/scripted/build_library.py [/data/new30/so101_boxes [more datasets ...]]
  -> /data/scripted/library.pkl, background.jpg, library_sheet.jpg (check the detections!)

From the first dataset:
  - the fixed overhead camera (the one whose first frames look alike across episodes)
  - background = median of the LAST frames (box in the carton, arm at rest) and workspace = the table
  - per episode: box position in the first frame, joint trajectory, gripper open/close/release frames
  - the box colour relative to the table, measured (reference for the live Lab detection)
  - pan(at grasp) as a function of the box pixel, to turn a replayed demo towards the actual box
  - the drop region: where the box was seen at the end of the demos (inside the carton)
Further datasets only contribute episodes whose camera view matches the first one.
"""

import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import vision  # noqa: E402

OUT = Path("/data/scripted")
ROI_X_MAX = int(os.environ.get("ROI_X_MAX", 470))   # people sit right of this in the overhead view
MAX_VIEW_DIFF = 20.0                                 # other datasets: camera must match this well


def load_episodes(root):
    """Per episode: task, commanded actions, first and last frame of every camera."""
    from lerobot.datasets import LeRobotDataset

    ds = LeRobotDataset("local/lib", root=root)
    actions = ds.hf_dataset.select_columns(["episode_index", "action"]).to_pandas()
    cams = [k for k in ds.meta.features if k.startswith("observation.images.")]

    def frames(index):
        item = ds[index]
        return {k.rsplit(".", 1)[-1]: (item[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for k in cams}

    out = []
    for e in range(ds.meta.total_episodes):
        ep = ds.meta.episodes[e]
        out.append({"root": str(root), "episode": e, "task": ep["tasks"][0],
                    "first": frames(ep["dataset_from_index"]), "last": frames(ep["dataset_to_index"] - 1),
                    "actions": np.stack(actions[actions.episode_index == e]["action"].values).astype(np.float32)})
    return out


def fixed_camera(episodes):
    spread = {}
    for cam in episodes[0]["first"]:
        small = np.stack([cv2.resize(r["first"][cam], (80, 60), interpolation=cv2.INTER_AREA) for r in episodes]).astype(np.int16)
        spread[cam] = float(np.abs(small - np.median(small, axis=0)).mean())
    print(f">> camera spread over episodes {spread}")
    return min(spread, key=spread.get)


def workspace(bg):
    """Convex hull of the white table in the background, minus the people side."""
    hsv = cv2.cvtColor(bg, cv2.COLOR_RGB2HSV)
    white = ((hsv[..., 2] > 140) & (hsv[..., 1] < 70)).astype(np.uint8) * 255
    white = cv2.morphologyEx(cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), cv2.MORPH_OPEN, vision.K5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    table = np.argwhere(labels == 1 + np.argmax(stats[1:, 4]))[:, ::-1].astype(np.int32)
    roi = np.zeros(bg.shape[:2], np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(table), 255)
    roi = cv2.erode(roi, np.ones((9, 9), np.uint8))
    roi[:, ROI_X_MAX:] = 0
    return roi


def gripper_events(actions):
    """Frame indices: gripper opens, closes on the box, opens again to release (None if absent)."""
    g = actions[:, 5]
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
    return t_open, t_close, next((t for t in range(t_close + 10, len(g)) if g[t] > 10), None)


def fit_pan(lib):
    """Ridge fit pan(at grasp) = f(box pixel); returns coefficients and leave-one-out errors."""
    px = np.array([d["px"] for d in lib], float)
    pan = np.array([d["pan_grasp"] for d in lib])
    X = vision.pan_features(px[:, 0], px[:, 1])

    def solve(m):
        return np.linalg.solve(X[m].T @ X[m] + 1e-3 * np.eye(X.shape[1]), X[m].T @ pan[m])

    everyone = np.ones(len(lib), bool)
    loo = [abs(X[i] @ solve(np.arange(len(lib)) != i) - pan[i]) for i in range(len(lib))]
    return solve(everyone), np.array(loo)


def drop_region(points, shape):
    """Dilated hull of the cluster of end positions (outliers > 100 px from the median dropped)."""
    if len(points) < 3:
        return None
    P = np.array(points, float)
    P = P[np.hypot(*(P - np.median(P, 0)).T) < 100]
    if len(P) < 3:
        return None
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(P.astype(np.int32)), 255)
    m = cv2.dilate(m, np.ones((61, 61), np.uint8))
    return max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)


def contact_sheet(thumbs, cols=6):
    thumbs = thumbs + [np.zeros_like(thumbs[0])] * (-len(thumbs) % cols)
    return np.vstack([np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)])


def main(roots):
    OUT.mkdir(parents=True, exist_ok=True)
    primary = load_episodes(roots[0])
    cam = fixed_camera(primary)
    bg = np.median(np.stack([r["last"][cam] for r in primary]), axis=0).astype(np.uint8)
    roi = workspace(bg)
    scene = vision.Scene(bg, roi)
    views = [(r, cam) for r in primary]                   # (episode, its overhead camera key)
    for root in roots[1:]:
        for r in load_episodes(root):
            best = min(r["first"], key=lambda k: scene.match(r["first"][k]))
            if scene.match(r["first"][best]) <= MAX_VIEW_DIFF:
                views.append((r, best))
            else:
                print(f"skip {root}#{r['episode']}: camera view differs from the current rig")
    print(f">> fixed overhead camera: {cam}")

    lib, thumbs, colours, firsts = [], [], {}, []
    for r, key in views:
        img = r["first"][key]
        colour, kind = vision.colour_of(r["task"]), vision.kind_of(r["task"])
        det = scene.find_hsv(colour, img)                 # bootstrap with fixed thresholds, once
        if det is not None:
            colours.setdefault(colour, []).append(scene.measure(img, det.pop("contour")))
            firsts.append((img, colour, det["center_px"]))
        t_open, t_close, t_release = gripper_events(r["actions"])
        ok = det is not None and t_close is not None
        name = f"{Path(r['root']).name}#{r['episode']}"
        thumbs.append(cv2.resize(vision.annotate(img, [det] if det else [], scene.zone, roi=roi, lines=[
            f"{name} {'OK' if ok else 'SKIP'}", f"{kind} {colour} close@{t_close}"]), (320, 240)))
        if not ok:
            print(f"skip {name} ({r['task']}): box={'ok' if det else 'not found'} grasp={t_close}")
            continue
        lib.append({"root": r["root"], "episode": r["episode"], "task": r["task"], "colour": colour, "kind": kind,
                    "px": det["center_px"], "bbox": det["bbox"], "actions": r["actions"],
                    "t_open": t_open, "t_close": t_close, "t_release": t_release,
                    "pan_grasp": float(r["actions"][t_close, 0])})
    if not lib:
        sys.exit("!! no usable episodes")

    coef, loo = fit_pan(lib)
    ref = {c: np.median(np.array(v), axis=0).round(1).tolist() for c, v in colours.items()}
    print(f">> measured box colour vs table (dL, da, db): {ref}")
    box_area = float(np.median([0.8 * d["bbox"][2] * d["bbox"][3] for d in lib]))
    live = vision.Scene(bg, roi, ref, box_area)           # exactly what the server will use
    errs = []
    for img, colour, px in firsts:
        d = live.find(colour, img)
        errs.append(np.hypot(*(np.array(d["center_px"]) - px)) if d else np.inf)
    errs = np.array(errs)
    print(f">> Lab detection vs bootstrap on {len(errs)} demo frames: {(errs < 15).sum()} same box, "
          f"{np.isinf(errs).sum()} missed, {((errs >= 15) & np.isfinite(errs)).sum()} other blob")
    ends = [d["center_px"] for r, key in views if (d := live.find(vision.colour_of(r["task"]), r["last"][key]))]
    drop = drop_region(ends, bg.shape[:2])
    print(f">> drop region (box seen there at the end of {len(ends)} demos): "
          f"{cv2.boundingRect(drop) if drop is not None else 'none'}")

    allact = np.concatenate([d["actions"] for d in lib])
    with open(OUT / "library.pkl", "wb") as f:
        pickle.dump({"episodes": lib, "pan_coef": coef, "lo": allact.min(0), "hi": allact.max(0),
                     "cam": cam, "bg": bg, "roi": roi, "ref": ref, "drop_poly": drop}, f)
    cv2.imwrite(str(OUT / "background.jpg"), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT / "library_sheet.jpg"), contact_sheet(thumbs), [cv2.IMWRITE_JPEG_QUALITY, 70])
    print(f">> library: {len(lib)} demos {dict(Counter((d['kind'], d['colour']) for d in lib))}, camera '{cam}'")
    print(f">> pan(box pixel) fit: leave-one-out error median {np.median(loo):.1f} deg, 90% {np.percentile(loo, 90):.1f} deg")
    print(f">> wrote {OUT / 'library.pkl'} and {OUT / 'library_sheet.jpg'}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["/data/new30/so101_boxes"])
