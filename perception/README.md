# Perception API

The OAK-D-Lite camera and the object detector run on the **perception laptop** and publish their results as an HTTP service.
The imitation-learning / LLM side calls it from **its own computer** over the network: no camera and no depthai needed there.

```
Perception laptop (OAK)                      Your computer (arm + LeRobot)
perception_server.py   ── Wi-Fi / HTTP ──►   perception_client.py
```

## 1. Perception laptop: start the server

```powershell
cd C:\2627\perception; python perception_server.py
```

- Listens on port 8000 and opens a preview window (`b` = capture a new background, `q` = quit)
- **Do not run `detect_view.py` at the same time**: only one program can use the camera
- On the first run, the Windows firewall asks for permission. Click **Allow access**, otherwise other computers cannot connect

Current address of the perception laptop: `http://10.172.216.173:8000`. The IP changes when you switch networks; check it with `ipconfig`.

## 2. Your computer: call it

You only need to copy **the single file `perception_client.py`**. It uses only the Python standard library, so it works inside the LeRobot environment as is.

Test the connection first:

```powershell
python perception_client.py http://10.172.216.173:8000
```

Use it in code:

```python
from perception_client import Perception
p = Perception("http://10.172.216.173:8000")

p.health()                                 # camera OK? background captured? drop zone found?
p.objects()                                # all objects on the table
p.objects(zone="table")                    # objects NOT in the drop zone yet (= still to pick)
p.objects(label="orange_box")              # only orange boxes
p.in_drop(label="black_box")               # is the black box in the drop zone? -> True / False
p.wait_until_in_drop(label="orange_box", timeout=10)   # wait up to 10 s until it is in the drop zone
p.capture_background()                     # new background (table EMPTY, arm in its parking position)
p.save_image("now.jpg")                    # save the current annotated camera image
```

## 3. Object format

```json
{
  "label": "orange_box",      // orange_box | black_box | gland | object
  "color": "orange",          // orange | black | white | grey | green | ...
  "zone": "table",            // drop = inside the yellow-tape square, table = anywhere else
  "center_px": [223, 355],    // object centre in the camera image, in pixels (640x480)
  "bbox": [191, 327, 71, 59], // x, y, width, height in pixels
  "area_px": 3780,
  "height_mm": 67,            // object height (may be inaccurate / null for black objects)
  "seen": "5/5 frames"        // how many of the last 5 frames contained it (filters flicker)
}
```

- `gland` = cable gland; `object` = another small coloured part
- Results are a **vote over the last 5 frames**. Right after an object is placed or removed, wait about 0.5 s before querying

## 4. Typical use: look before and after the grasp

```python
from perception_client import Perception
p = Perception("http://10.172.216.173:8000")

todo = p.objects(zone="table", label="orange_box")
if todo:
    run_policy()   # your grasp, e.g. run the trained ACT policy (lerobot-record --policy.path=...)
    # check again once the arm is back in its parking position
    ok = p.wait_until_in_drop(label="orange_box", timeout=5)
    print("success" if ok else "failed, retry")
```

⚠️ **Only detect while the arm is in its parking position** (the position it had when the background was captured).
If the arm reaches into the image, its black servos can be detected as a `black_box`.

## 5. HTTP endpoints (usable from any language, or directly in a browser)

| Method | Path | Description |
|---|---|---|
| GET | `/health` | camera / background / drop zone status |
| GET | `/objects?label=&color=&zone=&frames=5` | object list, all parameters optional |
| GET | `/check_drop?label=&color=` | `{"in_drop": true/false, ...}` |
| GET | `/image.jpg` | current annotated camera image |
| POST | `/background` | capture a new background |

## 6. Commander: language command → perception → grasp policy → verification

`commander.py` ties everything together (PERCEIVE → PLAN → ACT → VERIFY). It trains nothing: it is plain
Python glue (standard library only) and runs in the LeRobot environment next to `perception_client.py`.

```
command> put the black box in the drop zone
PLAN: black box
   PERCEIVE: found black box at pixel [353, 374]
   ACT: attempt 1/2                 <- runs the trained ACT policy via lerobot-record
   VERIFY: FAILURE                  <- perception: not in the drop zone
   ACT: attempt 2/2                 <- automatic retry
   VERIFY: SUCCESS - black box in drop zone: 0 -> 1
```

**Setup**: edit `commander_config.json`:

| Key | Set to |
|---|---|
| `perception_url` | `http://localhost:8000` (same PC) or `http://<perception laptop IP>:8000` |
| `robot_port` | COM port of the follower arm |
| `cameras` | same camera names / indices / resolution as when the dataset was recorded |
| `policies.default.path` | folder of the trained policy, e.g. `outputs/train/act_pick/checkpoints/last/pretrained_model` |
| `policies.<label>` (optional) | a dedicated policy per object, e.g. `"black_box": {"path": "...", "task": "..."}`. Used automatically when that object is commanded |

**Run** (perception server must be running):

```powershell
python commander.py             # real robot (activate the LeRobot environment first)
python commander.py --dry-run   # no robot: you move the object by hand, perception verifies
```

**Commands**: `put the black box in the drop zone`, `orange box then black box` (runs in order),
`move everything`, `status`, `stats` (success rate per object from `trials.csv`), `background`, `quit`.

⚠️ With a single generic grasp policy the arm cannot choose between objects. If several are on the table it may pick
another one; perception will then report FAILURE for the commanded object. Record each demonstration so that the
arm **ends in the parking position**, otherwise it blocks the perception camera during verification.

## 7. Troubleshooting: cannot connect

1. Open `http://10.172.216.173:8000/health` in a browser. If it does not load, it is a network problem
2. Check that the firewall on the perception laptop was set to "Allow" (tick "Public networks" too)
3. Both computers must be on **the same Wi-Fi**. Public Wi-Fi (e.g. KA-WLAN) often blocks devices from reaching each other →
   **open a phone hotspot, connect both computers to it**, and look up the new IP with `ipconfig`
