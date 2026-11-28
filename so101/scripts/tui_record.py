"""SO-101 recorder with a terminal UI: teleop runs ALL the time, you start/stop each episode.

Takes the same flags as lerobot-record (the so101-rec entrypoint passes them) and writes the
same standard LeRobot dataset, using LeRobot's own record_loop for every frame.

Keys:   SPACE      start an episode / save it
        BACKSPACE  discard the running episode
        1 / 2      task (TASKS env, default "grasp the orange box|grasp the black box"); t = next
        q          quit (a running episode is saved first)
Env:    TASKS="task one|task two|..."   MAX_EPISODE_S=300 (episode auto-saves after this)
"""

import logging
import os

os.environ.setdefault("SVT_LOG", "1")  # AV1 encoder: errors only, keeps the UI clean

import select
import sys
import termios
import threading
import time
import tty

import numpy as np

from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
from lerobot.configs import parser
from lerobot.datasets import (
    LeRobotDataset,
    VideoEncodingManager,
    aggregate_pipeline_dataset_features,
    create_initial_features,
)
from lerobot.processor import make_default_processors
from lerobot.robots import make_robot_from_config
from lerobot.scripts.lerobot_record import RecordConfig, record_loop
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.utils.feature_utils import combine_feature_dicts
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging
from lerobot.utils.visualization_utils import init_visualization, shutdown_visualization

VIEW_HZ = float(os.environ.get("VIEW_HZ", "10"))  # live-view update rate (recording stays at full fps)
PHASES = [p.strip() for p in os.environ.get("PHASES", "grab|move|release").split("|") if p.strip()]
TASKS_FILE = os.path.join(os.environ.get("HF_LEROBOT_HOME", "."), "so101_tasks.json")


def _load_tasks() -> list[str]:
    try:
        import json

        with open(TASKS_FILE) as f:
            tasks = [t for t in json.load(f) if isinstance(t, str) and t.strip()]
            if tasks:
                return tasks
    except (OSError, ValueError):
        pass
    return [t.strip() for t in os.environ.get("TASKS", "grasp the orange box|grasp the black box").split("|") if t.strip()]


def save_tasks() -> None:
    import json

    try:
        with open(TASKS_FILE, "w") as f:
            json.dump(TASKS, f, indent=1)
    except OSError:
        pass


TASKS = _load_tasks()
MAX_EPISODE_S = float(os.environ.get("MAX_EPISODE_S", "300"))

GREEN, RED, YELLOW, DIM, BOLD, RESET = "\033[32m", "\033[31m", "\033[33m", "\033[2m", "\033[1m", "\033[0m"


def _deleted_file(root) -> str:
    return os.path.join(str(root), "so101_deleted.json")


def load_deleted(root) -> set[int]:
    try:
        import json

        with open(_deleted_file(root)) as f:
            return {int(i) for i in json.load(f)}
    except (OSError, ValueError):
        return set()


def save_deleted(root, marks: set[int]) -> None:
    import json

    try:
        with open(_deleted_file(root), "w") as f:
            json.dump(sorted(marks), f)
    except OSError:
        pass


def apply_deletions(root, repo_id: str) -> None:
    """Really remove the episodes marked in the web page (dataset must not be open for writing)."""
    import shutil
    from pathlib import Path

    root = Path(root)
    marks = load_deleted(root)
    if not marks or not (root / "meta" / "info.json").exists():
        return
    from lerobot.datasets.dataset_tools import delete_episodes

    print(f"deleting episodes {sorted(marks)} ...", flush=True)
    src = LeRobotDataset(repo_id, root=root)
    marks = {i for i in marks if i < src.num_episodes}
    tmp = root.with_name(root.name + ".deleting")
    shutil.rmtree(tmp, ignore_errors=True)
    if marks:
        delete_episodes(src, episode_indices=sorted(marks), output_dir=tmp, repo_id=repo_id)
        backup = root.with_name(root.name + ".before-delete")
        shutil.rmtree(backup, ignore_errors=True)
        root.rename(backup)          # one backup of the state before the last deletion
        tmp.rename(root)
        shutil.rmtree(backup, ignore_errors=True)
    if (root / "so101_deleted.json").exists():
        (root / "so101_deleted.json").unlink()
    print(f"deleted {len(marks)} episode(s)", flush=True)


def _swap_file(root) -> str:
    return os.path.join(str(root), "so101_swap.json")


def load_swap(root) -> set[int]:
    try:
        import json

        with open(_swap_file(root)) as f:
            return {int(i) for i in json.load(f)}
    except (OSError, ValueError, TypeError):
        return set()


def save_swap(root, marks: set[int]) -> None:
    import json

    try:
        if marks:
            with open(_swap_file(root), "w") as f:
                json.dump(sorted(marks), f)
        elif os.path.exists(_swap_file(root)):
            os.remove(_swap_file(root))
    except OSError:
        pass


def apply_swaps(root, marks: set[int]) -> None:
    """Swap the two cameras for the given episodes: only the episode->video-segment pointers and
    per-episode stats in meta/episodes are exchanged, no video is re-encoded."""
    import json
    import shutil
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    if not marks or not (root / "meta" / "info.json").exists():
        save_swap(root, set())
        return
    info = json.load(open(root / "meta" / "info.json"))
    cams = [k for k, v in info["features"].items() if k.startswith("observation.images.") and v.get("dtype") == "video"]
    if len(cams) != 2:
        print(f"swap needs exactly 2 cameras, found {cams}")
        save_swap(root, set())
        return
    a, b = cams
    backup = root / "meta.before-swap"
    shutil.rmtree(backup, ignore_errors=True)
    shutil.copytree(root / "meta", backup)
    done = 0
    for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        t = pq.read_table(f)
        df = t.to_pandas()
        rows = df["episode_index"].isin(list(marks))
        if not rows.any():
            continue
        for col in [c for c in df.columns if f"/{a}/" in c]:
            other = col.replace(f"/{a}/", f"/{b}/")
            if other in df.columns:
                va, vb = df.loc[rows, col].copy(), df.loc[rows, other].copy()
                df.loc[rows, col], df.loc[rows, other] = vb.values, va.values
        pq.write_table(pa.Table.from_pandas(df, schema=t.schema, preserve_index=False), f)
        done += int(rows.sum())
    save_swap(root, set())
    print(f"swapped {a.split('.')[-1]} <-> {b.split('.')[-1]} in {done} episode(s)", flush=True)


def apply_pending(root, repo_id: str) -> None:
    """Deletions first (they renumber episodes), then the per-episode camera swaps."""
    swaps, deleted = load_swap(root), load_deleted(root)
    apply_deletions(root, repo_id)
    swaps = {i - sum(1 for d in deleted if d < i) for i in swaps if i not in deleted}
    apply_swaps(root, swaps)


class UI:
    """Key reader + status line. All state the main loop and the keys share lives here."""

    def __init__(self, events: dict, task: str):
        self.events = events
        self.task_i = TASKS.index(task) if task in TASKS else 0
        if task and task not in TASKS:
            TASKS.insert(0, task)
        self.recording = False
        self.saving = False
        self.pending = None  # start | save | discard | quit
        self.ep_start = 0.0
        self.saved = self.discarded = 0
        self.ticks = 0
        self.glitches = 0
        self.phase = 0  # index into PHASES, stored on every recorded frame
        self.hz = 0.0
        self.counts: dict[str, int] = {}  # episodes per task (whole dataset)
        self.episodes: list[dict] = []     # {"i", "task", "s"} of saved episodes
        self.deleted: set[int] = set()     # marked in the web page, removed on quit
        self.swaps: set[int] = set()       # episodes whose two camera videos get swapped on quit
        self.cams: list[str] = []
        self.root = None
        self.msg = ""
        self.running = True
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        threading.Thread(target=self._keys, daemon=True).start()
        threading.Thread(target=self._status, daemon=True).start()

    @property
    def task(self) -> str:
        return TASKS[self.task_i]

    def _request(self, what: str) -> None:
        self.pending = what
        self.events["exit_early"] = True  # breaks the running record_loop

    # actions shared by the keyboard and the web page
    def toggle(self) -> None:  # SPACE / web "Start"/"Save" - saving runs in the background
        self._request("save" if self.recording else "start")

    def set_phase(self, i: int) -> None:
        if 0 <= i < len(PHASES):
            self.phase = i

    def next_phase(self) -> None:  # p: next phase; at the last phase p saves the episode
        if not self.recording:
            return
        if self.phase >= len(PHASES) - 1:
            self._request("save")
        else:
            self.phase += 1

    def discard(self) -> None:
        if self.recording:
            self._request("discard")

    def quit(self) -> None:
        self._request("quit")

    def add_task(self, text: str) -> None:
        text = " ".join(text.split())[:200]
        if not text:
            return
        if text not in TASKS:
            TASKS.append(text)
            save_tasks()
        self._set_task(TASKS.index(text))

    def remove_task(self, i: int) -> None:
        if not 0 <= i < len(TASKS) or len(TASKS) == 1:
            return
        current = self.task
        removed = TASKS.pop(i)
        save_tasks()
        self.task_i = TASKS.index(current) if current in TASKS else 0
        self.msg = f"removed target \"{removed}\" from the list (its episodes stay in the dataset)"

    def toggle_swap(self, i: int) -> None:
        self.swaps.symmetric_difference_update({i})
        save_swap(self.root, self.swaps)
        self.msg = (f"episode {i}: cameras get swapped when you quit (q)" if i in self.swaps else f"episode {i}: swap cancelled")

    def toggle_delete(self, i: int) -> None:
        self.deleted.symmetric_difference_update({i})
        save_deleted(self.root, self.deleted)
        self.msg = (f"episode {i} will be deleted when you quit (q)" if i in self.deleted else f"episode {i} kept")

    def add_episode(self, index: int, task: str, seconds: float) -> None:
        self.counts[task] = self.counts.get(task, 0) + 1
        self.episodes.append({"i": index, "task": task, "s": round(seconds, 1)})

    def status(self) -> dict:
        return {"recording": self.recording, "saving": self.saving, "task": self.task, "task_i": self.task_i,
                "tasks": TASKS, "saved": self.saved, "discarded": self.discarded, "hz": round(self.hz, 1),
                "glitches": self.glitches, "msg": self.msg, "phase": self.phase, "phases": PHASES,
                "targets": [{"text": t, "count": self.counts.get(t, 0) - sum(
                    1 for e in self.episodes if e["task"] == t and e["i"] in self.deleted)} for t in TASKS],
                "episodes": [{**e, "deleted": e["i"] in self.deleted, "swapped": e["i"] in self.swaps}
                             for e in self.episodes[-25:][::-1]],
                "total": len(self.episodes) - len(self.deleted), "cams": self.cams,
                "elapsed": round(time.time() - self.ep_start, 1) if self.recording else 0}

    def _keys(self) -> None:
        while self.running:
            if not select.select([self.fd], [], [], 0.1)[0]:
                continue
            data = os.read(self.fd, 16)
            if data.startswith(b"\x1b"):  # arrow keys etc.: ignore
                continue
            for ch in data.decode(errors="ignore"):
                if ch == " ":
                    self.toggle()
                elif ch in "\x7f\x08":
                    self.discard()
                elif ch in "123456789" and int(ch) <= len(TASKS):
                    self._set_task(int(ch) - 1)
                elif ch == "t":
                    self._set_task((self.task_i + 1) % len(TASKS))
                elif ch == "p":
                    self.next_phase()
                elif ch == "q":
                    self.quit()

    def serve_control(self, port: int) -> None:
        """Tiny HTTP API for the browser page (cam_preview.py proxies /control/* to it)."""
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        ui = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                from urllib.parse import parse_qs, urlparse

                url = urlparse(self.path)
                path, query = url.path.strip("/"), parse_qs(url.query)
                if path == "task/add":
                    ui.add_task(query.get("text", [""])[0])
                elif path.startswith("task/remove/") and path[12:].isdigit():
                    ui.remove_task(int(path[12:]))
                elif path.startswith("episode/swap/") and path[13:].isdigit():
                    ui.toggle_swap(int(path[13:]))
                elif path.startswith("episode/delete/") and path[15:].isdigit():
                    ui.toggle_delete(int(path[15:]))
                elif path == "phase/next":
                    ui.next_phase()
                elif path.startswith("phase/") and path[6:].isdigit():
                    ui.set_phase(int(path[6:]))
                elif path == "toggle":
                    ui.toggle()
                elif path == "discard":
                    ui.discard()
                elif path == "quit":
                    ui.quit()
                elif path.startswith("task/") and path[5:].isdigit() and int(path[5:]) < len(TASKS):
                    ui._set_task(int(path[5:]))
                elif path != "status":
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(ui.status()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def _set_task(self, i: int) -> None:
        if 0 <= i < len(TASKS):
            self.task_i = i
            self.msg = f"task: {self.task}" + (" (from the next episode on)" if self.recording else "")

    def _status(self) -> None:
        last_ticks, last_t = 0, time.time()
        hz = 0.0
        while self.running:
            time.sleep(0.25)
            now = time.time()
            if now - last_t >= 1:
                hz, last_ticks, last_t = (self.ticks - last_ticks) / (now - last_t), self.ticks, now
                self.hz = hz
            if self.recording:
                state = f"{RED}{BOLD}● REC {now - self.ep_start:5.1f}s{RESET}"
                keys = "[p] next phase (last: save)  [space] save  [⌫] discard  [q] save+quit"
            else:
                state = f"{GREEN}○ teleop{RESET}"
                keys = "[space] start  [1-{}] task  [q] quit".format(len(TASKS))
            saving = f" {YELLOW}(saving in background…){RESET}" if self.saving else ""
            glitch = f" | {YELLOW}{self.glitches} bus glitches{RESET}" if self.glitches else ""
            ph = f" | phase {BOLD}{PHASES[self.phase]}{RESET}" if self.recording else ""
            line = (f"{state}{ph} | {BOLD}{self.task}{RESET} | saved {self.saved}{saving}, discarded "
                    f"{self.discarded} | {hz:4.1f} Hz{glitch} | {DIM}{keys}{RESET}")
            if self.msg:
                line += f" | {YELLOW}{self.msg}{RESET}"
            sys.stdout.write("\r\033[2K" + line)
            sys.stdout.flush()

    def note(self, text: str) -> None:  # a line that stays in the scrollback
        sys.stdout.write("\r\033[2K" + text + "\n")
        sys.stdout.flush()

    def close(self) -> None:
        self.running = False
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        sys.stdout.write("\n")


@parser.wrap()
def tui_record(cfg: RecordConfig) -> None:
    init_logging()
    logging.getLogger().setLevel(logging.WARNING)  # keep the status line readable
    logging.getLogger("lerobot.utils.cycle_timer").setLevel(logging.ERROR)  # rate is in the status line
    import lerobot.scripts.lerobot_record as lr

    log_view, last_view = lr.log_visualization_data, [0.0]

    def throttled_view(*a, **k):  # the live view doesn't need 30 fps - saves CPU for the loop
        now = time.monotonic()
        if now - last_view[0] >= 1 / VIEW_HZ:
            last_view[0] = now
            log_view(*a, **k)

    lr.log_visualization_data = throttled_view
    try:
        import av

        av.logging.set_level(av.logging.ERROR)  # no "[mp4 @ ...]" chatter from ffmpeg
    except Exception:  # noqa: BLE001
        pass
    if cfg.display_data:
        init_visualization(cfg.display_mode, session_name="recording", ip=cfg.display_ip, port=cfg.display_port)
    from lerobot.motors.motors_bus import SerialMotorsBus

    SerialMotorsBus.default_timeout = int(os.environ.get("MOTOR_TIMEOUT_MS", "100"))  # busy Mac: more slack
    robot = make_robot_from_config(cfg.robot)
    teleop = make_teleoperator_from_config(cfg.teleop)
    tele_p, act_p, obs_p = make_default_processors()
    features = combine_feature_dicts(
        aggregate_pipeline_dataset_features(pipeline=tele_p, initial_features=create_initial_features(
            action=robot.action_features), use_videos=cfg.dataset.video),
        aggregate_pipeline_dataset_features(pipeline=obs_p, initial_features=create_initial_features(
            observation=robot.observation_features), use_videos=cfg.dataset.video),
    )
    features["phase"] = {"dtype": "int64", "shape": (1,), "names": None, "info": {"labels": PHASES}}
    n_cams = len(getattr(robot, "cameras", {}) or {})
    d = cfg.dataset
    if cfg.resume and (load_deleted(d.root) or load_swap(d.root)):  # left over from a session without q
        apply_pending(d.root, d.repo_id)
    if cfg.resume:
        dataset = LeRobotDataset.resume(
            d.repo_id, root=d.root, batch_encoding_size=d.video_encoding_batch_size, rgb_encoder=d.rgb_encoder,
            depth_encoder=d.depth_encoder, encoder_threads=d.encoder_threads,
            streaming_encoding=d.streaming_encoding, encoder_queue_maxsize=d.encoder_queue_maxsize,
            image_writer_processes=d.num_image_writer_processes if n_cams else 0,
            image_writer_threads=d.num_image_writer_threads_per_camera * n_cams if n_cams else 0)
        sanity_check_dataset_robot_compatibility(dataset, robot, d.fps, features)
    else:
        dataset = LeRobotDataset.create(
            d.repo_id, d.fps, root=d.root, robot_type=robot.robot_type, features=features, use_videos=d.video,
            image_writer_processes=d.num_image_writer_processes,
            image_writer_threads=d.num_image_writer_threads_per_camera * n_cams,
            batch_encoding_size=d.video_encoding_batch_size, rgb_encoder=d.rgb_encoder,
            depth_encoder=d.depth_encoder, encoder_threads=d.encoder_threads,
            streaming_encoding=d.streaming_encoding, encoder_queue_maxsize=d.encoder_queue_maxsize)

    teleop.connect()
    robot.connect()
    events = {"exit_early": False, "rerecord_episode": False, "stop_recording": False}
    ui = UI(events, d.single_task)
    try:  # targets + episodes already in the dataset
        for e in dataset.meta.episodes or []:
            task = (e.get("tasks") or ["?"])[0]
            ui.add_episode(int(e["episode_index"]), task, e["length"] / d.fps)
            if task not in TASKS:
                TASKS.append(task)
    except Exception:  # noqa: BLE001 - only cosmetics
        pass
    save_tasks()
    ui.serve_control(int(os.environ.get("CONTROL_PORT", "9091")))
    send = robot.send_action

    def counted_send(action):  # loop-rate meter for the status line
        ui.ticks += 1
        return send(action)

    robot.send_action = counted_send

    def tolerant(fn):  # a garbled servo reply must not end the session: retry, else reuse last reading
        last = [None]

        def wrapped(*a, **k):
            err = None
            for _ in range(5):
                try:
                    last[0] = fn(*a, **k)
                    return last[0]
                except ConnectionError as e:
                    err = e
                    ui.glitches += 1
            if last[0] is not None:
                return last[0]
            raise err

        return wrapped

    add_frame = dataset.add_frame

    def add_frame_with_phase(frame):  # phase label on every recorded frame
        frame["phase"] = np.array([ui.phase], dtype=np.int64)
        return add_frame(frame)

    dataset.add_frame = add_frame_with_phase
    robot.get_observation = tolerant(robot.get_observation)
    teleop.get_action = tolerant(teleop.get_action)
    loop_args = dict(robot=robot, events=events, fps=d.fps, teleop_action_processor=tele_p,
                     robot_action_processor=act_p, robot_observation_processor=obs_p, teleop=teleop,
                     display_data=cfg.display_data, display_mode=cfg.display_mode,
                     display_compressed_images=cfg.display_data and cfg.display_ip is not None)
    # Saving (video encoding) runs in ONE background thread, in order, while you keep recording:
    # the finished episode buffer is handed over and recording continues in a fresh buffer that
    # already carries the next episode number (LeRobot requires episodes to be saved in order).
    import queue

    writer = dataset.writer
    next_index = dataset.num_episodes
    save_q: queue.Queue = queue.Queue()

    def saver_loop() -> None:
        while True:
            item = save_q.get()
            if item is None:
                return
            buf, index, task, seconds = item
            try:
                dataset.save_episode(episode_data=buf)
                ui.saved += 1
                ui.add_episode(index, task, seconds)
                ui.note(f"{GREEN}saved{RESET} episode {index}  \"{task}\"  {seconds:.1f}s")
            except Exception as e:  # noqa: BLE001
                ui.note(f"{RED}saving episode {index} failed: {e!r}{RESET}")
            finally:
                ui.saving = not save_q.empty()

    saver = threading.Thread(target=saver_loop, daemon=True)
    saver.start()

    stream_saver = None

    def fresh_buffer(index: int) -> None:
        writer.episode_buffer = writer._create_episode_buffer(episode_index=index)

    ui.note(f"{BOLD}dataset{RESET} {d.root}  ({dataset.num_episodes} episodes so far)   "
            f"{BOLD}cameras{RESET} {', '.join(getattr(robot, 'cameras', {}) or {}) or 'none'}")
    ui.note(f"teleop is running.  {BOLD}SPACE{RESET} start/save   {BOLD}BACKSPACE{RESET} discard   "
            f"{BOLD}1-{len(TASKS)}{RESET} task   {BOLD}q{RESET} quit")
    try:
        with VideoEncodingManager(dataset):
            while True:
                ui.pending = None
                record_loop(**loop_args, dataset=None, control_time_s=10**9, single_task=ui.task)  # teleop only
                if ui.pending == "quit":
                    break
                if ui.pending != "start":
                    continue
                while stream_saver is not None and stream_saver.is_alive():  # last save still closing:
                    ui.msg = "starting as soon as the last save is done"     # keep teleop running meanwhile
                    record_loop(**loop_args, dataset=None, control_time_s=0.1, single_task=ui.task)
                if ui.pending == "quit":
                    break
                task = ui.task
                fresh_buffer(next_index)
                ui.pending, ui.msg, ui.phase = None, "", 0
                ui.recording, ui.ep_start = True, time.time()
                record_loop(**loop_args, dataset=dataset, control_time_s=MAX_EPISODE_S, single_task=task)
                ui.recording = False
                seconds = time.time() - ui.ep_start
                what = ui.pending or "save"  # reaching MAX_EPISODE_S saves too
                if what == "discard" or writer.episode_buffer["size"] == 0:
                    dataset.clear_episode_buffer()  # deletes this episode's temp frames only
                    fresh_buffer(next_index)
                    ui.discarded += 1
                    ui.note(f"{YELLOW}discarded{RESET} episode ({seconds:.1f}s)")
                elif d.streaming_encoding:  # finish the video + write data in the background: no freeze
                    def bg_save(index=next_index, task=task, seconds=seconds) -> None:
                        try:
                            dataset.save_episode()
                            ui.saved += 1
                            ui.add_episode(index, task, seconds)
                            ui.note(f"{GREEN}saved{RESET} episode {index}  \"{task}\"  {seconds:.1f}s")
                        except Exception as e:  # noqa: BLE001
                            ui.note(f"{RED}saving episode {index} failed: {e!r}{RESET}")
                        finally:
                            ui.saving = False

                    ui.saving = True
                    stream_saver = threading.Thread(target=bg_save)
                    stream_saver.start()
                    next_index += 1
                else:  # encode from images in the background while the next episode records
                    buf = writer.episode_buffer
                    fresh_buffer(next_index + 1)
                    save_q.put((buf, next_index, task, seconds))
                    ui.saving = True
                    next_index += 1
                if what == "quit":
                    break
            if not save_q.empty() or ui.saving:
                ui.note("finishing saves...")
            save_q.put(None)
            saver.join()
            if stream_saver is not None:
                stream_saver.join()
    finally:
        import signal as _sig
        _sig.signal(_sig.SIGINT, _sig.SIG_IGN)  # a 2nd Ctrl+C must not abort finalize()
        _sig.signal(_sig.SIGTERM, _sig.SIG_IGN)
        ui.close()
        dataset.finalize()
        print(">> dataset finalized", flush=True)
        if robot.is_connected:
            robot.disconnect()
        if teleop.is_connected:
            teleop.disconnect()
        if cfg.display_data:
            shutdown_visualization(cfg.display_mode)
        print(f"{ui.saved} episode(s) saved this session, {dataset.num_episodes} in {d.root}")
        if ui.deleted or ui.swaps:
            try:
                apply_pending(d.root, d.repo_id)
            except Exception as e:  # noqa: BLE001 - marks stay, retried at the next start
                print(f"deleting/swapping failed ({e!r}) - will retry at the next start")


if __name__ == "__main__":
    register_third_party_plugins()
    tui_record()
