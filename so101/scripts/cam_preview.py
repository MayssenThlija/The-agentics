"""Browser preview of the recorder's cameras, each labelled with the name it gets in the dataset.

Started by `so101-rec preview` (rec-entrypoint.sh). One argument per camera stream in LeRobot's
`zmq` camera format (JSON with base64 JPEGs holding RGB data: mjpeg_relay.py, uvc_stream.py,
cam_stream.py):

    python cam_preview.py --port 9090 wrist=127.0.0.1:5580 front=127.0.0.1:5581 \
        --hint "wrist=mac_cams.sh: 1st number"

Frames are only re-encoded while a browser is watching.
"""

import argparse
import base64
import html
import json
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import zmq

p = argparse.ArgumentParser()
p.add_argument("cams", nargs="+", metavar="NAME=HOST:PORT")
p.add_argument("--port", type=int, default=9090)
p.add_argument("--hint", action="append", default=[], metavar="NAME=TEXT", help="caption for a camera")
args = p.parse_args()


class Cam:
    def __init__(self, name: str, addr: str):
        self.name, self.addr = name, addr
        self.raw, self.seq, self.t_last, self.fps, self.size = None, 0, None, 0.0, ""
        self.cond = threading.Condition()
        self._tlock = threading.Lock()
        self._jpeg, self._jpeg_seq = None, 0
        threading.Thread(target=self._recv, daemon=True).start()

    def _recv(self):
        s = zmq.Context.instance().socket(zmq.SUB)
        s.setsockopt(zmq.CONFLATE, 1)  # only the newest frame matters
        s.setsockopt_string(zmq.SUBSCRIBE, "")
        s.connect(f"tcp://{self.addr}")
        n, t0 = 0, time.time()
        while True:
            imgs = json.loads(s.recv_string()).get("images", {})
            b64 = imgs.get(self.name) or next(iter(imgs.values()), None)
            if b64 is None:
                continue
            with self.cond:
                self.raw, self.seq, self.t_last = base64.b64decode(b64), self.seq + 1, time.time()
                self.cond.notify_all()
            n += 1
            if time.time() - t0 >= 1:
                self.fps, n, t0 = n / (time.time() - t0), 0, time.time()

    def wait_new(self, seq: int, timeout: float):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seq, timeout)

    def jpeg(self):
        """Newest frame as a normal (BGR-correct) JPEG for the browser, plus its sequence number."""
        with self.cond:
            raw, seq = self.raw, self.seq
        if raw is None:
            return None, 0
        with self._tlock:
            if seq != self._jpeg_seq:
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)  # RGB data
                if img is not None:
                    self.size = f"{img.shape[1]}x{img.shape[0]}"
                    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    self._jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
                    self._jpeg_seq = seq
            return self._jpeg, self._jpeg_seq


cams: dict[str, Cam] = {}
for spec in args.cams:
    name, _, addr = spec.partition("=")
    cams[name] = Cam(name, addr)
hints = dict(h.partition("=")[::2] for h in args.hint)

tiles = "\n".join(
    f'<figure><figcaption><span class="name">{html.escape(n)}</span>'
    f'<span class="meta" id="m-{html.escape(n)}">waiting for frames…</span></figcaption>'
    f'<img src="/cam/{html.escape(n)}" alt="{html.escape(n)}">'
    f'<div class="hint">{html.escape(hints.get(n, cams[n].addr))}</div></figure>'
    for n in cams
)
PAGE = f"""<!doctype html><html><head><meta charset="utf-8"><title>SO-101 cameras</title>
<style>
body{{margin:0;background:#111;color:#eee;font:15px system-ui,sans-serif}}
header{{padding:14px 16px;color:#aaa;line-height:1.5}} header b{{color:#eee}}
#ctl{{display:none;align-items:center;gap:10px;flex-wrap:wrap;padding:12px 16px;background:#1c1c1c;position:sticky;top:0;z-index:2}}
#ctl button{{font:600 16px system-ui;border:0;border-radius:8px;padding:10px 16px;cursor:pointer;background:#333;color:#eee}}
#ctl button.task.on{{background:#2d6cdf}} #ctl button.ph{{background:#333}} #ctl button.ph.on{{background:#d98a00;color:#000}} #go{{min-width:150px;background:#2a8a3a!important}} #go.rec{{background:#c33!important}}
#mgr{{display:none;gap:16px;flex-wrap:wrap;padding:12px 16px}}
#mgr section{{background:#1c1c1c;border-radius:8px;padding:10px 12px;flex:1 1 380px}}
#mgr h3{{margin:0 0 8px;font-size:15px;color:#aaa;font-weight:600}}
.tg{{display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:6px;cursor:pointer}}
.tg:hover{{background:#262626}} .tg.on{{background:#23406f}} .tg .n{{margin-left:auto;color:#7c7;font-variant-numeric:tabular-nums}}
.tg .x{{color:#888;padding:0 6px}} .tg .x:hover{{color:#f66}}
#add{{display:flex;gap:8px;margin-top:8px}} #add input{{flex:1;font:15px system-ui;padding:8px;border-radius:6px;border:1px solid #444;background:#111;color:#eee}}
#add button{{font:600 15px system-ui;border:0;border-radius:6px;padding:8px 12px;background:#2d6cdf;color:#fff;cursor:pointer}}
.ep{{display:flex;align-items:center;gap:8px;color:#bbb;font-size:13px;padding:2px 0;font-variant-numeric:tabular-nums}}
.ep.del span{{text-decoration:line-through;color:#777}} .ep span{{margin-right:auto}} .ep .rm.on{{background:#d98a00;color:#000}} .ep .rm{{margin-left:4px;font:12px system-ui;border:0;border-radius:5px;padding:3px 8px;background:#333;color:#ddd;cursor:pointer}}
.ep .rm:hover{{background:#a33}}
.rm2{{font:600 13px system-ui;border:0;border-radius:6px;padding:6px 10px;background:#333;color:#ddd;cursor:pointer}} .rm2.on{{background:#d98a00;color:#000}}
#st{{font:600 18px system-ui;font-variant-numeric:tabular-nums}} #st.rec{{color:#f55}} #info{{color:#aaa}} #msg{{color:#fc6}}
code{{background:#262626;padding:1px 5px;border-radius:4px;color:#eee}}
main{{display:flex;flex-wrap:wrap;gap:16px;padding:0 16px 16px}}
figure{{margin:0;background:#1c1c1c;border-radius:8px;overflow:hidden;flex:1 1 420px;max-width:900px}}
figcaption{{display:flex;justify-content:space-between;align-items:baseline;padding:8px 12px}}
.name{{font-size:24px;font-weight:650}}
.meta{{color:#7c7;font-variant-numeric:tabular-nums}} .meta.bad{{color:#e66}}
img{{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#000}}
.hint{{padding:8px 12px;color:#999;font-size:13px}}
</style></head><body>
<div id="ctl"><span id="st">…</span>
<button id="go" onclick="cmd('toggle')">Start</button><span id="phases"></span><button id="dis" onclick="cmd('discard')">Discard</button>
<span id="info"></span><span id="msg"></span></div>
<div id="mgr"><section><h3>Targets - click to record it next</h3><div id="targets"></div>
<form id="add" onsubmit="addTask(event)"><input id="newtask" placeholder="new target, e.g. grasp the red box" autocomplete="off">
<button>Add</button></form></section>
<section><h3 id="eph">Recorded episodes</h3><div id="eps"></div>
<div style="color:#888;font-size:12px;margin-top:6px"><b>⇄ swap</b> exchanges the two camera videos of that episode. Delete and swap are applied when you quit with <b>q</b>.
For new recordings also restart <code>mac_cams.sh</code> with the numbers swapped.</div></section></div>
<header>Each picture carries the <b>name it gets in the dataset</b>.
With <code>mac_cams.sh</code> the 1st number becomes <b>wrist</b>, the 2nd <b>front</b>.
Wrong way round? Stop <code>mac_cams.sh</code> and swap the numbers, e.g. <code>bash mac_cams.sh 2 0</code>.<br>
Recording session: <b>Space</b> start/save, <b>Backspace</b> discard, <b>1/2</b> task - here or in the terminal.</header>
<main>{tiles}</main>
<script>
async function tick() {{
  try {{
    const s = await (await fetch('/stats')).json();
    for (const [n, v] of Object.entries(s)) {{
      const e = document.getElementById('m-' + n); if (!e) continue;
      const ok = v.age !== null && v.age < 2;
      e.textContent = ok ? `${{v.fps.toFixed(1)}} fps · ${{v.size}}`
                         : (v.age === null ? 'waiting for frames…' : `no frames for ${{Math.round(v.age)}} s`);
      e.className = 'meta' + (ok ? '' : ' bad');
    }}
  }} catch (e) {{
    document.querySelectorAll('.meta').forEach(m => {{ m.textContent = 'preview stopped'; m.className = 'meta bad'; }});
  }}
}}
setInterval(tick, 1000); tick();
async function addTask(e) {{
  e.preventDefault(); const i = document.getElementById('newtask');
  if (i.value.trim()) {{ await cmd('task/add?text=' + encodeURIComponent(i.value.trim())); i.value = ''; i.blur(); }}
}}
async function cmd(c) {{ try {{ show(await (await fetch('/control/' + c)).json()); }} catch (e) {{}} }}
function show(s) {{
  if (!s || s.error) {{ document.getElementById('ctl').style.display = 'none'; return; }}
  document.getElementById('ctl').style.display = 'flex';
  const st = document.getElementById('st'), go = document.getElementById('go');
  st.textContent = s.recording ? `● REC ${{s.elapsed.toFixed(1)}} s` : (s.saving ? '○ saving…' : '○ teleop');
  st.className = s.recording ? 'rec' : '';
  go.textContent = s.recording ? 'Save (space)' : 'Start (space)'; go.className = s.recording ? 'rec' : '';
  document.getElementById('dis').style.display = s.recording ? '' : 'none';
  const ph = s.recording ? s.phases.map((p, i) =>
    `<button class="ph${{i === s.phase ? ' on' : ''}}" onclick="cmd('phase/${{i}}')">${{p}}</button>`).join(' ') + ' <small>(p = next, after the last one: save)</small>' : '';
  if (document.getElementById('phases').innerHTML !== ph) document.getElementById('phases').innerHTML = ph;
  document.getElementById('mgr').style.display = 'flex';
  const esc = t => t.replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]);
  const tg = s.targets.map((t, i) =>
    `<div class="tg${{i === s.task_i ? ' on' : ''}}" onclick="cmd('task/${{i}}')"><b>${{i + 1}}</b> ${{esc(t.text)}}` +
    `<span class="n">${{t.count}} ep.</span><span class="x" title="remove from list" ` +
    `onclick="event.stopPropagation(); if (confirm('Remove target from the list? (its episodes stay)')) cmd('task/remove/${{i}}')">✕</span></div>`).join('');
  if (document.getElementById('targets').innerHTML !== tg) document.getElementById('targets').innerHTML = tg;
  document.getElementById('eph').textContent = `Recorded episodes (${{s.total}})`;
  const ep = s.episodes.map(e => `<div class="ep${{e.deleted ? ' del' : ''}}"><span>#${{e.i}} · ${{esc(e.task)}} · ${{e.s}} s</span>` +
    `<button class="rm${{e.swapped ? ' on' : ''}}" onclick="cmd('episode/swap/${{e.i}}')">${{e.swapped ? '⇄ swap ✓' : '⇄ swap'}}</button>` +
    `<button class="rm" style="margin-left:4px" onclick="cmd('episode/delete/${{e.i}}')">${{e.deleted ? 'undo' : '🗑 delete'}}</button></div>`).join('')
    || '<div class="ep">none yet</div>';
  if (document.getElementById('eps').innerHTML !== ep) document.getElementById('eps').innerHTML = ep;

  document.getElementById('info').textContent =
    `saved ${{s.saved}} · discarded ${{s.discarded}} · ${{s.hz}} Hz` + (s.glitches ? ` · ${{s.glitches}} bus glitches` : '');
  document.getElementById('msg').textContent = s.msg || '';
}}
setInterval(() => cmd('status'), 300); cmd('status');
document.addEventListener('keydown', e => {{
  if (e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') {{ e.preventDefault(); cmd('toggle'); }}
  else if (e.key === 'Backspace') {{ e.preventDefault(); cmd('discard'); }}
  else if (e.key === 'p') cmd('phase/next');
  else if (/^[1-9]$/.test(e.key)) cmd('task/' + (Number(e.key) - 1));
}});
</script></body></html>""".encode()


CONTROL_PORT = int(__import__("os").environ.get("CONTROL_PORT", "9091"))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, ctype: str, body: bytes):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE)
            elif path == "/stats":
                now = time.time()
                stats = {n: {"fps": c.fps, "size": c.size, "age": None if c.t_last is None else now - c.t_last}
                         for n, c in cams.items()}
                self._send(200, "application/json", json.dumps(stats).encode())
            elif path.startswith("/snap/"):  # single frame, e.g. /snap/wrist.jpg
                cam = cams.get(path[6:].removesuffix(".jpg"))
                jpg = cam.jpeg()[0] if cam else None
                self._send(200, "image/jpeg", jpg) if jpg else self._send(404, "text/plain", b"no frame")
            elif path.startswith("/control/"):  # recorder control (tui_record.py, same container)
                import urllib.request

                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{CONTROL_PORT}/{self.path[9:]}", timeout=2) as r:
                        self._send(200, "application/json", r.read())
                except OSError:
                    self._send(200, "application/json", b'{"error": "recorder not running"}')
            elif path.startswith("/cam/") and path[5:] in cams:
                self._mjpeg(cams[path[5:]])
            else:
                self._send(404, "text/plain", b"not found")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _mjpeg(self, cam: Cam):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        seq = 0
        while True:
            cam.wait_new(seq, 2)
            jpg, seq = cam.jpeg()
            if jpg is None:
                continue
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg)
                             + jpg + b"\r\n")


signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
srv.daemon_threads = True
print(f"   preview serving {', '.join(cams)} on port {args.port}", flush=True)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
