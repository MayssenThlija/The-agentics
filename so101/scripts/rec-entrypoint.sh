#!/usr/bin/env bash
# Entrypoint of the so101-rec image: attach USB (longcable -> Docker VM), find the arms by
# serial, find the cameras, then lerobot-record (or lerobot-calibrate). One task text per
# run; runs append to ONE standard LeRobot dataset under /data.
set -euo pipefail

usage() {
  cat <<'EOF'
SO-101 recording (standard LeRobot dataset in /data/local/so101_boxes).

  R="docker run --rm -it --privileged --pid=host -p 9090:9090 -p 9876:9876 -v $HOME/so101-data:/data so101-rec"
  $R check                  # what Docker's VM supports + what longcable shares (run this first)
  $R tui                    # teleop all the time; SPACE start/save, BACKSPACE discard, 1/2 task, q quit
  $R preview                # see every camera with its dataset name: http://localhost:9090
  $R orange 10              # 10 episodes "grasp the orange box"
  $R black 10               # appended, "grasp the black box"
  $R "any other task" 5
  $R calibrate              # follower + leader (or: calibrate follower|leader)
  $R rollout smolvla "grasp the orange box"   # let a trained policy drive the follower:
                            # act | smolvla | pi05, served by `make policy-server MODEL=...` on
                            # the GPU PC (-e ENDPOINT=tcp/10.66.66.10:7447 is the default)

  docker run --rm -p 8080:8080 so101-rec dashboard [http://<perception laptop>:8000]
                            # RoboRecover dashboard (OAK view, in-zone verdict, event log) at
                            # http://localhost:8080. No arms/cameras needed, runs next to the others.
                            # Default server: $PERCEPTION_URL or http://10.172.216.173:8000

Arms: share them in longcable, the container attaches them itself (USB/IP).
Cameras: on the Mac   docker run --rm so101-rec mac-cams > mac_cams.sh && bash mac_cams.sh 1 2
         (plain ffmpeg, downloaded automatically; first number -> wrist, second -> front)
Live view while recording: http://localhost:9090 shows every camera with its dataset name
(-e VIEW=rerun for LeRobot's full telemetry instead, -e VIEW=0 for none).
Keys while recording:  ->  episode done   <-  redo episode   Esc  stop

Env (-e): FPS=30 EPISODE_S=30 RESET_S=10 REPO=local/so101_boxes VIEW=0 (no live view)
          UVC_NAMES="wrist front" names for the shared webcams, in longcable's order
          USBIP_CAMERAS=0 don't attach webcams (use streams from cam_stream.py instead:
          `docker run --rm so101-rec streamer > cam_stream.py`, runs natively, also for an OAK)
          NO_CAMERA=1  FOLLOWER_PORT / LEADER_PORT / CAMERAS override auto-detection.
EOF
}

MODE=record
TUI=""
case "${1:-}" in
  tui) TUI=1; TASK=${2:-grasp the orange box} ;;
  orange) TASK="grasp the orange box" ;;
  black)  TASK="grasp the black box" ;;
  calibrate) MODE=calibrate; WHICH=${2:-both} ;;
  rollout) MODE=rollout; RMODEL=${2:-act}; TASK=${3:-grasp the orange box} ;;
  streamer|oak) cat /opt/so101/cam_stream.py; exit 0 ;;
  mac-cams) cat /opt/so101/mac_cams.sh; exit 0 ;;
  dashboard)   # static page; the BROWSER polls the perception server directly (it sends CORS *)
    url=${2:-${PERCEPTION_URL:-http://10.172.216.173:8000}}; url=${url%/}
    port=${DASH_PORT:-8080}
    echo ">> RoboRecover dashboard: http://localhost:$port/?server=$url"
    echo "   (published port must match: docker run -p $port:$port ...; Ctrl+C stops it)"
    exec python -m http.server "$port" --bind 0.0.0.0 --directory /opt/so101/dashboard ;;
  check) MODE=check ;;
  preview|cams) MODE=preview ;;
  ""|-h|--help) usage; exit 0 ;;
  *) TASK="$1" ;;
esac
if [ -n "$TUI" ]; then
  N=0; shift $#
elif [ "$MODE" = record ]; then
  N=${2:-5}
  shift $(( $# >= 2 ? 2 : $# ))
elif [ "$MODE" = rollout ]; then
  shift $(( $# >= 3 ? 3 : $# ))     # anything after the task goes to lerobot-rollout
else
  shift $#
fi

# --- calibration lives on the host (/data/calibration); seeded from the one baked in -------
export HF_LEROBOT_CALIBRATION=/data/calibration
[ -d "$HF_LEROBOT_CALIBRATION" ] || { mkdir -p "$HF_LEROBOT_CALIBRATION" && cp -r /calib/. "$HF_LEROBOT_CALIBRATION/"; }

# --- check mode: what does Docker's VM support, what does longcable share -------------------
if [ "$MODE" = check ]; then
  echo "== Docker VM kernel: $(uname -r)"
  cfg=$(zcat /proc/config.gz 2>/dev/null || true)
  kopt() { local v; v=$(grep -E "^$1=" <<<"$cfg" | cut -d= -f2); [ -n "$v" ] && echo "$v" || { [ -n "$cfg" ] && echo "not in kernel" || echo "?"; }; }
  drv() { [ -d "/sys/bus/usb/drivers/$1" ] && echo "loaded" || echo "not loaded"; }
  printf "   %-34s %s\n" "USB/IP client (vhci-hcd)" "$(kopt CONFIG_USBIP_VHCI_HCD) $(ls -d /sys/devices/platform/vhci_hcd* >/dev/null 2>&1 && echo present)"
  printf "   %-34s %s\n" "servo boards (cdc-acm)" "$(kopt CONFIG_USB_ACM) $(drv cdc_acm)"
  printf "   %-34s %s\n" "webcams (uvcvideo)" "$(kopt CONFIG_USB_VIDEO_CLASS) $(drv uvcvideo)"
  printf "   %-34s %s\n" "video4linux" "$(kopt CONFIG_VIDEO_DEV)"
  [ -n "$cfg" ] || echo "   (kernel config not readable - values from /sys only)"
  if [ -d /sys/bus/usb/drivers/uvcvideo ] || [ "$(kopt CONFIG_USB_VIDEO_CLASS)" = y ]; then
    echo "   => webcams can be shared through longcable directly"
  else
    if [ -d /dev/bus/usb ]; then
      echo "   => no kernel webcam driver: webcams run through the built-in user-space driver (libuvc)"
    else
      echo "   => no webcam driver and no raw USB access: stream the webcams with cam_stream.py instead"
    fi
  fi
  echo "== longcable ($USBIP_SERVER):"
  nsenter -t 1 -m -- usbip list -r "$USBIP_SERVER" 2>&1 | sed 's/^/   /'
  exit 0
fi

# --- 1-3. USB/IP attach, device nodes, find the arms by serial, probe them ------------------
# Docker's documented route: privileged + --pid=host, run the VM's own usbip via nsenter.
# Attachments live as long as this container. A USB/IP serial link can occasionally stall
# right after attaching (LeRobot then hangs in connect), so every arm is probed with a hard
# time limit first and everything is re-attached if one doesn't answer.
SERVO_IDS="1a86:55d3 1a86:55d4 1a86:7523 0403:6001 0403:6014 0403:6015 10c4:ea60"
USER_FOLLOWER_PORT=${FOLLOWER_PORT:-}
USER_LEADER_PORT=${LEADER_PORT:-}
vm() { nsenter -t 1 -m -- "$@"; }

detach_all() {  # release every USB/IP attachment in Docker's VM, including stale ones
  for p in $(vm usbip port 2>/dev/null | awk '/^Port [0-9]+:/{sub(":","",$2); print $2}'); do
    vm usbip detach -p "$p" >/dev/null 2>&1 || true
  done
}

attach_all() {
  list=$(vm usbip list -r "$USBIP_SERVER" 2>&1) || {
    echo "$list"; echo "!! longcable not reachable at $USBIP_SERVER:3240 (running? sharing? 'Allow' clicked?)"; exit 1; }
  cams=$({ [ "$MODE" = record ] || [ "$MODE" = rollout ]; } && [ "${USBIP_CAMERAS:-1}" != 0 ] && echo 1 || echo 0)
  ids=$(awk -v ids="$SERVO_IDS" -v cams="$cams" '
    function flush() { if (b != "" && ((id in ok) || (cam && cams == 1))) print b; b = "" }
    BEGIN { n = split(ids, a, " "); for (i = 1; i <= n; i++) ok[a[i]] = 1 }
    /^ +[0-9]+-[0-9.]+: / { flush(); b = $1; sub(":", "", b); id = $NF; gsub(/[()]/, "", id); cam = 0; next }
    / - Video \// { cam = 1 }
    END { flush() }' <<<"$list")
  [ -n "$ids" ] || { echo "$list"; echo "!! longcable shares no servo board / webcam"; exit 1; }
  for b in $ids; do
    vm usbip attach -r "$USBIP_SERVER" -b "$b" >/dev/null 2>&1 \
      && echo "attached $b" || echo "!! could not attach $b (attached to another machine? detach it there)"
  done
  sleep 3
}

make_nodes() {  # device nodes for things attached after container start
  for d in /sys/class/tty/ttyACM* /sys/class/tty/ttyUSB* /sys/class/video4linux/video*; do
    [ -e "$d/dev" ] || continue
    node=/dev/${d##*/}
    [ -e "$node" ] || mknod "$node" c $(tr ':' ' ' < "$d/dev")
  done
  for d in /sys/bus/usb/devices/*; do        # raw USB nodes for libusb (user-space webcam driver)
    [ -f "$d/dev" ] && [ -f "$d/busnum" ] || continue
    node=$(printf '/dev/bus/usb/%03d/%03d' "$(cat "$d/busnum")" "$(cat "$d/devnum")")
    [ -e "$node" ] || { mkdir -p "${node%/*}"; mknod "$node" c $(tr ':' ' ' < "$d/dev"); }
  done
}

port_for() {  # tty of the board with USB serial $1 (ttyACM numbers follow attach order)
  for t in /sys/class/tty/ttyACM* /sys/class/tty/ttyUSB*; do
    [ -e "$t" ] || continue
    u=$(readlink -f "$t/device/..")
    [ "$(cat "$u/serial" 2>/dev/null)" = "$1" ] && { echo "/dev/${t##*/}"; return; }
  done
  return 0
}

find_ports() {
  FOLLOWER_PORT=${USER_FOLLOWER_PORT:-$(port_for "$FOLLOWER_SERIAL")}
  LEADER_PORT=${USER_LEADER_PORT:-$(port_for "$LEADER_SERIAL")}
}

probe() {  # servo 1 on port $1 must answer - hard time limit, a stalled link can block forever
  timeout 25 python - "$1" >/dev/null 2>&1 <<'PY'
import sys
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
bus = FeetechMotorsBus(sys.argv[1], {"m": Motor(1, "sts3215", MotorNormMode.RANGE_M100_100)})
bus.connect(handshake=False)
sys.exit(0 if bus.ping("m", num_retry=3) is not None else 1)
PY
}

case "$MODE:${WHICH:-}" in
  calibrate:follower) roles="follower" ;;
  calibrate:leader)   roles="leader" ;;
  rollout:*)          roles="follower" ;;
  *)                  roles="follower leader" ;;
esac

if [ "$MODE" = preview ]; then
  :                                            # cameras only, no arms
elif [ "${USBIP_SERVER:-none}" != "none" ]; then
  vm true 2>/dev/null || { echo "!! run with: docker run --privileged --pid=host ..."; exit 1; }
  detach_all                                   # leftovers of an earlier (killed) run
  # Always hand the devices back cleanly: a container that just dies leaves longcable and the
  # devices in a state that needs a replug. Runs on Esc, Ctrl+C, normal end and errors.
  release() {
    trap - EXIT INT TERM HUP
    set +e
    pids=$(jobs -p); [ -n "$pids" ] && { kill $pids 2>/dev/null; wait $pids 2>/dev/null; }   # webcam readers, live view
    detach_all
    echo ">> USB devices released"
  }
  trap release EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  for attempt in 1 2 3; do
    attach_all; make_nodes; find_ports
    ok=1
    for role in $roles; do
      var=${role^^}_PORT
      if [ -n "${!var}" ] && probe "${!var}"; then
        echo "   $role arm answers on ${!var}"
      else
        ok=0; echo "!! $role arm (${!var:-not found}) not answering (attempt $attempt/3)"
      fi
    done
    [ "$ok" = 1 ] && break
    if [ "$attempt" = 3 ]; then
      echo "!! giving up. USB/IP state and kernel log of Docker's VM:"
      vm usbip port 2>&1 | sed 's/^/   /'; dmesg 2>/dev/null | tail -15 | sed 's/^/   /'
      exit 1
    fi
    echo "   re-attaching..."; detach_all; sleep 2
  done
else
  make_nodes; find_ports
fi

need_ports() {
  for role in "$@"; do
    local var=${role^^}_PORT serial=${role^^}_SERIAL
    [ -n "${!var}" ] && continue
    echo "!! $role arm not found (USB serial ${!serial}). Serial devices present:"
    for t in /sys/class/tty/ttyACM* /sys/class/tty/ttyUSB*; do
      [ -e "$t" ] && echo "   /dev/${t##*/} serial $(cat "$(readlink -f "$t/device/..")/serial" 2>/dev/null)"
    done
    exit 1
  done
}

# --- calibrate mode --------------------------------------------------------------------------
if [ "$MODE" = calibrate ]; then
  if [ "$WHICH" != leader ]; then
    need_ports follower
    echo ">> calibrating FOLLOWER on $FOLLOWER_PORT -> $HF_LEROBOT_CALIBRATION"
    lerobot-calibrate --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="${FOLLOWER_ID:-so101_follower}"
  fi
  if [ "$WHICH" != follower ]; then
    need_ports leader
    echo ">> calibrating LEADER on $LEADER_PORT -> $HF_LEROBOT_CALIBRATION"
    lerobot-calibrate --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="${LEADER_ID:-so101_leader}"
  fi
  exit 0
fi
case "$MODE" in preview) ;; rollout) need_ports follower ;; *) need_ports follower leader ;; esac

# --- 4. cameras: streams from cam_stream.py on the Mac (+ UVC nodes if any were attached) ---
stream_name() {  # name of the camera streaming on host:port, empty if none
  timeout 4 python - "$1" "$2" 2>/dev/null <<'PY' || true
import json, sys, zmq
s = zmq.Context().socket(zmq.SUB)
s.setsockopt_string(zmq.SUBSCRIBE, ""); s.setsockopt(zmq.RCVTIMEO, 3000); s.setsockopt(zmq.LINGER, 0)
s.connect(f"tcp://{sys.argv[1]}:{sys.argv[2]}")
print(next(iter(json.loads(s.recv_string())["images"])))
PY
}
previews=() hints=()   # for the browser preview: name=host:port, name=where it comes from
if [ -z "${CAMERAS+x}" ] && [ -z "${NO_CAMERA:-}" ]; then
  entries=()
  host=${STREAM_HOST:-host.docker.internal}
  # MJPEG over TCP from mac_cams.sh (plain ffmpeg on the Mac): wrist=5600, front=5601, ...
  read -r -a mnames <<<"${MJPEG_NAMES:-wrist front cam3 cam4}"
  read -r -a mports <<<"${MJPEG_PORTS:-5600 5601 5602 5603}"
  rpids=()
  for mi in "${!mports[@]}"; do                 # all ports at once (each retries ~4 s)
    name=${mnames[$mi]:-cam$((mi + 1))}
    python /opt/so101/mjpeg_relay.py --host "$host" --port "${mports[$mi]}" --name "$name" \
      --zmq-port $((5580 + mi)) >"/tmp/mjpeg_$name.log" 2>&1 &
    rpids+=($!)
  done
  for mi in "${!mports[@]}"; do
    name=${mnames[$mi]:-cam$((mi + 1))}; rpid=${rpids[$mi]}
    for _ in $(seq 40); do                       # up to 8 s: connected, or gave up
      kill -0 "$rpid" 2>/dev/null || break
      grep -q " -> zmq" "/tmp/mjpeg_$name.log" && break
      sleep 0.2
    done
    kill -0 "$rpid" 2>/dev/null || continue      # nothing streams on this port
    if [ -n "$(stream_name 127.0.0.1 $((5580 + mi)))" ]; then
      entries+=("$name: {type: zmq, server_address: 127.0.0.1, port: $((5580 + mi)), camera_name: $name, width: 640, height: 480, fps: 30}")
      previews+=("$name=127.0.0.1:$((5580 + mi))")
      hints+=(--hint "$name=mac_cams.sh: number #$((mi + 1)) on its command line (tcp port ${mports[$mi]})")
    else
      echo "!! $name: something on port ${mports[$mi]} but no frames:"; sed 's/^/   /' "/tmp/mjpeg_$name.log"
    fi
  done
  for port in ${STREAM_PORTS:-5555 5556 5557 5558}; do
    timeout 1 bash -c "echo > /dev/tcp/$host/$port" 2>/dev/null || continue
    name=$(stream_name "$host" "$port")
    [ -n "$name" ] || { echo "   (port $port open but no frames)"; continue; }
    entries+=("$name: {type: zmq, server_address: $host, port: $port, camera_name: $name, width: 640, height: 480, fps: 30}")
    previews+=("$name=$host:$port"); hints+=(--hint "$name=cam_stream.py (port $port)")
  done
  read -r -a names <<<"${UVC_NAMES:-wrist front cam3 cam4}"
  i=0
  if [ "$MODE" = preview ]; then
    :                                                           # longcable webcams need the USB attach
  elif ls /sys/class/video4linux/video* >/dev/null 2>&1; then     # kernel webcam driver (Linux hosts)
    for v in /sys/class/video4linux/video*; do
      [ "$(cat "$v/index" 2>/dev/null)" = 0 ] || continue          # skip metadata nodes
      entries+=("${names[$i]:-cam$((i + 1))}: {type: opencv, index_or_path: /dev/${v##*/}, width: 640, height: 480, fps: 30, fourcc: MJPG}")
      i=$((i + 1))
    done
  else                                                          # Docker Desktop VM: no uvcvideo -> libuvc
    for busdev in $(for f in /sys/bus/usb/devices/*:*; do
                      [ "$(cat "$f/bInterfaceClass" 2>/dev/null)" = 0e ] && [ "$(cat "$f/bInterfaceSubClass" 2>/dev/null)" = 01 ] || continue
                      u=$(readlink -f "$f/.."); echo "$(cat "$u/busnum"):$(cat "$u/devnum")"
                    done | sort -t: -k1,1n -k2,2n -u); do
      name=${names[$i]:-cam$((i + 1))}; port=$((5560 + i)); i=$((i + 1))
      python /opt/so101/uvc_stream.py --bus "${busdev%:*}" --addr "${busdev#*:}" --name "$name" --port "$port" \
        >"/tmp/uvc_$name.log" 2>&1 &
      for _ in 1 2 3 4 5 6; do [ -n "$(stream_name 127.0.0.1 "$port")" ] && break; done
      if [ -n "$(stream_name 127.0.0.1 "$port")" ]; then
        entries+=("$name: {type: zmq, server_address: 127.0.0.1, port: $port, camera_name: $name, width: 640, height: 480, fps: 30}")
        previews+=("$name=127.0.0.1:$port"); hints+=(--hint "$name=webcam shared in longcable (USB $busdev)")
      else
        echo "!! webcam $name (usb $busdev) gives no frames:"; sed 's/^/   /' "/tmp/uvc_$name.log"
      fi
    done
  fi
  [ ${#entries[@]} -gt 0 ] || echo "!! no cameras found - is mac_cams.sh running on the Mac?$([ "$MODE" = record ] && echo " (recording without cameras)")"
  CAMERAS=""
  if [ ${#entries[@]} -gt 0 ]; then
    CAMERAS="{$(IFS=,; echo "${entries[*]}" | sed 's/},\([a-z]\)/}, \1/g')}"
  fi
fi
cam=()
[ -n "${CAMERAS:-}" ] && cam=(--robot.cameras="$CAMERAS")

# --- preview mode: the cameras in the browser, labelled with their dataset names -----------
if [ "$MODE" = preview ]; then
  [ ${#previews[@]} -gt 0 ] || exit 1
  trap 'kill $(jobs -p) 2>/dev/null' EXIT        # camera relays
  trap 'exit 130' INT
  trap 'exit 143' TERM
  echo ">> cameras: ${previews[*]%%=*}"
  echo ">> open http://localhost:${PREVIEW_PORT:-9090} in the browser.  Ctrl+C stops the preview, then record."
  python /opt/so101/cam_preview.py --port "${PREVIEW_PORT:-9090}" "${hints[@]}" "${previews[@]}" &
  wait $!
  exit $?
fi

# --- rollout mode: a policy on the GPU PC drives the follower --------------------------------
# The servo loop runs here (local USB/IP, full speed); only camera frames + joints go to the
# policy server (make policy-server MODEL=... on the PC) and action chunks come back.
if [ "$MODE" = rollout ]; then
  if [ -z "${RENAME:-}" ]; then   # robot camera -> checkpoint camera, as in training
    case "$RMODEL" in
      smolvla*) RENAME='{"observation.images.front": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' ;;
      *)        RENAME='{}' ;;
    esac
  fi
  ENDPOINT=${ENDPOINT:-tcp/10.66.66.10:7447}
  echo ">> follower $FOLLOWER_PORT"
  echo ">> cameras ${CAMERAS:-none}"
  echo ">> policy server $ENDPOINT ($RMODEL)   task \"$TASK\"   camera rename $RENAME"
  case "${VIEW:-cams}" in
    0|off) ;;
    *) if [ ${#previews[@]} -gt 0 ]; then
         python /opt/so101/cam_preview.py --port "${PREVIEW_PORT:-9090}" "${hints[@]}" "${previews[@]}" \
           >/tmp/cam_preview.log 2>&1 &
         echo ">> cameras live: http://localhost:${PREVIEW_PORT:-9090}"
       fi ;;
  esac
  echo ">> type  /start  to let the policy move the arm,  /subtask <text>  new instruction,"
  echo "         /reset  back to the start pose,  /stop  quit (arm returns to its start pose)"
  set +e
  exec 3<&0
  lerobot-rollout <&3 --strategy.type=base \
    --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="${FOLLOWER_ID:-so101_follower}" \
    --robot.num_read_retries=5 ${cam[@]+"${cam[@]}"} \
    --inference.type=remote --inference.endpoint="$ENDPOINT" --inference.deployment=so101 \
    --inference.mode=chunk --inference.chunk_merge=aligned \
    --inference.semantics=so101-degrees-gripper-percent-v1 \
    --inference.encoding="${ENCODING:-jpeg}" --inference.jpeg_quality="${JPEG_QUALITY:-90}" \
    --inference.startup_timeout_s=30 --inference.action_timeout_s=10 \
    --rename_map="$RENAME" --fps="${FPS:-30}" --task="$TASK" --interactive=true \
    "$@" &
  RUN=$!
  trap ':' INT
  trap 'kill -INT $RUN 2>/dev/null' TERM HUP
  while :; do wait $RUN; rc=$?; kill -0 $RUN 2>/dev/null || break; done
  exit $rc
fi

# --- 5. record -------------------------------------------------------------------------------
REPO=${REPO:-local/so101_boxes}
ROOT=$HF_LEROBOT_HOME/$REPO
RESUME=false
if [ -f "$ROOT/meta/info.json" ]; then
  if grep -qE '"total_episodes": *0[,}[:space:]]' "$ROOT/meta/info.json"; then
    rm -rf "$ROOT"            # leftover of a run that failed before its first episode
  else
    # LeRobot can only append if the cameras are the same as in the existing episodes
    have=$(python -c "import json,sys; f=json.load(open(sys.argv[1]))['features']; print(' '.join(sorted(k.split('.',2)[2] for k in f if k.startswith('observation.images.')) + (['+phase'] if 'phase' in f else [])))" "$ROOT/meta/info.json")
    want=$(grep -oE '[A-Za-z0-9_]+: \{type' <<<"${CAMERAS:-}" | cut -d: -f1 | sort | tr '\n' ' ' | sed 's/ $//')
    [ -n "$TUI" ] && want="${want:+$want }+phase"
    if [ "$have" != "$want" ]; then
      old="$ROOT.cams-${have// /+}"; [ -n "$have" ] || old="$ROOT.nocam"
      [ -e "$old" ] && old="$old-$(date +%Y%m%d-%H%M%S)"
      mv "$ROOT" "$old"
      echo "!! the existing dataset has [${have:-no cameras}], this session records [${want:-no cameras}]:"
      echo "   moved it to ${old#$HF_LEROBOT_HOME/} (kept, nothing deleted) and starting a new dataset"
    else
      RESUME=true
    fi
  fi
fi
echo ">> follower $FOLLOWER_PORT  leader $LEADER_PORT"
echo ">> cameras ${CAMERAS:-none}"
if [ -n "$TUI" ]; then
  echo ">> TUI recorder -> $ROOT  ($([ "$RESUME" = true ] && echo appending || echo new dataset), ${FPS:-30} fps)"
else
  echo ">> \"$TASK\"  x$N  -> $ROOT  ($([ "$RESUME" = true ] && echo appending || echo new dataset), ${FPS:-30} fps)"
fi
view=()
case "${VIEW:-cams}" in
  0|off) ;;
  rerun)   # full LeRobot telemetry (joints + images) - costs CPU in the control loop
    rerun --serve-web --bind 0.0.0.0 --port 9876 --web-viewer-port 9090 \
          --server-memory-limit 25% >/tmp/rerun.log 2>&1 &
    sleep 2
    view=(--display_data=true --display_mode=rerun --display_ip=127.0.0.1 --display_port=9876 --display_compressed_images=true)
    echo ">> live view (rerun): http://localhost:9090/?url=rerun%2Bhttp://localhost:9876/proxy" ;;
  *)       # default: the cameras, labelled with their dataset names, same session as recording
    if [ ${#previews[@]} -gt 0 ]; then
      python /opt/so101/cam_preview.py --port "${PREVIEW_PORT:-9090}" "${hints[@]}" "${previews[@]}" \
        >/tmp/cam_preview.log 2>&1 &
      echo ">> cameras live: http://localhost:${PREVIEW_PORT:-9090}   (${previews[*]%%=*})"
    fi ;;
esac
[ -n "$TUI" ] || echo ">> keys:  ->  done/next    <-  redo    Esc  stop"
RECORDER=(lerobot-record)
[ -n "$TUI" ] && RECORDER=(python /opt/so101/tui_record.py)
enc=()   # TUI: encode video while recording (no PNG frames, instant save), capped threads for the loop
[ -n "$TUI" ] && [ "${STREAMING:-1}" != 0 ] && \
  enc=(--dataset.streaming_encoding=true --dataset.encoder_threads="${ENCODER_THREADS:-2}")
set +e    # not exec: the release trap must run after LeRobot exits
# Run the recorder as a child we can WAIT for: on docker stop / closed terminal (TERM/HUP) it
# gets SIGINT and we wait until LeRobot finalized the dataset (otherwise the parquet files of
# the current chunk stay without footer = unreadable). Ctrl+C reaches it via the tty already.
exec 3<&0
"${RECORDER[@]}" <&3 \
  --robot.type=so101_follower --robot.port="$FOLLOWER_PORT" --robot.id="${FOLLOWER_ID:-so101_follower}" \
  --robot.num_read_retries=5 --teleop.num_read_retries=5 \
  ${cam[@]+"${cam[@]}"} \
  --teleop.type=so101_leader --teleop.port="$LEADER_PORT" --teleop.id="${LEADER_ID:-so101_leader}" \
  --dataset.repo_id="$REPO" --dataset.root="$ROOT" --dataset.no_stamp=true --resume="$RESUME" \
  --dataset.single_task="$TASK" --dataset.num_episodes="$N" --dataset.fps="${FPS:-30}" \
  --dataset.episode_time_s="${EPISODE_S:-30}" --dataset.reset_time_s="${RESET_S:-10}" \
  --dataset.push_to_hub=false --play_sounds=false ${view[@]+"${view[@]}"} ${enc[@]+"${enc[@]}"} \
  "$@" &
REC=$!
trap ':' INT
trap 'kill -INT $REC 2>/dev/null' TERM HUP
while :; do wait $REC; rc=$?; kill -0 $REC 2>/dev/null || break; done
exit $rc
