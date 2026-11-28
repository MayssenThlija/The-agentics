#!/usr/bin/env bash
# USB over WiFi for the SO-101 servo boards, using Linux USB/IP.
#
# The servo board stays plugged into a small machine next to the arm (Raspberry Pi, old
# laptop, ...). USB/IP forwards it over the network and it shows up HERE as a normal
# /dev/ttyACM*, so every LeRobot command and the Docker container work unchanged.
#
# --- robot side (once per boot) ------------------------------------------------------
#   sudo apt install usbip            # Debian / Raspberry Pi OS  (Ubuntu: linux-tools-generic)
#   sudo modprobe usbip_host
#   sudo usbipd -D                    # daemon on TCP 3240 - only on a trusted network!
#   usbip list -l                     # find the busid of the board, e.g. "1-1.3 ... (1a86:55d3)"
#   sudo usbip bind -b 1-1.3          # export it (repeat for the leader arm's board)
#
# --- this side -----------------------------------------------------------------------
#   ./host/usbip.sh list   <robot-host>
#   ./host/usbip.sh attach <robot-host> [busid]    # no busid = every exported SERVO BOARD + CAMERA
#                                                  # (USB-serial chips, see SERVO_IDS, and UVC
#                                                  # video devices; ATTACH_CAMERAS=0 skips cams; other
#                                                  # exported devices, e.g. the remote machine's
#                                                  # USB Ethernet adapter, are never auto-attached)
#   ./host/usbip.sh detach                         # detach all
#   ./host/usbip.sh watch  <robot-host> [busid]    # re-attach automatically after WiFi drops
set -euo pipefail

cmd=${1:-}
host=${2:-}
busid=${3:-}

need_host() { [ -n "$host" ] || { echo "usage: $0 $cmd <robot-host> [busid]   (or set USBIP_HOST in .env)"; exit 2; }; }
# USB-serial chips used on SO-101 / Feetech / Waveshare boards: CH343, CH340, CH9102, FTDI, CP210x
SERVO_IDS=${SERVO_IDS:-1a86:55d3 1a86:55d4 1a86:7523 0403:6001 0403:6014 0403:6015 10c4:ea60}
exported() {  # busids of exported servo boards + UVC cameras (ATTACH_CAMERAS=0: boards only)
  usbip list -r "$host" | awk -v ids="$SERVO_IDS" -v cams="${ATTACH_CAMERAS:-1}" '
    function flush() {
      if (b == "") return
      if (id in ok) print b
      else if (cam && cams == "1") print b
      else print "skipping " b " (" id ", not a servo board or camera)" > "/dev/stderr"
      b = ""
    }
    BEGIN { n = split(ids, a, " "); for (i = 1; i <= n; i++) ok[a[i]] = 1 }
    /^ +[0-9]+-[0-9.]+: / { flush(); b = $1; sub(":", "", b); id = $NF; gsub(/[()]/, "", id); cam = 0; next }
    / - Video \// { cam = 1 }   # UVC camera: has a Video Control/Streaming interface
    END { flush() }'
}
attached() { usbip port 2>/dev/null | grep -oE 'usbip://[^ ]+' | sed 's|.*/||'; }
show() {
  sleep 1
  usbip port 2>/dev/null | sed -n '/^Port/,$p' || true
  ls -l /dev/ttyACM* /dev/ttyUSB* /dev/so101* 2>/dev/null || echo "(no tty devices yet - udev may need a second)"
}

case "$cmd" in
  list)
    need_host
    usbip list -r "$host"
    ;;
  attach)
    need_host
    sudo modprobe vhci-hcd
    ids=${busid:-$(exported)}
    [ -n "$ids" ] || { echo "nothing exported by $host (did you run 'usbip bind' there?)"; exit 1; }
    for b in $ids; do
      if attached | grep -qx "$b"; then echo "$b already attached"; else sudo usbip attach -r "$host" -b "$b"; fi
    done
    show
    ;;
  detach)
    for p in $(usbip port 2>/dev/null | awk '/^Port [0-9]+:/{sub(":","",$2); print $2}'); do
      sudo usbip detach -p "$p"
    done
    show
    ;;
  watch)
    need_host
    sudo -v
    echo "keeping ${busid:-all exported devices} from $host attached (Ctrl+C to stop)"
    while true; do
      for b in ${busid:-$(exported 2>/dev/null || true)}; do
        attached | grep -qx "$b" || { echo "$(date +%T) attaching $b"; sudo usbip attach -r "$host" -b "$b" || true; }
      done
      sleep 3
    done
    ;;
  *)
    sed -n '2,20p' "$0"
    exit 2
    ;;
esac
