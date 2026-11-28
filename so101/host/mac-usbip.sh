#!/usr/bin/env bash
# macOS + Docker Desktop: attach the SO-101 servo boards shared by longcable (USB/IP server on
# this Mac) into Docker Desktop's Linux VM, so containers get a local /dev/ttyACM*.
# This is Docker's documented USB/IP route (docs.docker.com/desktop/features/usbip/):
# a privileged helper container with --pid=host enters the VM's mount namespace and runs
# the VM's own usbip tools. The helper must keep running while the boards are in use.
#
#   ./host/mac-usbip.sh attach     # (make usbip-attach) attach servo boards, update .env ports
#   ./host/mac-usbip.sh status     # attached ports + which /dev/ttyACM* is which serial
#   ./host/mac-usbip.sh detach     # (make usbip-detach) give the boards back to longcable
#
# Needs: Docker Desktop >= 4.35, longcable running with the boards shared, and the boards NOT
# attached to another USB/IP client (e.g. the Linux PC: `sudo usbip detach -p <port>` there).
# longcable may ask you to "Allow" the new client (Docker's VM) the first time.
set -euo pipefail
cd "$(dirname "$0")/.."

HELPER=so101-usbip
SERVER=${USBIP_SERVER:-host.docker.internal}
# USB-serial chips used on SO-101 / Feetech / Waveshare boards: CH343, CH340, CH9102, FTDI, CP210x
SERVO_IDS=${SERVO_IDS:-1a86:55d3 1a86:55d4 1a86:7523 0403:6001 0403:6014 0403:6015 10c4:ea60}

envval() { [ -f .env ] && sed -n "s/^$1=//p" .env | tail -1 || true; }
FOLLOWER_SERIAL=${FOLLOWER_SERIAL:-$(envval FOLLOWER_SERIAL)}
LEADER_SERIAL=${LEADER_SERIAL:-$(envval LEADER_SERIAL)}

helper_up() {
  docker ps --format '{{.Names}}' | grep -qx "$HELPER" && return
  docker rm -f "$HELPER" >/dev/null 2>&1 || true
  docker run -d --name "$HELPER" --restart unless-stopped --privileged --pid=host \
    alpine:3 sleep infinity >/dev/null
}
vm() { docker exec "$HELPER" nsenter -t 1 -m -- "$@"; }

servo_busids() {
  vm usbip list -r "$SERVER" | awk -v ids="$SERVO_IDS" -v cams="${ATTACH_CAMERAS:-1}" '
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

tty_map() {  # "<dev> <usb serial>" for every ttyACM/ttyUSB in the VM
  docker exec "$HELPER" sh -c '
    for t in /sys/class/tty/ttyACM* /sys/class/tty/ttyUSB*; do
      [ -e "$t" ] || continue
      d=$(readlink -f "$t/device/..")
      [ -f "$d/serial" ] || d=$(readlink -f "$t/device/../..")
      echo "/dev/${t##*/} $(cat "$d/serial" 2>/dev/null || echo ?)"
    done'
}

set_env() {  # portable (BSD sed on macOS): rewrite KEY=... in .env
  [ -f .env ] || return 0
  if grep -q "^$1=" .env; then
    sed "s|^$1=.*|$1=$2|" .env > .env.tmp && mv .env.tmp .env
  else
    echo "$1=$2" >> .env
  fi
}

case "${1:-}" in
  attach)
    helper_up
    ids=$(servo_busids)
    [ -n "$ids" ] || { echo "longcable exports no servo boards (shared? allowed? attached elsewhere?)"; exit 1; }
    for b in $ids; do
      if vm usbip port 2>/dev/null | grep -q "/$b\$"; then echo "$b already attached"
      else echo "attaching $b"; vm usbip attach -r "$SERVER" -b "$b" || echo "  attach $b failed (allowed in longcable? attached to another client?)"; fi
    done
    sleep 2
    # Docker Desktop's VM creates the nodes root-only; containers run as a normal user.
    vm sh -c 'chmod 666 /dev/ttyACM* /dev/ttyUSB* /dev/video* 2>/dev/null || true'
    map=$(tty_map); echo "$map"
    f=$(awk -v s="$FOLLOWER_SERIAL" '$2 == s {print $1}' <<<"$map")
    l=$(awk -v s="$LEADER_SERIAL" '$2 == s {print $1}' <<<"$map")
    [ -n "$FOLLOWER_SERIAL" ] && [ -n "$f" ] && { set_env FOLLOWER_PORT "$f"; echo "follower = $f (.env updated)"; }
    [ -n "$LEADER_SERIAL" ] && [ -n "$l" ] && { set_env LEADER_PORT "$l"; echo "leader   = $l (.env updated)"; }
    [ -n "$FOLLOWER_SERIAL$LEADER_SERIAL" ] || echo "set FOLLOWER_SERIAL / LEADER_SERIAL in .env to fill the ports automatically"
    ;;
  status)
    helper_up
    vm usbip port 2>/dev/null | sed -n '/^Port/,$p' || true
    tty_map
    ;;
  detach)
    if docker ps --format '{{.Names}}' | grep -qx "$HELPER"; then
      for p in $(vm usbip port 2>/dev/null | awk '/^Port [0-9]+:/{sub(":","",$2); print $2}'); do
        vm usbip detach -p "$p" || true
      done
      docker rm -f "$HELPER" >/dev/null
    fi
    echo "detached"
    ;;
  list)
    helper_up
    vm usbip list -r "$SERVER"
    ;;
  *)
    sed -n '2,16p' "$0"; exit 2 ;;
esac
