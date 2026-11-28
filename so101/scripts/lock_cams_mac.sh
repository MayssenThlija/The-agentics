#!/usr/bin/env bash
# Lock exposure + white balance of every USB (UVC) webcam on the Mac, at their CURRENT values,
# so colours stop drifting when the arm moves through the picture.
#
#   bash lock_cams_mac.sh          lock (run it while mac_cams.sh is already streaming:
#                                  opening a camera can switch it back to auto)
#   bash lock_cams_mac.sh auto     back to automatic
#
# Uses uvc-util (github.com/jtfrey/uvc-util), built once into ~/.so101 (needs the Xcode command
# line tools: xcode-select --install).
set -u
U="$HOME/.so101/uvc-util"
if [ ! -x "$U" ]; then
  echo ">> building uvc-util (once) ..."
  mkdir -p "$HOME/.so101" && rm -rf "$HOME/.so101/uvc-util-src"
  git clone -q --depth 1 https://github.com/jtfrey/uvc-util.git "$HOME/.so101/uvc-util-src" || exit 1
  (cd "$HOME/.so101/uvc-util-src/src" && \
    clang -O2 -fobjc-arc -o "$U" -framework IOKit -framework Foundation \
      uvc-util.m UVCController.m UVCType.m UVCValue.m) || { echo "!! build failed (xcode-select --install ?)"; exit 1; }
fi

"$U" -d
n=$("$U" -d 2>/dev/null | grep -cE '^\s*[0-9]+\s')
[ "$n" -gt 0 ] || { echo "!! no UVC cameras found"; exit 1; }

num() { grep -oE -- '-?[0-9]+' | tail -1; }
for i in $(seq 0 $((n - 1))); do
  ctrls=$("$U" -I "$i" -c 2>/dev/null)
  has() { grep -qw -- "$1" <<<"$ctrls"; }
  wb_auto=$(grep -oE '[a-z-]*auto[a-z-]*white[a-z-]*|[a-z-]*white[a-z-]*auto[a-z-]*' <<<"$ctrls" | head -1)
  wb=$(grep -oE '[a-z-]*white-balance-temp[a-z-]*' <<<"$ctrls" | grep -v auto | head -1)
  echo ">> camera $i"
  if [ "${1:-}" = auto ]; then
    has auto-exposure-mode && "$U" -I "$i" -s auto-exposure-mode=8 2>/dev/null || "$U" -I "$i" -s auto-exposure-mode=2
    [ -n "$wb_auto" ] && "$U" -I "$i" -s "$wb_auto=true"
    echo "   back to auto"; continue
  fi
  # read what auto settled on, then freeze exactly that
  exp=""; has exposure-time-abs && exp=$("$U" -I "$i" -g exposure-time-abs 2>/dev/null | num)
  temp=""; [ -n "$wb" ] && temp=$("$U" -I "$i" -g "$wb" 2>/dev/null | num)
  if has auto-exposure-mode; then
    "$U" -I "$i" -s auto-exposure-mode=1 && echo "   auto exposure OFF"
    [ -n "$exp" ] && "$U" -I "$i" -s "exposure-time-abs=$exp" && echo "   exposure locked at $exp"
  else
    echo "   (no exposure control on this camera)"
  fi
  if [ -n "$wb_auto" ]; then
    "$U" -I "$i" -s "$wb_auto=false" && echo "   auto white balance OFF"
    [ -n "$temp" ] && "$U" -I "$i" -s "$wb=$temp" && echo "   white balance locked at ${temp}K"
  else
    echo "   (no white-balance control on this camera)"
  fi
done
echo ">> done. If a picture is too dark/bright: bash lock_cams_mac.sh auto, wait 3 s, lock again."
