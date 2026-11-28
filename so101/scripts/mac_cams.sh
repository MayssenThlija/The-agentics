#!/bin/bash
# Stream Mac webcams to the so101-rec recorder. Needs nothing but ffmpeg, which is
# downloaded automatically (static Intel build) if it isn't installed. No Python, no OpenCV.
#
#   ./mac_cams.sh            # list the Mac's cameras with their numbers
#   ./mac_cams.sh 0          # camera 0 -> "wrist"
#   ./mac_cams.sh 0 2        # camera 0 -> "wrist", camera 2 -> "front"
#
# Leave it running while recording; Ctrl+C stops it. Which camera is which:
#   docker run --rm -it -p 9090:9090 so101-rec preview   -> http://localhost:9090
# macOS asks once for camera access for your terminal app.
# The cameras must NOT be shared in longcable (only the arms are).
set -u
NAMES="wrist front cam3 cam4"   # same order the recorder expects
BASE_PORT=5600                  # wrist=5600, front=5601, ... (v2: red/blue pre-swapped for LeRobot)

FF=$(command -v ffmpeg || true)
if [ -z "$FF" ]; then
  FF="$HOME/.so101/ffmpeg"
  if [ ! -x "$FF" ]; then
    echo "downloading ffmpeg (static build, ~25 MB) to ~/.so101 ..."
    mkdir -p "$HOME/.so101"
    curl -fL --progress-bar https://evermeet.cx/ffmpeg/getrelease/zip -o "$HOME/.so101/ffmpeg.zip" \
      && unzip -o -q "$HOME/.so101/ffmpeg.zip" -d "$HOME/.so101" && chmod +x "$FF" \
      || { echo "download failed - alternatively: brew install ffmpeg"; exit 1; }
  fi
fi

if [ $# -eq 0 ]; then
  echo "cameras on this Mac:"
  "$FF" -hide_banner -f avfoundation -list_devices true -i "" 2>&1 \
    | sed -n '/video devices/,/audio devices/p' | grep -vE "devices:|Capture screen|ContinuityCamera" \
    | sed -E 's/.*\] \[([0-9]+)\] (.*)/  \1: \2/'
  echo "usage: $0 <number> [<number> ...]    e.g. $0 0 2   (first -> wrist, second -> front)"
  exit 0
fi

pick_mode() {  # print "<fps> <size> <pixel format>" of the first mode camera $1 accepts
  for mode in "30 640x480 uyvy422" "30.000030 640x480 uyvy422" "30 640x480 nv12" "30 1280x720 uyvy422" \
              "30 1280x720 nv12" "15 640x480 uyvy422" "30 640x480 0rgb"; do
    set -- "$1" $mode
    if "$FF" -hide_banner -loglevel quiet -f avfoundation -pixel_format "$4" -framerate "$2" \
         -video_size "$3" -i "$1:none" -frames:v 1 -f null - </dev/null >/dev/null 2>&1; then
      echo "$2 $3 $4"; return 0
    fi
  done
  return 1
}

stream() {  # $1 camera number, $2 name, $3 port - restarts for every recorder run
  echo "$2: opening camera $1 ..."
  mode=$(pick_mode "$1") || { echo "!! camera $1 ($2): doesn't work (wrong number? screen? in use? camera permission?)"; return; }
  set -- "$1" "$2" "$3" $mode; fps=$4; size=$5; pf=$6
  echo "$2: camera $1 ready, $size @ ${fps} fps ($pf), waiting for the recorder (tcp port $3)"
  ffpid=""
  trap 'kill $ffpid 2>/dev/null; exit 0' TERM
  while true; do
    "$FF" -hide_banner -loglevel error -f avfoundation -pixel_format "$pf" -framerate "$fps" -video_size "$size" -i "$1:none" \
      -an -vf "scale=640:480,colorchannelmixer=rr=0:rb=1:br=1:bb=0" -pix_fmt yuvj420p -c:v mjpeg -q:v 4 \
      -f mjpeg "tcp://0.0.0.0:$3?listen=1" \
      2> >(grep -vE "Broken pipe|Error muxing|Error writing trailer|Error closing file|Connection reset|ContinuityCamera|Immediate exit requested|Error opening output" >&2) &
    ffpid=$!
    wait $ffpid
    sleep 0.5
  done
}

pids=""
i=0
for cam in "$@"; do
  name=$(echo $NAMES | cut -d' ' -f$((i + 1)))
  stream "$cam" "$name" $((BASE_PORT + i)) &
  pids="$pids $!"
  i=$((i + 1))
done
trap 'kill $pids 2>/dev/null; wait 2>/dev/null; echo; echo "stopped"; exit 0' INT TERM
echo "cameras start below (Ctrl+C here stops them). Then, in another terminal:"
echo "  check which is which:  docker run --rm -it -p 9090:9090 so101-rec preview   -> http://localhost:9090"
echo "  record:                docker run --rm -it --privileged --pid=host -p 9090:9090 -p 9876:9876 -v ~/so101-data:/data so101-rec orange 10"
wait
