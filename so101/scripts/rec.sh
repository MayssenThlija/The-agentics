#!/usr/bin/env bash
# Record SO-101 teleop demos in the standard LeRobot dataset format. One task text per run;
# every run appends to the SAME dataset, so each episode carries its own task.
#
#   ./scripts/rec.sh orange 10     # 10 episodes "grasp the orange box"
#   ./scripts/rec.sh black 10      # 10 more, "grasp the black box", same dataset
#   ./scripts/rec.sh "any other task text" 3
#
# Keys while recording:  ->  episode done (early)   <-  redo episode   Esc  stop
# Works inside the container (make rec T=orange N=10) or with a native `pip install
# 'lerobot[feetech]'`. Settings via env: FOLLOWER_PORT LEADER_PORT (required), FOLLOWER_ID
# LEADER_ID CAMERAS REPO FPS EPISODE_S RESET_S. Extra args go straight to lerobot-record.
set -euo pipefail

case "${1:-}" in
  orange) TASK="grasp the orange box" ;;
  black)  TASK="grasp the black box" ;;
  "")     sed -n '2,13p' "$0"; exit 2 ;;
  *)      TASK="$1" ;;
esac
N=${2:-5}
shift $(( $# >= 2 ? 2 : $# ))

REPO=${REPO:-local/so101_boxes}
ROOT=${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}/$REPO
RESUME=false
[ -f "$ROOT/meta/info.json" ] && RESUME=true

cam=()
[ -n "${CAMERAS:-}" ] && cam=(--robot.cameras="$CAMERAS")

echo ">> \"$TASK\"  x$N episodes  -> $ROOT  ($([ "$RESUME" = true ] && echo appending || echo new dataset), ${FPS:-30} fps)"
echo ">> keys: ->  done/next    <-  redo    Esc  stop"
exec lerobot-record \
  --robot.type=so101_follower --robot.port="${FOLLOWER_PORT:?set FOLLOWER_PORT}" \
  --robot.id="${FOLLOWER_ID:-so101_follower}" ${cam[@]+"${cam[@]}"} \
  --teleop.type=so101_leader --teleop.port="${LEADER_PORT:?set LEADER_PORT}" \
  --teleop.id="${LEADER_ID:-so101_leader}" \
  --dataset.repo_id="$REPO" --dataset.root="$ROOT" --dataset.no_stamp=true --resume="$RESUME" \
  --dataset.single_task="$TASK" --dataset.num_episodes="$N" --dataset.fps="${FPS:-30}" \
  --dataset.episode_time_s="${EPISODE_S:-30}" --dataset.reset_time_s="${RESET_S:-10}" \
  --dataset.push_to_hub=false --display_data=false --play_sounds=false \
  "$@"
