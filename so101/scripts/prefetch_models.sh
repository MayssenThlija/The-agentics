#!/usr/bin/env bash
# Keep the trained checkpoints (plus what they load at start) in ./data/hf, so
# `make policy-server MODEL=...` starts without big downloads. Runs on the PC host until every
# training has finished and its FINAL checkpoint is local (or MAX_UNTIL passes).
#   setsid nohup scripts/prefetch_models.sh > /tmp/prefetch.log 2>&1 &
# ACT/SmolVLA: every new checkpoint is pulled (small). pi0.5 (~7 GB): the first one, then the final.
set -u
cd "$(dirname "$0")/.."
set -a; . cloud/.secrets; set +a
REPOS="henrisauer/so101_act_orange henrisauer/so101_smolvla henrisauer/so101_pi05"
MAX_UNTIL=${MAX_UNTIL:-$(date -d 19:30 +%s)}
POLL_S=${POLL_S:-120}
log() { echo "$(date +%H:%M:%S) $*"; }

dl() {  # dl <repo> <revision> [allow-pattern...]  -> snapshot into ./data/hf (same cache as the server)
  docker run --rm -i -u "$(id -u):$(id -g)" --network host -e HF_TOKEN -e HF_HOME=/data/hf \
    -v "$PWD/data:/data" so101-lerobot:0.7.0 python - "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, rev, *allow = sys.argv[1:]
print(snapshot_download(repo, revision=rev or None, allow_patterns=allow or None))
PY
}
main_sha() {  # "<sha>" of main if it has a checkpoint (config.json), else empty
  curl -sf -m 30 -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/models/$1/revision/main" \
    | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["sha"] if any(s["rfilename"]=="config.json" for s in d.get("siblings",[])) else "")' 2>/dev/null
}
pods_running() {
  curl -s -m 30 -H "Content-Type: application/json" -H "Authorization: Bearer $RUNPOD_API_KEY" \
    https://api.runpod.io/graphql -d '{"query":"query { myself { pods { name desiredStatus } } }"}' \
    | python3 -c 'import json,sys; [print(p["name"]) for p in json.load(sys.stdin)["data"]["myself"]["pods"] if p["desiredStatus"]=="RUNNING"]' 2>/dev/null
}
training() {  # is the training that writes repo $1 still running?
  case $1 in
    *act_orange) docker ps --format '{{.Names}}' | grep -qx so101-act ;;
    *smolvla)    grep -qx so101-smolvla <<<"$PODS" ;;
    *pi05)       grep -qx so101-pi05 <<<"$PODS" ;;
  esac
}

# what the checkpoints load besides themselves (tokenizer only, not the 3B weights)
log "extras"
dl leo009/paligemma-3b-pt-224 "" "*.json" "*.model" >/dev/null && log "  paligemma tokenizer ok"
dl HuggingFaceTB/SmolVLM2-500M-Video-Instruct "" "*.json" "*.safetensors" "*.txt" "*.jinja" >/dev/null && log "  SmolVLM2 ok"

declare -A have final
while :; do
  PODS=$(pods_running)
  all_final=1
  for repo in $REPOS; do
    [ -n "${final[$repo]:-}" ] && continue
    sha=$(main_sha "$repo")
    if training "$repo"; then running=1; else running=0; fi
    if [ -z "$sha" ]; then all_final=0; continue; fi
    if [ "$sha" != "${have[$repo]:-}" ]; then
      if [ "$running" = 1 ] && [[ $repo == *pi05 ]] && [ -n "${have[$repo]:-}" ]; then
        :   # pi0.5 is big: skip intermediate checkpoints once one is local
      else
        log "pull $repo @ ${sha:0:8} ($([ $running = 1 ] && echo "training still running" || echo FINAL))"
        if dl "$repo" "$sha" >/dev/null; then have[$repo]=$sha; log "  done ${sha:0:8}"; else log "  !! failed, retry next round"; fi
      fi
    fi
    if [ "$running" = 0 ] && [ "${have[$repo]:-}" = "$sha" ]; then
      final[$repo]=$sha; log "FINAL $repo @ ${sha:0:8} is local"
    else
      all_final=0
    fi
  done
  [ "$all_final" = 1 ] && { log "all final checkpoints local - done"; break; }
  [ "$(date +%s)" -gt "$MAX_UNTIL" ] && { log "MAX_UNTIL reached - stopping"; break; }
  sleep "$POLL_S"
done
du -sh data/hf/hub 2>/dev/null
