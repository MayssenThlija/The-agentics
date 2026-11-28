#!/usr/bin/env bash
# Container entrypoint: make sure the writable dirs exist for whatever UID we run as.
set -e
export HOME="${HOME:-/data/home}"
[ "$HOME" = "/" ] && export HOME=/data/home
export USER="${USER:-so101}"   # torch inductor/getpass need a name even without a passwd entry
mkdir -p "$HOME" "$HF_HOME" "$HF_LEROBOT_CALIBRATION" "$XDG_CACHE_HOME" 2>/dev/null || true
exec "$@"
