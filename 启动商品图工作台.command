#!/bin/bash
set -eu
cd "$(dirname "$0")"
studio_is_ready() {
  curl --silent --fail --noproxy 127.0.0.1 --max-time 1 http://127.0.0.1:8126/api/models |
    grep -Eq '"id"[[:space:]]*:[[:space:]]*"local"'
}
if studio_is_ready; then
  open http://127.0.0.1:8126
  exit 0
fi
(
  for ((n=0;n<150;n++)); do
    if studio_is_ready; then
      open http://127.0.0.1:8126
      exit
    fi
    sleep 1
  done
) &
exec ./scripts/start.sh
