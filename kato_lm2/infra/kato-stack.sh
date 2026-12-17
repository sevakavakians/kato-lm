#!/usr/bin/env bash
# A KATO for kato_lm2, from KATO's own deployment file at a pinned version.
#   KATO_REPO=/path/to/kato kato-stack.sh up | down | wipe | status
# KATO_REPO is a checkout of sevakavakians/kato at the tag of KATO_LM2_KATO_VERSION (default 8.1.0).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
: "${KATO_REPO:?set KATO_REPO to a checkout of sevakavakians/kato}"
export KATO_LM2_KATO_VERSION="${KATO_LM2_KATO_VERSION:-8.1.0}"
export KATO_WORKERS="${KATO_WORKERS:-2}"
port="${KATO_LM2_PORT:-18000}"
tag="$(git -C "$KATO_REPO" describe --tags --exact-match 2>/dev/null || true)"
if [ "$tag" != "v$KATO_LM2_KATO_VERSION" ]; then
  echo "KATO_REPO is at '${tag:-no tag}', not v$KATO_LM2_KATO_VERSION: its deployment file may not fit the image." >&2
  exit 1
fi
compose=(docker compose -p kato_lm2 -f "$KATO_REPO/deployment/docker-compose.yml" -f "$here/kato-stack.override.yml")
case "${1:-}" in
  up)
    "${compose[@]}" up -d clickhouse qdrant redis kato
    for _ in $(seq 1 90); do
      if NO_PROXY=127.0.0.1,localhost curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
        echo "KATO $KATO_LM2_KATO_VERSION is healthy on http://127.0.0.1:$port"; exit 0
      fi
      sleep 2
    done
    echo "KATO did not become healthy" >&2; "${compose[@]}" ps; exit 1 ;;
  down) "${compose[@]}" down ;;
  wipe) "${compose[@]}" down -v ;;
  status) "${compose[@]}" ps; "${compose[@]}" images ;;
  *) echo "usage: KATO_REPO=... $0 up|down|wipe|status" >&2; exit 2 ;;
esac
