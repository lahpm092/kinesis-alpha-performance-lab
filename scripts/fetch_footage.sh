#!/bin/zsh
# Stream the SoccerTrack v2 match-117092 panoramas through a local range proxy.
# The pipeline's scene stage reads ranges on demand - nothing is stored whole.
# Usage: scripts/fetch_footage.sh   (leaves the proxy running on :8765)
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Drive file ids of the two half panoramas (3840x1906 @ 25 fps, ~6.7 GB each)
#   1st half: 1QMqmairWx_U8TCCPZ4ke56p_vkmLa1Ea
#   2nd half: 1UThd91AkBiQAogezNnJoOB4kKAz0p6IS
if ! curl -s -m 5 -r 0-0 "http://127.0.0.1:8765/1QMqmairWx_U8TCCPZ4ke56p_vkmLa1Ea" -o /dev/null; then
  python3 "$ROOT/scripts/rangeproxy.py" 8765 &
  sleep 3
fi
echo "range proxy up on :8765 - run ./klab media next"
