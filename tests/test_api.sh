#!/usr/bin/env bash
#
# End-to-end smoke test against a running splifft-runpod container.
#
# Assumes `docker compose up` (or `docker run ...`) is already listening on
# HOST (default http://localhost:8000) with models baked in.
#
# Usage:
#   ./test.sh                       # uses test_full.flac + default model
#   ./test.sh path/to/song.wav      # custom audio
#   MODEL=other FMT=m4a ./test.sh   # override model/format
#   HOST=http://rp:8000 ./test.sh   # hit a different host

set -euo pipefail

AUDIO="${1:-tests/test_full.flac}"
MODEL="${MODEL:-bs_roformer-unwa-hyperace_v2_vocals}"
FMT="${FMT:-wav}"
HOST="${HOST:-http://localhost:8000}"
BIT_RATE="${BIT_RATE:-192000}"  # only applied for lossy formats
STEMS="${STEMS:-}"              # empty = registry default

if [[ ! -f "$AUDIO" ]]; then
    echo "error: audio file not found: $AUDIO" >&2
    exit 1
fi

pp() { if command -v jq >/dev/null 2>&1; then jq .; else python3 -m json.tool; fi; }

echo "=== liveness ==="
curl -sSf "$HOST/ping" | pp

echo
echo "=== baked models ==="
curl -sSf "$HOST/v1/models" | pp

echo
echo "=== POST /v1/infer  model=$MODEL  format=$FMT  audio=$AUDIO ($(du -h "$AUDIO" | cut -f1)) ==="

form_args=(
    -F "audio=@${AUDIO}"
    -F "model_id=${MODEL}"
    -F "format=${FMT}"
)
case "$FMT" in
    m4a|mp3|opus) form_args+=(-F "bit_rate=${BIT_RATE}") ;;
esac
if [[ -n "$STEMS" ]]; then
    form_args+=(-F "stems=${STEMS}")
fi

t0=$(date +%s)
http_code=$(curl -sS -o /tmp/splifft_resp.json -w "%{http_code}" \
    -X POST "$HOST/v1/infer" "${form_args[@]}")
t1=$(date +%s)

echo "http_code=$http_code  elapsed=$((t1 - t0))s"
pp < /tmp/splifft_resp.json

if [[ "$http_code" != "200" ]]; then
    exit 1
fi

echo
echo "=== HEAD each returned url ==="
python3 - <<'PY'
import json, subprocess
r = json.load(open('/tmp/splifft_resp.json'))
for name, info in r.get('stems', {}).items():
    url = info['url']
    h = subprocess.run(['curl', '-sSI', url], capture_output=True, text=True)
    first = h.stdout.splitlines()[0] if h.stdout else '(no response)'
    print(f"  {name}: {first}  [{info['bytes']} bytes claimed]")
PY
