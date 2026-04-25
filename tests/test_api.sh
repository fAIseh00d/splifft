#!/usr/bin/env bash
#
# End-to-end smoke test against a running splifft-runpod container.
#
# Assumes `docker compose up` (or `docker run ...`) is already listening on
# HOST (default http://localhost:8000) with models baked in.
#
# Usage:
#   ./test.sh                          # uses test_full.flac + default model
#   ./test.sh path/to/song.wav         # custom audio (multipart upload)
#   MODEL=other FMT=m4a ./test.sh      # override model/format
#   HOST=http://rp:8000 ./test.sh      # hit a different host
#   RESIDUAL=1 ./test.sh               # also produce mixture - sum(stems)
#   COMPACT=1 ./test.sh                # skip silent regions to save compute
#   AUDIO_URL=https://… ./test.sh      # fetch from URL instead of upload
#   AUDIO_URL=s3://bucket/key ./test.sh # fetch from S3 (same endpoint/creds)
#   STREAM=1 ./test.sh                 # SSE: trickle progress events live

set -euo pipefail

AUDIO="${1:-tests/test_full.flac}"
MODEL="${MODEL:-bs_roformer-unwa-hyperace_v2_vocals}"
FMT="${FMT:-wav}"
HOST="${HOST:-http://localhost:8000}"
BIT_RATE="${BIT_RATE:-192000}"  # only applied for lossy formats
STEMS="${STEMS:-}"              # empty = registry default
RESIDUAL="${RESIDUAL:-0}"       # 1 to add `mixture - sum(stems)` as a stem
COMPACT="${COMPACT:-0}"         # 1 to drop silent frames before inference
AUDIO_URL="${AUDIO_URL:-}"      # http(s):// or s3://bucket/key; takes priority over $AUDIO
STREAM="${STREAM:-0}"           # 1 to consume the SSE event stream

if [[ -z "$AUDIO_URL" && ! -f "$AUDIO" ]]; then
    echo "error: audio file not found: $AUDIO (set AUDIO_URL=… to skip upload)" >&2
    exit 1
fi

pp() { if command -v jq >/dev/null 2>&1; then jq .; else python3 -m json.tool; fi; }

echo "=== liveness ==="
curl -sSf "$HOST/ping" | pp

echo
echo "=== baked models ==="
curl -sSf "$HOST/v1/models" | pp

echo
if [[ -n "$AUDIO_URL" ]]; then
    SRC_DESCR="audio_url=$AUDIO_URL"
else
    SRC_DESCR="audio=$AUDIO ($(du -h "$AUDIO" | cut -f1))"
fi
echo "=== POST /v1/infer  model=$MODEL  format=$FMT  residual=$RESIDUAL  compact=$COMPACT  stream=$STREAM  $SRC_DESCR ==="

form_args=(
    -F "model_id=${MODEL}"
    -F "format=${FMT}"
)
if [[ -n "$AUDIO_URL" ]]; then
    form_args+=(-F "audio_url=${AUDIO_URL}")
else
    form_args+=(-F "audio=@${AUDIO}")
fi
case "$FMT" in
    m4a|mp3|opus) form_args+=(-F "bit_rate=${BIT_RATE}") ;;
esac
if [[ -n "$STEMS" ]]; then
    form_args+=(-F "stems=${STEMS}")
fi
# FastAPI parses these as bools from "true"/"false"/"1"/"0".
if [[ "$RESIDUAL" == "1" || "$RESIDUAL" == "true" ]]; then
    form_args+=(-F "residual=true")
fi
if [[ "$COMPACT" == "1" || "$COMPACT" == "true" ]]; then
    form_args+=(-F "compact=true")
fi

t0=$(date +%s)
if [[ "$STREAM" == "1" || "$STREAM" == "true" ]]; then
    form_args+=(-F "stream=true")
    # `-N` disables curl's output buffering so SSE frames hit the parser as
    # they arrive. The python helper:
    #   * prints one line per event with an elapsed-time prefix
    #   * keeps progress chunk lines compact (one per N batches) so a 100k-batch
    #     job doesn't drown out the interesting events
    #   * captures the terminal `done`/`error` payload to /tmp/splifft_resp.json
    #     so the HEAD-each-url block below works unchanged
    set +e
    # NOTE: must use `-c '<script>'` rather than `- <<'PY' ... PY`. The heredoc
    # form re-binds python's stdin to the heredoc content, which steals the
    # pipe from curl and causes `curl: (23) Failure writing output...`.
    curl -sSN -X POST "$HOST/v1/infer" "${form_args[@]}" \
        | python3 -u -c '
import json, sys, time
t0 = time.time()
last_chunk_log = -1.0
final = None
for line in sys.stdin:
    line = line.rstrip("\n")
    if not line.startswith("data: "):
        continue
    ev = json.loads(line[6:])
    kind = ev.get("event", "?")
    elapsed = time.time() - t0
    rest = {k: v for k, v in ev.items() if k != "event"}
    if kind == "chunk":
        i, n = ev.get("batch_index", 0), ev.get("total_batches") or 0
        is_edge = i == 0 or (n and i == n - 1)
        if is_edge or elapsed - last_chunk_log >= 1.0:
            pct = (100.0 * (i + 1) / n) if n else 0.0
            print(f"[{elapsed:6.2f}s] chunk                {i+1}/{n}  ({pct:5.1f}%)", flush=True)
            last_chunk_log = elapsed
        continue
    summary = json.dumps(rest, separators=(",", ":"))
    if len(summary) > 160:
        summary = summary[:157] + "..."
    print(f"[{elapsed:6.2f}s] {kind:20s} {summary}", flush=True)
    if kind in ("done", "error"):
        final = rest
with open("/tmp/splifft_resp.json", "w") as f:
    json.dump(final or {}, f)
sys.exit(0 if (final and final != {} and "stems" in final) else 1)
'
    rc=$?
    set -e
    t1=$(date +%s)
    echo "stream_exit=$rc  elapsed=$((t1 - t0))s"
    if [[ "$rc" != "0" ]]; then
        exit 1
    fi
else
    http_code=$(curl -sS -o /tmp/splifft_resp.json -w "%{http_code}" \
        -X POST "$HOST/v1/infer" "${form_args[@]}")
    t1=$(date +%s)
    echo "http_code=$http_code  elapsed=$((t1 - t0))s"
    pp < /tmp/splifft_resp.json
    if [[ "$http_code" != "200" ]]; then
        exit 1
    fi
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
    s3 = info.get('s3_uri', '')
    print(f"  {name}: {first}  [{info['bytes']} bytes claimed]  {s3}")
PY
