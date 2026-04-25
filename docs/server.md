# Server

[`splifft.server`][splifft.server] ships a FastAPI app intended for [Runpod
Load-Balanced Serverless](https://docs.runpod.io/serverless/load-balancing/overview)
endpoints, but it works against any HTTP runtime that can run a uvicorn worker
with GPU access. One model lives on the GPU at a time per worker; switching
models inside a worker triggers a swap.

## Quick start

The repository ships a [`Dockerfile`](https://github.com/undef13/splifft/blob/main/Dockerfile)
and a [`docker-compose.yml`](https://github.com/undef13/splifft/blob/main/docker-compose.yml).
Build- and run-time concerns are split across two env files so build inputs
never see runtime secrets:

```sh
# 1. point compose at the model cache and pick which models to bake into the image
cat > .env <<EOF
SPLIFFT_MODEL_IDS=bs_roformer-unwa-hyperace_v2_vocals
SPLIFFT_WARMUP_MODEL=bs_roformer-unwa-hyperace_v2_vocals
EOF

# 2. provide S3 credentials separately (loaded only at runtime)
cat > .env.prod <<EOF
S3_ENDPOINT=https://s3.example.com
S3_BUCKET=my-bucket
S3_PUBKEY=...
S3_SECKEY=...
EOF

# 3. build & run
docker compose build
docker compose up
```

The server listens on `:8000`. Verify:

```sh
curl http://localhost:8000/ping
curl http://localhost:8000/v1/models
```

## Configuration

| Env var                  | Default                     | What it does                                                                                |
| ------------------------ | --------------------------- | ------------------------------------------------------------------------------------------- |
| `SPLIFFT_BAKED_MANIFEST` | `/opt/splifft/baked.json`   | Path to the baked-model manifest written at build time.                                     |
| `SPLIFFT_WARMUP_MODEL`   | (none)                      | Model id to preload at startup; trades startup time for first-request latency.              |
| `SPLIFFT_MODEL_DEVICE`   | auto                        | Override torch device for model weights (e.g. `cuda:0`).                                    |
| `SPLIFFT_IO_DEVICE`      | `cpu`                       | Where the raw audio tensor lives. CPU avoids VRAM exhaustion on long files.                 |
| `SPLIFFT_OVERRIDES`      | (none)                      | Semicolon-separated `dot.path=value` config overrides. Example: `inference.batch_size=20`.  |

S3 credentials are required: `S3_ENDPOINT`, `S3_BUCKET`, `S3_PUBKEY`,
`S3_SECKEY` (plus optional `S3_REGION`).

## Endpoints

| Method | Path           | Purpose                                                                                  |
| ------ | -------------- | ---------------------------------------------------------------------------------------- |
| GET    | `/ping`        | Health/readiness, per the [Runpod LB contract](#runpod-lb-constraints): 200 = ready, 204 = initializing (cold start). |
| GET    | `/v1/models`   | List baked models and the currently-loaded id.                                           |
| POST   | `/v1/infer`    | Separation; multipart form, returns JSON or SSE.                                         |
| GET    | `/docs`        | Auto-generated OpenAPI UI.                                                               |

`/ping` returns `204 No Content` until the configured `SPLIFFT_WARMUP_MODEL`
finishes preloading; once ready, it switches to `200 OK` with
`{"status": "ok"}`. If no warmup model is set, `/ping` returns 200 immediately
— but in production you almost always want a warmup so Runpod's cold-start
measurement and the first request's latency both reflect a primed worker.

## Request fields for `/v1/infer`

Multipart form. `audio` and `audio_url` are mutually exclusive; exactly one is
required.

| Field       | Notes                                                                                                                                        |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `audio`     | Multipart file upload.                                                                                                                       |
| `audio_url` | `http(s)://...` (fetched via `httpx`) or `s3://bucket/key` (fetched via boto3 with the same credentials/endpoint as outputs, any bucket).    |
| `model_id`  | Must be one of the baked ids; otherwise 422.                                                                                                 |
| `format`    | `wav` (default), `flac`, `m4a`, `mp3`, `opus`.                                                                                               |
| `bit_rate`  | Only applied for lossy formats (`m4a`/`mp3`/`opus`).                                                                                         |
| `bit_depth` | WAV only. One of 16/24/32; defaults to source depth (16 for lossy/float).                                                                    |
| `stems`     | Comma-separated subset of stems to encode. Default = all produced.                                                                           |
| `path`      | S3 key prefix for outputs. Random UUID if omitted.                                                                                           |
| `residual`  | When `true`, derives `mixture - sum(model_outputs)` via [`core.derive_stems`][splifft.core.derive_stems] and adds it as a stem named `residual`. |
| `compact`   | When `true`, drops near-silent frames before inference and re-scatters after; large speedup on sparse audio.                                 |
| `stream`    | When `true`, response is `text/event-stream` (SSE) instead of buffered JSON.                                                                 |

!!! note "Mono inputs"
    Mono sources are decoded as mono and channel-duplicated (not ffmpeg-upmixed)
    before model ingest, then collapsed back to mono on output. This avoids the
    −3 dB attenuation that ffmpeg's mono→stereo pan introduces.

## Buffered response

`Content-Type: application/json`. Each output stem carries both a bare HTTP
`url` (handy for dev/debug against a public bucket) and an `s3_uri` (canonical
reference for private buckets).

```json
{
  "job_id": "abc123",
  "model_id": "bs_roformer-unwa-hyperace_v2_vocals",
  "format": "wav",
  "sample_rate": 44100,
  "bit_depth": 16,
  "stems": {
    "vocals":   { "url": "...", "s3_uri": "s3://bucket/abc123/vocals.wav",   "bytes": 1234 },
    "residual": { "url": "...", "s3_uri": "s3://bucket/abc123/residual.wav", "bytes": 1234 }
  },
  "timings_s": { "inference": 23.37, "encode_upload": 1.93, "total": 25.30, "rtf": 0.107 },
  "compaction": { "kept_frames": 2159, "total_frames": 2734 }
}
```

## Streaming response (SSE)

With `stream=true`, the same workflow yields lifecycle events one at a time as
SSE frames (`data: <json>\n\n`). Most CDNs and reverse proxies (nginx,
Cloudflare, AWS LB) auto-disable response buffering when they see
`text/event-stream`, which is what keeps the connection warm during
multi-minute inferences.

| `event`              | When                                                               | Notable fields                                                                                       |
| -------------------- | ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| `received`           | Once, at request start                                             | `req_id`, `model_id`, `src`, `bytes`, `codec`, `duration_s`, `sample_rate`, `channels`               |
| `loading_engine`     | Before engine acquire                                              | `model_id`                                                                                           |
| `engine_ready`       | Engine acquired (after model swap if needed)                       | `model_id`                                                                                           |
| `stage_started`      | Each pipeline stage (`normalize`, `compact`, `stitch`, ...)        | `stage`, `total_batches` (if known)                                                                  |
| `chunk`              | Each batch finished                                                | `batch_index`, `total_batches`                                                                       |
| `compaction`         | If `compact=true`                                                  | `kept_frames`, `total_frames`                                                                        |
| `stage_completed`    | After each stage                                                   | `stage`                                                                                              |
| `inference_complete` | After GPU work, before encode                                      | `wall_s`, `audio_s`, `rtf`                                                                           |
| `encoding`           | Encode/upload phase begins                                         | `stems`                                                                                              |
| `stem_uploaded`      | One per stem, as each S3 PUT lands (parallelized)                  | `name`, `url`, `s3_uri`, `bytes`                                                                     |
| `done`               | Terminal success; payload identical to buffered response           | (full payload)                                                                                       |
| `error`              | Terminal failure mid-stream                                        | `code`, `message`, optional details                                                                  |

## Cancellation

When the client disconnects, the bridge signals a
[`CancelToken`][splifft.inference.CancelToken]. The engine checks it between
batches and raises [`InferenceCancelled`][splifft.inference.InferenceCancelled];
the GPU is released at the next batch boundary (CUDA kernels can't be
preempted mid-flight, so one batch is the floor). Container logs show:

```
INFO:     cancel signalled; waiting for producer to exit at next batch
INFO:     producer exited after cancel in 1.84s
```

The buffered (non-streaming) path does not detect disconnects until response
time — Starlette has nothing to write before then. Use `stream=true` for any
job long enough that mid-flight cancel matters.

## End-to-end smoke test

[`tests/test_api.sh`](https://github.com/undef13/splifft/blob/main/tests/test_api.sh)
drives the full flow:

```sh
./tests/test_api.sh path/to/song.flac
STREAM=1 ./tests/test_api.sh path/to/song.flac          # live SSE feed
RESIDUAL=1 ./tests/test_api.sh path/to/song.flac        # also produce mixture - sum(stems)
COMPACT=1 ./tests/test_api.sh path/to/song.flac         # skip silent regions
AUDIO_URL=s3://bucket/key STREAM=1 ./tests/test_api.sh  # fetch from S3 + stream
```

The `STREAM=1` mode pretty-prints each event with an elapsed-time prefix,
throttles `chunk` events (first/last + ~1 per second) to keep output readable,
and captures the terminal `done` payload to `/tmp/splifft_resp.json`.

## Runpod LB constraints

The platform imposes hard limits worth knowing before you tune anything else
(verified against the [Runpod docs](https://docs.runpod.io/serverless/load-balancing/overview)):

| Limit                | Value     | Implication                                                                                                                                  |
| -------------------- | --------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Health probe         | `/ping`   | 200 = healthy, 204 = initializing (cold start, no routing yet), other = unhealthy (evict). Cold-start time = first 204 → first 200.          |
| Request timeout      | 2 min     | If no worker is available within 2 minutes, the LB rejects the client.                                                                       |
| Processing timeout   | 5.5 min   | Hard ceiling on a single request's lifetime — including SSE.                                                                                 |
| Payload limit        | 30 MB     | Both directions. Hard ceiling on multipart `audio` uploads and on response bodies.                                                           |

Practical consequences:

- **Use `audio_url` for any non-trivial input.** A 4-minute lossless music file
  is already over 30 MB; multipart uploads are essentially a dev-only path.
  Production callers should pre-stage inputs to S3 and pass `s3://bucket/key`,
  or expose them via HTTPS for `audio_url=https://...`.
- **The 5.5 min processing ceiling applies to streaming too.** SSE keeps the
  link warm against idle timeouts but does not bypass the absolute lifetime
  cap. Jobs longer than that need Runpod Standard Serverless (queue-based
  `/run` + `/status` polling), not Load-Balanced.
- **Always set `SPLIFFT_WARMUP_MODEL`.** Otherwise `/ping` returns 200 the
  moment the process binds the port, Runpod records a cold-start time near
  zero, and the actual model-load cost (5–10 s) lands on the first request
  instead.
- **Outputs go to S3, not the response body.** The `stems` map carries S3
  references; the JSON response itself stays well under the 30 MB cap even
  for many-stem outputs.

## API reference

Full type signatures and helpers: [`splifft.server`](api/server.md).
