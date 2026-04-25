"""FastAPI server for Runpod Load-Balanced serverless endpoints.

Serves models baked into the image at build time. Never reads the full registry
and never fetches from the network at runtime: `/v1/infer` either finds the
requested model in the baked manifest or fails closed with 422.

Concurrency: one request at a time per worker (pair with uvicorn
`--limit-concurrency 1`). Runpod LB handles fan-out across workers.

GPU policy: at most one `InferenceEngine` resident at a time. A request for a
different `model_id` evicts the current engine before loading the new one.

Inputs may be sent as a multipart `audio` upload or referenced via `audio_url`
(http(s):// or s3://bucket/key). Outputs are uploaded to S3 (credentials from
env); each stem in the response carries both `url` (handy for dev/debug against
a public bucket) and `s3_uri` (the canonical reference for private buckets).
"""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import json
import logging
import os
import re
import struct
import time
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import boto3
import httpx
import numpy as np
import torch
from botocore.config import Config as BotoConfig
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from torchcodec.decoders import AudioDecoder
from torchcodec.encoders import AudioEncoder

from . import core
from . import types as t
from .config import SubtractConfig, SumConfig
from .inference import (
    CancelToken,
    ChunkProcessed,
    CompactionStats,
    InferenceCancelled,
    InferenceEngine,
    InferenceOutput,
    Stage,
)

# Uvicorn only configures its own ("uvicorn", "uvicorn.error", "uvicorn.access")
# loggers; any other logger propagates to root, which has no handler, so its
# messages vanish. Install a handler on the "splifft" logger root (so every
# splifft.* module benefits) with uvicorn-compatible formatting. `propagate`
# is disabled to avoid duplicate lines if root ever gets a handler.
_splifft_root = logging.getLogger("splifft")
if not _splifft_root.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
    _splifft_root.addHandler(_h)
    _splifft_root.setLevel(logging.INFO)
    _splifft_root.propagate = False

logger = logging.getLogger(__name__)

ALLOWED_FORMATS = ("wav", "flac", "m4a", "mp3", "opus")
ALLOWED_BIT_DEPTHS = (16, 24, 32)

# torchcodec `to_tensor` accepts libav format names (not file extensions).
# `ipod` is the libav muxer for iTunes-compatible MP4/M4A with AAC audio.
_FMT_TO_TC_NAME = {"flac": "flac", "m4a": "ipod", "mp3": "mp3", "opus": "opus"}
_CONTENT_TYPES = {
    "wav": "audio/wav",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
}
# libav `sample_format` (from decoder metadata) -> source PCM bit depth.
# Lossy/float formats fall back to 16-bit for WAV output.
_SRC_FMT_TO_BITS = {"s16": 16, "s16p": 16, "s24": 24, "s24p": 24, "s32": 32, "s32p": 32}

# Allow a-z, A-Z, 0-9, dot, underscore, dash, slash. No leading slash, no "..",
# no empty segments. Keeps S3 keys tame without being paranoid.
_PATH_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")


# ---------------------------------------------------------------------------
# Baked manifest
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BakedModel:
    id: str
    config_path: Path
    checkpoint_path: Path
    metadata: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class BakedManifest:
    models: dict[str, BakedModel]

    @classmethod
    def from_file(cls, path: Path) -> BakedManifest:
        raw = json.loads(path.read_text())
        models = {
            mid: BakedModel(
                id=mid,
                config_path=Path(entry["config_path"]),
                checkpoint_path=Path(entry["checkpoint_path"]),
                metadata=entry.get("metadata", {}),
            )
            for mid, entry in raw["models"].items()
        }
        if not models:
            raise RuntimeError(f"baked manifest at {path} has no models")
        for m in models.values():
            if not m.config_path.exists() or not m.checkpoint_path.exists():
                raise RuntimeError(
                    f"baked model {m.id!r} references missing files "
                    f"(config={m.config_path}, checkpoint={m.checkpoint_path})"
                )
        return cls(models=models)


# ---------------------------------------------------------------------------
# Engine pool: one model on GPU at a time
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RuntimeTuning:
    """Per-worker perf knobs read from env, applied on every engine load.

    `io_device` defaults to "cpu" — crucial for long-file inference because
    keeping the raw audio tensor off the GPU avoids VRAM exhaustion (easy OOM
    on a 2-hour movie otherwise). `model_device` defaults to engine auto-pick
    (cuda if available).
    """

    model_device: str | None = None
    io_device: str | None = "cpu"
    overrides: tuple[str, ...] = ()

    @classmethod
    def from_env(cls) -> RuntimeTuning:
        raw_overrides = os.environ.get("SPLIFFT_OVERRIDES", "")
        overrides = tuple(o.strip() for o in raw_overrides.split(";") if o.strip())
        return cls(
            model_device=os.environ.get("SPLIFFT_MODEL_DEVICE") or None,
            io_device=os.environ.get("SPLIFFT_IO_DEVICE") or "cpu",
            overrides=overrides,
        )


class EnginePool:
    """One model resident on GPU; `use()` serializes the whole inference window.

    The pool's lock is held from the moment a request claims an engine until
    the request is done with it. That both protects the swap step *and*
    prevents two concurrent requests from stomping on a single engine's CUDA
    state. Runpod LB is the thing that actually fans out across workers.
    """

    def __init__(self, manifest: BakedManifest, tuning: RuntimeTuning) -> None:
        self._manifest = manifest
        self._tuning = tuning
        self._engine: InferenceEngine | None = None
        self._loaded_id: str | None = None
        self._lock = asyncio.Lock()

    @property
    def loaded_id(self) -> str | None:
        return self._loaded_id

    @asynccontextmanager
    async def use(self, model_id: str) -> AsyncIterator[InferenceEngine]:
        async with self._lock:
            if self._loaded_id != model_id or self._engine is None:
                await run_in_threadpool(self._swap, model_id)
            assert self._engine is not None
            yield self._engine

    async def preload(self, model_id: str) -> None:
        """Load a model's weights onto GPU before the first request.

        Doesn't run a forward pass: empirically the cudnn/allocator/plan-cache
        costs remaining after weight load still mostly hit on the first real
        request, so spending startup time on a synthetic pass buys little.
        Preloading weights alone still shaves the ~5-10 s load step off the
        first request's latency.
        """
        async with self._lock:
            if self._loaded_id != model_id or self._engine is None:
                await run_in_threadpool(self._swap, model_id)

    def _swap(self, model_id: str) -> None:
        if self._engine is not None:
            logger.info("evicting model %r from GPU", self._loaded_id)
            self._engine = None
            self._loaded_id = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        baked = self._manifest.models[model_id]
        logger.info(
            "loading model %r (model_dev=%s io_dev=%s overrides=%s)",
            model_id,
            self._tuning.model_device or "auto",
            self._tuning.io_device or "auto",
            list(self._tuning.overrides) or "none",
        )
        self._engine = InferenceEngine.from_pretrained(
            config=baked.config_path,
            checkpoint_path=baked.checkpoint_path,
            model_device=self._tuning.model_device,
            io_device=self._tuning.io_device,
            overrides=self._tuning.overrides,
        )
        self._loaded_id = model_id


# ---------------------------------------------------------------------------
# S3 uploader (public bucket, bare URLs)
# ---------------------------------------------------------------------------


class S3Uploader:
    def __init__(self) -> None:
        try:
            self.endpoint = os.environ["S3_ENDPOINT"].rstrip("/")
            self.bucket = os.environ["S3_BUCKET"]
            access_key = os.environ["S3_PUBKEY"]
            secret_key = os.environ["S3_SECKEY"]
        except KeyError as e:
            raise RuntimeError(f"missing required S3 env var: {e.args[0]}") from e
        self.client = boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=os.environ.get("S3_REGION", "us-east-1"),
            config=BotoConfig(s3={"addressing_style": "path"}),
        )

    def put(self, key: str, body: bytes, content_type: str) -> str:
        self.client.put_object(
            Bucket=self.bucket, Key=key, Body=body, ContentType=content_type
        )
        return f"{self.endpoint}/{self.bucket}/{key}"

    def get(self, bucket: str, key: str) -> bytes:
        obj = self.client.get_object(Bucket=bucket, Key=key)
        return obj["Body"].read()

    def s3_uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SourceInfo:
    bit_depth: int | None  # None for lossy/float input
    sample_rate: int | None
    num_channels: int | None
    duration_s: float | None
    codec: str | None


def _inspect_source(audio_bytes: bytes) -> SourceInfo:
    """Read just the header to learn about the uploaded audio (cheap: ~9 ms)."""
    try:
        m = AudioDecoder(source=audio_bytes).metadata
        fmt = (m.sample_format or "").lower()
        return SourceInfo(
            bit_depth=_SRC_FMT_TO_BITS.get(fmt),
            sample_rate=int(m.sample_rate) if m.sample_rate else None,
            num_channels=int(m.num_channels) if m.num_channels else None,
            duration_s=float(m.duration_seconds) if m.duration_seconds else None,
            codec=m.codec or None,
        )
    except Exception:
        return SourceInfo(None, None, None, None, None)


def _encode_wav_pcm(samples: torch.Tensor, sample_rate: int, bit_depth: int) -> bytes:
    """Encode (C, N) float samples to RIFF WAV at the requested integer bit depth.

    torchcodec's AudioEncoder hard-codes WAV to 16-bit; we do it ourselves so we
    can preserve 24-bit and 32-bit source depth.
    """
    if bit_depth not in ALLOWED_BIT_DEPTHS:
        raise ValueError(f"bit_depth must be one of {ALLOWED_BIT_DEPTHS}, got {bit_depth}")
    if samples.dim() != 2:
        raise ValueError(f"expected (channels, samples) tensor, got shape {tuple(samples.shape)}")

    data = samples.detach().to(torch.float32).cpu().clamp_(-1.0, 1.0)
    # (C, N) -> (N, C) interleaved
    interleaved = data.transpose(0, 1).contiguous().numpy()
    num_channels = interleaved.shape[1]

    if bit_depth == 16:
        scaled = np.rint(interleaved * 32767.0).astype("<i2")
        pcm = scaled.tobytes()
        bytes_per_sample = 2
    elif bit_depth == 32:
        scaled = np.rint(interleaved * 2147483647.0).astype("<i4")
        pcm = scaled.tobytes()
        bytes_per_sample = 4
    else:  # 24-bit: pack low 3 bytes of int32 little-endian
        scaled = np.rint(interleaved * 8388607.0).astype("<i4")
        packed = scaled.view(np.uint8).reshape(-1, 4)[:, :3]
        pcm = packed.tobytes()
        bytes_per_sample = 3

    block_align = num_channels * bytes_per_sample
    byte_rate = sample_rate * block_align
    data_size = len(pcm)
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,  # PCM fmt chunk size
        1,   # PCM format
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bit_depth,
    )
    data_chunk_header = struct.pack("<4sI", b"data", data_size)
    riff_size = 4 + len(fmt_chunk) + len(data_chunk_header) + data_size
    header = struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE")
    return header + fmt_chunk + data_chunk_header + pcm


def _encode_via_torchcodec(
    samples: torch.Tensor, sample_rate: int, fmt: str, bit_rate: int | None
) -> bytes:
    tc_name = _FMT_TO_TC_NAME[fmt]
    enc = AudioEncoder(samples=samples.detach().cpu().to(torch.float32), sample_rate=sample_rate)
    kwargs: dict[str, int] = {}
    if bit_rate is not None:
        kwargs["bit_rate"] = bit_rate
    out = enc.to_tensor(format=tc_name, **kwargs)
    return out.numpy().tobytes()


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_path(path: str) -> str:
    cleaned = path.strip().strip("/")
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail={"code": "bad_path", "message": "path is empty after trimming"},
        )
    if ".." in cleaned.split("/") or not _PATH_RE.match(cleaned):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "bad_path",
                "message": "path may only contain [A-Za-z0-9._-/], no empty segments, no '..'",
            },
        )
    return cleaned


def _parse_stems(stems: str | None) -> list[str] | None:
    if not stems:
        return None
    parsed = [s.strip() for s in stems.split(",") if s.strip()]
    return parsed or None


def _parse_audio_url(url: str) -> tuple[str, tuple[str, str] | str]:
    """Parse `audio_url` into ("s3", (bucket, key)) or ("http", url).

    Accepted shapes:
      * `s3://bucket/key/path.flac`           — fetched via boto3 (same endpoint, any bucket).
      * `http://host/...` / `https://host/...` — fetched via urllib (presigned URLs, CDNs, etc.).
    """
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme == "s3":
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
        if not bucket or not key:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "bad_audio_url",
                    "message": "audio_url must look like s3://bucket/key/path",
                },
            )
        return "s3", (bucket, key)
    if scheme in ("http", "https"):
        return "http", url
    raise HTTPException(
        status_code=422,
        detail={
            "code": "bad_audio_url",
            "message": "audio_url scheme must be one of http, https, s3",
        },
    )


def _sse_pack(event: dict[str, Any]) -> bytes:
    """Encode an event dict as an SSE `data:` frame.

    SSE is preferred over plain NDJSON here because most CDNs / reverse
    proxies (nginx, Cloudflare, AWS LB) recognize `text/event-stream` and
    disable response buffering automatically — exactly what we need to keep
    the connection warm during multi-minute inferences.
    """
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n".encode()


async def _bridge_engine_stream(
    engine: InferenceEngine,
    mixture: Any,
    *,
    compact: bool,
    extra_rules: dict[str, Any] | None,
) -> AsyncIterator[Any]:
    """Run `engine.stream(...)` (sync generator, GPU-bound) on a worker thread
    and re-yield its events on the event loop. Lets us trickle progress out to
    SSE clients while the GPU is busy.

    Cooperative cancel: a `CancelToken` is created per-run and signalled in the
    `finally` block. If the consumer goes away (client disconnect → CancelledError
    on `await queue.get()` → `finally` fires), the producer thread sees the token
    set at the next batch boundary and raises `InferenceCancelled`. We swallow
    that exception so the cancel path looks like a clean shutdown to the awaiter.
    Worst-case GPU latency on cancel is one batch (engine.stream has no kernel-
    level interrupt; CUDA kernels can't be preempted mid-flight).
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    SENTINEL = object()
    cancel = CancelToken()

    def _producer() -> None:
        try:
            for event in engine.stream(
                mixture,
                compact=compact,
                extra_derived_stems=extra_rules,
                cancel=cancel,
            ):
                loop.call_soon_threadsafe(queue.put_nowait, event)
        except InferenceCancelled:
            pass  # cancel is the consumer's request; no need to surface
        except BaseException as e:
            loop.call_soon_threadsafe(queue.put_nowait, e)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, SENTINEL)

    fut = loop.run_in_executor(None, _producer)
    try:
        while True:
            item = await queue.get()
            if item is SENTINEL:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        # `fut.done()` distinguishes natural drain (producer already finished,
        # cancel is a no-op) from teardown mid-run (consumer went away, signal
        # the worker to exit at the next batch boundary). Logging only in the
        # latter case lets you confirm from container logs whether disconnects
        # are actually reaching the handler.
        if not fut.done():
            t0 = time.perf_counter()
            cancel.cancel()
            logger.info("cancel signalled; waiting for producer to exit at next batch")
            await fut
            logger.info("producer exited after cancel in %.2fs", time.perf_counter() - t0)
        else:
            await fut


async def _fetch_url(url: str, *, timeout: float = 600.0) -> bytes:
    """Download an http(s) URL into memory. Async (no threadpool needed)."""
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            r = await client.get(url, headers={"User-Agent": "splifft/1"})
            r.raise_for_status()
            return r.content
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "fetch_failed",
                "message": f"audio_url returned HTTP {e.response.status_code}",
            },
        ) from e
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=422,
            detail={"code": "fetch_failed", "message": f"audio_url unreachable: {e}"},
        ) from e


# ---------------------------------------------------------------------------
# FastAPI app factory
# ---------------------------------------------------------------------------


def create_app() -> FastAPI:
    manifest_path = Path(os.environ.get("SPLIFFT_BAKED_MANIFEST", "/opt/splifft/baked.json"))
    manifest = BakedManifest.from_file(manifest_path)
    tuning = RuntimeTuning.from_env()
    pool = EnginePool(manifest, tuning)
    uploader = S3Uploader()

    warmup_id = os.environ.get("SPLIFFT_WARMUP_MODEL") or None
    if warmup_id and warmup_id not in manifest.models:
        raise RuntimeError(
            f"SPLIFFT_WARMUP_MODEL={warmup_id!r} is not in the baked manifest "
            f"(available: {sorted(manifest.models)})"
        )
    state = {"ready": warmup_id is None}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if torch.cuda.is_available():
            d = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(d)
            logger.info(
                "GPU: %s (cap=%s) | mem %.1f / %.1f GB free | torch=%s",
                torch.cuda.get_device_name(d),
                torch.cuda.get_device_capability(d),
                free / 1e9, total / 1e9, torch.__version__,
            )
        else:
            logger.warning("no CUDA device available; inference will run on CPU")
        logger.info(
            "baked models: %d (%s)",
            len(manifest.models), ", ".join(sorted(manifest.models)),
        )
        logger.info(
            "tuning: model_device=%s io_device=%s overrides=%s | PYTORCH_CUDA_ALLOC_CONF=%s",
            tuning.model_device or "auto",
            tuning.io_device or "auto",
            list(tuning.overrides) or "none",
            os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(unset)"),
        )
        if warmup_id is not None:
            logger.info("preloading weights for model %r", warmup_id)
            t0 = time.perf_counter()
            await pool.preload(warmup_id)
            logger.info("preload complete: %.2fs", time.perf_counter() - t0)
            state["ready"] = True
        yield

    app = FastAPI(
        title="splifft", version="1", docs_url="/docs", redoc_url=None, lifespan=lifespan
    )

    @app.get("/ping")
    async def ping() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> dict[str, bool]:
        if not state["ready"]:
            raise HTTPException(status_code=503, detail="not ready")
        return {"ready": True}

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "models": [
                {"id": m.id, **m.metadata} for m in manifest.models.values()
            ],
            "currently_loaded": pool.loaded_id,
        }

    async def _workflow(
        *,
        audio_bytes: bytes,
        source_descr: str,
        model_id: str,
        format: str,
        bit_rate: int | None,
        bit_depth: int | None,
        requested_stems: list[str] | None,
        key_prefix: str,
        residual: bool,
        compact: bool,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run the full inference + encode + upload pipeline, yielding lifecycle
        events. The terminal event is `{"event": "done", **result}` on success
        or `{"event": "error", ...}` on failure. Both buffered and streaming
        responses drain this same generator.
        """
        req_id = uuid.uuid4().hex[:8]
        t_start = time.perf_counter()
        src = _inspect_source(audio_bytes)
        wav_bits = bit_depth or src.bit_depth or 16

        logger.info(
            "[req %s] inbound model=%s src=%s size=%.2fMB codec=%s "
            "dur=%s sr=%s ch=%s src_bits=%s out_fmt=%s residual=%s compact=%s",
            req_id, model_id, source_descr,
            len(audio_bytes) / 1e6,
            src.codec or "?",
            f"{src.duration_s:.2f}s" if src.duration_s else "?",
            src.sample_rate or "?",
            src.num_channels or "?",
            src.bit_depth or "?",
            format, residual, compact,
        )
        yield {
            "event": "received",
            "req_id": req_id,
            "model_id": model_id,
            "src": source_descr,
            "bytes": len(audio_bytes),
            "codec": src.codec,
            "duration_s": src.duration_s,
            "sample_rate": src.sample_rate,
            "channels": src.num_channels,
            "src_bit_depth": src.bit_depth,
            "format": format,
            "residual": residual,
            "compact": compact,
        }

        yield {"event": "loading_engine", "model_id": model_id}
        t_infer = time.perf_counter()
        compaction_stats: CompactionStats | None = None
        outputs: dict[str, torch.Tensor]
        sample_rate: int
        async with pool.use(model_id) as engine:
            yield {"event": "engine_ready", "model_id": model_id}
            # ffmpeg's mono->stereo upmix applies -3 dB per channel; decode
            # mono ourselves and duplicate so the engine sees the source level.
            engine_sr = engine.config.audio_io.target_sample_rate
            force_ch = engine.config.audio_io.force_channels
            engine_input: Any = audio_bytes
            if src.num_channels == 1 and force_ch == 2:
                mono = AudioDecoder(
                    source=audio_bytes, sample_rate=engine_sr, num_channels=1
                ).get_all_samples().data
                stereo = mono.repeat(2, 1)
                engine_input = core.Audio(
                    data=t.RawAudioTensor(stereo), sample_rate=engine_sr
                )

            extra_rules: dict[str, Any] | None = None
            if residual:
                model_outs = tuple(engine.output_stem_names)
                extra_rules = {
                    "_residual_sum": SumConfig(operation="sum", stem_names=model_outs),
                    "residual": SubtractConfig(
                        operation="subtract", stem_name="mixture", by_stem_name="_residual_sum"
                    ),
                }

            result: InferenceOutput | None = None
            async for ev in _bridge_engine_stream(
                engine, engine_input, compact=compact, extra_rules=extra_rules
            ):
                if isinstance(ev, Stage.Started):
                    yield {
                        "event": "stage_started",
                        "stage": ev.stage,
                        "total_batches": ev.total_batches,
                    }
                elif isinstance(ev, ChunkProcessed):
                    yield {
                        "event": "chunk",
                        "batch_index": ev.batch_index,
                        "total_batches": ev.total_batches,
                    }
                elif isinstance(ev, CompactionStats):
                    compaction_stats = ev
                    yield {
                        "event": "compaction",
                        "kept_frames": ev.kept_frames,
                        "total_frames": ev.total_frames,
                    }
                elif isinstance(ev, Stage.Completed):
                    yield {"event": "stage_completed", "stage": ev.stage}
                elif isinstance(ev, InferenceOutput):
                    result = ev

            if result is None:
                yield {
                    "event": "error",
                    "code": "no_output",
                    "message": "inference stream produced no output",
                }
                return
            outputs = dict(result.outputs)
            sample_rate = int(result.sample_rate)

        infer_s = time.perf_counter() - t_infer
        if compaction_stats is not None:
            kept, total = compaction_stats.kept_frames, compaction_stats.total_frames
            ratio = (kept / total) if total else 0.0
            logger.info(
                "[req %s] compaction: kept %d / %d frames (%.1f%%)",
                req_id, kept, total, ratio * 100,
            )

        if src.duration_s and src.duration_s > 0:
            audio_s = src.duration_s
        else:
            first_stem = next(iter(outputs.values()))
            audio_s = float(first_stem.shape[-1]) / sample_rate if sample_rate else 0.0
        rtf = infer_s / audio_s if audio_s > 0 else float("inf")
        speedup = (1.0 / rtf) if rtf > 0 else 0.0
        logger.info(
            "[req %s] inference: wall=%.2fs audio=%.2fs RTF=%.3f (%.2fx realtime)",
            req_id, infer_s, audio_s, rtf, speedup,
        )
        yield {
            "event": "inference_complete",
            "wall_s": round(infer_s, 3),
            "audio_s": round(audio_s, 3),
            "rtf": round(rtf, 4) if rtf != float("inf") else None,
        }

        if residual:
            outputs.pop("_residual_sum", None)

        available = list(outputs.keys())
        requested = requested_stems if requested_stems is not None else available
        missing = [s for s in requested if s not in outputs]
        if missing:
            yield {
                "event": "error",
                "code": "unknown_stem",
                "message": f"requested stems not produced by model: {missing}",
                "available": available,
            }
            return

        def _encode_and_upload(name: str, tensor: torch.Tensor) -> tuple[str, str, str, int]:
            if src.num_channels == 1 and tensor.shape[0] > 1:
                tensor = tensor.mean(dim=0, keepdim=True)
            if format == "wav":
                body = _encode_wav_pcm(tensor, sample_rate, wav_bits)
            else:
                body = _encode_via_torchcodec(tensor, sample_rate, format, bit_rate)
            key = f"{key_prefix}/{name}.{format}"
            url = uploader.put(key, body, _CONTENT_TYPES[format])
            return name, url, uploader.s3_uri(key), len(body)

        yield {"event": "encoding", "stems": list(requested)}
        t_encode = time.perf_counter()
        results: dict[str, dict[str, Any]] = {}
        # `as_completed` lets us trickle "stem_uploaded" events out as each
        # stem finishes (encode+S3 PUT are independent across stems).
        tasks = [
            asyncio.create_task(run_in_threadpool(_encode_and_upload, n, outputs[n]))
            for n in requested
        ]
        for fut in asyncio.as_completed(tasks):
            stem_name, url, s3_uri, size = await fut
            results[stem_name] = {"url": url, "s3_uri": s3_uri, "bytes": size}
            yield {
                "event": "stem_uploaded",
                "name": stem_name,
                "url": url,
                "s3_uri": s3_uri,
                "bytes": size,
            }
        encode_s = time.perf_counter() - t_encode
        total_s = time.perf_counter() - t_start
        total_bytes = sum(r["bytes"] for r in results.values())
        logger.info(
            "[req %s] done: encode+upload=%.2fs total=%.2fs stems=%d out=%.2fMB",
            req_id, encode_s, total_s, len(results), total_bytes / 1e6,
        )

        payload: dict[str, Any] = {
            "job_id": key_prefix,
            "model_id": model_id,
            "format": format,
            "sample_rate": sample_rate,
            "stems": results,
            "timings_s": {
                "inference": round(infer_s, 3),
                "encode_upload": round(encode_s, 3),
                "total": round(total_s, 3),
                "rtf": round(rtf, 4) if rtf != float("inf") else None,
            },
        }
        if format == "wav":
            payload["bit_depth"] = wav_bits
        elif format == "flac":
            payload["bit_depth"] = 24
        if compaction_stats is not None:
            payload["compaction"] = {
                "kept_frames": compaction_stats.kept_frames,
                "total_frames": compaction_stats.total_frames,
            }
        yield {"event": "done", **payload}

    @app.post("/v1/infer")
    async def infer(
        audio: UploadFile | None = File(None),
        audio_url: str | None = Form(None),
        model_id: str = Form(...),
        format: str = Form("wav"),
        bit_rate: int | None = Form(None),
        bit_depth: int | None = Form(None),
        stems: str | None = Form(None),
        path: str | None = Form(None),
        residual: bool = Form(False),
        compact: bool = Form(False),
        stream: bool = Form(False),
    ) -> Any:
        # Early-fail validation: anything that can be checked without doing
        # real work raises a normal 422 before we commit to a response shape.
        if (audio is None) == (audio_url is None):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "bad_input",
                    "message": "provide exactly one of `audio` (multipart upload) or "
                               "`audio_url` (http(s)://... or s3://bucket/key)",
                },
            )
        if model_id not in manifest.models:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "unknown_model",
                    "message": f"model_id {model_id!r} is not baked",
                    "details": {"available": sorted(manifest.models)},
                },
            )
        if format not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "bad_format",
                    "message": f"format must be one of {list(ALLOWED_FORMATS)}",
                },
            )
        if bit_depth is not None and bit_depth not in ALLOWED_BIT_DEPTHS:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "bad_bit_depth",
                    "message": f"bit_depth must be one of {list(ALLOWED_BIT_DEPTHS)}",
                },
            )
        key_prefix = _validate_path(path) if path else uuid.uuid4().hex
        requested_stems = _parse_stems(stems)

        # Resolve input bytes here (not in the workflow) so URL/S3 fetch
        # failures and empty-input both surface as clean 422s instead of
        # mid-stream error events.
        if audio is not None:
            audio_bytes = await audio.read()
            source_descr = audio.filename or "(upload)"
        else:
            assert audio_url is not None  # narrowed by the XOR check
            kind, target = _parse_audio_url(audio_url)
            if kind == "s3":
                bucket, key = target  # type: ignore[misc]
                audio_bytes = await run_in_threadpool(uploader.get, bucket, key)
            else:
                audio_bytes = await _fetch_url(target)  # type: ignore[arg-type]
            source_descr = audio_url
        if not audio_bytes:
            raise HTTPException(
                status_code=422,
                detail={"code": "empty_audio", "message": "input audio is empty"},
            )

        gen = _workflow(
            audio_bytes=audio_bytes,
            source_descr=source_descr,
            model_id=model_id,
            format=format,
            bit_rate=bit_rate,
            bit_depth=bit_depth,
            requested_stems=requested_stems,
            key_prefix=key_prefix,
            residual=residual,
            compact=compact,
        )

        if stream:
            async def _sse() -> AsyncIterator[bytes]:
                async for ev in gen:
                    yield _sse_pack(ev)
            return StreamingResponse(
                _sse(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        final: dict[str, Any] | None = None
        async for ev in gen:
            kind = ev.get("event")
            if kind == "error":
                raise HTTPException(
                    status_code=422,
                    detail={k: v for k, v in ev.items() if k != "event"},
                )
            if kind == "done":
                final = {k: v for k, v in ev.items() if k != "event"}
        if final is None:
            raise HTTPException(
                status_code=500,
                detail={"code": "no_result", "message": "workflow ended without a result"},
            )
        return final

    return app


app = create_app()
