from __future__ import annotations

"""Silence compaction helpers for waveform inference.

Units:
- time thresholds use milliseconds (`*_ms`)
- frame duration is fixed at `FRAME_DURATION_MS`
- frame/sample counts use integer counts (`*_frames`, `*_samples`)
"""

import numpy as np
import torch

SILENCE = 0
UNCERTAIN = 1
CORE = 2

FRAME_DURATION_MS = 80.0

ADAPTIVE_OFFSET_SIGMA_K = 2.0
ADAPTIVE_ONSET_SIGMA_K = 3.0
ADAPTIVE_VALLEY_MARGIN_DB = 3.0
ADAPTIVE_MIN_SEP_DB = 3.0
ADAPTIVE_MIN_VOICE_NOISE_DB = 20.0

ENERGY_AED_DEFAULT = dict(
    onset_db=-30.0,
    offset_db=-50.0,
    adaptive=True,
    stop_ms=480.0,
    min_core_ms=80.0,
    merge_gap_ms=240.0,
    min_on_ms=160.0,
    max_span_ms=600000.0,
)

COMPACT_DEFAULT = dict(
    **ENERGY_AED_DEFAULT,
    cooldown_frames=6,
)


def frame_samples_for_sample_rate(sample_rate: int) -> int:
    frame_duration_sec = FRAME_DURATION_MS / 1000.0
    return max(1, int(round(sample_rate * frame_duration_sec)))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if len(mask) == 0:
        return []
    m = mask.astype(np.int8)
    diff = np.diff(np.concatenate(([0], m, [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def fsm_stage2(
    labels: np.ndarray,
    *,
    stop_frames: int,
    min_core_frames: int,
    merge_gap_frames: int,
    min_on_frames: int,
    max_span_frames: int,
) -> list[tuple[int, int]]:
    if len(labels) == 0:
        return []
    labels = labels.copy()

    for s, e in _runs(labels == SILENCE):
        if e - s < stop_frames:
            labels[s:e] = UNCERTAIN

    cand_runs = _runs(labels > SILENCE)
    survivors: list[list[int]] = []
    for s, e in cand_runs:
        core_count = int(np.sum(labels[s:e] == CORE))
        if core_count >= min_core_frames:
            survivors.append([s, e])
    if not survivors:
        return []

    merged: list[list[int]] = [survivors[0][:]]
    for s, e in survivors[1:]:
        if s - merged[-1][1] <= merge_gap_frames:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    final: list[tuple[int, int]] = []
    for s, e in merged:
        if e - s < min_on_frames:
            continue
        while e - s > max_span_frames:
            final.append((s, s + max_span_frames))
            s += max_span_frames
        final.append((s, e))
    return final


def _estimate_noise_stats(rms_db: np.ndarray) -> dict[str, float | None]:
    _none = dict(
        noise_db=None,
        noise_mean_db=None,
        noise_sigma=None,
        voice_db=None,
        voice_sigma=None,
        valley_db=None,
        otsu_db=None,
    )
    finite = rms_db[np.isfinite(rms_db)]
    if finite.size < 20:
        med = float(np.median(finite)) if finite.size else -50.0
        return {**_none, "noise_db": med, "noise_mean_db": med, "noise_sigma": 3.0}

    lo = float(np.percentile(finite, 0.5))
    hi = float(np.percentile(finite, 99.5))
    if hi - lo < 3.0:
        med = float(np.median(finite))
        return {**_none, "noise_db": med, "noise_mean_db": med, "noise_sigma": 1.0}

    bin_w = 0.5
    n_bins = max(40, int((hi - lo) / bin_w) + 8)
    hist, edges = np.histogram(finite, bins=n_bins, range=(lo - 2.0, hi + 2.0))
    centers = 0.5 * (edges[:-1] + edges[1:])

    sigma_bins = max(1.0, 1.0 / bin_w)
    kh = int(round(3.0 * sigma_bins))
    k = np.arange(-kh, kh + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (k / sigma_bins) ** 2)
    kernel /= kernel.sum()
    dens = np.convolve(hist.astype(np.float32), kernel, mode="same").astype(np.float64)

    total = float(dens.sum())
    if total <= 0:
        med = float(np.median(finite))
        return {**_none, "noise_db": med, "noise_mean_db": med, "noise_sigma": 3.0}

    cum_count = np.cumsum(dens)
    cum_mean = np.cumsum(dens * centers.astype(np.float64))
    w0 = cum_count
    w1 = total - w0
    eps = 1e-12
    m0 = cum_mean / (w0 + eps)
    m1 = (cum_mean[-1] - cum_mean) / (w1 + eps)
    between = w0 * w1 * (m0 - m1) ** 2
    between[0] = 0.0
    between[-1] = 0.0
    otsu_idx = int(np.argmax(between))
    otsu_db = float(centers[otsu_idx])

    noise_slab = dens[: otsu_idx + 1]
    noise_centers = centers[: otsu_idx + 1].astype(np.float64)
    noise_total = float(noise_slab.sum())
    if noise_total > 0:
        noise_peak_idx = int(np.argmax(noise_slab))
        noise_db = float(noise_centers[noise_peak_idx])
        noise_mean_db = float((noise_slab * noise_centers).sum() / noise_total)
        noise_var = float((noise_slab * (noise_centers - noise_mean_db) ** 2).sum() / noise_total)
        noise_sigma = float(np.clip(np.sqrt(max(noise_var, 0.0)), 0.5, 10.0))
    else:
        noise_db = otsu_db
        noise_mean_db = otsu_db
        noise_sigma = 3.0

    voice_db: float | None = None
    voice_sigma: float | None = None
    voice_peak_global_idx: int | None = None
    voice_slab = dens[otsu_idx + 1 :]
    if voice_slab.sum() > 0:
        voice_centers = centers[otsu_idx + 1 :].astype(np.float64)
        voice_total = float(voice_slab.sum())
        voice_peak_rel = int(np.argmax(voice_slab))
        voice_peak_global_idx = otsu_idx + 1 + voice_peak_rel
        voice_db = float(voice_centers[voice_peak_rel])
        voice_mean_db = float((voice_slab * voice_centers).sum() / voice_total)
        voice_var = float((voice_slab * (voice_centers - voice_mean_db) ** 2).sum() / voice_total)
        voice_sigma = float(np.clip(np.sqrt(max(voice_var, 0.0)), 0.5, 20.0))

    valley_db = otsu_db
    if voice_peak_global_idx is not None and noise_total > 0:
        lo_bound = noise_peak_idx
        hi_bound = voice_peak_global_idx
        vi = max(lo_bound, min(hi_bound, otsu_idx))
        while True:
            here = dens[vi]
            left = dens[vi - 1] if vi > lo_bound else np.inf
            right = dens[vi + 1] if vi < hi_bound else np.inf
            if left >= here and right >= here:
                break
            vi = vi - 1 if left < right else vi + 1
        valley_db = float(centers[vi])

    return dict(
        noise_db=noise_db,
        noise_mean_db=noise_mean_db,
        noise_sigma=noise_sigma,
        voice_db=voice_db,
        voice_sigma=voice_sigma,
        valley_db=valley_db,
        otsu_db=otsu_db,
    )


def energy_aed(
    audio: np.ndarray,
    *,
    onset_db: float = -30.0,
    offset_db: float = -50.0,
    adaptive: bool = True,
    adaptive_offset_sigma_k: float = ADAPTIVE_OFFSET_SIGMA_K,
    adaptive_onset_sigma_k: float = ADAPTIVE_ONSET_SIGMA_K,
    adaptive_valley_margin_db: float = ADAPTIVE_VALLEY_MARGIN_DB,
    adaptive_min_sep_db: float = ADAPTIVE_MIN_SEP_DB,
    adaptive_min_voice_noise_db: float = ADAPTIVE_MIN_VOICE_NOISE_DB,
    stop_ms: float = 480.0,
    min_core_ms: float = 80.0,
    merge_gap_ms: float = 240.0,
    min_on_ms: float = 160.0,
    max_span_ms: float = 600000.0,
    frame_samples: int,
    sample_rate: int,
    return_thresholds: bool = False,
) -> list[tuple[int, int]] | tuple[list[tuple[int, int]], dict[str, float | bool | None], bool]:
    n_frames = len(audio) // frame_samples
    if n_frames < 2:
        empty_th = {
            "offset_db": offset_db,
            "onset_db": onset_db,
            "dense_bypass": False,
            "noise_db": None,
            "noise_sigma": None,
            "voice_db": None,
            "voice_sigma": None,
            "valley_db": None,
        }
        return ([], empty_th, False) if return_thresholds else []

    frames = audio[: n_frames * frame_samples].reshape(n_frames, frame_samples)
    rms = np.sqrt(np.mean(frames.astype(np.float32) ** 2, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-6))

    thresholds: dict[str, float | bool | None]
    dense_bypass = False
    if adaptive:
        finite = rms_db[np.isfinite(rms_db)]
        if finite.size >= 20 and (finite.max() - finite.min()) > 3.0:
            stats = _estimate_noise_stats(rms_db)
            noise_db = float(stats["noise_db"])  # type: ignore[arg-type]
            noise_sigma = float(stats["noise_sigma"])  # type: ignore[arg-type]
            voice_db = stats["voice_db"]
            voice_sigma = stats["voice_sigma"]
            valley_db = float(stats["valley_db"])  # type: ignore[arg-type]
            if voice_db is None or (float(voice_db) - noise_db) < adaptive_min_voice_noise_db:
                dense_bypass = True
                onset_db_eff = noise_db + adaptive_onset_sigma_k * noise_sigma
                offset_db_eff = noise_db + adaptive_offset_sigma_k * noise_sigma
                thresholds = {
                    **stats,
                    "offset_db": offset_db_eff,
                    "onset_db": onset_db_eff,
                    "dense_bypass": True,
                }
            else:
                noise_edge = noise_db + adaptive_offset_sigma_k * noise_sigma
                voice_sig = float(voice_sigma) if voice_sigma is not None else noise_sigma
                voice_edge = float(voice_db) - adaptive_onset_sigma_k * voice_sig
                offset_db_eff = min(noise_edge, valley_db - adaptive_valley_margin_db)
                onset_db_eff = max(voice_edge, valley_db + adaptive_valley_margin_db)
                if onset_db_eff < offset_db_eff + adaptive_min_sep_db:
                    onset_db_eff = offset_db_eff + adaptive_min_sep_db
                thresholds = {
                    **stats,
                    "offset_db": offset_db_eff,
                    "onset_db": onset_db_eff,
                    "dense_bypass": False,
                }
        else:
            onset_db_eff, offset_db_eff = onset_db, offset_db
            thresholds = {
                "noise_db": None,
                "noise_sigma": None,
                "voice_db": None,
                "voice_sigma": None,
                "valley_db": None,
                "offset_db": offset_db_eff,
                "onset_db": onset_db_eff,
                "dense_bypass": False,
            }
    else:
        onset_db_eff, offset_db_eff = onset_db, offset_db
        thresholds = {"offset_db": offset_db_eff, "onset_db": onset_db_eff, "dense_bypass": False}

    if dense_bypass:
        return ([], thresholds, True) if return_thresholds else []

    labels = np.full(n_frames, UNCERTAIN, dtype=np.int8)
    labels[rms_db >= onset_db_eff] = CORE
    labels[rms_db <= offset_db_eff] = SILENCE

    frame_ms = 1000.0 * frame_samples / sample_rate
    events = fsm_stage2(
        labels,
        stop_frames=max(1, int(round(stop_ms / frame_ms))),
        min_core_frames=max(1, int(round(min_core_ms / frame_ms))),
        merge_gap_frames=max(0, int(round(merge_gap_ms / frame_ms))),
        min_on_frames=max(1, int(round(min_on_ms / frame_ms))),
        max_span_frames=max(1, int(round(max_span_ms / frame_ms))),
    )
    return (events, thresholds, False) if return_thresholds else events


def fsm_compact_audio(
    audio: np.ndarray,
    *,
    onset_db: float = -30.0,
    offset_db: float = -50.0,
    adaptive: bool = True,
    stop_ms: float = 480.0,
    min_core_ms: float = 80.0,
    merge_gap_ms: float = 240.0,
    min_on_ms: float = 160.0,
    max_span_ms: float = 600000.0,
    cooldown_frames: int = 6,
    frame_samples: int,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    n_frames = len(audio) // frame_samples
    if n_frames < 2:
        return audio, np.arange(n_frames, dtype=np.int32), n_frames

    events, _, dense_bypass = energy_aed(
        audio,
        onset_db=onset_db,
        offset_db=offset_db,
        adaptive=adaptive,
        stop_ms=stop_ms,
        min_core_ms=min_core_ms,
        merge_gap_ms=merge_gap_ms,
        min_on_ms=min_on_ms,
        max_span_ms=max_span_ms,
        frame_samples=frame_samples,
        sample_rate=sample_rate,
        return_thresholds=True,
    )

    if dense_bypass:
        compact = audio[: n_frames * frame_samples].copy()
        frame_map = np.arange(n_frames, dtype=np.int32)
        return compact, frame_map, n_frames

    compact_parts: list[np.ndarray] = []
    frame_map_list: list[int] = []

    compact_parts.append(np.zeros(cooldown_frames * frame_samples, dtype=np.float32))
    frame_map_list.extend([-1] * cooldown_frames)

    prev_end = 0
    for i, (s, e) in enumerate(events):
        if i > 0:
            gap_frames = max(0, s - prev_end)
            if gap_frames <= cooldown_frames:
                compact_parts.append(audio[prev_end * frame_samples : s * frame_samples])
                frame_map_list.extend([-1] * gap_frames)
            else:
                compact_parts.append(np.zeros(cooldown_frames * frame_samples, dtype=np.float32))
                frame_map_list.extend([-1] * cooldown_frames)
        compact_parts.append(audio[s * frame_samples : e * frame_samples])
        frame_map_list.extend(range(s, e))
        prev_end = e

    compact_parts.append(np.zeros(cooldown_frames * frame_samples, dtype=np.float32))
    frame_map_list.extend([-1] * cooldown_frames)
    compact = np.concatenate(compact_parts) if compact_parts else np.zeros(0, dtype=np.float32)
    return compact, np.array(frame_map_list, dtype=np.int32), n_frames


def compact_waveform_frames(
    audio: torch.Tensor,
    *,
    sample_rate: int,
) -> tuple[torch.Tensor, np.ndarray, int, int]:
    """Compact a `(C, T)` waveform tensor into a denser `(C, T')` tensor."""
    if audio.ndim != 2:
        raise ValueError(f"expected waveform shape (C, T), got {tuple(audio.shape)}")

    frame_samples = frame_samples_for_sample_rate(sample_rate)
    target_frames = int(np.ceil(audio.shape[-1] / frame_samples))
    padded_samples = target_frames * frame_samples
    if padded_samples > audio.shape[-1]:
        audio = torch.nn.functional.pad(audio, (0, padded_samples - audio.shape[-1]))

    mono = audio.mean(dim=0).detach().to(device="cpu", dtype=torch.float32).numpy()
    _, frame_map, n_orig_frames = fsm_compact_audio(
        mono,
        frame_samples=frame_samples,
        sample_rate=sample_rate,
        **COMPACT_DEFAULT,
    )

    compact_len = int(len(frame_map) * frame_samples)
    compact = torch.zeros(
        (audio.shape[0], compact_len),
        dtype=audio.dtype,
        device=audio.device,
    )
    for i, orig_frame in enumerate(frame_map.tolist()):
        if orig_frame < 0:
            continue
        src_s = orig_frame * frame_samples
        src_e = src_s + frame_samples
        dst_s = i * frame_samples
        dst_e = dst_s + frame_samples
        compact[:, dst_s:dst_e] = audio[:, src_s:src_e]
    return compact, frame_map, n_orig_frames, frame_samples


def scatter_compacted_frames(
    compacted: torch.Tensor,
    *,
    frame_map: np.ndarray,
    n_orig_frames: int,
    frame_samples: int,
    target_num_samples: int,
) -> torch.Tensor:
    """Scatter compacted `(N, C, T')` stems back to `(N, C, T)` original timeline."""
    if compacted.ndim != 3:
        raise ValueError(f"expected compacted shape (N, C, T), got {tuple(compacted.shape)}")

    full = torch.zeros(
        (compacted.shape[0], compacted.shape[1], n_orig_frames * frame_samples),
        dtype=compacted.dtype,
        device=compacted.device,
    )
    for i, orig_frame in enumerate(frame_map.tolist()):
        if orig_frame < 0:
            continue
        src_s = i * frame_samples
        src_e = src_s + frame_samples
        dst_s = orig_frame * frame_samples
        dst_e = dst_s + frame_samples
        full[..., dst_s:dst_e] = compacted[..., src_s:src_e]
    return full[..., :target_num_samples]
