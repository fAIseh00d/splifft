"""Bandit v2 — DnR source-separation model (speech / music / sfx).

Apache-2.0, upstream: https://github.com/kwatcharasupat/bandit-v2
"""
from __future__ import annotations

import warnings
from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import torch
import torchaudio as ta
from torch import Tensor, nn
from torch.nn.modules import activation, rnn
from torch.utils.checkpoint import checkpoint_sequential

from . import ModelParamsLike

if TYPE_CHECKING:
    from .. import types as t


# ---------------------------------------------------------------------------
# Band specification
# ---------------------------------------------------------------------------

def _hz_to_midi(hz: np.ndarray) -> np.ndarray:
    return 12.0 * np.log2(np.asarray(hz, dtype=float) / 440.0) + 69.0


def _midi_to_hz(midi: np.ndarray) -> np.ndarray:
    return 440.0 * np.power(2.0, (np.asarray(midi, dtype=float) - 69.0) / 12.0)


def _band_widths_from_specs(band_specs):
    return [e - i for i, e in band_specs]


def _check_nonzero_bandwidth(band_specs):
    for fstart, fend in band_specs:
        if fend - fstart <= 0:
            raise ValueError("Bands cannot be zero-width")


def _check_no_overlap(band_specs):
    fend_prev = -1
    for fstart_curr, _fend_curr in band_specs:
        if fstart_curr <= fend_prev:
            raise ValueError("Bands cannot overlap")


def _check_no_gap(band_specs):
    fstart, _ = band_specs[0]
    assert fstart == 0
    fend_prev = -1
    for fstart_curr, fend_curr in band_specs:
        if fstart_curr - fend_prev > 1:
            raise ValueError("Bands cannot leave gap")
        fend_prev = fend_curr


class _BandsplitSpecification:
    def __init__(self, nfft: int, fs: int) -> None:
        self.fs = fs
        self.nfft = nfft
        self.max_index = nfft // 2 + 1

    @abstractmethod
    def get_band_specs(self): ...


def _musical_filterbank(n_bands, fs, f_min, f_max, n_freqs):
    nfft = 2 * (n_freqs - 1)
    df = fs / nfft
    f_min = fs / nfft  # override to minimum non-DC bin
    n_octaves = np.log2(f_max / f_min)
    bandwidth_mult = np.power(2.0, n_octaves / n_bands)
    midi_points = np.linspace(max(0, _hz_to_midi(f_min)), _hz_to_midi(f_max), n_bands)
    hz_pts = _midi_to_hz(midi_points)
    low_bins = np.floor(hz_pts / bandwidth_mult / df).astype(int)
    high_bins = np.ceil(hz_pts * bandwidth_mult / df).astype(int)
    fb = np.zeros((n_bands, n_freqs))
    for i in range(n_bands):
        fb[i, low_bins[i]: high_bins[i] + 1] = 1.0
    fb[0, : low_bins[0]] = 1.0
    fb[-1, high_bins[-1] + 1:] = 1.0
    return torch.as_tensor(fb)


class _MusicalBandsplitSpecification(_BandsplitSpecification):
    def __init__(self, nfft: int, fs: int, n_bands: int) -> None:
        super().__init__(nfft=nfft, fs=fs)
        n_freqs = nfft // 2 + 1
        f_max = fs / 2
        filterbank = _musical_filterbank(n_bands, fs, 0.0, f_max, n_freqs)
        weight_per_bin = torch.sum(filterbank, dim=0, keepdim=True)
        normalized_fb = filterbank / weight_per_bin
        self._band_specs: list[tuple[int, int]] = []
        self._freq_weights: list[torch.Tensor] = []
        for i in range(n_bands):
            active = torch.nonzero(filterbank[i, :]).squeeze().tolist()
            if isinstance(active, int):
                active = (active, active)
            if len(active) == 0:
                continue
            s, e = active[0], active[-1] + 1
            self._band_specs.append((s, e))
            self._freq_weights.append(normalized_fb[i, s:e])

    def get_band_specs(self) -> list[tuple[int, int]]:
        return self._band_specs

    def get_freq_weights(self) -> list[torch.Tensor]:
        return self._freq_weights


# ---------------------------------------------------------------------------
# Band split
# ---------------------------------------------------------------------------

class _NormFC(nn.Module):
    def __init__(self, emb_dim: int, bandwidth: int, in_channels: int) -> None:
        super().__init__()
        reim = 2
        self.combined = nn.Sequential(
            nn.LayerNorm(in_channels * bandwidth * reim),
            nn.Linear(bandwidth * reim * in_channels, emb_dim),
        )

    def forward(self, xb):
        return checkpoint_sequential(self.combined, 1, xb, use_reentrant=False)


class _BandSplitModule(nn.Module):
    def __init__(
        self,
        band_specs: List[Tuple[int, int]],
        emb_dim: int,
        in_channels: int,
    ) -> None:
        super().__init__()
        _check_nonzero_bandwidth(band_specs)
        _check_no_gap(band_specs)
        self.band_specs = band_specs
        self.band_widths = _band_widths_from_specs(band_specs)
        self.n_bands = len(band_specs)
        self.emb_dim = emb_dim
        self.norm_fc_modules = nn.ModuleList(
            [
                torch.compile(_NormFC(emb_dim, bw, in_channels), disable=True)
                for bw in self.band_widths
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        # x: complex (batch, in_chan, n_freq, n_time)
        batch, _in_chan, _n_freq, n_time = x.shape
        z = torch.zeros((batch, self.n_bands, n_time, self.emb_dim), device=x.device)
        x = x.permute(0, 3, 1, 2).contiguous()  # (batch, n_time, in_chan, n_freq)
        for i, nfm in enumerate(self.norm_fc_modules):
            fstart, fend = self.band_specs[i]
            xb = torch.view_as_real(x[:, :, :, fstart:fend])
            xb = xb.reshape(batch, n_time, -1)
            z[:, i, :, :] = nfm(xb)
        return z


# ---------------------------------------------------------------------------
# Mask estimation
# ---------------------------------------------------------------------------

class _NormMLP(nn.Module):
    def __init__(
        self,
        emb_dim: int,
        mlp_dim: int,
        bandwidth: int,
        in_channels: int,
        hidden_activation: str = "Tanh",
        complex_mask: bool = True,
    ) -> None:
        super().__init__()
        self.bandwidth = bandwidth
        self.in_channels = in_channels
        self.complex_mask = complex_mask
        self.reim = 2 if complex_mask else 1
        self.combined = torch.compile(
            nn.Sequential(
                nn.LayerNorm(emb_dim),
                nn.Sequential(
                    nn.Linear(emb_dim, mlp_dim),
                    activation.__dict__[hidden_activation](),
                ),
                nn.Sequential(
                    nn.Linear(mlp_dim, bandwidth * in_channels * self.reim * 2),
                    nn.GLU(dim=-1),
                ),
            ),
            disable=True,
        )

    def forward(self, qb: Tensor) -> Tensor:
        mb = checkpoint_sequential(self.combined, 2, qb, use_reentrant=False)
        batch, n_time, _ = mb.shape
        if self.complex_mask:
            mb = mb.reshape(batch, n_time, self.in_channels, self.bandwidth, self.reim).contiguous()
            mb = torch.view_as_complex(mb)  # (batch, n_time, in_channels, bandwidth)
        else:
            mb = mb.reshape(batch, n_time, self.in_channels, self.bandwidth)
        return mb.permute(0, 2, 3, 1)  # (batch, in_channels, bandwidth, n_time)


class _OverlappingMaskEstimationModule(nn.Module):
    def __init__(
        self,
        in_channels: int,
        band_specs: List[Tuple[int, int]],
        freq_weights: List[Tensor],
        n_freq: int,
        emb_dim: int,
        mlp_dim: int,
        hidden_activation: str = "Tanh",
        complex_mask: bool = True,
        use_freq_weights: bool = False,
    ) -> None:
        super().__init__()
        _check_nonzero_bandwidth(band_specs)
        _check_no_gap(band_specs)
        self.n_freq = n_freq
        self.band_specs = band_specs
        self.in_channels = in_channels
        band_widths = _band_widths_from_specs(band_specs)
        self.norm_mlp = nn.ModuleList(
            [
                _NormMLP(emb_dim, mlp_dim, bw, in_channels, hidden_activation, complex_mask)
                for bw in band_widths
            ]
        )
        if freq_weights is not None and use_freq_weights:
            for i, fw in enumerate(freq_weights):
                self.register_buffer(f"freq_weights/{i}", fw)
        self.use_freq_weights = use_freq_weights and freq_weights is not None

    def forward(self, q: Tensor) -> Tensor:
        # q: (batch, n_bands, n_time, emb_dim)
        batch, n_bands, n_time, _emb_dim = q.shape
        masks = torch.zeros(
            (batch, self.in_channels, self.n_freq, n_time),
            device=q.device, dtype=torch.complex64,
        )
        for i in range(n_bands):
            fstart, fend = self.band_specs[i]
            mask = self.norm_mlp[i](q[:, i, :, :])
            if self.use_freq_weights:
                mask = mask * self.get_buffer(f"freq_weights/{i}")[:, None]
            masks[:, :, fstart:fend, :] += mask
        return masks


# ---------------------------------------------------------------------------
# Time-frequency modelling
# ---------------------------------------------------------------------------

class _ResidualRNN(nn.Module):
    def __init__(self, emb_dim: int, rnn_dim: int, bidirectional: bool, rnn_type: str) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(emb_dim)
        self.rnn = rnn.__dict__[rnn_type](
            input_size=emb_dim, hidden_size=rnn_dim,
            num_layers=1, batch_first=True, bidirectional=bidirectional,
        )
        self.fc = nn.Linear(rnn_dim * (2 if bidirectional else 1), emb_dim)

    def forward(self, z: Tensor) -> Tensor:
        # z: (batch, n_uncrossed, n_across, emb_dim)
        z0 = z
        z = self.norm(z)
        batch, n_uncrossed, n_across, _ = z.shape
        z = self.fc(self.rnn(z.reshape(batch * n_uncrossed, n_across, -1))[0])
        return z.reshape(batch, n_uncrossed, n_across, -1) + z0


class _Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0, self.dim1 = dim0, dim1

    def forward(self, z: Tensor) -> Tensor:
        return z.transpose(self.dim0, self.dim1)


class _SeqBandModellingModule(nn.Module):
    def __init__(
        self, n_modules: int, emb_dim: int, rnn_dim: int, bidirectional: bool, rnn_type: str,
    ) -> None:
        super().__init__()
        self.n_modules = n_modules
        seqband: list[nn.Module] = []
        for _ in range(2 * n_modules):
            seqband += [_ResidualRNN(emb_dim, rnn_dim, bidirectional, rnn_type), _Transpose(1, 2)]
        self.seqband = nn.Sequential(*seqband)

    def forward(self, z: Tensor) -> Tensor:
        # z: (batch, n_bands, n_time, emb_dim)
        return checkpoint_sequential(self.seqband, self.n_modules, z, use_reentrant=False)


# ---------------------------------------------------------------------------
# Public API — params + model
# ---------------------------------------------------------------------------

@dataclass
class BanditParams(ModelParamsLike):
    """Parameters for Bandit v2 DnR-multi checkpoint."""

    chunk_size: t.ChunkSize
    output_stem_names: tuple[t.ModelOutputStemName, ...]

    fs: int = 48000
    n_fft: int = 2048
    win_length: int = 2048
    hop_length: int = 512
    window_fn: str = "hann_window"
    normalized: bool = True
    center: bool = True
    pad_mode: str = "reflect"
    n_bands: int = 64
    n_sqm_modules: int = 8
    emb_dim: int = 128
    rnn_dim: int = 256
    bidirectional: bool = True
    rnn_type: str = "GRU"
    mlp_dim: int = 512
    hidden_activation: str = "Tanh"
    complex_mask: bool = True
    use_freq_weights: bool = True

    @property
    def input_channels(self) -> t.ModelInputChannels:
        return "stereo"

    @property
    def input_type(self) -> t.ModelInputType:
        return "waveform"

    @property
    def output_type(self) -> t.ModelOutputType:
        return "waveform"

    @property
    def inference_archetype(self) -> t.InferenceArchetype:
        return "standard_end_to_end"


class Bandit(nn.Module):
    """Bandit v2 source-separation model — splifft adapter.

    State-dict keys match the DnR-multi checkpoint after stripping the
    ``model.`` prefix that splifft's ``load_weights`` handles automatically.

    ``forward`` accepts ``(batch, channels, samples)`` waveform chunks and
    returns ``(batch, n_stems, channels, samples)``. Stereo is handled by
    collapsing the channel dim into the batch dim before the mono model and
    restoring it afterwards.
    """

    def __init__(self, params: BanditParams) -> None:
        super().__init__()
        self.stems = list(params.output_stem_names)
        in_channels = 1  # mono model; stereo flattened into batch
        n_freq = params.n_fft // 2 + 1
        window_fn = getattr(torch, params.window_fn)

        self.stft = ta.transforms.Spectrogram(
            n_fft=params.n_fft, win_length=params.win_length, hop_length=params.hop_length,
            pad_mode=params.pad_mode, pad=0, window_fn=window_fn, power=None,
            normalized=params.normalized, center=params.center, onesided=True,
        )
        self.istft = ta.transforms.InverseSpectrogram(
            n_fft=params.n_fft, win_length=params.win_length, hop_length=params.hop_length,
            pad_mode=params.pad_mode, pad=0, window_fn=window_fn,
            normalized=params.normalized, center=params.center, onesided=True,
        )

        band_spec = _MusicalBandsplitSpecification(nfft=params.n_fft, fs=params.fs, n_bands=params.n_bands)
        self.band_split = _BandSplitModule(
            in_channels=in_channels, band_specs=band_spec.get_band_specs(), emb_dim=params.emb_dim,
        )
        self.tf_model = torch.compile(
            _SeqBandModellingModule(
                n_modules=params.n_sqm_modules, emb_dim=params.emb_dim, rnn_dim=params.rnn_dim,
                bidirectional=params.bidirectional, rnn_type=params.rnn_type,
            ),
            disable=True,
        )
        self.mask_estim = nn.ModuleDict(
            {
                stem: _OverlappingMaskEstimationModule(
                    in_channels=in_channels, band_specs=band_spec.get_band_specs(),
                    freq_weights=band_spec.get_freq_weights(), n_freq=n_freq,
                    emb_dim=params.emb_dim, mlp_dim=params.mlp_dim,
                    hidden_activation=params.hidden_activation,
                    complex_mask=params.complex_mask, use_freq_weights=params.use_freq_weights,
                )
                for stem in self.stems
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, length = x.shape
        x_mono = x.reshape(batch * channels, 1, length)

        spec = self.stft(x_mono)        # (B*C, 1, n_freq, n_time) complex
        z = self.band_split(spec)       # (B*C, n_bands, n_time, emb_dim)
        q = self.tf_model(z)            # (B*C, n_bands, n_time, emb_dim)

        stem_outputs: list[Tensor] = []
        for stem in self.stems:
            m = self.mask_estim[stem](q)
            audio = self.istft(spec * m.to(spec.dtype), length)  # (B*C, 1, length)
            stem_outputs.append(audio)

        # (B*C, n_stems, 1, length) → (B, n_stems, C, length)
        stacked = torch.stack(stem_outputs, dim=1).squeeze(2)  # (B*C, n_stems, length)
        return stacked.reshape(batch, channels, len(self.stems), length).permute(0, 2, 1, 3).contiguous()
