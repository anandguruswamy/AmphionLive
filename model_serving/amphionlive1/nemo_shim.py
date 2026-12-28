"""
nemo_shim.py — NeMo-free wrapper around Nemotron 3.5 ASR Streaming.

Presents the same interface as NeMo's AudioToMelSpectrogramPreprocessor +
ConformerEncoder that amphionlive1/encoder.py and live_encoder.py expect,
using the safetensors weights via transformers.AutoModelForRNNT.

Design: get_initial_cache_state() returns correctly-shaped placeholder tensors.
The actual transformers streaming state (KV cache + padding_cache) is stored in a
process-global registry keyed by id(cache_last_channel) so BatchedEncoder can
read/write the placeholder tensors normally while streaming state is maintained.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForRNNT

# ---------------------------------------------------------------------------
# Mel spectrogram preprocessor
# ---------------------------------------------------------------------------
# NeMo config: sample_rate=16000, features=128, n_fft=512, window=hann,
#   window_size=0.025 (400 samples), window_stride=0.01 (160 samples),
#   log=True, dither=1e-5, frame_splicing=1, normalize=NA
_SAMPLE_RATE = 16000
_N_FFT = 512
_HOP = 160    # 10ms at 16 kHz
_WIN = 400    # 25ms at 16 kHz
_N_MELS = 128
_DITHER = 1e-5


class _NeMoStylePreprocessor(nn.Module):
    """Implements NeMo AudioToMelSpectrogramPreprocessor forward signature:
      forward(input_signal, length) -> (features [B,D,T], feat_lengths [B])
    """
    def __init__(self):
        super().__init__()
        import torchaudio
        self._mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=_SAMPLE_RATE,
            n_fft=_N_FFT,
            hop_length=_HOP,
            win_length=_WIN,
            window_fn=torch.hann_window,
            n_mels=_N_MELS,
            normalized=False,
            center=False,
            pad_mode='reflect',
            power=2.0,
        )

    def forward(self, input_signal: torch.Tensor, length: torch.Tensor):
        """input_signal [B,N] float32 at 16 kHz, length [B] samples
           Returns features [B, 128, T_frames], feat_lengths [B]."""
        device = input_signal.device
        # Guard: return empty if input has no samples (warmup / silence prime with 0 length)
        if input_signal.shape[-1] == 0:
            return torch.zeros(input_signal.shape[0], _N_MELS, 0, device=device), \
                   torch.zeros(input_signal.shape[0], dtype=torch.long, device=device)
        x = input_signal.float() + _DITHER * torch.randn_like(input_signal)
        mel = self._mel.to(device)(x)              # [B, 128, T]
        mel = torch.log(mel.clamp(min=1e-9))
        feat_lens = ((length.long() - _WIN) // _HOP + 1).clamp_min(0)
        feat_lens = feat_lens.clamp_max(mel.shape[-1])
        return mel, feat_lens


# ---------------------------------------------------------------------------
# Streaming state registry
# ---------------------------------------------------------------------------
# Maps id(cache_last_channel tensor) -> (kv_cache, padding_cache)
_ENCODER_STATE: Dict[int, Tuple[Any, Any]] = {}

# Shape constants for placeholder cache tensors
# [n_layers, B, left_ctx, d_model] and [n_layers, B, d_model, kernel-1]
_N_LAYERS = 24
_D_MODEL = 1024
_LEFT_CTX = 56
_CONV_KERNEL = 9


def _make_placeholder_cache(batch_size: int, device, dtype=torch.float32):
    """Return (cache_chan, cache_time, cache_len) placeholder tensors.
    cache_chan: [n_layers, B, left_ctx, d_model]
    cache_time: [n_layers, B, d_model, kernel-1]
    cache_len:  [B] int32
    """
    dev = device or 'cpu'
    cache_chan = torch.zeros(_N_LAYERS, batch_size, _LEFT_CTX, _D_MODEL, dtype=dtype, device=dev)
    cache_time = torch.zeros(_N_LAYERS, batch_size, _D_MODEL, _CONV_KERNEL - 1, dtype=dtype, device=dev)
    cache_len = torch.zeros(batch_size, dtype=torch.long, device=dev)
    return cache_chan, cache_time, cache_len


# ---------------------------------------------------------------------------
# NeMo streaming config
# ---------------------------------------------------------------------------
@dataclass
class _StreamingCfg:
    # mel frames per chunk: [first_chunk_mels, subsequent_chunk_mels]
    # att_context_size=[56,1]: right_context=1 frame => 2 encoder frames per chunk
    # 2 * 8 (subsampling) = 16 mel frames per chunk; first chunk = 9 mel frames
    chunk_size: list = None
    pre_encode_cache_size: list = None
    drop_extra_pre_encoded: int = 0

    def __post_init__(self):
        if self.chunk_size is None:
            self.chunk_size = [9, 16]
        if self.pre_encode_cache_size is None:
            self.pre_encode_cache_size = [0, 128]


# ---------------------------------------------------------------------------
# NeMo-compatible ConformerEncoder wrapper
# ---------------------------------------------------------------------------
class _NeMoStyleEncoder(nn.Module):
    att_context_style = 'chunked_limited'
    att_context_size = [[56, 1]]
    sync_max_audio_length = False

    def __init__(self, t_encoder, d_model: int = 1024):
        super().__init__()
        self._enc = t_encoder
        self.d_model = d_model
        self._feat_in = _N_MELS
        self.streaming_cfg: Optional[_StreamingCfg] = None

    def set_default_att_context_size(self, size):
        self.att_context_size = [[int(x) for x in size]]

    def setup_streaming_params(self):
        self.streaming_cfg = _StreamingCfg()

    def get_initial_cache_state(self, batch_size: int = 1, dtype=torch.float32,
                                device=None) -> List[torch.Tensor]:
        """Return [cache_last_channel, cache_last_time, cache_last_channel_len]."""
        cache_chan, cache_time, cache_len = _make_placeholder_cache(batch_size, device, dtype)
        # Register empty transformers state keyed by the channel cache's data_ptr
        _ENCODER_STATE[cache_chan.data_ptr()] = (None, None)
        return [cache_chan, cache_time, cache_len]

    def cache_aware_stream_step(self,
                                processed_signal: torch.Tensor,
                                processed_signal_length: torch.Tensor,
                                cache_last_channel: torch.Tensor,
                                cache_last_time: torch.Tensor,
                                cache_last_channel_len: torch.Tensor,
                                keep_all_outputs: bool = True,
                                drop_extra_pre_encoded: int = 0):
        """Process one audio chunk and return (encoded, enc_lens, *new_cache)."""
        from transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming import (
            NemotronAsrStreamingEncoderCausalConvPaddingCache)

        device = processed_signal.device
        B = processed_signal.shape[0]

        # Look up streaming state
        key = cache_last_channel.data_ptr()
        kv_cache, _old_padding_cache = _ENCODER_STATE.get(key, (None, None))
        # Fresh conv padding cache per call: avoids accumulated-state size mismatches
        # across differently-sized chunks. The KV attention cache (kv_cache) is kept
        # across calls for context continuity.
        padding_cache = NemotronAsrStreamingEncoderCausalConvPaddingCache()

        # processed_signal: [B, D_mel, T_mel] (NeMo format) -> [B, T_mel, D_mel]
        x = processed_signal.transpose(1, 2)
        T = x.shape[1]
        attn_mask = torch.ones(B, T, device=device, dtype=torch.long)

        with torch.no_grad():
            out = self._enc(
                input_features=x.to(dtype=torch.float32),
                attention_mask=attn_mask,
                cache=kv_cache,
                padding_cache=padding_cache,
                use_cache=True,
                output_attention_mask=True,
            )

        new_kv = getattr(out, 'past_key_values', kv_cache)
        # Update registry with new state
        _ENCODER_STATE[key] = (new_kv, padding_cache)

        encoded = out.last_hidden_state.transpose(1, 2)  # [B, D, T']
        if hasattr(out, 'attention_mask') and out.attention_mask is not None:
            enc_lens = out.attention_mask.sum(-1).long()
        else:
            enc_lens = torch.full((B,), encoded.shape[-1], dtype=torch.long, device=device)

        # Update channel_len placeholder (this is the value callers copy_ back into cache)
        new_chan_len = cache_last_channel_len + enc_lens

        # Return same tensor references so copy_() works in BatchedEncoder
        return encoded, enc_lens, cache_last_channel, cache_last_time, new_chan_len

    def forward(self, audio_signal: torch.Tensor, length: torch.Tensor):
        """NeMo offline forward: audio_signal [B,D,T_mel] -> encoded [B,D,T_enc], enc_lens [B]."""
        from transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming import (
            NemotronAsrStreamingEncoderCausalConvPaddingCache)
        x = audio_signal.transpose(1, 2)  # [B, T, D]
        B, T = x.shape[:2]
        device = x.device
        attn_mask = torch.arange(T, device=device)[None] < length[:, None]
        with torch.no_grad():
            out = self._enc(
                input_features=x.to(dtype=torch.float32),
                attention_mask=attn_mask.long(),
                output_attention_mask=True,
                padding_cache=NemotronAsrStreamingEncoderCausalConvPaddingCache(),
            )
        encoded = out.last_hidden_state.transpose(1, 2)
        if hasattr(out, 'attention_mask') and out.attention_mask is not None:
            enc_lens = out.attention_mask.sum(-1).long()
        else:
            enc_lens = torch.full((B,), encoded.shape[-1], dtype=torch.long, device=device)
        return encoded, enc_lens

    def modules(self):
        return super().modules()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def load_preprocessor_and_encoder_from_hf(hf_dir: str):
    """Drop-in replacement for encoder.py's load_preprocessor_and_encoder."""
    model = AutoModelForRNNT.from_pretrained(hf_dir, dtype=torch.float32)
    model.eval().requires_grad_(False)
    pre_cfg = {
        'sample_rate': _SAMPLE_RATE,
        'normalize': 'NA',
        'features': _N_MELS,
    }
    preprocessor = _NeMoStylePreprocessor()
    encoder = _NeMoStyleEncoder(model.encoder, d_model=model.encoder.config.hidden_size)
    return preprocessor, encoder, pre_cfg