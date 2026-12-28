# Running AmphionLive on AMD ROCm (Ryzen AI Max / Strix Halo)

This documents the patches needed to run `amphionlive1.batched_server` on an AMD
Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`) without NVIDIA CUDA.

Tested configuration: ROCm 10.3.0rc0, PyTorch 2.14.0+rocm10.3.0rc0, Ubuntu 26.04,
AmphionLive-1.0-4B (merged HF checkpoint).

---

## Changes in this fork

### New file: `amphionlive1/nemo_shim.py`

Replaces the NeMo Python package (which has an irresolvable dependency conflict with
newer protobuf/onnx on current distros) with a pure-PyTorch implementation of the
three interfaces the server needs:

- `AudioToMelSpectrogramPreprocessor` — mel spectrogram via `torchaudio.transforms.MelSpectrogram`
- `ConformerEncoder` — wraps `transformers.AutoModelForRNNT` (the Nemotron 3.5 ASR Streaming
  model ships as standard HuggingFace safetensors and is already in Transformers 5.13+)
- NeMo streaming API: `setup_streaming_params()`, `get_initial_cache_state()`,
  `cache_aware_stream_step()` — implemented on top of the transformers encoder with
  `NemotronAsrStreamingEncoderCausalConvPaddingCache`

**Key design decision:** A fresh `NemotronAsrStreamingEncoderCausalConvPaddingCache` is
created per `cache_aware_stream_step` call rather than reusing the accumulated state.
Accumulating the Conv2D padding across differently-sized chunks (the first chunk is 7 mel
frames, subsequent ones are 16+) causes shape errors in the 3-layer strided subsampling
Conv2D. The stateless per-call approach trades a small amount of left-context accuracy
for correctness.

### Patches

**`amphionlive1/batched_thinker.py` and `batched_dit.py`**

CUDA graph capture guard now excludes ROCm:

```python
# Before
self.cuda_graph = cuda_graph and self.device.type == 'cuda'
# After
self.cuda_graph = cuda_graph and self.device.type == 'cuda' and not torch.version.hip
```

ROCm presents `device.type == 'cuda'` (HIP is a CUDA compatibility layer), but ROCm
HIP graphs require different APIs from CUDA graphs. `--no-cuda-graph` and
`--no-encoder-cuda-graph` flags achieve the same result at the CLI level.

**`amphionlive1/encoder.py`**

If the encoder path is a directory containing HF safetensors (no `model_config.yaml`),
route to `nemo_shim.load_preprocessor_and_encoder_from_hf()` instead of trying to load
a `.nemo` file and import the NeMo package:

```python
if _Path(path).is_dir() and not (_Path(path) / 'model_config.yaml').exists():
    from amphionlive1.nemo_shim import load_preprocessor_and_encoder_from_hf
    return load_preprocessor_and_encoder_from_hf(str(path))
```

**`config/rocm.yaml`**

A config file for ROCm serving. Points `encoder_path` at the HF safetensors dir of
`nvidia/nemotron-3.5-asr-streaming-0.6b` instead of the `.nemo` file, and sets
`encoder_prime_frames: 0` (the silence prime requires the full NeMo streaming setup,
which the shim does not implement — no measurable quality difference for short sessions).

**`launch-rocm.sh`**

Convenience launch script. The critical environment variable is:

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
```

**This must match the `.kpack` filename** in PyTorch's site-packages
(`torch/.kpack/torch_gfx1151.kpack`). Using `11.0.0` (the conventional gfx1100 override)
causes `hipErrorInvalidKernelFile` even though CUDA reports available. The `.kpack` is
built for the actual hardware target `gfx1151`, not the gfx1100 override target.

---

## Setup

### 1. Install PyTorch for ROCm

```bash
uv venv --python 3.14 .venv
uv pip install pip          # seed pip in the venv
.venv/bin/pip install \
    torch==2.14.0+rocm10.3.0rc0 \
    amd-torch-device-gfx1151==2.14.0+rocm10.3.0rc0 \
    amd-torch-device-gfx115x==2.14.0+rocm10.3.0rc0 \
    rocm-sdk-device-gfx1151==10.3.0rc0 \
    --index-url https://rc.repo.amd.com/rocm/whl-next/ \
    --extra-index-url https://pypi.org/simple
```

The three `amd-*` and `rocm-sdk-device-*` packages install the gfx1151 kernel pack.
Without them, `torch.cuda.is_available()` returns `True` but every kernel dispatch
raises `hipErrorInvalidKernelFile`.

### 2. Install torchaudio (ROCm build)

```bash
.venv/bin/pip install torchaudio==2.11.1+rocm10.3.0rc0 \
    --index-url https://rc.repo.amd.com/rocm/whl-next/ \
    --extra-index-url https://pypi.org/simple
```

torchaudio ROCm lags the main torch version numbering; 2.11.x is the correct match for
torch 2.14 on the AMD wheel index.

### 3. Install server dependencies

```bash
.venv/bin/pip install \
    'transformers>=5.13.0' websockets omegaconf loguru soundfile \
    torchdiffeq einops 'onnxruntime>=1.24' silero-vad

# dots.tts (Talker vocoder) — clone at pinned commit
git clone https://github.com/rednote-hilab/dots.tts model_serving/third_party/dots.tts
git -C model_serving/third_party/dots.tts checkout b65ca71
```

Patch `third_party/dots.tts/src/dots_tts/__init__.py` to skip its torch/torchaudio
minor version check on ROCm:

```python
def _check_torch_install() -> None:
    import torch as _torch
    if getattr(_torch.version, 'hip', None):
        return  # ROCm: torchaudio minor may not match torch — skip check
    # ... rest of original function
```

### 4. Download model weights

```bash
# AmphionLive-1.0-4B (merged HF checkpoint)
hf download AmphionLive/AmphionLive-1.0-4B --local-dir weights/amphionlive-4b

# Talker (shared across all Thinker sizes)
hf download AmphionLive/AmphionLive-1.0-Talker --local-dir weights/amphionlive-talker

# Nemotron ASR Streaming encoder (HF safetensors — NOT the .nemo file)
hf download nvidia/nemotron-3.5-asr-streaming-0.6b --local-dir weights/nemotron-3.5-asr-streaming-0.6b
```

### 5. Launch

```bash
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export ROCR_VISIBLE_DEVICES=0
PYTHONPATH="third_party/dots.tts/src:." \
  .venv/bin/python -m amphionlive1.batched_server \
  --checkpoint weights/amphionlive-4b \
  --config config/rocm.yaml \
  --host 127.0.0.1 --port 8765 \
  --max-sessions 1 --max-slots 4096 \
  --talker-procs 1 --talker-mode thread \
  --no-cuda-graph --no-encoder-cuda-graph \
  --no-user-asr \
  --voice-ref voices/ts004-reference.wav \
  --voices-dir voices
```

Or use the convenience script:

```bash
bash model_serving/launch-rocm.sh
```

### Expected startup output

```
[serve] talker threads ready (248 s with warm-up, 1 on cuda, low-priority stream)
[serve] user ASR off; interruption uses model_yield
[engine] warm-up 2 s
[serve] listening on ws://127.0.0.1:8765 (up to 1 sessions)
```

The first run takes ~5 minutes for Triton JIT compilation and `torch.compile` warmup.
Subsequent launches are fast.

---

## Tested hardware

| Component | Details |
|---|---|
| CPU | AMD Ryzen AI Max+ 395 (Strix Halo, 32 cores) |
| GPU | AMD Radeon 8060S (gfx1151, integrated, 128 GB unified memory) |
| OS | Ubuntu 26.04 |
| ROCm | 10.3.0rc0 |
| PyTorch | 2.14.0+rocm10.3.0rc0 |
| Model | AmphionLive-1.0-4B (BF16, ~20 GB GPU peak alongside other resident models) |

---

## Known limitations

- `--max-sessions 1` only. CUDA graph capture for the batched encoder path
  (`_GraphedBatchStep`) is disabled; without it, concurrent sessions are slower. This
  is a correctness workaround, not a fundamental limit.
- `encoder_prime_frames: 0`. The silence prime (a short encoded silence prepended to
  each session for acoustic context) requires a full NeMo streaming setup. Disabling it
  has no noticeable effect on short conversational sessions.
- User ASR (`--no-user-asr`). The live transcription captions use the same Nemotron
  encoder but through a separate code path (`user_asr.py`) that also needs NeMo. The
  Thinker still receives audio input and understands speech; captions are disabled.
- `nemo_shim` uses stateless (per-chunk) Conv2D padding. This means the encoder loses
  the left-context from the previous chunk's convolution state. The KV attention cache
  is preserved across chunks.
