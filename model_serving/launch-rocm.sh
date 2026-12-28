#!/bin/bash
# Launch AmphionLive-1.0-4B on AMD ROCm (gfx1151 / Radeon 8060S)
set -eu
REPO="$(dirname "$(realpath "$0")")"
WEIGHTS="$(realpath "$REPO/../../../weights")"

# ROCm: treat gfx1151 as gfx1100 for kernel dispatch
export HSA_OVERRIDE_GFX_VERSION=11.5.1
export ROCR_VISIBLE_DEVICES=0

# CUDA graphs are disabled via patch; also force off via flag for safety
VENV="$(realpath "$REPO/../../../.rocm")"
PYTHONPATH="$REPO/third_party/dots.tts/src:$REPO" \
  "$VENV/bin/python" -m amphionlive1.batched_server \
  --checkpoint "$WEIGHTS/amphionlive-4b" \
  --host 127.0.0.1 \
  --port 8765 \
  --max-sessions 1 \
  --max-slots 4096 \
  --talker-procs 1 \
  --talker-mode thread \
  --no-cuda-graph \
  --no-encoder-cuda-graph \
  --no-user-asr \
  --voice-ref "$REPO/voices/ts004-reference.wav" \
  --voices-dir "$REPO/voices" \
  "$@"
