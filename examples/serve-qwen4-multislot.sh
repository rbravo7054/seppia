#!/usr/bin/env bash
# Explicit example only: does not download, install services, or tune hardware.
set -euo pipefail
: "${MODEL:?Set MODEL to the first Qwen4 GGUF shard}"
: "${DRAFTER:?Set DRAFTER to the compatible DFlash2 asset directory}"
seppia_binary=${SEPPIA_BIN:-./build/sm86/seppia}
[[ -x "$seppia_binary" ]] || { echo "Missing executable: $seppia_binary" >&2; exit 1; }
[[ -f "$MODEL" && -d "$DRAFTER" ]] || { echo 'Check MODEL and DRAFTER paths.' >&2; exit 1; }
arguments=("$seppia_binary" serve "$MODEL"
  --model-id qwen4-35b-a3b-ud-q4_k_xl --device "${CUDA_DEVICE:-0}"
  --drafter dflash2 --drafter-path "$DRAFTER"
  --slots "${SLOTS:-2}" --ctx "${CONTEXT:-150000}"
  --quant kv=fp8,dense=bf16 --embed-host --kv-grow
  --vram-budget "${VRAM_BUDGET:-21gb}" --moe-host-mb auto
  --kv-host-budget "${KV_HOST_BUDGET:-24gb}" --kv-disk off
  --no-qcache --no-vision --temperature "${TEMPERATURE:-0.3}"
  --host "${BIND_HOST:-127.0.0.1}" --port "${PORT:-8003}" --max-queue "${MAX_QUEUE:-4}" --cors-origin off)
if [[ -n ${PLE:-} ]]; then
  [[ -f "$PLE" ]] || { echo "Missing PLE file: $PLE" >&2; exit 1; }
  arguments+=(--ple-path "$PLE")
fi
if [[ -n ${NUMA_INTERLEAVE:-} ]]; then
  command -v numactl >/dev/null || { echo 'NUMA_INTERLEAVE requires numactl.' >&2; exit 1; }
  arguments=(numactl "--interleave=$NUMA_INTERLEAVE" "${arguments[@]}")
fi
exec "${arguments[@]}"
