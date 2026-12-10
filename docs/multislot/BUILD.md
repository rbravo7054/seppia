# Build and launch

This production fork keeps the published name `multislot-v0.6.3` for continuity, while the integrated source is based on Seppia upstream through commit `2582038be933811be79ea593e87638ebe423ecee` (the v0.6.4 source line). The owner's current Z8 deployment uses the previously validated v0.6.3-based source with two 150,000-token slots. The original multi-slot implementation was GPU-validated before this integration; this combined source has not been deployed or GPU-validated. Record the checkout commit to distinguish it from upstream and from the validated deployment source.

## Requirements

Use CMake 3.28 or newer, a C++20 compiler, Ninja for the GPU presets and a compatible CUDA toolkit/driver. The validated artifact used GCC 13.3, CUDA 13.4.3 redistributables, nvcc 13.4.92 and cuBLASLt 13.8.0.4, compiled for SM86. No driver replacement or custom P2P kernel module is required by the slot patch.

The inherited presets are `sm86`, `sm89`, `sm120` and `sm121`. Choose the architecture appropriate to your GPU. Only SM86 execution was validated for this patch; Windows and other GPU presets need testing. A compatible architecture alone does not establish that a particular VRAM budget fits your GPU.

```bash
cmake --preset sm86
cmake --build --preset sm86 --parallel 2
./build/sm86/seppia serve --help
```

CPU-only validation needs no GPU or model:

```bash
cmake --workflow --preset cpu-tests
python3 scripts/perf_lint.py --strict
python3 -m unittest discover -s tests/python -v
```

## Model assets

The tested model was the existing Unsloth Qwen4-35B-A3B UD-Q4_K_XL GGUF, with the existing Q8_0 PLE n-gram table and compatible DFlash2 assets. The engine patch does not alter the model weights. Obtain those separately and retain their source revisions/checksums. An explicit `PLE` path is available for a separately stored n-gram table; otherwise upstream model-folder discovery applies.

Do not substitute another model, quantization or PLE format when attempting to reproduce the recorded rates. The public repository does not contain model weights, bundled CUDA libraries or local runtime credentials.

## Configurable example

`examples/serve-qwen4-multislot.sh` requires `MODEL` and `DRAFTER`. Optional settings:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SEPPIA_BIN` | `./build/sm86/seppia` | This branch's compiled native executable |
| `PLE` | unset | Optional external PLE GGUF |
| `SLOTS` | `2` | Native serving capacity; above two is untested |
| `CONTEXT` | `150000` | Maximum context tokens for each slot |
| `VRAM_BUDGET` | `21gb` | Tested setting for the 24 GiB card |
| `KV_HOST_BUDGET` | `24gb` | Host KV parking budget |
| `CUDA_DEVICE` | `0` | Index within CUDA-visible devices |
| `NUMA_INTERLEAVE` | unset | Optional numactl node list, such as `0,1` |
| `TEMPERATURE` | `0.3` | Serving default; recorded tests used 0 |
| `BIND_HOST` | `127.0.0.1` | Listener interface |
| `PORT` | `8003` | Native OpenAI-compatible endpoint |
| `MAX_QUEUE` | `4` | Waiting positions beyond the actual serving slots |

The example is deliberately explicit and does not install services, configure a firewall, modify power/clocks/fans, allocate a RAM disk, or pick NUMA nodes for the host. On the tested dual-socket machine the PLE file was already staged entirely on node 0 and expert host mappings were interleaved across nodes 0 and 1. Those are deployment choices, not hardcoded CPU requirements of the engine.

See [upstream integration status](UPSTREAM_INTEGRATION.md) for the merged source scope and validation boundary.

## Verify actual capacity

```bash
curl --fail http://127.0.0.1:8003/health
curl --fail http://127.0.0.1:8003/v1/stats
```

Require configured and allocated capacity to agree, the intended per-slot context, the expected model/drafter/KV, and distinct active IDs on distinct slots under paired use. `--max-queue 4` means four additional waiting positions, not four more running slots. The model/drafter weights are shared; private context allocation and expert-cache residency still impose memory limits. Multi-slot startup performs memory preflight and rejects unsupported family/context combinations.

For exact-16K inference checks, use `tools/multislot_16k_check.py` in an idle window. The client does not restart services, reset global caches, or tune the host. Its `--execute` flag explicitly opts into six inference requests. Reusing a previous test's prefixes can invalidate a cold result; use a freshly loaded idle testing instance or disposable isolated cache state when repeating a cold campaign. Preserve that invalid result rather than relabeling it cold.
