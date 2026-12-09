# Seppia: experimental native multi-slot serving

I wanted to run two independent agents on one GPU while keeping Seppia's fast decoding and avoiding a second copy of the model. This branch adds native serving slots with shared model and drafter weights, separate conversation state, and cooperative scheduling.

We developed and tested it through a human-in-the-loop collaboration with Codex agents. It is running on my Linux workstation with two 150,000-token slots. The source is intended to be useful beyond that workstation; the measured results below come from one RTX 3090 system.

**Status:** experimental, source-only fork of Seppia v0.6.3. Tested with Qwen4-35B-A3B UD-Q4_K_XL and DFlash2 on Linux/SM86. Two slots have native GPU validation; larger slot counts and other GPU/OS combinations need testing. Scheduling shares execution resources; this is not packed target batching or a promise of double throughput.

Upstream is [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia). The engine source matches our validated revision `591f39f7ae35261c8ad5ff95129d90aa2b86e17c`, based on upstream `d42194aed7479cf794520764b5d1d5e0fd26c704`. This release adds portable examples, a direct-native check client and sanitized results. The engine still reports `seppia v0.6.3`; identify this fork by its branch/commit as well as the version string.

## What changed

- `serve --slots N`, defaulting to one, with honest configured/allocated/busy capacity in the API.
- Shared target and DFlash2 weights with private KV, GDN, draft rings, suffix histories and conversation state for each slot.
- Cooperative prefill/decode scheduling, queue admission, cancellation and slot reuse.
- DFlash2 and suffix/hybrid paths preserved, with separate native verification of corpus lookup, acceptance, rejection and cross-slot isolation.
- A QSA committed-tail restoration fix after narrow speculative rejection, checked against CPU/GPU state oracles.

Multi-slot mode currently requires the Qwen4 model family and an explicit fixed context. The CUDA path rejects unsupported families instead of pretending they have multiple slots.

## Size of the enhancement

Compared with upstream `d42194aed7479cf794520764b5d1d5e0fd26c704`, the published multi-slot implementation at `bce0ae5fc1020c80117af3a257e6f5a37af939c7` has the following Git diff line counts:

| Area | Added | Removed | Net increase |
| --- | ---: | ---: | ---: |
| Engine (`src/`, `include/`) | 2,210 | 873 | 1,337 |
| Tests | 277 | 0 | 277 |
| Benchmark tools and launcher | 458 | 0 | 458 |
| **Total** | **2,945** | **873** | **2,072** |

Counts come from `git diff --numstat` and include comments and blank lines. Documentation and benchmark data are excluded. Some added lines replace existing code, so additions are not all new functionality.

## Measured results

All figures below use the existing Unsloth **UD-Q4_K_XL** weights and **Q8_0 PLE** table, FP8 KV and DFlash2. No expert skipping or output-forcing bias was enabled. Natural-output performance tests used temperature 0 and thinking disabled.

| Test | Result |
| --- | --- |
| Matched 30K warm solo, one-slot control | 196.87 client post-first tokens/s |
| Matched 30K warm solo, two slots allocated | 195.91 client post-first tokens/s, 0.49% lower |
| 30K warm pair, two active slots | 201.35 total output tokens / shared client wall second |
| Earlier Strata operating-profile warm pair | 191.86 total output tokens / shared wall second |
| Final 150K profile: warm 16K pair | 213.12 total output tokens / shared client wall second |
| Final 150K profile: warm 16K solo | 232.75 client post-first tokens/s |

The 30K Seppia campaign used 350K context per slot. Its 4.94% paired advantage over the recorded Strata profile is an operating-profile comparison: Strata used INT8 KV, MTP2 and four allocated 300K slots. It is not an isolated engine comparison. The final 16K answers were much shorter than the 30K outputs, so those rates should not be substituted for long-output results.

Eighteen natural-output responses in the 30K campaign produced 83,646 tokens and matched the corresponding repaired-control outputs within the declared cache conditions. These tests do not establish global quality equivalence or statistical significance.

[Benchmark methods and limits](docs/multislot/BENCHMARKS.md) · [Machine-readable results](benchmarks/multislot/results.json)

## Build and run

The upstream installer downloads upstream binaries. **Build this branch from source to get these slot changes.**

```bash
git clone --branch multislot-v0.6.3 https://github.com/rbravo7054/seppia.git seppia-multislot
cd seppia-multislot
cmake --preset sm86
cmake --build --preset sm86 --parallel 2

MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
DRAFTER=/path/to/DFlash2 \
PLE=/path/to/Q8_0-ple.gguf \
bash examples/serve-qwen4-multislot.sh
```

The example uses loopback port 8003, two 150K slots, a 21 GiB VRAM budget and 24 GiB host KV parking with disk parking disabled. These are the tested 24 GiB-card settings, not automatic sizing for every GPU. Model, PLE and drafter assets are separate downloads under their own licenses.

[Build requirements and configurable launcher](docs/multislot/BUILD.md) · [Architecture and correctness](docs/multislot/DESIGN.md)

## Tests

```bash
cmake --workflow --preset cpu-tests
python3 scripts/perf_lint.py --strict
python3 -m unittest discover -s tests/python -v
```

Our validated engine revision passed 35 CPU tests, strict performance lint, native two-slot tests, cancellation/queued-third checks, structured output/tool-result checks and near-limit context checks. The new public client has model-free tests. No additional production inference was generated while preparing this release.

For an **idle testing server**, the included client can send the same six exact-16K cold/warm solo/pair requests, with natural responses and no artificial output cap:

```bash
python3 tools/multislot_16k_check.py --execute \
  --base http://127.0.0.1:8003 --expected-context 150000 \
  --output ./multislot-check-001
```

This must observe both request IDs on distinct native slots; a queued pair does not pass as two-slot concurrency. The output path must be new. The checker talks directly to native `/v1/stats`; the workstation's private compatibility adapter is not required. Its packaging adaptation was checked with recorded data and a mock server, not a new GPU benchmark.

## Memory and compatibility

Both nearly 350K and nearly 200K slots completed simultaneously with independent retrieval tags and same-slot prefix reuse. Expert cache residency changed from 219/256 positions per layer at startup to 148/256 at 350K and 184/256 at 200K. Context consumes memory; it can reduce expert residency even though immutable model weights are shared. The final 150K cap passed the six 16K checks; full 150K occupancy was not separately measured.

Only Linux/RTX 3090 GPU execution and two slots are validated here. Upstream build presets also exist for other architectures; their presence is not a claim that this patch was GPU-tested there. Vision was disabled in the measured profile. No V100/P100 support claim or new multi-GPU tensor parallelism is made. Corpus assistance is preserved/tested but remains disabled in the deployed performance profile.

## License and attribution

Seppia and these derivative engine changes remain subject to the included [Business Source License 1.1](LICENSE), including its Additional Use Grant and production-use restrictions. This is source-available software, not an unrestricted Apache/MIT release. Preserve upstream notices and third-party licenses. Model weights are not included.

The original [upstream README](README.upstream.md), [contribution requirements](CONTRIBUTING.md) and [third-party notices](THIRD_PARTY_NOTICES.txt) are retained. Publishing this fork does not sign an upstream CLA or imply upstream endorsement.
