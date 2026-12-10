# Upstream integration status

The public multi-slot branch snapshot at `87d43898e417903fc044470a021dc86bd6d5b3a9` was merged with upstream `sfumato-ai/seppia` main at `2582038be933811be79ea593e87638ebe423ecee`. This is the v0.6.4 source line. The branch name `multislot-v0.6.3` is retained so existing clone instructions and links continue to work.

The merge preserves the published multi-slot history as an ancestor. It also imports upstream's current license and enterprise notice, startup license banner, Windows and HUD updates, runtime fixes, vision fixes, and QSA barrier changes. The resolver adapted upstream's Qwen prefill progress reporting to the feature branch's resumable chunk interface: it reports the initial token total when a continuation begins and reports completed tokens after each bounded chunk.

The feature's native multi-slot scheduler, shared target and DFlash2 weights, private per-slot state, suffix/corpus paths, committed-tail QSA restore repair, public example, native client, and original benchmark materials remain in the merged tree. Upstream's barriers at the beginning of both `radix_select_slice_512` and `radix_select_u64_512` are retained alongside the feature's committed-tail restoration fix.

## Validation boundary

Revision `591f39f7ae35261c8ad5ff95129d90aa2b86e17c` is the v0.6.3-based engine source previously built and tested with real two-slot Linux/SM86 inference. The recorded 30K and final 150K results describe that source and its tested runtime profile. They do not measure the merged v0.6.4 source.

For this source update, the CPU-only CMake workflow passed all 35 tests, strict performance lint reported zero violations, all five public Python tests passed, and the project's GCC 13 syntax-only check passed for the Qwen and CUDA-engine C++ translation units. These checks did not launch CUDA or access a GPU.

This upstream-integrated source has not been deployed or run against a model or GPU. The checks above do not establish GPU correctness, runtime performance, CUDA register/spill behavior, Windows support, larger-N support, or compatibility with other models and GPUs.

The README line-count table remains pinned to the original published snapshot and excludes documentation and data exactly as originally defined. It is not a count of this integration merge.
