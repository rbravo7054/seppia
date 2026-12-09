# Native slot design

## Shared and private state

The host scheduler admits jobs into a configurable slot vector. Every active slot owns its session and continuation state. Immutable target model weights, DFlash2 weights and the expert cache remain shared. Qwen4 supplies independent KV/GDN state, token positions and speculative bookkeeping for each slot; DFlash2 rings and suffix histories are private.

Execution is cooperative: prefill chunks and decode/speculation steps yield so another slot can advance. One long monolithic model call is not held for an entire response. This work does not implement a packed multi-request target matrix or independent simultaneous GPU kernel streams. Native counters prove independent job progress rather than treating a waiting queue as a second decoder.

## Admission, cancellation and state restoration

The requested serving capacity is checked against the actual engine allocation. A queued third request waits until a running slot releases. Cancelling one client frees that slot while the other job continues. Normal protocol stop and disconnect/cancellation have separate attribution. An idle slot can preserve and restore its conversation state; cold/warm verification checks the actual reused-token count and native request ID.

The allocation preflight accounts for private per-slot state and remaining full-context growth, while excluding shared drafter weights from the incremental slot estimate. KV growth can retire shared expert cache positions to make room for context. Sharing model weights therefore avoids duplicate model copies but does not make additional context free.

## QSA committed-tail restoration

Narrow speculative rejection could leave tentative raw QSA rows in a partial index block. The repair preserves the committed tail and restores accepted raw state before rebuilding the normalized/rotated block. A separate matched control carries the same repair so the slot comparison does not confuse rollback semantics with scheduling changes.

The helper passed 144 raw-tail and 144 subsequent FP8 normalized/rotated oracle cases. A negative control without restoration failed. The SM86 helper audit reported 20 registers and zero stack/local/shared bytes and no register spill loads/stores. These are state/kernel checks, not a full-model global-quality proof.

## Validation scope

The source revision passed 35 CPU tests, strict performance lint, no-drafter and DFlash2 native functional comparisons, actual paired progress, cancellation/queued-third tests, structured JSON and tool-result round trips, matched 30K natural output tests and near-capacity context/reuse checks. Suffix-only and hybrid corpus tests used separate opt-in trace builds to attribute real lookup/proposal/acceptance paths; the trace patch is not included in the minimal production engine.

One-slot and corresponding two-slot outputs matched within the declared tested modes and cache conditions. Plain single-token and speculative execution may still differ numerically through inherited GPU paths. The demonstrated tests are not a claim of bitwise equivalence across all modes, models, quantizations, architectures or arbitrary inputs.

The CUDA multi-slot path explicitly requires `family_name() == "qwen4"` and a fixed context. Other model implementations retain their existing single-slot behavior. The engine exposes configurable N but native validation covered two; increasing N needs its own memory/performance/correctness tests.
