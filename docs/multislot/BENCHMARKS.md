# Measured results and reproduction

## Hardware and software

The native GPU tests ran on one HP Z8 G4 with two Xeon Platinum 8160 processors, an RTX 3090 FTW3 24 GiB and 384 GiB installed host RAM, running Ubuntu 24.04.5 LTS. The 3090 had a 255 W power limit, +50 MHz core offset and +250 MHz reported memory offset. These were held constant across matched arms. The second GPU was assigned to speech and was not an inference helper in these measurements.

The native source was `591f39f7ae35261c8ad5ff95129d90aa2b86e17c`, with a matched repaired one-slot control `36e34a4479d72b2c83ef3d20916ddc0d2687a34d`. The production binary SHA256 was `53217f5fa9400ac88ef3157dd197d53dc995ad4750aee2d9e31ddaae45535ee8`. Release documentation/client packaging does not change those engine source files, but a fresh build is not promised to reproduce that binary hash across toolchains.

The model was Unsloth Qwen4-35B-A3B UD-Q4_K_XL, the PLE was Q8_0 in node0 RAM, target expert host mappings were interleaved across nodes0/1, DFlash2 was enabled and KV was FP8. The profile used 21 GiB VRAM budget, 24 GiB host KV parking, no disk parking, no qcache, no vision and no corpus assistance. Serving temperature was 0.3; the controlled performance requests used temperature 0 and thinking off.

## 30K natural-output campaign

Exactly 30,000 input tokens were checked by the serving tokenizer. Each arm ran cold solo, two warm solo repetitions, cold pair and two warm pair repetitions. Responses had no artificial output cap and stopped naturally. Across both arms there were 18 responses and 83,646 generated tokens. Corresponding cache-conditioned outputs matched, with real target-accepted DFlash2 tokens. Native paired snapshots showed independent progress for both request IDs.

| Phase, two allocated slots | Per-request client post-first tokens/s | TTFT seconds | Total output / shared wall second |
| --- | --- | --- | --- |
| Cold solo |191.92 |7.076 |141.93 |
| Warm solo1 |196.07 |0.0090 |195.98 |
| Warm solo2 |195.74 |0.0067 |195.67 |
| Cold pair |115.56 /100.33 |11.216 /11.203 |164.49 |
| Warm pair1 |115.67 /100.43 |0.0222 /0.0105 |201.42 |
| Warm pair2 |115.58 /100.36 |0.0194 /0.0074 |201.27 |

Warm solo median was 195.91 versus 196.87 for the repaired one-slot control: -0.49%. Warm paired shared-wall median was 201.35. The recorded Strata operating profile was 191.86, a 4.94% difference, but its INT8 KV/MTP2/four 300K settings differ from Seppia's FP8/DFlash2/two 350K. This comparison does not isolate a single implementation change. Only two warm repetitions were performed; statistical significance was not established.

## Final 150K context profile

The deployed cap was subsequently reduced to150,000 tokens per slot. Six exact16,384-token cold/warm solo and paired requests passed. All produced the expected retrieval marker and stopped naturally, with exact native/wire attribution and correct cold/warm reuse. Both paired phases had distinct active slot IDs; queueing is not counted as two-slot execution.

| Phase | Client post-first tokens/s, each | Total output / shared wall second |
| --- | --- | --- |
| Cold solo |186.62 |62.84 |
| Warm solo |232.75 |225.25 |
| Cold pair |102.88 /106.67 |76.59 |
| Warm pair |106.91 /110.70 |213.12 |

These expected answers were 367, 365 and 375 tokens, much shorter than the30K campaign outputs. They verify restart behavior and context/cache handling; they are not a replacement for long-output speed measurements. Warm solo and paired rates were within 1% of the preceding200K restart check.

## Metric definitions

Shared-wall throughput is **all generated tokens in the pair divided by latest client completion minus earliest client start**. It includes prompt work and cache restoration. Do not add per-request rates measured over different response intervals to claim an aggregate.

Native decode throughput uses the native generation record, which excludes the first token from its numerator. Client post-first figures use the client first-visible-to-stream-end interval and the recorded completion token count. They are different timing boundaries, especially for short replies and speculative chunks.

Cold means measured zero prefix reuse; warm means reuse confirmed in native/wire telemetry. A new chat alone does not establish cold engine state.

## Near-limit context and memory

Two349,900-token inputs completed concurrently, returned the correct independent retrieval tags, and extended on their own native slots with 349,916/349,913 reused tokens. The same checks later passed with two 199,900-token inputs and 199,916/199,918 reused tokens. The short functional JSON responses were below a 48-token ceiling; those tests were allocation/state checks, not long-output decode benchmarks.

Startup expert cache was 219/256 positions per layer. At near350K it reached 148/256; at near 200K, 184/256. Those are cache-capacity measurements, not counts of unique weights transferred or proof that every retired slot had an occupant. Model weights remain in host RAM. Full 150K occupancy was not separately measured; its standing16K solo/pair checks passed.

## Source and functional validation

- 35 CPU tests passed for the exact engine source; strict performance lint passed.
- Native no-drafter and DFlash2 solo controls matched corresponding candidate outputs; actual two-slot progress and request-ID attribution were observed.
- Queued third request, cancelled-client slot release and surviving-job progress passed.
- Structured JSON and a real tool-result roundtrip 37×19→703 passed.
- Suffix-only and hybrid corpus tests showed real lookup, verification and accepted tokens, including ordinary temperature 0.3 without forced output bias. Builders retained byte-identical format. Separate trace builds instrumented those tests; trace code is not in the minimal production source.
- The QSA tail helper passed 144 raw-state and 144 next-FP8-block oracle cases; the no-restore negative control failed. The helper had zero measured register spills on SM86.

## Reproduce

Build this branch, use the same model/PLE/drafter formats and run the example launcher. For the included exact16K fixture:

```bash
python3 tools/multislot_16k_check.py --execute \
  --base http://127.0.0.1:8003 --expected-context 150000 \
  --output ./multislot-check-001
```

Use a newly loaded idle testing engine for a fresh cold campaign. The checker refuses an existing output directory, checks fixture hashes/token counts, requires normal completion, verifies actual reuse, and requires matching active native IDs. It generates six inference requests only with `--execute`. It does not load/download a model, restart a service or reset the host. An interrupted or invalid run remains on disk.

The public native endpoint adapter in this client was validated against recorded stats and mock HTTP responses. That packaging adaptation was not run as a new live GPU campaign during publication. [results.json](../../benchmarks/multislot/results.json) contains allowlisted numeric receipts; private deployment paths, account identities and real user prompts are excluded. The included16K fixture contains only synthetic benchmark text.
