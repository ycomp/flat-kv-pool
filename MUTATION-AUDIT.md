# Planted-Bug Mutation Audit

Verifies that our automated test suite catches realistic bugs planted one at a time in a scratch copy, while the unmodified draft passes cleanly.

## 1. Core Pool Logic Fault Injections (Verified in `test-flat-kv-pool.cpp` & `test_flat_kv_pool_cuda.cpp`)

| Planted Bug | Harness | Caught? | Observed Signal |
|---|---|---:|---|
| `break_evict`: swap oldest/newest idle LRU eviction victim | `test-flat-kv-pool.exe` (256K oracle) | YES | Non-zero exit / exception on `LRU order hash mismatch` |
| `break_slot`: alias miss destination to physical slot 0 | `test-flat-kv-pool.exe` (256K oracle) | YES | Non-zero exit / exception on `Duplicate or invalid physical slot` |
| `break_gather`: flip 1 byte (`^= 0x5A`) in gathered K row | `test-flat-kv-pool.exe` (256K oracle) | YES | Non-zero exit / exception on `Gathered K byte mismatch` |
| `CUDA 3f-neg`: poison GPU sink rows without `sync_sink_from_archive()` | `test-flat-kv-pool-cuda` (`sm_75`, `sm_86`, `sm_89`) | YES | Attention diverged (`max_abs_diff = 1.876e+03`) |

## 2. Claim-Checker, Prompt, Chart-Geometry & Evidence-Integrity Mutations (Scratch Copy)

| Planted Bug | Target File | Caught? | Exit | Verifier Output |
|---|---|---:|---:|---|
| M1: README headline decode tok/s inflated by +1.00 | `README.md` | YES | `1` | `CLAIM CHECK FAIL: README Summary missing exact decode median 38.13 for flat-256k-q8q4` |
| M2: decode_speed.svg label value altered (+5.00 tok/s) | `charts/decode_speed.svg` | YES | `1` | `CLAIM CHECK FAIL: charts/decode_speed.svg disagrees with deterministic raw-evidence rendering (text or bar geometry altered)` |
| M3: Post-hoc edit to pre-registered PLAN.md | `PLAN.md` | YES | `1` | `CLAIM CHECK FAIL: PLAN.md SHA-256 mismatch: expected 218052fbdb8c81117e5671b0b45f292c7de11105e72c03d52b21e992858dc602, got 7bc3e816c345c46753673db0a9cdb595385cf0866405c26666d399404d91353f` |
| M4: Tampered summary_metrics.json VRAM % | `evidence/summary_metrics.json` | YES | `1` | `CLAIM CHECK FAIL: evidence/summary_metrics.json disagrees with independent raw evidence recomputation!` |
| M5: Tampered unified patch file | `patches/flat-kv-pool-b13526.patch` | YES | `1` | `CLAIM CHECK FAIL: patch SHA-256 mismatch: expected 4afffbc12425f16cee700505fa8a6b2895e87c038696f04ac1759c2ccfbbc73c, got 1dd4772ecd117a059ee45245ca1c9c67fef9748a043278fbe7315fc010e6cdb3` |
| M6: Failed CUDA unit test flag in raw evidence | `evidence/step5-cuda-check.json` | YES | `1` | `CLAIM CHECK FAIL: evidence/step5-cuda-check.json cuda_unit_test.passed is not true` |
| M7: Flipped per-prompt pass flag with stale stored total | `evidence/paper-bench.json` | YES | `1` | `CLAIM CHECK FAIL: Raw evidence consistency error: Part B aggregate mismatch for flat-128k-reinvest: stored 45/50 != recomputed 44/50` |
| M8: Tampered pinned prompts/prompts_50.json | `prompts/prompts_50.json` | YES | `1` | `CLAIM CHECK FAIL: prompts/prompts_50.json LF SHA-256 (a25df1f02bae00ef64923003de0902b49a21eb918e4b4981982c41e77e94e71b) != PLAN.md pre-registered SHA-256 (613f7a257b8cf48dedccd0aa0831e3e10b12c206eac1b1c6951304ce1472519f)` |
| M9: Deceptive bar width in charts/vram_scaling.svg (text unchanged) | `charts/vram_scaling.svg` | YES | `1` | `CLAIM CHECK FAIL: charts/vram_scaling.svg disagrees with deterministic raw-evidence rendering (text or bar geometry altered)` |
| M10: Altered Part A non-headline min_free_mib table cell | `README.md` | YES | `1` | `CLAIM CHECK FAIL: README.md Section 4.2 Part A row `flat-128k-reinvest` missing exact value '1,643 MiB' in row: | `flat-128k-reinvest` (`pool=112`, `moe=2560`) | 109,609 | **`599.28 tok/s`** (8.82) `[580.34, 605.82]` | **`56.22 tok/s`** (5.81) `[50.19, 58.73]` | `63.91 tok/s` (`4.80 s`) | `2,643 MiB` | `15/15` / `15/15` |` |
| M11: Altered Section 4.5 multi-GPU L4 min_free_mib cell | `README.md` | YES | `1` | `CLAIM CHECK FAIL: README.md Section 4.5 L4 row `l4-flat-auto-256k-same-moe` missing exact value '6,050 MiB' in row: | **NVIDIA L4 24 GB** (`sm_89`, Linux) | `l4-flat-auto-256k-same-moe` | 256K | `auto -> 112 MiB` (`135.91 MiB`) | `12,288 MiB` | 98,671 | `196.91 tok/s` (`-3.7%`) | **`37.64 tok/s`** (`+17.1%`) | **`7,050 MiB`** (`+2,308`) | `3/3` |` |
| M12: Replaced CUDA 3j-3 max_abs_diff=0.000e+00 with diff=1.000e+00 | `evidence/step5-cuda-check.json` | YES | `1` | `CLAIM CHECK FAIL: evidence/step5-cuda-check.json positive CUDA test missing parseable max_abs_diff=: [PASS] CUDA 3j-3: general_kernel single-token decode attending group 65536: diff=1.000e+00 (fill=6, misses=2)` |
| M13: Last digit of a v1.3 table number changed | `README.md` | YES | `1` | `CLAIM CHECK FAIL: README.md v1.3 section differs from evidence/v13-*.json` |
| M14: v1.1 and v1.3 swapped in the raw runs | `evidence/v13-attention-step.json` | YES | `1` | `AssertionError: the sentence on what is slower no longer fits` |
| M15: Every raw v1.3 time changed by 0.001 ms | `evidence/v13-attention-step.json` | YES | `1` | `CLAIM CHECK FAIL: README.md v1.3 section differs from evidence/v13-*.json` |
| M16: A case where v1.3 is slower than stock written as faster | `README.md` | YES | `1` | `CLAIM CHECK FAIL: README.md v1.3 section differs from evidence/v13-*.json` |
| M17: A round removed from the raw runs | `evidence/v13-attention-step.json` | YES | `1` | `not exactly 3 rounds: v1.1 131072 prefill-near` |
| M18: Last digit of a gain in the v1.3 summary changed | `README.md` | YES | `1` | `CLAIM CHECK FAIL: README.md v1.3 section differs from evidence/v13-*.json` |
| M19: Changed the v1.3 facts file | `evidence/v13-facts.json` | YES | `1` | `CLAIM CHECK FAIL: README.md v1.3 section differs from evidence/v13-*.json` |
| M20: Tampered patch checksum file | `patches/flat-kv-pool-b13526.patch.sha256` | YES | `1` | `CLAIM CHECK FAIL: patch SHA-256 mismatch: expected 0000000000000000000000000000000000000000000000000000000000000000, got 4afffbc12425f16cee700505fa8a6b2895e87c038696f04ac1759c2ccfbbc73c` |

**Overall verdict:** PASS (20/20 claim/evidence/prompt/chart mutations caught + 4/4 core pool/CUDA fault injections caught; unmodified draft passes `check_claims.py` exit `0`).
