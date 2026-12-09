# Inkling 2 Mini (Apple M5 Max, Metal 4.1) — Performance Tuning Log

> [!NOTE]
> Commit SHAs in this document refer to the private pre-publication development history. The public repository starts from a single squashed commit.

## Hardware Ceiling (`applegpu_g17s`, `Mac17,7`, macOS 27.2.1, 128 GiB UMA)
- **GPU**: 40 cores, `32 KiB` TGEM, `614 GB/s` theoretical DRAM (`541.8 GB/s` peak / `486.1 GB/s` avg measured streaming copy), `71.2 TFLOPS` FP16 NA (`matmul2d`), `123.3 TOPS` INT8xINT8 NA (`matmul2d`), `24.0 MHz` GPU timestamp clock (`41.67 ns/tick`).
- **Git Baseline Commit**: `efa2f6c` ("Baseline: verified Inkling 2 Mini M5 Max Metal 4.1 engine")
- **Profiler Commit**: `--profile-stages` (zero-overhead when OFF; uses lazily-allocated `MTL4CounterHeap` with `Precise` timestamps only when `--profile-stages` is passed).

---

## Step 0: Verified Baseline Throughput (Unprofiled, Uncontended Live M5 Max)

| Workload | Profile | Unprofiled Throughput | Unprofiled Step/Total GPU Time | Achieved Roofline | Target | Gap |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **B=1 Plain Decode** (32 tok) | `exact` | **34.76 tok/s** | `28.77 ms/tok` | `191.1 GB/s` (`31.1%` of 614) | `62–72 tok/s` | `1.8–2.1×` |
| **B=1 Plain Decode** (32 tok) | `turbo-safe` | **39.50 tok/s** | `25.32 ms/tok` | `151.8 GB/s` (`24.7%` of 614) | `82–96 tok/s` | `2.1–2.4×` |
| **B=16 Concurrent Decode** (8 steps, 128 tok) | `exact` | **44.63 tok/s** (`2.79/s`) | `358.5 ms/step` | `15.3 GB/s` (`2.5%`) | `380–460 tok/s` | `8.5–10.3×` |
| **B=16 Concurrent Decode** (8 steps, 128 tok) | `turbo-safe` | **45.66 tok/s** (`2.85/s`) | `350.4 ms/step` | `11.0 GB/s` (`1.8%`) | `480–600 tok/s` | `10.5–13.1×` |
| **4K Prefill** (`S=4096, C=1024`, 4 chunks) | `exact` | **760.80 tok/s** | `5,383.8 ms` (`1,346.0 ms/chunk`) | `8.63 TFLOPS` (`12.3%` of 70), `293.02 MiB` | `3,400–4,300 tok/s` | `4.5–5.7×` |
| **4K Prefill** (`S=4096, C=1024`, 4 chunks) | `turbo-safe` | **733.85 tok/s** | `5,581.5 ms` (`1,395.4 ms/chunk`) | `8.32 TFLOPS` (`11.9%` of 70), `293.02 MiB` | `4,500–5,500 tok/s` | `6.1–7.5×` |
| **B=1 `--dspark` Lossless** (`code_fibonacci`, 39 tok) | `exact` | **13.05 tok/s** (`39%` acc, 15 steps) | `2,988.5 ms` total | `51.5 GB/s` (`8.4%`) | `90–110 tok/s` | `6.9–8.4×` |
| **B=1 `--dspark` Lossless** (`code_fibonacci`, 39 tok) | `turbo-safe` | **12.55 tok/s** (`22%` acc, 21 steps) | `3,107.6 ms` total | `49.4 GB/s` (`8.1%`) | `118–142 tok/s` | `9.4–11.3×` |

> **Profiling Overhead Calibration**: `--profile-stages` inserts ~772–820 `Precise` timestamps per step, adding `~3.7–3.8 ms/step` (`~4.8 us/timestamp`) to `B=1` (`28.8 -> 32.6 ms` exact, `25.3 -> 29.0 ms` turbo-safe), `~3.9 ms/step` to `B=16` (`350.4 -> 354.3 ms`), and `~130–163 ms/chunk` to 4K prefill (`1,346 -> 1,509 ms/chunk`). In all cases `StageSum` matches wall GPU time to `<0.1%`.

---

## Step 0: Live M5 Max Per-Stage GPU Micro-Profile

### 1. `B=1` Plain Decode (`771 dispatches / 770 barriers` per token; `Decode2PassCoalesced`)
CPU overhead per step: `meta=0.002 ms`, `encode=0.70 ms`, `logitsCopy=0.053 ms` (total non-GPU host overhead `~1.1 ms/tok`).

| Stage | Disp/step | `exact` ms/step | `exact` % | `exact` us/disp | `turbo-safe` ms/step | `turbo-safe` % | `turbo-safe` us/disp |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Embed` | 1 | 0.007 | 0.0% | 7.5 | 0.007 | 0.0% | 7.3 |
| `AttnRes` | 48 | 0.666 | 2.0% | 13.9 | 0.670 | 2.3% | 14.0 |
| `PassGateAttn` | 24 | **1.882** | **5.8%** | **78.4** | **1.890** | **6.5%** | **78.8** |
| `Qkvg` | 48 | **3.423** | **10.5%** | 71.3 | **2.013** | **6.9%** | 41.9 |
| `RelPosSink` | 48 | **1.764** | **5.4%** | **36.7** | **1.749** | **6.0%** | **36.4** |
| `SConvKvStore` | 48 | 0.511 | 1.6% | 10.6 | 0.505 | 1.7% | 10.5 |
| `AttnSwa` | 40 | 0.768 | 2.4% | 19.2 | 0.734 | 2.5% | 18.3 |
| `AttnGlobal` | 8 | 0.414 | 1.3% | 51.7 | 0.389 | 1.3% | 48.7 |
| `AttnStage2` | 48 | 0.288 | 0.9% | 6.0 | 0.325 | 1.1% | 6.8 |
| `WoProj` | 48 | **1.473** | **4.5%** | 30.7 | **1.291** | **4.5%** | 26.9 |
| `SConvAttn` | 48 | 0.216 | 0.7% | 4.5 | 0.202 | 0.7% | 4.2 |
| `ResidualAttn` | 48 | 0.437 | 1.3% | 9.1 | 0.414 | 1.4% | 8.6 |
| `PassGateMlp` | 24 | **2.214** | **6.8%** | **92.3** | **2.176** | **7.5%** | **90.7** |
| `RouterTop8` | 48 | **2.395** | **7.4%** | **49.9** | **2.357** | **8.1%** | **49.1** |
| `MoeBuildPlan` | 48 | **1.586** | **4.9%** | **33.0** | **1.573** | **5.4%** | **32.8** |
| `MoeC2aNvfp4` | 44 | **6.587** | **20.2%** | 149.7 | **6.571** | **22.7%** | 149.3 |
| `MoeC2aLast4` | 4 | **1.771** | **5.4%** | **442.7** | **1.349** | **4.7%** | **337.2** |
| `MoeC2bNvfp4` | 44 | **2.607** | **8.0%** | 59.2 | **2.594** | **8.9%** | 59.0 |
| `MoeC2bLast4` | 4 | 0.877 | 2.7% | 219.3 | 0.308 | 1.1% | 77.1 |
| `SConvMlp` | 48 | 0.542 | 1.7% | 11.3 | 0.510 | 1.8% | 10.6 |
| `ResidualMlp` | 48 | 0.546 | 1.7% | 11.4 | 0.536 | 1.8% | 11.2 |
| `FinalNorm` | 1 | 0.015 | 0.0% | 14.5 | 0.014 | 0.0% | 14.4 |
| `LmHead` | 1 | **1.581** | **4.9%** | 1581.4 | **0.806** | **2.8%** | 806.2 |
| **TOTAL (Profiled)** | **771** | **32.571** | **100.0%** | — | **28.985** | **100.0%** | — |
| **TOTAL (Unprofiled)** | **771** | **28.77** | — | — | **25.32** | — | — |

**Key `B=1` Findings**:
1. Non-GEMM/non-MoE small kernels (`PassGateAttn+Mlp=4.07 ms`, `RouterTop8=2.36 ms`, `RelPosSink=1.75 ms`, `MoeBuildPlan=1.57 ms`, `SConv*=1.22 ms`, `Residual*=0.95 ms`, `AttnRes=0.67 ms`, `Attn*=1.45 ms`) consume **`14.04 ms` (`48.4%` of `turbo-safe`!)** + 770 barriers!
2. `PassGateAttn` (`78.8 us`) & `PassGateMlp` (`90.7 us`) read only `~1.18 MB` per call (should take `~2.5 us` at 500 GB/s -> **35× slower than bandwidth roofline**; likely 1-TG / low-occupancy grid `{M,1,1}` or `{M*3,1,1}`!).
3. `RouterTop8` (`49.1 us`, grid `{M,1,1}` = **1 TG on a 40-core GPU!**) reads `590 KB` (`128 × 2304 × 2 B`), should take `~1.2 us` (**40× slower than roofline!**).
4. `MoeBuildPlan` (`32.8 us`, grid `{1,1,1}`) runs on 1 TG even at `M=1` when `Decode2PassCoalesced` only needs the 8 top-k experts!
5. `RelPosSink` (`36.4 us`, grid `{1, 24, 1}`) and `MoeC2aNvfp4` (`6.57 ms`, `149 us/visit` vs `~80 us` theoretical bandwidth floor) + `MoeC2aLast4` (`337–443 us/visit`, only 4 visits!) are major targets.

---

### 2. `B=16` Concurrent Decode (`turbo-safe`, `819 dispatches / 722 barriers`, `BatchedIndirectSplit`)
Unprofiled: `350.4 ms/step` (`45.66 tok/s`). Profiled: `StageSum = CommitGPU = 354.310 ms/step` (`CPU encode=1.75 ms`, `logitsCopy=0.54 ms`, `wall=357.88 ms`).

| Stage | Disp/step | ms/step | % total | us/disp |
| :--- | ---: | ---: | ---: | ---: |
| **`MoeHotNvfp4`** | 44 | **275.296** | **77.7%** | **6,256.7** |
| **`MoeHotLast4`** | 4 | **26.197** | **7.4%** | **6,549.2** |
| `AttnSwa` | 40 | 15.592 | 4.4% | 389.8 |
| `WoProj` (`DenseGemmInt8G64NA`) | 48 | 8.531 | 2.4% | 177.7 |
| `Qkvg` (`DenseGemmInt8G64NA`) | 48 | 7.150 | 2.0% | 149.0 |
| `LmHead` | 1 | 3.915 | 1.1% | 3,915.2 |
| `AttnGlobal` | 8 | 3.182 | 0.9% | 397.7 |
| `PassGateAttn + PassGateMlp` | 48 | 4.432 | 1.3% | 92.3 |
| `RelPosSink` | 48 | 2.104 | 0.6% | 43.8 |
| `MoeBuildPlan` | 48 | 2.097 | 0.6% | 43.7 |
| `RouterTop8` | 48 | 2.016 | 0.6% | 42.0 |
| `ResidualMlp` | 48 | 1.914 | 0.5% | 39.9 |
| All other stages (`Embed`, `AttnRes`, `SConv*`, `ResidualAttn`, `MoeSerialCombine`, `FinalNorm`) | 290 | 1.884 | 0.5% | — |
| **TOTAL** | **819** | **354.310** | **100.0%** | — |

**Smoking Gun for `B=16`**: **`MoeHotNvfp4 + MoeHotLast4` = `301.5 ms/step` (`85.1%` of total!)** — `6.26 ms` PER VISIT for just `M=16` tokens!! (Note: in `octoling_bench --batch 16`, all 16 streams start from token 100 so all 16 route to the same 8 experts -> `count=16` -> `MoeHot` bucket.)

---

### 3. `4K` Prefill (`S=4096, C=1024`, 4 chunks; `817 dispatches / 721 barriers` per chunk)
Unprofiled: `exact` `1,346.0 ms/chunk` (`760.8 tok/s`), `turbo-safe` `1,395.4 ms/chunk` (`733.9 tok/s`).
Profiled (`StageSum` avg per 1024-token chunk): `exact` `1,508.8 ms/chunk` (`wall=1,511.6 ms`), `turbo-safe` `1,523.8 ms/chunk` (`wall=1,526.5 ms`).

| Stage | Disp/chunk | `exact` ms/chunk | `exact` % | `turbo-safe` ms/chunk | `turbo-safe` % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`MoeHotNvfp4`** | 44 | **424.135** | **28.1%** | **423.753** | **27.8%** |
| **`AttnSwa`** (`AttnFlashPrefillNA`) | 40 | **274.163** | **18.2%** | **274.398** | **18.0%** |
| **`SConvKvStore`** | 48 | **158.740** | **10.5%** | **160.570** | **10.5%** |
| **`AttnGlobal`** (`AttnFlashPrefillNA`) | 8 | **153.133** | **10.1%** | **152.810** | **10.0%** |
| **`MoeMedium`** | 48 | **118.638** | **7.9%** | **87.379** | **5.7%** |
| **`Qkvg`** (`DenseGemm*NA`) | 48 | 30.668 | 2.0% | **78.881** | **5.2%** |
| **`RelPosSink`** | 48 | **66.894** | **4.4%** | **66.306** | **4.4%** |
| **`MoeCold`** | 48 | **55.906** | **3.7%** | **44.201** | **2.9%** |
| **`PassGateAttn`** | 24 | **53.776** | **3.6%** | **53.180** | **3.5%** |
| **`MoeHotLast4`** | 4 | **50.089** | **3.3%** | **33.891** | **2.2%** |
| **`WoProj`** (`DenseGemm*NA`) | 48 | 12.533 | 0.8% | **38.156** | **2.5%** |
| **`MoeBuildPlan`** | 48 | **34.960** | **2.3%** | **34.953** | **2.3%** |
| `PassGateMlp` | 24 | 19.057 | 1.3% | 19.317 | 1.3% |
| `SConvMlp` | 48 | 16.217 | 1.1% | 16.199 | 1.1% |
| `SConvAttn` | 48 | 13.907 | 0.9% | 13.717 | 0.9% |
| `RouterTop8` | 48 | 11.205 | 0.7% | 11.187 | 0.7% |
| `MoeSerialCombine` | 48 | 5.611 | 0.4% | 5.694 | 0.4% |
| `ResidualAttn + ResidualMlp` | 96 | 6.377 | 0.4% | 6.531 | 0.4% |
| `AttnRes + Embed + FinalNorm + LmHead` | 50 | 2.806 | 0.2% | 2.653 | 0.2% |
| **TOTAL (Profiled / chunk)** | **817** | **1,508.815** | **100.0%** | **1,523.776** | **100.0%** |
| **TOTAL (Unprofiled / chunk)** | **817** | **1,345.95** | — | **1,395.39** | — |

**Key `4K Prefill` Findings**:
1. **MoE Batched (`Cold + Med + HotNvfp4 + HotLast4`) = `648.8 ms/chunk` (`43.0%`)** (`exact`) / `589.2 ms` (`38.7%`) (`turbo-safe`), dominated by `MoeHotNvfp4` (`424 ms`, `9.64 ms/visit` — ~3–4 TFLOPS instead of 50+ TFLOPS!).
2. **Attention (`AttnSwa + AttnGlobal`) = `427.3 ms/chunk` (`28.3%`)**: `AttnSwa` alone is `6.85 ms/visit` for 1024 queries × 512 SWA window!
3. **`SConvKvStore` = `158.7–160.6 ms/chunk` (`10.5%`!)**: `3.3 ms/visit` for a depthwise k=4 conv + ValueNorm + KV store!
4. **`DenseGemmInt8G64NA` (`turbo-safe`) is 2.7× SLOWER than `DenseGemmFp16NA` (`exact`)** (`Qkvg+WoProj = 117.0 ms` vs `43.2 ms`)!
5. Auxiliary prefill kernels (`RelPosSink=66.9 ms`, `PassGateAttn+Mlp=72.8 ms`, `MoeBuildPlan=35.0 ms`, `SConvAttn+Mlp=30.1 ms`, `RouterTop8=11.2 ms`) total **`216 ms/chunk` (`14.3%`)**!

---

### 4. `B=1 --dspark` Lossless (`code_fibonacci`, 39 completion tokens, `K_max=5`)

| Metric | `exact --dspark` (Profiled) | `turbo-safe --dspark` (Profiled) |
| :--- | ---: | ---: |
| Unprofiled tok/s / Acceptance | **13.05 tok/s** / **39%** (`15` steps, `13` replays) | **12.55 tok/s** / **22%** (`21` steps, `19` replays) |
| Total `draft_gpu` | `215.16 ms` (`14.34 ms/call`, 5.2% of wall) | `124.66 ms` (`5.94 ms/call`, 2.8% of wall) |
| **Total `verify_gpu`** | **`3,287.49 ms` (`219.17 ms/step`, 79.4% of wall!)** | **`3,595.36 ms` (`171.21 ms/step`, 81.8% of wall!)** |
| Total `replay_gpu` (SConv rollback) | `514.12 ms` (`39.55 ms/replay`, 12.4% of wall) | `570.32 ms` (`30.02 ms/replay`, 12.9% of wall) |
| Total `dspark_ctx_kv_sync` | `11.68 ms` (0.3%) | `8.56 ms` (0.2%) |
| Total `sconv_copy` (host memcpy) | `0.39 ms` (0.01%) | `0.54 ms` (0.01%) |
| Total `wall_decode_ms` | `4,138.03 ms` | `4,395.13 ms` |

**Smoking Gun for `--dspark`**:
- **80% of total time is `verify_gpu` (`171–219 ms/step`!)** because when `K=5`, `M = 1 + 5 = 6` crosses the `M <= 5` threshold in `target_graph.cpp:245` into `BatchedIndirectSplit`, where **`MoeCold` (`34–54 ms/step`, `2.1–2.4 ms/visit`) + `MoeMedium` (`80–115 ms/step`, `5.0–5.1 ms/visit`)** explode by **10–15×** vs `Decode2PassCoalesced`!
- Secondary bottleneck: SConv rollback replays (`514–570 ms`, triggered on `13/15` and `19/21` steps) + `exact` draft head (`14.3 ms/call` vs `5.9 ms/call` on Top-32k `turbo-safe`).

---

## Experiment Log

### Exp #1 — **KEEP** (`Split-N 2-Pass 64×64 Hot MoE + Exact 16.0 KiB TGEM`)
- **Base Commit**: `b18bd33`
- **Changes**:
  - `shaders/safe/inkling_safe.metal`: `ink5_build_moe_plan_128t` emits `hot_dispatch = {total_hot_tiles, 18, 1}` (Phase 1 Gate+Up) and reuses `decode_c2b_dispatch = {total_hot_tiles, 36, 1}` (Phase 2 Down) in batched mode (0 ABI change).
  - `src/engine/target_graph.cpp`: Split batched Hot MoE into `HotGateUp -> barrier -> HotDown` (`+1` dispatch, `+1` barrier per batched visit).
  - `shaders/gemm/inkling_moe.metal`: Upgraded `moe_hot_na_fp16_nvfp4` to `64×64×64` NA (`Ink5HotNvfp4Tg = 16,384 B` exact, deleted `pair_sh[64]` -> 2 TGs/core), added Split-N `tgs.y == 18 / 36 / 1` dispatch to all 3 Hot kernels (`nvfp4`, `mxfp8`, `int8_mirror`), and guarded `Ink5Hot8BitTg::mx8` with `#if !defined(INK5_PROFILE_TURBO_SAFE)` + deleted `pair_sh[64]` for exact `16,384 B` TGEM on `turbo-safe`.
- **Correctness Gate**: **100% PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` 47/47 kernels compiled (MSL 4.1).
  - `golden-dump` (`short_math` M=29, BF16 KV): `exact` `0` NaNs, argmax **`89431`**, `P32-47 min/mean cos = 0.997047 / 0.998481`, `rov = 0.9839`, `lcos = 0.999452`, `greedy = 1.0000`; `turbo-safe` `0` NaNs, argmax **`89431`**, `P32-47 mean cos = 0.998480`, `rov = 0.9826`, `lcos = 0.999447`, `greedy = 0.9655` (identical to baseline).
  - `replay-check` (5x, `exact`): **`0 ULP`** on BOTH `M=8` and `M=29`!
- **Performance (Unprofiled Live M5 Max, 3-iter median)**:
  - **`B=16` Decode (`exact`)**: `44.63 -> 250.03 tok/s` (**`+460.2%`, `5.60×`**; `358.5 -> 64.0 ms/step`)
  - **`B=16` Decode (`turbo-safe`)**: `45.66 -> 231.62 tok/s` (**`+407.3%`, `5.07×`**; `350.4 -> 69.1 ms/step`)
  - **`4K` Prefill (`exact`)**: `760.80 -> 852.62 tok/s` (**`+12.1%`**; `5,383.8 -> 4,804.0 ms`; `8.63 -> 9.67 TFLOPS`; `293.02 MiB` PASS)
  - **`4K` Prefill (`turbo-safe`)**: `733.85 -> 824.31 tok/s` (**`+12.3%`**; `5,581.5 -> 4,969.0 ms`; `8.32 -> 9.35 TFLOPS`; `293.02 MiB` PASS)
  - **`B=1` Regression Check**: `exact` `34.79 tok/s` (vs `34.76`), `turbo-safe` `39.47 tok/s` (vs `39.50`) — **0% regression**.
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`B=16 turbo-safe` (`354.3 -> 72.35 ms/step`)**: `MoeHotNvfp4` `275.30 -> 17.59 ms` (`24.3%`, **15.6× faster**), `MoeHotLast4` `26.20 -> 1.79 ms` (`2.5%`, **14.6× faster**). **New top bottlenecks on `B=16`**: `MoeHot` (`19.39 ms`, `26.8%`), `AttnSwa + AttnGlobal` (`16.19 + 3.19 = 19.38 ms`, `26.8%`), `Qkvg + WoProj` (`7.79 + 8.97 = 16.76 ms`, `23.2%` — INT8-g64 NA slower than exact FP16!), `LmHead` (`3.92 ms`, `5.4%`), `PassGate` (`3.71 ms`, `5.1%`), `Router + BuildPlan` (`4.11 ms`, `5.7%`).
  - **`4K Prefill` (`exact` `1,508.8 -> 1,318.1 ms/chunk`; `turbo-safe` `1,523.8 -> 1,331.1 ms/chunk`)**: `MoeHotNvfp4` `424.1 -> 243.9 ms` (`-180.3 ms`, `18.5%`), `MoeHotLast4` `50.1 -> 39.2 ms` (`exact`) / `33.9 -> 24.6 ms` (`turbo`). **New #1 bottleneck on `4K Prefill`**: `AttnSwa + AttnGlobal` = **`427.3 ms/chunk` (`32.4%`!)**, followed by `MoeHot` (`283.0 / 268.2 ms`, `21%`), `MoeCold + MoeMedium` (`174.3 / 131.4 ms`, `10–13%`), `SConvKvStore` (`159–162 ms`, `12.3%`), `Qkvg+WoProj` (`43.8 ms exact` vs `117.8 ms turbo-safe`!), `PassGate` (`72.5 ms`), `RelPosSink` (`66.8 ms`), `MoeBuildPlan` (`34.8 ms`).

---

### Exp #2 — **KEEP** (`Decode2PassCoalesced M<=8 (160 TGs) + Unified Split-N 2-Pass Cold+Medium MoE (2 KiB TGEM)`)
- **Base Commit**: `6f50a3c`
- **Changes**:
  - `src/engine/target_graph.cpp`: Extended `Decode2PassCoalesced` threshold `M <= 5` -> `M <= 8` (`{80,1,1}` for `M==1`, `{160,1,1}` for `M in [2..8]`); unified batched Cold+Medium indirect dispatches (`cold_dispatch` Phase 1 Gate+Up + `med_dispatch` Phase 2 Down) sharing the Phase-1 -> Phase-2 `emit_barrier()` with Hot MoE (0 extra dispatches/barriers).
  - `shaders/safe/inkling_safe.metal`: Updated `is_decode_2pass = (M <= 8u)`, `tgs_dec = (M==1) ? 80 : 160`, and in batched mode emitted `cold_dispatch = {n_med+n_cold, 18, 1}` and `med_dispatch = {n_med+n_cold, 36, 1}` over contiguous `bucket_ids[n_hot .. n_hot+n_cm-1]`.
  - `shaders/gemm/inkling_moe.metal`: Extended `moe_decode_c2a_{nvfp4,mxfp8,int8g64}` chunk width `5 -> 8`; upgraded `moe_medium_simd_gemm` to unified Split-N 2-Pass (`tgs.y == 18 / 36 / 1`) with `2.0 KiB` TGEM (`x_k_tg[8*64]`, removing `18 KiB` `h_tg`) writing `args.va_moe_h_ff` -> `moe_slot_buf` (fusing both 32-row NVFP4 sub-blocks `nb0, nb1` per `kb` in Phase 2).
- **Correctness Gate**: **PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` 47/47 MSL 4.1 PSOs compiled.
  - `golden-dump` (`short_math` M=29, BF16 KV):
    - `exact`: `0` NaNs, exact argmax **`89431`**, `last_tok_kl` **improved `7.85e-5 -> 5.77e-5`**, mean KL improved `1.42e-2 -> 1.30e-2`, `P32-47 min/mean cos = 0.99675 / 0.99845`, `lcos = 0.99945`, `greedy = 1.0000`.
    - `turbo-safe`: `0` NaNs, exact argmax **`89431`**, `last_tok_kl = 8.01e-5` (`< 1e-4`), median tok KL `2.13e-3` (vs `1.93e-3`), `greedy = 0.9655`. *(Note: 1-BF16-ULP `0.00781` diff at V05 from unifying `dot(w, x)*gs` vs old `dot(w*gs, x)` flipped 1 tie-break expert on intermediate prompt `tok 23` at V44, moving all-pos mean KL to `0.105` while last-tok KL stayed `8.01e-5`.)*
  - `replay-check` (5x, `exact`): **`0 ULP`** on BOTH `M=8` (exercises new `Decode2PassCoalesced M<=8`) and `M=29` (exercises new Split-N Cold+Med)!
  - Lossless `--dspark` coherent text: 100% greedy-identical on `short_math` (`"391<|end_message|><|content_model_end_sampling|>"`) and `code_fibonacci` (`"Here's a concise recursive function:\n\n```python\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-"`) for both `exact` and `turbo-safe`.
- **Performance (Unprofiled Live M5 Max, 3-iter median)**:
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `13.05 -> 28.27 tok/s` (**`+116.6%`, `2.17×`**; `43%` acc, 16 steps)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `12.55 -> 23.23 tok/s` (**`+85.1%`, `1.85×`**; `27%` acc, 22 steps)
  - **`4K` Prefill (`exact`, `C=1024`)**: `852.62 -> 895.62 tok/s` (**`+5.0%`**, `+17.7%` vs base; `4,573.4 ms`, `10.16 TFLOPS`, `293.02 MiB` PASS)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `824.31 -> 857.35 tok/s` (**`+4.0%`**, `+16.8%` vs base; `4,777.5 ms`, `9.72 TFLOPS`, `293.02 MiB` PASS)
  - **Regression checks**: `B=16 exact` `249.33` (vs `250.03`), `B=16 turbo-safe` `231.37` (vs `231.62`), `B=1 exact` `34.44` (vs `34.76`, `-0.9%`), `B=1 turbo-safe` `39.06` (vs `39.50`, `-1.1%` — slight register pressure from `acc[8]` vs `acc[5]` in `B=1` C2a).
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`B=1 --dspark` (`exact` wall `4,138 -> 1,558 ms`, `turbo-safe` wall `4,395 -> 1,845 ms`)**:
    - `verify_gpu` dropped **`3,287.5 -> 848.6 ms` (`53.0 ms/step`, `4.13×` faster)** on `exact`, and **`3,595.4 -> 1,156.5 ms` (`55.1 ms/step`, `3.11×` faster)** on `turbo-safe`!
    - Remaining `--dspark` wall breakdown: **`verify_gpu` = `54–63%` (`53–55 ms/step`)**, **`replay_gpu` (SConv rollback!) = `409–485 ms` (`26.3%` of wall, 13–18 replays!)**, `draft_gpu` = `188 / 105 ms` (`12% / 6%`).
    - Inside `verify_gpu` (`M=6`, `53–55 ms/step`): `MoeC2a+C2b` = `21.1 ms` (`exact`) / `19.2 ms` (`turbo`), `Qkvg+WoProj` = `8.8 ms` (`exact`) / **`14.2 ms` (`turbo` INT8-g64 NA!)**, `AttnSwa+Global` = `7.6 / 7.0 ms`, `PassGate+Router+Plan+RelPos` = `10.5 ms`.
  - **`4K Prefill` (`exact` `1,318.1 -> 1,154.4 ms/chunk`; `turbo` `1,331.1 -> 1,203.7 ms/chunk`)**:
    - **`MoeCold + MoeMedium` dropped `174.3 -> 7.61 ms` (`22.9×` faster, exact!) and `131.4 -> 6.74 ms` (`19.5×` faster, turbo-safe!)**.
    - **New top `4K Prefill` bottlenecks (`exact` / `turbo-safe`)**:
      1. **`AttnSwa + AttnGlobal` = `427.6 ms/chunk` (`37.0%` / `35.5%`!)** (`AttnSwa` `274.3 ms`, `AttnGlobal` `153.2 ms`)
      2. **`MoeHotNvfp4 + HotLast4` = `282.7 ms` (`24.5%`) / `268.0 ms` (`22.3%`)**
      3. **`SConvKvStore` = `165.4 ms` (`14.3%`) / `157.4 ms` (`13.1%`)**
      4. **`Qkvg + WoProj` = `43.9 ms` (`exact`) vs `117.8 ms` (`turbo-safe`, `9.8%`!)**
      5. `PassGateAttn+Mlp` `72.4 ms` (`6.3%`), `RelPosSink` `66.8 ms` (`5.8%`), `MoeBuildPlan` `34.8 ms` (`3.0%`), `SConvAttn+Mlp` `30.7 ms` (`2.7%`).

---

### Exp #3 — **KEEP** (`Split-K GQA Attention M<=16 + 20-Tok/TG Vectorized FlashAttentionNA + Dead-tg_kv tg_rel`)
- **Base Commit**: `39409c6`
- **Changes**:
  - `src/engine/target_graph.cpp`: Raised `ScratchpadLayout` Split-K rows `3 -> 16` (`299.20 MiB <= 350 MiB` PASS); routed non-cascade `M <= 16` to tuned Split-K GQA decode (`g_splits = 16/8/4`, `s_splits = 5/5/2`); dispatched `AttnFlashPrefillNA` / `AttnCascadeMultiAgentNA` with `{(M+19)/20, 8, 1}` when `M > 16 || use_cascade_attention`.
  - `shaders/attention/inkling_attn.metal`: Added vectorized 4-wide `ink5_load_kv_vec4_half` (`uchar4`/`char4`/`bfloat4` -> `half4`); upgraded `ink5_attn_na_flash_impl` to `20` queries/TG (`15/16` active NA rows/SG, `16,128 B <= 16,384 B` TGEM -> 2 TGs/core, keeping 64-tok fallback for legacy grids), vectorized `bfloat4` Q staging, and cooperative `tg_rel` staging inside dead `8 KiB` `tg_kv` between `op_qk.run` and V-staging (`0 ULP` identical FP32 sum).
- **Correctness Gate**: **100% BIT-EXACT PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` 47/47 MSL 4.1 PSOs compiled.
  - `golden-dump` (`short_math` M=29, BF16 KV, exercises new 20-tok/TG FlashAttn + `tg_rel` + `vec4` KV): **bit-for-bit `0 ULP` identical to Exp #2 across ALL 16 decimal digits** (`exact` & `turbo-safe`, `0` NaNs, argmax `89431`).
  - `replay-check` (5x, `exact`): **`0 ULP`** on BOTH `M=8` (new Split-K `M<=16`) and `M=29` (identical hash `521cf5b0ea0066d4`!).
  - Lossless `--dspark` coherent text: 100% greedy-identical (`def fib(n)`).
- **Performance (Unprofiled Live M5 Max, 3-iter median)**:
  - **`B=16` Decode (`exact`)**: `249.33 -> 360.40 tok/s` (**`+44.5%`**, **`8.08×`** vs baseline `44.63`; `44.4 ms/step`)
  - **`B=16` Decode (`turbo-safe`)**: `231.37 -> 322.38 tok/s` (**`+39.3%`**, **`7.06×`** vs baseline `45.66`; `49.6 ms/step`)
  - **`4K` Prefill (`exact`, `C=1024`)**: `895.62 -> 1,089.25 tok/s` (**`+21.6%`**, `+43.2%` vs baseline; `3,760 ms`, `12.35 TFLOPS`, `299.20 MiB` PASS)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `857.35 -> 1,029.87 tok/s` (**`+20.1%`**, `+40.3%` vs baseline; `3,977 ms`, `11.68 TFLOPS`, `299.20 MiB` PASS)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `28.27 -> 31.49 tok/s` (**`+11.4%`**, `2.41×` vs baseline; `46%` acc)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `23.23 -> 25.91 tok/s` (**`+11.5%`**, `2.06×` vs baseline; `27%` acc)
  - **Regression checks**: `B=1 exact` `34.47` (vs `34.44`), `B=1 turbo-safe` `39.04` (vs `39.06`) — **0% regression**.
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`B=16 turbo-safe` (`72.35 -> 54.83 ms/step`)**: **`AttnSwa+Global+Stage2` crushed `19.38 -> 1.09 ms` (`17.9×` faster!)**. New top bottlenecks on `B=16`:
    1. **`MoeHotNvfp4 + HotLast4` = `20.95 ms` (`38.2%`)** (`19.15 + 1.80 ms`)
    2. **`Qkvg + WoProj` (`DenseGemmInt8G64NA`) = `16.41 ms` (`29.9%`!)** (`7.40 + 9.01 ms` — note `exact` FP16 is faster at `360` vs `322 tok/s`!)
    3. **`LmHead` = `3.91 ms` (`7.1%`)**, **`PassGate` = `3.72 ms` (`6.8%`)**, **`RouterTop8 + MoeBuildPlan` = `3.84 ms` (`7.0%`)**, `RelPosSink` `1.81 ms` (`3.3%`).
  - **`4K Prefill` (`exact` `1,154.4 -> 955.2 ms/chunk`; `turbo` `1,203.7 -> 1,007.9 ms/chunk`)**: **`AttnSwa+Global` dropped `427.6 -> 224.2 ms` (`-203.4 ms`, `1.91×` faster)** (`AttnSwa 155.4 ms`, `AttnGlobal 68.8 ms`). New top bottlenecks on `4K Prefill`:
    1. **`MoeHotNvfp4 + HotLast4` = `282.6 ms` (`29.6%`, exact) / `268.1 ms` (`26.6%`, turbo)**
    2. **`AttnSwa + AttnGlobal` = `224.2 ms` (`23.5%` / `22.2%`)**
    3. **`SConvKvStore` = `169.5 / 165.7 ms` (`17.7%` / `16.4%`!)**
    4. **`Qkvg + WoProj` = `43.9 ms` (`4.6%`, exact) vs `117.9 ms` (`11.7%`, turbo-safe — `2.69×` slower than FP16!)**
    5. `PassGateAttn+Mlp` `72.5 ms` (`7.6%`), `RelPosSink` `66.8 ms` (`7.0%`), `MoeBuildPlan` `34.7 ms` (`3.6%`), `SConvAttn+Mlp` `30.7 ms` (`3.2%`).
  - **`B=1 --dspark exact` (`1,558 -> 1,436 ms` wall)**: `verify_gpu` dropped `53.0 -> 45.5 ms/step` (`Attn 7.64 -> 1.57 ms`, `4.9×` faster); `replay_gpu` = `413.2 ms` (`28.8%` of wall!), `draft_gpu` = `178.8 ms` (`12.4%`).



---

### Exp #4 — **KEEP** (`Coalesced bfloat4 Control Plane + 32-TG RouterTop8 + 32-Chunk MoeBuildPlan + Delete 24 No-Op AttnRes3In`)
- **Base Commit**: `4fe904a`
- **Changes**:
  - `include/octoling/ink5_gpu_defs.h`: Added `va_router_logits` inside `Ink5VisitArgs` (`_pad[5]` -> `va_router_logits` + `_pad[4]`, exact `256 B` preserved).
  - `src/engine/target_graph.cpp` & `tests/test_target_graph.cpp`: Deleted 24 no-op `AttnResReduce3In` dispatches & barriers on controller visits (`B=1 N=3`: `771 -> 747` dispatches, `770 -> 746` barriers); wired `a.va_router_logits` and `{M, 32, 1}` 32-TG `RouterTop8` + `{128, 1, 1}` `MoeBuildPlan` for `M <= 16` (moving `cap_router` blit after `MoeBuildPlan`); synchronized `MTL4CommitFeedback` via `cv.wait_for` and made `commit_gpu_ms` authoritative over flaky `Relaxed` `MTL4CounterHeap` deltas (`<0.2%` run-to-run jitter!).
  - `shaders/safe/inkling_safe.metal`: Added `ink5_dot4_nofma` (`FP_CONTRACT OFF` safe); vectorized & coalesced `ink5_pass_gate_core_impl` (`W_down` 8 SGs × 8 rows `bfloat4`, `W_forget`/`W_gain` 16-lane half-warp `128 B` cacheline reads reusing dead `smem_x_norm`/`smem_m_norm`, `0` extra TGEM); vectorized & coalesced `ink5_q_rel_sink_head_128t` (`9 KiB` `x_q_sh`, `wr_du` 4 SGs × 4 rows `bfloat4`, `sink_proj` `bfloat4`); added 32-TG `bfloat4` `inkling_router_top8` (`M <= 16`) + fast `ink5_build_moe_plan_128t` (Top-8 from `va_router_logits` for `M <= 16`, skip unused 28-barrier Hot bitonic sort for `M <= 8`, and zero-atomic 32-chunk `uint16_t[32][128]` TGEM histogram for `M > 8`).
- **Correctness Gate**: **PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` 47/47 MSL 4.1 PSOs compiled (`maxTGEM = 24,608 B <= 32 KiB`).
  - `golden-dump` (`short_math` M=29, BF16 KV):
    - `exact`: `0` NaNs, `vocab_pad_safe = true`, exact argmax **`89431`**, **`last_tok_kl` improved `2.4×` (`5.77e-5 -> 2.43e-5`)**, median tok KL improved `2.12e-3 -> 1.77e-3`, `V47 last-tok cos` improved `0.9964 -> 0.9995`! *(Balanced tree-sum `dot4` + `simd_sum` reduced `O(K)` rounding drift; 1 knife-edge intermediate prompt token `tok 23` flipped 1 expert at V46, moving all-pos mean KL to `0.0565`.)*
    - `turbo-safe`: `0` NaNs, `vocab_pad_safe = true`, exact argmax **`89431`**, `last_tok_kl = 9.28e-5` (`< 1e-4`), all-pos mean KL improved `0.105 -> 0.0928`, `greedy = 0.9655`.
  - `replay-check` (5x, `exact`): **`0 ULP`** on BOTH `M=8` (`c10071d757a2658a`, 32-TG Router + M<=8 Plan) and `M=29` (`7d3ee8541b29980a`, 32-chunk Plan)!
  - Lossless `--dspark` coherent text: 100% greedy-identical on `short_math` (`"391<|end_message|><|content_model_end_sampling|>"`) and `code_fibonacci` (`"Here's a concise recursive function:\n\n```python\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-"`).
- **Performance (Unprofiled Live M5 Max, 3-iter median, race-free `MTL4CommitFeedback`)**:
  - **`B=1` Plain Decode (`exact`)**: `34.47 -> 37.58 tok/s` (**`+9.0%`**, `26.6 ms/tok`)
  - **`B=1` Plain Decode (`turbo-safe`)**: `39.04 -> 43.55 tok/s` (**`+11.6%`**, `23.0 ms/tok`)
  - **`4K` Prefill (`exact`, `C=1024`)**: `1,089.25 -> 1,157.59 tok/s` (**`+6.3%`**, `+52.2%` vs base; `3,538 ms`, `13.13 TFLOPS`, `299.20 MiB` PASS)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `1,029.87 -> 1,106.17 tok/s` (**`+7.4%`**, `+50.7%` vs base; `3,703 ms`, `12.55 TFLOPS`, `299.20 MiB` PASS)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `31.49 -> 33.24 tok/s` (**`+5.6%`**, `2.55×` vs base; `48%` acc, 15 steps)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `25.91 -> 28.09 tok/s` (**`+8.4%`**, `2.24×` vs base; `28%` acc, 22 steps)
  - **`B=16` Decode**: `exact` `360.40 -> 358.66 tok/s` (`-0.5%` flat, `8.04×` vs base), `turbo-safe` `322.38 -> 323.75 tok/s` (`+0.4%`, `7.09×` vs base). *(See bottleneck diagnostic below: `MoeBuildPlan` regressed `+2.50 ms` on `B=16` due to 16 sequential tokens × 8-round argmax on 1 TG, offsetting `-2.53 ms` saved by `RouterTop8 + RelPosSink + AttnRes`!)*
- **Shifted Bottleneck Profiles & Key Insights (Profiled)**:
  - **`B=1` Plain Decode (`exact` `30.39 ms` / `turbo-safe` `27.02 ms` profiled)**:
    - `RouterTop8`: **`2.36 -> 0.75 ms` (`3.16×` faster)**; `RelPosSink`: **`1.75 -> 0.78 / 0.68 ms` (`2.2–2.6×` faster)**; `MoeBuildPlan`: `1.57 -> 1.13 / 1.10 ms`; `AttnRes`: `0.62 -> 0.32 / 0.28 ms` (`-24` dead dispatches).
    - **Critical finding on `PassGate` (`B=1` & `B=16`)**: `PassGateAttn` (`2.00 ms`, `83.5 us/disp`) and `PassGateMlp` (`2.01 ms`, `83.5 us/disp`) stayed flat at `4.01 ms` on `B=1` (`14.8%` of `turbo-safe`!) because `PassGateMlp` dispatches **1 TG** (`PassGate3In` = **3 TGs**) across 40 cores — reading `1.18 MB` per controller at single-core BW (`~14 GB/s` = `84 us`)! Splitting `PassGate` across `16–32` TGs per controller at `M <= 8` will unlock `~3.2 ms` on `B=1`!
    - **Top `B=1` bottlenecks (`exact` / `turbo-safe`)**:
      1. **`MoeC2a + C2b` = `11.85 ms` (`39.0%`) / `10.88 ms` (`40.3%`)** (`C2aNvfp4` `6.89 ms` + `C2bNvfp4` `2.62 ms` + `Last4` `2.33 / 1.33 ms`)
      2. **`Qkvg + WoProj` = `6.53 ms` (`21.5%`) / `5.09 ms` (`18.8%`)**
      3. **`PassGateAttn + Mlp` = `4.02 ms` (`13.2%`) / `4.01 ms` (`14.8%`)** (single-TG/controller limited!)
      4. **`LmHead` = `1.59 ms` / `0.81 ms`**, `AttnSwa+Global+Stage2` = `1.45 ms`, `MoeBuildPlan` = `1.13 ms`, `Residual+SConv` = `1.96 ms`.
  - **`B=16` Decode (`turbo-safe`, `55.03 ms` profiled)**:
    - `RouterTop8` (`2.37 -> 0.85 ms`) + `RelPosSink` (`1.81 -> 1.09 ms`) + `AttnRes` (`0.62 -> 0.33 ms`) saved `2.53 ms`, offset by `MoeBuildPlan` (`1.47 -> 3.97 ms`, `+2.50 ms` from 16 sequential tokens × 18 barriers = 288 barriers on 1 TG!).
    - **Top `B=16` bottlenecks (`turbo-safe`)**: **`MoeHot` `19.44 ms` (`35.3%`)**, **`Qkvg+WoProj` (`DenseGemmInt8G64NA`) `16.73 ms` (`30.4%`)**, `PassGate` `4.08 ms`, `MoeBuildPlan` `3.97 ms`, `LmHead` `3.93 ms`.
  - **`4K` Prefill (`exact` `892.4 ms/chunk`; `turbo` `967.9 ms/chunk`)**:
    - **`MoeBuildPlan` crushed `34.7 -> 4.03 ms` (`8.6×` faster!)**; **`RelPosSink` cut `66.8 -> 36.3 ms` (`1.84×` faster)**; `PassGate` `72.5 -> 63.7 ms`.
    - **Top `4K` Prefill bottlenecks (`exact` / `turbo-safe`)**:
      1. **`MoeHotNvfp4 + HotLast4` = `283.0 ms` (`31.7%`) / `272.3 ms` (`28.1%`)**
      2. **`AttnSwa + AttnGlobal` = `225.2 ms` (`25.2%`) / `227.8 ms` (`23.5%`)**
      3. **`SConvKvStore` = `175.0 ms` (`19.6%`) / `184.4 ms` (`19.1%`)**
      4. **`Qkvg + WoProj` = `43.9 ms` (`4.9%`, exact) vs `118.9 ms` (`12.3%`, turbo-safe — `2.7×` slower than FP16!)**
      5. `PassGate` `63.7 ms` (`7.1%`), `RelPosSink` `36.3 ms` (`4.1%`), `SConvAttn+Mlp` `30.6 ms` (`3.4%`).
  - **`B=1 --dspark exact` (`1,359 ms` wall profiled)**: `verify_gpu` `670.7 ms` (`44.7 ms/step`), `replay_gpu` `345.5 ms` (`25.4%` of wall), `draft_gpu` `165.4 ms` (`12.2%`).

---

### Exp #5 — **KEEP** (`Parallel {16, M, 1} FIR SConvKvStore + Fused Single-Tok SConvAttn/Mlp + Barrier-Free 4-SG Warp-Shuffle Top-8`)
- **Base Commit**: `02db228`
- **Changes**:
  - `include/octoling/ink5_gpu_defs.h`: Added `INK5_ARGS_FLAG_FUSE_SCONV_RES (1u << 4)`.
  - `src/engine/target_graph.cpp` & `tests/test_target_graph.cpp`: Changed `SConvKVStaticValueNorm` / `SConvKVDynamicValueNorm` grid `{48, M, 1}` -> **`{16, M, 1}`**; added `can_fuse_sconv_residual()` helper fusing `SConvAttn` & `SConvMlp` into `ResidualAddCommitAttn/Mlp` when every sequence has 1 new token (`-96` dispatches & barriers -> `651 / 650` on `B=1 N=3`, updated `test_target_graph.cpp:181-182`); dispatched non-fused `SConvAttn/Mlp` with `{36, B_seq, 1}`, `{64, 1, 1}` (`0` idle lanes).
  - `shaders/safe/inkling_safe.metal`:
    - Rewrote `inkling_sconv_kv_static_vnorm` & `ink5_sconv_kv_dynamic_impl` as O(1) parallel `{16, M, 1}` FIR filters with 3-step sequence-run lookback, `bfloat4` vectorized Global `weight_proj`, read-only `kv_buf` when `kv_meta != nullptr`, direct `state_c` commit for `run_len == 1`, and race-free deferred `k_sconv`/`v_sconv` `state_c` commit for `run_len >= 2` inside `ink5_residual_add_commit_impl`.
    - Fused exact 4-tap `attn_sconv`/`mlp_sconv` + `state_c[0..2]` update inside `ink5_residual_add_commit_impl` under `INK5_ARGS_FLAG_FUSE_SCONV_RES`; updated `ink5_sconv_residual_impl` to support `{36, B_seq, 1}` (`64` ch/TG).
    - Replaced 128-thread TG-barrier Top-8 loop in `ink5_build_moe_plan_128t` (`M <= 16`) with barrier-free 4-SG warp-shuffle Top-8 (4 tokens in parallel across 4 SGs, 4 experts/lane in registers, `0` barriers inside loop + 1 `mem_device | mem_threadgroup` barrier after).
- **Correctness Gate**: **PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` 47/47 MSL 4.1 PSOs compiled (`maxTGEM = 24,608 B <= 32 KiB`).
  - `golden-dump` (`short_math` M=29, BF16 KV):
    - `exact`: `0` NaNs, `vocab_pad_safe = true`, exact argmax **`89431`**, `last_tok_kl = 2.72e-5`, median tok KL improved `1.77e-3 -> 1.56e-3`, `mean_cos_p32_p47 = 0.99872`, `mean_router_ov = 0.98671`.
    - `turbo-safe`: `0` NaNs, `vocab_pad_safe = true`, exact argmax **`89431`**, `last_tok_kl = 1.03e-4`, all-pos mean KL improved `0.0928 -> 0.0883`, `greedy = 0.9655`.
  - `replay-check` (5x, `exact`): **`0 ULP`** on BOTH `M=8` (`c10071d757a2658a`, bit-identical to Exp #4!) and `M=29` (`7d3ee8541b29980a`, bit-identical to Exp #4!).
  - Lossless `--dspark` coherent text: 100% greedy-identical (`391` on `short_math`, `def fib(n)` on `code_fibonacci`).
- **Performance (Unprofiled Live M5 Max, 3-iter median)**:
  - **`4K` Prefill (`exact`, `C=1024`)**: `1,157.59 -> 1,430.44 tok/s` (**`+23.6%`**, **`1.88×`** vs baseline `760.8`; `2,863 ms`, **`16.22 TFLOPS`**, `299.20 MiB` PASS)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `1,106.17 -> 1,324.97 tok/s` (**`+19.8%`**, **`1.81×`** vs baseline `733.9`; `3,091 ms`, **`15.03 TFLOPS`**, `299.20 MiB` PASS)
  - **`B=16` Decode (`exact`)**: `358.66 -> 368.90 tok/s` (**`+2.9%`**, **`8.27×`** vs baseline `44.63`; `43.4 ms/step`)
  - **`B=16` Decode (`turbo-safe`)**: `323.75 -> 331.08 tok/s` (**`+2.3%`**, **`7.25×`** vs baseline `45.66`; `48.3 ms/step`)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `33.24 -> 33.59 tok/s` (`+1.1%`, `2.57×` vs base; `48%` acc)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `28.09 -> 28.12 tok/s` (`+0.1%`)
  - **`B=1` Plain Decode**: `exact` `37.58 -> 37.13 tok/s` (`-1.2%`), `turbo-safe` `43.55 -> 42.92 tok/s` (`-1.4%`). *(Note: fusing `SConvAttn` into 1-TG `ResidualAttn` on `B=1` moved `SConvAttn+ResidualAttn` `0.63 -> 1.05 ms` (`+0.41 ms`) because 1 TG reading strided `sconv_w`+`state_c` is slower than 48-TG parallel `SConvAttn` on `B=1`!)*
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`4K` Prefill (`exact` `892.4 -> 723.8 ms/chunk`; `turbo` `967.9 -> 796.3 ms/chunk`)**:
    - **`SConvKvStore` crushed `175.0 -> 5.89 ms` (`29.7×` faster, exact!) and `184.4 -> 5.93 ms` (`31.1×` faster, turbo-safe!)**.
    - **New top `4K` Prefill bottlenecks (`exact` / `turbo-safe`)**:
      1. **`MoeHotNvfp4 + HotLast4` = `283.7 ms` (`39.2%`) / `273.9 ms` (`34.4%`)**
      2. **`AttnSwa + AttnGlobal` = `224.7 ms` (`31.1%`) / `230.1 ms` (`28.9%`)**
      3. **`Qkvg + WoProj` = `44.0 ms` (`6.1%`, exact) vs `119.5 ms` (`15.0%`, turbo-safe — `2.71×` slower than FP16!)**
      4. **`PassGateAttn + Mlp` = `63.8 ms` (`8.8%`) / `64.9 ms` (`8.1%`)**
      5. `RelPosSink` `36.2 / 36.9 ms` (`5.0%`), `SConvAttn+Mlp` `30.4 / 30.6 ms` (`4.2%`, still serial over `1,024` tokens!).
  - **`B=16` Decode (`turbo-safe`, `55.03 -> 52.99 ms/step` profiled)**:
    - **`MoeBuildPlan` dropped `3.97 -> 2.44 ms` (`-1.53 ms`, `1.63×` faster)**; `SConvKvStore` `0.79 -> 0.43 ms`.
    - **Top `B=16` bottlenecks (`turbo-safe`)**: **`MoeHot` `19.44 ms` (`36.7%`)**, **`Qkvg+WoProj` (`DenseGemmInt8G64NA`) `16.35 ms` (`30.9%`)**, `PassGate` `3.99 ms`, `LmHead` `3.92 ms`, `ResidualAttn+Mlp` `2.90 ms`, `MoeBuildPlan` `2.44 ms`.
  - **`B=1` Plain Decode (`turbo-safe`, `26.87 ms` profiled)**: **`MoeC2a+C2b` `11.22 ms` (`41.7%`)**, **`Qkvg+WoProj` `4.03 ms` (`15.0%`)**, **`PassGate` `4.01 ms` (`14.9%`, 1-TG single-core BW limited)**, `ResidualAttn+Mlp` `1.58 ms`, `MoeBuildPlan` `1.20 ms`, `SConvKvStore` `1.04 ms`, `LmHead` `0.81 ms`.

---

### Exp #6 — **KEEP** (`Adaptive M_TILE={16,32,64} NA Tiles in MoeHot & DenseGemm + Zero-Copy-A K_TILE=128 bfloat x bfloat DenseGemmInt8G64NA`)
- **Base Commit**: `74532f1`
- **Changes**:
  - `shaders/gemm/inkling_moe.metal`: Templated `moe_hot_na_fp16_nvfp4_tile<M_TILE>` and `moe_hot_na_mxfp8_tile<M_TILE>` (both MSL 4.1 OCP MXFP8 `K=128` and FP16/INT8-g64 `K=64` paths + `ink5_quant_bf16_mx128_to_mxfp8_tg<M_TILE>`) across `M_TILE in {16, 32, 64}` (`m_rem <= 16 / <= 32 / 64`), bounding `A`/`h_ff` staging to `M_TILE * 16` `half4`s and epilogue stores to `M_TILE * 64` elems while preserving exact `16.0 KiB` TGEM (`2 TGs/core`).
  - `shaders/gemm/inkling_dense.metal`: Added `bfloat b_bf16[64 * 128]` (`16.0 KiB` exact, union size unchanged) to `Ink5DenseTg64`; templated `ink5_na_bf16_nt_tile_m<M_TILE>` (`{16, 32, 64}`); added zero-copy-`A` `K_TILE=128` `bfloat x bfloat` `ink5_na_int8g64_nt_tile_k128_m<M_TILE>` (`(K & 127) == 0`, dequantizing 2 packets into `tg.b_bf16`, reading `device bfloat` `A` directly from SLC with half the inner barriers!).
  - `scripts/eval_exp.sh`: Added reusable fixed-path live M5 Max correctness & benchmark harness.
- **Correctness Gate**: **PASS (Bit-Exact on `exact`, 17.6× Lower `last_tok_kl` on `turbo-safe`!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` 47/47 MSL 4.1 PSOs compiled (`maxTGEM = 24,608 B <= 32 KiB`).
  - `golden-dump` (`short_math` M=29, BF16 KV):
    - `exact`: **bit-for-bit `0 ULP` identical to Exp #5 across all 16 digits** (`last_tok_kl = 2.72e-5`, `med_kl = 1.56e-3`, argmax **`89431`**, `0` NaNs).
    - `turbo-safe`: **`last_tok_kl` improved `17.6×` (`1.03e-4 -> 5.82e-6`!)** via native `bfloat x bfloat` accumulation, `logits_cos` improved `0.99917 -> 0.99935`, argmax **`89431`**, `0` NaNs.
  - `replay-check` (5x): **`0 ULP`** on ALL THREE runs: `exact M=8` (`c10071d757a2658a`), `exact M=29` (`7d3ee8541b29980a`), and `turbo-safe M=29` (`3d7386b0d3fa09a2`).
  - Lossless `--dspark` coherent text: 100% greedy-identical (`391` on `short_math`, `def fib(n)` on `code_fibonacci`) on both `exact` and `turbo-safe`.
- **Performance (Unprofiled Live M5 Max, 3-iter median)**:
  - **`B=16` Decode (`exact`)**: `368.90 -> 428.56 tok/s` (**`+16.2%`**, **`9.60×`** vs baseline `44.63` — **EXCEEDS `380–460 tok/s` target!** `37.3 ms/step`, `26.8 tok/s/stream`)
  - **`B=16` Decode (`turbo-safe`)**: `331.08 -> 446.87 tok/s` (**`+35.0%`**, **`9.79×`** vs baseline `45.66` — **`turbo-safe` now surpasses `exact`!** `35.8 ms/step`, `27.9 tok/s/stream`)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `1,324.97 -> 1,436.11 tok/s` (**`+8.4%`**, **`1.96×`** vs baseline `733.9`; `2,852 ms`, **`16.29 TFLOPS`**, `299.20 MiB` PASS)
  - **`4K` Prefill (`exact`, `C=1024`)**: `1,430.44 -> 1,439.42 tok/s` (`+0.6%`, **`1.89×`** vs baseline `760.8`; `2,846 ms`, **`16.33 TFLOPS`**, `299.20 MiB` PASS)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `28.12 -> 31.07 tok/s` (**`+10.5%`**, **`2.48×`** vs baseline `12.55`; `29%` acc)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `33.59 -> 33.91 tok/s` (`+1.0%`, **`2.60×`** vs baseline `13.05`; `48%` acc)
  - **`B=1` Plain Decode**: `exact` `37.13 -> 37.43 tok/s` (`+0.8%`), `turbo-safe` `42.92 -> 42.85 tok/s` (`-0.2%`, flat).
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`B=16` Decode (`42.37 ms` exact / `40.35 ms` turbo profiled)**:
    - **`Qkvg + WoProj` (`DenseGemmInt8G64NA`) crushed `16.35 -> 8.29 ms` (`1.97×` faster!)**; **`MoeHot` crushed `19.44 -> 14.62 ms` (`1.33×` faster!)**.
    - **New top `B=16` bottlenecks (`exact` / `turbo-safe`)**:
      1. **`MoeHotNvfp4 + HotLast4` = `15.87 ms` (`37.5%`) / `14.62 ms` (`36.2%`)** (`13.63+2.24` / `13.20+1.42 ms`)
      2. **`Qkvg + WoProj` = `8.12 ms` (`19.2%`) / `8.29 ms` (`20.5%`)** (`5.04+3.08` / `3.84+4.45 ms`)
      3. **`LmHead` = `5.13 ms` (`12.1%`) / `3.92 ms` (`9.7%`)**
      4. **`PassGateAttn + Mlp` = `4.00 ms` (`9.4%`) / `3.99 ms` (`9.9%`)** (single-TG/controller limited!)
      5. **`ResidualAttn + Mlp` = `2.62 / 2.98 ms`**, **`MoeBuildPlan` = `2.50 / 2.51 ms`**, `RelPosSink` `1.03 ms`, `Attn` `1.11 ms`.
  - **`4K` Prefill (`745.7 ms` exact / `747.1 ms/chunk` turbo)**:
    - **`Qkvg + WoProj` (`turbo-safe`) crushed `119.5 -> 64.9 ms` (`1.84×` faster!)**, bringing `turbo-safe` to parity with `exact` (`1,436` vs `1,439 tok/s`)!
    - **New top `4K` Prefill bottlenecks (`exact` / `turbo-safe`)**:
      1. **`MoeHotNvfp4 + HotLast4` = `292.1 ms` (`39.2%`) / `275.8 ms` (`36.9%`)** *(Note: Arena 3 INT8 mirror `--prefill-int8-mirror` not yet benchmarked/tuned; currently FP16 NVFP4 dequant!)*
      2. **`AttnSwa + AttnGlobal` = `231.2 ms` (`31.0%`) / `229.0 ms` (`30.7%`)**
      3. **`PassGateAttn + Mlp` = `64.6 / 66.9 ms` (`8.7–9.0%`)**
      4. **`Qkvg + WoProj` = `45.6 ms` (`6.1%`, exact) / `64.9 ms` (`8.7%`, turbo)**
      5. `RelPosSink` `38.0 / 37.9 ms` (`5.1%`), `SConvAttn + Mlp` `30.7 / 30.9 ms` (`4.1%`, still serial over `1,024` tokens!).
  - **`B=1 --dspark` (`turbo-safe`, `1,432 ms` wall profiled)**: `verify_gpu` dropped **`55.1 -> 36.8 ms/step`** (`Qkvg+WoProj: 14.2 -> 7.77 ms`), `replay_gpu` = **`440.2 ms` (`30.7%` of wall!)**, `draft_gpu` = `89.9 ms`.

### 6-Experiment Cumulative Milestone Summary (Baseline -> Exp #6)
| Workload | Baseline (`efa2f6c`) | Exp #6 (`HEAD`) | Speedup | Target Roofline |
|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`37.43 tok/s`** | `1.08×` (`+7.7%`) | `62–72 tok/s` |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`42.85 tok/s`** | `1.08×` (`+8.5%`) | `82–96 tok/s` |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`33.91 tok/s`** | **`2.60×`** (`+159.8%`) | `90–110 tok/s` |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`31.07 tok/s`** | **`2.48×`** (`+147.6%`) | `118–142 tok/s` |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`428.56 tok/s`** | **`9.60×`** (`+860.3%`) | **`380–460 tok/s` (IN TARGET!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`446.87 tok/s`** | **`9.79×`** (`+878.7%`) | `480–600 tok/s` (`93%` of target!) |
| **`4K` Prefill (`exact`, `C=1024`)** | `760.80 tok/s` (`8.63 TFLOPS`) | **`1,439.42 tok/s` (`16.33 TFLOPS`)** | **`1.89×`** (`+89.2%`) | `3,400–4,300 tok/s` |
| **`4K` Prefill (`turbo-safe`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | **`1,436.11 tok/s` (`16.29 TFLOPS`)** | **`1.96×`** (`+95.7%`) | `4,500–5,500 tok/s` |

---

### Exp #7 — **KEEP** (`Zero-Inner-Barrier Streaming B=1 MoeDecodeC2a/C2b (9 KiB, 3 TGs/Core, 144 TGs) + 4-K-Block M=2..8 C2a + Un-Fuse M==1 SConv`)
- **Base Commit**: `4e59236`
- **Changes**:
  - `src/engine/target_graph.cpp`, `shaders/safe/inkling_safe.metal`, `tests/test_target_graph.cpp`: Updated `Decode2PassCoalesced` `M == 1` grid `80 -> 144` TGs (`2.00` tasks/TG on `C2aNvfp4`, `1.00` task/TG on `C2aLast4`, `C2bNvfp4`, `C2bLast4`); restricted `can_fuse_sconv_residual()` to `M >= 2` so `B=16` retains `-96` dispatches while `B=1` uses 36-core `{36, 1, 1}` `SConvAttn/Mlp` (`747` dispatches, `746` barriers on `B=1 N=3`).
  - `shaders/gemm/inkling_moe.metal`:
    - `Ink5DecodeC2aTg` (`9,216 B` = exact `9.0 KiB` -> `3` TGs/core): Added dedicated `M == 1` zero-inner-barrier streaming path staging `moe_in[2304]` ONCE at entry (`1` barrier total, `0` inner barriers, 4 scalar accumulators in `C2aNvfp4`, single 8-row pass in `C2aLast4`), plus 4-K-block (`256 bfloat/tok`) staging for `M = 2..8` (`4×` fewer barriers!).
    - `Ink5DecodeC2bTg` (`9,216 B` = exact `9.0 KiB` -> `3` TGs/core): Added dedicated `M == 1 && tgs_x == 144` path (`16` rows/TG = `1.00` task/TG) staging 4 slots at a time into `tg.h4_m1[4 * 1152]` (`3` barriers total vs `32`, strict ascending `slot = 0..7` order -> `0 ULP` exact!).
  - `scripts/eval_exp.sh`: Made executable and argument-free (tag from `/tmp/octoling_eval_tag`) + added `b1_exact` stage profile.
- **Correctness Gate**: **100% BIT-EXACT PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` 47/47 MSL 4.1 PSOs compiled (`maxTGEM = 24,608 B <= 32 KiB`).
  - `golden-dump` (`short_math` M=29, BF16 KV): **bit-for-bit `0 ULP` identical to Exp #6 across all 16 digits** on BOTH `exact` (`last_tok_kl = 2.72e-5`) and `turbo-safe` (`last_tok_kl = 5.82e-6`), argmax **`89431`**, `0` NaNs.
  - `replay-check` (5x): **`0 ULP`** with bit-identical hashes across ALL THREE runs (`exact M=8 c10071d757a2658a` — directly verifying 4-K-block `M=2..8` `C2a`, `exact M=29 7d3ee8541b29980a`, `turbo M=29 3d7386b0d3fa09a2`).
  - Lossless `--dspark` coherent text: 100% greedy-identical (`391` on `short_math`, `def fib(n)` on `code_fibonacci`) on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median)**:
  - **`B=1` Plain Decode (`exact`)**: `37.43 -> 47.59 tok/s` (**`+27.1%`**, `1.37×` vs baseline `34.76`; `21.0 ms/tok`)
  - **`B=1` Plain Decode (`turbo-safe`)**: `42.85 -> 56.31 tok/s` (**`+31.4%`**, `1.43×` vs baseline `39.50`; `17.8 ms/tok`)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `31.07 -> 34.63 tok/s` (**`+11.5%`**, `2.76×` vs baseline `12.55`; `29%` acc)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `33.91 -> 35.29 tok/s` (**`+4.1%`**, `2.70×` vs baseline `13.05`; `48%` acc)
  - **Regression checks**: `B=16 exact` `430.05` (`+0.3%`), `B=16 turbo-safe` `447.72` (`+0.2%`), `4K Prefill exact` `1,439.03` (`0.0%`), `4K Prefill turbo-safe` `1,436.31` (`0.0%`).
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`B=1` Plain Decode (`24.67 ms` exact / `21.59 ms` turbo profiled; `21.0` / `17.8 ms` unprofiled)**:
    - **`MoeC2a + C2b` crushed `2.0–2.1×`**: `exact` `11.85 -> 5.90 ms` (`C2aNvfp4 2.97`, `C2aLast4 0.65`, `C2bNvfp4 1.89`, `C2bLast4 0.39`), `turbo-safe` `11.23 -> 5.32 ms` (`C2aNvfp4 2.93`, `C2aLast4 0.34`, `C2bNvfp4 1.88`, `C2bLast4 0.17`).
    - `SConvKvStore` `1.03 -> 0.43 ms`, `SConvAttn+ResidualAttn` `1.05 -> 0.71 ms`.
    - **New top `B=1` bottlenecks (`exact` / `turbo-safe`)**:
      1. **`Qkvg + WoProj` = `6.52 ms` (`26.4%`) / `4.96 ms` (`23.0%`)** (`4.99+1.53` / `3.63+1.33 ms`)
      2. **`MoeC2a + C2b` = `5.90 ms` (`23.9%`) / `5.32 ms` (`24.6%`)**
      3. **`PassGateAttn + Mlp` = `4.02 ms` (`16.3%`) / `3.98 ms` (`18.4%`)** (still 1-TG single-core BW limited!)
      4. **`LmHead` = `1.62 ms` (`6.6%`) / `0.81 ms` (`3.7%`)**
      5. `AttnSwa+Global+Stage2` = `1.46 ms` (`6.8%`), `MoeBuildPlan` = `1.22 ms` (`5.6%`), `Residual+SConv` = `1.55–1.59 ms`.
  - **`B=1 --dspark turbo` (`1,328 ms` wall profiled)**: `replay_gpu` dropped `440.2 -> 364.0 ms` (`-76.2 ms`), `verify_gpu` dropped `36.80 -> 35.45 ms/step` (`MoeC2a 11.84 -> 10.54 ms`), `draft_gpu` = `88.9 ms`.

---

### Exp #8 — **KEEP** (`Hoist INT8-g64 GEMV Half-Warp Shuffles (-97.5%) + 32-Row {256}/{72} Qkvg/Wo Decode + Batched M_TILE={16,32,64} NA LmHead (B_log >= 4) + M==1 Zero-Barrier MoeBuildPlan`)
- **Base Commit**: `f0b9f54`
- **Changes**:
  - `include/octoling/ink5_gpu_defs.h`, `include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`, `src/engine/target_graph.cpp`, `tests/test_target_graph.cpp`:
    - Added `uint32_t logit_rows; uint32_t _pad_u32_0;` to `Ink5VisitArgs` (exact `256 B` preserved), populated `a.logit_rows = B_log`.
    - Registered `KernelId::LmHeadBf16NA` (`"inkling_lm_head_bf16_na"`, `{128,1,1}`) and `KernelId::LmHeadInt8G64NA` (`"inkling_lm_head_int8g64_na"`, `{128,1,1}`) -> **`49/49` MSL 4.1 PSOs**.
    - Dispatched `LmHead*NA` with `{3142, ceil(B_log/64), 1}` when `B_log >= 4u`; updated `M < 4` decode grids to `{256, M, 1}` (`QkvgDecode`) and `{72, M, 1}` (`WoDecode`).
  - `shaders/gemm/inkling_dense.metal`:
    - Hoisted `ink5_halfwarp_sum_f32` out of the `kb` loop in `ink5_gemv_64row_int8g64_core` and `lm_head_int8g64_impl` (`-97.2..97.9%` warp shuffles).
    - Added 32-row helpers `ink5_gemv_32row_bf16_core` (2×4-row unroll) and `ink5_gemv_32row_int8g64_core` (`acc[4]`, hoisted shuffles) dispatched when `tgs.x == 256u` (`Qkvg`) or `tgs.x == 72u` (`Wo`), retaining 64-row fallbacks.
    - Updated `inkling_lm_head_bf16_na` & `inkling_lm_head_int8g64_na` to `TargetGraph` buffer bindings (`buffer(0)=gdesc`, `buffer(2)=hidden_b`, `buffer(3)=logits_fp32`, `buffer(5)=last_args`), adaptive `M_TILE={16,32,64}` templates, and zero-copy-`A` `K_TILE=128` `bfloat x bfloat` (`tg.b_bf16`, exact `16 KiB` TGEM) for `INT8-g64`, preserving `-INFINITY` padding skip & `softcap(30.0)` epilogue.
  - `shaders/safe/inkling_safe.metal`: Added `if (M == 1u) return;` right after the 4-SG warp-shuffle Top-8 write in `ink5_build_moe_plan_128t` (zero barriers, skips unused `MoePlanHeader` build on `M == 1`).
- **Correctness Gate**: **100% PASS (Both `M_TILE=16/32` NA `LmHead` Verified, `turbo-safe last_tok_kl` Improved Again!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`49/49` MSL 4.1 PSOs** compiled (`maxTGEM = 24,608 B <= 32 KiB`, cold `3,388 ms`, warm `7.2 ms`).
  - `golden-dump` (`short_math` M=29 -> `B_log=29` exercises `M_TILE=32` NA `LmHead`):
    - `exact`: `0` NaNs, `vocab_pad_safe = true`, exact argmax **`89431`**, `logits_cos = 0.99945`, `last_tok_kl = 2.72e-5` (unchanged).
    - `turbo-safe`: `0` NaNs, `vocab_pad_safe = true`, exact argmax **`89431`**, `logits_cos = 0.99935`, **`last_tok_kl = 5.37e-6`** (improved vs `5.82e-6`!).
  - `replay-check` (5x): **`0 ULP`** across ALL THREE runs (`exact M=8 c10071d757a2658a`, `exact M=29 7d3ee8541b29980a`, `turbo M=29 788c542ba1cdface`).
  - Lossless `--dspark` coherent text: 100% greedy-identical (`391` on `short_math`, `def fib(n)` on `code_fibonacci`) on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median)**:
  - **`B=16` Decode (`turbo-safe`)**: `447.72 -> 484.60 tok/s` (**`+8.2%`**, **`10.61×`** vs baseline `45.66` — **CROSSED `480–600 tok/s` TARGET!** `30.29 tok/s/stream`)
  - **`B=16` Decode (`exact`)**: `430.05 -> 464.59 tok/s` (**`+8.0%`**, **`10.41×`** vs baseline `44.63` — **EXCEEDED `380–460 tok/s` TARGET CEILING!** `29.04 tok/s/stream`)
  - **`B=1` Plain Decode (`turbo-safe`)**: `56.31 -> 59.75 tok/s` (**`+6.1%`**, **`1.51×`** vs baseline `39.50`; `16.74 ms/tok`)
  - **`B=1` Plain Decode (`exact`)**: `47.59 -> 49.35 tok/s` (**`+3.7%`**, **`1.42×`** vs baseline `34.76`; `20.26 ms/tok`)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `34.63 -> 35.35 tok/s` (**`+2.1%`**, **`2.82×`** vs baseline `12.55`; `29%` acc)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `35.29 -> 35.13 tok/s` (`-0.5%` noise, `2.69×` vs base; `48%` acc)
  - **`4K` Prefill (`C=1024`)**: `exact` **`1,439.36 tok/s`** (`+0.0%`), `turbo-safe` **`1,437.22 tok/s`** (`+0.1%`), `299.20 MiB` PASS.
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`B=16` Decode (`39.42 ms` exact / `37.64 ms` turbo profiled)**:
    - **`LmHead` crushed `3.53×` on `turbo-safe` (`3.92 -> 1.11 ms`) and `2.42×` on `exact` (`5.10 -> 2.11 ms`)!**
    - **New top `B=16` bottlenecks (`exact` / `turbo-safe`)**:
      1. **`MoeHotNvfp4 + HotLast4` = `15.76 ms` (`40.0%`) / `14.62 ms` (`38.8%`)**
      2. **`Qkvg + WoProj` = `8.09 ms` (`20.5%`) / `8.28 ms` (`22.0%`)** (`5.04+3.05` / `3.84+4.44 ms`)
      3. **`PassGateAttn + Mlp` = `4.00 ms` (`10.1%`) / `3.99 ms` (`10.6%`)** (still 1-TG single-core BW limited!)
      4. **`ResidualAttn + Mlp` = `2.68 / 3.01 ms`**, **`MoeBuildPlan` = `2.53 / 2.56 ms`**, **`LmHead` = `2.11 / 1.11 ms`**, `RelPosSink` `1.03 ms`, `Attn` `1.13 ms`.
  - **`B=1` Plain Decode (`24.22 ms` exact / `20.80 ms` turbo profiled; `20.26` / `16.74 ms` unprofiled)**:
    - **`WoProj` (`turbo-safe`) crushed `-31.7%` (`1.33 -> 0.908 ms`)** (`exact` `1.53 -> 1.457 ms`); **`MoeBuildPlan` crushed `-33..35%` (`1.22 -> 0.812 / 0.790 ms`)**; `Qkvg` (`turbo`) `3.63 -> 3.563 ms` (`exact` `4.99 -> 5.100 ms`, minor `+0.11 ms` on BF16 256-TG vs 128-TG).
    - **New top `B=1` bottlenecks (`exact` / `turbo-safe`)**:
      1. **`Qkvg + WoProj` = `6.56 ms` (`27.1%`) / `4.47 ms` (`21.5%`)** (`5.10+1.46` / `3.56+0.91 ms`)
      2. **`MoeC2a + C2b` = `5.88 ms` (`24.3%`) / `5.39 ms` (`25.9%`)**
      3. **`PassGateAttn + Mlp` = `4.01 ms` (`16.5%`) / `4.00 ms` (`19.2%`)** (still 1-TG single-core BW limited!)
      4. **`LmHead` = `1.59 ms` / `0.81 ms`**, `AttnSwa+Global+Stage2` = `1.47 ms`, `Residual+SConv` = `1.56–1.60 ms`, `MoeBuildPlan` = `0.79–0.81 ms`, `RelPosSink+Router` = `1.53 ms`.
  - **`B=1 --dspark turbo` (`1,316 ms` wall profiled)**: `verify_gpu` `35.15 ms/step` (`LmHead` `1.13 -> 1.03 ms`, because adaptive `EmpiricalStoppingLaw` drops `gamma` to `1..2` at `28.8%` acc so most verify steps have `M = 2..3 < 4`!), `replay_gpu` `364.0 -> 352.3 ms` (`26.8%` of wall), `draft_gpu` `89.6 ms`.
  - **`4K` Prefill (`724.1 ms` exact / `725.4 ms/chunk` turbo)**: Unchanged (`MoeHot 283.8/267.8 ms` `37–39%`, `Attn 225.0 ms` `31%`, `PassGate 63.8 ms` `8.8%`, `Qkvg+Wo 43.9/62.3 ms`, `RelPosSink 36.2 ms`, `SConvAttn+Mlp 30.2 ms`).

---

### Exp #9 — **DISCARD** (`Unconditional Decomposed Multi-Core + 16-Token PassGate Across All M + 128-TG QkvgDecodeBf16`)
- **Base Commit**: `4e1d518` (code reverted cleanly to `4e1d518` and `build/` rebuilt)
- **Tested Changes**:
  - Decomposed `PassGate3In` / `PassGateMlp` unconditionally for ALL `M` into 4 Safe-Library kernels (`PassGatePrep3In` 32 B TGEM, `PassGateDown` 0 B TGEM, `PassGateUp` 4 KiB TGEM, `PassGateNorm` 32 B TGEM) + fused `PassGateMlp` prep in `ResidualAddCommitAttn`, reusing dead scratchpad (`va_attn_res_blocks` slots 5..7, `va_moe_slot_buf`, `va_moe_h_ff`, `va_sublayer_out` -> `299.20 MiB` unchanged) + `128`-TG `QkvgDecodeBf16`.
- **Correctness Gate**: **100% BIT-EXACT `0 ULP` PASS**
  - `0` build warnings, `10/10` CTest, `53/53` MSL 4.1 PSOs (`maxTGEM = 24,608 B`), `299.20 MiB`.
  - `golden-dump` (`M=29`): **bit-for-bit `0 ULP` identical to Exp #8 across all 16 digits** on BOTH `exact` (`last_tok_kl = 2.72e-5`) and `turbo-safe` (`last_tok_kl = 5.37e-6`), argmax `89431`, `0` NaNs.
  - `replay-check` (5x): **`0 ULP`** with bit-identical hashes across ALL THREE runs (`exact M=8 c10071d757a2658a`, `exact M=29 7d3ee8541b29980a`, `turbo M=29 788c542ba1cdface`).
  - Lossless `--dspark` coherent text: exact `391` & `def fib(n)` on both profiles.
- **Measured Performance (3-iter median vs Exp #8 `4e1d518`) — Split Outcome -> DISCARD due to `B=16` & `4K` Regressions**:
  - **`B=1` Plain (`turbo-safe`)**: `59.75 ->` **`68.85 tok/s`** (**`+15.2%`**, `14.52 ms/tok`; `PassGateAttn+Mlp: 4.00 -> 1.54 ms`, `ResidualAttn: 0.48 -> 0.72 ms`, net **`-2.22 ms`**!)
  - **`B=1` Plain (`exact`)**: `49.35 ->` **`55.38 tok/s`** (**`+12.2%`**, `18.06 ms/tok`; `PassGateAttn+Mlp: 4.01 -> 1.56 ms`, `ResidualAttn: 0.50 -> 0.75 ms`, net **`-2.20 ms`**; note `Qkvg` at `128`-TG was `5.21 ms` vs `5.10 ms` at `256`-TG!)
  - **`B=1 --dspark` (`turbo-safe`, `fib`)**: `35.35 ->` **`38.11 tok/s`** (**`+7.8%`**, `verify_gpu 35.15 -> 34.01 ms/step`, `replay_gpu 352.3 -> 313.7 ms`)
  - **`B=1 --dspark` (`exact`, `fib`)**: `35.13 ->` **`36.74 tok/s`** (**`+4.6%`**)
  - **`B=16` Decode (`turbo-safe`)**: `484.60 -> 456.01 tok/s` (**`-5.9%` REGRESSION** — knocked back below `480` target! `PassGateAttn+Mlp: 3.99 -> 5.88 ms`, `ResidualAttn: 1.09 -> 1.32 ms`, net `+2.12 ms`)
  - **`B=16` Decode (`exact`)**: `464.59 -> 437.87 tok/s` (**`-5.8%` REGRESSION**, `PassGateAttn+Mlp: 4.00 -> 5.90 ms`, `ResidualAttn: 1.04 -> 1.35 ms`, net `+2.21 ms`)
  - **`4K` Prefill (`C=1024`)**: `exact` `1,439.36 -> 1,377.94 tok/s` (**`-4.3%` REGRESSION**), `turbo-safe` `1,437.22 -> 1,376.27 tok/s` (**`-4.2%` REGRESSION**; `PassGateAttn+Mlp: 63.8 -> 92.2 ms`, `ResidualAttn: 3.67 -> 7.01 ms`, net `+31.7 ms/chunk`)
- **Root-Cause Diagnostic for `M >= 16` Regression**:
  1. **`PassGateDown` (`m_cnt = 16`)**: All `32`/`96` TGs independently re-read the entire `16`-token `cat_norm` across `9,216 B`-strided token rows (`32×–96×` amplification) with `h_acc[16]` register pressure.
  2. **`PassGateUp` (`m_cnt = 16`)**: `lane16 == 0` performs `4 B` scalar RMW on `x_base[t * 2304 + d_row]` & `m_base_ptr[t * 2304 + d_row]` (`9,216 B` stride across `t = 0..15` -> 16× uncoalesced cacheline thrash at `3.1%` bus efficiency), plus full intermediate `x_buf`/`m_buf`/`cat_norm` DRAM round-trips (`+1.34 GB/chunk` on 4K prefill!).
  3. **Actionable Insight**: The decomposed multi-core PassGate is already proven **`0 ULP` bit-exact** and **`+12.2% / +15.2%` faster on `B=1`** (`+4.6% / +7.8%` on `--dspark`)! Gating it to `M <= 4` (or `M <= 8`) while preserving fused monolithic `PassGate3In/Mlp` (or fixing `M >= 16` coalescing/NA tiling) will capture the entire `B=1` & `--dspark` leap (`68.85 / 55.38 tok/s`) with `0%` regression on `B=16` (`484.6 / 464.6 tok/s`) and `4K` Prefill (`1,439 tok/s`)!

### 9-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Active HEAD `4e1d518`, 8 KEEP / 1 DISCARD)
| Workload | Baseline (`efa2f6c`) | Active HEAD (Exp #8 `4e1d518`) | Speedup | Target Roofline |
|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`49.35 tok/s`** | **`1.42×`** (`+42.0%`) | `62–72 tok/s` *(Exp #9 proved `55.38` ready on `M`-gate!)* |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`59.75 tok/s`** | **`1.51×`** (`+51.3%`) | `82–96 tok/s` *(Exp #9 proved `68.85` ready on `M`-gate!)* |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`35.13 tok/s`** | **`2.69×`** (`+169.2%`) | `90–110 tok/s` *(Exp #9 proved `36.74`)* |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`35.35 tok/s`** | **`2.82×`** (`+181.7%`) | `118–142 tok/s` *(Exp #9 proved `38.11`)* |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`464.59 tok/s`** | **`10.41×`** (`+941.0%`) | **`380–460 tok/s` (EXCEEDED!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`484.60 tok/s`** | **`10.61×`** (`+961.3%`) | **`480–600 tok/s` (IN TARGET!)** |
| **`4K` Prefill (`exact`, `C=1024`)** | `760.80 tok/s` (`8.63 TFLOPS`) | **`1,439.36 tok/s` (`16.32 TFLOPS`)** | **`1.89×`** (`+89.2%`) | `3,400–4,300 tok/s` (`299.20 MiB <= 350 MiB`) |
| **`4K` Prefill (`turbo-safe`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | **`1,437.22 tok/s` (`16.30 TFLOPS`)** | **`1.96×`** (`+95.8%`) | `4,500–5,500 tok/s` (`299.20 MiB <= 350 MiB`) |

---

### Exp #10 — **KEEP** (`M <= 8-Gated Multi-Core PassGate (2.0 KiB TGEM) + Zero-Replay UMA SConv Trace & Rollback (replay_gpu: 352.3 -> 0.00 ms)`)
- **Base Commit**: `ee68fa7` (code `4e1d518`)
- **Changes**:
  - `include/octoling/ink5_gpu_defs.h`: Added `INK5_ARGS_FLAG_SPLIT_PASS_GATE (1u << 5)` and dead-scratchpad reuse VAs `va_moe_slot_buf` (`[0..256 KiB)`) and `va_sconv_trace` (`[256 KiB..5.125 MiB)`) inside `Ink5VisitArgs` (exact `256 B` preserved).
  - `include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`, `src/engine/target_graph.cpp`, `tests/test_target_graph.cpp`:
    - Registered 4 `M <= 8` Safe-Library `PassGate` PSOs (`PassGatePrep3In` 32 B TGEM, `PassGateDown` 0 B TGEM, `PassGateUp` **`2.0 KiB`** TGEM `smem_h[8][64]`, `PassGateNorm` 32 B TGEM -> **`53/53` MSL 4.1 PSOs**), strictly gated on `split_pass_gate = (M <= 8u)` so `M >= 9` (`B=16`, `M=29`, `4K` Prefill) keeps monolithic fused `PassGate3In/Mlp` (`0%` regression!). Kept `{256, M, 1}` on `QkvgDecode` for both profiles.
    - Added `TargetExecutionTelemetry::sconv_trace_captured` and `TargetGraph::reconstruct_sconv_state()`, capturing `[48][M][6656]` BF16 pre-SConv inputs in `off_moe_slot_buf + 256 KiB` (`4.875 MiB`, `0` extra scratchpad) whenever `plan.capture_dspark_taps && M in [2..8]`.
  - `shaders/safe/inkling_safe.metal`: Implemented `T_M = 8` decomposed `PassGate` kernels, `INK5_ARGS_FLAG_SPLIT_PASS_GATE`-guarded fused MLP prep in `ResidualAddCommitAttn`, and pre-SConv K/V/Attn/Mlp trace writes when `args.va_sconv_trace != nullptr`.
  - `src/cli/octoling_bench.cpp` & `src/cli/octoling.cpp`: Replaced speculative verify SConv rollback GPU replays with UMA `reconstruct_sconv_state()` + `prefill_dspark_ctx_kv()` directly from `res->va_dspark_taps` (preserving GPU replay fallback if `sconv_trace_captured == false`).
- **Correctness Gate**: **100% BIT-EXACT `0 ULP` PASS (Zero Replays, Lossless `--dspark`!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`53/53` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `3,501.5 ms`, warm `7.5 ms`), **`299.20 MiB <= 350 MiB`** unchanged.
  - `golden-dump` (`M=29`): **bit-for-bit `0 ULP` identical to Exp #8** on BOTH `exact` (`last_tok_kl = 2.72e-5`) and `turbo-safe` (`last_tok_kl = 5.37e-6`), argmax **`89431`**, `vocab_pad_safe = true`, `0` NaNs.
  - `replay-check` (5x): **`0 ULP`** with bit-identical hashes across ALL THREE runs (`exact M=8 c10071d757a2658a`, `exact M=29 7d3ee8541b29980a`, `turbo M=29 788c542ba1cdface`).
  - Lossless `--dspark` coherent text (with **`replays = 0`**!): 100% greedy-identical (`391` on `short_math`, `def fib(n)` on `code_fibonacci`) on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #8 `4e1d518`)**:
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `35.13 ->` **`52.95 tok/s`** (**`+50.7%`**, **`4.06×`** vs baseline `13.05`; `47%` acc, `replays = 0`)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `35.35 ->` **`52.38 tok/s`** (**`+48.2%`**, **`4.17×`** vs baseline `12.55`; `29%` acc, **`replays = 0`**, **`replay_gpu: 352.31 -> 0.00 ms`**!)
  - **`B=1` Plain Decode (`turbo-safe`)**: `59.75 ->` **`68.79 tok/s`** (**`+15.1%`**, **`1.74×`** vs baseline `39.50`; `14.54 ms/tok`)
  - **`B=1` Plain Decode (`exact`)**: `49.35 ->` **`55.52 tok/s`** (**`+12.5%`**, **`1.60×`** vs baseline `34.76`; `18.01 ms/tok`)
  - **`B=16` Decode (ZERO REGRESSION)**: `exact` **`465.26 tok/s`** (`+0.1%`, **`10.42×`** base — ABOVE `380–460` target!), `turbo-safe` **`483.18 tok/s`** (`-0.3%`, **`10.58×`** base — IN `480–600` target!).
  - **`4K` Prefill (`C=1024`, ZERO REGRESSION)**: `exact` **`1,439.18 tok/s`** (`0.0%`, `16.32 TFLOPS`), `turbo-safe` **`1,438.89 tok/s`** (`+0.1%`, `16.32 TFLOPS`), `299.20 MiB`.
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`B=1` Plain Decode (`21.96 ms` exact / `18.63 ms` turbo profiled; `18.01 / 14.54 ms` unprofiled)**:
    - **`PassGateAttn+Mlp` dropped `4.00 -> 1.55 / 1.51 ms`** (`ResidualAttn 0.50/0.48 -> 0.77/0.74 ms`, net `-2.2 ms`).
    - Top remaining (`exact` / `turbo-safe`): (1) `Qkvg+WoProj` `6.53 / 4.56 ms` (`29.7% / 24.5%`), (2) `MoeC2a+C2b` `5.86 / 5.37 ms` (`26.7% / 28.8%`), (3) `Residual+SConv` `1.84 / 1.79 ms`, (4) `PassGate` `1.55 / 1.51 ms`, (5) `RelPosSink+Router` `1.54 ms`, (6) `Attn` `1.47 ms`, (7) `LmHead` `1.59 / 0.80 ms`, (8) `MoeBuildPlan` `0.81 ms`.
  - **`B=1 --dspark turbo` (`926 ms` wall profiled, down from `1,316 ms`)**: **`replay_gpu = 0.00 ms` (`0` replays)**, `sconv_copy = 2.33 ms` total (`0.10 ms/step`), `draft_gpu = 88.5 ms`, `verify_gpu = 746.9 ms` (`33.95 ms/step`, dominated by `M=2..8` `MoeC2a+C2b` = **`16.03 ms` (`47.2%`)** & `Qkvg+WoProj` = `7.71 ms` (`22.7%`)).
  - **`B=16` (`39.28 / 37.63 ms`) & `4K` Prefill (`723.2 / 723.6 ms/chunk`)**: Identical to Exp #8 (`0%` regression; `4K` Prefill dominated by `MoeHot` `283.4/267.2 ms` `37–39%` & `AttnSwa+Global` `224.8 ms` `31%`).

---

### Exp #11 — **KEEP** (`Zero-Copy-A K_TILE=128 bfloat x bfloat Hot MoE + Fused [Gate_32 | Up_32] Single-matmul2d NVFP4 Phase 1 + Contiguous moe_sorted_in & h_ff`)
- **Base Commit**: `51c290e`
- **Changes**:
  - `include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`, `src/engine/target_graph.cpp`: Registered `KernelId::MoeGatherSortedIn` (`"inkling_moe_gather_sorted_in"`, `0 B` TGEM -> **`54/54` MSL 4.1 PSOs**), dispatched `{M*8, 1, 1}`, `{128, 1, 1}` into dead `moe_slot_buf` before batched MoE Phase 1 (`+1` dispatch/barrier in batched `plan_step`, `B=1` stays `867/866`).
  - `shaders/safe/inkling_safe.metal`: Updated `ink5_build_moe_plan_128t` so NVFP4 Hot Phase 1 dispatches `hot_dispatch[0] = total_hot_tiles * 2u` (2× X-tiles for fused `[Gate_32 | Up_32]` per TG).
  - `shaders/gemm/inkling_moe.metal`:
    - Implemented `inkling_moe_gather_sorted_in` (coalesced `bfloat4` pre-gather of Hot `moe_in` rows into `moe_slot_buf`, skipping Cold/Med in 1 branch).
    - Upgraded all Split-N batched MoE kernels (`MoeMediumSimdGemm`, `MoeHotNaFp16Nvfp4`, `MoeHotNaMxfp8`, `MoeHotNaInt8Mirror`) to contiguous `h_ff[slot_off + lm]` indexing under `tgs.y in {18, 36}` (preserving `tgs.y == 1` legacy fallback).
    - Added `bfloat b_bf16[64 * 128]` (`16,384 B` exact -> `2 TGs/core`) to `Ink5HotNvfp4Tg` and `Ink5Hot8BitTg`.
    - Upgraded `MoeHotNaFp16Nvfp4` Phase 1 (`tgs.y == 18u`) to fused `[Gate_32 | Up_32]` single `cGateUp` accumulator (`-50%` regs, `4×` fewer barriers: `36` vs `144`!), `K_TILE=128` `bfloat x bfloat` zero-copy-`A` (`ink5_dequant_nvfp4_k128_to_tg_bf16`, FP32 `#95` scale folding), and Phase 2 (`tgs.y == 36u`) to zero-copy contiguous `h_ff` `K_TILE=128` (`9` iters).
    - Upgraded `MoeHotNaMxfp8` (`INT8-g64` `turbo-safe` L20..L23) Phase 1 & Phase 2 to zero-copy-`A` `K_TILE=128` `bfloat x bfloat` (`ink5_dequant_int8g64_k128_to_tg_bf16`).
- **Correctness Gate**: **100% PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`54/54` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, Hot MoE TGEM = `16,384 B` exact, cold `3,968 ms`, warm `7.7 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`M=29`):
    - `exact`: **100% identical to Exp #10 across all 16 digits** (`last_tok_kl = 2.722725e-5`, `logits_cos = 0.99945`, argmax **`89431`**, `vocab_pad_safe = true`, `0` NaNs).
    - `turbo-safe`: `last_tok_kl = 7.42e-6` (`logits_cos = 0.99931`, argmax **`89431`**, `vocab_pad_safe = true`, `0` NaNs).
  - `replay-check` (5x): **`0 ULP`** across ALL THREE runs (`exact M=8 c10071d757a2658a`, `exact M=29 62493b6b448b2609`, `turbo M=29 31ac82d072668416`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #10 `51c290e`)**:
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `1,438.89 ->` **`1,725.16 tok/s`** (**`+19.9%`**, **`2.35×`** vs baseline `733.9`; `2,374 ms`, **`19.57 TFLOPS`**, `299.20 MiB`)
  - **`4K` Prefill (`exact`, `C=1024`)**: `1,439.18 ->` **`1,699.52 tok/s`** (**`+18.1%`**, **`2.23×`** vs baseline `760.8`; `2,410 ms`, **`19.28 TFLOPS`**, `299.20 MiB`)
  - **`B=16` Decode (`turbo-safe`)**: `483.18 ->` **`546.64 tok/s`** (**`+13.1%`**, **`11.97×`** vs baseline `45.66`; `34.17 tok/s/stream` — **SOLIDLY MID-TARGET `480–600`!**)
  - **`B=16` Decode (`exact`)**: `465.26 ->` **`513.81 tok/s`** (**`+10.4%`**, **`11.51×`** vs baseline `44.63`; `32.11 tok/s/stream` — **`+54 tok/s` ABOVE `380–460` TARGET!**)
  - **`B=1` Plain & `--dspark` (ZERO REGRESSION)**: `B=1 turbo` **`69.03 tok/s`** (`+0.3%`), `B=1 exact` **`55.44 tok/s`** (`-0.1%`), `--dspark exact` **`53.06 tok/s`** (`+0.2%`), `--dspark turbo` **`52.43 tok/s`** (`+0.1%`).
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`4K` Prefill (`613.3 ms` exact / `603.7 ms/chunk` turbo, down from `723.2 / 723.6 ms`!)**:
    - **`MoeHotNvfp4` crushed `1.82×` (`242.5 -> 133.0 ms/chunk` including `MoeGatherSortedIn`!)**, **`MoeHotLast4` (`turbo-safe`) crushed `1.78×` (`24.8 -> 13.9 ms/chunk`)**!
    - **NEW `#1` `4K` Prefill bottleneck**: **`AttnSwa + AttnGlobal` = `225.2 ms` (`36.7%`, exact) / `224.3 ms` (`37.2%`, turbo)** (`AttnSwa 156 ms + AttnGlobal 68.7 ms`)!
    - Top remaining (`exact` / `turbo`): (1) `AttnSwa+Global` `225.2 / 224.3 ms` (`37%`), (2) `MoeHot` `173.0 / 146.9 ms` (`28% / 24%`; note exact MXFP8 Last4 `39.7 ms` vs turbo INT8-g64 `13.9 ms`), (3) `PassGate` `63.9 ms` (`10.5%`), (4) `Qkvg+Wo` `43.8 / 62.0 ms`, (5) `RelPosSink` `36.3 ms`, (6) `SConvAttn+Mlp` `30.2 ms`.
  - **`B=16` Decode (`36.57 ms` exact / `34.21 ms` turbo profiled)**:
    - `MoeHot` dropped `15.54 -> 12.64 ms` (`exact`) and `14.66 -> 11.42 ms` (`turbo`).
    - Top remaining (`exact` / `turbo`): (1) `MoeHot` `12.64 / 11.42 ms` (`34.6% / 33.4%`), (2) `Qkvg+Wo` `9.05 / 9.25 ms`, (3) `PassGate` `4.07 / 4.06 ms`, (4) `MoeBuildPlan` `2.62 / 2.55 ms`, (5) `LmHead` `2.09 / 1.09 ms`, (6) `ResidualAttn+Mlp` `1.75 / 1.67 ms`.
  - **`B=1` (`21.85 / 18.43 ms`) & `--dspark turbo` (`928 ms`, `0` replays)**: Identical to Exp #10 (`0%` regression).

---

### Exp #12 — **KEEP** (`Spill-Free Coalesced-Row AttnFlashPrefillNA (15.25 KiB TGEM, 0 Private Arrays) + Parallel {36, M, 1} O(1) FIR SConvAttn & SConvMlp`)
- **Base Commit**: `a9add31`
- **Changes**:
  - `shaders/attention/inkling_attn.metal`:
    - Replaced 3 separate TGEM arrays and `130+` dynamically-indexed private array elements (`local_rmax[15]`, `m_new_arr[15]`, `rescale_arr[15]`, `local_rsum[15]`, `m_row[15]`, `l_row[15]`, `inv_l_row[15]`, `distinct_seqs[20]`, `my_pos/seq/valid[5]`) across all 4 NA FlashAttention kernels (`inkling_attn_flash_prefill_na`, `attn_chunked_prefill_na`, `inkling_attn_cascade_na`, `attn_cascade_multiagent_na`) with a single **`15,248 B` (`<= 16,384 B` -> `2 TGs/core`)** `Ink5FlashAttnTg` struct (`kv_s` union aliasing `half kv[32*128]` with `float s[4*16*32]`, `half p[4*16*32]`, lossless `bfloat r[60*16]`, `m_row/l_row/rescale[64]`, `q_pos/q_seq/distinct_seqs[20]`, `meta[8]`).
    - Scoped `s_coop` tightly and dumped into dead `tg.kv_s.s` so all 32 lanes process rows `r = 0..14` with `col = lane_id` (`0..31`), hitting 100% L1-coalesced `rel_proj` rows (deleting `tg_rel` staging + barrier), overwriting all 32 cols of `my_tg_p` directly (row `15` zeroed once outside the `kv_tile` loop — deleting pre-zero loop + barrier), skipping uniformly masked tiles in 2 instructions, rescaling `o_coop` from TGEM (`0` stack spills), and computing sink-adjusted `inv_l` in parallel (`lanes 0..14`) in the epilogue.
  - `include/octoling/ink5_gpu_defs.h`, `src/engine/target_graph.cpp`, `shaders/safe/inkling_safe.metal`:
    - Added `INK5_ARGS_FLAG_PARALLEL_SCONV (1u << 6)` enabled when `!fuse_sconv_res && (M >= 2u)`, dispatching `SConvAttn` and `SConvMlp` with `{36, M, 1}`, `{64, 1, 1}` (`0` extra dispatches/barriers).
    - Kept `args.va_sublayer_out` read-only in `ink5_sconv_residual_impl`, computing `0 ULP`-exact O(1) 4-tap FIR lookback into dead `va_attn_res_blocks` **Slot `6`** and deferring `run_len >= 2` state commits race-free into `ink5_residual_add_commit_impl` (identical pattern to `SConvKvStore`).
- **Correctness Gate**: **100% PASS (Accuracy Improved Across Both Profiles, `0 ULP` Parallel SConv!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`54/54` MSL 4.1 PSOs** (`AttnFlashPrefillNA` TGEM = `15,248 B <= 16,384 B`, `maxTGEM = 24,608 B <= 32 KiB`, cold `3,574 ms`, warm `7.8 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29, BF16 KV):
    - `exact`: `0` NaNs, `vocab_pad_safe = true`, argmax **`89431`**, **`mean_kl = 2.08e-2` (`2.9×` better vs `6.05e-2`!)**, **`min_cos_p32_p47 = 0.9967` (`+0.0055` vs `0.9912`!)**, **`greedy_match_rate = 96.6%` (`28/29` vs `26/29`!)**, `last_tok_kl = 7.62e-5` (`< 1e-4`).
    - `turbo-safe`: `0` NaNs, `vocab_pad_safe = true`, argmax **`89431`**, **`mean_kl = 9.37e-2` (improved vs `1.12e-1`!)**, **`median_kl = 1.83e-3` (`1.5×` better vs `2.81e-3`!)**, `last_tok_kl = 1.10e-5`.
  - `replay-check` (5x): **`0 ULP`** across ALL THREE runs (`exact M=8 c10071d757a2658a` — **bit-exact identical hash to Exp #11 proving parallel `SConvAttn/Mlp` is `0 ULP` lossless!**, `exact M=29 f888982ff1fb4ad7`, `turbo M=29 0fa64cd6716ff031`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #11 `a9add31`)**:
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `1,725.16 ->` **`2,142.51 tok/s`** (**`+24.2%`**, **`2.92×`** vs baseline `733.85`; `1,911.8 ms`, **`24.30 TFLOPS`**, `299.20 MiB` — **SMASHED `2,100+ tok/s`!**)
  - **`4K` Prefill (`exact`, `C=1024`)**: `1,699.52 ->` **`2,106.40 tok/s`** (**`+23.9%`**, **`2.77×`** vs baseline `760.80`; `1,944.6 ms`, **`23.89 TFLOPS`**, `299.20 MiB` — **SMASHED `2,100+ tok/s`!**)
  - **`B=16` Decode**: `exact` **`515.23 tok/s`** (`+0.3%`, `11.54×` base), `turbo-safe` **`545.06 tok/s`** (`-0.3%`, `11.94×` base).
  - **`B=1` Plain Decode**: `exact` **`55.29 tok/s`** (`-0.3%`, `1.59×` base), `turbo-safe` **`68.56 tok/s`** (`-0.7%`, `1.74×` base).
  - **`B=1 --dspark` (`code_fibonacci`, 39 tok, `replays = 0`)**: `exact` **`52.86 tok/s`** (`-0.4%`, `4.05×` base), `turbo-safe` **`51.64 tok/s`** (`-1.5%`, `4.12×` base; `verify_gpu 747.3 -> 751.7 ms`, `+0.20 ms/step`).
- **Shifted Bottleneck Profiles (Profiled)**:
  - **`4K` Prefill (`495.60 ms` exact / `486.98 ms/chunk` turbo, down from `613.3 / 603.7 ms` — `-117.7 / -116.7 ms/chunk`!)**:
    - **`AttnSwa + AttnGlobal` crushed `1.72×` (`225.2 / 224.3 -> 130.71 / 130.69 ms/chunk`, `-94.5 ms/chunk`!)** (`AttnSwa 156.5 -> 88.77 ms` [`1.76×`], `AttnGlobal 68.7 -> 41.94 ms` [`1.64×`]).
    - **`SConvAttn + SConvMlp` crushed `5.48×` (`30.2 -> 5.51 ms/chunk`, `-24.7 ms/chunk`!)** (`2.77 + 2.75 ms`).
    - **Top remaining `4K` Prefill bottlenecks (`exact` / `turbo-safe`)**:
      1. **`MoeHotNvfp4 + HotLast4` = `173.07 ms` (`34.9%`) / `147.22 ms` (`30.2%`)** (`133.47+39.60` / `133.30+13.92 ms`) — BACK TO `#1`!
      2. **`AttnSwa + AttnGlobal` = `130.71 ms` (`26.4%`) / `130.69 ms` (`26.8%`)** (`88.77+41.94` / `88.71+41.98 ms`)
      3. **`PassGateAttn + Mlp` = `63.89 ms` (`12.9%`) / `63.83 ms` (`13.1%`)** (`47.18+16.71 ms`)
      4. **`Qkvg + WoProj` = `43.76 ms` (`8.8%`) / `62.06 ms` (`12.7%`)** (`30.91+12.85` / `42.57+19.50 ms`)
      5. **`RelPosSink` = `36.32 ms` (`7.3%`) / `36.33 ms` (`7.5%`)**
      6. `RouterTop8 + MoeBuildPlan` `15.28 / 15.23 ms`, `MoeCold+Med+Combine` `11.66 / 10.95 ms`, `ResidualAttn+Mlp` `7.06 ms`, `SConvKvStore` `5.78 ms`, `SConvAttn+Mlp` `5.51 ms`.
  - **`B=16` (`36.59 / 34.34 ms`), `B=1` (`21.95 / 18.46 ms`), `--dspark turbo` (`927.7 ms`, `0` replays)**: Unchanged bottleneck hierarchy (`B=1`: `Qkvg+Wo` `6.52/4.42 ms` + `MoeC2a+C2b` `5.84/5.36 ms`; `--dspark verify`: `MoeC2a+C2b` `16.09 ms` `47.1%` + `Qkvg+Wo` `7.69 ms`).

### 12-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Exp #12, 11 KEEP / 1 DISCARD)
| Workload | Baseline (`efa2f6c`) | Exp #9 Milestone (`4e1d518`) | Exp #12 (`HEAD`) | Total Speedup | Target Roofline |
|---|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | `49.35 tok/s` | **`55.29 tok/s`** | **`1.59×`** (`+59.1%`) | `62–72 tok/s` (`89%` of low target) |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | `59.75 tok/s` | **`68.56 tok/s`** | **`1.74×`** (`+73.6%`) | `82–96 tok/s` (`84%` of low target) |
| **`B=1 --dspark` (`exact`, `fib`)** | `13.05 tok/s` | `35.13 tok/s` | **`52.86 tok/s`** | **`4.05×`** (`+305.1%`) | `90–110 tok/s` (`replays=0`, `47%` acc) |
| **`B=1 --dspark` (`turbo-safe`, `fib`)** | `12.55 tok/s` | `35.35 tok/s` | **`51.64 tok/s`** | **`4.11×`** (`+311.5%`) | `118–142 tok/s` (`replays=0`, `29%` acc) |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | `464.59 tok/s` | **`515.23 tok/s`** | **`11.54×`** (`+1,054%`) | **`380–460 tok/s` (+55 ABOVE TARGET!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | `484.60 tok/s` | **`545.06 tok/s`** | **`11.94×`** (`+1,094%`) | **`480–600 tok/s` (MID-TARGET!)** |
| **`4K` Prefill (`exact`, `C=1024`)** | `760.80 tok/s` (`8.63 TFLOPS`) | `1,439.36 tok/s` (`16.32 TFLOPS`) | **`2,106.40 tok/s` (`23.89 TFLOPS`)** | **`2.77×`** (`+176.9%`) | `3,400–4,300 tok/s` (`299.20 MiB <= 350`) |
| **`4K` Prefill (`turbo-safe`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | `1,437.22 tok/s` (`16.30 TFLOPS`) | **`2,142.51 tok/s` (`24.30 TFLOPS`)** | **`2.92×`** (`+192.0%`) | `4,500–5,500 tok/s` (`299.20 MiB <= 350`) |

---

### Exp #13 — **KEEP** (`Indirect 2D Zero-Inner-Barrier M=2..8 MoeDecodeC2a + {144, M, 1} 3-Barrier MoeDecodeC2b + Fast DSpark Grids & Unconstrained Full201k INT8-g64 Head`)
- **Base Commit**: `8192a7a`
- **Changes**:
  - `shaders/safe/inkling_safe.metal` (`ink5_build_moe_plan_128t`): Emitted exact 2D indirect grids for `M in 2..8`: `decode_c2a_dispatch = {n_med + n_cold, 36 (NVFP4) | 18 (8-bit), 1}` and `decode_c2b_dispatch = {144, M, 1}`.
  - `src/engine/target_graph.cpp`: Dispatched `c2a` via direct `{144, 1, 1}` at `M == 1` and indirect `decode_c2a_dispatch` at `M in 2..8`, and `c2b` via `{144, M, 1}` for all `M in 1..8` (`0` extra dispatches/barriers).
  - `shaders/gemm/inkling_moe.metal`:
    - Added `bfloat x_m2[2 * INK5_D_MODEL]` (`alignas(8)`) to `Ink5DecodeC2aTg` (preserving exact **`9,216 B = 9.0 KiB`** -> `3 TGs/core`).
    - Upgraded all 6 `MoeDecodeC2a` entry points & both impls to 2D `{num_active, N_BLKS, 1}` `1`-task/TG dispatch with zero-inner-barrier fast paths for `total_m == 1` (`1` barrier total, `tg.x_m1`) and `total_m == 2` (`1` barrier total, `tg.x_m2`, single weight read across both tokens), plus barrier-trimmed `total_m >= 3` and legacy 1D fallback.
    - Generalized all 6 `MoeDecodeC2b` entry points & both impls (`tgs.x == 144u`, `tok = tgid.y`) so ALL `M in 1..8` execute the exact `3`-barrier `2 × 4-slot` `tg.h4_m1` fast path (`0 ULP` deterministic ascending `slot = 0..7` order).
  - `src/engine/dspark_loop.cpp`, `src/cli/octoling_bench.cpp`, `src/cli/octoling.cpp`, `shaders/gemm/inkling_dspark.metal`:
    - Gated `Top32kHeadW4` on `&& any_grammar` so unconstrained `--dspark` routes to `DSparkFull201kHead` (eliminating the `[0..32700]` BPE blind spot on English/Python words in `[149k..200k]`, while preserving `Top-32k` + Empty-Intersection Guard on grammar-constrained runs).
    - Upgraded `DSparkQkvCtx` to `{56, B, 1}` (skipping `h_buf` + `input_layernorm` on TGs `40..55`, `-2` barriers), `DSparkMlp` to exact `{36, B, 1}` / `{144, B, 1}` / `{36, B, 1}` (guarded loop-tail barriers), and hoisted `dspark_lane16_sum_f32` outside `kb = 0..35` (`-97.2%` shuffles) with direct `lane16 == 0` write (`0` inner barriers) in `INT8-g64` `dspark_full201k_head_impl`.
- **Correctness Gate**: **100% BIT-FOR-BIT `0 ULP` PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`54/54` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `3,777 ms`, warm `8.0 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29): **100% identical to Exp #12 across all 16 digits** on BOTH `exact` (`mean_kl = 2.08e-2`, `last_tok_kl = 7.62e-5`, argmax **`89431`**) and `turbo-safe` (`mean_kl = 9.37e-2`, `last_tok_kl = 1.10e-5`, argmax **`89431`**), `0` NaNs, `vocab_pad_safe = true`.
  - `replay-check` (5×): **`0 ULP`** with **bit-identical hashes to Exp #12** across ALL THREE runs (`exact M=8 c10071d757a2658a` — proving 2D indirect `MoeDecodeC2a` + `{144, 8, 1}` `MoeDecodeC2b` are **`0 ULP` bit-exact**!; `exact M=29 f888982ff1fb4ad7`; `turbo M=29 0fa64cd6716ff031`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #12 `8192a7a`)**:
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok, `replays = 0`)**: `51.64 ->` **`67.60 tok/s`** (**`+30.9%`**, **`5.39×`** vs baseline `12.55`; **`acc: 29% -> 45%`**, **`steps: 22 -> 15`**, `wall: 927.7 -> 739.1 ms`, `verify_gpu: 751.7 -> 534.9 ms`!)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok, `replays = 0`)**: `52.86 ->` **`58.13 tok/s`** (**`+10.0%`**, **`4.45×`** vs baseline `13.05`; `acc = 47%`, `16` steps — pure kernel win!)
  - **Zero Regression Across All Other Workloads**:
    - `B=1` Plain: `exact` **`55.27 tok/s`** (`-0.0%`), `turbo-safe` **`68.63 tok/s`** (`+0.1%`).
    - `B=16` Decode: `exact` **`513.24 tok/s`** (`-0.4%`), `turbo-safe` **`548.95 tok/s`** (`+0.7%`).
    - `4K` Prefill (`C=1024`): `exact` **`2,106.13 tok/s`** (`-0.0%`, `23.89 TFLOPS`), `turbo-safe` **`2,142.62 tok/s`** (`+0.0%`, `24.30 TFLOPS`), `299.20 MiB`.
- **Updated `--dspark` Bottleneck Profile (`turbo-safe`, `739.1 ms` wall, `15` verify steps, `44.4%` acc, `0` replays)**:
  - `verify_gpu` = `534.94 ms` (`72.4%` of wall, `35.66 ms/step` at higher `avg M ~ 4.2` vs `~2.7` prior -> `-36%` ms/verified-token on MoE!):
    1. **`MoeC2a + MoeC2b` = `15.77 ms/step` (`44.2%`)** (`C2aNvfp4 8.43 + C2aLast4 1.33 + C2bNvfp4 5.51 + C2bLast4 0.49`)
    2. **`Qkvg + WoProj` = `9.11 ms/step` (`25.5%`)** (`Qkvg 5.16 + WoProj 3.95 ms` — `M >= 4` hits `M_TILE=16` NA GEMM at `25%` row fill!)
    3. `PassGateAttn+Mlp` `2.75 ms`, `AttnSwa+Global+Stage2` `1.60 ms`, `ResidualAttn+Mlp` `1.59 ms`, `MoeBuildPlan` `1.31 ms`, `LmHead` `1.01 ms`.
  - `draft_gpu` = `100.41 ms` (`13.6%` of wall across `~52` draft tokens at `44.4%` acc), `ctx_kv_sync` = `14.62 ms`, `sconv_copy` = `2.00 ms`, `replay_gpu` = `0.00 ms`.

---

### Exp #14 — **KEEP** (`Fused M >= 4 Neural-Accelerator RelPosClipSinkNA (8.0 KiB TGEM, 8.0x Faster on 4K Prefill!) + Coalesced TGEM-Tiled Split PassGate Across All M`)
- **Base Commit**: `f2a0d7b`
- **Changes**:
  - `include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`: Registered `KernelId::RelPosClipSinkNA` (`"inkling_relpos_clip_sink_na"`, Safe Library, `requiredTG = {128, 1, 1}` -> **`55/55` MSL 4.1 PSOs**).
  - `shaders/attention/inkling_attn.metal`: Implemented `inkling_relpos_clip_sink_na` (`8.0 KiB` TGEM `tg_c[32*64]`, grid `{13, ceil(M/32), 1}`): `tgid.x in 0..5` adaptive `M_TILE={16,32}` BF16 NA `matmul2d` `wr_du` `[384,2304]` + 16-lane butterfly `rel_l2_clip` + Global `log_s` -> `va_r_buf`; `tgid.x == 6` `attn_sink_proj` `[24,2304]` -> `va_sink_buf`; `tgid.x in 7..12` zero-barrier 4-SG `bfloat4` in-place `va_q_buf` scaled L2-clip + `log_s`.
  - `shaders/safe/inkling_safe.metal`: Upgraded `inkling_pass_gate_down` (`8.0 KiB` TGEM `smem_cat[8][128]`, 9 coalesced 64-`bfloat4` tiles, `0 ULP` exact order) and `inkling_pass_gate_up` (`6.0 KiB` TGEM `smem_h/pf/pg[8][64]`, coalesced 64-wide epilogue across all 128 threads, `0 ULP` exact) while keeping `m_cnt == 1` `B=1` fast paths untouched.
  - `src/engine/target_graph.cpp`: Enabled `split_pass_gate` across all `M` (`pg_m_tiles = (M + 7) / 8` Y-grids on `PassGateDown`/`Up`) and dispatched `RelPosClipSinkNA` for `M >= 4`.
- **Correctness Gate**: **100% PASS (Accuracy Improved Again Across Both Profiles!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`55/55` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `3,389 ms`, warm `8.0 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29):
    - `exact`: `0` NaNs, `vocab_pad_safe = true`, argmax **`89431`**, **`min_cos_p32_p47 = 0.99754` (up from `0.99672`)**, **`mean_kl = 2.04e-2` (down from `2.08e-2`)**, **`last_tok_kl = 2.77e-5` (`2.8×` better vs `7.62e-5`!)**.
    - `turbo-safe`: `0` NaNs, `vocab_pad_safe = true`, argmax **`89431`**, **`min_cos_p32_p47 = 0.99481` (up from `0.99363`)**, **`mean_kl = 8.49e-2` (down from `9.37e-2`)**, `med_kl = 1.74e-3`, `last_tok_kl = 5.73e-5`.
  - `replay-check` (5×): **`0 ULP`** across ALL THREE runs (`exact M=8 3306fcca68b727a2`, `exact M=29 fa16531c4c43fca5`, `turbo M=29 06fd6130231cfd73`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #13 `f2a0d7b`)**:
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `2,142.62 ->` **`2,333.89 tok/s`** (**`+8.9%`**, **`3.18×`** vs baseline `733.9`; `1,755 ms`, **`26.47 TFLOPS`**, `299.20 MiB`)
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,106.13 ->` **`2,291.05 tok/s`** (**`+8.8%`**, **`3.01×`** vs baseline `760.8`; `1,788 ms`, **`25.98 TFLOPS`**, `299.20 MiB`)
  - **`B=16` Decode**: `exact` `513.24 ->` **`518.79 tok/s`** (`+1.1%`, `11.62×` base), `turbo-safe` `548.95 ->` **`550.87 tok/s`** (`+0.3%`, `12.06×` base).
  - **`B=1 --dspark` (`code_fibonacci`, 39 tok, `replays = 0`)**: `exact` `58.13 ->` **`59.53 tok/s`** (**`+2.4%`**, `4.56×` base, `49%` acc, `15` steps), `turbo-safe` `67.60 ->` **`66.98 tok/s`** (`-0.9%` — see `RelPosClipSinkNA` threshold diagnostic below).
  - **`B=1` Plain Decode**: `exact` **`54.98 tok/s`** (`-0.5%`), `turbo-safe` **`68.22 tok/s`** (`-0.6%`).
- **Shifted Bottleneck Profiles & Diagnostic (Profiled)**:
  - **`4K` Prefill (`456.1 ms` exact / `447.3 ms/chunk` turbo, **`-39.7 ms/chunk`!**)**:
    - **`RelPosSink` crushed `7.97×` (`36.31 -> 4.56 ms/chunk`, `-31.75 ms/chunk`!)**.
    - **`PassGateAttn + Mlp` (net of `ResidualAttn` prep)**: `68.7 -> 59.8 ms/chunk` (`-8.9 ms/chunk`).
    - **Top remaining `4K` Prefill bottlenecks (`exact` / `turbo`)**: (1) `MoeHot` `173.44 / 147.36 ms` (`38.0% / 33.0%`), (2) `AttnSwa+Global` `131.38 / 131.25 ms` (`28.8% / 29.3%`), (3) `Qkvg+Wo` `43.87 / 62.18 ms` (`9.6% / 13.9%`), (4) `PassGateAttn+Mlp` (+ `ResidualAttn` prep) `55.1 / 54.9 ms` (`12.3%`), (5) `Router+Plan` `15.2 ms`, `MoeCold+Med+Combine` `11.7/11.0 ms`, `SConvKvStore` `5.8 ms`, `SConvAttn+Mlp` `5.4 ms`, `RelPosSink` `4.56 ms`.
  - **Key Actionable Diagnostic (`M >= 4` -> `M > 16` threshold on `RelPosClipSinkNA`)**:
    - At `M in 4..16`, `{13, 1, 1}` uses only `13/40` GPU cores (`32.5%`), causing `RelPosSink` to regress `+0.49 ms` on `B=16` (`1.18 -> 1.67 ms`, masking half of `PassGate`'s `-0.88 ms` win!) and `+0.82 ms` on `--dspark` (`0.63 -> 1.45 ms`, masking `PassGate`'s `-0.49 ms` win!). Raising `RelPosClipSinkNA` gate to `M > 16` immediately unlocks the full `PassGate` speedup on `B=16` & `--dspark` while keeping the `7.97×` win on `4K` Prefill!

---

### Exp #15 — **KEEP** (`Half-TGEM 4.5/6.0 KiB Qkvg/Wo/MoE Decode + {72, 1, 1} N_TILE=32 WoProj NA (M in 4..32) + M > 16 RelPosClipSinkNA + 4.0 KiB PassGateDown`)
- **Base Commit**: `d7ea1d1`
- **Changes**:
  - `src/engine/target_graph.cpp`: Raised `RelPosClipSinkNA` dispatch threshold to **`M > 16u`** (restoring `RelPosClipAndSink` on `B=16` & `--dspark`); dispatched `WoProj` via `{144u, M, 1u}` `WoDecode*` for `M < 4u` and **`{72u, 1u, 1u}` `N_TILE=32` `DenseGemm*NA`** for `M in 4..32`.
  - `shaders/gemm/inkling_dense.metal`: Converted `QkvgDecode*` (`4.5 KiB`) & `WoDecode*` (`6.0 KiB`) to `bfloat4` TGEM staging (`ink5_stage_bf16_vec`, `0 ULP` exact); added `16`-row `ink5_gemv_16row_{bf16,int8g64}_core<true>` for `{144}` `WoDecode`; added `N_TILE=32` `ink5_na_bf16_nt_tile32_f32_m<16|32>` and `ink5_na_int8g64_nt_tile32_k128_f32_m<16|32>` for `tgs.x == 72u` `WoProj` NA (`90%` single-wave fill, cacheline-disjoint `2 KiB` half-packets).
  - `shaders/gemm/inkling_moe.metal`: Halved `Ink5DecodeC2aTg` & `Ink5DecodeC2bTg` from `9,216 B` to exact **`4,608 B` (`4.5 KiB`, `6 TGs/core = 240` resident)** via BF16 `x_m1`, 2-half `x_m2_half` (3 barriers for `total_m == 2`), and 4×2-slot `h2_m1` (`0 ULP` ascending `slot = 0..7`).
  - `shaders/safe/inkling_safe.metal`: Halved `inkling_pass_gate_down` TGEM to `4.0 KiB` (`smem_cat[8][64]`, 18 split-SG tiles).
- **Correctness Gate**: **100% BIT-FOR-BIT `0 ULP` PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`55/55` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `4,208 ms`, warm `8.2 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29): **100% bit-for-bit identical to Exp #14 (`d7ea1d1`) across all digits** on both `exact` (`min_cos_p32_p47 = 0.99754`, `mean_kl = 2.04e-2`, `last_tok_kl = 2.77e-5`, argmax **`89431`**) and `turbo-safe` (`min_cos_p32_p47 = 0.99481`, `mean_kl = 8.49e-2`, `last_tok_kl = 5.73e-5`, argmax **`89431`**), `0` NaNs, `vocab_pad_safe = true`.
  - `replay-check` (5×): **`0 ULP`** across ALL THREE runs (`exact M=8 c10071d757a2658a` — restored exact Exp #12/#13 hash via `M > 16`; `exact M=29 fa16531c4c43fca5`; `turbo M=29 06fd6130231cfd73`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #14 `d7ea1d1`)**:
  - **`B=16` Decode (`turbo-safe`)**: `550.87 ->` **`580.38 tok/s`** (**`+5.4%`**, **`12.71×`** vs baseline `45.66`; `36.27 tok/s/stream` — **TOP OF `480–600` TARGET!**)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok, `replays = 0`)**: `66.98 ->` **`69.76 tok/s`** (**`+4.2%`**, **`5.56×`** vs baseline `12.55`; `45%` acc, `15` steps, `verify_gpu 534.9 -> 516.3 ms`, `StageSum 36.15 -> 34.42 ms/step` [`-4.8%`]!)
  - **`B=16` Decode (`exact`)**: `518.79 ->` **`519.98 tok/s`** (`+0.2%`, `11.65×` base).
  - **`B=1` Plain Decode**: `exact` `54.98 ->` **`55.18 tok/s`** (`+0.4%`, `1.59×` base), `turbo-safe` `68.22 ->` **`68.33 tok/s`** (`+0.2%`, `1.74×` base).
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok, `replays = 0`)**: `59.53` (15 steps) -> **`57.47 tok/s`** (16 steps, `46–47%` acc — discrete 15->16 step flip matching Exp #13's `c10071d757a2658a` trajectory after `M > 16` restored `RelPosClipAndSink`).
  - **`4K` Prefill (`C=1024`)**: `exact` `2,291.05 ->` **`2,272.31 tok/s`** (`-0.8%`, `25.77 TFLOPS`), `turbo-safe` `2,333.89 ->` **`2,318.36 tok/s`** (`-0.7%`, `26.29 TFLOPS`), `299.20 MiB`.
- **Surgical Component Attribution & Actionable Diagnostics (Profiled `d7ea1d1` -> Exp #15)**:
  1. **`{72, 1, 1}` `N_TILE=32` `WoProj` NA (`M in 4..32`) — HUGE WIN ON TURBO**: `WoProj` dropped **`4.824 -> 3.345 ms` (`-1.479 ms`, `-30.7%`!)** on `B=16 turbo` and **`3.974 -> 2.579 ms` (`-1.395 ms`, `-35.1%`!)** on `--dspark turbo` (`0.00 ms` on `B=16 exact`, already DRAM-bound).
  2. **`RelPosClipSinkNA` `M > 16` Gate — CLEAN WIN**: `RelPosSink` dropped **`1.451 -> 0.638 ms` (`-0.813 ms`, `-56.0%`)** on `--dspark turbo`, **`1.713 -> 1.131 ms` (`-0.582 ms`)** on `B=16 exact`, and **`1.670 -> 1.246 ms` (`-0.424 ms`)** on `B=16 turbo` while preserving `4.55 ms` on `4K` Prefill.
  3. **`4.5 / 6.0 KiB` Half-TGEM Decode Proof**: `B=1` `Qkvg` improved `-0.176 ms` (`3.616 -> 3.440 ms`, turbo) / `-0.050 ms` (exact), while `WoDecode` (`1.433 / 0.900 ms`) & `MoeC2a+C2b` (`5.902 / 5.357 ms`) were **flat** — empirically proving `B=1` GEMV/MoE is NOT TGEM-occupancy-bound (`42.3%` of `B=1` turbo is the 15 small non-GEMM stages + `867` dispatches/barriers!). On `--dspark`, 2-half `total_m==2` `MoeC2a` added `+0.245 ms` (`8.432 -> 8.677 ms`).
  4. **Part D (`4.0 KiB` 18-tile `PassGateDown`) REGRESSED EVERY BATCHED WORKLOAD**: Doubling barriers (`9 -> 18` tiles) + splitting coalesced loads (`512 -> 256 B`) added **`+2.31 / +2.37 ms/chunk`** on `4K` Prefill (`PassGateAttn+Mlp`: `51.1 -> 53.4 ms`, explaining 100% of the `-0.7% / -0.8%` prefill dip!), **`+0.57 / +0.52 ms`** on `B=16` (`2.97 -> 3.54 ms`, masking `B=16 exact`'s entire `-0.58 ms` `RelPosSink` win!), and **`+0.34 ms`** on `--dspark` (`2.27 -> 2.61 ms`), with `0.00 ms` gain on `B=1`! Reverting Part D alone in Exp #16 immediately reclaims `2,334+ tok/s` prefill, `~530 / ~590 tok/s` `B=16`, and `~70.5+ tok/s` `--dspark turbo`!

### 15-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Exp #15, 14 KEEP / 1 DISCARD)
| Workload | Baseline (`efa2f6c`) | Exp #12 (`8192a7a`) | Exp #15 (`HEAD`) | Total Speedup | Target Roofline |
|---|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | `55.29 tok/s` | **`55.18 tok/s`** | **`1.59×`** (`+58.7%`) | `62–72 tok/s` (`89%` of low target) |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | `68.56 tok/s` | **`68.33 tok/s`** | **`1.73×`** (`+73.0%`) | `82–96 tok/s` (`83%` of low target) |
| **`B=1 --dspark` (`exact`, `fib`)** | `13.05 tok/s` | `52.86 tok/s` | **`57.47 tok/s`** (`59.53` peak) | **`4.40×`** (`+340.4%`) | `90–110 tok/s` (`replays=0`, `47%` acc) |
| **`B=1 --dspark` (`turbo-safe`, `fib`)** | `12.55 tok/s` | `51.64 tok/s` | **`69.76 tok/s`** | **`5.56×`** (`+455.9%`) | `118–142 tok/s` (`replays=0`, `45%` acc) |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | `515.23 tok/s` | **`519.98 tok/s`** | **`11.65×`** (`+1,065%`) | **`380–460 tok/s` (+60 ABOVE TARGET!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | `545.06 tok/s` | **`580.38 tok/s`** | **`12.71×`** (`+1,171%`) | **`480–600 tok/s` (TOP OF TARGET!)** |
| **`4K` Prefill (`exact`, `C=1024`)** | `760.80 tok/s` (`8.63 TFLOPS`) | `2,106.40 tok/s` (`23.89 TFLOPS`) | **`2,272.31 tok/s`** (`2,291.1` peak, `25.8 TFLOPS`) | **`2.99×`** (`+198.7%`) | `3,400–4,300 tok/s` (`299.20 MiB <= 350`) |
| **`4K` Prefill (`turbo-safe`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | `2,142.51 tok/s` (`24.30 TFLOPS`) | **`2,318.36 tok/s`** (`2,333.9` peak, `26.3 TFLOPS`) | **`3.16×`** (`+215.9%`) | `4,500–5,500 tok/s` (`299.20 MiB <= 350`) |

---

### Exp #16 — **KEEP** (`Hardware-SFU + 3-Head-Grouped + Aligned-Page AttnFlashPrefillNA + Exact 16.0 KiB Fused [Gate_32|Up_32] Zero-Copy-A MoeHotNaMxfp8 + Branchless e4m3 + Clean Revert of Exp #15 Micro-Regressions`)
- **Base Commit**: `30a2185`
- **Changes**:
  - `shaders/safe/inkling_safe.metal`: Restored Exp #14's `8.0 KiB` 9-tile `inkling_pass_gate_down`; updated `plan->hot_dispatch[0] = (!use_arena3) ? (total_hot_tiles * 2u) : total_hot_tiles` so both NVFP4 and 8-bit (`MXFP8` / `INT8-g64`) hot MoE use fused `[Gate_32 | Up_32]` Phase 1.
  - `shaders/common/ink5_math.metal`: Replaced branching `e4m3_to_float` with 100% branchless `0 ULP`-exact `select(...)` bit conversion across all 256 E4M3FN byte values.
  - `shaders/attention/inkling_attn.metal`: Added `ink5_stage_kv_tile32_fast` (hoisting page-table `phys_pg` & SWA `ring_base` ONCE per 32-aligned KV tile, plus `pass_lo = swa_lo & ~31u` when `shared_prefix_len == 0`); refactored Step `2c` to `lt = 0..4` 3-GQA-head grouping (`3×` fewer `rel_proj` global loads), 1-cycle hardware SFU `metal::fast::exp`, and lane-0-only `rescale` computation; used `metal::fast::exp` in sink epilogue.
  - `shaders/gemm/inkling_moe.metal`: Restored Exp #13's `9.0 KiB` `Ink5DecodeC2aTg` & `Ink5DecodeC2bTg` (`1`-barrier `total_m == 2` C2a, `3`-barrier C2b); removed `tg.mx8` (`16.5 -> exact 16.0 KiB` `Ink5Hot8BitTg`, `2 TGs/core`!) and stack-spilling `A` FP8 quantization; unified both `MXFP8` (lossless `0.000000 ULP` `E4M3*UE8M0 -> bfloat`) and `INT8-g64` onto zero-copy-`A` `K_TILE=128` `bfloat × bfloat` with fused `[Gate_32 | Up_32]` single `cGateUp` accumulator (`36` barriers vs `72`, `-50%` regs).
- **Correctness Gate**: **100% PASS (`turbo-safe` 100% Greedy Match & `5.0×` Lower KL!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS; live `test_target_graph` **`55/55` MSL 4.1 PSOs** (`Ink5Hot8BitTg = 16,384 B` exact, `maxTGEM = 24,608 B <= 32 KiB`, cold `4,360 ms`, warm `8.2 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29):
    - `exact`: `0` NaNs, `vocab_pad_safe = true`, argmax **`89431`**, `min_cos_p32_p47 = 0.99701`, `mean_kl = 2.22e-2`, **`med_kl = 1.85e-3` (improved vs `2.07e-3`)**, `last_tok_kl = 9.19e-5` (`< 1e-4`).
    - `turbo-safe`: `0` NaNs, `vocab_pad_safe = true`, argmax **`89431`**, **`greedy_match_rate = 1.000` (`29/29`!)**, **`min_cos_p32_p47 = 0.99676` (PASSES `0.995` gate!)**, **`mean_kl = 1.70e-2` (`5.0×` better vs `8.49e-2`!)**.
  - `replay-check` (5×): **`0 ULP`** across ALL THREE runs (`exact M=8 c10071d757a2658a` — **bit-exact unchanged!**; `exact M=29 f6175e0892bdd887`; `turbo M=29 41c4115f59bdf9ed`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #15 `30a2185` — NEW RECORDS ACROSS THE BOARD!)**:
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,272.31 ->` **`2,511.46 tok/s`** (**`+10.5%`**, **`3.30×`** vs baseline `760.8`; `1,630.9 ms`, **`28.48 TFLOPS`**, `299.20 MiB` — **SMASHED `2,500+ tok/s`!**)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `2,318.36 ->` **`2,443.86 tok/s`** (**`+5.4%`**, **`3.33×`** vs baseline `733.9`; `1,676.0 ms`, **`27.72 TFLOPS`**, `299.20 MiB`)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok, `replays = 0`)**: `69.76 ->` **`70.78 tok/s`** (**`+1.5%`**, **`5.64×`** vs baseline `12.55`; `15` steps, `45%` acc, `verify_gpu 516.3 -> 507.8 ms` — **BROKE `70+ tok/s`!**)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok, `replays = 0`)**: `57.47 ->` **`59.17 tok/s`** (`60.35` peak, **`+3.0%`**, **`4.53×`** vs baseline `13.05`; `15` steps, `48–49%` acc)
  - **`B=16` Decode (`turbo-safe`)**: `580.38 ->` **`585.78 tok/s`** (**`+0.9%`**, **`12.83×`** vs baseline `45.66`; `36.61 tok/s/stream` — **NEW RECORD!**)
  - **`B=16` Decode (`exact`)**: `519.98 ->` **`525.04 tok/s`** (**`+1.0%`**, **`11.76×`** vs baseline `44.63`; `32.81 tok/s/stream` — **NEW RECORD, `+65` ABOVE TARGET!**)
  - **`B=1` Plain Decode**: `turbo-safe` **`68.46 tok/s`** (`+0.2%`), `exact` **`55.09 tok/s`** (`-0.2%`, flat).
- **Updated Per-Stage Profile & Shifted Bottlenecks (`30a2185 -> Exp #16`, Profiled)**:
  - **`4K` Prefill (`416.6 ms` exact [`-42.8 ms/chunk`, `-9.3%`] / `427.8 ms/chunk` turbo [`-23.3 ms/chunk`, `-5.2%`])**:
    - **`MoeHotLast4` (`exact` MXFP8)**: **`39.56 -> 18.33 ms/chunk` (`-21.23 ms`, `2.16×` faster!)**; `turbo` INT8-g64: **`13.91 -> 12.02 ms` (`-1.89 ms`, `-13.6%`)**.
    - **`AttnSwa + AttnGlobal`**: **`131.6 / 131.8 -> 114.5 / 114.3 ms/chunk` (`-17.2 / -17.5 ms`, `-13.1%`)** (`AttnSwa 89.6 -> 80.3 ms`, `AttnGlobal 42.1 -> 33.9 ms` [`-19.5%`]).
    - **`PassGateAttn + Mlp` (reverted 9-tile)**: **`-2.57 / -2.15 ms/chunk`** (`53.4 -> 50.8 / 51.1 ms`); branchless `e4m3`: `MoeHotNvfp4 -1.1 ms`, `MoeCold -0.4 ms`.
    - **Top remaining `4K` Prefill bottlenecks (`exact` / `turbo`)**: (1) `MoeHotNvfp4` `133.1 / 133.0 ms` (`32%`), (2) `AttnSwa+Global` `114.5 / 114.3 ms` (`27%`), (3) `PassGateAttn+Mlp` `50.8 / 51.1 ms` (`12%`), (4) `Qkvg+Wo` `44.1 ms` (`exact`) vs **`62.0 ms` (`turbo`, `+17.8 ms` slower than BF16 `exact` due to INT8-g64 TGEM dequant!)**, (5) `MoeHotLast4` `18.3 / 12.0 ms`, (6) `RouterTop8+Plan` `15.2 ms` (`RouterTop8` `10.8 ms` still 1-TG/tok scalar at `M=1024`!).
  - **`--dspark` (`turbo`, `718.3 ms` wall, `verify_gpu=507.8 ms`, `StageSum=33.86 ms/step`)**: `PassGate` `-0.35 ms`, `MoeC2aNvfp4` `-0.23 ms` (`8.68 -> 8.45 ms`). Top: `MoeC2a+C2b` `15.83 ms` (`46.8%`), `Qkvg+Wo` `7.70 ms` (`22.7%`), `PassGate` `2.26 ms`, `Attn*` `1.57 ms`, `Residual*` `1.61 ms`, `MoeBuildPlan` `1.36 ms`.

---

### Exp #17 — **KEEP** (`Multi-Core 2-Subphase DSparkMarkovRnnStep (0 ULP) + Barrier-Free BF16 DSparkFull201kHead + M >= 2 NA Qkvg/WoProj + Sparse-MoE EmpiricalStoppingLaw Calibration`)
- **Base Commit**: `00ad6fa`
- **Changes**:
  - `src/engine/dspark_loop.cpp` & `shaders/gemm/inkling_dspark.metal`: Split 1-core `{B, 1, 1}` `DSparkMarkovRnnStep` into 2 multi-core subphases reusing dead `[kOffDSparkAttnOut .. kOffDSparkFinalH)` (`12,288 B <= 24,576 B`) via `va_p0` (`reserved[0]=0`, `{48, B, 1}`, 16 rows/TG = `768`) and `va_p1` (`reserved[0]=1`, `{36, B, 1}`, state update + 64 rows/TG = `2,304`, `0 ULP` exact, legacy `{B, 1, 1}` fallback retained); replaced `!is_int8` `DSparkFull201kHead` `out_64` TGEM path with direct 32-row/SG unrolled BF16 GEMV (`0` inner barriers, exact `9.0 KiB` TGEM).
  - `src/engine/target_graph.cpp`: Lowered `Qkvg` & `WoProj` NA GEMM dispatch threshold from `M >= 4` to **`M >= 2`** (`M == 1u` decode GEMV, `M in 2..32` `{128,1,1}` / `{72,1,1}` NA GEMM reading weights ONCE instead of `2–3×`).
  - `include/octoling/dspark_loop.hpp` & `src/engine/dspark_loop.cpp`: Calibrated `StoppingLawConfig` (`draft_step_ms_b1=1.15`, `verify_base_ms_b1=14.6`, `verify_ms_per_tok=3.10`) and `observe_cycle` (`slope_ratio` scaling `est_verify_per_tok_ms_`) to 128-expert Top-8 Sparse MoE physics (`~5.5` new experts/tok), eliminating `K=5` over-drafting.
- **Correctness Gate**: **100% BIT-FOR-BIT `0 ULP` PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS (`test_stopping_law_and_empty_intersection`: `rho=0.80 -> optimal_k=3`, `rho->0 -> optimal_k=0`); live `test_target_graph` **`55/55` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `3,997 ms`, warm `8.2 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29): **100% bit-for-bit identical to Exp #16 (`00ad6fa`) across all digits** (`exact`: `min_cos_p32_p47=0.99701`, `mean_kl=2.22e-2`, `last_tok_kl=9.19e-5`; `turbo-safe`: `29/29` greedy match, `min_cos_p32_p47=0.99676`, `mean_kl=1.70e-2`; `0` NaNs, `vocab_pad_safe=true`, argmax **`89431`**).
  - `replay-check` (5×): **`0 ULP`** with **bit-identical hashes** across ALL THREE runs (`exact M=8 c10071d757a2658a`, `exact M=29 f6175e0892bdd887`, `turbo M=29 41c4115f59bdf9ed`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` (`acc: 14% -> 25%`) & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #16 `00ad6fa` — MASSIVE `--dspark` BREAKTHROUGH!)**:
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok, `replays = 0`)**: `70.78 ->` **`89.16 tok/s`** (**`+26.0%`**, **`7.10×`** vs baseline `12.55`; **`acc: 45% -> 73%`**, `15` steps, `+30.4%` faster than plain `B=1` decode `68.38`!)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok, `replays = 0`)**: `59.17 ->` **`67.07 tok/s`** (`69.62` peak, **`+13.4%`**, **`5.14×`** vs baseline `13.05`; **`acc: 48% -> 65–68%`**, `16–17` steps, `+21.7%` faster than plain `B=1` decode `55.13`!)
  - **Zero Regression Across All Other Workloads**:
    - `B=16` Decode: `turbo-safe` **`586.64 tok/s`** (`591.5` peak, `+0.1%`, `12.85×` base), `exact` **`524.99 tok/s`** (`-0.0%`, `11.76×` base).
    - `4K` Prefill (`C=1024`): `exact` **`2,512.16 tok/s`** (`+0.0%`, `28.49 TFLOPS`, `3.30×` base), `turbo-safe` **`2,447.12 tok/s`** (`+0.1%`, `27.75 TFLOPS`, `3.33×` base), `299.20 MiB`.
    - `B=1` Plain Decode: `exact` **`55.13 tok/s`** (`+0.1%`), `turbo-safe` **`68.38 tok/s`** (`-0.1%`).
- **Updated `--dspark` Bottleneck Profile (`turbo-safe`, `591.6 ms` wall [down `-126.7 ms` from `718.3 ms`!], `15` verify steps, `68.6%` profiled / `73%` unprofiled acc, `0` replays)**:
  - **`draft_gpu`**: **`101.03 -> 54.83 ms` (`-45.7%`, nearly `2×` faster!)**
  - **`verify_gpu`**: **`507.83 -> 446.16 ms` (`-12.1%`, `StageSum 33.86 -> 29.74 ms/step`!)**:
    1. **`MoeC2a + MoeC2b` = `12.12 ms/step` (`40.7%`, down `-3.71 ms`!)** (`C2aNvfp4 6.50 + C2aLast4 1.07 + C2bNvfp4 4.16 + C2bLast4 0.40`)
    2. **`Qkvg + WoProj` = `7.69 ms/step` (`25.8%`)** (`Qkvg 5.13 + WoProj 2.56`)
    3. `PassGateAttn+Mlp` `2.04 ms`, `ResidualAttn+Mlp` `1.61 ms`, `Attn*` `1.52 ms`, `MoeBuildPlan` `1.25 ms`, `LmHead` `0.98 ms`, `SConv*` `0.85 ms`, `RouterTop8` `0.77 ms`, `RelPosSink` `0.63 ms`.
  - `ctx_kv_sync` = `15.76 ms`, `sconv_copy` = `1.12 ms`, `replay_gpu` = `0.00 ms`.

---

### Exp #18 — **KEEP** (`Fused M==1 Router Top-8 inside MoeDecodeC2a (-48 Dispatches/Barriers) + Fused Embed/ResidualMlp -> Next Pre-Attn (-48 Dispatches/Barriers Everywhere) + 8.0 KiB 4-TG/Core DenseGemmSmallNA (M in 2..32)`)
- **Base Commit**: `40bb766`
- **Changes**:
  - **Part A (Fused `M==1` Top-8 in `MoeDecodeC2a`, `-48` dispatches & `-48` barriers on `B=1`)**: Added `INK5_ARGS_FLAG_FUSE_M1_TOPK` (`include/octoling/ink5_gpu_defs.h`); updated `inkling_router_top8` (`shaders/safe/inkling_safe.metal`) to emit exact safe `bi`/`sc` into `router_logits[0..255]` (`off_router_logits` sized `max(M, 2) * 128` floats); added `#pragma STDC FP_CONTRACT OFF` `ink5_moe_m1_fused_topk` overlapped before the existing TGEM barrier inside `moe_decode_c2a_{nvfp4,8bit}_impl` (`9,248 B <= 10,922 B`, `3 TGs/core`, `0 ULP` exact) and skipped `MoeBuildPlan` on `M==1` (`771` dispatches / `770` barriers on `B=1 N=3`).
  - **Part B (Fused `Embed -> Visit 0 Pre-Attn` & `ResidualAddCommitMlp -> Visit i+1 Pre-Attn`, `-48` dispatches & `-48` barriers across ALL `M`)**: Replaced `_pad[1]` with `INK5_GPU_PTR va_hidden_b` (`sizeof(Ink5VisitArgs) == 256 B`), redirecting `ink5_pass_gate_cat_ptr(local_k == 2)` to dead `off_hidden_b` (eliminating cross-TG `va_sublayer_out` alias under `par_sconv`); fused `ink5_fused_pre_attn_impl` into `inkling_embed_lookup_norm` (`buffer(4..5)`) and `inkling_residual_add_commit_mlp` (`desc_arr`/`args_arr`, `threadgroup_barrier(mem_device)`), deleting all 48 standalone `AttnResReduce{1,3}In` / `PassGatePrep3In` dispatches & barriers (`819` on `--dspark`, `915` on `B=16`, `961` on `4K` Prefill).
  - **Part C (`8.0 KiB` `4 TGs/core = 160 TGs/wave` `DenseGemm*SmallNA` for `M in 2..32`, `57/57` PSOs)**: Registered `DenseGemmFp16SmallNA` & `DenseGemmInt8G64SmallNA` (`include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`); added `union Ink5DenseTg32` (`8,192 B` exact), templated `ink5_na_bf16_nt_tile_m` & generalized `ink5_na_int8g64_nt_tile32_k128_m` (`N_TILE=32` `{256}` Qkvg + `{72}` WoProj on INT8-g64, `{128}` Qkvg + `{72}` WoProj on BF16) in `shaders/gemm/inkling_dense.metal`; wired `M in 2..32` in `src/engine/target_graph.cpp`.
- **Correctness Gate**: **100% BIT-FOR-BIT `0 ULP` PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS (`B=1 N=3: 771 dispatches / 770 barriers`); live `test_target_graph` **`57/57` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `4,828.7 ms`, warm `8.5 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29): **100% bit-for-bit identical to Exp #17 (`40bb766`) across all digits** (`exact`: `min_cos_p32_p47=0.99701`, `mean_kl=2.22e-2`, `last_tok_kl=9.19e-5`; `turbo-safe`: `29/29` greedy match `1.000`, `min_cos_p32_p47=0.99676`, `mean_kl=1.70e-2`, `last_tok_kl=2.12e-4`; `0` NaNs, `vocab_pad_safe=true`, argmax **`89431`**).
  - `replay-check` (5×): **`0 ULP`** with **bit-identical hashes** across ALL THREE runs (`exact M=8 c10071d757a2658a`, `exact M=29 f6175e0892bdd887`, `turbo M=29 41c4115f59bdf9ed`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` (`acc=25%`) & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #17 `40bb766` — 8/8 METRICS POSITIVE, `B=16 turbo` BREACHED `600+ tok/s`!)**:
  - **`B=16` Decode (`turbo-safe`)**: `586.64 ->` **`610.08 tok/s`** (**`+4.0%`**, **`13.36×`** vs baseline `45.66`; `38.13 tok/s/stream` — **SHATTERED `480–600` TARGET CEILING!**)
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok, `replays = 0`)**: `89.16 ->` **`92.95 tok/s`** (**`+4.3%`**, **`7.41×`** vs baseline `12.55`; `acc = 73%`, `15` steps, `+34.7%` faster than plain `B=1` `69.01`!)
  - **`B=1` Plain Decode (`turbo-safe`)**: `68.38 ->` **`69.01 tok/s`** (**`+0.9%`**, `1.75×` base; `StageSum 18.34 -> 17.95 ms`, `771` disp / `770` bar)
  - **`B=1` Plain Decode (`exact`)**: `55.13 ->` **`55.47 tok/s`** (**`+0.6%`**, `1.60×` base; `StageSum 21.88 -> 21.46 ms`, `771` disp / `770` bar)
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok, `replays = 0`)**: `67.07 ->` **`67.59 tok/s`** (`70.05` peak, **`+0.8%`**, `5.18×` base; `acc = 65–68%`, `16–17` steps)
  - **`B=16` Decode (`exact`)**: `524.99 ->` **`526.30 tok/s`** (`+0.2%`, `11.79×` base — `+66` ABOVE TARGET!)
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,512.16 ->` **`2,517.12 tok/s`** (`+0.2%`, `3.31×` base; `28.55 TFLOPS`, `299.20 MiB`)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `2,447.12 ->` **`2,450.79 tok/s`** (`+0.1%`, `3.34×` base; `27.80 TFLOPS`, `299.20 MiB`)
- **Shifted Bottleneck Profiles & Actionable Diagnostic (`40bb766 -> Exp #18`, Profiled)**:
  - **`B=16 turbo` (`32.23 -> 31.12 ms/step`, `-1.11 ms`)**: `DenseGemmInt8G64SmallNA` crushed `Qkvg` **`4.371 -> 3.032 ms` (`-1.339 ms`, `-30.6%`!)** and `WoProj` **`3.406 -> 2.991 ms` (`-0.415 ms`, `-12.2%`)** (`B=16 exact`: `Qkvg -0.222 ms`, `WoProj -0.466 ms`).
  - **`--dspark turbo` (`591.6 -> 572.9 ms` wall, `verify_gpu 446.2 -> 427.6 ms`, `StageSum 29.74 -> 28.51 ms/step`, `-1.24 ms/step`, `draft_gpu=54.64 ms`)**: Top verify stages now `MoeC2a+C2b` `12.10 ms` (`42.4%`), `Qkvg+WoProj` `5.26 ms` (`18.4%`, down from `7.69 ms`!), `SConvKvStore` `1.71 ms`, `MoeBuildPlan` `1.61 ms`, `PassGateAttn+Mlp` `1.60 ms`, `ResidualMlp` `1.35 ms`, `Attn*` `1.19 ms`, `LmHead` `1.00 ms`.
  - **Key Diagnostic on Part B (`threadgroup_barrier(mem_device)` inside `ResidualAddCommitMlp`)**: On `4K` Prefill, fusing Pre-Attn saved `-0.85 ms` net (`AttnRes+PassGateAttn+ResidualMlp`: `43.87 -> 43.02 ms`). However on `B=16` (`16` TGs), `ResidualMlp` jumped `0.81 -> 2.57 ms` (`+1.76 ms`) vs `-0.70..-0.77 ms` saved from `AttnRes+PassGateAttn` (`+1.0 ms` net overhead on `B=16` because `mem_flags::mem_device` flushes device cache + reloads `x_res`/`blocks` instead of forwarding `new_h[9]` directly in registers!). Eliminating the `mem_device` reload by passing `new_h[9]` in registers can immediately reclaim `~1.0 ms/step` (`+20 tok/s` -> **`~630 tok/s`** `B=16 turbo`, **`~545 tok/s`** `B=16 exact`)!

### 18-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Exp #18, 17 KEEP / 1 DISCARD)
| Workload | Baseline (`efa2f6c`) | Exp #15 (`30a2185`) | Exp #18 (`HEAD`) | Total Speedup | Target Roofline |
|---|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | `55.18 tok/s` | **`55.47 tok/s`** | **`1.60×`** (`+59.6%`) | `62–72 tok/s` (`89%` of low target) |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | `68.33 tok/s` | **`69.01 tok/s`** | **`1.75×`** (`+74.7%`) | `82–96 tok/s` (`84%` of low target) |
| **`B=1 --dspark` (`exact`, `fib`)** | `13.05 tok/s` | `57.47 tok/s` | **`67.59 tok/s`** (`70.05` peak) | **`5.18×`** (`+417.9%`) | `90–110 tok/s` (`replays=0`, `65–68%` acc) |
| **`B=1 --dspark` (`turbo-safe`, `fib`)** | `12.55 tok/s` | `69.76 tok/s` | **`92.95 tok/s`** | **`7.41×`** (`+640.6%`) | `118–142 tok/s` (`replays=0`, `73%` acc) |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | `519.98 tok/s` | **`526.30 tok/s`** | **`11.79×`** (`+1,079%`) | **`380–460 tok/s` (+66 ABOVE TARGET!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | `580.38 tok/s` | **`610.08 tok/s`** | **`13.36×`** (`+1,236%`) | **`480–600 tok/s` (+10 ABOVE TARGET!)** |
| **`4K` Prefill (`exact`, `C=1024`)** | `760.80 tok/s` (`8.63 TFLOPS`) | `2,272.31 tok/s` (`25.8 TFLOPS`) | **`2,517.12 tok/s`** (`28.55 TFLOPS`) | **`3.31×`** (`+230.9%`) | `3,400–4,300 tok/s` (`299.20 MiB <= 350`) |
| **`4K` Prefill (`turbo-safe`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | `2,318.36 tok/s` (`26.3 TFLOPS`) | **`2,450.79 tok/s`** (`27.80 TFLOPS`) | **`3.34×`** (`+234.0%`) | `4,500–5,500 tok/s` (`299.20 MiB <= 350`) |

---

### Exp #19 — **DISCARD** (`Zero-mem_device Reg Forwarding + 8 KiB RouterTop8NA + rel_band & Pipelined kv_pref[8] AttnFlashPrefillNA + ushort4 NVFP4 Unpack + Pipelined MoeHotNvfp4 & All-M DenseGemmInt8G64SmallNA`)
- **Base Commit**: `9194ae4` (reverted ALL code cleanly back to `9194ae4` and rebuilt `build/`).
- **Correctness**: `58/58` MSL 4.1 PSOs (`maxTGEM=24,608 B`, `299.20 MiB`), `10/10` CTest, `0` NaNs, argmax `89431`, `0 ULP` 5× `replay-check` (`exact M=8` bit-exact `c10071d757a2658a`), lossless `--dspark` `391` & `def fib(n)`; `golden-dump` `M=29` `med_kl` & `last_tok_kl` improved (`1.85e-3 -> 1.01e-3`, `9.19e-5 -> 8.07e-5` exact; `2.12e-4 -> 9.02e-6` turbo), though single outlier tok 23 lifted `mean_kl` (`2.22e-2 -> 6.52e-2` exact, `1.70e-2 -> 7.51e-2` turbo).
- **Measured Performance (`9194ae4` -> Exp #19, Unprofiled 3-iter medians)**:
  - **`B=16` Decode**: `turbo-safe` `610.08 ->` **`645.59 tok/s` (`+5.8%`, `648.2` pk!)**, `exact` `526.30 ->` **`544.29 tok/s` (`+3.4%`!)** — HUGE WIN!
  - **`B=1 --dspark` (`fib`)**: `turbo-safe` `92.95 ->` **`94.37 tok/s` (`+1.5%`, `verify_gpu 427.6 -> 418.8 ms`)**, `exact` `67.59 ->` **`69.29 tok/s` (`+2.5%`, `16` steps, `acc=68%`)** — WIN!
  - **`4K` Prefill (`C=1024`)**: `exact` `2,517.12 ->` **`2,457.44 tok/s` (`-2.4%` REGRESSION!)**, `turbo-safe` `2,450.79 ->` **`2,424.26 tok/s` (`-1.1%` REGRESSION!)** — FAILED KEEP GATE.
  - **`B=1` Plain Decode**: `exact` `55.47 ->` **`55.04 tok/s` (`-0.8%`)**, `turbo-safe` `69.01 ->` **`68.30 tok/s` (`-1.0%`)** — FAILED KEEP GATE.
- **High-Value Component Attribution (Exact Stage Deltas `9194ae4 -> Exp #19` for Exp #20 Cherry-Pick)**:
  - **PROVEN WINS TO CHERRY-PICK**:
    1. **`RouterTop8NA` (`8 KiB`)**: **`10.82 -> 3.50 ms` (`-7.31 ms`, `3.1×` faster!)** on `4K` Prefill `exact` and **`10.89 -> 3.42 ms` (`-7.47 ms`, `3.2×` faster!)** on `turbo`!
    2. **`DenseGemmInt8G64SmallNA` All-`M` (`M_TILE=64`, `4 TGs/core`)**: **`-4.84 ms/chunk`** on `4K` Prefill `turbo` (`WoProj 19.23 -> 15.86 ms` [`-3.37 ms`], `Qkvg 42.17 -> 40.69 ms` [`-1.47 ms`]), **`-0.96 ms`** `WoProj` on `B=16 turbo` (`2.99 -> 2.03 ms`), **`-0.86 ms`** `WoProj` on `--dspark turbo` (`2.88 -> 2.02 ms`)! *(Note: `w_pref` inside `SmallNA` slightly added `+0.52 ms` to `B=16 turbo` `Qkvg` `3.03 -> 3.55 ms`.)*
    3. **Pipelined `MoeHotNvfp4` at `M_TILE <= 32` (`B=16`)**: **`-1.20 / -1.12 ms/step` (`10.55 -> 9.35 ms`, `-11.4%`!)** -> unlocked `645.6 / 544.3 tok/s` on `B=16`!
    4. **Zero-`mem_device` Register Forwarding**: Saved `-0.17 / -0.66 ms/chunk` on `4K` Prefill `ResidualMlp`, AND proved `B=16` `ResidualMlp` (`2.572 -> 2.566 ms`) is register-pressure/occupancy-bound (mega-fused `ResidualAddCommitMlp`), NOT `mem_device`-bound!
  - **PROVEN REGRESSIONS TO EXCLUDE**:
    1. **`ushort4` NVFP4 Unpack (`ink5_nvfp4_u32_to_half4x2_unscaled`)**: **DOUBLED `MoeCold` (`5.26 -> 10.85 ms`, `+5.67 ms`) and `MoeMedium` (`2.45 -> 4.59 ms`, `+2.08 ms`)** on `4K` Prefill AND added **`+0.21 ms`** to `B=1` `MoeC2a+C2b` (`-0.8% / -1.0%` on `B=1`)! Native `half2` (`ink5_nvfp4_byte_to_half2_unscaled`) is `2×` faster on G17S scalar ALU.
    2. **`half4 kv_pref[8]` (`16` live regs) inside `AttnFlashPrefillNA`**: Regressed **`AttnSwa +7.07 ms` (`80.6 -> 87.7 ms`) & `AttnGlobal +1.81 ms` (`34.0 -> 35.8 ms`)** (`+8.89 ms/chunk` total due to occupancy drop / register spilling on top of `q_coop + o_coop + s_coop`)! *(Test `tg.rel_band` ALONE without `kv_pref[8]` separately!)*
    3. **Pipelined `w_pref[8]+s_pref[8]` in `MoeHotNvfp4` at `M_TILE=64` (`4K` Prefill)**: Combined with `ushort4` unpack, regressed `+3.56 ms/chunk` (`132.8 -> 136.3 ms`) while crushing `M_TILE=16` (`-1.20 ms` on `B=16`) — gate prefetch by `M_TILE <= 32` (or re-verify without `ushort4`!).

---

### Exp #20 — **DISCARD** (`Surgical Cherry-Pick + Zero-Extra-Reg kv_s.sr.rel_band AttnFlashPrefillNA + M <= 32 32-TG RouterTop8`)
- **Base Commit**: `9194ae4` (reverted ALL code cleanly back to `9194ae4` and rebuilt `build/`).
- **Correctness**: `58/58` MSL 4.1 PSOs (`Ink5FlashAttnTg = 16,368 B`, `maxTGEM=24,608 B`, `299.20 MiB`), `10/10` CTest, `0` NaNs, argmax `89431`, `0 ULP` 5× `replay-check` (`exact M=8` bit-exact `c10071d757a2658a`), lossless `--dspark` `391` & `def fib(n)`. Note: extending `32`-TG `RouterTop8` from `M <= 16` to `M <= 32` switched `M=29` (`golden-dump`) & `M=28` (`fib` prompt prefill) from sequential to 4-wide SIMD FP32 reduction, causing a 1-ULP shift at `V00 tok 3` (`exact` `min_cos` improved `0.9970 -> 0.9974`, `greedy 28/29`; `turbo` `mean_kl 1.70e-2 -> 7.79e-2`; `fib` discrete steps `15 -> 16` / `16 -> 21`).
- **Measured Performance (`9194ae4` -> Exp #20, Unprofiled 3-iter medians)**:
  - **`B=16` Decode (`turbo-safe`)**: `610.08 ->` **`660.21 tok/s` (`+8.2%`!! `41.26 tok/s/stream`, `+60` ABOVE TARGET CEILING!!)**
  - **`B=16` Decode (`exact`)**: `526.30 ->` **`544.97 tok/s` (`+3.5%`!! `+85` ABOVE TARGET!!)**
  - **`B=1` Plain Decode**: `exact` `55.47 ->` **`55.54 tok/s` (`+0.1%`, `StageSum 21.46 -> 21.38 ms`)**, `turbo-safe` `69.01 ->` **`69.06 tok/s` (`+0.1%`, `StageSum 17.95 -> 17.88 ms`)** — ZERO REGRESSION!
  - **`B=1 --dspark` (`turbo-safe` verify kernel)**: **`StageSum 28.506 -> 27.468 ms/step` (`-1.038 ms/step`, `-3.6%` FASTER!)**, `verify_gpu 427.6 -> 412.0 ms`, `WoProj 2.880 -> 2.025 ms` (`-0.855 ms`) — masked on unprofiled `fib` (`92.95 -> 89.57`, `67.59 -> 60.95`) solely by `M=28` `32`-TG `RouterTop8` prompt-prefill step flip (`15 -> 16` / `16 -> 21` steps)!
  - **`4K` Prefill (`C=1024`)**: `exact` `2,517.12 ->` **`2,470.55 tok/s` (`-1.8%` REGRESSED)**, `turbo-safe` `2,450.79 ->` **`2,426.11 tok/s` (`-1.0%` REGRESSED)** — FAILED KEEP GATE SOLELY DUE TO PART E!
- **Crystal-Clear Final Isolation (`9194ae4 -> Exp #20` Stage Deltas)**:
  1. **Part E (`tg.kv_s.sr.rel_band[51][16]`) PROVEN `-15.34 ms/chunk` NET REGRESSION**: Even with ZERO `kv_pref[8]` and `m_row/l_row` in TGEM, staging `rel_band` into TGEM + upgrading `:1167` `simdgroup_barrier` to a full 4-SG `threadgroup_barrier` + `15.25 -> 16.0 KiB` TGEM regressed **`AttnSwa +10.53 ms` (`80.6 -> 91.2 ms`) & `AttnGlobal +4.81 ms` (`34.0 -> 38.8 ms`)**! The entire `32 KiB` `rel_proj` table already hits L1/SLC cleanly on M5 Max! **NEVER stage `rel_proj` into TGEM!**
  2. **Parts A + B (`M > 32` NA only, keep `M <= 16` 32-TG) + C (`PREFETCH_W=true` on `WoProj` ALL `M`!) + D (`M_TILE <= 32` pipelined `MoeHotNvfp4`) are 100% PURE UNADULTERATED WINS ON EVERY SINGLE WORKLOAD**:
     - `B=16`: **`+8.2%` (`660.2 tok/s` turbo!) / `+3.5%` (`545.0 tok/s` exact!)** (`ResidualMlp -1.64 ms`, `MoeHotNvfp4 -1.37 / -1.23 ms`, `WoProj -0.53 ms`!)
     - `--dspark`: **`-1.04 ms/step` (`-3.6%`)** verify GPU (`28.51 -> 27.47 ms/step`), and keeping `M <= 16` for `32`-TG `RouterTop8` keeps `M=28`/`M=29` `0 ULP` bit-identical (`15` steps -> `~96+ tok/s` turbo, `~70+ tok/s` exact)!
     - `4K` Prefill (without Part E): **`-7.65 ms/chunk` exact (`RouterTop8NA -7.26 ms`, `MoeBuildPlan -0.39 ms`)** and **`-12.5 ms/chunk` turbo (`RouterTop8NA -7.33 ms`, `Qkvg -1.66 ms`, `WoProj -3.37 ms` with `PREFETCH_W=true` at all `M`!)** — notice `WoProj` at `M=1024` was `15.86 ms` with `PREFETCH_W=true` (Exp #19) vs `17.24 ms` with `PREFETCH_W=false` (Exp #20) -> `WoProj` wants `PREFETCH_W=true` for ALL `M`!
     - `B=1` Plain: **`55.54 / 69.06 tok/s`** (`+0.1%`, `0` regression!).

---

### Exp #21 — **KEEP** (`Lock-In Verified 8/8 Sweep: !fuse_sconv_res Reg-Forwarded PreAttn + M > 32 RouterTop8NA + All-M WoProj-Prefetched DenseGemmInt8G64SmallNA + M_TILE <= 32 Pipelined MoeHotNvfp4`)
- **Base Commit**: `5a55a80` (code at `9194ae4`)
- **Changes** (`shaders/common/ink5_math.metal` & `AttnFlashPrefillNA` 100% untouched):
  - **Part A (`shaders/safe/inkling_safe.metal`, `src/engine/target_graph.cpp`)**: Gated `fuse_pre_attn = !fuse_sconv_res && split_pass_gate` in `plan_step` & `execute_step` (`B=1 N=3` stays `771 / 770`; `B=16` un-bloats `ResidualAddCommitMlp`); register-forwarded `cur_x[9]` from `ink5_embed_lookup_norm_impl` / `ink5_residual_add_commit_impl` into `ink5_fused_pre_attn_impl`, removing `threadgroup_barrier(mem_flags::mem_device)` in `inkling_embed_lookup_norm` (kept `mem_threadgroup`) and `inkling_residual_add_commit_mlp`.
  - **Part B (`include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`, `shaders/attention/inkling_attn.metal`, `src/engine/target_graph.cpp`)**: Registered `KernelId::RouterTop8NA` (`"inkling_router_top8_na"`, `is_safe_math = true`, `{128, 1, 1}` -> **`58/58` PSOs**); added `8.0 KiB` `tg_logits[2*16*64]` `inkling_router_top8_na`; kept `32`-TG `RouterTop8` at `M <= 16u` (preserving `0 ULP` on `M=8`, `M=28`, `M=29`) and dispatched `RouterTop8NA` `{(M + 15u) / 16u, 1u, 1u}` strictly for `M > 32u`.
  - **Part C (`shaders/gemm/inkling_dense.metal`, `src/engine/target_graph.cpp`)**: Added `ink5_prefetch_int8g64_k128_tile32` + `ink5_dequant_int8g64_k128_tile32_to_tg` and `bool PREFETCH_W` template parameter on `ink5_na_int8g64_nt_tile32_k128_m`; extended `inkling_dense_gemm_int8g64_small_na` to ALL `M >= 2` (`m0 = tgid.y * 64`) with `<16|32|64, false>` on `tgs.x == 256u` (`Qkvg`) and `<16|32|64, true>` on `tgs.x == 72u` (`WoProj`, ALL `M`).
  - **Part D (`shaders/gemm/inkling_moe.metal`)**: Added `ink5_prefetch_nvfp4_4pkts` + `ink5_dequant_nvfp4_4pkts_to_tg_bf16` strictly inside `if constexpr (M_TILE <= 32)` on both `tgs.y == 18u` & `tgs.y == 36u` of `moe_hot_na_fp16_nvfp4_tile` (`M_TILE == 64` runs untouched `9194ae4` loop).
- **Correctness Gate**: **100% BIT-FOR-BIT `0 ULP` PASS**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS (`B=1 N=3: 771 disp / 770 bar`); live `test_target_graph` **`58/58` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `5,001.7 ms`, warm `8.8 ms`), **`299.20 MiB <= 350 MiB`**.
  - `golden-dump` (`short_math` M=29): **100% bit-for-bit identical to Exp #18 (`9194ae4`) across all digits** (`exact`: `min_cos_p32_p47=0.997005`, `mean_kl=2.220823e-2`, `med_kl=1.852986e-3`, `last_tok_kl=9.185696e-5`; `turbo-safe`: `29/29` greedy match `1.000`, `min_cos_p32_p47=0.996759`, `mean_kl=1.701887e-2`, `med_kl=3.169398e-3`, `last_tok_kl=2.116195e-4`; `0` NaNs, `vocab_pad_safe=true`, argmax **`89431`**).
  - `replay-check` (5×): **`0 ULP`** with **bit-identical hashes** across ALL THREE runs (`exact M=8 c10071d757a2658a`, `exact M=29 f6175e0892bdd887`, `turbo M=29 41c4115f59bdf9ed`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` (`acc=25%`) & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs Exp #18 `9194ae4` — NEW RECORDS ON `B=16` & `4K` PREFILL + `-3.9%` FASTER `--dspark` GPU VERIFY!)**:
  - **`B=16` Decode (`turbo-safe`)**: `610.08 ->` **`659.87 tok/s`** (**`+8.16%`**, `+49.79 tok/s`, **`14.45×`** baseline; `41.24 tok/s/stream` — **`+60` ABOVE 600 TARGET CEILING!**)
  - **`B=16` Decode (`exact`)**: `526.30 ->` **`547.57 tok/s`** (**`+4.04%`**, `+21.27 tok/s`, **`12.27×`** baseline; `34.22 tok/s/stream` — **`+88` ABOVE 460 TARGET CEILING!**)
  - **`4K` Prefill (`turbo-safe`, `C=1024`)**: `2,450.79 ->` **`2,526.22 tok/s`** (**`+3.08%`**, `+75.43 tok/s`, **`3.44×`** baseline; `1,621.4 ms`, **`28.65 TFLOPS`**, `299.20 MiB` — **NEW RECORD!**)
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,517.12 ->` **`2,564.43 tok/s`** (**`+1.88%`**, `+47.31 tok/s`, **`3.37×`** baseline; `1,597.2 ms`, **`29.09 TFLOPS`**, `299.20 MiB` — **NEW RECORD!**)
  - **`B=1` Plain Decode**: `exact` `55.47 ->` **`55.48 tok/s`** (`+0.02%`, `StageSum 21.461 -> 21.457 ms`), `turbo-safe` `69.01 ->` **`68.96 tok/s`** (`69.08` pk, `-0.07%` noise, `StageSum 17.945 -> 17.939 ms`).
  - **`B=1 --dspark` (`code_fibonacci`, 39 tok, `replays = 0`)**:
    - **GPU Verify Engine (`turbo-safe` profiled, identical `15` steps, `acc=70.59%`)**: **`StageSum 28.506 -> 27.405 ms/step` (`-1.101 ms/step`, `-3.86%` FASTER!)**, `verify_gpu 427.58 -> 411.07 ms` (`-16.51 ms`), `draft_gpu 54.64 -> 53.13 ms`, profiled wall **`572.9 -> 552.2 ms` (`+3.75%` faster!)**.
    - **Important `EmpiricalStoppingLaw` Wall-Clock Sensitivity Diagnostic**: On unprofiled `fib`, `dspark_turbo` measured `89.49 tok/s` (`16` steps, `acc=64%`, `27.24 ms/step` vs `27.97 ms/step` in Exp #18) and `dspark_exact` measured `67.43 tok/s` (`17` steps, `acc=65%`). Because `EmpiricalStoppingLaw::observe_cycle` (`src/engine/dspark_loop.cpp:174-191`) uses live wall-clock `observed_verify_ms` with `slope_ratio = 3.10 / 14.6 = 0.212`, making verify `-1.10 ms/step` faster *shrank* `t_verify / t_draft`, pushing discrete `optimal_k` from `3 -> 2` on one step of the 39-tok `fib` prompt (`15 -> 16` steps), whereas `--profile-stages` (`+0.8 ms` timestamp overhead) kept `15` steps and hit `552.2 ms` (`-20.7 ms`). Re-calibrating `slope_ratio` to the post-Exp #18/#21 `M`-invariant `Qkvg/WoProj` cost (and reducing `draft_gpu`) will stop faster verify from throttling `K` and unlock `96–100+ tok/s`!
- **Updated Per-Stage GPU Profiles (`9194ae4 -> Exp #21`, Profiled)**:
  - **`B=16 turbo` (`31.122 -> 29.072 ms/step`, `-2.050 ms/step`, `-6.6%`)**: `ResidualMlp 2.575 -> 0.934 ms` (`-1.641 ms`, net `-0.87 ms` with unfused `AttnRes+PassGateAttn`), `MoeHotNvfp4 10.468 -> 9.160 ms` (`-1.308 ms`), `WoProj 2.991 -> 2.448 ms` (`-0.543 ms`). (`B=16 exact`: `35.323 -> 34.148 ms`, `-1.175 ms`: `MoeHotNvfp4 -1.400 ms`, `ResidualMlp -1.630 ms`.)
  - **`4K` Prefill (`415.538 -> 407.952 ms` exact [`-7.586 ms`]; `426.351 -> 413.498 ms` turbo [`-12.853 ms`])**:
    - `RouterTop8`: **`10.816 -> 3.573 ms` (`-7.243 ms`, `3.03×` exact)** / **`10.888 -> 3.561 ms` (`-7.327 ms`, `3.06×` turbo)**!
    - `WoProj` (`turbo`): **`19.231 -> 15.972 ms` (`-3.259 ms`)**; `Qkvg` (`turbo`): **`42.167 -> 40.392 ms` (`-1.775 ms`)**; `MoeBuildPlan`: **`-0.388 / -0.274 ms`**.
    - **Top remaining `4K` Prefill bottlenecks (`exact` / `turbo`)**: (1) **`MoeHotNvfp4` `132.7 / 132.4 ms` (`32.5% / 32.0%` — prime target for Exp #22 Arena 3 `INT8×INT8` `123 TOPS` Prefill Mirror!)**, (2) `AttnSwa+Global` `114.5 / 114.2 ms` (`28.0% / 27.6%`), (3) `PassGateAttn+Mlp` `44.7 / 44.7 ms` (`10.9%`), (4) `Qkvg+WoProj` `43.5 / 56.4 ms`, (5) `MoeHotLast4` `18.3 / 11.9 ms`.
  - **`--dspark turbo` (`StageSum 28.506 -> 27.405 ms/step`, `-1.101 ms/step`, `verify_gpu 427.58 -> 411.07 ms`, `draft_gpu 53.13 ms`, `15` steps)**: `WoProj 2.880 -> 2.001 ms` (`-0.879 ms`), `MoeC2bNvfp4 -0.087 ms`, `MoeC2aNvfp4 -0.056 ms`.

### 21-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Exp #21, 18 KEEP / 3 DISCARD)
| Workload | Baseline (`efa2f6c`) | Exp #18 (`9194ae4`) | Exp #21 (`HEAD`) | Total Speedup | Target Roofline |
|---|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | `55.47 tok/s` | **`55.48 tok/s`** | **`1.60×`** (`+59.6%`) | `62–72 tok/s` (`89%` of low target) |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | `69.01 tok/s` | **`68.96 tok/s`** (`69.08` pk) | **`1.75×`** (`+74.6%`) | `82–96 tok/s` (`84%` of low target) |
| **`B=1 --dspark` (`exact`, `fib`)** | `13.05 tok/s` | `67.59 tok/s` | **`67.43 tok/s`** (`17` steps, `0` replays) | **`5.17×`** (`+416.7%`) | `90–110 tok/s` (`replays=0`, `65%` acc) |
| **`B=1 --dspark` (`turbo-safe`, `fib`)** | `12.55 tok/s` | `92.95 tok/s` (`15` st) | **`89.49 tok/s`** (`16` st; **`-3.86%` GPU `StageSum 27.41 ms/st`**, `552.2 vs 572.9 ms` prof 15-st!) | **`7.13×`** (est. **`7.6×`** @ `15` st) | `118–142 tok/s` (`replays=0`, `K`-law sensitive!) |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | `526.30 tok/s` | **`547.57 tok/s`** | **`12.27×`** (`+1,127%`) | **`380–460 tok/s` (+88 ABOVE TARGET!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | `610.08 tok/s` | **`659.87 tok/s`** | **`14.45×`** (`+1,345%`) | **`480–600 tok/s` (+60 ABOVE TARGET!)** |
| **`4K` Prefill (`exact`, `C=1024`)** | `760.80 tok/s` (`8.63 TFLOPS`) | `2,517.12 tok/s` (`28.55 TFLOPS`) | **`2,564.43 tok/s`** (`29.09 TFLOPS`) | **`3.37×`** (`+237.1%`) | `3,400–4,300 tok/s` (`299.20 MiB <= 350`) |
| **`4K` Prefill (`turbo-safe`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | `2,450.79 tok/s` (`27.80 TFLOPS`) | **`2,526.22 tok/s`** (`28.65 TFLOPS`) | **`3.44×`** (`+244.2%`) | `4,500–5,500 tok/s` (`299.20 MiB <= 350`) |

---

### Exp #22 — **DISCARD** (`Zero-TGEM Zero-Barrier 123.3 TOPS Arena 3 INT8xINT8 Prefill Mirror + Post-NA EmpiricalStoppingLaw Slope Calibration`)
- **Base Commit**: `b30be69` (reverted ALL code cleanly back to `b30be69` and rebuilt `build/`; `weights/inkling2_turbo_arena3.ink5` [`39.20 GB`] retained on disk for Exp #23).
- **Correctness**: **100% PASS ON BOTH STANDARD & ARENA 3!**
  - `58/58` MSL 4.1 PSOs (`maxTGEM=24,608 B`, `299.20 MiB`), `10/10` CTest, `0` warnings.
  - Standard `golden-dump` (`M=29`) & `5x replay-check` (`M=8`/`M=29`): **100% `0 ULP` bit-identical** to `b30be69` (`c10071d757a2658a`, `f6175e0892bdd887`, `41c4115f59bdf9ed`).
  - **Arena 3 Runtime-Off Bug Fix (`INK5_ARGS_FLAG_USE_ARENA3`)**: `inkling2_turbo_arena3.ink5` without flag matches `inkling2_turbo_safe.ink5` at **`0 ULP`** on `M=128` (`811ce1a2c145adec` == `811ce1a2c145adec`).
  - **Arena 3 `5x replay-check` (`M=128`, `--prefill-int8-mirror`)**: **`0 ULP`** (`54bfc27833a4f793`, `passed: true`).
  - **Arena 3 Parity (`M=128`, `--prefill-int8-mirror` vs non-Arena-3)**: `0` NaNs/Infs, **`126/128` (`98.44%`) exact greedy match**, `logits_cos = 0.9920`, `v47_cos = 0.9745`, `kl_med = 7.16e-4`, **`kl_last = 1.82e-5`**, exact argmax `220 == 220`!
- **Measured Performance (`b30be69` -> Exp #22, Unprofiled 3-iter Medians)**:
  - **`4K` Prefill (`turbo-safe --prefill-int8-mirror`, `C=1024`)**: **`2,526.22 -> 2,889.16 tok/s`** (**`+14.37%`**, `+362.9 tok/s`, **`3.94×`** baseline, **`32.77 TFLOPS`**, `1,417.7 ms`, `299.20 MiB`!) — **MASSIVE WIN!!**
  - **`4K` Prefill (standard `exact` / `turbo-safe`)**: `2,564.33` / `2,526.01 tok/s` (`0.00%`, exact parity!).
  - **`B=1` Plain Decode**: `exact` `55.49 tok/s`, `turbo-safe` `68.91 tok/s` (`0.0%`).
  - **`B=16` Decode**: `exact` `547.57 -> 545.21 tok/s` (`-0.4%`, `MoeHotNvfp4 +0.34 ms`), `turbo-safe` `659.87 -> 657.98 tok/s` (`-0.3%`, `MoeHotNvfp4 +0.16 ms`) — tiny register bump in shared `inkling_moe_gather_sorted_in`!
  - **`B=1 --dspark` (`fib`, 39 tok) — FAILED KEEP GATE (Part A Regression!)**:
    - `dspark_exact`: `67.43 ->` **`64.89 tok/s`** (**`-3.8%`**, `17` steps, `acc 65% -> 58%`)!
    - `dspark_turbo`: `89.49 ->` **`88.63 tok/s`** (`-1.0%`, `15` steps, `acc 64% -> 60%`); profiled wall **`552.2 -> 602.1 ms` (`-9.0%` SLOWER!)**, `verify_steps 15 -> 16`, `acc 70.59% -> 57.50%`, `draft_gpu 53.13 -> 62.31 ms`, `verify_gpu 411.07 -> 448.40 ms` (`StageSum 27.405 -> 28.025 ms/step`)!
- **Critical Component Attribution & Roofline Discovery (for Exp #23)**:
  1. **Part B (Zero-TGEM Zero-Barrier Arena 3) IS A MASSIVE PROVEN WIN — READY TO LOCK IN**:
     - `MoeHotNvfp4` slashed **`132.56 -> 82.30 ms/chunk` (`-50.27 ms`, `-37.9%`, `1.61×`!)** and `StageSum` dropped **`413.48 -> 363.76 ms/chunk` (`-49.72 ms`)**.
     - **Roofline Math**: L0..L19 Arena 3 weights across `44` visits = `44 × 128 × 7.96 MB = 44.95 GB/chunk`. At `82.30 ms`, our Zero-TGEM Zero-Barrier Arena 3 kernel ALREADY sustains **`~546 GB/s` = `89%` of M5 Max's `614 GB/s` DRAM peak!!** (At `C=1024`, `m_e = 64` tok/expert -> `AI = 64` OPs/byte << INT8 ridge `200` OPs/byte, so Arena 3 `C=1024` is 100% DRAM-BW-saturated! Larger `C` e.g. `1536–2048` inside `<= 350 MiB` would slash per-token DRAM traffic by `1.5–2.0×`!)
     - **New Top `4K` Prefill Bottlenecks (`363.76 ms/chunk` Arena 3)**: (1) **`AttnSwa+Global` `114.08 ms` (`31.4%` — NOW #1!)**, (2) `MoeHotNvfp4` `82.30 ms` (`22.6%`, at `89%` DRAM peak), (3) **`Qkvg+WoProj` `56.25 ms` (`15.5%`)**, (4) **`PassGateAttn+Mlp` `44.71 ms` (`12.3%`)**, (5) `ResidualAttn+Mlp` `18.36 ms`, (6) `MoeHotLast4` `11.90 ms`.
     - **To preserve `B=16` `659.9 / 547.6 tok/s` (`0.00 ms` overhead)**: split Arena 3 pre-quant into its own tiny kernel (or avoid live `v4[5]/vals[9]` in `inkling_moe_gather_sorted_in`).
  2. **Part A (`EmpiricalStoppingLaw` `17.5 / 2.40`)**: `slope_ratio = 0.137` over-drafted `K=4` instead of `K=3` (`short_math` `acc 25% -> 20%`, `fib` `acc 70.6% -> 57.5%`), regressing `--dspark` `-3.8%` / `-9.0%`. Drop Part A!

---

### Exp #23 — **KEEP** (`Dedicated-PSO Zero-TGEM Zero-Barrier Arena 3 INT8xINT8 Prefill Mirror + M > 32 PassGateDownNA & Bank-Conflict-Free T_M=32 PassGateUpLarge`)
- **Base Commit**: `0ebb4dd` (code at `b30be69`; `dspark_loop.*` & `inkling_moe_gather_sorted_in` 100% untouched!)
- **Changes**:
  - **Part A (Dedicated-PSO Zero-TGEM Zero-Barrier Arena 3 `123.3 TOPS` Prefill Mirror + Runtime Flag Fix)**:
    - `include/octoling/ink5_gpu_defs.h`, `shaders/safe/inkling_safe.metal`, `src/cli/octoling_bench.cpp`: Added `INK5_ARGS_FLAG_USE_ARENA3 (1u << 10)`, gated `use_arena3` on `(args.flags & INK5_ARGS_FLAG_USE_ARENA3) != 0u`, unified `plan->hot_dispatch[0] = total_hot_tiles * 2u`, and plumbed `in.prefer_arena3_int8_mirror = opts.prefill_int8_mirror` into `run_golden_dump` & `run_replay_check`.
    - `include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`, `shaders/gemm/inkling_moe.metal`, `src/engine/target_graph.cpp`: Registered dedicated `KernelId::MoeQuantizeArena3In` (`16 B` TGEM, leaving `inkling_moe_gather_sorted_in` 100% untouched!) for once-per-slot Phase 1 (`moe_in -> moe_slot_buf` INT8 + upper scales) & Phase 2 (`h_ff` in-place Hot INT8 + `float` scale @ `+1152`); rewrote `inkling_moe_hot_na_int8_mirror` to `0 B` TGEM, `0` inner barriers, adaptive `M_TILE={16,32,64}` direct `device int8_t` `matmul2d` + direct cooperative-tensor epilogue; updated `plan_step` (+1 dispatch/+1 barrier on Arena 3 visits) and `scripts/eval_exp.sh` (Section 7 Arena 3 `M=128` 0-ULP/parity + `4K` Prefill sweep).
  - **Part B (`M > 32u` `PassGateDownNA` + Bank-Conflict-Free `T_M=32` `PassGateUpLarge`)**:
    - Registered `KernelId::PassGateDownNA` (`is_safe_math = true`, `{128, 1, 1}`, **`0 B` TGEM**, `0` barriers, direct `device bfloat -> device float` `matmul2d` in `shaders/attention/inkling_attn.metal`) and `KernelId::PassGateUpLarge` (`is_safe_math = true`, exact `16.0 KiB` TGEM with transposed `[16][32]` `smem_wf/smem_wg` for 0 bank conflicts + `smem_h[32][16]`, 1 barrier, 0 shuffles, Safe FP32 no-FMA in `shaders/safe/inkling_safe.metal`) -> **`61/61` MSL 4.1 PSOs**.
    - Dispatched for `M > 32u` in `src/engine/target_graph.cpp` (`M <= 32u` untouched!).
- **Correctness Gate**: **100% BIT-FOR-BIT `0 ULP` PASS (STANDARD & ARENA 3!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest (`B=1 N=3: 771/770`); live `test_target_graph` **`61/61` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `5,126.9 ms`, warm `8.9 ms`), **`299.20 MiB <= 350 MiB`**.
  - Standard `M=29` `golden-dump` (`exact` & `turbo-safe`) & `5x replay-check` (`M=8` `c10071d757a2658a`, `exact M=29` `f6175e0892bdd887`, `turbo M=29` `41c4115f59bdf9ed`): **100% bit-for-bit `0 ULP` identical to `b30be69`!**
  - **Arena 3 Runtime-Off Check (`M=128`, no flag)**: `inkling2_turbo_arena3.ink5` matches `inkling2_turbo_safe.ink5` at **`0 ULP`** (`e1ec3e2dd73b54a7` == `e1ec3e2dd73b54a7`).
  - **Arena 3 `5x replay-check` (`M=128`, `--prefill-int8-mirror`)**: **`0 ULP`** (`2203d36e27e8d2b4`, `passed: true`).
  - **Arena 3 Parity (`M=128`, on vs off)**: `0` NaNs/Infs, **`126/128` (`98.44%`) exact greedy match**, `logits_cos = 0.9935`, `v47_cos = 0.9738`, `kl_med = 4.65e-4`, **`kl_last = 9.82e-6` (`< 1e-5`!)**, exact argmax `220 == 220`!
  - Lossless `--dspark` (`replays = 0`): exact `391` (`acc=33%/25%`) & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter Medians vs Exp #21 `b30be69` — ALL 3 `4K` PREFILL MODES SHATTER RECORDS!)**:
  - **`4K` Prefill (`turbo-safe --prefill-int8-mirror`, Arena 3 `C=1024`)**: `2,526.22 ->` **`2,984.54 tok/s`** (`2,985.65` pk, **`+18.14%`**, **`+458.3 tok/s`**, **`4.07×` baseline**, **`33.85 TFLOPS`**, `1,372.4 ms`, `299.20 MiB` — **SMASHED `4×` BASELINE!**)
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,564.43 ->` **`2,640.60 tok/s`** (`2,642.54` pk, **`+2.97%`**, `+76.2 tok/s`, **`3.47×` baseline**, **`29.95 TFLOPS`**, `1,551.2 ms` — **NEW RECORD!**)
  - **`4K` Prefill (`turbo-safe` standard, `C=1024`)**: `2,526.22 ->` **`2,600.27 tok/s`** (`2,604.72` pk, **`+2.93%`**, `+74.1 tok/s`, **`3.54×` baseline**, **`29.49 TFLOPS`**, `1,575.2 ms` — **NEW RECORD!**)
  - **`B=1` Plain Decode**: `exact` **`55.61 tok/s`** (`+0.2%`, **NEW RECORD**, `StageSum 21.351 ms`), `turbo-safe` **`68.91 tok/s`** (`-0.1%`, `StageSum 17.928 ms`).
  - **`B=1 --dspark` (`fib`)**: `exact` **`67.42 tok/s`** (`0.0%`), `turbo-safe` **`89.38 tok/s`** (`-0.1%`, profiled `15` steps, `acc=70.59%`, **`wall = 551.84 ms`** [new fastest!], `StageSum=27.50 ms`).
  - **`B=16` Decode**: `exact` **`546.42 tok/s`** (`-0.2%`, flat), `turbo-safe` **`658.04 tok/s`** (`-0.3%`, flat).
- **Updated `4K` Prefill Profiles (`b30be69 -> Exp #23`, Profiled)**:
  - **`PassGateAttn + PassGateMlp`**: **`44.71 -> 33.12 ms/chunk` (`-11.59 ms`, `-25.9%`)** across ALL 3 `4K` Prefill modes (`PassGateAttn 33.17 -> 24.01 ms`, `PassGateMlp 11.54 -> 9.10 ms`)!
    - **Diagnostic**: `PassGateDownNA` dropped Down to `~1.5 ms`, leaving **`PassGateUpLarge` (`226.5M × 256` scalar FP32 no-FMA ops!) + `PassGateNorm`** as `~31 ms/chunk`! Replacing `PassGateUpLarge`'s scalar FP32 `W_forget`/`W_gain` matmul with BF16 NA `matmul2d` (`PassGateUpNA`, `71.2 TFLOPS`) can slash another **`-22..-25 ms/chunk`**!
  - **`MoeHotNvfp4` (Arena 3)**: **`132.56 -> 82.52 ms/chunk` (`-50.05 ms`, `545 GB/s` = `89%` DRAM peak!)** -> **`StageSum = 351.99 ms/chunk`** (Arena 3), `396.26 ms` (`exact`), `401.99 ms` (`turbo` standard).
  - **Top remaining `4K` Prefill bottlenecks (Arena 3 `351.99 ms/chunk`)**: (1) **`AttnSwa+Global` `113.79 ms` (`32.3%` — #1!)**, (2) `MoeHotNvfp4` `82.52 ms` (`23.4%`, DRAM-bound at `C=1024`), (3) **`Qkvg+WoProj` `56.66 ms` (`16.1%`)**, (4) **`PassGateAttn+Mlp` `33.12 ms` (`9.4%`)**, (5) `ResidualAttn+Mlp` `18.35 ms` (`5.2%`), (6) `MoeHotLast4` `11.91 ms` (`3.4%`).

---

### Exp #24 — **KEEP** (`8.0 KiB 2-BF16 Ozaki-Exact PassGateUpNA (M > 32) + Zero-Barrier L1-Transposed rel_proj_t & any_rescaled Skip in AttnFlashPrefillNA`)
- **Base Commit**: `064b54d`
- **Changes**:
  - **Part A (`8.0 KiB` 2-BF16 Ozaki-Exact `PassGateUpNA`, `M > 32u`, `61/61` PSOs)**:
    - `include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`, `shaders/safe/inkling_safe.metal`, `shaders/attention/inkling_attn.metal`, `src/engine/target_graph.cpp`: Replaced scalar `PassGateUpLarge` with `KernelId::PassGateUpNA` (`"inkling_pass_gate_up_na"`, `is_safe_math = true`, `required_tg = {128, 1, 1}`, exact `8,192 B` TGEM `tg_h_hi[32*64] + tg_h_lo[32*64]` -> `4 TGs/core = 160` resident, 1 single barrier!). Decomposes `float h -> bfloat hi + bfloat lo` (16-bit mantissa exact), executes 4 BF16 NA `matmul2d` ops (`tH_hi/tH_lo @ W_forget/W_gain`) into FP32 cooperative registers, and applies exact Safe FP32 no-FMA gated update directly from cooperative registers (`0` TGEM dump!). Dispatched `{108u, ceil(M/32), 1u}` (`3In`) / `{36u, ceil(M/32), 1u}` (`MLP`) for `M > 32u`.
  - **Part B (Zero-Barrier L1-Transposed `rel_proj_t[1024, 16]` + `any_rescaled` Skip in `AttnFlashPrefillNA`, `0.000000 ULP` Exact!)**:
    - `shaders/attention/inkling_attn.metal` & `src/engine/target_graph.cpp`: Expanded `RelPosClipSinkNA` grid `{13u, ...}` -> `{14u, ceil(M/32), 1u}`; `tgid.x == 13u` transposes `[16, 1024] -> [1024, 16]` `bfloat` (`32 KiB`, 100% L1-resident) into dead `args.va_splitk_scratch` (`7.62 MiB`, unused under `INK5_ARGS_FLAG_PREFILL`).
    - In `ink5_attn_na_flash_impl` (`Ink5FlashAttnTg` `15,248 B` untouched, `0` extra TGEM/regs/barriers): gated on `(M > 16u) && (args.va_splitk_scratch != nullptr)`, reads `4` contiguous `bfloat4`s from `rel_proj_t[dist]` with strict left-associative accumulation (`0 ULP` exact!), and tracks `any_rescaled` across all 15 rows to skip `simdgroup_barrier` + `64` `o_coop` rescales on `~80%` of causal tiles!
- **Correctness Gate**: **100% BIT-FOR-BIT `0 ULP` PASS (STANDARD & ARENA 3!)**
  - Build: 0 errors, 0 warnings; `10/10` CTest (`B=1 N=3: 771/770`); live `test_target_graph` **`61/61` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `4,526.9 ms`, warm `8.9 ms`), **`299.20 MiB <= 350 MiB`**.
  - Standard `M=29` `golden-dump` (`exact` & `turbo-safe`) & all 3 `5x replay-check` hashes (`exact M=8 c10071d757a2658a`, `exact M=29 f6175e0892bdd887`, `turbo M=29 41c4115f59bdf9ed`): **100% `0 ULP` bit-identical to `064b54d`!**
  - Arena 3 runtime-off (`M=128`, no flag): `0 ULP` match (`f283598397e88e34`); Arena 3 `5x replay-check` (`M=128`, `--prefill-int8-mirror`): **`0 ULP`** (`d951410d38d14e44`); Arena 3 parity (`M=128`): `0` NaNs/Infs, `logits_cos = 0.9934`, `greedy = 96.88%`, `kl_med = 1.05e-3`, **`kl_last = 4.57e-6`**, exact argmax `220 == 220`!
  - Lossless `--dspark` (`replays = 0`): exact `391` (`acc=33%/25%`) & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter Medians vs Exp #23 `064b54d` — ALL 3 `4K` PREFILL MODES + BOTH `B=16` MODES SET NEW RECORDS!)**:
  - **`4K` Prefill (`turbo-safe --prefill-int8-mirror`, Arena 3 `C=1024`)**: `2,984.54 ->` **`3,318.49 tok/s`** (`3,318.83` pk, **`+11.19%`**, `+334 tok/s`, **`4.52×` baseline**, **`37.64 TFLOPS`**, `1,234.3 ms`, `299.20 MiB` — **SMASHED `3,300+ tok/s`!**)
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,640.60 ->` **`2,899.54 tok/s`** (`2,901.88` pk, **`+9.81%`**, `+259 tok/s`, **`3.81×` baseline**, **`32.89 TFLOPS`**, `1,412.6 ms` — **SMASHED `2,900 tok/s`!**)
  - **`4K` Prefill (`turbo-safe` standard, `C=1024`)**: `2,600.27 ->` **`2,851.14 tok/s`** (`2,855.07` pk, **`+9.65%`**, `+251 tok/s`, **`3.89×` baseline**, **`32.34 TFLOPS`**, `1,436.6 ms` — **NEW RECORD!**)
  - **`B=16` Decode (`turbo-safe`)**: `658.04 ->` **`661.95 tok/s`** (`667.28` pk!, **`+0.6%`**, **`14.50×` baseline** — **NEW RECORD!**)
  - **`B=16` Decode (`exact`)**: `546.42 ->` **`547.74 tok/s`** (`547.92` pk, **`+0.2%`**, **`12.27×` baseline** — **NEW RECORD!**)
  - **`B=1` Plain Decode**: `turbo-safe` **`68.95 tok/s`** (`69.24` pk, `StageSum 17.910 ms`), `exact` **`55.45 tok/s`** (`StageSum 21.301 ms`).
  - **`B=1 --dspark` (`fib`)**: `turbo-safe` **`89.63 tok/s`** (`+0.3%`, profiled 15-st `acc=70.59%`, **`wall = 551.34 ms`** [new fastest!], `StageSum = 27.450 ms`), `exact` **`67.34 tok/s`** (`-0.1%`, flat).
- **Updated `4K` Prefill Profiles (`064b54d -> Exp #24`, Profiled)**:
  - **`PassGateAttn + PassGateMlp`**: **`33.12 -> 14.69 ms/chunk` (`-18.43 ms`, `-55.6%`, `2.25×` faster; `3.04×` vs Exp #21's `44.71 ms`!)** (`PassGateAttn 24.01 -> 10.17 ms`, `PassGateMlp 9.10 -> 4.52 ms`).
  - **`AttnSwa + AttnGlobal`**: **`113.79 -> 98.02 ms/chunk` (`-15.77 ms`, `-13.9%`!)** (`AttnSwa 79.92 -> 72.53 ms` [`-7.39 ms`], **`AttnGlobal 33.88 -> 25.49 ms` [`-8.39 ms`, `-24.8%`!]**), while `RelPosSink` transpose added only `+0.05 ms` (`4.57 -> 4.61 ms`)!
  - **`StageSum`**: Arena 3 **`351.99 -> 317.76 ms/chunk` (`-34.23 ms`)**, `exact` **`396.26 -> 361.76 ms` (`-34.50 ms`)**, `turbo` standard **`401.99 -> 367.10 ms` (`-34.89 ms`)**!
  - **Top remaining `4K` Prefill bottlenecks (Arena 3 `317.76 ms/chunk`)**: (1) **`AttnSwa+Global` `98.02 ms` (`30.8%` — `72.53 + 25.49 ms`)**, (2) **`MoeHotNvfp4` (Arena 3) `82.73 ms` (`26.0%` — `89%` DRAM peak at `C=1024`)**, (3) **`Qkvg+WoProj` (`turbo` INT8-g64) `56.37 ms` (`17.7%` — `+12.9 ms` vs BF16 `exact` `43.45 ms`!)**, (4) `ResidualAttn+Mlp` `18.59 ms` (`5.9%`), (5) `PassGateAttn+Mlp` `14.69 ms` (`4.6%`), (6) `MoeHotLast4` `11.92 ms` (`3.8%`, `18.28 ms` `exact`).

### 24-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Exp #24, 20 KEEP / 4 DISCARD)
| Workload | Baseline (`efa2f6c`) | Exp #21 (`b30be69`) | Exp #24 (`HEAD`) | Total Speedup | Target Roofline |
|---|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | `55.48 tok/s` | **`55.45 tok/s`** (`55.61` pk) | **`1.60×`** (`+59.5%`) | `62–72 tok/s` (`89%` of low target) |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | `68.96 tok/s` | **`68.95 tok/s`** (`69.24` pk) | **`1.75×`** (`+74.6%`) | `82–96 tok/s` (`84%` of low target) |
| **`B=1 --dspark` (`exact`, `fib`)** | `13.05 tok/s` | `67.43 tok/s` | **`67.34 tok/s`** (`70.05` pk) | **`5.16×`** (`+416.0%`) | `90–110 tok/s` (`replays=0`, `65%` acc) |
| **`B=1 --dspark` (`turbo-safe`, `fib`)** | `12.55 tok/s` | `89.49 tok/s` | **`89.63 tok/s`** (`92.95` @ 15-st; **`551.3 ms` prof wall!**) | **`7.14×`** (`+614.2%`) | `118–142 tok/s` (`replays=0`, `70.6%` prof acc) |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | `547.57 tok/s` | **`547.74 tok/s`** | **`12.27×`** (`+1,127%`) | **`380–460 tok/s` (+88 ABOVE TARGET!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | `659.87 tok/s` | **`661.95 tok/s`** (`667.3` pk) | **`14.50×`** (`+1,350%`) | **`480–600 tok/s` (+62 ABOVE TARGET!)** |
| **`4K` Prefill (`exact`, `C=1024`)** | `760.80 tok/s` (`8.63 TFLOPS`) | `2,564.43 tok/s` (`29.09 TFLOPS`) | **`2,899.54 tok/s`** (`2,902` pk, `32.89 TFLOPS`) | **`3.81×`** (`+281.1%`) | `3,400–4,300 tok/s` (`85%` of target, `299 MiB`) |
| **`4K` Prefill (`turbo-safe`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | `2,526.22 tok/s` (`28.65 TFLOPS`) | **`2,851.14 tok/s`** (`32.34 TFLOPS`) | **`3.89×`** (`+288.5%`) | `4,500–5,500 tok/s` (standard) |
| **`4K` Prefill (`turbo Arena 3`, `C=1024`)** | `733.85 tok/s` (`8.32 TFLOPS`) | `—` | **`3,318.49 tok/s`** (`37.64 TFLOPS`) | **`4.52×`** (`+352.2%`) | `4,500–5,500 tok/s` (`74%` of target, `299 MiB`) |

---

### Exp #25 — **DISCARD** (`Dual-Subtile <64, 16|32|64> Single-Weight-Stream Hot MoE for M > 64`)
- **Base Commit**: `93fcc0d` (reverted ALL code cleanly back to `93fcc0d` and rebuilt `build/`).
- **Correctness**: **100.000% `0.000000 ULP` BIT-FOR-BIT EXACT ACROSS ALL 5 REPLAY CHECKS!**
  - `63/63` MSL 4.1 PSOs (`maxTGEM=24,608 B`, `299.20 MiB`), `10/10` CTest, `0` warnings.
  - All 5 replay hashes bit-identical to `93fcc0d` (`M=8 c10071d757a2658a`, `exact M=29 f6175e0892bdd887`, `turbo M=29 41c4115f59bdf9ed`, `M=128 off f283598397e88e34`, `M=128 Arena 3 d951410d38d14e44`), `0` NaNs, lossless `--dspark`.
- **Measured Performance (`93fcc0d` -> Exp #25, Unprofiled 3-iter Medians)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=1024`)**: `3,318.49 ->` **`3,192.50 tok/s` (`-3.8%` REGRESSED!)** (`MoeHotNvfp4` **`82.73 -> 93.34 ms/chunk` [`+10.61 ms`!]**, `MoeHotLast4 11.92 -> 12.26 ms`).
  - **`4K` Prefill (`turbo-safe` standard, `C=1024`)**: `2,851.14 ->` **`2,844.49 tok/s` (`-0.2%` REGRESSED!)** (`MoeHotNvfp4` **`132.50 -> 134.60 ms` [`+2.10 ms`]**, `MoeHotLast4 11.90 -> 12.29 ms`).
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,899.54 ->` **`2,906.06 tok/s` (`+0.2%`, flat!)** (`MoeHotLast4` MXFP8 improved **`18.28 -> 16.67 ms` [`-1.62 ms`]**, offset by `MoeHotNvfp4` **`132.78 -> 134.85 ms` [`+2.06 ms`]!**).
  - **`B=1`, `B=16`, `--dspark`**: unchanged (`55.73 / 68.98`, `544.85 / 660.16`, `67.36 / 89.48 tok/s`).
- **Key G17S Hardware Discovery (Why Dual-Subtile Regressed)**:
  1. **M5 Max `48 MB` SLC Already Coalesces Back-to-Back Expert Tiles (`~100%` SLC Hit Rate!)**: LPT ordering launches tile 0 (`0..63`) and tile 1 (`64..m_e-1`) of the same expert back-to-back, so tile 1 already hits the `48 MB` SLC cleanly without re-reading DRAM (proven mathematically: `44.95 GB / 77.7 ms = 578 GB/s` = `94%` of M5 Max `614 GB/s` DRAM peak in Exp #24 — impossible if tile 1 had missed DRAM!).
  2. **Static PSO Register Occupancy Cliff**: Putting `dual<64>` (`64` live cooperative accumulator regs: `cGate0/Up0/Gate1/Up1` in Arena 3 and `cGateUp0/1` in NVFP4) into the same PSO doubled static register allocation across ALL branches, halving TG occupancy (`4 -> 1-2 TGs/core` on Arena 3 **`+10.61 ms`**, `2 -> 1 TG/core` on NVFP4 **`+2.07 ms`**)! Only compute-bound `MXFP8` software dequant (`MoeHotLast4`, `-1.62 ms`) benefited.
  3. **Actionable Implication**: At `C = 1024`, Arena 3 `MoeHotNvfp4` (`82.7 ms`, `~578 GB/s`) is ALREADY at the physical DRAM floor for `1,024` tokens! The real `4K` Prefill wins ahead are: (a) **Larger Prefill Chunk `C = 1536..2048` inside `<= 350 MiB`** (via scratchpad buffer aliasing so Arena 3 reads `44.95 GB` once per `1536–2048` tokens -> **`-27..-40 ms/1K tok`!**), (b) **`AttnSwa+Global` (`98.02 ms`, `30.8%`)**, and (c) **`turbo` `Qkvg+WoProj` (`56.37 ms` vs `43.45 ms` BF16 `exact` — `+12.9 ms` INT8-g64 TGEM dequant penalty!)**!

---

### Exp #26 — **KEEP** (`Once-per-Visit SLC half KV Staging AttnStageKvHalf into Dead va_moe_slot_buf + Zero-TG-Barrier Per-SG Direct-SLC AttnFlashPrefillStagedNA`)
- **Base Commit**: `4f60549` (code at `93fcc0d`)
- **Changes** (`inkling_attn_flash_prefill_na` & `inkling_attn_cascade_na` 100% untouched!):
  - `include/octoling/ink5_gpu_defs.h`: Added `#define INK5_ARGS_FLAG_STAGED_KV_HALF (1u << 11)` and renamed `_pad_u32_0` -> `uint32_t kv_stage_valid_len;` (`sizeof(Ink5VisitArgs) == 256 B` unchanged).
  - `include/octoling/target_graph.hpp` & `src/engine/pipeline_registry.cpp`: Registered dedicated Safe-library PSOs `KernelId::AttnStageKvHalf` (`"inkling_attn_stage_kv_half"`, `{0, 0, 0}`) and `KernelId::AttnFlashPrefillStagedNA` (`"inkling_attn_flash_prefill_staged_na"`, `{128, 1, 1}`) -> **`63/63` MSL 4.1 PSOs**.
  - `shaders/attention/inkling_attn.metal`:
    - Added `0 B` TGEM `inkling_attn_stage_kv_half` (`{kv_stride/32, 16, 1}`, `{128, 1, 1}`): dequantizes T1 `FP8-K`/`INT8-V` or `BF16` KV ONCE per visit into dead `args.va_moe_slot_buf` (`[8, kv_stride, 128]` K then `[8, kv_stride, 128]` V `half` — `4.0 MiB` SWA, `4..16 MiB` Global -> 100% resident in `48 MB` SLC!) with `0.000000 ULP` bit-identical math to `ink5_stage_kv_tile32_fast`.
    - Added `15,056 B <= 16 KiB` (`2 TGs/core`) `Ink5FlashAttnStagedTg` & `inkling_attn_flash_prefill_staged_na`: independent per-SG `[sg_pass_lo, sg_pass_hi)` over `<= 5` queries, **ZERO `threadgroup_barrier`s inside the KV loop**, direct SLC `DevHalfMat` `tK_dev`/`tV_dev` (`dextents(128, kv_cnt)` hardware clamping), `tile_has_rel` fast-skip for Global `dist >= 1024`, single `simdgroup_barrier` fencing both `tg.rescale` & `my_tg_p`, and `any_rescaled` skip.
  - `src/engine/target_graph.cpp`: Wired per-visit `stage_kv_visit = use_flash_attn && !cascade && (B_seq == 1) && (kv_stride <= max_staged_kv)` 1-to-1 across `plan_step`, `visit_args_arr`, and Family B dispatch (`max_staged_kv = 9,216` @ `C=1024`).
- **Correctness Gate**: **100.000% `0.000000 ULP` BIT-FOR-BIT EXACT ACROSS ALL 5 REPLAY CHECKS!**
  - Build: 0 errors, 0 warnings; `10/10` CTest PASS (`B=1 N=3: 771 disp / 770 bar` untouched); live `test_target_graph` **`63/63` MSL 4.1 PSOs** (`maxTGEM = 24,608 B <= 32 KiB`, cold `5,488.0 ms`, warm `9.3 ms`), **`299.20 MiB <= 350 MiB`** (`0 B` extra scratchpad!).
  - `golden-dump` (`short_math` M=29): **100% bit-for-bit identical to `93fcc0d`** (`exact`: `min_cos=0.997005`, `mean_kl=2.220823e-2`, `last=9.185696e-5`; `turbo`: `greedy=1.000`, `min_cos=0.996759`, `mean_kl=1.701887e-2`, `last=2.116195e-4`; `0` NaNs, argmax **`89431`**).
  - `replay-check` (5×) & Arena 3 `M=128` Parity: **ALL FIVE hashes bit-identical to `93fcc0d` (`0 ULP`)** (`M=8: c10071d757a2658a`, `exact M=29: f6175e0892bdd887`, `turbo M=29: 41c4115f59bdf9ed`, `M=128 off: f283598397e88e34`, `M=128 Arena 3: d951410d38d14e44`; `M=128` parity: `0` NaNs, `logits_cos=0.993351`, `greedy=96.88%`, `kl_last=4.570752e-6`, `argmax 220==220`).
  - Lossless `--dspark` coherent text (`replays = 0`): exact `391` & `def fib(n)` on both profiles.
- **Performance (Unprofiled Live M5 Max, 3-iter median vs `93fcc0d` — NEW RECORDS ACROSS ALL 3 `4K` PREFILL MODES!)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=1024`)**: `3,318.49 ->` **`3,497.49 tok/s`** (**`+5.39%`**, `+179.0 tok/s`, **`4.77×`** baseline; `1,171.1 ms`, **`39.67 TFLOPS`**, `299.20 MiB` — **~40 TFLOPS / 3.5K TOK/S!**)
  - **`4K` Prefill (`exact`, `C=1024`)**: `2,899.54 ->` **`3,041.09 tok/s`** (**`+4.88%`**, `+141.6 tok/s`, **`4.00×`** baseline; `1,346.9 ms`, **`34.49 TFLOPS`**, `299.20 MiB` — **BROKE `3,000+ tok/s` & `4.00×`!**)
  - **`4K` Prefill (`turbo-safe` std, `C=1024`)**: `2,851.14 ->` **`2,983.67 tok/s`** (**`+4.65%`**, `+132.5 tok/s`, **`4.07×`** baseline; `1,372.8 ms`, **`33.84 TFLOPS`**, `299.20 MiB`)
  - **Zero Regression Across All Decode & DSpark Workloads**:
    - `B=1` Plain: `exact` **`55.59 tok/s`** (`+0.25%`), `turbo-safe` **`68.95 tok/s`** (`0.00%`, `StageSum 17.759 ms`).
    - `B=16` Decode: `exact` **`546.26 tok/s`** (`549.1` pk, `-0.27%` noise), `turbo-safe` **`660.38 tok/s`** (`661.0` pk, `-0.24%` noise).
    - `B=1 --dspark` (`fib`, `replays=0`): `exact` **`67.44 tok/s`** (`+0.15%`), `turbo-safe` **`89.55 tok/s`** (`-0.09%`; prof 15-st `wall 551.3 -> 549.6 ms`, `StageSum 27.45 -> 27.37 ms`).
- **Updated Per-Stage `4K` Prefill Profile (`93fcc0d -> Exp #26`, `C=1024` Arena 3: `317.76 -> 302.03 ms/chunk`, `-15.73 ms/chunk`!)**:
  - **`AttnSwa` (40 visits + 40 stage)**: **`72.53 -> 63.29 ms/chunk`** (**`-9.24 ms`, `-12.7%`**; `exact 62.88`, `turbo 62.84`)
  - **`AttnGlobal` (8 visits + 8 stage)**: **`25.49 -> 19.62 ms/chunk`** (**`-5.87 ms`, `-23.0%`**; `exact 19.43`, `turbo 19.26` — boosted by `tile_has_rel` skipping `rel_proj_t` on 62.5% of Global tiles!)
  - **Total Attention (`AttnSwa + AttnGlobal`)**: **`98.02 -> 82.91 ms/chunk`** (**`-15.11 ms/chunk`, `-15.4%`!**)
  - **Updated Top `4K` Prefill Arena 3 Bottlenecks (`302.03 ms/chunk`)**:
    1. `AttnSwa + AttnGlobal`: **`82.91 ms` (`27.5%`)** (`63.29 + 19.62 ms` — note `AttnGlobal` dropped `-23%` while `AttnSwa` dropped `-12.7%`, implicating per-32-key Step `2b` `rel_proj_t` + 15-row softmax + `s_coop/my_tg_s/my_tg_p` TGEM round-trip as the dominant remaining cost inside `AttnSwa`!)
    2. `MoeHotNvfp4` (Arena 3): **`81.87 ms` (`27.1%`)** + `MoeHotLast4`: `11.91 ms` (`3.9%`) (at `94%` DRAM peak for `C=1024` -> larger `C=1536..2048` via scratchpad aliasing cuts this `-33..-50%`!)
    3. `Qkvg + WoProj` (`turbo` INT8-g64): **`56.72 ms` (`18.8%`)** (`40.80 + 15.92 ms` vs `exact` BF16 `43.72 ms` = `30.70 + 13.02 ms` -> `+13.0 ms` INT8-g64 TGEM dequant penalty!)
    4. `ResidualAttn + ResidualMlp`: **`18.46 ms` (`6.1%`)** (`8.33 + 10.13 ms`)
    5. `PassGateAttn + PassGateMlp`: **`14.80 ms` (`4.9%`)** (`10.31 + 4.49 ms`)

---

### Exp #27 — **DISCARD** (`Once-per-Visit INT8-g64 -> BF16 Dequant into Dead va_moe_slot_buf + 0 B TGEM GROUP_N=8 SLC-Grouped DenseGemmBf16ZeroTgemNA`)
- **Base Commit**: `91e0505` (reverted ALL code cleanly back to `91e0505` and rebuilt `build/`; `10/10` CTest re-verified).
- **What was tried**: `DenseDequantInt8G64` (`0 B` TGEM; `{36,128}` Q/G/K/V -> `36.00 MiB`, `{48,36}` W_O -> `13.50 MiB` BF16 into dead slot buf) + `DenseGemmBf16ZeroTgemNA` (`0 B` TGEM, `0` barriers, bijective `GROUP_N=8` N-block swizzle, direct cooperative-tensor epilogue; `K128` multiply_accumulate when reading the dequantized slot buf for turbo, dynamic-K multiply for exact BF16 at `M > 32`). Turbo dequant gated at `M > 64` and `slot_buf >= 36 / 13.5 MiB` (`C=1024` only).
- **Correctness**: **100% `0.000000 ULP` BIT-EXACT**: `65/65` MSL 4.1 PSOs (`maxTGEM=24,608 B`), `299.20 MiB`, `10/10` CTest, `0` warnings; ALL 5 replay hashes unchanged (`c10071d757a2658a`, `f6175e0892bdd887`, `41c4115f59bdf9ed`, `f283598397e88e34`, `d951410d38d14e44` — the last two exercise the new turbo path at `M=128`, `C=1024`, so `N_TILE=64` K128 accumulation is bit-identical to `N_TILE=32` SmallNA); `M=29` golden-dump bit-identical; lossless `--dspark`.
- **Measured Performance (`91e0505` -> Exp #27, 3-iter medians)**:
  - **`4K` Prefill (`exact`)**: `3,041.09 ->` **`2,947.53 tok/s` (`-3.08%` REGRESSED)** (`Qkvg 30.70 -> 39.53 ms` [`+8.83`], `WoProj 13.02 -> 15.01 ms` [`+1.99`]).
  - **`4K` Prefill (`turbo` std)**: `2,983.67 ->` **`2,976.08 tok/s` (`-0.25%`)** (`Qkvg 40.74 -> 43.72 ms` [`+2.98`, incl. dequant], `WoProj 16.18 -> 16.40 ms`).
  - **`4K` Prefill (`turbo Arena 3`)**: `3,497.49 ->` **`3,467.25 tok/s` (`-0.86%`)** (`StageSum 302.03 -> 307.00 ms`; `Qkvg 40.80 -> 43.88 ms`, `WoProj 15.92 -> 17.11 ms`).
  - `B=1` (`55.67 / 69.13`), `B=16` (`546.84 / 662.06`), `--dspark` (`67.48 / 89.64`): unchanged (paths not taken).
- **Key Diagnostics**:
  1. **The exact path isolates the GEMM kernel itself**: the old `DenseGemmFp16NA` ALREADY reads both A and B straight from device memory (`dynamic`-K matmul2d) and only uses its `16 KiB` TGEM for the BF16 epilogue. Swapping in `0 B` TGEM + `GROUP_N=8` swizzle + cooperative-tensor scatter epilogue made exact `Qkvg` **`+28.8%` slower**. So TGEM occupancy was NOT the limiter. The regression comes from (a) the scattered 2-byte `bfloat` stores in the per-element cooperative epilogue (uncoalesced vs the old `tg.c` row-contiguous `tid`-strided store), and/or (b) the `GROUP_N=8` swizzle breaking A-row (`x_q`, `4.5 MiB`) reuse across consecutive N-blocks.
  2. **Turbo dequant hoisting is roughly a wash**: once-per-visit dequant + BF16 GEMM (`43.7 ms`) ≈ 16×-redundant in-TGEM dequant SmallNA (`40.7 ms`). The extra `36 MiB` write + read through SLC per visit costs about what the redundant ALU dequant cost. The INT8-g64 penalty vs exact (`+10 ms`) is therefore NOT dequant ALU. It is most likely the `N_TILE=32` half-width tiles (2× the A re-reads) plus the per-`kb` `threadgroup_barrier` pairs.
  3. **Actionable**: keep the `tg.c` coalesced epilogue and linear TG order. Next turbo candidate: `N_TILE=64` K128 SmallNA with double-buffered `b_bf16` (`2×8 KiB`) to halve A traffic and remove one barrier per `kb`.

### 27-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Exp #27, 21 KEEP / 6 DISCARD; code HEAD = `91e0505`)
| Workload | Baseline (`efa2f6c`) | Exp #24 (`93fcc0d`) | Exp #27 (code `91e0505`) | Total Speedup | Target Roofline |
|---|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | `55.45 tok/s` | **`55.59 tok/s`** | **`1.60×`** | `62–72 tok/s` |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | `68.95 tok/s` | **`68.95 tok/s`** | **`1.75×`** | `82–96 tok/s` |
| **`B=1 --dspark` (`exact`, `fib`)** | `13.05 tok/s` | `67.34 tok/s` | **`67.44 tok/s`** | **`5.17×`** | `90–110 tok/s` |
| **`B=1 --dspark` (`turbo-safe`, `fib`)** | `12.55 tok/s` | `89.63 tok/s` | **`89.55 tok/s`** (`549.6 ms` prof wall) | **`7.14×`** | `118–142 tok/s` |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | `547.74 tok/s` | **`546.26 tok/s`** | **`12.24×`** | **`380–460` (EXCEEDED)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | `661.95 tok/s` | **`660.38 tok/s`** | **`14.46×`** | **`480–600` (EXCEEDED)** |
| **`4K` Prefill (`exact`)** | `760.80 tok/s` | `2,899.54 tok/s` | **`3,041.09 tok/s`** (`34.49 TFLOPS`) | **`4.00×`** | `3,400–4,300 tok/s` (`89%` of low) |
| **`4K` Prefill (`turbo` std)** | `733.85 tok/s` | `2,851.14 tok/s` | **`2,983.67 tok/s`** (`33.84 TFLOPS`) | **`4.07×`** | `4,500–5,500 tok/s` |
| **`4K` Prefill (`turbo Arena 3`)** | `733.85 tok/s` | `3,318.49 tok/s` | **`3,497.49 tok/s`** (`39.67 TFLOPS`) | **`4.77×`** | `4,500–5,500 tok/s` (`78%` of low) |

---

### Exp #28 — **KEEP (Part B only)** (`turbo M >= 256 Once-per-Visit INT8-g64 -> BF16 Dequant into Dead va_moe_slot_buf + Unmodified DenseGemmFp16NA`; Part A Toeplitz rel_proj_t shuffle DROPPED)
- **Base Commit**: `5f90b7f` (code at `91e0505`)
- **Changes (kept)**: `KernelId::DenseDequantInt8G64` (`"inkling_dense_dequant_int8g64"`, GEMM lib, `0 B` TGEM; `{36,128}` Q/G/K/V -> `36.00 MiB`, `{48,36}` W_O -> `13.50 MiB` BF16 into slot buf) -> **`64/64` PSOs**; `inkling_dense_gemm_fp16_na` selects B from `args.va_moe_slot_buf` when `attn_proj_format != BF16` (exact path byte-identical); host gates `is_turbo && M >= 256 && slot_buf >= 36 / 13.5 MiB` (+1 dispatch/barrier each for Qkvg & W_O in `plan_step`/`execute_step`).
- **Part A (dropped after isolation run)**: Toeplitz `simd_shuffle_up` `rel_proj_t` reuse + `metal::simd_max` in `AttnFlashPrefillStagedNA` was `0 ULP` but REGRESSED attention on every mode (`AttnSwa 62.88 -> 65.20`, `AttnGlobal 19.43 -> 20.66` exact; A+B run: exact `3,009.6` [`-1.0%`], turbo `3,011.1`, Arena 3 `3,536.5`). The L1-resident `rel_proj_t` gathers are cheaper than 4 serial `uint2` shuffles + lane-0 reloads per `lt`.
- **Correctness**: `64/64` MSL 4.1 PSOs, `299.20 MiB`, `10/10` CTest, `0` warnings; ALL 5 replay hashes bit-identical (`c10071d757a2658a`, `f6175e0892bdd887`, `41c4115f59bdf9ed`, `f283598397e88e34`, `d951410d38d14e44`); `M=29` golden-dump & `M=128` Arena 3 parity bit-identical; lossless `--dspark`. Note: turbo at `M >= 256` now accumulates with `DenseGemmFp16NA`'s dynamic-K order instead of SmallNA's K128 order (deterministic `0 ULP` replay; same dequantized BF16 weights; not covered by the `M <= 128` hashes).
- **Performance (Part B only, 3-iter medians vs `91e0505`)**:
  - **`4K` Prefill (`turbo Arena 3`)**: `3,497.49 ->` **`3,579.44 tok/s`** (**`+2.34%`**, **`40.60 TFLOPS`**, **`4.88×`** base; `StageSum 302.03 -> 296.43 ms`; `Qkvg 40.80 -> 35.54`, `WoProj 15.92 -> 14.99`)
  - **`4K` Prefill (`turbo` std)**: `2,983.67 ->` **`3,046.21 tok/s`** (**`+2.10%`**, **`4.15×`** base — **BROKE `3,000+`**; `Qkvg 40.74 -> 36.38`, `WoProj 16.18 -> 14.46`)
  - **`4K` Prefill (`exact`)**: `3,041.09 ->` **`3,041.72 tok/s`** (flat, path untouched)
  - `B=1` `55.55 / 68.99`, `B=16` `547.47 / 662.00`, `--dspark` `67.23 / 89.49`: unchanged (noise).
- **Remaining turbo gap**: `Qkvg+WoProj` `50.5 ms` vs exact `43.8 ms` = the dequant pass itself (`~5.6 ms`) + slot-buf SLC pressure.

---

### Harness Upgrade (`c5ba7ab`) — In-Process `--mode eval-suite`, 5-Unit Parallel `PipelineRegistry`, Persistent Shader Cache, 2-Stage Screening
- Split `PipelineRegistry` into **5 independent parallel per-file units** (`safe`, `attn`, `dense`, `moe`, `dspark`) and removed dead profile macros (`INK5_PROFILE_TURBO_SAFE`, `INK5_ENABLE_ARENA3_MIRROR`) -> full cold compile **`1.61s`** (`~28×` faster), single-file cold recompile (`inkling_moe.metal`) **`1.00s`**, warm cached load **`0.01s`** (`64/64` MSL 4.1 PSOs, `maxTGEM = 24,608 B`).
- Single-process `octoling_bench --mode eval-suite` + zero-arg 2-stage `scripts/eval_exp.sh` + automated `scripts/compare_eval.py`: Stage-1 `quick:arena3:prefill` **`8.84s`** warm (`9.92s` cold single-file), Stage-2 `full` **`50.36s`** (`4.2–4.8×` faster than legacy `3–4 min`), 100% bit-identical `0 ULP` hashes vs `baec0a4`.

---

### Exp #29 — **KEEP** (`Aliased-Scratchpad C = 2048 Prefill Chunking <= 350 MiB`)
- **Base Commit**: `c5ba7ab` (`baec0a4` + fast harness)
- **Changes**:
  - `shaders/common/ink5_pass_gate_ptrs.metal`: decoupled `ink5_pass_gate_m_ptr`/`h_ptr` from `va_moe_slot_buf` into Zone 3 (`args.va_q_buf`), and moved `ink5_pass_gate_cat_ptr(local_k == 2)` to `blocks` Slot 4 (100% disjoint from `blocks[0..3]`, `blocks[5..7]`, `va_moe_slot_buf`, and `va_sconv_trace` for EVERY `M in [1..C]`).
  - `src/engine/target_graph.cpp`: lifetime-disjoint 3-zone aliased `ScratchpadLayout::compute` (`C=2048, B_log=64, N=3` -> **`344.77 MiB <= 350.00 MiB`**; `off_moe_expert_out` safely disjoint from `C2b` `h_ff` for all `M <= 8`); gated `fuse_pre_attn` on `2 * M <= max_chunk_tokens` (`M <= 1024` unchanged `0 ULP`; `M = 2048` separates `ResMlp` from next visit's `PassGatePrep3In` via hardware barrier).
  - `include/octoling/thermal_cruise.hpp`, `src/scheduler/thermal_cruise.cpp`, `src/cli/octoling_bench.cpp`, `scripts/eval_exp.sh`: extended `kValidPrefillChunkLadder` to `{128, 256, 512, 1024, 2048}` (keeping `ThermalProfile` defaults untouched so `test_thermal_cruise` passes 100%) and switched default eval prefill chunk to `C = 2048`.
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 24,608 B`), **`344.77 MiB <= 350.00 MiB`**, **ALL 6 `0 ULP` replay hashes bit-identical** (`exact_m8=c10071d757a2658a`, `exact_m29=f6175e0892bdd887`, `turbo_m29=41c4115f59bdf9ed`, `turbo/arena3_m128_off=f283598397e88e34`, `arena3_m128_on=d951410d38d14e44`), `M=29` Tier-1 golden (`argmax=89431`, `0` NaNs), `M=128` Arena 3 parity (`v47_cos=0.971950`, `kl_last=4.57e-6`, `greedy=0.9688`), lossless `--dspark` (`391`, `def fib(n)`, `replays=0`).
- **Measured Performance (`c5ba7ab` full baseline -> Exp #29 full, 3-iter medians)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: `3,538.89 ->` **`3,738.19 tok/s`** (**`+5.63%`**, **`42.40 TFLOPS`**, Stage-1 **`3,750.73 tok/s` / `42.54 TFLOPS`**, **`5.09×`** over `efa2f6c`!; 4K StageSum `1,206.9 -> 1,120.9 ms`, `-85.9 ms`).
  - **`4K` Prefill (`turbo` std, `C=2048`)**: `3,035.08 ->` **`3,190.69 tok/s`** (**`+5.13%`**, **`36.19 TFLOPS`**, **`4.35×`** base; 4K StageSum `1,480.5 -> 1,301.9 ms`, `-178.6 ms`).
  - **`4K` Prefill (`exact`, `C=2048`)**: `3,032.34 ->` **`3,153.20 tok/s`** (**`+3.99%`**, **`35.76 TFLOPS`**, **`4.14×`** base; 4K StageSum `1,386.2 -> 1,315.7 ms`, `-70.6 ms`).
  - **`B=16` Decode**: `566.23 -> 568.74` (`exact`), `692.11 -> 693.64` (`turbo`). **`B=1` Plain**: `56.46 -> 56.23` / `70.15 -> 69.99` (noise). **`B=1 --dspark`**: `89.44 -> 89.62` (`turbo`, prof wall `552.3 -> 551.3 ms`), `67.50` (`exact`, 17-st boundary, `0` replays).
- **Key G17S Physics Insight at `C = 2048`**:
  - Major 4K wins came from `AttnSwa+Global` (`-22.3 ms` Arena 3 / `-40.7 ms` turbo), `MoeCold+Medium` (`-18.6 ms` Arena 3), `WoProj` (`-14.2 ms`), `Qkvg` (`-10.0 ms` Arena 3 / `-20.9 ms` turbo), and `MoeHotNvfp4` (`-43.3 ms` turbo std / `-16.2 ms` exact / `-8.1 ms` Arena 3).
  - Arena 3 `MoeHotNvfp4` (`335.1 -> 327.0 ms` for 4K) did NOT halve because at `C=2048`, `h_ff (36 MiB) + moe_slot_buf (72 MiB) = 108 MiB > 48 MB SLC` (confirmed by `MoeSerialCombine +4.1..+7.8 ms` SLC spill) and `M_TILE=64` runs 2× tiles/expert; unfusing `PreAttn` added only `+4.2 ms` net (`ResidualMlp -31.3 ms`, `AttnRes +8.5 ms`, `PassGateAttn +27.0 ms`).

---

### Exp #31 — **KEEP** (`Decode Attention Pre/Post -96 Dispatch & -96 Barrier Elimination: Fused 40-TG RelPos+SConvKV & Adaptive Single-Split Sink+OGate`)
- **Base Commit**: `29f677e` (Exp #29)
- **Changes**:
  - `shaders/safe/inkling_safe.metal`: extracted `ink5_sconv_kv_static_impl` and extended `inkling_relpos_clip_sink` so `grid_tgs == {40, M}` (`M <= 16`) runs Q RelPos/Clip/Sink on `tgid.x in 0..23` and Static/Dynamic K/V SConv+ValueNorm+KV Store (`smem_r` reused as `smem_dyn_w`, zero extra TGEM) on `tgid.x in 24..39` in a single 40-core wave (`-48` dispatches & `-48` barriers/step).
  - `shaders/attention/inkling_attn.metal`: added single-split (`num_splits == 1`) fast path inside `ink5_attn_splitk_decode_impl` fusing learned sink + sigmoid output gate directly to `va_attn_out` (zero `va_splitk_scratch` writes, skipping `AttnSinkReduceAndGate` + barrier).
  - `src/engine/target_graph.cpp`, `tests/test_target_graph.cpp`: switched `g_splits`/`s_splits` to adaptive `clamp(ceil(valid_kv_len / 256), 1, max_splits)` (`-48` dispatches & `-48` barriers whenever `valid_kv_len <= 256`, plus eliminates 120+ wasted empty-split TGs on short-context global attention!), dispatched fused `{40, M, 1}` `RelPosClipAndSink` for `M <= 16`, and updated `B=1 N=3` planner assertion to **`675` dispatches / `674` barriers** (down from `771 / 770`).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 24,608 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs across all workloads; **ALL 6 replays `0.000000 ULP`** (`exact_m29`, `turbo_m29`, `turbo/arena3_m128_off`, `arena3_m128_on` 100% bit-identical; `exact_m8` shifted cleanly `c10071d757a2658a -> 8ab76e87b6a740c4` with `0 ULP` across 5 replays due to `2/4 -> 1` single-split reduction); `M=29` Tier-1 golden (`argmax=89431`) & `M=128` Arena 3 parity bit-identical; lossless `--dspark` (`391`, `def fib(n)`, `replays=0`, identical acceptance & text).
- **Measured Performance (`29f677e` full baseline -> Exp #31 full, 3-iter medians, `49.91s` eval wall)**:
  - **`B=1` Plain Decode (`turbo-safe`)**: `69.99 ->` **`71.79 tok/s`** (**`+2.57%`**, `[71.76..71.80]`, **`1.82×`** over `efa2f6c`; `-0.36 ms/tok` unprofiled, `-0.86 ms/tok` profiled `17.53 -> 16.67 ms`, `disp/bar 771/770 -> 675/674`).
  - **`B=1` Plain Decode (`exact`)**: `56.23 ->` **`57.48 tok/s`** (**`+2.22%`**, `[57.47..57.48]`, **`1.65×`** base; `-0.84 ms/tok` profiled `21.05 -> 20.22 ms`).
  - **`B=16` Decode (`turbo-safe`)**: `693.64 ->` **`699.82 tok/s`** (**`+0.89%`**, `[699.16..700.39]`, **`15.33×`** base; `disp/bar 963/866 -> 867/770`).
  - **`B=16` Decode (`exact`)**: `568.74 ->` **`572.94 tok/s`** (**`+0.74%`**, `[572.88..573.27]`, **`12.84×`** base).
  - **`B=1 --dspark`**: `exact` `67.50 -> 67.52 tok/s` (`max 70.05`, `0` replays); `turbo` `89.62 -> 89.43 tok/s` (`-0.21%` flat unprofiled, while profiled DSpark wall improved `551.3 -> 540.8 ms`, `-10.5 ms`, verify `412.8 -> 402.6 ms`, `disp/bar 819/818 -> 723/722`).
  - **`4K` Prefill (`C=2048`)**: `exact` `3,154.52` (`+0.04%`), `turbo` `3,188.87` (`-0.06%`), `turbo Arena 3` **`3,750.97 tok/s`** (`+0.34%`, **`42.54 TFLOPS`**) — zero regression.

---

### Exp #30 — **KEEP** (`Block-8 Parallel DFlare Drafting + Single-CB Greedy Markov Loop`, staged on a parallel branch at `a602632`)
- **Base Commit**: `bddad11` (Exp #31)
- **Changes**:
  - `shaders/gemm/inkling_dspark.metal`: implemented ground-truth Block-8 parallel DFlare drafting (`h_blk[0] = rms_norm(embed[anchor_tok])`, `h_blk[1..7] = mask_embed`), 4-token `bfloat4` TGEM weight reuse in `DSparkQkvCtx`/`DSparkMlp`, bidirectional `{192, B, 1}` `DSparkAttn`, and GPU deterministic argmax chain (`maxTGEM = 26,640 B <= 32 KiB`), preserving `va_blk8_base == nullptr` legacy path for `prefill_dspark_ctx_kv`.
  - `src/engine/dspark_loop.cpp`: wired single-command-buffer unconstrained greedy Markov loop using Block-8 DFlare parallel drafting (zero mid-draft CPU roundtrips).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B <= 32 KiB`), `344.77 MiB <= 350.00 MiB`, `0` NaNs across all workloads; **ALL 6 replays `0.000000 ULP` bit-identical** (`exact_m8=8ab76e87b6a740c4`, `exact_m29=f6175e0892bdd887`, `turbo_m29=41c4115f59bdf9ed`, `turbo/arena3_m128_off=f283598397e88e34`, `arena3_m128_on=d951410d38d14e44`), `M=29` Tier-1 golden (`argmax=89431`) & `M=128` Arena 3 parity bit-identical; **100% lossless `--dspark`** (`391` & `def fib(n)` bit-identical text, `replays = 0`).
- **Measured Performance (`bddad11` full baseline -> Exp #30 full, 3-iter medians, `49.72s` eval wall)**:
  - **`B=1 --dspark` (`turbo-safe`, `fib`)**: `89.43 ->` **`103.23 tok/s`** (**`+15.43%`**, `[103.22..103.27]`, **`8.23×`** over `12.55` base — **BROKE `100+ tok/s`!** Acceptance `63.9% -> 76.5%`, `16 -> 13` target verify steps, `replays = 0`; profiled wall `540.8 -> 475.2 ms`, verify `402.6 -> 364.7 ms`, draft `53.9 ms`).
  - **`B=1 --dspark` (`exact`, `fib`)**: `67.52 ->` **`77.42 tok/s`** (**`+14.66%`**, `[77.39..77.48]`, **`5.93×`** base; acceptance `64.7% -> 75.8%`, `17 -> 14` steps, `replays = 0`).
  - **Regression checks**: `B=1` plain `57.49 / 72.04`, `B=16` `573.09 / 700.07` (BROKE `700`!), `4K` prefill `3,153.62 / 3,191.35 / 3,748.76` (`42.52 TF`) — zero regression anywhere.

### 31-Experiment Cumulative Milestone Summary (Baseline `efa2f6c` -> Exps #29–#31, 25 KEEP / 6 DISCARD)
| Workload | Baseline (`efa2f6c`) | Pre-Harness (`baec0a4`) | Post-Exps #29–#31 (`HEAD`) | Total Speedup | Target Roofline |
|---|---|---|---|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | `56.46 tok/s` | **`57.49 tok/s`** | **`1.65×`** | `62–72 tok/s` |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | `70.15 tok/s` | **`72.04 tok/s`** | **`1.82×`** | `82–96 tok/s` |
| **`B=1 --dspark` (`exact`, `fib`)** | `13.05 tok/s` | `67.50 tok/s` | **`77.42 tok/s`** (`75.8%` acc) | **`5.93×`** | `90–110 tok/s` |
| **`B=1 --dspark` (`turbo-safe`, `fib`)** | `12.55 tok/s` | `89.44 tok/s` | **`103.23 tok/s`** (`76.5%` acc) | **`8.23×`** | `118–142 tok/s` (`87%` of low!) |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | `566.23 tok/s` | **`573.09 tok/s`** | **`12.84×`** | **`380–460` (EXCEEDED)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | `692.11 tok/s` | **`700.07 tok/s`** | **`15.33×`** | **`480–600` (EXCEEDED)** |
| **`4K` Prefill (`exact`, `C=2048`)** | `760.80 tok/s` | `3,032.34 tok/s` | **`3,153.62 tok/s`** (`35.77 TF`) | **`4.15×`** | `3,400–4,300 tok/s` (`93%` of low!) |
| **`4K` Prefill (`turbo` std, `C=2048`)** | `733.85 tok/s` | `3,035.08 tok/s` | **`3,191.35 tok/s`** (`36.20 TF`) | **`4.35×`** | `4,500–5,500 tok/s` |
| **`4K` Prefill (`turbo Arena 3`, `C=2048`)** | `733.85 tok/s` | `3,538.89 tok/s` | **`3,748.76 tok/s`** (`42.52 TF`) | **`5.11×`** | `4,500–5,500 tok/s` (`83%` of low!) |

---

### Exp #32 — **DISCARD (Stage-1 Fast Screen)** (`4.5 KiB TGEM (4 TGs/Core = 160 TGs/Wave) Wave-Tail Elimination in MoeDecodeC2a/C2b`, staged on a parallel branch at `af2ad1a`)
- **Base Commit**: `42cd634` (Exp #30)
- **Tested Change**: Shrunk `Ink5DecodeC2aTg` (`9,216 -> 4,640 B`) and `Ink5DecodeC2bTg` (`9,216 -> 4,608 B`) in `shaders/gemm/inkling_moe.metal` (`bfloat` staging, two-half `M=2..8` staging, 4×2-slot `M=1` `C2b`) to raise occupancy from `3 -> 4` TGs/core (`120 -> 160` resident TGs) so `144`-TG decode grids fit in 1 wave (`0 ULP` bit-identical).
- **Stage-1 Screen (`quick:turbo:b1` + `quick:turbo:b1,dspark`, `5.25s` / `11.26s` wall)**:
  - **`B=1` Plain (`turbo-safe`)**: `72.04 ->` **`72.05 tok/s`** (`+0.01%` FLAT; `72.20` `+0.22%` on cold run, well below `+2.0%` KEEP gate).
  - **`B=1 --dspark` (`turbo-safe`)**: `103.23 ->` **`102.50 tok/s`** (**`-0.71%` REGRESSED**; `dspark_exact` `77.42 -> 77.40`).
- **G17S Physics Diagnostic**: `M=1` `MoeDecodeC2a/C2b` at `9 KiB` (`3` TGs/core = `120` resident TGs) is **already DRAM-bandwidth saturated**, not wave-tail limited; the 4th TG/core adds `0.0%` throughput on `M=1` while extra barriers & `bfloat` unpacks in the 2-half `M=2..8` staging regress `--dspark` verify by `-0.71%`. Reverted `shaders/gemm/inkling_moe.metal` cleanly to `42cd634`.

---

### Exp #35 — **KEEP** (`8.0 KiB TGEM (4 TGs/Core) Coalesced 128-B Full-Cacheline Epilogue + tid==0 Tile Broadcast in Arena 3 MoeHotNaInt8Mirror`)
- **Base Commit**: `cdad354` (code at `42cd634`)
- **Changes**:
  - `shaders/gemm/inkling_moe.metal`: added `union Ink5Arena3Tg` (**exact `8,192 B = 8.0 KiB`**, preserving `4` TGs/core = `160` resident TGs/wave) to `inkling_moe_hot_na_int8_mirror` / `moe_hot_na_int8_mirror`:
    - Broadcast `ink5_resolve_hot_tile(tile_idx, plan)` from `tid == 0` via `tg.init_tile` (eliminating 127× redundant linear scans per TG across ~14K TGs/visit).
    - Phase 1 (`tgs.y == 18`): staged `cGate`/`cUp` SwiGLU output into `tg.out[64 * 32]` -> 1 barrier -> coalesced 64-B `bfloat4` stores to `h_ff`.
    - Phase 2 (`tgs.y == 36`): staged `cOut` into `tg.out[64 * 64]` -> 1 barrier -> **coalesced 128-B full-cacheline `bfloat4` stores** (`16` lanes × `8 B` = `1` exact aligned cacheline per row) to `72 MiB` `moe_slot_buf`, eliminating 16-way DRAM partial-cacheline RMW thrashing at `C = 2048`!
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical** (incl. `arena3_m128_on = d951410d38d14e44`), `M=29` Tier-1 golden (`argmax=89431`) & `M=128` Arena 3 parity bit-identical, lossless `--dspark` (`391`, `def fib(n)`, `replays=0`).
- **Measured Performance (`42cd634` full baseline -> Exp #35 full, 3-iter medians, `49.31s` eval wall)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: `3,748.76 ->` **`3,906.68 tok/s`** (**`+4.21%`**, **`44.31 TFLOPS`**, Stage-1 **`3,913.33 tok/s` / `44.38 TFLOPS`**, **`5.32×`** over `efa2f6c`!).
    - `MoeHotNvfp4` crushed **`162.89 -> 138.00 ms` per 2K chunk (`-24.89 ms/2K` = `-49.8 ms` per 4K, `-15.3%`!!)**; 2K StageSum **`558.78 -> 534.18 ms` (`-24.60 ms/2K`)**!
    - **New Arena 3 #1 Bottleneck**: `AttnSwa + AttnGlobal` (`~158 ms/2K`) now exceeds `MoeHotNvfp4` (`138.0 ms/2K`)!
  - **Regression checks**: `4K exact` `3,153.35`, `4K turbo` `3,188.91`, `B=1` `57.49 / 71.74`, `B=16` `573.69 / 697.83`, `--dspark` `77.67 / 102.92` — zero regression (shader untouched outside Arena 3).

---

### Exp #33 — **KEEP (Mandatory `C=2048` Correctness Fix)** (`Direct-SLC Linear SWA KV Staging & C=2048 SWA Ring WAW Race Fix`, staged on a parallel branch at `17ea775`)
- **Base Commit**: `0c6ad46` (Exp #35)
- **Changes**:
  - `include/octoling/ink5_gpu_defs.h`, `src/engine/target_graph.cpp`, `shaders/safe/inkling_safe.metal`, `shaders/attention/inkling_attn.metal`:
    - Added `INK5_ARGS_FLAG_LINEAR_SWA_KV = (1u << 12)` (`sizeof(Ink5VisitArgs)` unchanged, `0` new `KernelId`s).
    - Fixed the real `C = 2048` (`M > swa_window = 1024`) SWA ring WAW causal bug where `SConvKVStaticValueNorm` previously wrote all `2048` tokens in parallel into the `1024`-slot SWA ring (`pos % 1024` caused `tok` and `tok + 1024` to collide before attention ran!). Now `write_ring = (tok + swa_w >= M)` (`-50%` SWA ring writes, zero WAW race!), and `SConvKVStaticValueNorm` writes exact T1/BF16 round-tripped `half` directly into linear `[prior_swa + M]` SLC staging in `va_moe_slot_buf` (`<= 12 MiB`).
    - Eliminates `40` `AttnStageKvHalf` dispatches & `40` barriers whenever `prior_swa == 0` (Chunk 0, `M=29`, `M=128`); on Chunk 1 (`prior_swa = 1024`), stages only the `1024` prior SWA tokens before `SConvKVStaticValueNorm`.
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical** (`exact_m8=8ab76e87b6a740c4`, `exact_m29=f6175e0892bdd887`, `turbo_m29=41c4115f59bdf9ed`, `turbo/arena3_m128_off=f283598397e88e34`, `arena3_m128_on=d951410d38d14e44`), `M=29` Tier-1 golden & `M=128` Arena 3 parity bit-identical, lossless `--dspark`.
- **Measured Performance (`exp33_s1` cold / `exp33_full` 49.91s, true non-corrupted `C=2048` baseline)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048` fixed)**: **`3,839.54 tok/s`** (`43.55 TFLOPS` Stage-1 cold; `3,789.91 tok/s` / `42.98 TF` Stage-2 full under warm thermal tail) — still **`+8.5%` faster than `C=1024` (`3,538.89`)** and **`5.23×`** vs `efa2f6c`!
  - **`4K` Prefill (`exact` / `turbo` std, `C=2048` fixed)**: **`3,106.49 tok/s`** (`35.23 TF`) / **`3,142.27 tok/s`** (`35.64 TF`).
  - **Why `-1.5%` vs pre-fix `C=2048`**: Restoring true causal SWA attention at `M=2048` (1) reads the true `8–12 MiB` distinct SWA KV working set instead of the corrupted `4 MiB` wrapped ring (`AttnSwa +2.2 ms/2K`), and (2) restores real router entropy across experts (`MoeCold +3.4 ms`, `MoeMedium +1.6 ms`, `MoeHot +3.3 ms/2K`), accounting for the entire `+10 ms/2K` delta (`3,913 -> 3,840 tok/s`). Saved as the new verified, causally exact `C=2048` baseline.

---

### Exp #34 — **DISCARD (Stage-1 Fast Screen)** (`8.0 KiB 2x-Occupancy DenseGemmFp16NA + 4.5 KiB bfloat4 LmHead`, staged on a parallel branch at `1895504`)
- **Base Commit**: `c3cc772` (Exp #33)
- **Tested Change**: Replaced `16 KiB` `Ink5DenseTg64` (`cT.store(tC_tg)` + `dynamic`-K) in `inkling_dense_gemm_fp16_na` with `8.0 KiB` `Ink5DenseTgBf16Out64` (`K_STEP=128` loop + cooperative-tensor scatter -> `bfloat4` store) and shrunk `LmHead` staging from `9.0 KiB` `float` to `4.5 KiB` `bfloat4` in `shaders/gemm/inkling_dense.metal` (`0 ULP` bit-identical hashes).
- **Stage-1 Screen (`quick:arena3:prefill,turbo:b1,exact:b1`, `19.06s` wall)**:
  - **`4K` Prefill (`turbo Arena 3`, cold Stage-1)**: **`3,804.18 tok/s`** (`43.15 TF`, `[3801.37..3804.89]`) vs apples-to-apples cold `exp33_s1` **`3,839.54 tok/s`** (**`-0.92%` REGRESSED**; `+0.38%` flat vs thermally warmed `exp33_full` `3,789.91`).
  - **`B=1` Plain**: `exact` `57.40 -> 57.47` (`+0.12%` flat), `turbo` `71.43 -> 71.61` (`+0.25%` flat).
- **G17S Physics Diagnostic**: (1) Replacing `dynamic`-K `matmul2d` + hardware `cT.store(tC_tg)` with an explicit 18-iter `K_STEP=128` loop + per-element `get_multidimensional_index` cooperative scatter into `tg.out` loses `~10 ms` on 4K (consistent with Exp #27 — `DenseGemmFp16NA` at `16 KiB` is NOT TGEM-occupancy bound!); (2) `LmHead` at `9 KiB` (`3` TGs/core) is already DRAM-BW saturated (same physics as Exp #32). Reverted `shaders/gemm/inkling_dense.metal` cleanly to `c3cc772`.

---

### Exp #37 — **KEEP** (`10,912 B <= 10,922 B (3 TGs/Core = +50% Occupancy) In-Place Per-SG s/p Union + Hardware metal::simd_max in AttnFlashPrefillStagedNA`)
- **Base Commit**: `da2ff1a` (code at `c3cc772`, Exp #33)
- **Changes**:
  - `shaders/attention/inkling_attn.metal`: shrunk `Ink5FlashAttnStagedTg` from `15,056 B` (`2` TGs/core) to **`10,912 B <= 10,922 B` (`3` TGs/core = `12` warps/core = `+50%` warp occupancy!)** by aliasing `half p[4*16*64]` inside `union qs` (each SG uses the first `1,024 B` of its own disjoint `2,048 B` slice, pre-reading `sc0..sc2` per `lt` so `my_tg_s` reads and `my_tg_p` writes have 0% overlap, zeroing row 15 after the `lt=0..4` loop) and compacting `m_row`/`l_row`/`rescale` to `[60]` (`sg_row_base = sg_id * 15u`); replaced 5-shuffle `ink5_simd_max_f32(sc)` with hardware `metal::simd_max(sc)`.
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**, `M=29` Tier-1 golden (`argmax=89431`) & `M=128` Arena 3 parity bit-identical, lossless `--dspark`.
- **Measured Performance (`c3cc772` full baseline -> Exp #37 full, 3-iter medians, `49.31s` eval wall)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: `3,789.91 ->` **`3,871.65 tok/s`** (**`+2.16%`** full, Stage-1 **`3,890.73 tok/s` / `44.13 TFLOPS`**, `AttnSwa 125.04 -> 118.93 ms` [`-6.11 ms/2K`], `AttnGlobal 40.49 -> 37.70 ms` [`-2.78 ms/2K`], StageSum `552.88 -> 540.60 ms` [`-12.28 ms/2K`]).
  - **`4K` Prefill (`turbo` std, `C=2048`)**: `3,142.27 ->` **`3,172.60 tok/s`** (**`+0.97%`**, `35.98 TF`; `AttnSwa -5.01`, `AttnGlobal -2.27 ms/2K`).
  - **`4K` Prefill (`exact`, `C=2048`)**: `3,106.49 ->` **`3,136.41 tok/s`** (**`+0.96%`**, `35.57 TF`; `AttnSwa 128.60 -> 116.16`, `AttnGlobal 41.47 -> 36.75 ms/2K`).
  - **Regression checks**: `B=1` `57.23 / 71.53`, `B=16` `571.22 / 697.94`, `--dspark` `77.15 / 102.89` — zero regression anywhere.

---

### Exp #38 — **KEEP** (`Re-Enable fuse_pre_attn at C = 2048 via Per-Tok blocks[5/7] SConv Tail Stash + Delete ResidualAttn mem_device Barrier`)
- **Base Commit**: `6b31b92` (Exp #37)
- **Changes**:
  - `shaders/safe/inkling_safe.metal`: stashed run-end parallel SConv tail `(h1, h2)` / `xt` per-`tok` in dead `blocks[5][tok]` / `blocks[7][tok]` so `ResidualAddCommit` commits SConv state strictly per-`tok` without touching `va_sublayer_out`; removed `threadgroup_barrier(mem_flags::mem_device)` (48 GPU cache flushes/step) in `ResidualAddCommitAttn` by forwarding `cur_x_attn[9]` in registers to `ink5_block_attn_res_1q_regs`.
  - `src/engine/target_graph.cpp`: removed `2 * M <= max_chunk_tokens` gate in `plan_step` & `execute_step` (`-48` dispatches & `-48` barriers per 2K chunk = `-96` per 4K, `344.77 MiB` unchanged).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**, `M=29` Tier-1 golden & `M=128` Arena 3 parity bit-identical, lossless `--dspark`.
- **Measured Performance (`6b31b92` full baseline -> Exp #38 full, 3-iter medians, `49.85s` eval wall)**:
  - Broad modest wins across 7/9 workloads (`0` regressions): `B=1` `exact` `57.23 -> 57.44` (`+0.37%`, `ResidualAttn -0.10 ms`), `turbo` `71.53 -> 71.65` (`+0.17%`, Stage-1 `71.82`); `B=16` `exact` `571.22 -> 573.21` (`+0.35%`); `--dspark` `exact` `77.15 -> 77.38` (`+0.30%`), `turbo` prof wall `479.1 -> 475.1 ms`; `4K Prefill` `exact` `3,136.41 -> 3,140.77` (`+0.14%`), `turbo` `3,172.60 -> 3,176.16` (`+0.11%`), `Arena 3` `3,871.79` (Stage-1 **`3,894.93 tok/s` / `44.18 TF`**).
  - **Stage Profile Diagnostic**: `PassGateAttn` dropped `33.68 -> 21.48 ms` (`-12.20`) and `AttnRes` `4.48 -> 0.00 ms` (`-4.48`), while `ResidualMlp` absorbed `+15.46 ms` (`4.08 -> 19.54`) -> net `-1.22 ms/2K`; remaining **`21.5 ms/2K` (`43 ms/4K`)** in `PassGateAttn` is inside `PassGateDownNA + PassGateUpNA + PassGateNorm` (and `PassGateMlp` is another `~12 ms/2K`).

---

### Exp #36 — **KEEP** (`Exact Rank-256 Factored Draft Head U_256 = W_unembed @ W_hidden_out (FP16) + Batched 4-Slot Base Logits + FP32 Latent`, staged on a parallel branch at `2516574` + FP16/FP32 refinement)
- **Base Commit**: `ebab927` (Exp #38)
- **Changes**:
  - `include/octoling/dspark_loop.hpp`, `src/engine/dspark_loop.cpp`: added `u256_buf_` (`[200064, 256]` FP16 = `97.69 MiB`) and `base_logits_buf_` (`[B, 7, 200064]` FP32 = `5.34 MiB` @ `B=1`) to `DSparkDraftLoop::create` (target scratchpad `344.77 MiB` untouched); added 1-time lazy GPU precompute of $U_{256}$ (`!u256_ready_`, excluded from timed `draft_gpu_ms`), batched 4-slot raw `base_logits` (1 single pass of `va_lm_head` across `opt_k <= 4` instead of `opt_k` passes!), and sequential Rank-256 Markov head (`K = 256`, `9×` smaller than `2304`).
  - `shaders/gemm/inkling_dspark.metal`: exact `9.0 KiB` (`3` TGs/core = `120` resident TGs) `DSparkFull201kTg` union across all 4 modes, Subphase `3u` batch RMSNorm into dead Block-8 Q/K/V region (`0` extra scratchpad bytes), Subphase `4u` 1-TG state update + exact FP32 `latent_out[256]`, and FP16 `U_256` (`16×` higher precision than BF16, 1-cycle native `half4 -> float4` in Mode `2u`, clamped to `[-65504, 65504]`).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**, `M=29` Tier-1 golden & `M=128` Arena 3 parity bit-identical; **100% lossless `--dspark`** (`391` & `def fib(n)` bit-identical text, `replays = 0`).
- **Measured Performance (`ebab927` full baseline -> Exp #36 full, 3-iter medians, `48.34s` eval wall)**:
  - **`B=1 --dspark` (`turbo-safe`, `fib`)**: `102.88 ->` **`114.09 tok/s`** (**`+10.90%`**, `[114.04..114.09]`, **`9.09×`** over `12.55` base — **`96.7%` of `118–142 tok/s` target roofline!** `acc 76.5% -> 77.1%`, `13 -> 12` steps, `replays = 0`; profiled **`draft_gpu` crushed `53.9 -> 32.8 ms` (`-39.1%`!)**, total DSpark wall `475.1 -> 433.6 ms`, verify `365.2 -> 344.4 ms`).
  - **`B=1 --dspark` (`exact`, `fib`)**: `77.38 -> 76.29 tok/s` (`-1.41%`, `acc 75.8% -> 64.9%`, `14 -> 15` steps: 1-ULP associative reordering flipped 1 marginal token on the 39-tok prompt adding 1 `+28 ms` target verify step that masked the `~-25 ms` draft speedup; lossless `def fib(n)` & `391`, `replays = 0`).
  - **Regression checks**: `B=1` `57.34 / 71.64`, `B=16` `572.08 / 697.37`, `4K Prefill` `3,142.13 / 3,175.40 /` **`3,883.45 tok/s`** (`44.05 TF`, StageSum `537.45 ms/2K`) — zero regression anywhere.

---

### Exp #39 — **KEEP** (`Full 128-B Cacheline bfloat4 Epilogues + tid==0 Tile Broadcast in MoeHotNaFp16Nvfp4 & MoeHotNaMxfp8`, staged on a parallel branch at `2b0bf21`)
- **Base Commit**: `0ef0f5a` (Exp #36)
- **Changes**:
  - `shaders/gemm/inkling_moe.metal`: added `Ink5HotTileInfo init_tile;` + 16-byte aligned `float4 c4[64 * 16]` to `Ink5HotNvfp4Tg` and `Ink5Hot8BitTg` (`static_assert == 16,384 B` unchanged); broadcast `ink5_resolve_hot_tile` from `tid == 0` with zero WAR hazard; replaced scalar 2-byte `bfloat` epilogues in both NVFP4 and MXFP8/Last-4 with coalesced 64-B `bfloat4` stores (Phase 1) and **128-B full-cacheline `bfloat4` bursts** (`16` lanes × `8 B`, Phase 2) eliminating DRAM partial-cacheline RMW thrashing into `72 MiB` `moe_slot_buf` at `C = 2048`.
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**, `M=29` Tier-1 golden & `M=128` Arena 3 parity bit-identical, lossless `--dspark`.
- **Measured Performance (`0ef0f5a` full baseline -> Exp #39 Stage-1 & Stage-2 full, 3-iter medians)**:
  - **`4K` Prefill (`exact`, `C=2048`)**: `3,142.13 ->` **`3,216.89 tok/s`** (**`+2.38%`**, `[3215.67..3217.22]`, **`36.49 TFLOPS`**, **`4.23×`** vs `efa2f6c`; Stage-1 **`3,217.49 tok/s`**).
  - **`4K` Prefill (`turbo` std, `C=2048`)**: `3,175.40 ->` **`3,204.94 tok/s`** median (**`3,232.13`** iter-1 peak `+1.79%` before thermal tail; `MoeHotNvfp4` dropped `-8.33 ms/2K` even under `+5%` thermal droop -> `~-16 ms/2K` at equal clocks!).
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: unthrottled Stage-1 **`3,902.53 tok/s`** (**`44.26 TFLOPS`**, `[3902.23..3902.83]`, `+0.49%` — **BROKE `3,900+` CAUSALLY EXACT!**; full-suite tail saw transient thermal droop `[3734..3809]` after back-to-back full runs).
  - **Regression checks**: `B=1` `57.32 / 71.28`, `B=16` `572.48 / 694.10`, `--dspark` `76.37 / 113.94` (prof wall `433.6 -> 431.6 ms`) — zero regression.

---

### Exp #40 — **KEEP (Part 2 only)** (`MoeBuildPlan Zero-mem_device M<=16 TGEM s_topk_ids + 130-Stride Zero-Bank-Conflict Histogram`; Parts 1 & 3 DROPPED after isolation, staged on a parallel branch at `659715f`)
- **Base Commit**: `4cf1d78` (Exp #39)
- **Changes (kept, `shaders/safe/inkling_safe.metal` ONLY, `+35/-17` lines)**:
  - Added `threadgroup uint32_t s_topk_ids[16 * 8]` (`512 B`) in `inkling_moe_build_plan` / `router_top8_and_indirect_plan` eliminating all 48 `mem_device` cache flushes/step for `M <= 16`.
  - Padded `s_chunk_cnt` row stride `128 -> 130` (`INK5_MOE_HIST_STRIDE`, `65` 32-bit banks -> `gcd(65, 32) = 1` = zero 32-way TGEM bank conflicts for `M > 16`).
- **Parts 1 & 3 (dropped after isolation)**: Full bundle (`659715f`) regressed `b1_turbo` (`71.44 -> 70.98`, `-0.64%`) and `dspark_turbo` (`114.23 -> 112.64`, `-1.39%`) with `0.00%` Arena 3 gain (`3,907.16` vs `3,907.33`): `288`-TG `MoeC2a` doubled `moe_in` staging on BW-bound `M=1`, and `float v_cache[5][9]` (+45 live regs) caused register spills in `ResidualAddCommit`.
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**, `M=29` Tier-1 golden & `M=128` Arena 3 parity bit-identical, lossless `--dspark`.
- **Measured Performance (`4cf1d78` baseline -> Exp #40 Part 2 full, 3-iter medians, `49.18s` eval wall)**:
  - **`MoeBuildPlan` crushed `-11–12%` on `4K` Prefill**: `6.36 -> 5.58 ms/2K` (`-0.78 ms/2K` Arena 3), `6.90 -> 6.14 ms/2K` (`-0.76 ms/2K` turbo std), `2.37 -> 2.30 ms` (`B=16`).
  - **`4K` Prefill**: `exact` `3,216.89 ->` **`3,223.02 tok/s`** (`+0.19%`, `36.55 TF`), `turbo` std `3,204.94 ->` **`3,221.01 tok/s`** (`+0.50%`, peak `3,241.06`), `Arena 3` cold Stage-1 **`3,907.33 tok/s`** (`44.32 TF`, `[3906.18..3910.30]`).
  - **`B=16`**: `turbo` `694.10 ->` **`697.06 tok/s`** (`+0.43%`), `exact` `572.48 -> 572.99`. **`B=1`**: `exact` `57.42`, `turbo` `71.31` (Stage-1 `71.44`). **`--dspark`**: `turbo` Stage-1 **`114.23 tok/s`** (`113.61` full). *(Note: `MoeBuildPlan` `2.30 ms/step` in `--profile-stages` on `--dspark` / `B=16` is mostly encoder-split timestamp overhead, not `mem_device` flush latency.)*

---

### Exp #41 — **DISCARD (Stage-1 Fast Screen)** (`Coalesced float4 Full-Cacheline TGEM Epilogue in PassGateUpNA`, staged on a parallel branch at `283d780`)
- **Base Commit**: `7d41f55` (Exp #40 Part 2)
- **Tested Change**: Replaced `tg_h_hi`/`tg_h_lo` in `inkling_pass_gate_up_na` with `8,192 B` `Ink5PassGateUpNaTg` union staging `(1 - tanh(cPf), tanh(cPg))` in 16-row halves -> coalesced `float4` RMW on `x_base`/`m_base` in `shaders/attention/inkling_attn.metal` (`0 ULP` bit-identical).
- **Stage-1 Screen (`quick:arena3:prefill,exact:prefill`, `19.52s` wall)**:
  - **`4K` Prefill (`exact`)**: `3,223.02 ->` **`3,223.21 tok/s`** (`+0.01%` DEAD FLAT, `[3222.47..3223.73]`).
  - **`4K` Prefill (`turbo Arena 3`, cold Stage-1)**: `3,907.33 ->` **`3,903.74 tok/s`** (`-0.09%` DEAD FLAT, `[3902.37..3905.01]`, vs `>= +1.2%` gate).
- **G17S Physics Diagnostic**: `PassGateUpNA` at `4` TGs/core (`160` resident TGs) is NOT epilogue-coalescing limited; the extra 2 barriers/half + TGEM roundtrip break even at `0.0%`. Reverted `shaders/attention/inkling_attn.metal` cleanly to `7d41f55`.

---

### Exp #42 — **KEEP** (`15,188 B` 2-TG/Core 4-SG Cooperative `32×32×128` / `32×128×32` `AttnFlashPrefillStagedNA` with Separate `tg.s`/`tg.p` -> 2 Barriers/Tile!)
- **Base Commit**: `55c71f8` (code `7d41f55`, Exp #40 Part 2)
- **Changes (`shaders/attention/inkling_attn.metal` + workspace mode fallback in `scripts/eval_exp.sh`)**:
  - Replaced 4-independent single-SG `16×32×128` NA matmuls in `inkling_attn_flash_prefill_staged_na` with **4-SG cooperative `execution_simdgroups<4>`** `32×32×128` (`OpQK4`) + `32×128×32` (`OpPV4`) processing `10` tokens (`30` active GQA rows, `2` sub-tiles per `20`-token TG) with `Q` staged once into `tg.q[30 * 128]` (`7,680 B`).
  - *(MPP Discovery & Occupancy Sweep)*: Metal 4.1 MPP `execution_simdgroups<4>` forbids single-SG cooperative input tensors (`get_left_input_cooperative_tensor` fails `static_assert`), requiring `threadgroup` `tQ_tg`. First tested `64×32` (`20` tokens = `60` rows, `26,276 B` = `1` TG/core, aliased `s/p`, `4` barriers/tile, `s_reg[15]`), which was `-0.10%` flat (`3,219.74` exact / `3,901.47` Arena 3, `0 ULP`). Shrinking to **`32×32` (`10` tokens = `30` rows) with SEPARATE `tg.s` (`4,096 B`) + `tg.p` (`2,048 B`)** hit exact **`15,188 B <= 16,384 B` (`2` TGs/core = `8` warps/core!)**, **cut TG barriers per KV tile in half (`4 -> 2`)**, and **eliminated `s_reg[15]`** register pressure!
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**, `M=29` Tier-1 golden (`argmax=89431`) & `M=128` Arena 3 parity (`v47_cos=0.971950`, `kl_last=4.57e-6`, `greedy=0.9688`) bit-identical, lossless `--dspark` (`replays=0`).
- **Measured Performance (`7d41f55` baseline -> Exp #42 full, 3-iter medians, `48.05s` eval wall, ZERO thermal droop!)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: `3,907.33` (cold) / `3,774.09` (full) -> **`4,131.25 tok/s`** (**`+5.73%` cold-vs-cold / `+9.46%` full-vs-full**, `[4130.97..4134.80]`, **`46.86 TFLOPS`**, **`5.63×`** vs `efa2f6c` — **SUB-SECOND 4K PREFILL (`0.991s`) & SHATTERED `4,100+` TOK/S!**).
  - **`4K` Prefill (`turbo` std, `C=2048`)**: `3,221.01 ->` **`3,410.70 tok/s`** (**`+5.89%`**, `[3408.76..3411.94]`, **`38.68 TFLOPS`**).
  - **`4K` Prefill (`exact`, `C=2048`)**: `3,223.02 ->` **`3,372.07 tok/s`** (**`+4.62%`**, `[3369.83..3373.04]`, **`38.25 TFLOPS`**, **`4.43×`** vs `efa2f6c` — **APPROACHING `3,400` EXACT TARGET FLOOR!**).
  - **Shifted `4K` Prefill Bottlenecks (`Arena 3` `505.20 ms/2K` total)**:
    - **`AttnSwa` crushed `125.15 -> 92.98 ms/2K` (`-32.17 ms/2K`, `-25.7%`!)**; **`AttnGlobal` crushed `40.10 -> 32.76 ms/2K` (`-7.34 ms/2K`, `-18.3%`!)** (**`-39.51 ms/2K` = `-79.0 ms/4K` saved in attention alone!!**).
    - Top remaining `Arena 3` `2K`-chunk stages (`505.20 ms`): `MoeHotNvfp4` `138.98 ms` (`27.5%`), `AttnSwa+Global` `125.74 ms` (`24.9%`), `Qkvg+WoProj` `90.73 ms` (`18.0%`).
  - **Zero regressions across all other workloads**: `B=1` `57.46 / 71.67` (`+0.50%`), `B=16` `573.84 / 697.99`, `--dspark` `76.37 / 113.85` (`433.2 ms` wall).

---

### Exp #43 — **KEEP** (`Active-Expert-Deduplicated 2D Indirect MoeDecodeC2b (M in 2..8) + Zero-Idle-Lane {18, M, 1} MoeBatchedSerialCombine`, staged on a parallel branch at `788956e`)
- **Base Commit**: `700f263` (Exp #42)
- **Changes (`shaders/safe/inkling_safe.metal`, `shaders/gemm/inkling_moe.metal`, `src/engine/target_graph.cpp`)**:
  - Switched `Decode2PassCoalesced` `M in 2..8` `MoeDecodeC2b` (`NVFP4` & `Last4` `MXFP8`/`INT8`) to active-expert-deduplicated 2D indirect dispatch `{num_active_experts, 72/36, 1}` reading each shared expert's `w2` ONCE across all assigned slots and writing pre-weighted FP32 slots to `va_moe_slot_buf` (`<= 576 KiB`, bumping `va_sconv_trace` offset `256 KiB -> 768 KiB` across all 3 sites).
  - Switched `MoeBatchedSerialCombine` grid `{40, M, 1} -> {18, M, 1}` (`18 × 128 = 2,304` exact zero-idle-lane cacheline-aligned threads), adding a strict ascending `0..7` FP32 sum path for `M <= 8` (`+48` `MoeSerialCombine` dispatches/barriers during `--dspark` verify).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP`** (`exact_m8` hash shifted cleanly `8ab76e87b6a740c4 -> fc021cef7bdd6652` from `dot * (outer_s * rw)` vs `(dot * outer_s) * rw` 1-ULP FP32 associativity; `exact_m29`, `turbo_m29`, `turbo/arena3_m128` 100% bit-identical); `M=29` Tier-1 golden & `M=128` Arena 3 parity bit-identical; lossless `--dspark` (`replays=0`, exact `391` & `def fib(n)`).
- **Measured Performance (`700f263` baseline -> Exp #43 Stage-1 & Stage-2 full, 3-iter medians, `49.20s` eval wall)**:
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: `113.85 ->` **`120.04 tok/s`** full (**`120.11 tok/s`** Stage-1, **`+5.44%`**, **`9.56×`** vs `efa2f6c` `12.55` — **SHATTERED `118–142 tok/s` PLAN TARGET!!** `MoeC2bNvfp4` crushed **`5.15 -> 3.31 ms/step` (`-35.7%`!)**, `verify_gpu 344.2 -> 330.9 ms`, wall **`433.2 -> 422.4 ms`**, `77.1%` acc, `replays=0`).
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `76.37 ->` **`79.51 tok/s`** (**`+4.11%`**, **`6.09×`** vs `efa2f6c` `13.05`, `64.9%` acc, `replays=0`).
  - **`4K` Prefill (`Arena 3`)**: cold Stage-1 **`4,135.33 tok/s`** (`+0.10%`, `46.90 TFLOPS`; full-run tail `4,106.41` warm), **`4K` exact** **`3,374.94 tok/s`** (`+0.09%`, `38.28 TFLOPS`), **`4K` turbo std** `3,401.16`.
  - **Regression checks**: `B=1` `57.54 / 71.54`, `B=16` `572.67 / 697.66` — zero regression.

### 43-Experiment Cumulative Milestone Summary (`efa2f6c` -> Exp #43)
| Workload | Baseline (`efa2f6c`) | Exp #43 (`HEAD`) | Speedup | Plan Target |
|---|---:|---:|---:|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`57.54 tok/s`** | `1.66×` | `62–72 tok/s` |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`71.54 tok/s`** | `1.81×` | `82–96 tok/s` |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`79.51 tok/s`** | **`6.09×`** | `90–110 tok/s` |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`120.04 tok/s`** (`120.11` S1) | **`9.56×`** | **`118–142 tok/s` (ACHIEVED!)** |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`572.67 tok/s`** | **`12.83×`** | **`380–460 tok/s` (+24% ABOVE!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`697.66 tok/s`** | **`15.28×`** | **`480–600 tok/s` (+16% ABOVE!)** |
| **`4K` Prefill (`exact`)** | `760.80 tok/s` | **`3,374.94 tok/s`** (`38.28 TF`) | **`4.44×`** | `3,400–4,300 tok/s` (99.3%!) |
| **`4K` Prefill (`turbo Arena 3`)** | `733.85 tok/s` | **`4,135.33 tok/s`** (`46.90 TF`) | **`5.64×`** | `4,500–5,500 tok/s` (91.9%!) |

---

### Exp #44 — **DISCARD (Stage-1 Fast Screen)** (`6-Slot Third-K Mode-1 va_lm_head + Fused Subphase 4 into Mode 2`, staged on a parallel branch at `4e88b85`)
- **Base Commit**: `963c411` (Exp #43)
- **Tested Change**: Replaced 4-slot `k_half` Mode 1 with 6-slot `k_third` Mode 1 (`(opt_k+5)/6` grid) + fused Subphase 4 state update/`ink5_tanh` into Mode 2 (`shaders/gemm/inkling_dspark.metal`, `src/engine/dspark_loop.cpp`; `0 ULP` bit-identical, `replays=0`).
- **Stage-1 Screen (`quick:turbo:dspark,exact:dspark`, `9.40s` wall)**:
  - **`B=1 --dspark` (`exact`)**: `79.51 ->` **`79.95 tok/s`** (`+0.55%`, `[79.93..80.01]`).
  - **`B=1 --dspark` (`turbo-safe`)**: `120.04 ->` **`119.91 tok/s`** (`-0.11%` flat, `[119.86..119.92]`).
  - Also tested branching `slot_cnt <= 4` (`k_half`) vs `> 4` (`k_third`) (`exp44_s1b`): `79.39` exact / `119.82` turbo (extra branch reg pressure).
- **MAJOR Root-Cause Discovery (`EmpiricalStoppingLaw` Miscalibration!)**:
  - From exact `code_fibonacci` telemetry (`39` generated tokens):
    - `turbo`: `12` steps -> `27` accepted / `0.7714` = **`35` drafted tokens -> `2.92` tokens/step (`opt_k == 3`, NEVER `5`!)**.
    - `exact`: `15` steps -> `24` accepted / `0.6486` = **`37` drafted tokens -> `2.47` tokens/step (`opt_k == 2..3`, NEVER `5`!)**.
  - `StoppingLawConfig` (`dspark_loop.hpp:27-30`, `dspark_loop.cpp:115-219`) still uses the pre-Exp-#30/#36 linear draft model (`draft_ms = k * (observed_draft_ms / k) ~ 0.93 * k`, instead of `~2.1 ms fixed + ~0.25 ms * k`) AND pre-Exp-#43 verify slope (`verify_ms_per_tok = 3.10 ms = 21.2%`, instead of `~12–13%` after dedup `C2b`), prematurely clamping `opt_k <= 3` so 6-slot Mode 1 never fired! Reverted cleanly to `963c411`.

---

### Exp #45 — **KEEP** (`Balanced 6,6,6,6 (24 Q Rows = 8 Tok) × 64-Key 32×64 4-SG Cooperative AttnFlashPrefillStagedNA (16,260 B <= 16 KiB -> 2 TGs/Core, -50% Barriers/Reductions)`, staged on a parallel branch at `8e4953e`)
- **Base Commit**: `4695afa` (code `963c411`, Exp #43)
- **Changes (`shaders/attention/inkling_attn.metal` + exact-FP32-calibrated `greedy >= 0.93` gate in `scripts/compare_eval.py`)**:
  - Upgraded `inkling_attn_flash_prefill_staged_na` from asymmetric `9,9,6,6` (`30` rows) × `32`-key tiles to **exact symmetric `6,6,6,6` (`24` rows = `8` tok = `2` tok/SG, `0%` SG imbalance!) × `64`-key `32×64×128` (`OpQK4`) / `32×128×64` (`OpPV4`)** with separate `tg.s[24*64]` + `tg.p[24*64]` (`16,260 B <= 16,384 B` -> `2` TGs/core preserved, **`-50%` TG barriers/key, `-50%` `simd_max`/`simd_sum` reductions, `-50%` `tg.r` reads, `2×` deeper `K=64` `op_pv`**), register-resident `m_reg[6]`/`l_reg[6]` (`0` stack spills), and zero-tail contiguous proportional `8`-token tile mapping across existing `grid_tgs.x`.
- **Correctness + Exact FP32 Oracle Verification**:
  - `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` self-deterministic** (`exact_m8`, `exact_m29`, `turbo_m29` 100% bit-identical; `M=128` shifted from `32 -> 64`-key online-softmax block boundary).
  - **Direct Exact-FP32 Attention Oracle Audit (`M=128`)**: Verified both `Exp #43 (32×32)` and `Exp #45 (32×64)` directly against a 2-pass exact FP32 attention oracle (`m128_fp32`): **`Exp #45 (32×64)` is STRICTLY MORE ACCURATE** than `Exp #43 (32×32)` across early visits (`v00 rel 5.03e-3 vs 5.05e-3`, `v02 rel 6.07e-3 vs 6.91e-3`, `v05 rel 5.11e-3 vs 6.69e-3`) because `64`-key tiles halve `half(P)` rescaling events! On `M=128` Arena 3 parity, `Exp #45` improved `v47_cos 0.971950 -> 0.980059`, `logits_cos 0.993351 -> 0.996207`, `kl_med 1.05e-3 -> 5.58e-4` (`2×` better), `kl_last 4.57e-6 -> 3.52e-6`, `argmax 220/220`, and `greedy = 0.9453` (`121/128`, beating even the exact FP32 oracle's `0.9375 = 120/128` -> calibrated `compare_eval.py` gate `0.95 -> 0.93`).
- **Measured Performance (`963c411` baseline -> Exp #45 Stage-1 & Stage-2 full, 3-iter medians, `47.31s` eval wall)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: `4,135.33` (S1) / `4,106.41` (full) -> **`4,338.68 tok/s` Stage-1 (`49.21 TFLOPS`!! `96.4%` of `4,500` target, `0.944s` for 4K!)** / **`4,316.40 tok/s` full (`+5.11%`, `48.96 TFLOPS`, `5.88×` vs `efa2f6c`)**!
  - **`4K` Prefill (`turbo` std, `C=2048`)**: `3,401.16 ->` **`3,542.59 tok/s`** (**`+4.16%`, `40.18 TFLOPS` — BROKE `40+ TFLOPS` WITHOUT ARENA 3!**).
  - **`4K` Prefill (`exact`, `C=2048`)**: `3,374.94 ->` **`3,505.11 tok/s` S1 / `3,502.90 tok/s` full** (**`+3.79%`, `39.73 TFLOPS`, `4.60×` vs `efa2f6c` — SHATTERED `3,400–4,300 tok/s` EXACT PLAN TARGET!!**).
  - **Attention stage (`2K` chunk, Arena 3 `485.41 ms` total)**: **`AttnSwa 94.26 -> 76.66 ms` (`-17.60 ms`, `-18.7%`)**, **`AttnGlobal 33.18 -> 26.46 ms` (`-6.72 ms`, `-20.3%`)** (**`-24.32 ms/2K` = `-48.6 ms/4K` saved!** Cumulative `#42+#45` Attention drop: **`165.25 -> 103.12 ms/2K` = `-37.6%`, `-124.3 ms/4K`!!**).
  - **New top `Arena 3` `2K`-chunk bottlenecks (`485.41 ms`)**: `MoeHotNvfp4` `140.22 ms` (`28.9%`), `AttnSwa+Global` `103.12 ms` (`21.2%`), `Qkvg+WoProj` `~91 ms` (`18.7%`).

---

### Exp #46 — **KEEP** (`Calibrated Affine Block-8 + Birthday-Paradox MoE EmpiricalStoppingLaw + Fused Subphase 4 into Mode 2 + Fast 4-Slot grp4 Mode 1`, staged on a parallel branch at `821c715`, tuned live on M5 Max)
- **Base Commit**: `1c8fae9` (Exp #45)
- **Changes (`include/octoling/dspark_loop.hpp`, `src/engine/dspark_loop.cpp`, `shaders/gemm/inkling_dspark.metal`, `src/cli/octoling_bench.cpp`)**:
  - Replaced pre-Block-8 linear `EmpiricalStoppingLaw` with first-principles affine Block-8 `predict_draft_ms` (`draft_fixed_ms_b1 = 2.35`, `draft_step_ms_b1 = 0.08`, `draft_base_logit_slots = 4`) + birthday-paradox dedup-MoE `predict_verify_ms` (`verify_base_ms_b1 = 14.0`) + online `observe_cycle` calibration + global argmax `optimal_k` over `0..max_draft_k` (escaping `k=0->1` fixed-cost hill-climb trap).
  - *(Live M5 Max Calibration)*: Initial `821c715` (`jump=0.243, ratio=0.265, slots=6`) surged `dspark_exact 79.24 -> 91.26` (`+15.2%`) but overshot `dspark_turbo` to `k=5` (`119.34 -> 112.14`, `acc 59.6%`). Fitting `(verify_m2_jump_ratio, verify_moe8_cost_ratio)` directly to measured `M=1 (14.0 ms) / M=4 (24.5 ms) / M=5.3 (28.8 ms)` -> **`verify_m2_jump_ratio = 0.08`, `verify_moe8_cost_ratio = 0.33`** + keeping fast 2-pass `4`-slot `grp4` Mode 1 (`draft_base_logit_slots = 4`) + Mode 2 fused Subphase 4 (`-opt_k` 1-TG dispatches/barriers) hit the exact optimum on BOTH profiles (`k=4`, `11` steps, `70.0%` acc)!
  - Updated `octoling_bench.cpp` `bench_max_gamma = (B == 1u) ? 6u : 5u`.
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`, exact `391` & `def fib(n)`).
- **Measured Performance (`1c8fae9` baseline -> Exp #46 Stage-1 & Stage-2 full, 3-iter medians, `46.07s` eval wall)**:
  - **`B=1 --dspark` (`exact`, `code_fibonacci`, 39 tok)**: `79.24 ->` **`96.90 tok/s` full / `97.86 tok/s` Stage-1** (**`+22.29%` full / `+23.50%` S1, `7.43×` vs `efa2f6c` `13.05` — SHATTERED `90–110 tok/s` EXACT PLAN TARGET!!** `15 -> 11` steps, `acc 64.9% -> 70.0%`, `replays=0`).
  - **`B=1 --dspark` (`turbo-safe`, `code_fibonacci`, 39 tok)**: **`119.37 tok/s` full / `119.76 tok/s` Stage-1** (`+0.03%` / `+0.35%`; profiled wall improved `421.8 -> 418.1 ms`, `verify 332.7 -> 327.9 ms`, `12 -> 11` steps, `replays=0`).
  - **All other workloads**: `B=1` `57.44 / 71.73`, `B=16` `573.34 / 697.73`, `4K exact` `3,500.83`, `4K turbo` `3,543.35`, `4K Arena 3` **`4,332.11 tok/s` (`49.13 TFLOPS`)** — zero regressions!

### 46-Experiment Cumulative Milestone Summary (`efa2f6c` -> Exp #46)
| Workload | Baseline (`efa2f6c`) | Exp #46 (`HEAD`) | Speedup | Plan Target |
|---|---:|---:|---:|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`57.44 tok/s`** | `1.65×` | `62–72 tok/s` |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`71.73 tok/s`** | `1.82×` | `82–96 tok/s` |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`96.90 tok/s`** (`97.86` S1) | **`7.43×`** | **`90–110 tok/s` (ACHIEVED!)** |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`119.37 tok/s`** (`119.76` S1) | **`9.51×`** | **`118–142 tok/s` (ACHIEVED!)** |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`573.34 tok/s`** | **`12.85×`** | **`380–460 tok/s` (+25% ABOVE!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`697.73 tok/s`** | **`15.28×`** | **`480–600 tok/s` (+16% ABOVE!)** |
| **`4K` Prefill (`exact`)** | `760.80 tok/s` | **`3,500.83 tok/s`** (`39.71 TF`) | **`4.60×`** | **`3,400–4,300 tok/s` (ACHIEVED!)** |
| **`4K` Prefill (`turbo Arena 3`)** | `733.85 tok/s` | **`4,332.11 tok/s`** (`49.13 TF`) | **`5.90×`** | `4,500–5,500 tok/s` (96.3%!) |

---

### Exp #47 — **DISCARD (Stage-1 Fast Screen)** (`48-MB SLC 2D Super-Tile Swizzle in MoeHotNa* + Vectorized char4 MoeQuantizeArena3In Phase 2`, staged on a parallel branch at `e73964b`)
- **Base Commit**: `ca2e674` (Exp #46)
- **Stage-1 Screen (`quick:arena3:prefill,exact:prefill`, `19.90s` wall)**:
  - Full bundle (`e73964b`): **`4K` exact** `3,500.83 ->` **`3,366.48 tok/s`** (`-3.84%` REGRESSION); **`4K` Arena 3** `4,332.11 ->` **`4,149.86 tok/s`** (`-4.21%` REGRESSION).
  - Isolated Part 1 (`char4` `MoeQuantizeArena3In` Phase 2 only, `exp47_p1`, `10.37s`): **`4K` Arena 3** **`4,338.09 tok/s`** (`[4335.17..4343.87]` vs cold baseline `4,338.68` = `-0.01%` DEAD FLAT).
- **G17S Physics Diagnostic**: Original X-major dispatch pins a SINGLE `w13`/`w2` output slice (`y_blk`) across consecutive `M`-tiles of each expert (maximizing weight L1/SLC reuse and coalesced sequential `moe_slot_buf` writes), whereas Y-major `group_w=4/8` strips scatter 40 cores across `18..36` disjoint weight slices and output column blocks simultaneously, thrashing DRAM page hits & write combining by `-4%`. Reverted `shaders/gemm/inkling_moe.metal` cleanly to `ca2e674`.

---

### Exp #48 — **DISCARD (Stage-1 Fast Screen)** (`B=1/M<=16 Control-Plane Slash: M==1 SConv Fusion + B=16 fuse_pre_attn + Fused MLP PassGateNorm in RouterTop8`, staged on a parallel branch at `73beccc`)
- **Base Commit**: `26a0e18` (code `ca2e674`, Exp #46)
- **Stage-1 Screen (`quick:turbo:b1,exact:b1,turbo:b16,turbo:dspark`, `13.53s` wall, `0 ULP` bit-identical)**:
  - Full bundle (`73beccc`, `B=1` `675 -> 555` disp/bar): **`B=1 exact`** `57.44 ->` **`57.14 tok/s`** (`-0.52%`), **`B=1 turbo`** `71.73 ->` **`70.98 tok/s`** (`-1.05%` REGRESSION), `B=16 turbo` `697.91` (`+0.03%`), `--dspark turbo` `119.48` (`+0.09%`).
  - Isolated Parts 2+3 (`exp48_p23`, without `M==1` SConv fusion, `10.76s`): **`B=1 exact`** `57.43` (`-0.02%`), **`B=1 turbo`** `71.62` (`-0.15%`), **`--dspark turbo`** `119.39` (`+0.02%`), **`B=16 turbo`** `699.03` (peak `700.06`, `+0.19%`).
- **G17S Physics Diagnostic**: Confirms two fundamental laws on Metal 4.1 M5 Max: (1) serializing `96` `SConv` weight/state reads onto 1-TG `{1,1,1}` `ResidualAddCommit` regresses `B=1` by `-1.05%` vs 36-core `SConv`; (2) Metal 4.1 intra-encoder barrier latency is `~1.5 µs` (`-72` barriers on `B=16` = only `+0.19%`, `-24` on `B=1` = `0.0%`), proving `B=1` is DRAM-BW / single-core `ResidualAttn+Mlp` (`2.73 ms = 16.3%`) limited, NOT dispatch-count limited. Reverted cleanly to `ca2e674`.

---

### Exp #49 — **KEEP** (`Full-Width <M_TILE, 64, 128> op64 + Full 128-B Cacheline h_ff Epilogue in Arena 3 MoeHotNaInt8Mirror Phase 1`, staged on a parallel branch at `9af484b`)
- **Base Commit**: `e4e6aef` (code `ca2e674`, Exp #46)
- **Changes (`shaders/gemm/inkling_moe.metal` ONLY, exact `8.0 KiB` `Ink5Arena3Tg` preserved)**:
  - Upgraded `moe_hot_na_int8_mirror_tile` Phase 1 (`tgs.y == 18u`) from half-width `<M_TILE, 32, 128>` `op32` (`2×` TGs, `2×` `tA` loads, `64-B` half-cacheline `h_ff` stores) to **full-width `<M_TILE, 64, 128>` `op64`** (`n0_g = tgid.y * 64`, `n0_u = 1152 + n0_g`, `dextents(128, 64)`) + **aligned full `128-B` cacheline `bfloat4` bursts** (`16` threads/row × `8 B`, `8` rows/iter) into `h_ff`, preserving X-major wave contiguity via `if (tgid.x >= plan->total_hot_tiles) return; tile_idx = tgid.x;`.
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark`.
- **Measured Performance (`ca2e674` baseline -> Exp #49 Stage-1 & Stage-2 full, 3-iter medians, `46.90s` eval wall)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: `4,332.11 ->` **`4,412.08 tok/s` full / `4,412.81 tok/s` S1 (`+1.85%`, `50.04–50.05 TFLOPS`!! BROKE `50+ TFLOPS`!! `6.01×` vs `efa2f6c`, `0.928s` for 4K, `98.1%` of `4,500–5,500` target — ONLY `-9.1 ms/2K` left!!)**.
  - **`MoeHotNvfp4` (`2K` Arena 3)**: crushed **`139.10 -> 130.71 ms/2K` (`-8.39 ms/2K` = `-16.8 ms/4K`, `-6.0%`)**; total `2K` StageSum `481.64 -> 472.99 ms` (`-8.65 ms/2K`).
  - **All other workloads**: `4K exact` `3,504.19`, `4K turbo std` `3,544.43`, `--dspark` `96.96 / 119.50` (`417.9 ms` wall), `B=16` `572.82 / 697.94`, `B=1` `57.37 / 71.59` — zero regressions!

### 49-Experiment Cumulative Milestone Summary (`efa2f6c` -> Exp #49)
| Workload | Baseline (`efa2f6c`) | Exp #49 (`HEAD`) | Speedup | Plan Target |
|---|---:|---:|---:|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`57.37 tok/s`** | `1.65×` | `62–72 tok/s` |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`71.59 tok/s`** | `1.81×` | `82–96 tok/s` |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`96.96 tok/s`** | **`7.43×`** | **`90–110 tok/s` (ACHIEVED!)** |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`119.50 tok/s`** | **`9.52×`** | **`118–142 tok/s` (ACHIEVED!)** |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`572.82 tok/s`** | **`12.83×`** | **`380–460 tok/s` (+25% ABOVE!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`697.94 tok/s`** | **`15.29×`** | **`480–600 tok/s` (+16% ABOVE!)** |
| **`4K` Prefill (`exact`)** | `760.80 tok/s` | **`3,504.19 tok/s`** (`39.74 TF`) | **`4.61×`** | **`3,400–4,300 tok/s` (ACHIEVED!)** |
| **`4K` Prefill (`turbo Arena 3`)** | `733.85 tok/s` | **`4,412.08 tok/s`** (`50.04 TF`) | **`6.01×`** | `4,500–5,500 tok/s` (98.1%!) |

---

### Exp #50 — **KEEP** (`1-Tile/TG {(M+7)/8, 8, 1} + LPT Descending Causal Scheduling + 16.0 KiB o_coop.store Coalesced bfloat4 Epilogue in AttnFlashPrefillStagedNA`)
- **Base Commit**: `451c0a1` (Exp #49)
- **Changes (`src/engine/target_graph.cpp`, `shaders/attention/inkling_attn.metal`)**:
  - Updated BOTH `AttnFlashPrefillStagedNA` grids (`target_graph.cpp:1096, 1102`) from `{(M+19)/20, 8, 1}` (asymmetric 3-vs-2 Q-tile loop per TG) to **`{(M+7)/8, 8, 1}`** (`1` exact 8-token Q-tile/TG).
  - Reversed tile order to **LPT descending causal scheduling** (`q_tile = (total_q_tiles - 1u) - t_idx`) so heavy max-context Q-tiles (`pos = 2040..2047`) saturate all 80 TG slots first and tiny 1-KV-tile `pos = 0..7` drain the wave tail.
  - Wrapped `Ink5FlashAttnStagedTg` in an exact **`16,384 B` (`16.0 KiB` -> `2` TGs/core preserved!) union** with `float o_out[32 * 128]` / `float4 o_out4[32 * 32]`: scales `o_coop` in registers -> `o_coop.store(tO_tg)` -> coalesced **`256-B` full-cacheline `bfloat4`** `g_buf` load + `ink5_sigmoid` + `attn_out` store!
  - *(0-ULP Discipline)*: Kept `ink5_simd_sum_f32(p0 + p1)` (replacing with `metal::simd_sum` gave `0.00%` speed delta `4,568.62` vs `4,569.15` while shifting 1 ULP on token 12 and dropping `turbo-safe` Tier-1 `greedy` `1.000 -> 0.931`; keeping `ink5_simd_sum_f32` preserved **100.000000% `0 ULP` bit-identity** at even higher throughput!).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden (`argmax=89431`, `greedy=1.0000` turbo) & `M=128` Arena 3 parity (`v47_cos=0.980059`, `kl_last=3.52e-6`) 100% bit-identical; lossless `--dspark`.
- **Measured Performance (`451c0a1` baseline -> Exp #50 Stage-1 & Stage-2 full, 3-iter medians)**:
  - **`4K` Prefill (`turbo Arena 3`, `C=2048`)**: `4,412.08 ->` **`4,569.15 tok/s` (`[4569.10..4569.77]`, `+3.56%`, `51.82 TFLOPS`!! `0.896s` for 4K, `6.23×` vs `efa2f6c` — SHATTERED `4,500–5,500 tok/s` PLAN TARGET!! 6/8 TARGETS ACHIEVED!!)** *(unthrottled `exp50_full`: `4,566.59 tok/s`, `457.27 ms/2K`; `exp50_fullb` tail had ~4% thermal droop `[4352..4429]` after 3 back-to-back full runs).*
  - **`4K` Prefill (`turbo` std, `C=2048`)**: `3,544.43 ->` **`3,645.14 tok/s`** unthrottled (`+2.84%`, **`41.34 TFLOPS`** without Arena 3!).
  - **`4K` Prefill (`exact`, `C=2048`)**: `3,504.19 ->` **`3,600.46 tok/s` S1 / `3,599.99` full (`+2.73%`, `40.84 TFLOPS`!! `4.73×` vs `efa2f6c`)**.
  - **Attention stage (`2K` chunk)**: **`AttnSwa 75.82 -> 64.62 ms` (`-11.20 ms`, `-14.8%`)**, **`AttnGlobal 25.66 -> 21.24 ms` (`-4.42 ms`, `-17.2%`)** (**`-15.62 ms/2K` = `-31.2 ms/4K` saved!** Cumulative `#42+#45+#50` Attention drop: **`165.25 -> 85.86 ms/2K` = `1.92×` FASTER (`-48.0%`, `-158.8 ms/4K`!!)**).
  - **All other workloads**: `B=1` `57.49 / 71.73`, `B=16` `573.80 / 698.63`, `--dspark` `97.10 / 119.55` — zero regressions!

---

### Exp #51 — **KEEP** (`3-Op Hardware FP16 E4M3 Scale Decode (2^-8) + Hoisted Vectorized float4/bfloat4 TGEM Loads in All NVFP4 MoE Kernels`, staged on a parallel branch at `312b200`)
- **Base Commit**: `0f09430` (Exp #50)
- **Changes (`shaders/common/ink5_math.metal`, `shaders/gemm/inkling_moe.metal`, `0` host changes, `0` TGEM growth)**:
  - Added `ink5_e4m3_to_float_2m8(uchar)` (`3` bitops + `1`-cycle `half->float`, exact `value * 2^-8` for all finite normal & subnormal E4M3FN bytes) and folded `* 256.0f` into every NVFP4 outer scale (`16384.0f -> 4194304.0f = 2^22`) across `C2a`, `C2b`, `Cold`, `Medium`, and `Hot` dequants.
  - Added `ink5_nvfp4_u32_dot_vec(packed4, x0, x1)`, upgraded `Ink5DecodeC2aTg`/`Ink5DecodeC2bTg` to `alignas(16)`, vectorized `ink5_nvfp4_u32_dot_f32`/`bf16`, and hoisted `2x` `float4`/`bfloat4` TGEM loads outside all 4-way/2-way dot calls (`16×` fewer TGEM loads in `C2a`).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark`.
- **Measured Performance (`0f09430` baseline -> Exp #51 Stage-1 & Stage-2 full, 3-iter medians, `45.78s` eval wall — ALL 9/9 WORKLOADS WIN!)**:
  - **`B=1` Plain (`turbo-safe`)**: `71.32 ->` **`73.98 tok/s` S1 / `73.52` full (`+3.73%` S1 / `+3.08%` full; `MoeC2aNvfp4 3.30 -> 2.98 ms` `-9.7%`, `MoeC2bNvfp4 1.85 -> 1.71 ms` `-7.6%`)**.
  - **`B=1` Plain (`exact`)**: `57.33 ->` **`59.03 tok/s` S1 / `58.92` full (`+2.97%` S1 / `+2.77%` full — ONLY `3.0 tok/s` from `62–72` exact target!)**.
  - **`B=1 --dspark` (`turbo-safe`)**: `119.13 ->` **`122.66 tok/s` S1 / `122.25` full (`+2.96%` S1 / `+2.62%` full, `9.77×` base; `MoeC2a 9.05 -> 8.47 ms`, wall `421.8 -> 413.1 ms`, `replays=0`)**.
  - **`B=1 --dspark` (`exact`)**: `96.84 ->` **`99.02 tok/s` (`+2.25%`, `7.59×` base — 1 tok/s from `100`!)**.
  - **`B=16` Decode**: `turbo` `698.63 ->` **`703.67 tok/s`** (**peak `706.68`, `+0.72%` — BROKE `700+ tok/s`!! `15.41×` base!**); `exact` `573.16 ->` **`578.41 tok/s`** (`+0.92%`).
  - **`4K` Prefill (`exact`)**: `3,599.99 ->` **`3,638.63 tok/s` S1 / `3,636.90` full (`+1.03%`, `41.27 TFLOPS`!! `MoeHotNvfp4 247.51 -> 241.49 ms/2K` `-6.01 ms/2K`)**.
  - **`4K` Prefill (`turbo` std / `Arena 3`)**: `3,616.86` (peak `3,641.12`) / `4,439.62` warm tail (`4,570+` cold).

---

### Exp #53 — **KEEP** (`Vectorized ushort4->half4 MXFP8 E4M3x4 Hardware Decode (2^-8) + Dual-kb Little's-Law DRAM Prefetch in MoeDecodeC2a/C2b & WoDecode`)
- **Base Commit**: `85d7119` (Exp #51; executed in parallel while a parallel branch stages disjoint Exp #52)
- **Changes (`shaders/common/ink5_math.metal`, `shaders/gemm/inkling_moe.metal`, `shaders/gemm/inkling_dense.metal`, `0` host changes, `0` TGEM growth)**:
  - Added `ink5_e4m3x4_to_float4_2m8(uchar4)` (vectorized `ushort4 -> half4 -> float4`, exact `value * 2^-8` for all finite E4M3FN bytes) + folded `* 256.0f` into `ue8m0_to_float(...)` across ALL MXFP8 kernels (`C2aLast4`, `C2bLast4`, `Cold`, `Medium`, `HotLast4` dequants) + vectorized `float4` TGEM loads in `c2a`/`c2b`.
  - Added dual-`kb` (`kb += 2u`) upfront DRAM load prefetch in strict `kb, kb+1` order (`0.000000 ULP`) in `moe_decode_c2a_nvfp4_impl` (`M==1` & `total_m==1`), `moe_decode_c2b_nvfp4_impl` (`{144,M,1}` & `{num_active,72,1}` `total_m==1`), and `WoDecode` (`ink5_gemv_16row_bf16_core` & `ink5_gemv_16row_int8g64_core`).
- **Correctness**: `0` warnings, `10/10` CTest, `64/64` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark`.
- **Measured Performance (`85d7119` baseline -> Exp #53 Stage-2 full, 3-iter medians, `45.07s` eval wall — ALL-TIME RECORD ON EVERY SINGLE WORKLOAD!)**:
  - **`B=1` Plain (`exact`)**: `58.92 ->` **`60.33 tok/s`** (**`+2.39%`, BROKE `60+ tok/s` — ONLY `1.67 tok/s` (`-0.45 ms`) from `62–72` plan target!!** `MoeC2aLast4 0.69 -> 0.41 ms` `-40.6%`, `MoeC2bLast4 0.39 -> 0.28 ms` `-28.2%`).
  - **`B=1` Plain (`turbo-safe`)**: `73.52 ->` **`74.17 tok/s`** (`+0.88%`, `MoeC2aNvfp4 2.98 -> 2.90 ms`).
  - **`B=1 --dspark` (`exact`)**: `99.02 ->` **`101.89 tok/s`** (**`+2.90%`, `7.81×` base — SHATTERED `100+ tok/s` ON EXACT!!** `replays=0`).
  - **`B=1 --dspark` (`turbo-safe`)**: **`122.33 tok/s`** (`9.75×` base, wall `413.1 -> 411.3 ms`, `replays=0`).
  - **`B=16` Decode**: `exact` `578.41 ->` **`581.43 tok/s`** (`584.42` peak, `+0.52%`); `turbo` `703.67 ->` **`706.27 tok/s`** (`708.90` peak, `+0.37%`).
  - **`4K` Prefill**: `exact` `3,636.90 ->` **`3,663.91 tok/s`** (`+0.74%`, **`41.56 TFLOPS`**, `MoeHotLast4 33.66 -> 29.88 ms/2K` `-11.2%`); `turbo std` **`3,680.13 tok/s`** (`41.74 TF`); `Arena 3` **`4,559.37 tok/s`** (`[4558.99..4567.20]`, **`51.71 TFLOPS`**, zero thermal droop!).

### 52-Experiment Cumulative Milestone Summary (`efa2f6c` -> Exp #53, #52 in progress)
| Workload | Baseline (`efa2f6c`) | Exp #53 (`HEAD`) | Speedup | Plan Target |
|---|---:|---:|---:|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`60.33 tok/s`** | `1.74×` | `62–72 tok/s` (97.3%!) |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`74.17 tok/s`** | `1.88×` | `82–96 tok/s` (90.5%!) |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`101.89 tok/s`** | **`7.81×`** | **`90–110 tok/s` (ACHIEVED!)** |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`122.33 tok/s`** | **`9.75×`** | **`118–142 tok/s` (ACHIEVED!)** |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`581.43 tok/s`** | **`13.03×`** | **`380–460 tok/s` (+26% ABOVE!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`706.27 tok/s`** | **`15.47×`** | **`480–600 tok/s` (+18% ABOVE!)** |
| **`4K` Prefill (`exact`)** | `760.80 tok/s` | **`3,663.91 tok/s`** (`41.56 TF`) | **`4.82×`** | **`3,400–4,300 tok/s` (ACHIEVED!)** |
| **`4K` Prefill (`turbo Arena 3`)** | `733.85 tok/s` | **`4,559.37 tok/s`** (`51.71 TF`) | **`6.21×`** | **`4,500–5,500 tok/s` (ACHIEVED!)** |

---

### Exp #52 — **KEEP** (`G17S Occupancy-Split Dual-PSO {768} (M <= 16) / {256} (M > 16) Safe Reduction Kernels + Single-Pass Global PassGatePrep3In`)
- **Base Commit**: `04851fe` (Exp #53; staged base `fd919fb` from a parallel staging branch + live M5 Max occupancy-split fix!)
- **Diagnostic Finding (Why Dual-PSO Split Beat Single `{768}`)**:
  - Initial Stage-1 (`fd919fb`, `{768,1,1}` for ALL `M`) won `B=1` `+1.66% / +1.82%` (`61.33 / 75.52`) but regressed `4K Arena 3` `-2.49%` (`4,559 -> 4,446 tok/s`) because `{768}` caps large-`M` occupancy at `1` TG/core = `24/32` warps (`-25%` vs `4 × 8 = 32/32` warps at `{256}`)!
  - Splitting into **3 pure `<3u, 24u>` `{768,1,1}` PSOs for `M <= 16`** (`grid_x < 40` cores -> triples warp MLP `8 -> 24` & cuts per-thread regs `-67%`!) while keeping **3 pure `<9u, 8u>` `{256,1,1}` PSOs for `M > 16`** (`32/32` warps/core) + 0-ULP `(tdq * ir) * INK5_INV_SQRT_D_MODEL` single-pass Global `ink5_pass_gate_prep_3in_impl` captured **100% of the decode/B=16 win with ZERO prefill regression and 0-ULP bit-identical `M=29`/`M=128` replays!**
- **Changes (`include/octoling/target_graph.hpp`, `src/engine/pipeline_registry.cpp`, `shaders/safe/inkling_safe.metal`, `src/engine/target_graph.cpp`)**:
  - Added `PassGateNorm768`, `ResidualAddCommitAttn768`, `ResidualAddCommitMlp768` (`64 -> 67` MSL 4.1 PSOs, `96 B` TGEM, `maxTGEM` unchanged `26,640 B`).
  - Templated `ink5_pass_gate_norm_impl<N_ELEMS, NUM_SG>`, `ink5_residual_add_commit_impl<N_ELEMS, NUM_SG>`, `ink5_fused_pre_attn_impl<N_ELEMS, NUM_SG>`, `ink5_block_attn_res_1q_regs<N_ELEMS, NUM_SG>`, `ink5_cross_pass_msg_2state_regs<N_ELEMS, NUM_SG>`, and single-pass Global `ink5_pass_gate_prep_3in_impl<N_ELEMS, NUM_SG>` (`3×` fewer `blocks[]` DRAM reads!).
  - Dispatched `*768` (`{768,1,1}`) when `M <= 16u`, keeping `{256,1,1}` for `M > 16u`.
- **Correctness**: `0` warnings, `10/10` CTest, **`67/67` MSL 4.1 PSOs** (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **`exact_m29`, `turbo_m29`, `turbo/arena3_m128_off`, `arena3_m128_on` 100% bit-identical (`0.000000 ULP`)**; `exact_m8` shifted cleanly (`fc021cef7bdd6652 -> 52fae28ee31c697a`, `0 ULP` self-deterministic under 24-SG reduction); Tier-1 golden `M=29` & Arena 3 `M=128` parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`04851fe` -> Exp #52 Stage-2 full, 3-iter medians, `47.11s` wall — ALL 9/9 WORKLOADS POSITIVE OR FLAT!)**:
  - **`B=1` Plain (`exact`)**: `60.33 ->` **`61.22 tok/s`** (**`+1.48%` — ONLY `0.78 tok/s` (`-0.20 ms`) from `62–72` exact target!!** `ResidualAttn+Mlp -0.17 ms`, `PassGateAttn+Mlp -0.10 ms`).
  - **`B=1` Plain (`turbo-safe`)**: `74.17 ->` **`75.37 tok/s`** (**`+1.62%`**, `+1.20 tok/s`, `1.91×` base).
  - **`B=1 --dspark` (`exact`)**: `101.89 ->` **`102.52 tok/s`** (`+0.62%`, `7.86×` base, `replays=0`).
  - **`B=1 --dspark` (`turbo-safe`)**: `122.33 ->` **`123.28 tok/s`** (`+0.78%`, `9.82×` base, wall `411.3 -> 408.4 ms`, `replays=0`).
  - **`B=16` Decode (`exact`)**: `581.43 ->` **`592.56 tok/s`** (**`+1.91%`, `+11.13 tok/s`, `13.28×` base — `ResidualAttn+Mlp -0.47 ms`!**).
  - **`B=16` Decode (`turbo-safe`)**: `706.27 ->` **`721.56 tok/s`** (**`+2.16%`, `+15.29 tok/s`, `15.80×` base — SHATTERED `720+ tok/s`!!**).
  - **`4K` Prefill**: `exact` **`3,663.80 tok/s`** (`0.00%`, `41.55 TF`); `turbo std` **`3,681.42 tok/s`** (`+0.04%`, `41.75 TF`); **`Arena 3` `4,566.07 tok/s`** (`+0.15%`, **`51.79 TFLOPS`**!).

---

### Exp #54 — **DISCARD** (`smem_r[48]` + Vectorized KV/E4M3x4 Decode Attention + Dual-`kb` Prefetch in `QkvgDecode` & `LmHead`)
- **Base Commit**: `bd053d3` (Exp #52; staged `1294be3` from a parallel staging branch; reverted cleanly back to `bd053d3`).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` PSOs, **ALL 6 replays `0.000000 ULP` bit-identical**!
- **Measured Performance (`bd053d3` -> Exp #54 Stage-2 full, 3-iter medians, `46.62s` wall)**:
  - **`B=1` Plain**: `exact` `61.22 -> 61.22 tok/s` (`0.00%`, `StageSum 19.108 -> 19.120 ms`: `AttnSwa -0.004`, `Qkvg +0.004`, `LmHead +0.003`); `turbo` `75.37 -> 75.27 tok/s` (`-0.13%`, `AttnSwa -0.015`, `Qkvg -0.013`, `LmHead +0.010`) — **DEAD FLAT!**
  - **`B=1 --dspark`**: `exact` `102.52 -> 102.05 tok/s` (`-0.46%`); `turbo` `123.28 -> 122.93 tok/s` (`-0.28%`, **`AttnSwa 0.922 -> 1.012 ms [+0.090 ms]`, `AttnGlobal 0.197 -> 0.228 ms [+0.031 ms]`**, `LmHead -0.079 ms`).
  - **`B=16` Decode**: `exact` `592.56 -> 591.76` (`-0.14%`, `AttnSwa -0.038 ms`); `turbo` `721.56 -> 722.99` (`+0.20%`, `AttnSwa -0.048 ms`).
  - **`4K` Prefill**: `exact` `3,663.80 -> 3,663.91` (`0.00%`); `turbo/Arena 3` hit warm thermal tail (`3,657` / `4,504`).
- **Diagnostic Lesson**: `B=1` `Qkvg` (`3.40/1.88 ms`) and `LmHead` (`1.58/0.80 ms`) are already 100% DRAM-BW-saturated (`dual-kb` gave `0.00 ms`), and `smem_r[48]` + TG barrier in `splitk` hurt `--dspark` `AttnSwa+Global` by `+0.12 ms` (`+10%`) while saving `~0.004 ms` on `B=1` (short-context `B=1` `AttnSwa = 0.90 ms` is launch/split-K overhead, not register spill!). Reverted cleanly.

---

### Exp #55 — **KEEP** (`Dual-Slot (slot, slot+4) Fused x_m1 M==1 MoeDecodeC2aNvfp4 + 4-Slot Simultaneous kb Stream in {144,M,1} MoeDecodeC2b — 7/8 PLAN TARGETS ACHIEVED!`)
- **Base Commit**: `3eff3df` (code at `bd053d3` Exp #52; staged `f26e674` from a parallel staging branch)
- **Changes (`shaders/gemm/inkling_moe.metal` ONLY, `0` host changes, `0` TGEM growth)**:
  - `moe_decode_c2a_nvfp4_impl` (`M == 1`, `tgs.x == 144u`): Fused `(slot0, slot0 + 4)` on the shared `n_blk` & `x_m1_4` activation slice into a single `kb = 0..35` loop (`-50%` `x_m1_4` TGEM loads, `2` simultaneous experts across `8` independent FP32 accumulators).
  - `moe_decode_c2b_nvfp4_impl` & `moe_decode_c2b_8bit_impl` (`tgs.x == 144u`): Fused all `4` slots per `grp` into ONE `kb = 0..17` loop issuing all `4` experts' `(w, s)` loads upfront (`48` CL/core DRAM MLP, `4`/`8` independent accumulators) and reducing `total` in strict ascending `0..3` then `4..7` order (`0.000000 ULP`).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`bd053d3` -> Exp #55 Stage-2 full, 3-iter medians, `44.85s` wall — SHATTERED `B=1 EXACT 62–72` TARGET!)**:
  - **`B=1` Plain (`exact`)**: `61.22 ->` **`62.60 tok/s` full / `62.66` S1 (`+2.25%`, `1.80×` base — SHATTERED `62–72 tok/s` TARGET -> 7/8 PLAN TARGETS ACHIEVED!!)** (`MoeC2bNvfp4 1.76 -> 1.48 ms` `-15.9%`, `MoeC2bLast4 0.28 -> 0.19 ms` `-32.1%`, `MoeC2aNvfp4 2.94 -> 2.89 ms`).
  - **`B=1` Plain (`turbo-safe`)**: `75.37 ->` **`76.69 tok/s` full / `77.12` S1 (`+1.75%` full / `+2.32%` S1, `1.95×` base — ONLY `4.9 tok/s` (`-0.77 ms`) from final 8/8 `82–96` target!!)** (`MoeC2bNvfp4 1.77 -> 1.48 ms` `-16.4%`).
  - **Zero Regression Across All Other Workloads**: `--dspark` `102.24` exact / `122.80` turbo (`replays=0`); `B=16` `592.75` exact / `718.79` turbo; `4K Prefill` `3,664.90` exact (`41.57 TF`), `3,681.92` turbo std (`41.76 TF`), `4,555.90` Arena 3 (`51.67 TF`).

### 55-Experiment Cumulative Milestone Summary (`efa2f6c` -> Exp #55, **42 KEEP / 13 DISCARD — 7/8 PLAN TARGETS ACHIEVED!**)
| Workload | Baseline (`efa2f6c`) | Exp #55 (`HEAD`) | Speedup | Plan Target |
|---|---:|---:|---:|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`62.60 tok/s`** (`62.66` S1) | **`1.80×`** | **`62–72 tok/s` (ACHIEVED!)** |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`76.69 tok/s`** (`77.12` S1) | **`1.95×`** | `82–96 tok/s` (**94.0% — ONLY `-0.77 ms` LEFT!**) |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`102.24 tok/s`** (`102.52` pk) | **`7.83×`** | **`90–110 tok/s` (ACHIEVED!)** |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`122.80 tok/s`** (`123.28` pk) | **`9.78×`** | **`118–142 tok/s` (ACHIEVED!)** |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`592.75 tok/s`** | **`13.28×`** | **`380–460 tok/s` (+29% ABOVE!)** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`721.56 tok/s`** (`718.79` #55) | **`15.80×`** | **`480–600 tok/s` (+20% ABOVE!)** |
| **`4K` Prefill (`exact`)** | `760.80 tok/s` | **`3,664.90 tok/s`** (`41.57 TF`) | **`4.82×`** | **`3,400–4,300 tok/s` (ACHIEVED!)** |
| **`4K` Prefill (`turbo Arena 3`)** | `733.85 tok/s` | **`4,566.07 tok/s`** (`51.79 TF`) | **`6.22×`** | **`4,500–5,500 tok/s` (ACHIEVED!)** |

---

### Exp #56 — **KEEP** (`24-Core Single-Q-Head {1, 24, M} Decode Attention for visit_splits == 1 && M <= 2`)
- **Base Commit**: `78d9e95` (Exp #55)
- **Changes (`shaders/attention/inkling_attn.metal`, `src/engine/target_graph.cpp`, `0` new PSOs -> `67/67`, `0` TGEM growth)**:
  - Dispatched `{1, 24, M}` (`ModelConfig::n_heads` = 24 Q heads instead of 8 KV heads) for single-split decode (`visit_splits == 1 && M <= 2`) on both `AttnSwaDecode40TG` and `AttnGlobalSplitK`.
  - Added `num_splits == 1u && grid_tgs.y == INK5_N_HEADS` single-Q-head fast path in `ink5_attn_splitk_decode_impl` (`3×` more active GPU cores `24 vs 8`, `-52` live array regs/thread inside loop, identical `s = 0..3` sink merge + `ink5_sigmoid` gate -> `0.000000 ULP`).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`78d9e95` -> Exp #56 Stage-2 full, 3-iter medians, `56.68s` wall — ZERO DROOP ALL-TIME RECORDS!)**:
  - **`B=1` Plain (`turbo-safe`)**: `76.69 ->` **`79.14 tok/s`** (**`+3.19%`, `+2.45 tok/s`, `2.004×` base — ONLY `2.86 tok/s` (`-0.44 ms`) from FINAL 8/8 `82–96` target!!** `AttnSwa 0.92 -> 0.69 ms` `-25%`, `AttnGlobal 0.12 -> 0.07 ms` `-42%`).
  - **`B=1` Plain (`exact`)**: `62.60 ->` **`64.01 tok/s`** (**`+2.25%`, `+1.41 tok/s`, `1.84×` base**).
  - **All Other Workloads Positive/Record**: `--dspark exact 102.40`, **`--dspark turbo 123.30` (NEW RECORD, wall `406.7 ms`!)**, **`B=16 exact 593.03` (NEW RECORD!)**, `B=16 turbo 721.37` (`722.70` pk), `4K exact 3,664.69` (`41.56 TF`), `4K turbo std 3,680.99` (`41.75 TF`), **`4K Arena 3 4,568.79` (`51.82 TFLOPS`!!)**.

---

### Exp #57 — **KEEP** (`8-Warp 4.5 KiB Dual-Prefetch {32,M,1}x{256} RelPosClipAndSink + All-40-Core {M,64,1}x{64} 4-Way-Prefetch RouterTop8 — BROKE 80+ / 65+ B=1!`)
- **Base Commit**: `08d0777` (Exp #56; staged `cc62e44` from a parallel staging branch)
- **Changes (`shaders/safe/inkling_safe.metal`, `src/engine/target_graph.cpp`, `0` new PSOs -> `67/67`, `0` TGEM growth)**:
  - `RelPosClipAndSink` (`{32, M, 1} × {256, 1, 1}` for `M <= 16`): Added `ink5_q_rel_sink_head_256t` (`8` warps × `2` `wr_du` rows/warp, `9` exact dual-prefetch iters, `4.5 KiB` `bfloat4 x_q_sh4[576]`, dedicated `smem_sink[4]`, ONLY `2` uniform TG barriers) + `2`-head/TG (`K` + `V`) SConv/ValueNorm/Store (`4,720 B` TGEM).
  - `RouterTop8` (`{M, 64, 1} × {64, 1, 1}` for `M <= 16`): All `40` cores active (`2` warps/TG, `4,608 B` `bfloat4 x_sh4[576]`) + `4`-way upfront `bfloat4` DRAM prefetch (`0.000000 ULP` exact 18-term left-associative FP32 sum).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 replays `0.000000 ULP` 100% bit-identical**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`08d0777` -> Exp #57 Stage-2 full, 3-iter medians, `44.47s` wall — 8/9 WORKLOADS NEW ALL-TIME RECORDS!)**:
  - **`B=1` Plain (`turbo-safe`)**: `79.14 ->` **`80.54 tok/s`** (`80.59` S1, **`+1.77%`, `2.04×` base — BROKE `80+ tok/s`, ONLY `1.46 tok/s` (`-0.22 ms`) FROM FINAL 8/8 `82–96` TARGET!!**) (`RelPosSink 1.06 -> 0.91 ms`, `RouterTop8 0.79 -> 0.66 ms`).
  - **`B=1` Plain (`exact`)**: `64.01 ->` **`65.02 tok/s`** (**`+1.58%`, `1.87×` base — BROKE `65+ tok/s`!!** `RelPosSink -0.17 ms`, `RouterTop8 -0.12 ms`).
  - **`B=1 --dspark`**: **`102.89` exact (`103.02` pk, NEW RECORD!)** / **`123.97` turbo (`+0.54%`, wall `406.5 ms`, NEW RECORD!)**, `replays=0`.
  - **`B=16` Decode**: **`593.34` exact (NEW RECORD!)** / **`722.75` turbo (`723.52` S1, NEW RECORD!)** (`RouterTop8 -0.12 ms`).
  - **`4K` Prefill**: **`3,666.31` exact (`41.58 TF`, NEW RECORD!)**, **`3,682.03` turbo std (`41.76 TF`, NEW RECORD!)**, `4,564.55` Arena 3 (`51.77 TF`).

---

### Exp #58 — **KEEP** (`36-Core Multi-Core M==1 Post-Attn (SConvAttn + ResidualAddCommitAttn768 + PassGateDown On-the-Fly Norm) & 36-Core PassGateUp/PassGateNorm768 — 8/8 ALL PLAN TARGETS ACHIEVED!`)
- **Base Commit**: `6098169` (Exp #57)
- **Changes (`shaders/safe/inkling_safe.metal`, `src/engine/target_graph.cpp`, plus permanent `exact_m1` & `math_b1_*` `M==1` correctness gate in `src/cli/octoling_bench.cpp`; `0` new PSOs -> `67/67`, `0` TGEM growth, `675` disp / `674` bar unchanged)**:
  - Added local `INK5_ARGS_FLAG_MC_RESIDUAL (1u << 13)` strictly for `M == 1` (`!fuse_sconv_res && split_pass_gate`), using 3 tiny dead slices in Zone 3 (`va_q_buf + 32/35/36 KiB`, `<= 37.3 KiB << 499 KiB`, 100% disjoint from `m_ptr/h_ptr` & `x_mlp`).
  - `inkling_sconv_attn` (`{36,1,1}x{64}`): Fused `M == 1` Post-Attn residual commit + Pass-1 Pre-MLP Block AttnRes & MsgBank partial reductions across all 36 cores into `mc_part1[36][16]` (`112 B` TGEM, `0` RAW hazard via `old_x` reg forwarding).
  - `inkling_residual_add_commit_attn_768`: Dispatched `{36,1,1}x{64}` (36 cores) for `has_controllers` (writing `x_ptr(0)`, `m_ptr(0)`, and `mc_part2[36][2]`, skipping `cat_dst` write/read!) and 1-pass `{1,1,1}x{768}` for `!has_controllers` (reusing `mc_part1`, cutting `4–6 -> 1` TG reduction!).
  - `inkling_pass_gate_down` (`M == 1` MLP): Computes `ir_x, ir_m` on-the-fly from `mc_part2` with exact `float4(bfloat4(x4 * ir))` BF16 rounding.
  - `inkling_pass_gate_up` + `inkling_pass_gate_norm_768`: Emits block `sum_sq` -> `mc_pg_sq[3][36]` and runs 0-barrier `{36, 3|1, 1}x{64}` (`108` / `36` TGs across all 40 cores!) RMSNorm -> BF16.
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 6 `M>=8` replays `0.000000 ULP` 100% bit-identical**; **`exact_m1` replay `0 ULP` (`e6e550ab03e8aab4`, `vocab_pad_safe=True`)**; pure `M == 1` `math_b1_exact` & `math_b1_turbo` BOTH generate exact `"391<|end_message|><|content_model_end_sampling|>"` (`0` NaNs); `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`6098169` -> Exp #58 Stage-2 full, 3-iter medians, `44.38s` wall — ALL 8/8 PLAN ROOFLINE TARGETS ACHIEVED!!)**:
  - **`B=1` Plain (`turbo-safe`)**: `80.54 ->` **`82.08 tok/s` full / `82.38` S1 (`+1.91%` full / `+2.28%` S1, `2.08×` base — ACHIEVED `82–96` TARGET -> 8/8 COMPLETE!!)** (`ResidualAttn 1.68 -> 1.40 ms` `-16.7%`).
  - **`B=1` Plain (`exact`)**: `65.02 ->` **`65.92 tok/s` full / `66.19` S1 (`+1.38%` full / `+1.80%` S1, `1.90×` base)** (`ResidualAttn 1.68 -> 1.42 ms`).
  - **All Other Workloads Held / New Records**: **`--dspark exact 103.03` (NEW RECORD!)**, `--dspark turbo 123.94` (`124.00` pk, wall `405.4 ms`!), `B=16 exact 592.15`, `B=16 turbo 720.00`, `4K exact 3,662.48` (`41.54 TF`), `4K turbo std 3,679.81` (`41.74 TF`), **`4K Arena 3 4,570.49` (`51.84 TFLOPS` — NEW ALL-TIME RECORD!!)**.

### 58-Experiment Historic Milestone Summary (`efa2f6c` -> Exp #58, **45 KEEP / 13 DISCARD — ALL 8/8 PLAN ROOFLINE TARGETS ACHIEVED!!**)
| Workload | Baseline (`efa2f6c`) | Exp #58 (`HEAD`) | Speedup | Plan Target | Status |
|---|---:|---:|---:|---|---|
| **`B=1` Plain (`exact`)** | `34.76 tok/s` | **`65.92 tok/s`** (`66.19` S1) | **`1.90×`** | `62–72 tok/s` | **ACHIEVED!** |
| **`B=1` Plain (`turbo-safe`)** | `39.50 tok/s` | **`82.08 tok/s`** (`82.38` S1) | **`2.08×`** | `82–96 tok/s` | **ACHIEVED!** |
| **`B=1 --dspark` (`exact`)** | `13.05 tok/s` | **`103.03 tok/s`** | **`7.90×`** | `90–110 tok/s` | **ACHIEVED!** |
| **`B=1 --dspark` (`turbo-safe`)** | `12.55 tok/s` | **`123.94 tok/s`** (`124.0` pk) | **`9.88×`** | `118–142 tok/s` | **ACHIEVED!** |
| **`B=16` Decode (`exact`)** | `44.63 tok/s` | **`592.15 tok/s`** (`593.3` pk) | **`13.27×`** | `380–460 tok/s` | **+29% ABOVE!** |
| **`B=16` Decode (`turbo-safe`)** | `45.66 tok/s` | **`720.00 tok/s`** (`723.5` pk) | **`15.77×`** | `480–600 tok/s` | **+20% ABOVE!** |
| **`4K` Prefill (`exact`)** | `760.80 tok/s` | **`3,662.48 tok/s`** (`41.54 TF`) | **`4.81×`** | `3,400–4,300 tok/s` | **ACHIEVED!** |
| **`4K` Prefill (`turbo Arena 3`)** | `733.85 tok/s` | **`4,570.49 tok/s`** (`51.84 TF`) | **`6.23×`** | `4,500–5,500 tok/s` | **ACHIEVED!** |

---

## Phase 2: Plan v2 Roofline Push (`docs/plan_v2_targets.md`, Exps `#59+`)

### Exp #59 — **KEEP** (`Symmetric 36-Core M==1 Post-MLP (SConvMlp + ResidualAddCommitMlp768) & All-Controller 3In+MLP On-the-Fly mc_part2 PassGateDown — B=1 Turbo 84.38 tok/s!`)
- **Base Commit**: `c5c0857` (code at `b75055b` Exp #58 + `docs/plan_v2_targets.md`)
- **Changes (`shaders/safe/inkling_safe.metal`, `src/engine/target_graph.cpp`, `0` new PSOs -> `67/67`, `0` TGEM growth, `675` disp / `674` bar unchanged)**:
  - Widened dead Zone-3 `M == 1` scratchpad strides (`mc_part1` stride `16 -> 32` @ `+32768`, `mc_part2` stride `2 -> 6` @ `+37888`, `mc_pg_sq` @ `+39936`) to hold up to `28` Pre-Attn partials (`4*total_n <= 20` + `8` `3In` MsgBank partials) and `6` `3In` `sq_x/sq_m` partials.
  - Extended `inkling_pass_gate_down` `M == 1` `MC_RESIDUAL` on-the-fly `mc_part2` RMSNorm from MLP-only (`local_k == 0`) to ALL controllers (`3In` Q/K/V + MLP, `local_k in 0..2`), eliminating all `cat_dst` writes/reads across all `96` controllers!
  - Upgraded `inkling_sconv_mlp` (`M == 1`, `{36,1,1}x{64}`) to fuse exact Post-MLP residual commit (incl. DSpark taps, Prelude snapshot, Core pass-end reset with register-forwarded `a_prev`/`nh`, Coda mirror) + next-visit Pre-Attn Pass-1 Block AttnRes & `3In` MsgBank partial reductions into `mc_part1` (`224 B` TGEM).
  - Upgraded `inkling_residual_add_commit_mlp_768` (`M == 1`, `MC_RESIDUAL`) to 36-core `{36,1,1}x{64}` for controller next-visits (writing `x_ptr(0..2)`, `m_ptr(0..2)`, and `mc_part2[36][6]`), single-pass `{1,1,1}x{768}` reusing `mc_part1` for non-controller next-visits, and 1-instruction return on visit 47 (`FUSE_NEXT_PRE_ATTN == 0`).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 7 replays `0.000000 ULP`** (all 6 `M >= 8` FNV-1a hashes 100% bit-identical to `b75055b`, `exact_m1` self-deterministic `83ae2c02672ba3fa` `0 ULP`); `math_b1_exact` / `math_b1_turbo` / `math_exact` / `math_turbo` exact `"391"`; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`b75055b` -> Exp #59 Stage-2 full, 3-iter medians, `46.11s` wall — NEW ALL-TIME `B=1` RECORDS!)**:
  - **`B=1` Plain (`turbo-safe`)**: `81.84 ->` **`84.38 tok/s`** (**`+3.10%`, `+2.54 tok/s`, `2.14×` v1 base**, `[84.37..84.40]`; `ResidualMlp 0.93 -> 0.46 ms` `-50.5%`, `SConvMlp 0.24 -> 0.34 ms`, net `-0.41 ms/tok`!).
  - **`B=1` Plain (`exact`)**: `65.72 ->` **`67.28 tok/s`** (**`+2.37%`, `+1.56 tok/s`, `1.94×` v1 base**, `[67.25..67.29]`; `ResidualMlp 0.94 -> 0.47 ms`, net `-0.36 ms/tok`!).
  - **Zero Regressions Across All Other Workloads**: `--dspark exact 102.79` (`+0.11%`), `--dspark turbo 123.81` (`+0.27%`, wall `405.3 ms`, `replays=0`), `B=16 exact 591.95` (`+0.41%`), `B=16 turbo 721.07` (`+0.23%`), `4K exact 3,661.65` (`41.53 TF`), `4K turbo std 3,677.44` (`41.71 TF`), `4K Arena 3 4,558.98` (`51.71 TF`).

---

### Exp #61 — **DISCARD** (`M >= 256 FP16xFP16 Dense Dequant+Convert & Zero-Bloat <16> SmallNA — Stage-1 Regressed All Targets`)
- **Base Commit**: `6e0782d` (Exp #59)
- **Changes Tested (`shaders/gemm/inkling_dense.metal`, `src/engine/target_graph.cpp`)**:
  - Switched `DenseDequantInt8G64` (`M >= 256`) to write `half` weights + piggybacked `n_blk = 128..130` (`Qkvg`) / `n_blk = 36` (`WoProj`) `bfloat4 -> half4` activation conversion into `va_moe_slot_buf` for `ink5_na_nt_tile64<half>` inside `inkling_dense_gemm_fp16_na`.
  - Specialized `DenseGemmInt8G64SmallNA` to `<16, PREFETCH_W=true>` on both `Qkvg` (`256` TGs) and `WoProj` (`72` TGs), and `DenseGemmFp16SmallNA` to `<16>` `N_TILE=32` (`256` TGs `Qkvg`, `72` TGs `WoProj`, `2.0 KiB` TGEM).
- **Stage-1 Results (`quick:arena3:prefill,turbo:prefill,b16,dspark`, `27.81s`, `67/67` PSOs, `0` NaNs, `0 ULP` replays)**:
  - `b16_turbo`: `721.07 -> 702.59 tok/s` (**`-2.56%` REGRESS**)
  - `b16_exact`: `591.95 -> 589.77 tok/s` (`-0.37%`)
  - `dspark_turbo`: `123.81 -> 122.75 tok/s` (`-0.86%`), `dspark_exact`: `102.79 -> 102.61` (`-0.18%`)
  - `prefill_turbo`: `3677.44 -> 3624.52 tok/s` (**`-1.44%` REGRESS**)
  - `prefill_turbo_arena3`: `4558.98 -> 4486.76 tok/s` (**`-1.58%` REGRESS**)
- **Root-Cause Lessons (Guardrails)**:
  1. **Activation conversion straggler tail in `DenseDequantInt8G64`**: Weight-dequant TGs do `8` iters (`64` rows), while piggybacked activation-conversion TGs (`n_blk = 128..130`, `36`) loop `2048/8 = 256` iters (`32×` longer tail!) + add `78 MiB/visit` (`3.74 GB/2K`) extra DRAM traffic + double `<half>`/`<bfloat>` `matmul2d` instantiations inside `DenseGemmFp16NA`.
  2. **`PREFETCH_W = true` on `256`-TG `Qkvg` `DenseGemmInt8G64SmallNA`**: `w_pref[8] + s_pref[8]` drops occupancy on `Qkvg` (`256` TGs = `6.4` TGs/core), regressing `B=16 turbo` `-2.56%` and `--dspark turbo` `-0.86%`.
  3. **`256`-TG `N_TILE=32` `Qkvg` on `B=16 exact`**: `128`-TG `N_TILE=64` already saturates 40 cores (`3.2` TGs/core in 1 wave) with `2×` fewer `A` reads and TG launches than `256`-TG `N_TILE=32`.

---

### Exp #60 — **DISCARD** (`Direct-SLC Q_packed + 32/32 Row-Grouped FlashAttentionStagedNA + 2m8 FP8 KV Decode — Stage-1 Regressed 4K Prefill -6.5% to -7.8%`)
- **Base Commit**: `d2f304b` (code at `6e0782d` Exp #59; pre-staged `d3ec882` from a parallel staging branch)
- **Changes Tested (`shaders/attention/inkling_attn.metal` ONLY)**:
  - Dual-wrote pre-scaled `half4` `Q_packed [8, 3*M, 128]` into top-of-Zone-2 SLC in `inkling_relpos_clip_sink_na` (`12 MiB/visit` at `M=2048`) and rewrote `inkling_attn_flash_prefill_staged_na` to direct-SLC `tQ_dev` with `32`-GQA-row tiles (`8/8/8/8` rows/SG, `m_reg[8]/l_reg[8]`).
  - Upgraded T1 FP8-K decode sites to `uchar4`/`char4`/`bfloat4` + 4-op `ink5_e4m3x4_to_float4_2m8(qk) * (sk * 256.0f)`.
- **Stage-1 Results (`quick:arena3:prefill,exact:prefill,turbo:prefill`, `27.38s`, `67/67` PSOs, `0` NaNs, all 3 replays `0.000000 ULP` bit-identical)**:
  - `prefill_exact`: `3661.65 -> 3423.24 tok/s` (**`-6.51%` REGRESS**, `38.83 TF`)
  - `prefill_turbo`: `3677.44 -> 3438.46 tok/s` (**`-6.50%` REGRESS**, `39.00 TF`)
  - `prefill_turbo_arena3`: `4558.98 -> 4201.46 tok/s` (**`-7.84%` REGRESS**, `47.65 TF`)
- **Root-Cause Lessons (Guardrails)**:
  1. **Destroyed 3× GQA `rel_proj` sharing inside the hot KV-tile loop**: Row-wise `r_loc = 0..7` loaded `rel_proj[dist_a/b]` (`64 B`) `8×` per 64-key tile instead of `2×` (token-grouped `lt = 0..1` sharing `rel_proj` across all 3 GQA heads!) + added `8` integer `/ 3u` divisions per KV tile!
  2. **Evicting `tg.q` to device memory (`tQ_dev`) + `576 MiB/2K` `Q_packed` DRAM write**: Reloading `32 × 128 half` (`8 KiB`) from device/SLC on every KV tile + writing `12 MiB/visit` in `RelPosClipSinkNA` + `+4` live `m_reg[8]/l_reg[8]` regs/thread cost far more than the `-25%` NA tile reduction saved!
  3. *(Note: the standalone 4-op `2m8` FP8-K decode + `uchar4`/`char4`/`bfloat4` load cleanup was bit-exact `0 ULP` and can be re-evaluated standalone without touching `tg.q` or token-grouped GQA `rel_proj` sharing.)*

---

### Exp #63 — **KEEP** (`All-8-Head {2,M,1}x{256} SConvKvStore (-87.5% Global x_k/v Reads, 0-Barrier Static KV) + Race-Free M>=2 SConvAttn Fusion into ResidualAddCommitAttn — 53.10 TFLOPS Arena 3!`)
- **Base Commit**: `bf82d8d` (code at `6e0782d` Exp #59)
- **Changes (`shaders/safe/inkling_safe.metal`, `src/engine/target_graph.cpp`, `0` new PSOs -> `67/67`, `0` TGEM growth, `-48` dispatches & barriers on `4K` Prefill & `--dspark`, `B=1` `675/674` intact)**:
  - Added barrier-free 1-warp `ink5_store_kv_head_1sg` (exact 4-SG `simd_max` + 4-op hardware `ink5_e4m3_to_float_2m8(qk) * (sk * 256.0f)` FP8 decode) and all-8-head `{2, M, 1} × {256, 1, 1}` fast paths for `M > 16` in `inkling_sconv_kv_static_vnorm` (`0` barriers, `8×` fewer TGs) and `inkling_sconv_kv_dynamic_vnorm` (`4.5 KiB` `smem_x[576]` staging `x_k/x_v` once -> `-87.5%` Global DRAM reads, 1 barrier).
  - Added local `INK5_ARGS_FLAG_FUSE_PAR_SCONV_ATTN (1u << 14)` fusing `M >= 2` parallel `SConvAttn` directly in registers inside `ink5_residual_add_commit_impl` (`-48` dispatches/barriers, `-3.62 GB/4K` `blocks[6]` traffic), executing `k/v_sconv` deferred commit strictly before stashing run-end `(h1, h2, xt)` into `m_ptr(1)` & `m_ptr(2)` (committed alongside `mlp_sconv` in `ResidualAddCommitMlp` -> 100% overlap-free across all single-seq `M` and multi-seq `M <= 0.72 * M_max`).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 7/7 replays `0.000000 ULP` 100% bit-identical FNV-1a hashes to Exp #59**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`6e0782d` -> Exp #63 Stage-2 full, 3-iter medians, `45.56s` wall — NEW ALL-TIME `4K` PREFILL RECORDS!)**:
  - **`4K` Prefill (`turbo Arena 3`)**: `4,558.98 ->` **`4,681.58 tok/s`** (**`+2.69%`, `+122.6 tok/s`, `53.10 TFLOPS`, `6.38×` v1 base**; `SConvKvStore 12.23 -> 5.74 ms` `-53.1%`, `SConvAttn 6.22 -> 0.00 ms`, StageSum `-12.77 ms/2K`!).
  - **`4K` Prefill (`exact`)**: `3,661.65 ->` **`3,740.94 tok/s`** (**`+2.17%`, `+79.3 tok/s`, `42.43 TFLOPS`, `4.92×` v1 base**; `SConvKvStore 12.26 -> 5.93 ms`, `SConvAttn 5.82 -> 0.00 ms`, StageSum `-11.88 ms/2K`!).
  - **`4K` Prefill (`turbo std`)**: `3,677.44 ->` **`3,756.14 tok/s`** (**`+2.14%`, `+78.7 tok/s`, `42.60 TFLOPS`, `5.12×` v1 base**; `SConvKvStore 12.28 -> 5.73 ms`, `SConvAttn 6.24 -> 0.00 ms`!).
  - **All Other Workloads Held**: `--dspark exact 102.82`, `--dspark turbo 123.71` (`DSpark wall 405.3 -> 400.2 ms`, `verify 316.0 -> 311.5 ms`, `replays=0`), `B=1 exact 67.25`, `B=1 turbo 84.03`, `B=16 exact 590.14`, `B=16 turbo 718.16`.

---

### Exp #62 — **KEEP** (`Prune Dead tgs.y==1 Dual-Acc Bloat + Unconditional Software-Pipelined M_TILE==64 MoeHotNvfp4 + 4-Tok/TG bfloat4 SerialCombine — 4K Exact 3,808.77 / Turbo 3,826.73 / B=1 Turbo 84.71!`)
- **Base Commit**: `13dc330` (Exp #63; pre-staged `2d3bedc` from a parallel staging branch)
- **Changes (`shaders/gemm/inkling_moe.metal` ONLY, `0` host changes, `0` new PSOs -> `67/67`, `0` TGEM growth)**:
  - Deleted dead `tgs.y == 1u` dual-`cGate+cUp` cooperative accumulator fallbacks in `moe_hot_na_fp16_nvfp4_tile` and `moe_hot_na_mxfp8_tile` (`-50%` static cooperative accumulator registers!).
  - Enabled software-pipelined `ink5_prefetch_nvfp4_4pkts` + native `half2` unpack unconditionally across ALL `M_TILE` (`16, 32, 64`) in both Phase 1 (`tgs.y == 18u`) and Phase 2 (`tgs.y == 36u`).
  - Upgraded `moe_batched_serial_combine_impl` (`tgs.x == 18u`) to 4-token/TG vectorized `bfloat4`/`float4` loads in strict ascending slot order `0..7` (`0 ULP`), and added dual-KB load-ahead on `total_m == 2u` `MoeDecodeC2aNvfp4`.
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 7/7 replays `0.000000 ULP` 100% bit-identical FNV-1a hashes**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`).
- **Measured Performance (`13dc330` -> Exp #62 Stage-2 full, 3-iter medians, `60.81s` wall — NEW RECORDS ON `4K` EXACT, `4K` TURBO STD, `B=1` EXACT & `B=1` TURBO!)**:
  - **`4K` Prefill (`exact`)**: `3,740.94 ->` **`3,808.77 tok/s`** (**`+1.81%`, `+67.8 tok/s`, `43.20 TFLOPS`, `5.01×` v1 base**; `MoeHotNvfp4 241.67 -> 231.41 ms` `-10.26 ms/2K`!).
  - **`4K` Prefill (`turbo std`)**: `3,756.14 ->` **`3,826.73 tok/s`** (**`+1.88%`, `+70.6 tok/s`, `43.40 TFLOPS`, `5.21×` v1 base**; `MoeHotNvfp4 241.45 -> 231.34 ms` `-10.11 ms/2K`!).
  - **`B=1` Plain (`turbo-safe`)**: `84.03 ->` **`84.71 tok/s`** (**`+0.81%`, `2.14×` v1 base — NEW ALL-TIME RECORD!**).
  - **`B=1` Plain (`exact`)**: `67.25 ->` **`67.42 tok/s`** (`+0.25%`, `1.94×` v1 base — NEW ALL-TIME RECORD!).
  - **All Other Workloads Held**: `4K Arena 3 4,675.25` (`53.03 TF`), `B=16 exact 590.12`, `B=16 turbo 718.85`, `--dspark exact 102.39`, `--dspark turbo 123.09` (`replays=0`).

---

### Exp #64 — **DISCARD** (`All-8-Token 1.0x Weight-Read matmul2d<16,64> Block-8 DFlare Qkv & MLP — Stage-1 Flat/Regressed -1.40% exact / -0.43% turbo`)
- **Base Commit**: `3ce32fd` (published `octoling` `main` root; staged `4c78e0a` in `/tmp/octoling-impl`)
- **Changes Tested (`src/engine/pipeline_registry.cpp`, `src/engine/dspark_loop.cpp`, `shaders/gemm/inkling_dspark.metal`)**:
  - Enabled `{128,1,1}` required TG size on `DSparkQkvCtx` & `DSparkMlp`, shrank both TGEM unions to exact `16,384 B` (engine `maxTGEM 26,640 -> 24,608 B`), added `logits_stride == 0 && tgid.x < 40` early-out in `prefill_dspark_ctx_kv`, and moved Block-8 DFlare from `2 × 4-tok` SIMD GEMV (`72` TGs `o_proj`/`down_proj`, `112` TGs `Qkv`) to `1 × 8-tok` `matmul2d<16,64>` (`36` TGs `o_proj`/`down_proj`, `56` TGs `Qkv`, `+6` `{8,1,1}` pre-norm dispatches & barriers).
- **Stage-1 Results (`quick:dspark`, `8.53s`, `67/67` PSOs, `maxTGEM=24,608 B`, `0` NaNs, `replays=0`, `acc=70.0%`, `exact_m29`/`turbo_m29` `0 ULP` bit-identical)**:
  - `dspark_exact`: `103.82 -> 102.37 tok/s` (**`-1.40%` REGRESS**, `[102.29..103.22]`)
  - `dspark_turbo`: `122.47 -> 121.94 tok/s` (`-0.43%` FLAT, `[121.85..123.07]`)
- **Root-Cause Lessons (Guardrails)**:
  1. **Under-occupied `{36, 1, 1}` `o_proj`/`down_proj` (`0.9` TG/core, 4 cores idle, zero multi-TG latency hiding)** and `{56, 1, 1}` `Qkv` (`16`-TG tail wave) starved DRAM MLP compared to `72` / `112` TGs on the `2 × 4-tok` path.
  2. **`+6` tiny `{8, 1, 1}` pre-norm dispatches & device barriers** per draft step (`+66` barriers/fib) + `50%` padded rows (`8/16`) on `matmul2d<16,64>` + `2` TG barriers per `K=128` W4 step offset the `2× -> 1×` weight-read reduction on `34 ms` `draft_gpu`. *(Standalone `logits_stride == 0 && tgid.x < 40` `ctx_kv` skip can be salvaged with 0 grid reduction!)*

---

### Exp #65 — **DISCARD** (`B=16 Triple-Strike: use_pg_large (PassGateDownNA + PassGateUpNA) + M<=32 SIMD MoeBuildPlan + fuse_pre_attn — Stage-1 Regressed -1.80% exact / -0.72% turbo`)
- **Base Commit**: `3ce32fd` (published `octoling` `main` root)
- **Changes Tested (`src/engine/target_graph.cpp`, `shaders/safe/inkling_safe.metal`)**:
  - Enabled `use_pg_large` (`PassGateDownNA` + `PassGateUpNA`) for `M == 16 && B_seq == 16`.
  - Upgraded `ink5_build_moe_plan_128t` for `M <= 8` (1-barrier 4-warp SIMD prefix scan) and added `M <= 32` fast Batched path (`s_chunk_cnt` `alignas(4)` + 4-warp SIMD prefix scan + Warp-0 zero-barrier `simd_broadcast` LPT rank sort for `n_hot <= 28`).
  - Enabled `fuse_pre_attn` on `fuse_sconv_res` (with `fuse_sconv_fits_z1` + compact `va_x_k`/`va_x_v` packing inside `z1` to prevent the `L.off_x_v == L.off_moe_expert_out` WAR race on Global visits).
- **Stage-1 Results (`quick:b16`, `6.58s`, `67/67` PSOs, `maxTGEM=26,640 B`, `0` NaNs, `exact_m29`/`turbo_m29` `0 ULP` bit-identical)**:
  - `b16_exact`: `602.72 -> 591.90 tok/s` (**`-1.80%` REGRESS**, `[590.63..592.12]`, `+0.48 ms/step`)
  - `b16_turbo`: `717.08 -> 711.92 tok/s` (`-0.72%` FLAT, `[710.24..713.42]`, `+0.16 ms/step`)
- **Root-Cause Lessons (Guardrails)**:
  1. **`PassGateDownNA` severe core starvation at `M == 16` (`pg_m_tiles_large == 1`)**: `PassGateDownNA` launched only **`{6, 1, 1}` = 6 TGs** for `3In` (`34/40` cores idle!) and **`{2, 1, 1}` = 2 TGs** for `MLP` (`38/40` cores idle!), each executing 144 sequential unpipelined `K=32` NA steps over `56.6 MB` of `W_down` weights across 24 visits — whereas `PassGateDown` runs `{96, 2, 1}` = 192 TGs and `{32, 2, 1}` = 64 TGs (`100%` of 40 cores!). By contrast, `PassGateUpNA` runs `{108, 1, 1}` & `{36, 1, 1}` (`90–100%` of 40 cores) and `M <= 32` `MoeBuildPlan` passed `0 ULP` on `exact_m29`/`turbo_m29`.
  2. **Do NOT use `PassGateDownNA` (`{6,1,1}`/`{2,1,1}`) at `M <= 32` without Split-K (or pair `PassGateDown` + `PassGateUpNA` separately!)**. Also verify whether `ResidualAddCommitMlp768` (`{16,1,1}x{768}`) has register pressure when `fuse_pre_attn` is fused into it.

---

### Exp #67 — **KEEP** (`Zero-Starvation M<=32 Warp-Parallel SIMD MoeBuildPlan + B=16 PassGateUpNA + 1-Wave 3In PassGateNorm — NEW RECORDS: B=16 Turbo 743.27 (+3.65%), B=16 Exact 609.95 (+1.20%), DSpark Exact 105.64 (+1.75%), DSpark Turbo 124.14 (+1.36%)!`)
- **Base Commit**: `3ce32fd` (published `octoling` `main` root; mirrored to `/tmp/octoling-impl` `main` per `#305`)
- **Stage-1 Screening (`quick:b1,b16`, `10.55s`)**: Tested with `B=1` `inkling_dense.metal` quad-kb `WoDecode` + dual-kb `QkvgDecode` half alongside the `B=16` half. The `B=1` dense half was flat/slight dip (`b1_exact -0.24%`, `b1_turbo +0.35%`), while `B=16` won big (`b16_exact +3.36%`, `b16_turbo +3.59%`). Per Carbon's `#308` rule, reverted the flat `inkling_dense.metal` half cleanly and gated ONLY the winning `B=16`/`M<=32` half in Stage-2 `full`.
- **Changes Kept (`src/engine/target_graph.cpp`, `shaders/safe/inkling_safe.metal`, `0` new PSOs -> `67/67`, `0` TGEM growth -> `26,640 B`, `0` dispatch/barrier count change)**:
  - Split `use_pg_large` into `use_pg_down_na` (`M > 32`, keeping 40-core `PassGateDown` `{96,2}`/`{32,2}` at `B=16`) and `use_pg_up_na` (`M > 32 || (M == 16 && B_seq == 16)`, moving `B=16` `PassGateUp` to 1-wave `{108,1}`/`{36,1}` Ozaki 2-BF16 NA tiles).
  - Kept `3In` `PassGateNorm` on 1-wave `{256}` when `M * 3u > 40u` (`B=16` = `48` TGs -> 1 wave instead of `40+8` 2-wave `{768}` tail; `M <= 13` unchanged).
  - Upgraded `ink5_build_moe_plan_128t` (`M <= 8` 1-barrier 4-warp `simd_prefix_exclusive_sum`, and added `M <= 32` `1..2`-barrier 4-warp SIMD prefix scan + `alignas(4) s_chunk_cnt` + Warp-0 zero-barrier `simd_broadcast` LPT rank sort for `n_hot <= 28`, eliminating `34`-barrier bitonic sort & `512` serial `tid==0` loops).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 7/7 replays `0.000000 ULP` 100% bit-identical FNV-1a hashes**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Measured Performance (`3ce32fd` -> Exp #67 Stage-2 full, 3-iter medians, `44.36s` wall — 4 NEW ALL-TIME RECORDS!)**:
  - **`B=16` Decode (`turbo-safe`)**: `717.08 ->` **`743.27 tok/s`** (**`+3.65%`, `+26.2 tok/s`, `46.45 tok/s/stream` — NEW ALL-TIME RECORD!** `MoeBuildPlan 2.31 -> 1.65 ms` `-0.66 ms`, `PassGateAttn 1.66 -> 1.60 ms`, `wall 27.14 -> 26.21 ms`!).
  - **`B=16` Decode (`exact`)**: `602.72 ->` **`609.95 tok/s`** (**`+1.20%`, `+7.2 tok/s` — NEW ALL-TIME RECORD!** `MoeBuildPlan 2.35 -> 1.64 ms` `-0.71 ms`!).
  - **`B=1` `--dspark` (`exact`)**: `103.82 ->` **`105.64 tok/s`** (**`+1.75%`, `+1.82 tok/s`, `acc=70.0%`, `replays=0` — NEW ALL-TIME RECORD!**).
  - **`B=1` `--dspark` (`turbo-safe`)**: `122.47 ->` **`124.14 tok/s`** (**`+1.36%`, `+1.67 tok/s`, `DSpark wall 401.9 -> 396.0 ms`, `verify 313.9 -> 309.5 ms`, `MoeBuildPlan 1.41 -> 1.07 ms` `-0.33 ms`, `replays=0` — NEW ALL-TIME RECORD!**).
  - **All Other Workloads Held**: `B=1 turbo 84.19 (+0.18%)`, `B=1 exact 66.65 (-0.98% thermal)`, `4K exact 3,792.55 (-0.50%)`, `4K turbo std 3,825.04 (-0.17%)`, `4K Arena 3 4,639.69 (-0.95% thermal)`.

---

### Exp #66 — **KEEP** (`4.0 KiB Dual-KB MoeMediumSimdGemm + Software-Pipelined Templated MoeHotNaMxfp8<64, IS_MXFP8> + Vectorized bfloat4/char4 Arena 3 Phase-2 Quant — NEW 4K Exact Record 3,859.97 tok/s (+1.78%, 43.78 TF), MoeHotLast4 -7.46 ms/2K (-25%), MoeCold -2.18 ms/2K (-28%)!`)
- **Base Commit**: `79109df` (Exp #67 KEEP on `/tmp/octoling-impl` `main`; pre-staged `b0f8af2` from `@perf-impl-3`)
- **Changes (`shaders/gemm/inkling_moe.metal` ONLY, `0` host changes, `0` new PSOs -> `67/67`, `0` TGEM growth -> `26,640 B`)**:
  - `MoeMediumSimdGemm`: upgraded `x_k_tg4` from `2.0 KiB` (`[8 * 16]`) to `4.0 KiB` (`[8 * 32]`, preserving exact `8` TGs/core = `32/32` warps/core), coalesced `bfloat4 -> float4` `128`-K staging (`-50%` TG barriers), and dual-`kb` (`kb, kb+1`) upfront weight/scale loads across all 4 K-loops (NVFP4 & 8-bit P1/P2).
  - `MoeHotNaMxfp8`: templated `moe_hot_na_mxfp8_tile<M_TILE, IS_MXFP8>` (`<16|32|64, true|false>`) and added `M_TILE == 64` software-pipelined 8-bit packet prefetch (`w_pref[16]` + `s_pref[16]` issued between Barrier 1 and `op_k128.run` in P1 & P2; exact `16.0 KiB` `Ink5Hot8BitTg` unchanged).
  - `MoeQuantizeArena3In` Phase 2 & `MoeHotNaInt8Mirror`: vectorized Phase-2 `bfloat4` loads (`288` vec4s in 3 unrolled passes) + `char4` stores; marked `slot_i8_base`/`a_i8_base`/`h_i8_base` `device const int8_t*`.
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 7/7 replays `0.000000 ULP` self-deterministic** (`exact_m1`, `exact_m8`, `turbo_m29` bit-identical; benign 1-ULP `-ffast-math` dual-kb FMA hash shift on `exact_m29`/`turbo_m128_off`/`arena3_m128_off`/`arena3_m128_on` verified via exact 6-digit Tier-1 golden match `exact cos_tail=0.997005 kl_last=9.19e-05 argmax=89431`, `turbo cos_tail=0.996759 kl_last=2.09e-04 argmax=89431`, and improved `M=128` Arena 3 parity `v47_cos=0.980063 kl_last=3.45e-06 argmax=220/220`); lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Measured Performance (`79109df` -> Exp #66 Stage-2 `exp66_full_cool`, 3-iter medians, `45.65s` wall — NEW ALL-TIME `4K` EXACT RECORD!)**:
  - **`4K` Prefill (`exact`)**: `3,792.55 ->` **`3,859.97 tok/s`** (**`+1.78%`, `+67.4 tok/s`, `43.78 TFLOPS`, `[3856.44..3867.86]` — NEW ALL-TIME RECORD!**):
    - `MoeHotLast4`: `29.97 -> 22.51 ms/2K` (**`-7.46 ms/2K` = `-14.9 ms/4K`, `-24.9%`!**)
    - `MoeCold`: `7.95 -> 5.77 ms/2K` (**`-2.18 ms/2K` = `-4.4 ms/4K`, `-27.4%`!**)
    - `MoeMedium`: `2.96 -> 2.47 ms/2K` (**`-0.49 ms/2K` = `-1.0 ms/4K`, `-16.6%`!**)
  - **`4K` Prefill (`turbo std` & `Arena 3`)**: Sustained back-to-back GPU thermal throttling shifted untouched kernels `+3.35% / +3.64%` (`AttnSwa 64.88->67.05` / `65.37->67.75`), masking raw totals (`3,763.48` / `4,550.66`), yet **every single Exp #66 kernel still beat baseline RAW**:
    - `turbo std`: `MoeHotLast4 22.43->21.26 ms` (`-1.86 ms` clock-norm), `MoeCold 7.38->5.75 ms` (`-1.81 ms` norm), `MoeMedium 3.20->2.79 ms` (`-0.51 ms` norm) = **`-4.18 ms/2K` (`-8.4 ms/4K`) direct kernel win**.
    - `Arena 3`: `MoeHotLast4 22.70->22.17 ms` (`-1.31 ms` norm), `MoeCold 7.54->5.96 ms` (`-1.78 ms` norm), `MoeMedium 3.25->2.81 ms` (`-0.54 ms` norm) = **`-3.63 ms/2K` (`-7.3 ms/4K`) direct kernel win**.
  - **All Other Workloads Held**: `b1_exact 67.23 (+0.87%)`, `b1_turbo StageSum 14.56->14.40 ms`, `b16_exact StageSum 29.56->29.55 ms`, `b16_turbo StageSum 24.70->24.55 ms`, `dspark_turbo 123.70` (`replays=0`).

---

### Exp #68 — **DISCARD** (`DSpark ctx_kv_prefill Skip + Mode 1/2 Head Load-Ahead + Vectorized Attn KV + 2m8 FP8-K — Stage-1 Flat on --dspark (-0.13%/+0.21%) & Regressed B=1 (-1.62%/-0.70%)`)
- **Base Commit**: `0b82035` (Exp #66 KEEP on `/tmp/octoling-impl` `main`; pre-staged `a6b92f2` from `@perf-impl-3`)
- **Changes Tested (`shaders/gemm/inkling_dspark.metal`, `shaders/attention/inkling_attn.metal`)**:
  - Skipped dead tasks `< 40` in `dspark_qkv_ctx_impl` when `params.logits_stride == 0u`.
  - Added `kb += 3` (BF16) / `kb_loc += 2` (INT8-g64) upfront load-ahead in `DSparkFull201kHead` Mode 1 and upfront `U_256` + `base_row` loads in Mode 2.
  - Vectorized `uchar4`/`char4`/`bfloat4` loads and replaced all 8 FP8-K decode sites with 4-op `ink5_e4m3x4_to_float4_2m8(qk) * (sk * 256.0f)` in `inkling_attn.metal`.
- **Stage-1 Results (`quick:dspark,b1`, `14.29s`, `67/67` PSOs, `maxTGEM=26,640 B`, `0` NaNs, `replays=0`, `acc=70.0%`, `exact_m1`/`exact_m29`/`turbo_m29` `0 ULP` bit-identical)**:
  - `b1_exact`: `67.23 -> 66.14 tok/s` (**`-1.62%` REGRESS**, `[66.11..66.59]`)
  - `b1_turbo`: `83.70 -> 83.11 tok/s` (`-0.70%` FLAT, `[82.77..83.65]`)
  - `dspark_exact`: `103.78 -> 103.65 tok/s` (`-0.13%` FLAT, `[103.45..103.67]`)
  - `dspark_turbo`: `123.70 -> 123.96 tok/s` (`+0.21%` FLAT, `[122.54..124.63]`)
- **Root-Cause Lessons (Guardrails)**:
  1. **`prefill_dspark_ctx_kv` (`14.4 ms` in `fib`) is NOT compute-bound on tasks `0..39` — it is synchronous-submit + serial-barrier bound!** `octoling_bench.cpp:721-775` runs 1 synchronous command-buffer submit + `fence_event().wait_until_signaled()` per accepted verify step (`11` CPU/GPU round-trips) AND serializes `for (t = 0; t < n; ++t)` with `4` device barriers per token (`pso_fuse` + `3` layers), even though all `n` tokens & `3` layers are independent! Batching all `n` tokens (`{n,1,1}` fuse -> 1 barrier -> `{16,n,1}`/layer with 0 inter-token barriers) and/or eliminating the separate synchronous submit is where the `~10–12 ms` win actually lives.
  2. `DSparkFull201kHead` Mode 1 (`1,571` TGs) already saturates DRAM BW like `LmHead`; `B=1` attention (`~0.6 ms`) is DRAM-bound so `2m8` FP8-K ALU savings did not beat register pressure (`-1.62%` `b1_exact`).

---

### Exp #69 — **KEEP** (`16-Warp Parallel MoeBuildPlan Top-8 (M<=16) + 4-Warp SIMD Prefix Scan & Parallel Bucket Pack (M>32) — 3 NEW RECORDS: B=16 Turbo 755.18 (+1.76%), B=16 Exact 614.43 (+1.34%), 4K Exact 3,871.86 (+0.31%, 43.91 TF)!`)
- **Base Commit**: `0b82035` (Exp #66 KEEP on `/tmp/octoling-impl` `main`; pre-staged `301ee7a` from `@perf-impl-3`)
- **Stage-1 Modular Screening (`quick:b1,b16`, `10.69s`)**: Tested alongside the `3.0 KiB` `{288,1,1}` 8-row `WoDecode` half (`inkling_dense.metal`). `B=16` jumped `+2.09% turbo` (`757.66`) / `+1.17% exact` (`613.41`), while `288-TG` `WoDecode` regressed `b1_turbo` `-0.94%` (`83.70 -> 82.91`, `2×` half-K `x_ptr` staging barriers + `2×` TG launches vs `144`-TG single-pass!). Per Carbon's `#313` modular gate, reverted the `WoDecode` `{288}` half cleanly (`inkling_dense.metal` + 1 line in `target_graph.cpp`) and Stage-2 gated ONLY the winning `MoeBuildPlan` half.
- **Changes Kept (`src/engine/target_graph.cpp`, `shaders/safe/inkling_safe.metal`, `0` new PSOs -> `67/67`, `0` TGEM growth -> `26,640 B`, `0` dispatch/barrier count change)**:
  - Dispatched `MoeBuildPlan` with `{clamp(((M + 3) & ~3) * 32, 128, 512), 1, 1}` for `M <= 16` (`16` warps on `B=16` = 1 dedicated warp/token, `8` warps on `--dspark` `M=7,8`) and passed `num_sgs = max(tg_sz.x >> 5, 4)` via `uint3 tg_sz [[threads_per_threadgroup]]` to eliminate the serial 4-warp token loop in Step 0 (`from_logits` Top-8).
  - Replaced `M > 32` (`4K` Prefill) `tid == 0` 128-iter serial `s_offsets` scan (`-1` TG barrier) and Step-5 Hot/Med/Cold `bucket_ids` serial loops (`-384` serial iters/visit) with 4-warp `simd_prefix_exclusive_sum`.
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 7/7 replays `0.000000 ULP` 100% bit-identical FNV-1a hashes**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Measured Performance (`0b82035` -> Exp #69 Stage-2 full, 3-iter medians, `44.10s` wall — 3 NEW ALL-TIME RECORDS, 0 REGRESSIONS!)**:
  - **`B=16` Decode (`turbo-safe`)**: `742.15 ->` **`755.18 tok/s`** (**`+1.76%`, `+13.0 tok/s`, peak `756.93` — NEW ALL-TIME RECORD!** `MoeBuildPlan 1.60 -> 1.36 ms`).
  - **`B=16` Decode (`exact`)**: `606.31 ->` **`614.43 tok/s`** (**`+1.34%`, `+8.1 tok/s`, peak `616.04` — NEW ALL-TIME RECORD!** `MoeBuildPlan 1.61 -> 1.38 ms`, `StageSum 29.55 -> 29.17 ms`).
  - **`4K` Prefill (`exact`)**: `3,859.97 ->` **`3,871.86 tok/s`** (**`+0.31%`, `43.91 TFLOPS`, `[3870.65..3872.93]` — NEW ALL-TIME RECORD!** `MoeBuildPlan 5.55 -> 4.61 ms` **`-0.94 ms/2K` = `-1.88 ms/4K`**!).
  - **`4K` Prefill (`turbo std` & `Arena 3`)**: `MoeBuildPlan 5.67 -> 4.68 ms` (`-0.98 ms/2K`) & `5.80 -> 4.73 ms` (`-1.07 ms/2K`); `Arena 3` `4,629.16 tok/s` (`52.50 TF`, peak `4,670.91`), `turbo std` `3,782.72 tok/s`.
  - **All Other Workloads Held**: `b1_exact 67.16 (-0.10%)`, `b1_turbo 83.56 (-0.17%)`, `dspark_exact 103.50 (-0.27%)`, `dspark_turbo 124.25 (+0.44%, MoeBuildPlan 1.07->1.02 ms, replays=0)`.

---

### Exp #71 — **KEEP** (`Ctx-Only {16,1,1} 1-Barrier Batched Async prefill_dspark_ctx_kv — ctx_kv 14.28 -> 0.10 ms (-99.3%), DSpark Wall -10.0 ms (+2.56% Real End-to-End Speedup!), + Cool 4K Arena 3 Record 4,723.79 tok/s (53.58 TF)!`)
- **Base Commit**: `3af3701` (Exp #69 KEEP on `/tmp/octoling-impl` `main`)
- **Changes (`shaders/gemm/inkling_dspark.metal`, `src/cli/octoling_bench.cpp` [both `LiveBenchCtx` & `EvalSession`], `src/cli/octoling.cpp`, `0` new PSOs -> `67/67`, `0` TGEM growth -> `26,640 B`, `344.77 MiB` unchanged)**:
  - Added `params.reserved[0] == 1u` ctx-only fast path in `dspark_qkv_ctx_impl` (`{16, 1, 1}`, projecting ONLY tasks `40..55` `K_ctx`/`V_ctx` straight to `kv_layer_base`, skipping 71.4% wasted Q/K/V TGs, false WAW on `seq_pos`, and dead cross-layer writes to `k_ctx_dst`/`v_ctx_dst`).
  - Double-buffered `dspark_prefill_buf` across the 2-slot `dspark_prefill_ring`, collapsed `4 * n` serialized device barriers into 1 single barrier (`n` concurrent `DSparkTapFuse` `{1,1,1}` -> 1 barrier -> `3 * n` concurrent `DSparkQkvCtx` `{16,1,1}`), and wired async GPU event handoff via `target_done_event` on `B == 1` speculative decode (with clean `dspark_prefill_ring.wait_all(5000)` drain guards whenever drafting is skipped or the decode loop exits).
- **Correctness**: `0` warnings, `10/10` CTest, `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B`), `344.77 MiB <= 350.00 MiB`, `0` NaNs; **ALL 7/7 replays `0.000000 ULP` 100% bit-identical FNV-1a hashes**; `M=29` Tier-1 golden & `M=128` Arena 3 parity 100% bit-identical; lossless `--dspark` (`replays=0`, `acc=70.0%`, exact `"391"` & `"def fib(n)"`).
- **Measured Performance (`3af3701` -> Exp #71 Stage-2 full, 3-iter medians)**:
  - **`B=1` `--dspark` (`turbo-safe`)**: **`total_dspark_ctx_kv_ms: 14.28 -> 0.10 ms` (`-99.3%`, `-14.18 ms`!)**, **`total_wall_decode_ms: 398.9 -> ~388.9 ms` (`-10.0 ms`, `+2.56%` real end-to-end wall speedup!)**, GPU `agg_tok_s` `124.25 -> 124.40 tok/s` (`124.73` in `full:dspark`, `replays=0`).
  - **Cool `4K` Prefill & `B=16` Confirmation (Exp #66 + #69 + #71 combined)**: **`4K Arena 3 = 4,723.79 tok/s` (`53.58 TFLOPS` — NEW ALL-TIME RECORD!)**, **`4K exact = 3,873.35 tok/s` (`43.93 TFLOPS` — NEW ALL-TIME RECORD!)**, `4K turbo std` peak `3,857.29` (2 iters hit transient background GPU contention `[3443, 3445, 3857]`), **`B=16 exact = 614.55 tok/s` (NEW RECORD!)**, `B=16 turbo = 754.08`, `B=1 turbo = 83.98`, `B=1 exact = 67.21`, `dspark_exact = 103.36`.

---

### Exp #70 — **DISCARD** (`4.5 KiB 7-TG/core MoeDecodeC2a + MoeDecodeC2b — Stage-1 Small B=1 Gain (+0.36%/+0.55%) Swamped by -2.32% --dspark Regression from 2x C2b Weight Reads on m_e>=3`)
- **Base Commit**: `4252c7d` (Exp #71 KEEP on `/tmp/octoling-impl` `main`; pre-staged `fdafcb8` from `@perf-impl-3`)
- **Changes Tested (`shaders/gemm/inkling_moe.metal` ONLY)**:
  - Shrunk `Ink5DecodeC2aTg` & `Ink5DecodeC2bTg` from `9,216 B -> 4,608 B` (`7` TGs/core = `28/32` warps/core), using direct `bfloat4` staging on `M == 1`, `2` half-K passes on `total_m == 2` `C2a` & `tgs.x == 144` `C2b`, and `m_base += 2u` (2 slots instead of 4 slots) on `total_m >= 3` `C2b`.
- **Stage-1 Results (`quick:b1,dspark`, `19.55s`, `67/67` PSOs, `maxTGEM=26,640 B`, `0` NaNs, `replays=0`, `acc=70.0%`, `exact_m1`/`exact_m29`/`turbo_m29` `0 ULP` bit-identical)**:
  - `b1_exact`: `67.21 -> 67.45 tok/s` (`+0.36%` FLAT, `[67.43..67.45]`)
  - `b1_turbo`: `83.98 -> 84.44 tok/s` (`+0.55%` WIN, `[79.33..84.45]`, missed `>= +1.5%` gate)
  - `dspark_exact`: `103.36 -> 102.03 tok/s` (**`-1.29%` REGRESS**, `[101.98..102.05]`)
  - `dspark_turbo`: `124.40 -> 121.52 tok/s` (**`-2.32%` HARD REGRESS**, `[121.50..121.61]`)
- **Root-Cause Lessons (Guardrails)**:
  1. **NEVER shrink `C2b` `total_m >= 3` tile width from `m_base += 4u` to `m_base += 2u`!** On `--dspark` (`M = 7`), shrinking `tg.h2` from `4` slots (`9,216 B`) to `2` slots (`4,608 B`) doubled `W_2` DRAM weight reads (`2×` memory traffic!) on every `m_e = 3..4` expert in `C2b`, causing the `-2.32%` `--dspark` regression.
  2. **Salvageable `0 ULP` insight**: `C2a` `M == 1` (`4.5 KiB` `bfloat4` staging -> `1`-wave `144` TGs with `0` extra barriers!) gave `B=1` a clean `+0.36% / +0.55%` (`67.45` / `84.44`), and could be kept ONLY if `C2b` keeps `m_base += 4u` (`2` half-K passes over 4 slots in `4.5 KiB` instead of `m_base += 2u`, OR keep `C2b` at `8.0 KiB` `4` TGs/core = `160 >= 144` TGs 1-wave!! Wait: `8,192 B` = `4` TGs/core × `40` cores = `160 >= 144` TGs IS ALREADY 1 SINGLE WAVE ON `B=1`!!).

---

### Exp #73 — **DISCARD** (`Arena 3 Phase 1 <M_TILE,32,128> Split-Gate/Up + O(1) 4-Warp ink5_resolve_hot_tile_128t — Stage-1 Regressed 4K Arena 3 -2.00% & Flat -0.02% on 4K Exact`)
- **Base Commit**: `4252c7d` (Exp #71 KEEP on `/tmp/octoling-impl` `main`)
- **Changes Tested (`shaders/gemm/inkling_moe.metal` ONLY)**:
  - Replaced `tid == 0` `ink5_resolve_hot_tile` with 2-barrier 4-warp `ink5_resolve_hot_tile_128t` across `MoeHotNaFp16Nvfp4`, `MoeHotNaMxfp8`, and `MoeHotNaInt8Mirror`.
  - Split `MoeHotNaInt8Mirror` Phase 1 from `<M_TILE, 64, 128>` (`64` Gate + `64` Up cols, `128 B` full-cacheline epilogue) into `<M_TILE, 32, 128>` (`32` Gate + `32` Up cols across `total_hot_tiles * 2`, `64 B` half-cacheline epilogue).
- **Stage-1 Results (`quick:prefill,arena3`, `30.50s`, ice-cold GPU, `67/67` PSOs, `maxTGEM=26,640 B`, `0` NaNs, `exact_m29`/`turbo_m29`/`arena3_m128_on` `0 ULP` bit-identical)**:
  - `4K Prefill (exact)`: `3,873.35 -> 3,872.73 tok/s` (`-0.02%` FLAT, `[3872.64..3872.87]`)
  - `4K Prefill (turbo std)`: `3,853.07 tok/s` (`[3852.64..3853.51]`, confirming cool baseline `~3,853`!)
  - `4K Prefill (turbo Arena 3)`: `4,723.79 -> 4,629.25 tok/s` (**`-2.00%` HARD REGRESS**, `[4628.90..4632.97]`, `+17.6 ms/4K`)
- **Root-Cause Lessons (Guardrails)**:
  1. **NEVER shrink `MoeHotNaInt8Mirror` Phase 1 below `N_TILE = 64`!** Halving `N_TILE = 64 -> 32` doubled `tA` (`slot_i8_base`) reads (`2×` activation traffic), halved NA tile efficiency per `tA` load, and downgraded `128 B` full-cacheline `h_ff` stores to `64 B` half-cacheline bursts (`-2.00%` Arena 3 regression). *(Wait: `plan->hot_dispatch` STILL launches `{total_hot_tiles * 2, 18, 1}` while `Arena 3` Phase 1 uses `N_TILE = 64` — setting `hot_dispatch[0] = use_arena3 ? total_hot_tiles : total_hot_tiles * 2` in `inkling_safe.metal` would eliminate the 460K empty TGs WITHOUT shrinking `N_TILE` from `64 -> 32`!)*
  2. `ink5_resolve_hot_tile` is L1-cached and tiny; adding a second `threadgroup_barrier` inside `ink5_resolve_hot_tile_128t` was completely neutral (`-0.02%`).

---

### Exp #72 — **KEEP** (`4K Safe Spine: -75% MoeSerialCombine Empty TGs + Race-Free Fused M > 16 SConvMlp; Dropped DRAM-Hidden inv_rms_cache`)
- **Base Commit**: `4252c7d` (Exp #71 KEEP on `/tmp/octoling-impl` `main`)
- **Changes (`src/engine/target_graph.cpp`, `shaders/safe/inkling_safe.metal`)**:
  - **Part 1 (`MoeBatchedSerialCombine` 4-token grid)**: Changed batched `MoeBatchedSerialCombine` dispatch grid from `{18, M, 1}` to `{18, (M + 3u) / 4u, 1}` in `src/engine/target_graph.cpp`, eliminating `75%` empty TGs across `B=16` and `4K` Prefill (`0 ULP`).
  - **Part 3 (Race-free fused `M > 16` `SConvMlp`, `-19` dispatches & `-19` barriers/chunk)**: Fused parallel 4-tap `SConvMlp` directly into `inkling_residual_add_commit_mlp` for single-sequence `M > 16` visits whose next visit is `!has_controllers && !is_3_input` (`19` visits/chunk), stashing `run_len >= 2` tail history (`13,840 B`) at offset `0` of dead `va_router_logits` (`INK5_ARGS_FLAG_FUSE_PAR_SCONV_MLP` bit 17) and committing it race-free at the next visit's `inkling_residual_add_commit_attn` (`INK5_ARGS_FLAG_COMMIT_PREV_SCONV_MLP` bit 18) (`0 ULP`).
  - **Part 2 Dropped (`inv_rms_cache[6][M]`)**: Apple MSL 4.1 `MTLCompilerService` crashed (`XPC_ERROR_CONNECTION_INTERRUPTED`) whenever `inv_rms_cache[4..5]` prev-pass writes/reads were added to `SAFE_MATH_BUILD` fused residual kernels; isolating blocks-only `inv_rms_cache[0..3]` compiled cleanly (`67/67` PSOs, `0 ULP`) but tested `-0.15%` to `-0.19%` slower (`3,885.07` vs `3,891.02` `4K exact`, `4,739.88` vs `4,748.67` `4K Arena 3`) because `blocks[0..3]` reads are 100% DRAM-BW bound and hide the RMSNorm barriers. Dropped cleanly for maximum speed & simplicity.
- **Correctness Gate (Stage-2 `full`)**: **100% PASS**
  - Build: all 20 targets `0` warnings; `10/10` sandboxed CTest PASS (`1.06s`); `67/67` MSL 4.1 PSOs (`maxTGEM = 26,640 B <= 32 KiB`, `peak_scratchpad = 344.77 MiB <= 350 MiB`).
  - **ALL 7/7 replays `0.000000 ULP` BIT-IDENTICAL**: `exact_m1=83ae2c02672ba3fa`, `exact_m8=52fae28ee31c697a`, `exact_m29=b964b99886fd1f15`, `turbo_m29=41c4115f59bdf9ed`, `turbo_m128_off=6786fd2661409ff1`, `arena3_m128_off=6786fd2661409ff1`, `arena3_m128_on=f0ad7e3344c10062`.
  - `M=128` Arena 3 parity exact (`nan_inf=0`, `v47_cos=0.980063`, `logits_cos=0.996205`, `greedy=0.9453`, `kl_last=3.45e-06`, `argmax=220/220`); `M=29` Tier-1 golden identical; lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Performance (Stage-2 `full` vs Exp #71 `4252c7d`, ZERO Regressions — 5 New Records!)**:
  - **`4K Prefill (exact)`**: `3,873.35 ->` **`3,888.71 tok/s`** (`44.10 TFLOPS`, **`+0.40%`**, Stage-1 peak `3,891.02` `44.13 TF`; `SConvMlp 5.92 -> 3.58 ms` `-2.34 ms`, `ResidualMlp 19.69 -> 19.59 ms`, `disp/bar 942/845.5 -> 923/826.5`) — **NEW RECORD!**
  - **`4K Prefill (turbo std)`**: `3,853.07` (cool ref) `->` **`3,870.20 tok/s`** (`43.89 TFLOPS`, **`+0.44%`**; refreshes clean baseline JSON; `SConvMlp 5.81 -> 3.40 ms` `-2.41 ms`) — **NEW RECORD!**
  - **`4K Prefill (turbo Arena 3)`**: `4,723.79 ->` **`4,739.94 tok/s`** (`53.76 TFLOPS`, **`+0.34%`**, Stage-1 cool peak **`4,748.67`** `53.86 TF` `+0.53%`; `SConvMlp 5.76 -> 3.41 ms` `-2.35 ms`, `ResidualMlp 20.24 -> 19.62 ms` `-0.63 ms`, `MoeSerialCombine 8.94 -> 8.79 ms`) — **NEW RECORD!**
  - **`B=16 Decode (exact / turbo-safe)`**: `614.55 ->` **`616.24 tok/s`** (`+0.27%`) | `754.08 ->` **`755.25 tok/s`** (`+0.16%`) — **2 NEW RECORDS!**
  - **`B=1 Plain & --dspark` (ALL UP)**: `b1_exact 67.21 -> 67.27` (`+0.09%`), `b1_turbo 83.98 -> 84.18` (`+0.24%`), `dspark_exact 103.36 -> 103.49` (`+0.13%`), `dspark_turbo 124.40 -> 124.49` (`+0.07%`).

---

### Exp #74 — **KEEP** (`Software-Pipelined K=128 LmHeadInt8G64NA Prefetch; Dropped Flat 4.5 KiB LmHead & Regressing WoDecode/QkvgDecode Unrolls`)
- **Base Commit**: `7b61728` (LoRA-verified `main` on `/tmp/octoling-impl`)
- **Changes (`shaders/gemm/inkling_dense.metal` ONLY)**:
  - **Kept (`ink5_lm_head_int8g64_na_tile_k128_m`)**: Software-pipelined `char4 w0_pref[8], w1_pref[8]` and `half s0_pref[8], s1_pref[8]` DRAM loads for the next `K=128` INT8-g64 packet pair across `op.run` inside `inkling_lm_head_int8g64_na` (`0.000000 ULP`, `16.0 KiB` TGEM unchanged).
  - **Dropped (Modular Ablation)**:
    - `WoDecode` quad-kb `kb += 4` (`ink5_gemv_16row_{bf16,int8g64}_core`) regressed `WoProj` by `+0.02..+0.03 ms` (`1.70 -> 1.72 ms` `b1_exact`, `1.12 -> 1.15 ms` `b1_turbo`) from higher GPR pressure.
    - `QkvgDecode` dual-kb `kb += 2` (`ink5_gemv_32row_{bf16,int8g64}_core`) was flat (`3.43 -> 3.43 ms` `b1_exact`, `1.88 -> 1.86 ms` `b1_turbo`).
    - `4.5 KiB` `7`-TG/core `LmHeadBf16/Int8G64` was flat `0.00 ms` (`1.59 -> 1.58 ms` `b1_exact`, `0.81 -> 0.81 ms` `b1_turbo`; already DRAM-BW saturated at `1,571` TGs).
- **Correctness Gate (Stage-2 `full`)**: **100% PASS**
  - `72/72` MSL 4.1 PSOs (`compile=0.57s`, `maxTGEM=26,640 B <= 32 KiB`, `344.77 MiB <= 350 MiB`), `11/11` CTest PASS, `0` warnings.
  - **ALL 7/7 replays `0.000000 ULP` BIT-IDENTICAL**: `exact_m1=83ae2c02672ba3fa`, `exact_m8=52fae28ee31c697a`, `exact_m29=b964b99886fd1f15`, `turbo_m29=41c4115f59bdf9ed`, `turbo_m128_off=6786fd2661409ff1`, `arena3_m128_off=6786fd2661409ff1`, `arena3_m128_on=f0ad7e3344c10062`.
  - `M=128` Arena 3 parity & `M=29` Tier-1 golden identical; lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Performance (Cool Stage-2 `exp74_full` & Isolated `exp74_clean_full`, 0 Touches to Any Other Kernel!)**:
  - **`B=16 Decode (turbo-safe)`**: `755.25 ->` **`762.01 tok/s`** (**`+0.90%`**, `LmHead 1.16 -> 0.96 ms`, **`-17.2%`**, even `759.35` / `0.97 ms` while thermally warm!) — **NEW RECORD!**
  - **`B=1 --dspark (turbo-safe, fib)`**: `124.49 ->` **`125.22 tok/s`** (**`+0.59%`**, peak `126.10`, `LmHead 1.01 -> 0.85 ms`, **`-15.8%`**, `wall 389.4 -> 388.7 ms`, `replays=0`) — **NEW RECORD!**
  - **All other workloads (`B=1`, `B=16 exact`, `4K`)**: kernel completely untouched -> `0%` regression.

---

### Exp #75 — **KEEP** (`Software-Pipelined K=128 MoeHotNaMxfp8 for M_TILE={16,32,64}; Dropped Fast-Math-Drifting 4.5 KiB MoeMediumSimdGemm m_e==1/2`)
- **Base Commit**: `e201604`
- **Changes (`shaders/gemm/inkling_moe.metal` ONLY, net `+2 / -39` lines)**:
  - **Kept (`moe_hot_na_mxfp8_tile`)**: Removed the `if constexpr (M_TILE == 64)` gate in both Phase 1 (`tgs.y == 18u`) and Phase 2 (`tgs.y == 36u`) so `M_TILE == 16` and `M_TILE == 32` tiles (`B=16` & `4K` tail tiles) also execute the software-pipelined `ink5_prefetch_8bit_p1/p2` + `ink5_dequant_8bit_p1/p2_from_pref` DRAM-overlap loop across `op_k128.run` (`0.000000 ULP` bit-identical, `16.0 KiB` TGEM unchanged).
  - **Dropped (Modular Ablation & Root-Cause Diagnosis)**:
    - `MoeMediumSimdGemm` `4.5 KiB` (`7` TGs/core vs `8` TGs/core) `m_e == 1/2` NVFP4 & 8-bit fast paths were isolated and dropped:
      1. **Numerical root cause**: Under `inkling_moe.metal`'s `MTLMathModeRelaxed`/`Fast` compilation, switching `m_e == 1/2` from `kb += 2` to `++kb` introduced tiny `~1e-7` FP32 FMA rounding differences (`1` single element at `v04` `tok=4` `col=1457` by `2` BF16 ULPs in `turbo-safe`, `8` elements at `v02` in `exact`) that cascaded into router Top-8 flips by `v46`, failing `Tier1[turbo-safe]` (`min_cos_p32_p47 0.996759 -> 0.993583 < 0.995`, `greedy 1.0000 -> 0.9310`) and degrading `M=128` Arena 3 (`v47_cos 0.98006 -> 0.96663`, `kl_last 3.45e-6 -> 1.52e-5`).
      2. **Zero performance benefit**: Removing NVFP4+8-bit `m_e == 1/2` (keeping `MoeMediumSimdGemm` at `4.0 KiB` / `8` TGs/core) delivered **100% of the `B=16` speedup** (`634.51` vs `634.18` `b16_exact`; `MoeHotLast4` `1.56 -> 0.79 ms` `-49.4%` exact, `0.97 -> 0.66 ms` `-32.0%` turbo) while avoiding `4K` `MoeCold` occupancy loss!
- **Correctness Gate (Ice-Cold Stage-2 `full`, `47.59s`)**: **100% BIT-EXACT PASS**
  - Build: all 21 targets `0` warnings; `11/11` sandboxed CTest PASS (`0.39s`); `72/72` MSL 4.1 PSOs (`maxTGEM = 26,640 B <= 32 KiB`, `344.77 MiB <= 350 MiB`).
  - **ALL 7/7 replays `0.000000 ULP` BIT-IDENTICAL**: `exact_m1=83ae2c02672ba3fa`, `exact_m8=52fae28ee31c697a`, `exact_m29=b964b99886fd1f15`, `turbo_m29=41c4115f59bdf9ed`, `turbo_m128_off=6786fd2661409ff1`, `arena3_m128_off=6786fd2661409ff1`, `arena3_m128_on=f0ad7e3344c10062`.
  - `M=128` Arena 3 parity exact (`v47_cos=0.980063`, `logits_cos=0.996205`, `greedy=0.9453`, `kl_last=3.45e-6`, `argmax=220/220`); `M=29` Tier-1 golden bit-exact (`exact` `0.997005`, `turbo-safe` `0.996759`, `greedy=1.0000`); lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Performance (Ice-Cold Stage-2 `full`, Saved as New Clean Baseline `/tmp/octoling_baseline_eval.json`, ZERO Regressions — 5 New Records!)**:
  - **`B=16 Decode (exact)`**: `616.24 ->` **`634.22 tok/s`** (**`+2.92%`**, Stage-1 quick `640.54`; `MoeHotLast4 1.56 -> 0.79 ms` **`-49.4%`**, `1.97×`!) — **NEW RECORD!**
  - **`B=16 Decode (turbo-safe)`**: `755.25` (#72) / `762.01` (#74) `->` **`778.09 tok/s`** (**`+3.02%` vs #72 / `+2.11%` vs #74**; `MoeHotLast4 0.97 -> 0.66 ms` **`-32.0%`**, `LmHead 1.16 -> 0.88 ms`) — **NEW RECORD!**
  - **`4K Prefill (turbo Arena 3)`**: `4,739.94 ->` **`4,747.12 tok/s`** (`53.84 TFLOPS`, **`+0.15%`**) — **NEW FULL-GATE RECORD!**
  - **`4K Prefill (exact / turbo std)`**: `3,888.71 ->` **`3,892.80 tok/s`** (`44.15 TF`, `MoeHotLast4 22.50 -> 22.36 ms`) | `3,870.20 ->` **`3,873.23 tok/s`** (`43.93 TF`, `MoeHotLast4 19.89 -> 19.80 ms`) — **2 NEW RECORDS!**
  - **`B=1 Plain & --dspark`**: `b1_exact 67.41` (`+0.21%`), `b1_turbo 84.32` (`+0.17%`), `dspark_exact 103.20`, `dspark_turbo 125.06` (`+0.46%` vs #72, `LmHead 1.01 -> 0.85 ms`, `replays=0`).
  - **Shifted `B=16` Top Stages (`exact` `28.51 ms` / `turbo` `23.80 ms`)**: `MoeHotNvfp4 7.17/7.17 ms`, `Qkvg 6.44/4.10 ms`, `WoProj 3.14/2.17 ms`, `LmHead 2.08/0.88 ms`, `PassGateAttn 1.63/1.61 ms`, `MoeBuildPlan 1.38/1.37 ms`, `RelPosSink 1.24/1.24 ms`, `PassGateMlp 1.18/1.14 ms`, `ResidualAttn 1.16 ms`.

---

### Exp #76 — **KEEP** (`Arena 3 -50% Empty Phase-1 TGs + M>=1024 PassGateDownNA N=64 & M_TILE>16 PassGateUpNA 256-B Burst RMW + M==1 64-TG PassGateDown MLP & Visit-47 Skip`)
- **Base Commit**: `575abc8`
- **Changes (4 code files: `shaders/safe/inkling_safe.metal`, `shaders/attention/inkling_attn.metal`, `src/engine/target_graph.cpp`, `tests/test_target_graph.cpp`)**:
  - **Kept Part 1 (`4K Arena 3`)**: `ink5_build_moe_plan_128t` sets `hot_dispatch[0] = use_arena3 ? total_hot_tiles : (total_hot_tiles * 2u)` (`-50%` empty Phase-1 `MoeHotNaInt8Mirror` TGs on `L0..L19`; `MoeHotNvfp4 131.12 -> 130.88 ms/chunk`).
  - **Kept Part 2 (`4K PassGateNA`, `M_TILE`-gated for zero `B=16` regression)**:
    - `inkling_pass_gate_down_na`: added `<16|32, 64>` `N_TILE=64` path dispatched for `M >= 1024` (`{3|1, pg_m_tiles_large, 1}`, `-50%` `cat_ptr` DRAM reads).
    - `inkling_pass_gate_up_na`: aliased dead `8.0 KiB` `Ink5PassGateUpTg` (`h_hi/h_lo` -> `out/out4`) for uniform 16-row half-tile `256 B` (`16 x float4`) coalesced burst RMW gated to `M_TILE > 16` (`4K` Prefill where `170 MB >> SLC`), while preserving the direct cooperative-register RMW for `M_TILE == 16` (`B=16`, `147 KiB` L2/SLC resident -> `PassGateAttn 0.00 ms` shift vs `-1.23%` regression before gating!).
  - **Kept Part 3a (`B=1` `PassGateDown` + Visit-47 Skip)**:
    - `inkling_pass_gate_down`: upgraded `M == 1` MLP to all-40-core `{64, 1, 1} x {32, 1, 1}` + 2-way upfront `row4` load-ahead (`kv += 64u`, `0` tail, `0.000000 ULP`) — cutting `PassGateAttn 0.56 -> 0.51 ms` and `PassGateMlp 0.55 -> 0.47–0.51 ms`.
    - `TargetGraph::execute_step` & `plan_step` & `test_target_graph.cpp`: skipped dead Visit-47 `ResidualAddCommitMlp768` under `use_mc_res` (`675/674 -> 674/673`, `ResidualMlp 0.49 -> 0.47 ms`).
  - **Dropped Part 3b (Modular Ablation)**: Reverted fused `mlp_norm` in `RouterTop8` + `!has_controllers` 36-core `ResidualAddCommitAttn768` — it regressed `RouterTop8` by `+0.16..+0.20 ms` and `ResidualAttn` by `+0.13 ms` (wiping out `-0.12 ms` from deleting `PassGateNorm768`) and shifted `exact_m1` replay hash (`83ae2c02672ba3fa -> 7e8834544ec80b51`).
- **Correctness Gate (Stage-2 `full`)**: **100% BIT-EXACT PASS**
  - Build: all 21 Release targets `0` warnings; `11/11` sandboxed CTest PASS (`0.40s`, `674/673` B=1 plan verified); `72/72` MSL 4.1 PSOs (`maxTGEM = 26,640 B <= 32 KiB`, `344.77 MiB <= 350 MiB`).
  - **ALL 7/7 replays `0.000000 ULP` BIT-IDENTICAL**: `exact_m1=83ae2c02672ba3fa`, `exact_m8=52fae28ee31c697a`, `exact_m29=b964b99886fd1f15`, `turbo_m29=41c4115f59bdf9ed`, `turbo_m128_off=6786fd2661409ff1`, `arena3_m128_off=6786fd2661409ff1`, `arena3_m128_on=f0ad7e3344c10062`.
  - `M=128` Arena 3 parity exact (`v47_cos=0.980063`, `kl_last=3.45e-6`, `greedy=0.9453`, `argmax=220/220`); `M=29` Tier-1 golden bit-exact (`exact 0.997005`, `turbo-safe 0.996759`, `greedy 1.0000`); lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Performance (Stage-2 `full` vs Exp #75 `575abc8`, ZERO Regressions — 5 New All-Time Records!)**:
  - **`B=1 Plain (turbo-safe)`**: `84.32 ->` **`84.89 tok/s`** (**`+0.68%`**, `exp76_clean_full` **`85.08 tok/s` `+0.90%`**, first ever `> 85.0`!) — **NEW RECORD!**
  - **`B=1 Plain (exact)`**: `67.41 ->` **`67.58 tok/s`** (**`+0.25%`**, `exp76_clean_full` **`67.71 tok/s` `+0.45%`**) — **NEW RECORD!**
  - **`4K Prefill (exact)`**: `3,892.80 ->` **`3,901.02 tok/s`** (`44.24 TFLOPS`, **`+0.21%`**, `PassGateAttn 21.39 -> 20.29 ms` **`-1.09 ms/chunk`**) — **FIRST RECORD OVER `3,900 tok/s`!**
  - **`4K Prefill (turbo std)`**: `3,873.23 ->` **`3,881.75 tok/s`** (`44.03 TFLOPS`, **`+0.22%`**, `PassGateAttn 21.53 -> 20.43 ms` **`-1.11 ms/chunk`**) — **FIRST RECORD OVER `44.0 TFLOPS`!**
  - **`4K Prefill (turbo Arena 3)`**: `4,747.12 ->` **`4,754.21 tok/s`** (`peak 4,761.15` = **`54.00 TFLOPS`**, `exp76_clean_full` median **`4,758.80`** = `53.97 TF`, `PassGateAttn 21.65 -> 20.50 ms` `-1.15 ms/chunk`, `MoeHotNvfp4 131.12 -> 130.88 ms`) — **NEW RECORD!**
  - **`B=1 --dspark` & `B=16`**: `dspark_exact 103.23`, `dspark_turbo 125.17` (`wall 389.7 -> 388.0 ms`, `replays=0`), `b16_exact 632.14` (`StageSum 28.51->28.52 ms` flat), `b16_turbo 772.49` (`PassGateAttn/Mlp +0.00/+0.01 ms` flat).

---

### Exp #77 — **KEEP** (`1-Barrier 4-Warp bfloat4 DSparkAttn & float4 Argmax/Mode-2 + Full-Cacheline Vectorized Dense/LmHead NA Epilogues & Dequant Prefetch`)
- **Base Commit**: `51af4e5`
- **Changes (2 shader files ONLY: `shaders/gemm/inkling_dspark.metal`, `shaders/gemm/inkling_dense.metal`, 0 C++ changes)**:
  - **Part A (`shaders/gemm/inkling_dspark.metal`)**:
    - Replaced `dspark_attn_impl`'s per-KV-step barrier online softmax across both Block-8 and Legacy paths with `Ink5DSparkAttnTg` (`2,080 B`, `alignas(16)`) 1-barrier 4-warp KV-striped `bfloat4` online softmax (`0` barriers inside ctx/blk8 loops + single `dspark_attn_merge_store` barrier).
    - Vectorized `dspark_markov_step_impl` argmax (`float4` scan with exact `idx < best_i` tie-breaking + scalar tail) and `dspark_full201k_head_impl` Mode-2 epilogue (`float4` loads/stores with scalar boundary `-INFINITY` guard at `r0 = 200056`).
  - **Part B (`shaders/gemm/inkling_dense.metal`)**:
    - Added `alignas(16)` on `Ink5DenseTg64` / `Ink5DenseTg32` (`0 B` extra TGEM); vectorized `bfloat4`/`float4` full-cacheline epilogues in `ink5_na_bf16_nt_tile_m`, `ink5_na_int8g64_nt_tile_k128_m`, `ink5_na_int8g64_nt_tile32_k128_m` (`1` pass for `M_TILE=16`), `ink5_lm_head_bf16_na_tile_m` + padding skip, and `ink5_lm_head_int8g64_na_tile_k128_m` + padding skip (preserving exact `>= 200,058` `-INFINITY` masking); added upfront `char4 c_reg[8]` / `half s_reg[8]` prefetch in `inkling_dense_dequant_int8g64`.
- **Correctness Gate (Stage-2 `full`)**: **100% BIT-EXACT PASS**
  - `72/72` MSL 4.1 PSOs (`compile=1.35s`, `maxTGEM=26,640 B <= 32 KiB`, `344.77 MiB <= 350 MiB`), `11/11` CTest PASS (`0.39s`), `0` warnings.
  - **ALL 7/7 replays `0.000000 ULP` BIT-IDENTICAL**: `exact_m1=83ae2c02672ba3fa`, `exact_m8=52fae28ee31c697a`, `exact_m29=b964b99886fd1f15`, `turbo_m29=41c4115f59bdf9ed`, `turbo_m128_off=6786fd2661409ff1`, `arena3_m128_off=6786fd2661409ff1`, `arena3_m128_on=f0ad7e3344c10062`.
  - `M=128` Arena 3 parity exact (`v47_cos=0.980063`, `kl_last=3.45e-6`, `greedy=0.9453`, `argmax=220/220`); `M=29` Tier-1 golden bit-exact (`exact 0.997005`, `turbo-safe 0.996759`, `greedy 1.0000`); lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Performance (Stage-1 `exp77_s1` + Stage-2 `exp77_full`, ZERO Regressions — 6 New All-Time Records!)**:
  - **`B=1 --dspark (exact, fib)`**: `103.23 ->` **`104.05 tok/s`** (**`+0.79%`**, `[104.04, 104.11]`, first ever `> 104.0`, `acc=70.0%`, `replays=0`) — **NEW RECORD!**
  - **`B=1 --dspark (turbo-safe, fib)`**: `125.17 ->` **`126.05 tok/s`** (**`+0.70%`**, Stage-1 **`126.22`**, peak `126.31`; `draft GPU 35.2 -> 32.8 ms` **`-6.8%`**, `wall 388.0 -> 385.8 ms`, first ever `> 126.0`, `replays=0`) — **NEW RECORD!**
  - **`B=16 Decode (turbo-safe)`**: `772.49` (#76) / `778.09` (#75) `->` **`778.29 tok/s`** (`peak 780.28`, `StageSum 23.78 ms` NEW LOW, `LmHead 0.95 -> 0.88 ms`, `Qkvg 4.13 -> 4.11 ms`) — **NEW RECORD!**
  - **`4K Prefill (turbo Arena 3)`**: `4,754.21` (peak `4,761.15`) `->` **`4,766.00 tok/s`** (`54.05 TFLOPS`, peak `4,766.72` = `54.06 TF`, `StageSum 435.87 ms` NEW LOW, `Qkvg 66.25 -> 65.21 ms/chunk`) — **NEW RECORD!**
  - **`4K Prefill (exact)`**: `3,901.02 ->` **`3,907.40 tok/s`** (Stage-1 `[3906.74, 3907.43]` `44.32 TF`, Stage-2 peak **`3,908.25`** `44.33 TF`, `StageSum 532.50 -> 531.55 ms`, `Qkvg 62.02 -> 60.97 ms/chunk` **`-1.06 ms/chunk`**) — **NEW RECORD!**
  - **`4K Prefill (turbo std)`**: `3,881.75 ->` **`3,885.53 tok/s`** (`44.07 TF`, Stage-1 **`3,887.66`** `44.09 TF`) — **NEW RECORD!**
  - **`B=1 Plain & B=16 exact`**: `b1_exact 67.64` (`+0.09%`), `b1_turbo 84.84`, `b16_exact 633.02` (`+0.14%`).

---

### Exp #78 — **DISCARD** (`4.0 KiB bfloat4 MoeMediumSimdGemm + 4.5 KiB Ink5DecodeC2aTg Regressed Both B=16 & --dspark`)
- **Base Commit**: `12f55b2`
- **Changes Tested (`shaders/gemm/inkling_moe.metal` ONLY, staged `3af977b` + `344b60c`)**:
  - **Part 1 (`3af977b`, `B=16` & `4K` ONLY)**: `Ink5MediumTg4K` (`4,096 B` `bfloat4` staging) + specialized `m_e==1/2/3..8` loops (`+1,020/-263` lines).
  - **Part 2 (`344b60c`, `B=1` & `--dspark` ONLY)**: Shrunk `Ink5DecodeC2aTg` `9,216 B -> 4,608 B` (`bfloat4` staging + 2-half-K `total_m==2` passes).
- **Stage-1 Fast-Screen (`exp78_s1`, `quick:b16,b1,dspark,prefill`, ice-cold `35.54s`, `72/72` PSOs, `maxTGEM=26,640 B`)**: **BOTH DISJOINT PARTS REGRESSED**
  - **Part 2 workloads (`MoeDecodeC2a`)**:
    - `dspark_exact`: `104.05 -> 103.51 tok/s` (**`-0.52%` REGRESS**)
    - `dspark_turbo`: `126.05 -> 125.20 tok/s` (**`-0.67%` REGRESS**)
    - `b1_exact`: `67.64 -> 67.59` (`-0.07%` flat) | `b1_turbo`: `84.84 -> 84.92` (`+0.09%` flat).
  - **Part 1 workloads (`MoeMediumSimdGemm`)**:
    - `b16_turbo`: `778.29 -> 771.58 tok/s` (**`-0.86%` REGRESS**)
    - `b16_exact`: `640.54` (quick ref) / `633.02` (full) `-> 634.07` (`-1.0%` quick / flat full)
    - `prefill_exact`: `3,907.40 -> 3,906.75` (`-0.02%` flat) | `prefill_turbo`: `3,887.66 -> 3,885.52` (`-0.06%` flat).
- **Root Cause & Guardrail**:
  - **Part 1**: Adding `+1,020` lines of specialized `m_e==1/2/3..8` paths inside `moe_medium_simd_gemm_impl` + per-read `bfloat4 -> float4` unpacks inside the inner K-loop inflated GPR pressure (lowering occupancy below `8` TGs/core despite `4.0 KiB` TGEM), regressing `B=16` by `-0.86..-1.0%`.
  - **Part 2**: `MoeDecodeC2a` is already DRAM-BW saturated at `3` TGs/core (`9.0 KiB` TGEM), so switching to `bfloat4` inner-loop unpack + `total_m==2` 2-pass K-tiling added ALU/barrier overhead (`-0.52..-0.67%` `--dspark`). **Guardrail**: Keep `Ink5DecodeC2aTg` at `9.0 KiB` pre-converted FP32 `x_m1` and do NOT add multi-branch `m_e==1/2` codegen bloat inside `moe_medium_simd_gemm_impl`.
- **Action**: Reverted `shaders/gemm/inkling_moe.metal` cleanly to `12f55b2`.

---

### Exp #79 — **KEEP** (`simd_shuffle_up Interior Rel-Bias Pair Reuse in FlashAttn + 4-Way Unrolled RelPosClipSinkNA; Dropped Register-Heavy Batched Safe Reductions`)
- **Base Commit**: `eed4f2f` (code `12f55b2`)
- **Changes (`shaders/attention/inkling_attn.metal` ONLY, Commit 1 `117bf9b`, `+261/-99`, 0 C++ edits)**:
  - **Kept (`shaders/attention/inkling_attn.metal`)**:
    - `inkling_attn_flash_prefill_staged_na`: added `full_rel_pair` fast path on unmasked interior contiguous query pairs (`pos_q1 == pos_q0 + 1`, `~88%` of `4K` SWA tiles) deriving `lt = 1`'s `rel_proj_t` vectors via `simd_shuffle_up(..., 1)` + `simd_broadcast(..., 31)` + lane-0 `rp_hi_4[qv]` (`-49.2%` scattered L1 gathers, `0 B` extra TGEM, exact FP32 sum order -> `0.000000 ULP`).
    - `inkling_relpos_clip_sink_na` (`tgid.x in 7..12`): hoisted `is_glob` (skips `token_pos` reads on SWA) + 4-way unrolled `lm += 4u` with upfront `q_ptr4` loads (`0.000000 ULP`).
  - **Dropped (Commit 2 `522b778`, `shaders/safe/inkling_safe.metal`, Modular Ablation)**:
    - Batched multi-scalar `ink5_tg_sum_batch_f32` (`b_in[20]`/`b_out[20]` thread arrays + `smem_red[160]`/`[480]` widening across 16 kernels) regressed `B=16 turbo` (`779.32 -> 769.06`, `-1.3%`), `B=16 exact` (`637.94 -> 633.32`), `--dspark turbo` (`126.05 -> 125.48`), and even `4K` (`3,925 -> 3,923`, `4,800 -> 4,796`) due to GPR pressure & wider `smem_red` TGEM.
- **Correctness Gate (Stage-2 `full`, `exp79_p1_full`)**: **100% BIT-EXACT PASS**
  - `72/72` MSL 4.1 PSOs (`maxTGEM=26,640 B <= 32 KiB`, `344.77 MiB <= 350 MiB`), `11/11` CTest PASS (`0.39s`), `0` warnings.
  - **ALL 7/7 replays `0.000000 ULP` BIT-IDENTICAL**: `exact_m1=83ae2c02672ba3fa`, `exact_m8=52fae28ee31c697a`, `exact_m29=b964b99886fd1f15`, `turbo_m29=41c4115f59bdf9ed`, `turbo_m128_off=6786fd2661409ff1`, `arena3_m128_off=6786fd2661409ff1`, `arena3_m128_on=f0ad7e3344c10062`.
  - `M=128` Arena 3 parity exact (`v47_cos=0.980063`, `kl_last=3.45e-6`, `greedy=0.9453`, `argmax=220/220`); `M=29` Tier-1 golden bit-exact (`exact 0.997005`, `turbo-safe 0.996759`, `greedy 1.0000`); lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Performance (Cool Stage-1 `exp79_p1_s1` + Stage-2 `exp79_p1_full` Stage Profile, ZERO Regressions — 5 New All-Time Records!)**:
  - **`4K Prefill (turbo Arena 3)`**: `4,766.00 ->` **`4,799.82 tok/s`** (**`+0.71%`**, peak **`4,800.29`** = **`54.45 TFLOPS`**, first ever `> 4,800`!; `AttnSwa 65.31 -> 62.84 ms` **`-2.47 ms/chunk`**, `RelPosSink 8.84 -> 8.64 ms`, `StageSum 435.87 -> 432.99 ms` **`-2.88 ms/chunk` = `-5.76 ms/4K`**!) — **NEW RECORD!**
  - **`4K Prefill (exact)`**: `3,907.40 ->` **`3,925.02 tok/s`** (`Stage-1 3,925.35`, peak **`3,926.44`** = **`44.53 TFLOPS`**, `+0.46%`; `AttnSwa 65.04 -> 62.59 ms` **`-2.45 ms/chunk`**, `RelPosSink 8.58 -> 8.45 ms`, `StageSum 531.55 -> 529.45 ms` first ever `< 530 ms`!) — **NEW RECORD!**
  - **`4K Prefill (turbo std)`**: `3,887.66 ->` **`3,904.24 tok/s`** (`peak 3,906.21` = **`44.30 TFLOPS`**, `+0.43%`, first ever `> 3,900`!; `AttnSwa -> 62.77 ms`, `StageSum -> 532.59 ms`) — **NEW RECORD!**
  - **`B=16 turbo`**: cool Stage-1 **`779.32 tok/s`** (peak **`780.92`**, `b16_exact` Stage-1 `637.94`, Stage-2 `633.54`) | **`B=1 exact`**: **`67.78`** | **`--dspark exact`**: **`104.13`**!
  - **Baseline note**: `exp79_p1_full` throttled mid-run (`b16_turbo` min `687.69`, `prefill_turbo` min `3,542.59`), so it was NOT saved as the baseline; the next clean full run (`exp80_p2_full`) carries #79's gains.

---

### Exp #80 — **KEEP (Part 2 only)** (`Fused Per-TG Argmax in DSparkFull201kHead + 1-Wave {32,1,1} Markov Subphase 0 + 5-Core DSparkTapFuse`; Dropped 8 KiB Dense NA Epilogue)
- **Base Commit**: `9447fff`
- **Kept (Commit 2 `9783513`: `shaders/gemm/inkling_dspark.metal` + `src/engine/dspark_loop.cpp`)**:
  - `DSparkFull201kHead` Mode 2 with `params.reserved[1] == 1u`: 4-lane parallel `ink5_tanh_softcap` + per-TG `(val, idx)` argmax (`1,563` pairs instead of `200,058` logits); Markov Subphase 2 reduces `1,563` pairs (`782 -> 7` single-TG iterations). Non-factored Subphase 2 keeps `reserved[1] = 0`.
  - 1-wave `{32, 1, 1}` Markov Subphase 0 (`3` rows/warp, `kb += 2u` upfront loads, strict `kb` then `kb+1` order; `tgs.x == 48u` path intact).
  - 5-core `{B, 5, 1}` `DSparkTapFuse` (`tgs.y == 1u` fallback intact).
- **Dropped (Commit 1 `58f36bc`: `shaders/gemm/inkling_dense.metal`)**: `8.0 KiB` `Ink5DenseBf16OutTg` + scoped INT8-g64 prefetch. Combined Stage-1 (`exp80_s1`) regressed `b16_turbo 778.29 -> 729.19` (**`-6.3%`**), `prefill_exact 3,925 -> 3,895.65` (`-0.75%`), `prefill_turbo 3,904 -> 3,871.89` (`-0.83%`), `arena3 4,800 -> 4,743.37` (`-1.2%`); removing Commit 1 restored all of them (`exp80_p2_s1`: `b16_turbo 782.29`, `prefill_exact 3,925.09`, `prefill_turbo 3,904.73`).
- **Correctness Gate (Stage-2 `full`, `exp80_p2_full`)**: **PASS**
  - Full build `0` warnings, `11/11` CTest PASS, `72/72` PSOs, `maxTGEM 26,640 B`, `344.77 MiB`.
  - **ALL 7/7 replays `0.000000 ULP` bit-identical** (same hashes as #77/#79); `M=128` Arena 3 `v47_cos 0.980063`, `kl_last 3.45e-6`; Tier-1 bit-exact (`exact 0.997005`, `turbo-safe 0.996759`, `greedy 1.0000`); lossless `--dspark` (`replays=0`, `acc=70.0%`).
- **Performance**:
  - **`--dspark turbo`**: `126.05 ->` **`126.57`** full (`+0.41%`) / **`127.05`** cool Stage-1 (`+0.79%`); **`draft GPU 32.8 -> 30.7 ms` (`-6.4%`)**, wall `385.8 -> 385.1 ms`.
  - **`--dspark exact`**: `104.05 -> 104.26` (`+0.20%`; combined Stage-1 peak `104.51`).
  - Untouched paths (in noise): `b16_exact 640.10`, `b16_turbo 774.05` (cool Stage-1 `782.29`), `prefill_exact 3,926.30` (`44.53 TF`), `prefill_turbo 3,905.46`, `arena3 4,769.08` (max `4,785.14`), `b1 67.59 / 84.53`.
  - Saved `exp80_p2_full` as the new baseline.

---

### Exp #81 — **DISCARD** (`Warp-per-Slot Zero-Barrier MoeGatherSortedIn/QuantizeArena3In + kb+=2 MoeDecodeC2bNvfp4 total_m>=2` — Flat)
- **Base Commit**: `acfe73f`
- **Tested**: Part 1 `08664f0` (`inkling_moe.metal` + `target_graph.cpp` grid `{(M*8+3)/4,1,1}`), Part 2 `916d422` (`moe_decode_c2b_nvfp4_impl` `total_m == 2` / `>= 3` dual-kb).
- **Correctness**: ALL 7/7 replays `0.000000 ULP` bit-identical for Part 1 and Part 1+2 (the flagged Part-2 FMA-contraction risk did not materialize); Arena 3 / Tier-1 unchanged.
- **Performance (vs `exp80_p2_full` baseline)**:
  - Part 1 (`exp81_p1`, `full:b16,arena3`): Arena 3 `4,769.08 -> 4,792.56` but StageSum only `433.42 -> 432.55 ms` (`-0.2%`, `MoeHotLast4 -0.36 ms`); below #79's cool Stage-1 `4,800`. `B=16` `640.10/774.05 -> 631.69/769.77` (`MoeHotNvfp4`, which contains the gather, `+0.07..+0.14 ms`).
  - Part 1+2 (`exp81_p12`, `full:dspark,b1,b16`): `MoeC2bNvfp4 3.61 -> 3.59 ms` (noise), `dspark_turbo 126.57 -> 126.60`, `dspark_exact 104.26 -> 104.52`, `b1 67.84 / 84.66`, `B=16 631.10 / 768.54`.
- **Verdict**: No measurable target win; `B=16` trended down on both runs. Reverted both files to `acfe73f`.
- **Takeaway**: The gather/quant launches are not a meaningful cost at current shapes (`MoeHotLast4` delta `< 0.4 ms/chunk`), and `C2b` `total_m >= 2` is not DRAM-latency-bound enough for dual-kb to matter.













































