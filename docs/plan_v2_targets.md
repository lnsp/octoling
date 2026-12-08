# Inkling 2 Mini — Apple M5 Max Metal 4.1 Inference Engine: Plan v2 Roofline Targets

> [!NOTE]
> Commit SHAs in this document refer to the private pre-publication development history. The public repository starts from a single squashed commit.

**Baseline Commit**: `b75055b` (`Exp #58`, 45 KEEP / 13 DISCARD — all 9/9 Plan v1 targets achieved)  
**Target Hardware**: Apple M5 Max (`applegpu_g17s`, 40 GPU Cores, 128 GiB Unified LPDDR5X, 48 MiB SLC, 32 KiB TGEM/core, Metal 4.1 / MPP `matmul2d`)

---

## 1. Live Hardware Physics Ground Truth (`docs/env_capabilities.md`)

All Plan v2 targets are anchored strictly to measured live silicon ceilings on this exact 40-core M5 Max GPU:

| Subsystem / Primitive | Measured M5 Max Ceiling | Theoretical / Spec | Utilization & Architectural Notes |
|---|---:|---:|---|
| **UMA DRAM Streaming Bandwidth** | **`541.8 GB/s`** peak / **`486.1 GB/s`** sustained | `614.0 GB/s` | `88.2%` peak efficiency (`256 MiB` GPU blit/copy) |
| **FP16 × FP16 → FP32 NA (`matmul2d` `64×64`)** | **`71.16 TFLOPS`** | ~`76 TFLOPS` | Fastest floating-point NA pipe (`+13.0%` over BF16!) |
| **BF16 × BF16 → FP32 NA (`matmul2d` `64×64`)** | **`62.96 TFLOPS`** (`63.14` peak) | ~`67 TFLOPS` | Current dense prefill NA pipe (`exact` & `turbo` `M>=256`) |
| **INT8 × INT8 → INT32 NA (`matmul2d` `128×64`)** | **`123.29 TOPS`** (`126.0` peak) | ~`135 TOPS` | **`1.73×–1.96×`** FP16/BF16 NA ceiling (powers Arena 3 MoE) |
| **MSL 4.1 Native `FP16 × FP4_E2M1 → FP32` NA** | **`53.12 TFLOPS`** | — | Multiplane `tensor_blockwise` (`block=32`, `UE8M0` scale) |
| **MSL 4.1 Native `MXFP8 (E4M3 + UE8M0/32)` NA** | **`47.27 TFLOPS`** | — | Matches `L20..L23` OCP MXFP8 expert format natively |
| **Intra-Encoder `VisibilityOptions::Device` Barrier** | **`~1.45 µs`** | — | Barrier deletion alone yields `<0.1 ms` unless freeing DRAM/cores |
| **`--profile-stages` Counter Timestamp Overhead** | **`~4.15 µs / dispatch`** | — | Adds `~2.75 ms` at `675` dispatches (`B=1`), `~8.5 ms` per `2K` prefill |

---

## 2. Master Plan v2 Roofline Target Table (All 9 Workloads)

| Workload | Precision / Mode | v1 Base (`efa2f6c`) | v1 Target | v2 Base (`b75055b`) | M5 Max Physical Wall | **Plan v2 Target** | Required v2 Gain |
|---|---|---:|---|---:|---:|---|---:|
| **`B=1` Plain Decode** | `exact` | `34.76 tok/s` | `62–72` | **`65.72–65.92 tok/s`** (`15.17 ms`) | `~88 tok/s` (`11.35 ms`) | **`70.0 – 74.0 tok/s`** (`13.5–14.3 ms`) | **`+6.5% to +12.5%`** |
| **`B=1` Plain Decode** | `turbo-safe` | `39.50 tok/s` | `82–96` | **`81.84–82.08 tok/s`** (`12.18 ms`) | `~122 tok/s` (`8.20 ms`) | **`90.0 – 96.0 tok/s`** (`10.4–11.1 ms`) | **`+10.0% to +17.0%`** |
| **`B=1 --dspark` Lossless** | `exact` | `13.05 tok/s` | `90–110` | **`102.68–103.03 tok/s`** (`9.71 ms/tok`) | `~145 tok/s` (`6.90 ms/tok`) | **`115.0 – 126.0 tok/s`** (`7.9–8.7 ms/tok`) | **`+12.0% to +22.5%`** |
| **`B=1 --dspark` Lossless** | `turbo-safe` | `12.55 tok/s` | `118–142` | **`123.48–123.94 tok/s`** (`8.07 ms/tok`) | `~180 tok/s` (`5.55 ms/tok`) | **`140.0 – 155.0 tok/s`** (`6.5–7.1 ms/tok`) | **`+13.0% to +25.0%`** |
| **`B=16` Concurrent Decode** | `exact` | `44.63 tok/s` | `380–460` | **`589.52–592.15 tok/s`** (`27.02 ms/step`) | `~1,150 tok/s` (`13.9 ms/step`) | **`660.0 – 730.0 tok/s`** (`21.9–24.2 ms/step`) | **`+11.5% to +23.5%`** |
| **`B=16` Concurrent Decode** | `turbo-safe` | `45.66 tok/s` | `480–600` | **`719.38–720.00 tok/s`** (`22.22 ms/step`) | `~1,480 tok/s` (`10.8 ms/step`) | **`820.0 – 900.0 tok/s`** (`17.8–19.5 ms/step`) | **`+14.0% to +25.0%`** |
| **`4K` Prefill (`S=4096, C=2048`)** | `exact` | `760.80 tok/s` | `3,400–4,300` | **`3,660–3,662 tok/s`** (`41.54 TF`) | `~5,350 tok/s` (`60.7 TF`) | **`4,100 – 4,450 tok/s`** (`46.5–50.5 TF`) | **`+12.0% to +21.5%`** |
| **`4K` Prefill (`S=4096, C=2048`)** | `turbo` std | `733.85 tok/s` | `—` | **`3,679–3,680 tok/s`** (`41.74 TF`) | `~5,500 tok/s` (`62.4 TF`) | **`4,150 – 4,500 tok/s`** (`47.1–51.0 TF`) | **`+12.8% to +22.3%`** |
| **`4K` Prefill (`S=4096, C=2048`)** | `turbo Arena 3` | `733.85 tok/s` | `4,500–5,500` | **`4,564–4,570 tok/s`** (`51.84 TF`) | `~6,750 tok/s` (`76.6 TF` eff) | **`5,200 – 5,650 tok/s`** (`59.0–64.1 TF`) | **`+13.8% to +23.6%`** |

---

## 3. Non-Negotiable Hard Invariants (Strictly Enforced Across Phase 2)

Every KEEP commit in Phase 2 must satisfy all 8 invariants simultaneously:
1. **Zero Warnings**: `0` C++23 and `0` MSL 4.1 compiler warnings across all `67+` PSOs.
2. **Full Test Suite**: `10/10` CTest green inside sandbox (`test_target_graph` live Metal 4.1 cold/warm archive compile + invariants).
3. **TGEM Ceiling**: `max_tgem_bytes <= 32,768` (`32.0 KiB`; currently `26,640 B`, with performance-critical NA kernels targeting `8.0 KiB` or `16.0 KiB` for `2–4` TGs/core).
4. **Static Scratchpad Budget**: `peak_scratchpad_mib <= 350.00 MiB` at `C = 2048` (currently `344.77 MiB`, zero dynamic per-step allocations).
5. **Safe Control-Plane Math**: `#pragma STDC FP_CONTRACT OFF` + `MTLMathModeSafe` preserved on all sensitive control-plane paths (`PassGate`, `BlockAttnRes`, `SConv`, `RMSNorm`, `ValueNorm`, `RelPos`, `RouterTop8`).
6. **Vocabulary Padding Safety**: Hard `-INFINITY` mask on all `vocab_id >= 200,058` across target, speculative, and grammar paths (`vocab_pad_safe = true`).
7. **Bit-Exact Deterministic Replay**: `max_logits_ulp == 0` across all 7 live GPU replay checks (`exact_m1`, `exact_m8`, `exact_m29`, `turbo_m29`, `turbo_m128_off`, `arena3_m128_off`, `arena3_m128_on`), `0` NaNs, Tier-1 `M=29` argmax `89431`, Arena 3 `M=128` parity (`argmax == 220`, `greedy_match >= 0.93`).
8. **100% Lossless `--dspark`**: `replays == 0`, exact greedy token parity with `K=0` target decode on `short_math` and `code_fibonacci`.

---

## 4. First-Principles Stage-by-Stage Millisecond Budgets

### 4.1 `B=1` Plain Decode (`N=3`, 48 Visits, `675` Dispatches)

**First-Principles Byte & Bandwidth Audit**:
- **Active Weights/Token**: `5.497 GB` (`exact`) and `3.842 GB` (`turbo-safe`).
- **Key Physics Discovery**: Our heavy GEMVs are ALREADY at **`90%–98%` of measured `541.8 GB/s` DRAM bandwidth** (`Qkvg`: `1.812 GB / 3.43 ms = 528 GB/s` exact, `0.934 GB / 1.88 ms = 497 GB/s` turbo; `MoeC2a+C2b`: `2.39 GB / 4.95 ms = 483 GB/s`; `LmHead`: `580+ GB/s` SLC+DRAM)!
- **Where the Remaining Milliseconds Live**:
  1. **Control Plane + Attention Tail**: `ResidualAttn + ResidualMlp + PassGateAttn + PassGateMlp + RelPosSink + RouterTop8 + SConvAttn + SConvMlp + AttnSwa/Global` consumes **`6.48 ms` profiled (`~3.95 ms` unprofiled) to move `< 0.24 GB` (`< 0.48 ms` DRAM floor!)** — **`~3.45 ms` of pure launch/barrier/1-TG serialization latency**! In particular, Exp #58 parallelized `M==1` Post-Attn across 36 cores, leaving **`M==1` Post-MLP (`SConvMlp 0.24 ms + ResidualMlp 0.92 ms = 1.16 ms` profiled)** still serialized on `{1,1,1}` 1-TG, and `SConv` + `Residual` + `PassGate` still split across multiple dispatches.
  2. **`WoProj`**: `0.679 GB / 1.72 ms = 395 GB/s` (`exact`) and `0.350 GB / 1.17 ms = 299 GB/s` (`turbo`) — `0.30–0.40 ms` above DRAM floor due to `{144, 1}` partial-wave tail (`144` TGs vs `160–200` full 40-core wave).

| Stage Group (`48` visits unless noted) | Active Bytes (`exact` / `turbo`) | DRAM Floor (`@ 520 GB/s`) | `b75055b` Profiled (`exact` / `turbo`) | Est. Unprofiled (`exact` / `turbo`) | **Plan v2 Unprofiled Budget (`exact` / `turbo`)** | Primary v2 Mechanism |
|---|---:|---:|---:|---:|---:|---|
| **`QkvgDecode`** | `1.812 / 0.934 GB` | `3.48 / 1.80 ms` | `3.43 / 1.88 ms` | `3.23 / 1.69 ms` | **`3.20 / 1.66 ms`** | Near DRAM ceiling (preserve 256-TG wave) |
| **`MoeC2a + MoeC2b` (L0–19 + L20–23)** | `2.392 / 2.275 GB` | `4.60 / 4.38 ms` | `4.96 / 4.90 ms` | `4.56 / 4.50 ms` | **`4.38 / 4.32 ms`** | Last-4 MXFP8/INT8-g64 & C2b combine trim |
| **`WoProj` (`WoDecode`)** | `0.679 / 0.350 GB` | `1.31 / 0.67 ms` | `1.72 / 1.17 ms` | `1.53 / 0.98 ms` | **`1.36 / 0.78 ms`** | Full-wave `{144->192/288}` or fused `Wo+SConvAttn` |
| **`LmHead` + `Embed` + `FinalNorm`** (1×) | `0.931 / 0.484 GB` | `1.79 / 0.93 ms` | `1.61 / 0.83 ms` | `1.59 / 0.81 ms` | **`1.56 / 0.79 ms`** | 36-core `M==1` `FinalNorm` partial reuse |
| **`SConvAttn + ResidualAttn`** | `0.068 / 0.068 GB` | `0.13 / 0.13 ms` | `1.68 / 1.64 ms` | `1.28 / 1.24 ms` | **`0.88 / 0.85 ms`** | Single-dispatch 36-core `SConvAttn` + Pre-MLP |
| **`SConvMlp + ResidualMlp`** | `0.075 / 0.075 GB` | `0.14 / 0.14 ms` | `1.16 / 1.15 ms` | `0.78 / 0.77 ms` | **`0.40 / 0.39 ms`** | **Exp #59**: Symmetric 36-core `M==1` Post-MLP |
| **`PassGateAttn + PassGateMlp`** (24×) | `0.151 / 0.151 GB` | `0.29 / 0.29 ms` | `1.06 / 1.03 ms` | `0.60 / 0.57 ms` | **`0.40 / 0.38 ms`** | **Exp #59+**: On-the-fly `3In` `mc_part2` + `Up+Norm` fuse |
| **`RelPosSink + AttnSwa + AttnGlobal`** | `0.078 / 0.056 GB` | `0.15 / 0.11 ms` | `1.68 / 1.66 ms` | `1.28 / 1.26 ms` | **`1.02 / 0.96 ms`** | **Exp #60+**: 4-op `2m8` FP8 KV + wider `M=1` `wr_du` |
| **`RouterTop8` (fused Top-8 + Plan)** | `0.028 / 0.028 GB` | `0.05 / 0.05 ms` | `0.66 / 0.66 ms` | `0.46 / 0.46 ms` | **`0.38 / 0.36 ms`** | Fused post-norm / 2-row warp router |
| **Total `ms/tok` → `tok/s`** | `5.50 / 3.84 GB` | `10.58 / 7.39 ms` | `18.05 / 14.99 ms` | **`15.17 / 12.18 ms`** (`65.9 / 82.1`) | **`13.58 / 10.49 ms` → `73.6 / 95.3 tok/s`** | **Hits `70–74` (`exact`) & `90–96` (`turbo`)** |

---

### 4.2 `B=1 --dspark` Lossless Speculative Decode (`code_fibonacci`, `38` Post-Prefill Tokens, `11` Steps, `70.0%` Acceptance)

**First-Principles Audit of the `306.6 ms` (`turbo`, `123.9 tok/s`) & `368.8 ms` (`exact`, `103.0 tok/s`) Decode Wall**:
1. **`prefill_dspark_ctx_kv` (`14.95 ms` = `1.36 ms/step` = `4.9%` of unprofiled turbo wall!)**: Currently submits a **separate synchronous command buffer** between verify and draft that loops `for (t = 0; t < A; ++t)` launching `A` serial `{1,1,1}` `DSparkTapFuse` dispatches + `3*A` serial `{56,1,1}` `DSparkQkvCtx` dispatches (where **`40` of `56` TGs (`71%`!) wastefully compute dummy single-token Q/K/V on `mask_embed` when ONLY `16` TGs (`K_ctx/V_ctx`) are needed**, AND the `A`-th token is immediately recomputed inside `draft_batch`!). Batching `A - 1` tokens into `{A-1, 1, 1}` TapFuse + `{16, A-1, 1}` `K_ctx/V_ctx`-only inside the **`draft_batch` command buffer** eliminates 11 extra CB commits/CPU waits and `~90%` of `ctx_kv` GPU work (`-13 ms` wall!).
2. **`draft_gpu` (`34.4 ms` = `3.13 ms/step` turbo; `~58 ms` = `5.27 ms/step` exact)**: Block-8 DFlare's 3-layer `Qkv` + `9216`-dim SwiGLU MLP (`179 MB` W4 in turbo, `358 MB` BF16 in exact) still runs scalar/SIMD GEMV (`dspark_gemm_4x64_bf16in_to_tg_f32`) instead of **M5 Max `matmul2d` `M_TILE=16` Neural Accelerators** over the 8 block tokens!
3. **`verify_gpu` (`M = 5`, `11` steps: `317.2 ms` profiled / `~260 ms` unprofiled = `23.6 ms/step` turbo; `~292 ms` unprofiled = `26.5 ms/step` exact)**:
   - `MoeC2a + MoeC2b` (`13.85 ms/step` prof = `48%` of verify): `total_m == 2` bucket (`~18%` of active experts at `M=5`) lacks `kb += 2` dual-load prefetch; `MoeBuildPlan` (`1.39 ms/step` prof) + `SConvAttn` (`0.93 ms/step` prof vs `SConvMlp` `0.24 ms/step`!) + `Qkvg/WoProj` (`4.40 ms/step` prof at `M=5`) have `~3.2–4.0 ms/step` (`-35 to -44 ms` across 11 steps!) of reducible overhead.

| Component (`11` Steps = `38` Post-Prefill Tokens) | `b75055b` Unprofiled Wall (`exact` / `turbo`) | **Plan v2 Wall Budget (`exact` / `turbo`)** | Savings (`exact` / `turbo`) | Primary v2 Mechanism |
|---|---:|---:|---:|---|
| **`verify_gpu` (`11 × M=5` steps)** | `291.5 / 258.0 ms` (`26.5 / 23.5 ms/step`) | **`252.0 / 218.0 ms`** (`22.9 / 19.8 ms/step`) | `-39.5 / -40.0 ms` | `total_m==2` C2a dual-kb, `M in 2..8` `Qkvg/Wo`, `SConvAttn` & `MoeBuildPlan` trim |
| **`draft_gpu` (`11 × Block-8` + Rank-256 Head)** | `57.5 / 32.5 ms` (`5.23 / 2.95 ms/step`) | **`36.5 / 21.0 ms`** (`3.32 / 1.91 ms/step`) | `-21.0 / -11.5 ms` | Block-8 DFlare NA `matmul2d` (`M_TILE=16`) + `K_ctx` dedup |
| **`prefill_dspark_ctx_kv` (`A-1` accepted ctx)** | `15.0 / 13.5 ms` (`1.36 / 1.23 ms/step`) | **`1.8 / 1.5 ms`** (`0.16 / 0.14 ms/step`) | `-13.2 / -12.0 ms` | Folded into `draft_batch` CB, `{16, A-1, 1}` `K_ctx/V_ctx`-only (`0` extra CB sync) |
| **`sconv_copy` + Host / Sampling Overhead** | `4.8 / 2.6 ms` | **`3.2 / 2.0 ms`** | `-1.6 / -0.6 ms` | Fast host loop & zero-stall CB handoff |
| **Total `38`-Tok Wall (`39` Tok Output) → `tok/s`** | **`368.8 / 306.6 ms`** (`103.0 / 123.9 tok/s`) | **`293.5 / 242.5 ms` → `129.5 / 156.7 tok/s` (`38/wall`: `129.5 / 156.7`)** | **`-75.3 / -64.1 ms`** | **Hits `115–126` (`exact`) & `140–155` (`turbo`)** |

---

### 4.3 `B=16` Concurrent Decode (`16` Streams, `867` Dispatches)

**First-Principles Smoking-Gun Audit**:
- In `B=16` homogeneous decode, all 16 tokens route to 8 hot experts (`count=16`, `M_TILE=16`), reading the **EXACT SAME active weight bytes once as `B=1`** (`5.50 GB` exact → `10.6 ms` DRAM floor; `3.84 GB` turbo → `7.4 ms` DRAM floor)!
- Yet `B=16` takes `27.02 ms` (`exact`) and `22.22 ms` (`turbo`) because **`M=16` `SmallNA` kernels read DRAM `1.85×–2.25×` SLOWER than our `M=1` GEMVs**:
  - `Qkvg` at `B=16` takes **`6.49 ms` (`exact`) / `4.21 ms` (`turbo`)** vs **`3.43 ms` / `1.88 ms` at `B=1`** (`+3.06 ms` / `+2.33 ms` penalty for reading the exact same weights!!). Why? `DenseGemmFp16SmallNA` (`{128, 1}` = `3.2` TGs/core, unpipelined `dynamic_extent`) and `DenseGemmInt8G64SmallNA` (`PREFETCH_W = false` on `Qkvg`, `18` TG barriers/tile stalling DRAM MLP) achieve only `220–280 GB/s`!
  - `WoProj` at `B=16` takes **`3.19 ms` (`exact`) / `2.18 ms` (`turbo`)** vs **`1.72 ms` / `1.17 ms` at `B=1`** (`+1.47 ms` / `+1.01 ms` penalty!).
  - `MoeHotNvfp4 + Last4` takes **`8.78 ms` (`exact`) / `8.22 ms` (`turbo`)** vs **`4.96 ms` / `4.90 ms` at `B=1`** (`+3.82 ms` / `+3.32 ms` from `27` TG-barrier stalls/tile!).
  - `PassGateAttn+Mlp` (`2.80 ms`, gated out of NA at `M <= 32`!), `MoeBuildPlan` (`2.33 ms` single-TG!), and `RelPosSink` (`1.25 ms`, `{32, 16}` reading `wr_du` `16×` instead of `1×` via `RelPosClipSinkNA`!) burn **`6.38 ms`** on scalar/1-TG paths!

| Stage Group (`B=16` Step) | `b75055b` Profiled (`exact` / `turbo`) | Est. Unprofiled (`exact` / `turbo`) | **Plan v2 Unprofiled Budget (`exact` / `turbo`)** | Primary v2 Mechanism |
|---|---:|---:|---:|---|
| **`MoeHotNvfp4 + MoeHotLast4 + Combine`** | `8.93 / 8.37 ms` | `8.35 / 7.80 ms` | **`7.15 / 6.65 ms`** | `M_TILE=16` double-K-step / software-pipelined `MoeHot` + `bfloat4` Combine |
| **`Qkvg` + `WoProj`** | `9.68 / 6.39 ms` | `9.30 / 6.00 ms` | **`6.90 / 4.20 ms`** | Once-per-visit `M>=16` FP16/BF16 dequant or `N_TILE=32` 4-TG/core pipelined `Qkvg/Wo` |
| **`PassGateAttn + PassGateMlp + AttnRes`** | `3.12 / 3.08 ms` | `2.50 / 2.46 ms` | **`1.45 / 1.42 ms`** | Lower `PassGateDownNA` (`N_TILE=16/32`) + Ozaki `PassGateUpNA` threshold to `M >= 16` |
| **`RelPosSink + RouterTop8 + MoeBuildPlan`** | `3.99 / 4.03 ms` | `3.20 / 3.24 ms` | **`2.15 / 2.15 ms`** | Enable `RelPosClipSinkNA` at `M >= 16` (`1×` `wr_du` read vs `16×`!) + fast `M<=16` `BuildPlan` |
| **`LmHead + ResidualAttn/Mlp + AttnSwa/Global`** | `4.59 / 3.67 ms` | `3.67 / 2.72 ms` | **`3.40 / 2.48 ms`** | 4-op `2m8` FP8 KV decode + `{768}` residual norm |
| **Total `ms/step` → `B=16 tok/s`** | `30.31 / 25.54 ms` | **`27.02 / 22.22 ms`** (`592.2 / 720.0`) | **`21.05 / 16.90 ms` → `760 / 947` ceiling (`21.9–24.2` / `17.8–19.5 ms` = `660–730` / `820–900 tok/s`)** | **Hits `660–730` (`exact`) & `820–900` (`turbo`)** |

---

### 4.4 `4K` Prefill (`S=4096, C=2048` × 2 Chunks, `46.469 TFLOPs` Effective Dense+MoE+Attn Math)

*(All stage timings below are **per `2K` chunk**; multiply by `2` for full `4K` prefill wall ms. At `b75055b`, unprofiled `4K` wall is `1,118.4 ms = 559.2 ms/2K` [`exact`, `3,662 tok/s`], `1,113.1 ms = 556.6 ms/2K` [`turbo` std, `3,680 tok/s`], and `896.2 ms = 448.1 ms/2K` [`turbo Arena 3`, `4,570 tok/s` / `51.84 TFLOPS`].)*

**Five High-Leverage `4K` Prefill Bottlenecks Uncovered at `b75055b`**:
1. **`AttnFlashPrefillStagedNA` Wastes `25.0%` of Every Neural Accelerator Matrix Multiply (`86.0 ms/2K = 172.0 ms/4K`)**: Grouping by `8` integer tokens = `24` GQA rows inside `<32, 64, 128>` (`op_qk`) and `<32, 128, 64>` (`op_pv`) leaves rows `24..31` (`8/32 = 25%`) zeroed on every NA call! Moving pre-scaled `half` `Q_packed[8][3*M][128]` into dead Zone-2 SLC (`args.va_q_buf - q_packed_bytes`, freeing `6,144 B` TGEM while keeping `tg.s[32*64]` and `tg.p[32*64]` separate at `13.2 KiB <= 16 KiB` = `2` TGs/core!) unlocks **exact `32`-row GQA tiles (`32/32 = 100.0%` NA utilization, `8,8,8,8` symmetric 4-SG softmax, `192` vs `256` tiles = `-25.0%` fewer `op_qk` & `op_pv` NA matmuls → `-16 to -20 ms/2K = -32 to -40 ms/4K`)**!
2. **`turbo` & `Arena 3` `Qkvg + WoProj` (`90.9 ms/2K = 181.8 ms/4K`) Dequantizes INT8-g64 → `bfloat` (`62.96 TFLOPS` Pipe) Instead of `half` (`71.16 TFLOPS` Pipe!)**: INT8-g64 weight scales are ALREADY `half`! Dequantizing `M >= 256` weights to `half` in `va_moe_slot_buf` + converting `[M, 2304/3072]` activations to `half` unlocks M5 Max's **`71.16 TFLOPS` `FP16 × FP16 → FP32` NA pipe (`+13.0%` higher hardware ceiling than BF16, with 10-bit vs 7-bit mantissa precision!)**, saving **`~9–11 ms/2K` (`-18 to -22 ms/4K`)**!
3. **`SConvKvStore` (`12.23 ms/2K = 24.5 ms/4K`) Launches `1.57M` Tiny 1-Head TGs & Scalar Global `weight_proj` GEMVs**: On the 8 Global visits, `inkling_sconv_kv_dynamic_vnorm` runs `32,768` scalar `bfloat4` GEMVs re-reading `weight_proj [32, 2304]` `2,048` times instead of **1 BF16 NA `matmul2d`** (`< 0.15 ms/visit`!), and `SConvKVStatic` launches `{16, 2048}` 1-head TGs instead of multi-head `{4..8, M}` coalesced TGs (`-7 to -8.5 ms/2K = -14 to -17 ms/4K`!).
4. **`MoeSerialCombine (9.56 ms/2K) + SConvMlp (5.80 ms/2K) + SConvAttn (6.19 ms/2K) + Residual/PassGate Norm (`63.6 ms/2K`) = `85.2 ms/2K` (`170.4 ms/4K`!) of Memory-Bound Round-Trips**:
   - `MoeSerialCombine` uses 2-byte scalar `bfloat` loads (`s0[c]..s7[c]`) instead of `bfloat4`, and writes `18.9 MiB` FP32 `va_sublayer_out` only for `SConvMlp` to immediately re-read `va_sublayer_out` and write `18.9 MiB` `blocks[6]` (`3.62 GB/2K = 7.25 GB/4K` redundant DRAM traffic!). Vectorizing `bfloat4` + fusing `MoeSerialCombine + SConvMlp` saves `~7–8 ms/2K` (`-14 to -16 ms/4K`)!
   - `BlockAttnRes` (`ResidualAttn 15.3 + ResidualMlp 19.4 + PassGateAttn 21.5 + PassGateMlp 7.5 = 63.7 ms/2K`) re-computes `inv_rms_s[n]` (`sum_sq` of completed `blocks[0..3][tok]`, `94 MiB > 48 MB SLC`!) **96 separate times per token** across 48 visits instead of caching the 4 static `float inv_rms_block[4][M]` scalars (`32 KiB` total!) when each block is committed at `L0/L6/L12/L18`, and uses strided scalar `d = tid + i*256` loads instead of cacheline-coalesced `float4`!
5. **`MoeHotNvfp4` (`241.4 ms/2K` on `exact`/`turbo` std; `130.8 ms/2K` on `Arena 3`) & `MoeHotLast4` (`29.9 / 22.3 ms/2K`)**:
   - On `exact`/`turbo` std, `M_TILE == 64` software-pipelined `ink5_prefetch_nvfp4_4pkts` was never re-enabled after `ushort4` was discarded in Exp #19 (`-11.4%` proven at `M_TILE <= 32` in Exp #21 → `-22 to -28 ms/2K = -44 to -56 ms/4K`!), plus `L20..L23` `MoeHotLast4` (`29.9 ms/2K` exact) matches MSL 4.1 native `MXFP8` `tensor_blockwise` (`47.3 TFLOPS`) or pipelined unpack!
   - On `Arena 3` (`130.8 ms/2K`), `MoeQuantizeArena3In` Phase 1 quantizes `moe_in[tok]` **`8×` redundantly** across `16,384` slots instead of **`1×` across `2,048` tokens (`8×` fewer Phase-1 TGs & DRAM writes!)**, and Phase 2 uses 1-byte scalar `int8_t` stores + TG barriers instead of barrier-free 1-SG/slot `bfloat4`/`char4` (`-10 to -14 ms/2K = -20 to -28 ms/4K`)!

| `2K` Chunk Stage Group (`× 2` = `4K` Total) | `b75055b` `exact` (`ms/2K`) | **v2 `exact` (`ms/2K`)** | `b75055b` `turbo` std (`ms/2K`) | **v2 `turbo` std (`ms/2K`)** | `b75055b` `Arena 3` (`ms/2K`) | **v2 `Arena 3` (`ms/2K`)** | Primary v2 Mechanism |
|---|---:|---:|---:|---:|---:|---:|---|
| **`MoeHot` (`L0–19` + `L20–23` + `Med/Cold`)** | `282.5` | **`248.0`** | `273.6` | **`240.0`** | `163.9` | **`147.0`** | `M_TILE=64` NVFP4 prefetch (`exact`/`turbo`); `1×` per-tok P1 + `char4` P2 quant (`Arena 3`) |
| **`Qkvg + WoProj`** | `84.6` | **`82.5`** | `90.5` | **`79.0`** | `91.0` | **`79.0`** | `M>=256` `FP16 × FP16 → FP32` (`71.2 TF` NA pipe!) on `turbo` & `Arena 3` |
| **`AttnSwa + AttnGlobal`** | `85.6` | **`68.0`** | `85.4` | **`67.5`** | `86.0` | **`67.5`** | **Exp #60**: `32/32` (`100%` NA) GQA-packed `Q_half` FlashAttn + `2m8` FP8 KV |
| **`SConvKvStore`** | `12.3` | **`4.5`** | `12.2` | **`4.5`** | `12.2` | **`4.5`** | BF16 NA `weight_proj` on Global Dynamic KV + multi-head Static KV |
| **`MoeSerialCombine + SConvMlp + SConvAttn`** | `20.6` | **`12.5`** | `20.7` | **`12.5`** | `21.5` | **`13.0`** | `bfloat4` vectorized `MoeSerialCombine` fused with `SConvMlp` |
| **`ResidualAttn/Mlp + PassGateAttn/Mlp`** | `63.8` | **`49.5`** | `64.4` | **`50.0`** | `63.6` | **`49.5`** | Cached `inv_rms_block[4][M]` (`96× → 1×` norm!) + `float4` coalesced `BlockAttnRes` |
| **`RelPosSink + RouterTop8 + BuildPlan + LmHead`** | `19.0` | **`17.5`** | `19.5` | **`17.5`** | `18.5` | **`17.0`** | Vectorized `MoeBuildPlan` & epilogues |
| **Profiled `2K` Sum (`Unprofiled 2K` / `4K Wall`)** | `568.4` (`559.2` / `1118 ms`) | **`482.5` (`473` / `946 ms`)** | `566.3` (`556.6` / `1113 ms`) | **`471.0` (`462` / `924 ms`)** | `456.7` (`448.1` / `896 ms`) | **`377.5` (`369` / `738 ms`)** | — |
| **Resulting `4K` Throughput (`tok/s` / `TFLOPS`)** | **`3,662`** (`41.5 TF`) | **`~4,330 tok/s`** (`49.1 TF`) | **`3,680`** (`41.7 TF`) | **`~4,430 tok/s`** (`50.3 TF`) | **`4,570`** (`51.8 TF`) | **`~5,550 tok/s`** (`63.0 TF`) | **Hits all 3 `4K` Prefill v2 Targets!** |

---

## 5. Ranked Phase-2 Architectural Roadmap (Execution Queue)

Experiments are structured into **100% file-disjoint parallel pairs** (a main tuner on `master` + a second implementer pre-staging in a separate git worktree):

1. **Rank 1 (`Exp #59`, `inkling_safe.metal` + `target_graph.cpp`) — Symmetric 36-Core `M == 1` Post-MLP & All-Controller `mc_part2` On-the-Fly `PassGateDown`**:
   - Mirror Exp #58's proven 36-core `M==1` Post-Attn split onto `SConvMlp + ResidualAddCommitMlp768` (fusing next-visit `1q`/`3q` Pre-Attn + `MsgBank` partial sums across 36 cores and deleting `cat_dst` writes/reads across all 96 Attn+MLP controllers). **Target**: `+3% to +4.5%` `B=1` plain (`exact` & `turbo`).
2. **Rank 2 (`Exp #60`, `inkling_attn.metal` ONLY — 100% disjoint from `#59`) — `32/32` (`100%` NA Utilization, `8,8,8,8` 4-SG) Direct-SLC GQA-Packed `AttnFlashPrefillStagedNA` + Vectorized 4-Op `2m8` FP8 KV Decode**:
   - Stage pre-scaled `half` `Q_packed[8][3*M][128]` from `RelPosClipSinkNA` into top-of-Zone-2 SLC (`args.va_q_buf - q_packed_bytes`), freeing `6,144 B` TGEM (`13.2 KiB <= 16 KiB` = `2` TGs/core, separate `tg.s`/`tg.p` = 2 barriers/tile) and raising `op_qk`/`op_pv` NA occupancy from `24/32` (`75%`) to `32/32` (`100%`, `-25%` NA launches!), plus 4-op hardware `ink5_e4m3x4_to_float4_2m8` across `AttnStageKvHalf` & `AttnSwa/Global` decode. **Target**: `+3.5% to +5.0%` across all three `4K` Prefill modes + faster `turbo` attention decode.
3. **Rank 3 (`Exp #61`, `dspark_loop.cpp` + `inkling_dspark.metal` + `octoling_bench.cpp`/`octoling.cpp`) — Zero-Sync Folded `{16, A-1, 1}` `K_ctx/V_ctx` Prefill + Block-8 DFlare Neural Accelerator `matmul2d`**:
   - Fold `prefill_dspark_ctx_kv` directly into `draft_batch`'s single command buffer (eliminating the extra synchronous CB stall, skipping wasted `mask_embed` tasks `0..39`, and deduplicating the last accepted token), then upgrade Block-8 DFlare's 3-layer `Qkv` + `9216`-dim SwiGLU MLP from scalar/SIMD GEMV to `M_TILE=16` `matmul2d` NAs. **Target**: `+10% to +18%` `B=1 --dspark` (`exact` & `turbo`).
4. **Rank 4 (`Exp #62`, `inkling_dense.metal` + `inkling_moe.metal`) — `M >= 256` `71.2 TFLOPS` `FP16 × FP16 → FP32` Dense Projections & `1×` Per-Token Arena 3 Quantization**:
   - Upgrade `turbo`/`Arena 3` `M >= 256` `DenseDequantInt8G64` + `DenseGemmFp16NA` from BF16 (`63.0 TFLOPS` pipe) to native FP16 (`71.2 TFLOPS` pipe, `-18 to -22 ms/4K`), and deduplicate `MoeQuantizeArena3In` Phase 1 from `8*M` slots (`16,384` TGs) to `M` tokens (`2,048` TGs) + barrier-free 1-SG/slot `bfloat4`/`char4` Phase 2 (`-16 to -24 ms/4K` on Arena 3).
5. **Rank 5 (`Exp #63`, `inkling_dense.metal` + `target_graph.cpp`) — Closing the `2×` `B=16` & `--dspark` (`M in 2..16`) `Qkvg`/`WoProj`/`PassGate`/`RelPos` Gap**:
   - Enable `RelPosClipSinkNA`, `PassGateDownNA`, and Ozaki `PassGateUpNA` at `M == 16` (`1×` weight read on NAs vs `16×` scalar!), and eliminate the `2×` `M=16` `Qkvg`/`WoProj` DRAM stall (`6.49/4.21 ms` -> `~4.4/2.6 ms`) via multi-token coalesced `M<=16` pipelined `Qkvg`/`Wo`. **Target**: `+14% to +22%` `B=16` (`exact` & `turbo`) + `+3% to +5%` `--dspark`.
6. **Rank 6 (`Exp #64`, `inkling_moe.metal` + `inkling_safe.metal`) — `M_TILE == 64` Software-Pipelined `MoeHotNvfp4` (without `ushort4`), `bfloat4` Fused `MoeSerialCombine + SConvMlp`, and NA Dynamic `SConvKvStore`**:
   - Re-enable `ink5_prefetch_nvfp4_4pkts` at `M_TILE == 64` using native `half2` unpack (Exp #21 follow-up for `exact`/`turbo` `4K` Prefill: `-40 to -55 ms/4K`), vectorize `MoeSerialCombine` with `bfloat4` fused with `SConvMlp` (`-14 to -16 ms/4K`), and replace `32,768` scalar `weight_proj` GEMVs in Global `SConvKVDynamicValueNorm` with 1 BF16 NA `matmul2d` + multi-head Static KV (`-14 to -17 ms/4K`).
7. **Rank 7 (`Exp #65`, `inkling_safe.metal`) — Cached `inv_rms_block[4][M]` + `float4` Coalesced `BlockAttnRes` (`4K` Prefill) & Single-Dispatch 36-Core `M==1` `SConv + Residual` + `PassGateUp+Norm` (`B=1` Decode)**:
   - Cache completed AttnRes block RMS scalars at commit boundaries (`96× → 1×` `blocks[0..3]` norm pass on `4K` Prefill, `-24 to -30 ms/4K`) and fuse `M==1` `PassGateUp + PassGateNorm` / single-dispatch `SConv + Residual` (`-0.6 to -0.9 ms/tok` on `B=1`).
8. **Rank 8 (`Exp #66`, `inkling_moe.metal` + `inkling_dense.metal`) — `WoDecode` Full-Wave / `SConvAttn` Fusion (`B=1`), `total_m == 2` `MoeDecodeC2a` Dual-KB Prefetch (`--dspark`), and `B=16` Pipelined `MoeHot`**:
   - Capture final `0.3–0.4 ms` on `B=1` `WoDecode`, `-8 to -12 ms` on `--dspark` `M=5` `MoeDecodeC2a`, and `-1.2 ms/step` on `B=16` `MoeHot`.

---

## 6. Anti-Repeat Guardrails (Summary of All 13 Phase-1 DISCARD Lessons)

To prevent wasted GPU cycles, Phase 2 strictly forbids repeating these empirically falsified patterns:
- **NEVER replace native `half2` NVFP4 bit-unpack with `ushort4` vector integer unpack** (Exp #19: `2×` slower on G17S ALU) or add large private register arrays to FlashAttn / `ResidualAddCommit` (`kv_pref[8]` in Exp #19, `v_cache[5][9]` in Exp #40 spilled registers).
- **NEVER double static cooperative `matmul2d` accumulators inside Hot MoE PSOs** (Exp #25: halved occupancy, `+10.6 ms` regression) or use Y-major 2D tile swizzles (`group_w=4/8` in Exp #47: `-4%` DRAM page/write-combine thrash — keep linear X-major `tile_idx`!).
- **NEVER emit scattered per-element 2-byte `bfloat` stores from cooperative registers** on dense BF16 GEMMs (Exp #27: `+28.8%` regression — always stage via TGEM into coalesced `bfloat4` cacheline writes) or replace hardware `dynamic_extent` `matmul2d` on `DenseGemmFp16NA` with manual `K_STEP=128` TGEM loops (Exp #34: `-10 ms` slower).
- **NEVER serialize `M == 1` `SConv` onto `{1, 1, 1}` 1-TG** (Exp #48: `-1.05%` regression — always use 36-core `{36, 1, 1}` grids like Exp #58) or shrink `QkvgDecode`/`LmHead`/`MoeDecodeC2a` below BW-saturating occupancy (`128`-TG `Qkvg` in Exp #9, `4.5 KiB` `MoeC2a`/`LmHead` in Exp #32/#34, `288`-TG `M=1` `MoeC2a` in Exp #40, `dual-kb` `32`-row `Qkvg`/`LmHead` in Exp #54).
- **NEVER alter `RouterTop8` reduction order at `M = 28/29`** (Exp #20: 1-ULP boundary tie-flip on `M=29` golden dump) or use `{768}` 24-warp TGs on `M > 16` prefill reductions (Exp #52: caps core occupancy at `24/32` warps; keep `{768}` strictly for `M <= 16` and `{256}` for `M > 16`).
