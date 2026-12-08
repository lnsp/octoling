# Hardened v2 Inference Engine Plan: `Inkling 2 Mini` on 128 GB Apple M5 Max

> [!IMPORTANT]
> **Target Lock — 128 GB Apple M5 Max (Unbinned 40-Core GPU)**: Locking strictly to the 128 GB M5 Max (`~96 GB` default macOS GPU wired budget, tunable to `~112 GB` via `sysctl iogpu.wired_limit_mb`) incorporates **all 21 adversarial audit fixes** from the internal adversarial design audit (`inkling2_m5max_adversarial_audit.md`, not published) while **deleting 4 major sources of complexity and accuracy risk**: no 36/48 GB dynamic residency paging or Jetsam throttling, no lossy `V-Q4` / `WHT K-Q4` KV tiers, no idle SWA ring eviction, and hard specialization for the full **40-core GPU** (`614 GB/s`) + **2 TB+ NVMe SSD (`14.5 GB/s`)**. It also unlocks a 128 GB-only superpower: an optional **Dual-Layout Row-Wide `INT8` Prefill Mirror** (`+20.4 GB`) that feeds M5's 120-TOPS `INT8×INT8` Neural Accelerators without ever compromising bit-exact NVFP4 decode.

---

## 1. Ground-Truth Physics: `Inkling 2 Mini` × 128 GB M5 Max

### Verified Model Geometry (`thinkingmachines/Inkling-2-Mini`, Apache 2.0)
- **Looped Depth**: **24 physical layers (`L0–L23`, four 6-layer blocks) → 48 logical visits/token** (`L0–L5` Prelude ×1, `L6–L17` Core ×3 shared weights, `L18–L23` Coda ×1).
- **Parameters**: **26.4B** total; **3.4B** single-pass active; **5.4B** effective active (`+1.0B`/extra loop). `d_model = 2,304`, `vocab = 201,024` (`200,058` real + `966` special/tool tokens).
- **Sparse MoE**: **128 routed experts, Top-8** (`d_ff = 1,152`, SwiGLU, 0 shared), normalized router scores `×8`. One expert = `7.963M` params (`4.479 MB` NVFP4, `8.211 MB` MXFP8).
- **Hybrid 5:1 Attention & Complete 48-Visit State**:
  - 40× **1,024-token SWA ring buffers** (`160 MiB` BF16 / `80 MiB` FP8) + 8× **Global KV streams** (`L5`, `L11`×3, `L17`×3, `L23`; `32 KiB/tok` BF16, `16.25 KiB/tok` scaled FP8/INT8).
  - **24 Q heads / 8 KV heads (`G = 3`, `head_dim = 128`)**, **L2-clipped learned relative position logits**, **learned attention sink**, **output gate**, **gamma-free Value Norm**, and **48 per-visit conv-state caches** (`~576 KiB` BF16 per sequence).
- **Exact Cross-Pass Controller & 3-Input Split (Official TML/vLLM Spec)**:
  - Every core pass starts from Prelude (`L5`) output. On Passes 2 & 3 (`36` visits), each of the 4 sublayer inputs (`Q`, `K`, `V`, `MoE`) reads its own message from the prior pass's 2 residual blocks via FP32 `AttnRes`, then runs a rank-64 controller over the **4,608-dim concatenation** of separately RMS-normalized `input` and `message`:
    $$h = W_{\text{down}} \cdot \big[\operatorname{rms}(\text{input}),\; \operatorname{rms}(\text{message})\big], \qquad W_{\text{down}} \in \mathbb{R}^{64 \times 4608}$$
    $$\text{out} = \big(1 - \tanh(W_{\text{forget}} \cdot h)\big) \cdot \text{input} + \tanh(W_{\text{gain}} \cdot h) \cdot \text{message}$$
  - **Mandatory Numerics**: Runs strictly in **FP32 without FMA contraction** (`#pragma STDC FP_CONTRACT OFF`). Because `Q, K, V` get **three distinct gated inputs** on Passes 2 & 3, Pass 1 shares one QKV input while **Passes 2 & 3 project `Q`, `K`, `V` from three separate inputs (`x_Q, x_K, x_V`)**.
- **Native Checkpoint (`20.16 GB`)**: `L0–L19` experts in **NVFP4** (`4.50 b/w`); `L20–L23` experts in **MXFP8** (`8.25 b/w`); reference forward pass also quantizes expert activations (`W4A4`/`W8A8`). Dense Attn, `[64, 4608]` Pass Gates (`~170 MB` BF16 across 24 looped visits), Router, `SConv`, Embeddings, **201k LM Head (`0.93 GB`)**, 23-layer Vision Tower, and **0.64 GB 3-layer `DSpark` draft head** (locked strictly to fixed visits `[5, 23, 41, 48]`) ship in **BF16/FP32**.

### 128 GB M5 Max Silicon & Memory Budget (Hard-Locked to Unbinned 40-Core SKU)
- **Compute**: **40 GPU cores** with **40 Neural Accelerators** (`~70 TFLOPS FP16/BF16`, `~109–127 TOPS INT8×INT8`, **never mix `FP16×INT8`/`INT4`** `0.68–0.96×` cliff), **18 CPU cores** (`6 Super + 12 Perf`, 0 E-cores, SME2), **16-core ANE**.
- **Memory**: **128 GB LPDDR5X @ `614 GB/s`** (`~96 GB` default macOS GPU wired budget), `16 KiB` VM pages, **48 MB shared SLC** (`128 B` cachelines), **32 KiB** GPU TGEM/core, **`14.5 GB/s`** internal NVMe SSD.

#### 128 GB Unified Memory Partition (Zero Swapping, Zero Jetsam, Full 1M Context)

| Memory Region | Standard Mode (`exact` or `turbo-safe`) | With Optional `INT8` Prefill Mirror | Residency Policy |
| :--- | :---: | :---: | :--- |
| **Model Weights (`Arena 0 + 1 + 2`: Target + `DSpark` + ViT)** | `20.2 GB` (`19.0 GB` W8) | `20.2 GB` + `20.4 GB` = **`40.6 GB`** | **100% Permanent `MTLResidencySet`** (`Arena 0` `mlock`ed) |
| **Static Prefill/Decode Scratchpad `MTLHeap`** | `0.35 GB` | `0.35 GB` | Static `MTLHazardTrackingModeUntracked` |
| **Active 1M-Token Context (`T1` Scaled `K-FP8 + V-INT8`)** | **`16.3 GiB`** (`32.2 GiB` in BF16) | **`16.3 GiB`** | `16 KiB`-exact paged `MTLHeap` + sideband scales |
| **16 Concurrent Agents SWA Rings + `48×SConv` States** | `1.3 GiB` (all pinned — zero eviction!) | `1.3 GiB` | Permanently RAM-resident |
| **Hot Unified-RAM Radix Prefix Pool** | **`~48–55 GB` (~3.0M–3.4M cached tokens!)** | **`~30–37 GB` (~1.8M–2.3M cached tokens!)** | Pinned `MTLHeap` (NVMe = cold reboot snapshot only) |
| **macOS + IDEs + Coding Agents Headroom** | **`~32 GB` free** (inside 128 GB total) | **`~32 GB` free** (inside 128 GB total) | Zero swap, zero Jetsam |

### Decode Bytes & Latency Breakdown (`B = 1`, Short Context)

| Component (48 Logical Visits) | `exact` (Official Weights) | `turbo-safe` (Lossless W8 Dense + Official Experts) |
| :--- | :---: | :---: |
| NVFP4 MoE Experts (`L0–L19`, 44 visits, Top-8) | `1.58 GB` | `1.58 GB` (untouched) |
| MXFP8 / `INT8-g64` Coda Experts (`L20–L23`, 4 visits) | `0.26 GB` | `0.26 GB` (`INT8-g64`) |
| Attention Projections (`Q/G/K/V/O`, 48 visits) | `1.81–2.49 GB` | `0.93–1.28 GB` (`INT8-g64`) |
| **Locked Control Plane** (`[64, 4608]` Pass Gates `~170 MB` + Router `28 MB` + `SConv` + `AttnRes` + Norms) | `~0.21 GB` | `~0.21 GB` (BF16/FP32 locked) |
| **201k LM Head (`201,088` padded, `-inf` masked)** | `0.93 GB` | `0.48 GB` (`INT8-g64`) |
| **Total DRAM Weight Read / Token (`B = 1`)** | **`~5.1–5.5 GB`** | **`~3.6–3.8 GB`** |
| **DRAM Time (`~460–500 GB/s`) + 48-Visit Serial Floor (`~2.0–3.0 ms`)** | `~13.8–16.0 ms` | `~10.4–12.2 ms` |
| **Audited Plain `B = 1` Decode Target** | **`62–72 tok/s`** | **`82–96 tok/s`** |
| **Audited Single-Stream `DSpark` (`N == 3`) Target** | **`90–110 tok/s`** | **`118–142 tok/s`** |

---

## 2. What 128 GB Exclusively Unlocks (vs. Constrained 36–48 GB Designs)

1. **Permanent Whole-Model Residency**: All `20.2 GB` (`Arena 0 + 1 + 2`) sit permanently inside ONE `MTLResidencySet` from startup to shutdown — zero block swapping, zero Jetsam callbacks, zero runtime residency stalls.
2. **Zero-Risk Full-1M KV Without 4-Bit Compression**: We **delete `T2 V-Q6/V-Q4` and `T3 WHT K-Q4/V-Q4`** completely! Full **1M-token context** takes only **`16.3 GiB`** in `T1` scaled `K-FP8 + V-INT8` (or **`32.2 GiB`** in lossless `BF16` for debugging), eliminating every `ValueNorm` `11.31×` outlier and `WHT` relative-logit hazard while slashing Phase 4 complexity in half.
3. **30–55 GB Hot Unified-RAM Radix Pool (No Active SSD Thrashing)**: Holds **2M–3.4M tokens** of warm repo/agent prefixes directly in unified RAM (`45–75 ms` TTFT on every multi-turn coding hit) and keeps all 16+ agents' SWA rings + 48 `SConv` states permanently resident (deleting SWA eviction & `0.3 s` recompute stalls). NVMe `MTLIOCommandQueue` becomes a simple async persistence snapshot for reboot recovery (`140–220 ms` cold 100K reload).
4. **Optional Dual-Layout Row-Wide `INT8` Prefill Mirror (`+20.4 GB`, 128 GB Exclusive!)**: Solves the `arXiv:2611.00486v1` decode-vs-prefill dilemma cleanly:
   - **Decode (`B = 1..5`)** reads **official `exact` NVFP4 (`11.5 GB`)** — zero double-quantization error, zero `0.65×` custom-format decode slowdown!
   - **Compute-Bound Prefill (`M ≥ 64`)** optionally reads an offline-materialized **calibrated row-wide `INT8` mirror (`20.4 GB`, 1 FP32 scale per full `K` row)** directly into M5 Max's **109–127 TOPS `INT8×INT8` `matmul2d`** with **zero mid-K-loop rescaling** and **zero runtime 4-bit unpacking**! Total footprint (`40.6 GB`) still leaves `~55 GB` inside the default `96 GB` GPU wired budget.
5. **40-Core Hard-Specialized Kernel Grids**: Every 128 GB M5 Max is the unbinned 40-core GPU — grids (`40/80/120/160` TGs, `5` Split-K SWA slices × `8` KV heads = `40` TGs) align cleanly with zero 32-core tail-wave compromises.

---

## 3. Hardened 128 GB System Architecture

```mermaid
flowchart TD
    subgraph Host["M5 Max 18-Core CPU (<=4 Active Cores, >=12 Parked @ ~0W)"]
        S0["Super Core #0: Double-Buffered MTL4 Pre-Encode + Verify Control"]
        S1["Super Core #1: xgrammar FSM (201k Mask + Top-32k Empty-Set Guard)"]
        P2["2 Perf Cores: Hot RAM Radix Index + Async Reboot NVMe Snapshots"]
    end

    subgraph ANE["16-Core Neural Engine (~6W, <1% DRAM BW)"]
        VIT["Bucketed Static-Shape 23-Layer ViT (256/1K/2K/4K Patches via IOSurface)"]
    end

    subgraph Mem["128 GB Unified Memory (614 GB/s, ~96 GB GPU Wired) & 48 MB Shared SLC"]
        INK5[".ink5 Permanent MTLResidencySet (20.2 GB Exact/W8 + Optional 20.4 GB Row-Wide INT8 Prefill Mirror)"]
        SLC["<=36 MB SLC Hot Set: Activations, FP32 AttnRes Spine, FP8 Routers, 200KB Taps, 128KB Top-32k LUT, Active SWA Block"]
        KV["30-55 GB Hot RAM Radix MTLHeap (16 KiB-Exact T1 Scaled K-FP8 + V-INT8 & BF16) + Pinned 40x SWA + 48x SConv(k=4)"]
    end

    subgraph GPU["M5 Max 40-Core GPU — Target Encoder (barrierAfterEncoderStages) + Separate Draft Encoder Loop"]
        TARGET["48 Logical Visits (~432-485 Dispatches, LayerDescriptor[48] VA Table)"]
        FA["Family A (safe .metallib, FP_CONTRACT OFF): Pass-1 (1-In) / Pass-2,3 (3-In x_Q,x_K,x_V) [64,4608] 1-tanh PassGates + Balanced 16x64 V/Q/G/K + 48-TG SConv/ValueNorm"]
        FB["Family B: 3:1 GQA 40-TG SWA / Split-K Global / Per-Row Rel-Logit Cascade NA + Stage-2-Only Sink LSE + O-Gate + W_O"]
        FC["Family C: MoE PassGate + Split-Router + GPU Indirect Planner"]
        MOE_DECODE["B=1..5: 2-Pass Coalesced 40-80 TG MoE (Gate/Up -> 18KB SLC -> Down+Combine) | B>=6 Cold (m_e<=3): 32KB TGEM SwiGLU"]
        MOE_HOT["Hot Experts (m_e>=9): Metal 4 FP16xFP16 (exact) or Row-Wide INT8xINT8 Mirror NA matmul2d"]
        COMB["Atomic-Free Deterministic Serial Combine + Dual-Write DSpark Taps (5, 23, 41, 48)"]
        DRAFT["Separate Draft Encoder Loop (N==3 Locked): W4 DSpark + Top-32k Head (201k Bypass) + Throughput Stopper"]
        THERM["Encoder-Boundary MTLCounterSampleBuffer -> PID Thermal Cruise & Adaptive Chunk C"]
    end

    S0 -->|"MTLSharedEvent (Queue-Level Sync)"| DRAFT
    S0 -->|"Triple-Buffered MTL4CommandAllocator"| TARGET
    S1 -->|"SLC Mask + Empty-Set Bypass"| DRAFT
    P2 -->|"MTLIOCommandQueue (Cold Reboot Only)"| KV
    VIT -->|"Zero-Copy IOSurface"| TARGET
    INK5 -->|"Permanent Zero-Copy mmap"| GPU
    SLC <--> GPU
    KV <--> FB
    TARGET --> FA --> FB --> FC
    FC --> MOE_DECODE --> COMB
    FC --> MOE_HOT --> COMB
    COMB -->|"Visits 5,23,41,48 (N==3)"| DRAFT
    DRAFT -->|"Verify Batch B=K+1"| TARGET
    GPU --> THERM --> S0
```

---

## 4. Core Architectural Pillars (128 GB Hardened Spec)

### Pillar 1: `.ink5` Permanent Zero-Copy Storage & Clean Dual-Layout Numerics
- **16 KiB-Aligned `.ink5` Container**:
  - **Arena 0 (`~3.9 GB exact` / `~2.6 GB turbo-safe`, `mlock`ed)**: `ProtectedFP32` (AttnRes queries, routing bias, NVFP4 outer scales) + Attention + `[64, 4608]` Pass Gates + `SConv` + Embeddings + LM Head + `DSpark`.
  - **Arena 1 (`~16.5 GB`, permanent `MTLResidencySet`)**: Contiguous `L0–L19` NVFP4 (`1,152 B = 9 × 128 B` `32×64` packets, interleaved `[Gate, Up]`) + `L20–L23` MXFP8 (`4,224 B = 33 × 128 B`) or `INT8-g64`.
  - **Arena 2 (`~0.8 GB`, permanent `MTLResidencySet`)**: 23-layer Vision Tower.
  - **Optional Arena 3 (`~20.4 GB`, opt-in `--prefill-int8-mirror`)**: Offline calibrated **row-wide `INT8`** (`1` FP32 scale per full `K` row) mirror of `L0–L19` experts strictly for `M ≥ 64` prefill `INT8×INT8` `matmul2d` — zero decode impact, zero mid-K rescaling!
- **Cold Boot (`14.5 GB/s` SSD)**: Lazy Prelude-first TTFT **`< 0.65 s`** (`Arena 0` + `L0–L5`); full `20.2 GB` preload **`1.45–1.9 s`** (`< 40 ms` warm OS cache).
- **Precision Profiles**:
  - **`exact`**: Official NVFP4 (`half2` subnormal bit-trick decode, factored `FP16×FP16` NA prefill) + native MXFP8 `L20–L23` + BF16 Attn & 201k LM Head.
  - **`turbo-safe` (Default)**: Official NVFP4 `L0–L19` untouched + lossless **`INT8-g64`** `L20–L23` Coda, Attention, and `201,088`-padded LM Head (**hard-masking `vocab_id >= 201,024` to `-inf`** in epilogue). Control plane (`~0.21 GB`) strictly BF16/FP32.

### Pillar 2: Metal 4 Synchronization, Dual `.metallib` Safety & 40-Core Balanced Fusion (`~432–485` Dispatches)
- **Metal 4 Synchronization Contract**: All 48 target visits run inside one `MTL4CommandBuffer` + one `MTL4ComputeCommandEncoder` (triple-buffered `MTL4CommandAllocator`, `LayerDescriptor[48]` GPU VA table), using **`barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice`** on every RAW and indirect-dispatch boundary (never `barrierAfterQueueStages` intra-encoder!).
- **Split `.metallib` Builds**:
  - `inkling_safe.metallib` (`-fmetal-math-mode=safe`, `#pragma STDC FP_CONTRACT OFF`): Pass-Gate `[64, 4608]` (`(1 - tanh(W_forget h)) * in + tanh(W_gain h) * msg`), `AttnRes`, `SConv(k=4)`, `RMSNorm`, `ValueNorm`, `Softmax`, `L2-Clipped Rel-Logits`, `Router Top-8`, `E4M3` scale LUT.
  - `inkling_gemm.metallib` (`-fmetal-math-mode=relaxed`, `ushort`/32-bit inner K-loops): Dense/MoE GEMV, NA `matmul2d`, SwiGLU.
- **Balanced 40-Core Per-Visit Graph (`~9–10` Dispatches/Visit = `432–485` Total)**:
  - **Family A**: Pass 1 (1 shared QKV input) vs. Passes 2 & 3 (3 distinct inputs `x_Q, x_K, x_V` via dual-RMS `[64, 4608]` Pass Gates) → balanced `128`-TG 64-row `Q/G/K/V` (`16 × 64`-row `V` TGs matching `Q/G/K` with zero tail straggler!) → `48`-TG `SConv(k=4)` (all 48 visits) + Gamma-Free `ValueNorm` + scaled KV write.
  - **Family B**: `3:1` GQA `40`-TG SWA (8 KV heads × 5 splits = exact 40 cores!) / Split-K Global (`P = 8..40`) / GQA-packed `3×M_q` NA FlashAttention (`M_q ≥ 4`) with FP32 L2-clipped rel-logits → **`B2a` Stage-2-Only Learned Sink LSE Reduce + Output Gate** (immune to `split_id == 0` skip/double-count bugs!) → `B2b` `W_O` + FP32 residual update + block commit.
  - **Family C (40-Core Regime-Aware MoE)**:
    - `C1a/C1b`: MoE Pass-Gate + Router + deterministic Top-8 (`×8`, lowest-ID tie-break) + GPU indirect tile planner.
    - **`B = 1..5`**: 2 coalesced `40–80`-TG dispatches saturating all 40 cores: `C2a` (`Gate/Up + SwiGLU` → `18 KB` SLC `h_ff`) → `C2b` (`Down + Atomic-Free Deterministic Serial Combine` over `slot 0..7`).
    - **`B ≥ 6` / Prefill**: GPU indirect split into cold (`m_e ≤ 3`, when `U ≥ 36–40`: `32 KiB` TGEM SwiGLU, `≤ 20.25 KiB` TGEM), medium (`4..8`: SIMD micro-GEMM), and hot (`m_e ≥ 9`: Metal 4 `matmul2d` NA via TG-staged `tensor_inline`, banning `.slice()`, LPT-first).

### Pillar 3: `N == 3`-Locked `DSpark` Engine & Crash-Free `xgrammar` Overlap
- **Hard Invariant**: `DSpark` (`[5, 23, 41, 48]` dual-write `tap_buf`, `200 KB` SLC) executes **only when `N == 3`**.
- **Separate Draft Encoder Loop**: Runs outside the 48-visit target encoder so queue-level `MTLSharedEvent` handoffs with **Super Core #1 (`xgrammar`)** are 100% legal Metal 4 (`~50–150 µs` CPU grammar transition budgeted per constrained draft step after `k = 0`).
- **W4 `DSpark` + Safe Top-32k Head (`~0.6–0.8 ms/step`)**: FP16/W8 `4d → d` tap fusion, W4 3-layer body (`179 MB`), Top-32k W4 draft head (`38 MB` + `128 KB` remap LUT in SLC, pinning all `966` special/tool tokens `200,058..201,023` + ASCII JSON delimiters).
  - **Empty-Intersection Guard**: Super Core #1 checks `popcount(V_allowed & Top32k_bitmap)`; if `0`, bypasses cleanly to the full `201k` draft head or `K_eff = 0` (zero `softmax(-inf) = NaN` crashes).
- **Empirical Throughput Stopping Law**: Halts drafting when online-calibrated $\frac{1 + E[\text{acc}(K+1)]}{T_{\text{draft}}(K+1) + T_{\text{verify}}(K+2)} < \frac{1 + E[\text{acc}(K)]}{T_{\text{draft}}(K) + T_{\text{verify}}(K+1)}$ over `(B, \hat{\rho}, S)`. Disable `W = 2` trees when `xgrammar` is active; defer unofficial `DFlash2` to post-v2 research.

### Pillar 4: Simplified Zero-Risk 1M KV (`T1` FP8/INT8 + `BF16`), Hot RAM Radix & ANE ViT
- **Zero-Spike Prefill (`≤ 350 MiB` Scratchpad @ 1M Context)**: Chunked prefill (`C = 1024` solo, `C = 256` multi-agent) with `Q` in cooperative NA registers and `K/V` capped at `16 KiB` TGEM (2 TGs/core, zero `[C, S]` bias materialization).
- **Two Rock-Solid KV Formats (Zero `V-Q4` / `WHT` Retrieval Risk)**:
  - **Default (`T1` Scaled `K-FP8 E4M3 + V-INT8`, `16.25 KiB/tok` = `16.3 GiB` @ 1M)**: Exact `16 KiB`-multiple `64`-token payload pages (`64 KiB` K + `64 KiB` V per global layer) + separate contiguous `16 KiB`-aligned FP16 per-head/per-token scale slab (zero `E4M3 > 448 → NaN`!).
  - **Reference (`BF16`, `32.0 KiB/tok` = `32.2 GiB` @ 1M)**: Fits full 1M natively on 128 GB for bit-exact debugging.
- **30–55 GB Hot Unified-RAM Radix Pool + Reboot Snapshots**:
  - Content-addressed `64`-token Global Radix nodes + `< 720 KiB` Anchor Snapshots (`16-page CoW SWA` + **all 48 BF16 `SConv(k=4)` states `576 KiB`** + `AttnRes` state).
  - Warm multi-turn 100K TTFT: **`45–75 ms`** directly from unified RAM (zero SWA eviction on idle agents!).
  - Async reboot persistence uses **`MTLIOCommandQueue`** (`MTLIOFileHandle`) for GPU-direct KV slab reload (**`140–220 ms` @ 100K** after process restart) and CPU `pread(F_NOCACHE)` strictly for host radix metadata.
- **Multimodal 16-Core ANE Overlap (`~6 W`, `< 1%` DRAM BW)**: Pre-compiled 4-bucket (`{256, 1024, 2048, 4096}` patches) 23-layer ViT on ANE over zero-copy `IOSurface` overlapped with GPU text-prefix prefill (`-50 to -250 ms` multimodal TTFT).

### Pillar 5: Multi-Agent Serving, Thermal Cruise & Isolated `varloop` Mode
- **Multi-Agent Continuous Batching (`B = 1..16+`, All SWA/SConv Pinned in RAM)**:
  - **Phase-Barrier Lockstep Decode + Ragged `DSpark` (`γ = 4..6`)**: **`480–600 tok/s` aggregate (`30–37 tok/s/stream`)** in `turbo-safe`.
  - **Piggybacked Chunked Prefill (`C = 256`, SRPF)**: Keeps active agents streaming at `~22–28 tok/s/stream` during 64K background repo ingestion.
  - **Per-Row Rel-Logit Cascade NA FlashAttention**: Runs shared-prefix `Q × K^T` on NAs, then applies each divergent agent's `rel_logit(pos_q[agent] - pos_k)` in FP32 registers before online softmax.
- **Zero-Spin Thermal Cruise**: Park `≥ 12` of 18 CPU cores (`< 2%` host CPU); sample `MTLCounterSampleBuffer` **strictly at encoder start/end** (zero per-pass stalls!) + `NSProcessInfo.thermalState` + `hw.model` (MBP 16" vs. Mac Studio) to step `C` and apply light PID micro-pacing (`≥ 90%` 10-min sustained/peak on MBP 16", `≥ 98%` Mac Studio).
- **Isolated `TML-d24-varloop-research` Profile**: Fixed-per-request or turn-boundary `N ∈ [1..10]` (`ρ_osc < 0` oscillation guard above `N = 5`), cleanly **without `DSpark`**, **without `Batched Lazy Backfill`**, and **without runtime `reasoning_effort` compression on long system prompts**.

### Pillar 6: Physically Consistent 4-Tier Verification CI
1. **Tier 1 (`L0–L47` Golden Parity)**: Validate against vLLM's reference quantized forward pass (`W4A4`/`W8A8`), logging exact `W4A16`-vs-`W4A4` router deltas (`cos ≥ 0.9995` `P32–P47`, Router Top-8 `≥ 99.5%` on `exact`).
2. **Tier 2 (Code Fidelity & `DSpark` Parity)**: 32 coding prompts (4K–16K): `D_KL < 1e-4` (`exact`) / `< 2e-3` (`turbo-safe`), `0` loop-collapse flags, `0` JSON `NaN`s, statistical exact rejection-sampling distribution parity (`≥ 99.5%` greedy match vs. `K=0`).
3. **Tier 3 (64K–256K MRCR Multi-Needle)**: `≥ 98%` retrieval across `{5%..95%}` depths, `≤ 0.5%` variance across `C ∈ {256, 512, 1024}` (and mandatory gate before enabling optional `Arena 3` `INT8` prefill mirror).
4. **Tier 4 (Fixed-`C` Deterministic Replay & Roofline)**: `0 ULP` variance across 10 replays at fixed `C` + encoder-boundary `% of 614 GB/s` / `% of 70 TFLOPS` + 10-min thermal soak.

---

## 5. Streamlined 128 GB Roadmap: Lean v1 (14–16 Wks) + Full v2 (24–26 Wks)

*(Dropping 36/48 GB residency paging, `T2`/`T3` 4-bit KV compression, and SWA eviction shaves ~6 weeks off the full build.)*

### Lean v1 — Single-Stream, 1M `T1` KV & `DSpark` Daemon *(Weeks 1–16)*
- **Phase 1 (Weeks 1–4) — `.ink5` Packer & Bit-Exact 40-Core Metal 4 Spine**:
  - Offline HF→`.ink5` (`exact`, permanent `MTLResidencySet`, lazy Prelude-first boot `< 0.65 s`); C++23/`metal-cpp` runtime with **`barrierAfterEncoderStages`**; `inkling_safe.metallib` implementing exact `[64, 4608]` `1-tanh` Pass Gates (`FP_CONTRACT OFF`), 3-input Passes 2/3, and all **48 `SConv(k=4)` caches**; Tier 1–3 CI against vLLM reference.
  - *Exit Gate*: `L0–L47` parity passing; plain `B=1` decode `≥ 55 tok/s` (`exact`).
- **Phase 2 (Weeks 5–10) — Balanced 40-Core Fusion, 2-Pass Decode MoE, `turbo-safe` W8 & Optional `INT8` Prefill Mirror**:
  - Balanced `16×64` `V` TGs + `48`-TG `A3` `SConv/ValueNorm/KV`, Stage-2-only Sink Split-K, 2-dispatch coalesced 40–80 TG MoE (`B = 1..5`), `turbo-safe` `INT8-g64` Attn/Coda/LM-Head (`201,088` `-inf`-masked), `C = 1024` NA FlashAttention (`≤ 350 MiB` scratch), plus optional `Arena 3` (`+20.4 GB`) calibrated row-wide `INT8` prefill mirror.
  - *Exit Gate*: Plain `B=1` **`62–72` (`exact`) / `82–96 tok/s` (`turbo-safe`)**; 4K prefill **`3,400–4,300` (`exact`) / `4,500–5,500 tok/s` (`INT8` mirror)**.
- **Phase 3 (Weeks 11–16) — `DSpark` (`N == 3`) + Crash-Free `xgrammar` + Full 1M `T1` KV**:
  - Dual-write `tap_buf` (`[5, 23, 41, 48]`), W4 `DSpark` + Top-32k head (`966` special tokens pinned + `Top-32k ∩ xgrammar == ∅` full-201k bypass), separate draft encoder loop with queue-level `MTLSharedEvent`, empirical throughput stopping law, `16 KiB`-exact `T1` (`K-FP8 + V-INT8`) up to **1M tokens (`16.3 GiB`)**, and OpenAI/Anthropic local server.
  - *Exit Gate*: `DSpark` decode **`90–110` (`exact`) / `118–142 tok/s` (`turbo-safe`)**; 128K prefill **`2,200–3,500 tok/s`** (`< 350 MiB` scratch); `≥ 98%` 256K MRCR; `0` JSON `NaN`s.

### Full v2 Expansion — 50 GB Hot RAM Radix, ANE ViT & 16-Agent Serving *(Weeks 17–26)*
- **Phase 4 (Weeks 17–20) — 30–55 GB Hot RAM Radix Pool, Reboot Snapshots & ANE ViT**:
  - Content-addressed `64`-tok Global Radix pool pinned in unified RAM + `48`-`SConv`/SWA Anchors (zero eviction!), async `MTLIOCommandQueue` cold-reboot snapshots, and 4-bucket 16-core ANE ViT overlap via `IOSurface`.
  - *Exit Gate*: Warm 100K TTFT **`45–75 ms`**; cold reboot 100K reload **`140–220 ms`**; `-50 to -250 ms` multimodal TTFT.
- **Phase 5 (Weeks 21–26) — 16-Agent Continuous Batching, Cascade Attention, Thermal Cruise & `varloop`**:
  - Phase-barrier lockstep batching (`B = 1..16`), ragged `DSpark` (`γ = 4..6`), `B ≥ 6` `32 KiB` TGEM SwiGLU (`m_e ≤ 3`), per-row rel-logit Cascade NA FlashAttention, piggybacked `C = 256` prefill + SRPF, encoder-boundary `MTLCounterSampleBuffer` PID thermal cruise, and isolated non-`DSpark` `TML-d24-varloop-research` (`N ∈ [1..10]`).
  - *Exit Gate*: `B = 16` agents **`480–600 tok/s` aggregate (`30–37/agent`)**; `≥ 90%` 10-min sustained/peak on MBP 16" (`≥ 98%` Mac Studio); fixed-`C` `0 ULP` replay.

---

## 6. Audited Performance Targets (128 GB M5 Max, 40-Core GPU, `614 GB/s`)

| Benchmark | Current SOTA (Nov 2026) | Hardened v2 (`exact`) | Hardened v2 (`turbo-safe` W8 + Opt. `INT8` Mirror) |
| :--- | :---: | :---: | :---: |
| **Plain `B = 1` Decode (Short Ctx, No Draft)** | `41–57 tok/s` (`mlx-lm` / LM Studio) | **`62–72 tok/s`** | **`82–96 tok/s`** |
| **Single-Stream `DSpark` Decode (Avg)** | `85.0–97.1 tok/s` (`MTPLX`) | **`90–110 tok/s`** | **`118–142 tok/s`** |
| **Cold 4K Prompt Prefill** | `2,532–2,811 tok/s` (`MTPLX`/`mlx-serve`) | **`3,400–4,300 tok/s`** | **`4,500–5,500 tok/s`** *(row-wide `INT8` mirror)* |
| **128K Long-Context Prefill (`< 350 MiB` Scratch)** | `1,186 tok/s` (`oMLX`, 20 GiB spike) / `95` (`llama.cpp`) | **`2,200–2,800 tok/s`** | **`2,800–3,500 tok/s`** |
| **Warm RAM / Cold Reboot Multi-Turn TTFT (100K)** | `190 ms` @ 4K (`mlx-serve`) / `810 ms` (`MTPLX`) | **`45–75 ms`** / **`160–240 ms`** | **`45–75 ms`** / **`140–220 ms`** |
| **16 Concurrent Coding Agents (Aggregate)** | Unbatched / stalls during prefill | **`380–460 tok/s`** | **`480–600 tok/s`** (`30–37/agent`) |
| **Cold Weight Boot (`20.2 GB` on `14.5 GB/s` SSD)** | `2–5+ s` | **`< 0.65 s` lazy** (`1.45–1.9 s` full) | **`< 0.55 s` lazy** (`1.4–1.8 s` full) |
| **10-Min Sustained / Peak Retention (MBP 16" / Studio)** | Degrades under `serious` throttle | **`≥ 90%`** / **`≥ 98%`** | **`≥ 90%`** / **`≥ 98%`** |
