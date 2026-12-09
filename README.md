# octoling

**A Metal 4.1 inference engine for [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on the 128 GB Apple M5 Max.**

![platform](https://img.shields.io/badge/platform-macOS%2027.2%2B%20%7C%20Apple%20M5%20Max-black)
![metal](https://img.shields.io/badge/Metal-4.1%20%2F%20MPP%20matmul2d-blue)
![c++](https://img.shields.io/badge/C%2B%2B-23-informational)
![status](https://img.shields.io/badge/v1%20targets-9%2F9%20met-brightgreen)
![phase](https://img.shields.io/badge/Phase%202%20(v2)-tuning%20in%20progress-orange)
![license](https://img.shields.io/badge/license-MIT-green)

octoling is a single-machine engine for running Inkling 2 Mini locally. Inkling 2 Mini is a 26.4B-parameter looped sparse MoE: 24 physical layers are visited 48 times per token, with 128 experts and Top-8 routing. The code is C++23 plus Objective-C++, with hand-written MSL 4.1 kernels. It is tuned for one machine only: the unbinned 40-core M5 Max GPU with 128 GB of unified memory. The `octoling` daemon exposes OpenAI- and Anthropic-compatible HTTP/SSE APIs, so local coding agents can use the model with no cloud dependency.

> [!NOTE]
> octoling targets **one exact SKU**: Apple M5 Max, 40-core GPU, 128 GB unified memory. Other Apple Silicon parts may compile the code, but they are untested and unsupported.

---

## Contents

- [Architecture](#architecture)
- [Performance](#performance-live-m5-max-measurements)
- [Quickstart](#quickstart)
- [Connecting coding agents](#connecting-coding-agents)
- [Benchmarking & verification](#benchmarking--verification)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)

---

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        A["Coding agents<br/>(Pi, OpenAI / Anthropic SDKs)"]
    end
    subgraph server["octoling server"]
        S["HTTP/SSE server<br/>/v1/chat/completions · /v1/completions · /v1/messages"]
        T["Tokenizer + grammar<br/>(o200k-style BPE, constrained decoding)"]
        Q["Scheduler<br/>16 pinned agent slots · thermal cruise"]
        E["Target graph<br/>48-visit looped MoE"]
        D["DSpark Block-8<br/>speculative decoding"]
        K["1M T1 KV cache<br/>+ Radix prefix pool (RAM / NVMe)"]
        V["ANE ViT<br/>(CoreML, 16-core ANE)"]
    end
    W[".ink5 container<br/>(zero-copy mmap, Arenas 0–3)"]
    G["Metal 4.1 HAL<br/>Safe + GEMM pipelines"]

    A --> S --> T --> Q --> E
    Q --> D --> E
    E <--> K
    S --> V --> E
    W --> E
    E --> G
```

| Pillar | What it does |
|---|---|
| **Metal 4.1 / MPP `matmul2d`** | Dense, MoE, and attention GEMMs run on the M5 Neural Accelerators through `MetalPerformancePrimitives` `matmul2d` (FP16/BF16, INT8×INT8, native FP4-E2M1, and MXFP8 tensor ops). Shaders are compiled at runtime by `MTL4Compiler` and cached in `MTL4Archive` binaries. |
| **Dual Safe / GEMM pipelines** | The control plane and attention (`PassGate`, `BlockAttnRes`, `SConv`, `RMSNorm`, `ValueNorm`, `RelPos`, `RouterTop8`, flash/decode attention) are built into the **Safe** library: `MTLMathModeSafe`, precise FP functions, and `#pragma STDC FP_CONTRACT OFF` (`shaders/safe/`, `shaders/attention/`). Dense, MoE, and DSpark weight GEMMs are built into the **GEMM** library with relaxed math (`shaders/gemm/`). |
| **`.ink5` weight container** | A 16 KiB-aligned, zero-copy, `mmap`-able container ([spec](docs/ink5_spec.md)). Arena 0 holds the `mlock`ed control plane, embeddings, attention, LM head, and DSpark. Arena 1 holds NVFP4/MXFP8 experts. Arena 2 holds the vision tower. Optional Arena 3 holds a calibrated row-wide INT8 prefill mirror. `ink5_pack` builds it from the HF checkpoint. |
| **48-visit looped MoE** | Prelude L0–L5 runs once, Core L6–L17 runs ×3 with cross-pass message banks and rank-64 pass gates, and Coda L18–L23 runs once. Each layer has 128 routed experts with Top-8 routing. Attention is hybrid 5:1 SWA/global with a learned sink and L2-clipped relative positions. |
| **Two precision profiles** | `exact` matches the native checkpoint numerics. `turbo-safe` quantizes non-control-plane weights; the locked FP32/BF16 control plane is never quantized. |
| **DSpark Block-8 speculative decoding** | A 3-layer BF16 draft head tapped at fixed visits `[5, 23, 41, 48]`, with calibrated affine Block-8 drafting and lossless verification (exact greedy parity with `K=0`, `replays == 0`). |
| **1M-token T1 KV + Radix pool** | Scaled FP8-K + INT8-V global KV (`16.3 GiB` for 1M tokens), 1,024-token SWA rings, a hot unified-RAM Radix prefix pool (default 48 GiB), and cold-reboot NVMe snapshots. |
| **ANE ViT** | The 23-layer vision tower is exported to 4 static-shape CoreML buckets and runs on the 16-core ANE with zero-copy `IOSurface` interop. |
| **`octoling` server** | OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`) compatible HTTP/SSE endpoints, plus `/health` and `/metrics`, grammar-constrained JSON, and up to 16 concurrent agent slots. |

The full design is in [`inkling2_m5max_inference_plan.md`](inkling2_m5max_inference_plan.md).

---

## Performance (live M5 Max measurements)

All numbers are unprofiled steady-state throughput on a 128 GB M5 Max (40-core GPU, macOS 27.2.1). Every row also passes the correctness invariants: `0 ULP` deterministic replay, Tier-1 golden parity, and lossless DSpark.

| Workload | Profile | Initial build | v1 target | **Verified (current)** | Speed-up |
|---|---|---:|---:|---:|---:|
| `B=1` plain decode | `exact` | 34.76 tok/s | 62–72 | **67.84 tok/s** | 1.95× |
| `B=1` plain decode | `turbo-safe` | 39.50 tok/s | 82–96 | **85.08 tok/s** | 2.15× |
| `B=1 --dspark` (lossless) | `exact` | 13.05 tok/s | 90–110 | **105.64 tok/s** | 8.1× |
| `B=1 --dspark` (lossless) | `turbo-safe` | 12.55 tok/s | 118–142 | **127.59 tok/s** | 10.2× |
| `B=16` concurrent decode (aggregate) | `exact` | 44.63 tok/s | 380–460 | **640.54 tok/s** | 14.4× |
| `B=16` concurrent decode (aggregate) | `turbo-safe` | 45.66 tok/s | 480–600 | **782.29 tok/s** | 17.1× |
| 4K prefill (`S=4096, C=2048`) | `exact` | 760.80 tok/s | 3,400–4,300 | **3,926 tok/s** (44.5 TF) | 5.2× |
| 4K prefill (`S=4096, C=2048`) | `turbo` standard | 733.85 tok/s | — | **3,906 tok/s** (44.3 TF) | 5.3× |
| 4K prefill (`S=4096, C=2048`) | `turbo` + Arena 3 INT8 | 733.85 tok/s | 4,500–5,500 | **4,800 tok/s** (54.5 TF) | 6.5× |

**Status:** every v1 target is met, and the "Verified (current)" column shows the published build. Phase 2 (Plan v2) tuning is in progress and aims for another +6–25% per workload toward the measured hardware ceilings: 541.8 GB/s DRAM, 71 TFLOPS FP16 NA, and 123 TOPS INT8 NA. See [`docs/plan_v2_targets.md`](docs/plan_v2_targets.md) for the v2 targets and stage budgets, and [`docs/tuning_log.md`](docs/tuning_log.md) for per-experiment results.

---

## Quickstart

### Prerequisites

| Requirement | Version |
|---|---|
| Hardware | Apple **M5 Max**, 40-core GPU, **128 GB** unified memory, ≥ 2 TB internal SSD recommended |
| OS | **macOS 27.2+** (MSL 4.1 / `MTLLanguageVersion4_1` runtime compiler) |
| Toolchain | **Xcode 27.2+** (macOS 27.2 SDK), Apple Clang with C++23 |
| Build | CMake ≥ 3.25, Make or Ninja |
| Libraries (Homebrew) | `simdjson`, `fmt`, `boost`, `pcre2` |
| Python (reference oracle, optional) | Python 3.12+ with `torch`, `numpy`, `safetensors`, `tokenizers` |

> [!TIP]
> You do **not** need the offline Metal toolchain (`xcrun metal`). All `.metal` sources are compiled at runtime by `MTL4Compiler` against the MSL 4.1 headers that ship with macOS 27.2. See [`docs/env_capabilities.md`](docs/env_capabilities.md) §2.

```bash
brew install cmake simdjson fmt boost pcre2
```

### 1. Build and test

```bash
git clone https://github.com/lnsp/octoling.git
cd octoling
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure     # 11 test binaries, incl. GGUF LoRA + live Metal 4.1 PSO compile
```

The build produces `build/src/cli/octoling`, `build/src/cli/octoling_bench`, and `build/src/packer/ink5_pack`. Warnings are a CI failure: the tree builds with `0` C++23 and `0` MSL warnings.

### 2. Download the checkpoint

```bash
# ~20.2 GB native checkpoint (NVFP4 / MXFP8 experts + BF16 dense + mtp.safetensors draft head)
huggingface-cli download thinkingmachines/Inkling-2-Mini --local-dir model
```

If the checkpoint is already in your Hugging Face cache, you can instead symlink `model` to the snapshot directory (`~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/<rev>`).

The engine, tests, and reference scripts look for the checkpoint at `./model` by default.

### 3. Pack the `.ink5` container

```bash
mkdir -p weights
# Validate the checkpoint and print the exact .ink5 layout without writing anything
./build/src/packer/ink5_pack --model model --dry-run

# exact profile (native numerics)
./build/src/packer/ink5_pack --model model --out weights/inkling2_exact.ink5 --profile exact --verify

# turbo-safe profile + optional Arena 3 INT8 prefill mirror (+20.4 GB)
./build/src/packer/ink5_pack --model model --out weights/inkling2_turbo.ink5 \
    --profile turbo-safe --prefill-int8-mirror --arena-crc --verify
```

### 4. Launch the `octoling` server

Run from the repository root, because `--shader-dir` defaults to `shaders` and `--tokenizer-dir` defaults to `model`:

```bash
./build/src/cli/octoling \
    --model weights/inkling2_turbo.ink5 \
    --profile turbo-safe \
    --shader-cache ~/Library/Caches/octoling/shaders \
    --nvme-cache  ~/Library/Caches/octoling/radix \
    --host 127.0.0.1 --port 8080
```

Useful flags: `--lora <path.gguf>` and `--lora-scale <float>` (runtime GGUF LoRA adapter targeting `token_embd`, `attn_output`, and `ffn_down_exps`, zero overhead when unset), `--dspark/--no-dspark` (on by default), `--kv-format t1|bf16`, `--radix-gb <N>`, `--max-batch <N>`, `--prefill-int8-mirror`, `--ane-vit-dir <dir>`, and `--mock-engine` (CPU protocol smoke test, no GPU required). Run `octoling --help` for the full list.

Smoke test:

```bash
curl -s localhost:8080/health
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Write fib(n) in Python."}],"stream":true}'
```

---

## Connecting coding agents

`octoling` serves the model id **`inkling-2-mini`** with a 1,048,576-token context. It performs no authentication and binds to `127.0.0.1` by default, so pass any placeholder API key.

**OpenAI-compatible clients:** base URL `http://127.0.0.1:8080/v1`
**Anthropic-compatible clients:** base URL `http://127.0.0.1:8080` (`/v1/messages`)

### Pi (`~/.pi/agent/models.json`)

```json
{
  "providers": {
    "octoling": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "octoling-local",
      "models": [
        {
          "id": "inkling-2-mini",
          "name": "Inkling 2 Mini (octoling, M5 Max)",
          "reasoning": false,
          "input": ["text", "image"],
          "contextWindow": 1048576,
          "maxTokens": 32768
        }
      ]
    }
  }
}
```

Image input needs the ANE vision tower: start `octoling` with `--ane-vit-dir` pointing to bundles exported by `src/ane/export_vit_coreml.py`. Without it, set `"input": ["text"]`.

### Environment-variable clients

```bash
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1   OPENAI_API_KEY=octoling-local
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080   ANTHROPIC_API_KEY=octoling-local
```

---

## Benchmarking & verification

`octoling_bench` is the verification and roofline CLI. Use `--mock` to run a deterministic CPU simulation without a GPU or `.ink5`.

```bash
B=./build/src/cli/octoling_bench
M=weights/inkling2_turbo.ink5

$B --mode decode  --model $M --profile turbo-safe --batch 1               # B=1 plain decode
$B --mode decode  --model $M --profile turbo-safe --batch 1 --dspark      # lossless DSpark
$B --mode decode  --model $M --profile turbo-safe --batch 16              # B=16 aggregate
$B --mode prefill --model $M --profile turbo-safe --prompt-len 4096 --chunk 2048 --prefill-int8-mirror
$B --mode golden-dump --model $M --lora model/Inkling-2-Mini-Uncensored-LoRA.gguf --lora-scale 1.0 --out bench_out/lora
$B --mode eval-suite --model $M --out bench_out/eval.json                 # full correctness + perf suite
```

| Tier | Gate | How |
|---|---|---|
| **Tier 1**: golden parity | All 48 visits vs. the PyTorch reference oracle (`cos ≥ 0.9995` on P32–P47, Router Top-8 overlap ≥ 99.5%) | `--mode golden-dump`, then `ref/verify_harness.py` against `ref/golden/` |
| **Tier 2**: code fidelity and DSpark parity | `D_KL < 1e-4` (`exact`) / `< 2e-3` (`turbo-safe`), no loop collapse, lossless DSpark | `--mode eval-suite`, `ref/test_ref_oracle.py` |
| **Tier 3**: long-context MRCR | ≥ 98% multi-needle retrieval at 64K–256K | `ref/verify_harness.py` (MRCR generator and scorer) |
| **Tier 4**: determinism and roofline | `0 ULP` across fixed-`C` replays, % of 614 GB/s / 70 TFLOPS, 10-min thermal soak | `--mode replay-check`, `--mode thermal-soak`, `--mode radix-bench` |

The reference oracle (`ref/`) needs a Python venv:

```bash
uv venv ref/.venv && uv pip install --python ref/.venv/bin/python torch numpy safetensors tokenizers pytest
ref/.venv/bin/python -m pytest ref/test_ref_oracle.py
ref/.venv/bin/python ref/dump_golden.py            # regenerate ref/golden/*.npz (gitignored)
```

---

## Repository layout

```text
octoling/
├── CMakeLists.txt                  # C++23 / ObjC++ root build, guarded module subdirs
├── inkling2_m5max_inference_plan.md# Hardened v2 system design (6 pillars)
├── include/octoling/               # Public headers (ink5 format, HAL, KV, scheduler, server, …)
├── src/
│   ├── metal/                      # Metal 4.1 HAL (device, MTL4Compiler, command, IO) — ObjC++
│   ├── packer/                     # .ink5 packer (ink5_pack) + zero-copy loader
│   ├── frontend/                   # Tokenizer, grammar engine, HTTP/SSE server
│   ├── kv_radix/                   # 1M T1 KV cache, Radix prefix pool, NVMe snapshots
│   ├── ane/                        # CoreML ANE ViT runtime + export script
│   ├── engine/                     # 48-visit target graph, DSpark loop, pipeline registry
│   ├── scheduler/                  # Multi-agent scheduler, thermal cruise, backend adapter
│   └── cli/                        # octoling (server) and octoling_bench (verification)
├── shaders/
│   ├── common/                     # Shared MSL math + pass-gate pointer tables
│   ├── safe/                       # MTLMathModeSafe control-plane kernels
│   ├── gemm/                       # Dense / MoE / DSpark NA GEMM kernels
│   ├── attention/                  # Flash prefill + decode attention
│   └── lora/                       # Runtime GGUF LoRA Safe FP32 adapter kernels
├── tests/                          # CTest unit + live-Metal integration tests
├── ref/                            # PyTorch reference oracle, verify harness, golden fixtures
├── probes/                         # Metal 4 / metal-cpp capability probes
├── scripts/                        # Eval harness (eval_exp.sh, compare_eval.py)
└── docs/                           # Specs, ground truth, tuning log, v2 plan
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/model_ground_truth.md`](docs/model_ground_truth.md) | Checkpoint ground truth, verified tensor-by-tensor against the original plan (softcaps, geometry, byte counts) |
| [`docs/env_capabilities.md`](docs/env_capabilities.md) | Verified M5 Max / macOS 27.2 / Metal 4.1 SDK capabilities, measured ceilings, and toolchain notes |
| [`docs/ink5_spec.md`](docs/ink5_spec.md) | `.ink5` binary container and `LayerDescriptor[48]` GPU VA specification |
| [`docs/tuning_log.md`](docs/tuning_log.md) | Per-experiment performance log (KEEP / DISCARD, stage profiles, correctness gates) |
| [`docs/plan_v2_targets.md`](docs/plan_v2_targets.md) | Phase 2 roofline targets, stage-by-stage ms budgets, hard invariants |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Code style, Safe-vs-GEMM shader rules, `0 ULP` verification invariants |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Every performance change must keep the correctness invariants intact (`0 ULP` replay, Tier-1 parity, lossless DSpark, `0` warnings) **before** any speed-up is accepted.

## License

octoling is released under the [MIT License](LICENSE). The Inkling 2 Mini model weights are distributed separately by Thinking Machines under their own license (Apache 2.0) and are **not** included in this repository.
