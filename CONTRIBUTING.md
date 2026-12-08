# Contributing to octoling

octoling is tuned for one exact machine: an Apple M5 Max with a 40-core GPU and 128 GB of memory. It is held to a **bit-exact correctness bar**. A change is accepted only if it keeps every invariant below. A speed-up does not make up for a broken invariant.

## Ground rules

1. **Correctness first, then speed.** Every performance change must pass the full gate (see [Verification invariants](#verification-invariants-every-change)) *before* its throughput is counted.
2. **One idea per change.** Keep diffs small and isolated. Record each experiment in [`docs/tuning_log.md`](docs/tuning_log.md) as KEEP or DISCARD, with its base commit, measured numbers, and correctness evidence.
3. **Don't commit weights or build outputs.** `.ink5`, `.safetensors`, `.npz`, `.mtl4archive`, `.metallib`, `build*/`, `weights/`, and `model` are gitignored. Never force-add them.
4. **Use only portable paths.** Never hardcode absolute, machine-specific paths (for example, anything under your home directory). Resolve paths relative to the repository root (`./model`, `./shaders`), take them from CLI flags, or use `Path(__file__)`-relative defaults in Python.

## Toolchain

- macOS 27.2+, Xcode 27.2+ (macOS 27.2 SDK), CMake ≥ 3.25.
- Homebrew: `simdjson`, `fmt`, `boost`, `pcre2`.
- Shaders are compiled **at runtime** by `MTL4Compiler`. The offline Metal toolchain (`xcrun metal`) is not required.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## C++ / Objective-C++ style

- **C++23**, `CMAKE_CXX_EXTENSIONS OFF`. Every target links `octoling_warnings` (`-Wall -Wextra -Wno-unused-parameter`).
- **Zero warnings.** A new C++ or MSL warning counts as a failing build.
- **Pure C++23** for engine logic, the scheduler, the `.ink5` packer/loader, the tokenizer, grammar, and the server. **Objective-C++ (`.mm`, `-fobjc-arc`)** is used only for the thin Metal 4 / CoreML / `IOSurface` HAL (`src/metal/`, `src/ane/`). Homebrew `metal-cpp` lacks the Metal 4.1 APIs, so don't use it.
- All code lives in `namespace octoling`. Public headers go in `include/octoling/`, and implementation-private helpers in anonymous namespaces.
- Errors are reported through `Result<T>` / `make_error(ErrorCode, msg)`, never through exceptions crossing module boundaries.
- **No dynamic allocation on the hot path.** Prefill and decode use the static scratchpad `MTLHeap` (`≤ 350 MiB` at `C = 2048`).
- 4-space indentation, `snake_case` functions and variables, `PascalCase` types, `kConstant` constants. Match the surrounding file.

## Metal 4.1 shader rules: Safe vs. GEMM

Shaders are compiled into two libraries by [`src/engine/pipeline_registry.cpp`](src/engine/pipeline_registry.cpp):

| Library | Files | Compile options | Use for |
|---|---|---|---|
| **Safe** | `shaders/safe/inkling_safe.metal`, `shaders/attention/inkling_attn.metal` | `MTLMathModeSafe`, precise FP functions, `SAFE_MATH_BUILD=1`, `#pragma STDC FP_CONTRACT OFF` at the top of the TU | The numerically sensitive control plane (`PassGate*`, `AttnRes*`, `SConv*`, `RMSNorm`, `ValueNorm`, `RelPos*`, `RouterTop8*`, residual commits, final norm) and attention |
| **GEMM** | `shaders/gemm/inkling_{dense,moe,dspark}.metal` | `MTLMathModeRelaxed`, fast FP functions | Weight-streaming GEMV/GEMM (QKVG, Wo, MoE experts, LM head, DSpark) |

Rules:

- **Never move a control-plane kernel into the GEMM library**, and never remove `FP_CONTRACT OFF` from a Safe TU. Pass gates and AttnRes must run in FP32 **without FMA contraction**, or Tier-1 parity breaks.
- **Use deterministic reductions only.** Use a fixed tree order with lowest-ID tie-breaks, and no atomics-ordered floating-point accumulation. The reduction topology may depend only on `(M, C)`, never on timing or occupancy.
- **`matmul2d` tensor views must be non-const.** `tensor<device const T, …>` fails to compile because of an MPP SDK bug. Use `tensor<device T, …, tensor_inline>` with `const_cast` (see [`docs/env_capabilities.md`](docs/env_capabilities.md) §3).
- **Don't mix FP16×INT8/INT4** inside a single NA op. Use FP16×FP16, BF16×BF16, INT8×INT8, native FP4-E2M1, or MXFP8 pipes.
- **Threadgroup memory ceiling:** `max_tgem_bytes ≤ 32,768`. Aim for 8 or 16 KiB on hot NA kernels so 2–4 TGs fit per core.
- Every new kernel needs a `KernelSpec` entry (name, Safe/GEMM flag, required TG size) and documented grid/TG dimensions in the shader header comment.
- **Vocabulary padding:** every logits path (target, speculative, grammar) must hard-mask `vocab_id ≥ 200,058` to `-INFINITY`.
- **MSL version:** target `MTLLanguageVersion4_1`, keeping a clean `4_0` fallback where the registry supports it.

## Verification invariants (every change)

A change can be accepted (KEEP) only if **all** of these hold at once:

1. **0 warnings** across C++23 and all MSL 4.1 PSOs.
2. **CTest fully green** (`ctest --test-dir build`), including the live Metal 4.1 cold/warm archive compile in `test_target_graph`.
3. **TGEM ≤ 32 KiB** for every PSO.
4. **Static scratchpad ≤ 350.00 MiB** at `C = 2048`.
5. **Safe control-plane math is unchanged** (`MTLMathModeSafe` + `FP_CONTRACT OFF`).
6. **Vocab padding is safe** (`vocab_pad_safe = true`).
7. **0 ULP deterministic replay.** `max_logits_ulp == 0` across all live replay checks (`exact_m1`, `exact_m8`, `exact_m29`, `turbo_m29`, `turbo_m128_off`, `arena3_m128_off`, `arena3_m128_on`), with 0 NaNs. Tier-1 `M=29` golden argmax and Arena 3 `M=128` parity must be preserved. If a reduction topology change intentionally moves a replay hash, the new hash must still show `0 ULP` across replays, and you must document it in the tuning log.
8. **Lossless DSpark.** `replays == 0` and exact greedy-token parity with `K=0` target decode on `short_math` and `code_fibonacci`.

Typical local gate:

```bash
ctest --test-dir build --output-on-failure
./build/src/cli/octoling_bench --mode eval-suite --model weights/<profile>.ink5 --out bench_out/eval.json
./build/src/cli/octoling_bench --mode replay-check --model weights/<profile>.ink5 --replays 10
```

## Python reference oracle (`ref/`)

- The oracle (`ref/inkling_ref.py`) is the source of truth for Tier-1 parity. Changes to it need a regenerated `ref/golden/` (`ref/dump_golden.py`) and a passing `pytest ref/test_ref_oracle.py`.
- Commit only the small JSON fixtures. `*.npz` tensors are gitignored.

## Commits & pull requests

- Commit messages: `Exp #<n>: <mechanism> (<headline numbers>)` for tuning experiments, or `<Area>: <summary>` otherwise.
- Include before/after numbers from the same machine and build, and the correctness evidence (replay hashes, Tier-1 argmax, DSpark parity).
- Keep `docs/` in sync: spec changes go in `docs/ink5_spec.md`, and new hardware facts go in `docs/env_capabilities.md`.
