#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -f build/.eval_tag ]]; then
    EXP_ID="$(tr -cd 'a-zA-Z0-9_-' < build/.eval_tag)"
elif [[ -f /tmp/octoling_eval_tag ]]; then
    EXP_ID="$(tr -cd 'a-zA-Z0-9_-' < /tmp/octoling_eval_tag)"
else
    EXP_ID="latest"
fi
EXP_ID="${EXP_ID:-latest}"

if [[ -f build/.eval_mode ]]; then
    RAW_MODE="$(tr -cd 'a-zA-Z0-9_:,.-' < build/.eval_mode)"
elif [[ -f /tmp/octoling_eval_mode ]]; then
    RAW_MODE="$(tr -cd 'a-zA-Z0-9_:,.-' < /tmp/octoling_eval_mode)"
else
    RAW_MODE="full"
fi
RAW_MODE="${RAW_MODE:-full}"

if [[ -f /tmp/octoling_eval_chunk ]]; then
    CHUNK="$(tr -cd '0-9' < /tmp/octoling_eval_chunk)"
else
    CHUNK="2048"
fi
CHUNK="${CHUNK:-2048}"

QUICK=0
FILTER="all"
case "$RAW_MODE" in
    full)
        QUICK=0
        FILTER="all"
        ;;
    full:*)
        QUICK=0
        FILTER="${RAW_MODE#full:}"
        ;;
    quick)
        QUICK=1
        FILTER="all"
        ;;
    quick:*)
        QUICK=1
        FILTER="${RAW_MODE#quick:}"
        ;;
    *)
        QUICK=0
        FILTER="$RAW_MODE"
        ;;
esac
FILTER="${FILTER:-all}"

BENCH=./build/src/cli/octoling_bench
PY=ref/.venv/bin/python
CACHE="/tmp/octoling_shader_cache"
OUT="/tmp/octoling_eval_out/${EXP_ID}"
mkdir -p "$CACHE"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "=== OCTOLING EVAL (${EXP_ID} | mode=${RAW_MODE} | filter=${FILTER} | quick=${QUICK} | chunk=${CHUNK}) ==="

if [[ "$QUICK" -eq 1 ]]; then
    "$BENCH" --mode eval-suite \
        --filter "$FILTER" \
        --quick --no-mlock --no-crc \
        --chunk "$CHUNK" \
        --shader-cache "$CACHE" \
        --out "$OUT/eval.json"
else
    "$BENCH" --mode eval-suite \
        --filter "$FILTER" \
        --chunk "$CHUNK" \
        --shader-cache "$CACHE" \
        --out "$OUT/eval.json" \
        --golden-dir "$OUT/golden"

    if [[ -f "$OUT/golden/gd_exact/golden_dump.safetensors" || -f "$OUT/golden/gd_turbo/golden_dump.safetensors" ]]; then
        "$PY" - "$OUT/eval.json" "$OUT/golden" <<'PYEOF'
import json, pathlib, sys
import numpy as np
from safetensors.numpy import load_file
sys.path.insert(0, "ref")
from verify_harness import load_tensor_archive, verify_tier1

eval_path = pathlib.Path(sys.argv[1])
golden_dir = pathlib.Path(sys.argv[2])
ref_path = pathlib.Path("ref/golden/short_math_w4a16_w8a16.npz")

data = json.loads(eval_path.read_text())
tier1 = {}

if ref_path.exists():
    ref_tensors = load_tensor_archive(ref_path)
    rl = ref_tensors["logits"][:, :200058].astype(np.float64)
    rl_s = rl - np.max(rl, axis=-1, keepdims=True)
    p = np.exp(rl_s)
    p = p / np.sum(p, axis=-1, keepdims=True)

    for prof, sub in [("exact", "gd_exact"), ("turbo-safe", "gd_turbo")]:
        st_path = golden_dir / sub / "golden_dump.safetensors"
        if not st_path.exists():
            continue
        cand_tensors = load_file(str(st_path))
        rep = verify_tier1(ref_tensors, cand_tensors, profile=prof)
        cl = cand_tensors["logits"][:, :200058].astype(np.float64)
        cl_s = cl - np.max(cl, axis=-1, keepdims=True)
        q = np.exp(cl_s)
        q = q / np.sum(q, axis=-1, keepdims=True)
        kl = np.sum(p * (np.log(p + 1e-30) - np.log(q + 1e-30)), axis=-1)
        tier1[prof] = {
            "passed": bool(rep.passed),
            "min_cos_all": round(float(rep.min_cos_all), 7),
            "min_cos_p32_p47": round(float(rep.min_cos_p32_p47), 7),
            "mean_router_top8_overlap": round(float(rep.mean_router_top8_overlap), 6),
            "logits_cos": round(float(rep.logits_cos), 7),
            "greedy_match_rate": round(float(rep.greedy_match_rate), 6),
            "kl_mean": float(f"{kl.mean():.6e}"),
            "kl_med": float(f"{np.median(kl):.6e}"),
            "kl_last": float(f"{kl[-1]:.6e}"),
            "argmax": int(np.argmax(cl[-1])),
            "has_nan_or_inf": bool(rep.has_nan_or_inf),
            "vocab_pad_safe": bool(rep.vocab_pad_safe),
            "failures": list(rep.failures),
        }
        print(
            f"TIER1[{prof}]: passed={rep.passed} min_cos_tail={rep.min_cos_p32_p47:.6f} "
            f"r_ov={rep.mean_router_top8_overlap:.4f} greedy={rep.greedy_match_rate:.4f} "
            f"kl_mean={kl.mean():.3e} kl_last={kl[-1]:.3e} argmax={int(np.argmax(cl[-1]))}"
        )

data["tier1_golden"] = tier1
eval_path.write_text(json.dumps(data, indent=2) + "\n")
PYEOF
    fi
fi

cp "$OUT/eval.json" /tmp/octoling_last_eval.json
echo "=== ${EXP_ID} EVAL COMPLETE -> $OUT/eval.json (copied to /tmp/octoling_last_eval.json) ==="
