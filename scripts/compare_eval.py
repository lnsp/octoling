#!/usr/bin/env python3
"""
Automated candidate vs HEAD baseline evaluator for octoling --mode eval-suite.

Usage:
  scripts/compare_eval.py [cand.json] [baseline.json] [--save-baseline]
Defaults:
  cand.json     = /tmp/octoling_last_eval.json
  baseline.json = /tmp/octoling_baseline_eval.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys
from typing import Any, Dict, List, Optional, Tuple


WORKLOAD_ORDER = [
    ("b1_exact", "B=1 Plain (exact)"),
    ("b1_turbo", "B=1 Plain (turbo-safe)"),
    ("dspark_exact", "B=1 --dspark (exact, fib)"),
    ("dspark_turbo", "B=1 --dspark (turbo-safe, fib)"),
    ("b16_exact", "B=16 Decode (exact)"),
    ("b16_turbo", "B=16 Decode (turbo-safe)"),
    ("prefill_exact", "4K Prefill (exact)"),
    ("prefill_turbo", "4K Prefill (turbo std)"),
    ("prefill_turbo_arena3", "4K Prefill (turbo Arena 3)"),
]


def load_json(path: pathlib.Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def check_hard_gates(
    cand: Dict[str, Any],
    base: Optional[Dict[str, Any]],
) -> Tuple[List[str], List[str]]:
    """Returns (failures, notes)."""
    failures: List[str] = []
    notes: List[str] = []

    # 1. Pipelines & TGEM
    pipes = cand.get("pipelines", {})
    cc = pipes.get("compiled_count", 0)
    ec = pipes.get("expected_count", 0)
    tgem = pipes.get("max_tgem_bytes", 999999)
    if cc == 0 or cc != ec:
        failures.append(f"Pipelines compiled {cc}/{ec}")
    if tgem > 32768:
        failures.append(f"max_tgem_bytes {tgem} > 32768")
    if pipes.get("safe_msl_version") != "4.1" or pipes.get("gemm_msl_version") != "4.1":
        failures.append(
            f"MSL version degraded: safe={pipes.get('safe_msl_version')} gemm={pipes.get('gemm_msl_version')}"
        )

    # 2. Scratchpad <= 350 MiB
    sp = cand.get("scratchpad", {})
    sp_mib = sp.get("peak_scratchpad_mib", 999.0)
    if not sp.get("under_350_mib", False) or sp_mib > 350.0:
        failures.append(f"Scratchpad {sp_mib:.2f} MiB > 350.00 MiB")

    # 3. Replays (0 ULP, 0 NaN, vocab_pad_safe, argmax 89431 on M=29, runtime-off parity)
    replays = cand.get("replays", {})
    base_replays = base.get("replays", {}) if base else {}
    for k, r in replays.items():
        if not r.get("passed", False):
            failures.append(f"Replay {k} FAILED (ulp={r.get('max_logits_ulp')}, nan={r.get('has_nan')})")
        if r.get("max_logits_ulp", -1) != 0:
            failures.append(f"Replay {k} non-zero ULP: {r.get('max_logits_ulp')}")
        if r.get("has_nan", True):
            failures.append(f"Replay {k} has NaN/Inf logits")
        if not r.get("vocab_pad_safe", False):
            failures.append(f"Replay {k} vocab >= 200058 not masked to -inf")
        if k in ("exact_m29", "turbo_m29") and r.get("last_pos_argmax") != 89431:
            failures.append(f"Replay {k} argmax={r.get('last_pos_argmax')} != 89431")
        if k in base_replays:
            bh = base_replays[k].get("logits_fnv1a_64")
            ch = r.get("logits_fnv1a_64")
            if bh and ch and bh != ch:
                notes.append(f"Replay hash shifted [{k}]: {bh} -> {ch} (still 0 ULP self-deterministic)")

    if "turbo_m128_off" in replays and "arena3_m128_off" in replays:
        h_t = replays["turbo_m128_off"].get("logits_fnv1a_64")
        h_a = replays["arena3_m128_off"].get("logits_fnv1a_64")
        if h_t != h_a:
            failures.append(f"Arena3 runtime-off hash mismatch: turbo={h_t} vs arena3_off={h_a}")

    # 4. Golden dumps (M=29)
    for k, g in cand.get("golden_dumps", {}).items():
        if g.get("has_nan", True):
            failures.append(f"Golden dump {k} has NaN/Inf")
        if not g.get("vocab_pad_safe", False):
            failures.append(f"Golden dump {k} vocab >= 200058 not masked to -inf")
        if g.get("last_pos_argmax") != 89431:
            failures.append(f"Golden dump {k} argmax={g.get('last_pos_argmax')} != 89431")

    # 5. Tier-1 golden checks (if present; calibrated to verified baec0a4 NVFP4/MXFP8 ref parity)
    for prof, t1 in cand.get("tier1_golden", {}).items():
        if t1.get("has_nan_or_inf", True):
            failures.append(f"Tier1[{prof}] has NaN/Inf")
        if not t1.get("vocab_pad_safe", False):
            failures.append(f"Tier1[{prof}] vocab >= 200058 not masked to -inf")
        if t1.get("argmax") != 89431:
            failures.append(f"Tier1[{prof}] argmax={t1.get('argmax')} != 89431")
        if t1.get("min_cos_p32_p47", 0.0) < 0.995:
            failures.append(
                f"Tier1[{prof}] min_cos_p32_p47={t1.get('min_cos_p32_p47')} < 0.995"
            )
        greedy_gate = 0.90 if prof == "exact" else 0.99
        if t1.get("greedy_match_rate", 0.0) < greedy_gate:
            failures.append(f"Tier1[{prof}] greedy={t1.get('greedy_match_rate')} < {greedy_gate}")
        if t1.get("kl_last", 1.0) > 1e-3:
            failures.append(f"Tier1[{prof}] kl_last={t1.get('kl_last'):.3e} > 1e-3")

    # 6. Arena 3 M=128 parity (if present; calibrated to verified baec0a4 v47_cos=0.972, kl_last=4.57e-6)
    a3p = cand.get("arena3_parity")
    if a3p:
        if a3p.get("nan_inf", 1) != 0:
            failures.append(f"Arena3 parity nan_inf={a3p.get('nan_inf')}")
        if not a3p.get("vocab_pad_safe", False):
            failures.append("Arena3 parity vocab >= 200058 not masked to -inf")
        if a3p.get("v47_cos", 0.0) < 0.965:
            failures.append(f"Arena3 parity v47_cos={a3p.get('v47_cos')} < 0.965")
        if a3p.get("logits_cos", 0.0) < 0.99:
            failures.append(f"Arena3 parity logits_cos={a3p.get('logits_cos')} < 0.99")
        if a3p.get("greedy", 0.0) < 0.93:  # Exact FP32 attention oracle scores 0.9375 (120/128) on M=128 Arena 3 parity
            failures.append(f"Arena3 parity greedy={a3p.get('greedy')} < 0.93")
        if a3p.get("kl_last", 1.0) > 1e-4:
            failures.append(f"Arena3 parity kl_last={a3p.get('kl_last'):.3e} > 1e-4")
        if a3p.get("argmax_ref") != a3p.get("argmax_a3"):
            failures.append(
                f"Arena3 parity argmax mismatch: ref={a3p.get('argmax_ref')} vs a3={a3p.get('argmax_a3')}"
            )

    # 7. Lossless DSpark math checks ("391", 0 replays, 0 NaNs)
    for k, d in cand.get("dspark_checks", {}).items():
        if d.get("has_nan", True):
            failures.append(f"DSpark check {k} has NaN")
        if d.get("replays", 1) != 0:
            failures.append(f"DSpark check {k} replays={d.get('replays')} != 0")
        txt = d.get("generated_text", "")
        if "391" not in txt:
            failures.append(f"DSpark check {k} missing '391' in generated_text={txt!r}")

    # 8. Workloads (0 NaNs, lossless fib "def fib(n)", <= 350 MiB prefill)
    for k, w in cand.get("workloads", {}).items():
        if w.get("has_nan", True):
            failures.append(f"Workload {k} has NaN logits")
        if w.get("kind") == "prefill":
            if not w.get("vocab_pad_safe", True):
                failures.append(f"Workload {k} vocab >= 200058 not masked to -inf")
            if w.get("peak_scratchpad_mib", 0.0) > 350.0:
                failures.append(f"Workload {k} scratchpad {w.get('peak_scratchpad_mib')} > 350 MiB")
        if w.get("kind") == "dspark":
            if w.get("replays_total", 1) != 0:
                failures.append(f"Workload {k} replays_total={w.get('replays_total')} != 0")
            txt = w.get("generated_text", "")
            if "def fib(n)" not in txt:
                failures.append(f"Workload {k} missing 'def fib(n)' in generated_text={txt!r}")

    return failures, notes


def print_stage_deltas(cand: Dict[str, Any], base: Optional[Dict[str, Any]]) -> None:
    c_profs = cand.get("stage_profiles", {})
    if not c_profs:
        return
    b_profs = base.get("stage_profiles", {}) if base else {}
    print("\n### Stage Profile Shifts (Top Shifted Stages)")
    for wname, cp in c_profs.items():
        bp = b_profs.get(wname)
        c_sum = cp.get("avg_stage_sum_ms", 0.0)
        c_gpu = cp.get("avg_encoder_gpu_ms", 0.0) or cp.get("avg_commit_gpu_ms", 0.0)
        c_disp = cp.get("dispatches_per_step", 0.0)
        c_bar = cp.get("barriers_per_step", 0.0)
        if bp:
            b_sum = bp.get("avg_stage_sum_ms", 0.0)
            b_gpu = bp.get("avg_encoder_gpu_ms", 0.0) or bp.get("avg_commit_gpu_ms", 0.0)
            d_sum = c_sum - b_sum
            d_gpu = c_gpu - b_gpu
            print(
                f"- **{wname}**: StageSum `{b_sum:.2f} -> {c_sum:.2f} ms` (`{d_sum:+.2f} ms`), "
                f"CommitGPU `{b_gpu:.2f} -> {c_gpu:.2f} ms` (`{d_gpu:+.2f} ms`), "
                f"disp/bar `{c_disp:.0f}/{c_bar:.0f}`"
            )
            cs = cp.get("stages_ms_per_step", {})
            bs = bp.get("stages_ms_per_step", {})
            diffs = []
            for st in set(cs.keys()) | set(bs.keys()):
                bv = float(bs.get(st, 0.0))
                cv = float(cs.get(st, 0.0))
                diffs.append((abs(cv - bv), st, bv, cv, cv - bv))
            diffs.sort(reverse=True)
            top = [x for x in diffs[:5] if x[0] >= 0.05]
            if top:
                parts = [f"{st}: `{bv:.2f}->{cv:.2f}` (`{dv:+.2f}ms`)" for _, st, bv, cv, dv in top]
                print("  - Top shifts: " + ", ".join(parts))
            if "dspark_profile" in cp and "dspark_profile" in bp:
                cdp = cp["dspark_profile"]
                bdp = bp["dspark_profile"]
                print(
                    f"  - DSpark wall: `{bdp['total_wall_decode_ms']:.1f} -> {cdp['total_wall_decode_ms']:.1f} ms` "
                    f"(draft `{bdp['total_draft_gpu_ms']:.1f}->{cdp['total_draft_gpu_ms']:.1f}`, "
                    f"verify `{bdp['total_verify_gpu_ms']:.1f}->{cdp['total_verify_gpu_ms']:.1f}`, "
                    f"acc `{100*bdp['acceptance']:.1f}%->{100*cdp['acceptance']:.1f}%`, "
                    f"replays `{cdp['replay_count']}`)"
                )
        else:
            cs = cp.get("stages_ms_per_step", {})
            top = sorted(cs.items(), key=lambda kv: kv[1], reverse=True)[:5]
            parts = [f"{st}: `{v:.2f}ms`" for st, v in top]
            print(
                f"- **{wname}**: StageSum `{c_sum:.2f} ms`, CommitGPU `{c_gpu:.2f} ms`, "
                f"disp/bar `{c_disp:.0f}/{c_bar:.0f}` | Top: " + ", ".join(parts)
            )
            if "dspark_profile" in cp:
                cdp = cp["dspark_profile"]
                print(
                    f"  - DSpark wall: `{cdp['total_wall_decode_ms']:.1f} ms` "
                    f"(draft `{cdp['total_draft_gpu_ms']:.1f}`, verify `{cdp['total_verify_gpu_ms']:.1f}`, "
                    f"ctx_kv `{cdp['total_dspark_ctx_kv_ms']:.1f}`, acc `{100*cdp['acceptance']:.1f}%`, "
                    f"replays `{cdp['replay_count']}`)"
                )


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare octoling eval-suite JSON vs baseline.")
    ap.add_argument("cand", nargs="?", default="/tmp/octoling_last_eval.json")
    ap.add_argument("base", nargs="?", default="/tmp/octoling_baseline_eval.json")
    ap.add_argument("--save-baseline", action="store_true",
                    help="Save candidate as baseline if all hard gates pass (full mode only)")
    args = ap.parse_args()

    cand_path = pathlib.Path(args.cand)
    base_path = pathlib.Path(args.base)
    if not cand_path.exists():
        print(f"ERROR: candidate JSON not found: {cand_path}", file=sys.stderr)
        return 2

    cand = load_json(cand_path)
    base = load_json(base_path) if base_path.exists() else None

    failures, notes = check_hard_gates(cand, base)
    passed = len(failures) == 0

    mode_str = "QUICK" if cand.get("quick") else "FULL"
    pipes = cand.get("pipelines", {})
    sp = cand.get("scratchpad", {})
    lt = cand.get("load_times_sec", {})
    lt_str = ", ".join(f"{k}={v:.2f}s" for k, v in lt.items())
    print(
        f"## Eval Compare [{mode_str} | filter=`{cand.get('filter')}`] -> "
        f"**{'PASS' if passed else 'FAIL'}**"
    )
    print(
        f"- **Wall**: `{cand.get('wall_time_sec', 0):.2f}s` | "
        f"**Compile**: `{cand.get('compile_time_sec', 0):.2f}s` | "
        f"**Load**: `{lt_str or 'n/a'}`"
    )
    print(
        f"- **PSOs**: `{pipes.get('compiled_count')}/{pipes.get('expected_count')}` "
        f"(MSL `{pipes.get('safe_msl_version')}/{pipes.get('gemm_msl_version')}`, "
        f"maxTGEM `{pipes.get('max_tgem_bytes')} B`) | "
        f"**Scratchpad**: `{sp.get('peak_scratchpad_mib', 0):.2f} MiB` (`<= 350 MiB`)"
    )

    # Replays summary
    replays = cand.get("replays", {})
    if replays:
        base_replays = base.get("replays", {}) if base else {}
        r_parts = []
        for k, r in replays.items():
            h = r.get("logits_fnv1a_64", "?")
            ulp = r.get("max_logits_ulp", -1)
            bh = base_replays.get(k, {}).get("logits_fnv1a_64")
            tag = "OK" if r.get("passed") else "FAIL"
            if bh and bh != h:
                tag += "/HASH_CHANGED"
            r_parts.append(f"`{k}`={h} (ULP={ulp} {tag})")
        print("- **Replays**: " + "; ".join(r_parts))

    # Arena 3 parity summary
    a3p = cand.get("arena3_parity")
    if a3p:
        print(
            f"- **Arena 3 Parity (M=128)**: nan_inf=`{a3p['nan_inf']}` "
            f"v47_cos=`{a3p['v47_cos']:.6f}` logits_cos=`{a3p['logits_cos']:.6f}` "
            f"greedy=`{a3p['greedy']:.4f}` kl_last=`{a3p['kl_last']:.2e}` "
            f"argmax=`{a3p['argmax_ref']}/{a3p['argmax_a3']}`"
        )

    # Tier-1 Golden summary
    t1g = cand.get("tier1_golden", {})
    if t1g:
        t_parts = []
        for prof, t in t1g.items():
            t_parts.append(
                f"`{prof}` cos_tail={t['min_cos_p32_p47']:.6f} greedy={t['greedy_match_rate']:.4f} "
                f"kl_last={t['kl_last']:.2e} argmax={t['argmax']}"
            )
        print("- **Tier-1 Golden (M=29)**: " + " | ".join(t_parts))

    # Delta table
    c_wls = cand.get("workloads", {})
    b_wls = base.get("workloads", {}) if base else {}
    print("\n| Workload | Baseline | Candidate | Delta | Min..Max | Status |")
    print("|---|---:|---:|---:|---:|---|")
    seen = set()
    ordered = list(WORKLOAD_ORDER) + [
        (k, k) for k in c_wls.keys() if k not in {x[0] for x in WORKLOAD_ORDER}
    ]
    for key, label in ordered:
        if key not in c_wls or key in seen:
            continue
        seen.add(key)
        cw = c_wls[key]
        cmed = float(cw.get("median", 0.0))
        cmin = float(cw.get("min", 0.0))
        cmax = float(cw.get("max", 0.0))
        extra = ""
        if cw.get("kind") == "prefill":
            extra = f" ({cw.get('tflops_median', 0.0):.2f} TF)"
        elif cw.get("kind") == "dspark":
            extra = f" ({100.0 * cw.get('acceptance_median', 0.0):.1f}% acc)"
        bw = b_wls.get(key)
        if bw is not None:
            bmed = float(bw.get("median", 0.0))
            pct = ((cmed - bmed) / bmed * 100.0) if bmed > 1e-9 else 0.0
            b_str = f"`{bmed:.2f}`"
            d_str = f"`{pct:+.2f}%`"
            if cw.get("has_nan", False):
                st = "FAIL (NaN)"
            elif pct >= 0.5:
                st = "WIN"
            elif pct <= -1.0:
                st = "REGRESS"
            else:
                st = "FLAT"
        else:
            b_str = "—"
            d_str = "—"
            st = "FAIL (NaN)" if cw.get("has_nan", False) else "PASS"
        print(
            f"| **{label}** | {b_str} | **`{cmed:.2f} tok/s`**{extra} | {d_str} | "
            f"`{cmin:.2f}..{cmax:.2f}` | {st} |"
        )

    print_stage_deltas(cand, base)

    if notes:
        print("\n### Notes")
        for n in notes:
            print(f"- {n}")

    if failures:
        print("\n### HARD GATE FAILURES")
        for f in failures:
            print(f"- **FAIL**: {f}")
        return 1

    if args.save_baseline:
        if cand.get("quick", False):
            print("\nERROR: refusing to save --quick run as full baseline!", file=sys.stderr)
            return 2
        shutil.copyfile(cand_path, base_path)
        print(f"\nSaved verified full baseline -> `{base_path}`")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
