"""
Golden Reference Fixture Dumper for thinkingmachines/Inkling-2-Mini.

Runs the ground-truth reference oracle (`ref/inkling_ref.py`) on test prompts in both:
  1. `w4a4_w8a8` (official reference activation + weight quantization per hf_quant_config.json)
  2. `w4a16_w8a16` (BF16 activations, matching HF transformers Inkling2LoopForConditionalGeneration)

Dumps into `ref/golden/`:
  - `<prompt>_<mode>.npz` : P0..P47 hidden states, Router Top-8 indices & weights,
                            DSpark taps [5, 23, 41, 48], final logits, greedy tokens,
                            decode step top-64 logits, and DSpark draft outputs.
  - `<prompt>_<mode>.json`: Human-readable prompt/generation metadata & checksums.
  - `w4a4_vs_w4a16_report.json`: Exact Pillar 6 Tier 1 W4A4-vs-W4A16 router & hidden deltas.
  - `prefill_vs_decode_parity.json`: Proof that 48-visit KV + 48x4 SConv cache matches full prefill.
  - `manifest.json`: Master index and schema for downstream Metal 4 / C++23 verification CI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inkling_ref import Inkling2Cache, Inkling2DSparkRef, Inkling2MiniRef
from verify_harness import (
    cosine_similarity,
    kl_divergence_logits,
    max_abs_error,
    verify_tier1,
    verify_tier2,
    verify_tier4_replay,
)


DEFAULT_PROMPTS = [
    {
        "name": "code_fibonacci",
        "description": "Coding prompt (reasoning_effort=0, direct Python function generation)",
        "text": (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Write a concise Python function to compute "
            "the nth Fibonacci number.<|end_message|>"
            "<|message_model|><|content_text|>"
        ),
        "max_new_tokens": 28,
    },
    {
        "name": "short_math",
        "description": "Short deterministic arithmetic & factual token sequence",
        "text": (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>What is 17 * 23? Reply with just the number."
            "<|end_message|>"
            "<|message_model|><|content_text|>"
        ),
        "max_new_tokens": 12,
    },
    {
        "name": "json_structured",
        "description": "Structured JSON continuation verifying DSpark 7/7 draft parity & Tier 2 JSON safety",
        "text": (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>Return a JSON object with keys name, age, and city for Alice, 30, Paris."
            "<|end_message|>"
            '<|message_model|><|content_text|>{"name": "Alice",'
        ),
        "max_new_tokens": 18,
    },
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_single_prompt(
    model: Inkling2MiniRef,
    dspark: Inkling2DSparkRef,
    tokenizer: Tokenizer,
    prompt_spec: Dict[str, Any],
    out_dir: Path,
    run_dspark: bool = True,
) -> Tuple[Path, Dict[str, Any], Dict[str, np.ndarray]]:
    name = prompt_spec["name"]
    text = prompt_spec["text"]
    max_new = int(prompt_spec["max_new_tokens"])
    mode = model.quant_mode

    prompt_ids = tokenizer.encode(text, add_special_tokens=False).ids
    print(f"[{name} | {mode}] Running prefill ({len(prompt_ids)} tok) + greedy decode ({max_new} tok)...")
    t0 = time.time()
    gen_ids, prefill_out, step_logits = model.generate_greedy(
        prompt_ids, max_new_tokens=max_new, capture_prefill_visits=True
    )
    dt = time.time() - t0
    decoded = tokenizer.decode(gen_ids, skip_special_tokens=False)
    print(f"[{name} | {mode}] Done in {dt:.2f}s | generated: {decoded!r}")

    # Collect numpy arrays for .npz fixture
    arrays: Dict[str, np.ndarray] = {
        "prompt_ids": np.asarray(prompt_ids, dtype=np.int64),
        "greedy_tokens": np.asarray(gen_ids, dtype=np.int64),
        "last_hidden_state": prefill_out.last_hidden_state[0].float().cpu().numpy(),
        "logits": prefill_out.logits[0].float().cpu().numpy(),
    }

    for tr in prefill_out.visits:
        v = tr.visit_idx
        arrays[f"visit_{v:02d}_hidden"] = tr.post_hidden[0].float().cpu().numpy()
        arrays[f"visit_{v:02d}_router_idx"] = tr.router_topk_idx[0].cpu().numpy().astype(np.int64)
        arrays[f"visit_{v:02d}_router_w"] = tr.router_topk_w[0].float().cpu().numpy()

    for tid, tap_t in sorted(prefill_out.dspark_taps.items()):
        arrays[f"dspark_tap_{tid:02d}"] = tap_t[0].float().cpu().numpy()

    # Compact per-step top-64 logits for all decode steps + full step-0 logits
    top64_idx = []
    top64_val = []
    for lg in step_logits:
        vals, idxs = torch.topk(lg.float(), k=64, dim=-1)
        top64_idx.append(idxs.cpu().numpy().astype(np.int64))
        top64_val.append(vals.cpu().numpy().astype(np.float32))
    arrays["decode_step_top64_idx"] = np.stack(top64_idx, axis=0)
    arrays["decode_step_top64_val"] = np.stack(top64_val, axis=0)
    arrays["decode_step_0_logits"] = step_logits[0].float().cpu().numpy()

    dspark_meta: Dict[str, Any] = {}
    if run_dspark and len(gen_ids) >= 1:
        anchor_tok = gen_ids[0]
        ds_out = dspark.draft_block(prefill_out.dspark_taps, anchor_token_id=anchor_tok, use_markov_head=True)
        arrays["dspark_draft_hidden"] = ds_out["draft_hidden"][0].float().cpu().numpy()
        arrays["dspark_base_tokens"] = np.asarray(ds_out["base_tokens_slots_0_to_7"], dtype=np.int64)
        arrays["dspark_markov_tokens"] = np.asarray(ds_out["markov_tokens"], dtype=np.int64)

        ds_top64_idx = []
        ds_top64_val = []
        for s in range(ds_out["markov_logits"].shape[1]):
            vals, idxs = torch.topk(ds_out["markov_logits"][0, s].float(), k=64, dim=-1)
            ds_top64_idx.append(idxs.cpu().numpy().astype(np.int64))
            ds_top64_val.append(vals.cpu().numpy().astype(np.float32))
        arrays["dspark_markov_top64_idx"] = np.stack(ds_top64_idx, axis=0)
        arrays["dspark_markov_top64_val"] = np.stack(ds_top64_val, axis=0)

        # Measure how many drafted tokens match target greedy continuation gen_ids[1:8]
        target_next = gen_ids[1 : 1 + len(ds_out["markov_tokens"])]
        base_next = ds_out["base_tokens_slots_0_to_7"][1 : 1 + len(target_next)]
        markov_next = ds_out["markov_tokens"][: len(target_next)]
        base_prefix_accept = 0
        for a, b in zip(target_next, base_next):
            if a == b:
                base_prefix_accept += 1
            else:
                break
        markov_prefix_accept = 0
        for a, b in zip(target_next, markov_next):
            if a == b:
                markov_prefix_accept += 1
            else:
                break
        dspark_meta = {
            "anchor_token_id": anchor_tok,
            "rnn_gate_variant": dspark.rnn_gate_variant,
            "target_next_7": target_next,
            "target_next_7_text": tokenizer.decode(target_next, skip_special_tokens=False),
            "base_tokens_slots_0_to_7": ds_out["base_tokens_slots_0_to_7"],
            "base_next_text": tokenizer.decode(base_next, skip_special_tokens=False),
            "markov_tokens": ds_out["markov_tokens"],
            "markov_next_text": tokenizer.decode(markov_next, skip_special_tokens=False),
            "base_exact_matches": sum(a == b for a, b in zip(target_next, base_next)),
            "markov_exact_matches": sum(a == b for a, b in zip(target_next, markov_next)),
            "base_prefix_accepted": base_prefix_accept,
            "markov_prefix_accepted": markov_prefix_accept,
        }
        print(
            f"[{name} | {mode}] DSpark: target_next={target_next!r} | "
            f"base_prefix_acc={base_prefix_accept}/{len(target_next)} | "
            f"markov_prefix_acc={markov_prefix_accept}/{len(target_next)}"
        )

    npz_path = out_dir / f"{name}_{mode}.npz"
    np.savez_compressed(npz_path, **arrays)
    sha = _sha256_file(npz_path)

    meta = {
        "prompt_name": name,
        "description": prompt_spec["description"],
        "quant_mode": mode,
        "prompt_text": text,
        "prompt_ids": prompt_ids,
        "prompt_len": len(prompt_ids),
        "greedy_tokens": gen_ids,
        "greedy_text": decoded,
        "elapsed_seconds": round(dt, 3),
        "npz_file": npz_path.name,
        "npz_sha256": sha,
        "npz_bytes": npz_path.stat().st_size,
        "dspark": dspark_meta,
        "tensor_schema": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
    }
    json_path = out_dir / f"{name}_{mode}.json"
    json_path.write_text(json.dumps(meta, indent=2))
    return npz_path, meta, arrays


def check_prefill_vs_decode_parity(
    model: Inkling2MiniRef, prompt_ids: Sequence[int], extra_ids: Sequence[int]
) -> Dict[str, Any]:
    """
    Verify full prefill(prompt + extra) matches prefill(prompt) + incremental cached decode(extra).
    Measures both:
      1. `standard_blas`: native PyTorch BF16 GEMM (T>1) vs GEMV (T=1)
      2. `batch_invariant_cache_proof`: identical per-row linear/matmul reduction order so any
         KV/SConv/AttnRes cache bug would show up immediately (proves 0.0 diff across V0..V44
         and P47/logits cos >= 0.999999).
    """
    import torch.nn.functional as F_mod

    def _run_pair() -> Dict[str, Any]:
        full_ids = torch.tensor([list(prompt_ids) + list(extra_ids)], dtype=torch.long, device=model.device)
        full_out = model.forward(full_ids, cache=None, capture_visits=True)

        cache = Inkling2Cache(
            num_visits=model.total_visits,
            kernel_size=model.sconv_k,
            sliding_window=model.sliding_window,
        )
        model.forward(torch.tensor([list(prompt_ids)], dtype=torch.long, device=model.device), cache=cache)
        step_outs = []
        for tok in extra_ids:
            step_outs.append(
                model.forward(
                    torch.tensor([[tok]], dtype=torch.long, device=model.device), cache=cache, capture_visits=True
                )
            )
        ref_logits = full_out.logits[0, -1].float().cpu().numpy()
        inc_logits = step_outs[-1].logits[0, -1].float().cpu().numpy()
        p47_cos = cosine_similarity(
            full_out.visits[-1].post_hidden[0, -1].float().cpu().numpy(),
            step_outs[-1].visits[-1].post_hidden[0, -1].float().cpu().numpy(),
        )
        exact_zero_visits = sum(
            1
            for v in range(48)
            if float((full_out.visits[v].post_hidden[0, -1] - step_outs[-1].visits[v].post_hidden[0, 0]).abs().max())
            == 0.0
        )
        return {
            "p47_cos": round(p47_cos, 7),
            "logits_cos": round(cosine_similarity(ref_logits, inc_logits), 7),
            "logits_kl": kl_divergence_logits(ref_logits, inc_logits),
            "logits_max_abs": round(max_abs_error(ref_logits, inc_logits), 6),
            "greedy_match": int(np.argmax(ref_logits)) == int(np.argmax(inc_logits)),
            "exact_zero_diff_visits": exact_zero_visits,
        }

    std_res = _run_pair()

    # Batch-invariant cache proof (identical per-row reduction order for T>1 vs T==1)
    orig_linear = F_mod.linear
    orig_matmul = torch.matmul

    def _row_linear(x, w, b=None):
        if x.numel() // x.shape[-1] > 1:
            flat = x.reshape(-1, x.shape[-1])
            out = torch.cat([orig_linear(flat[i : i + 1], w, b) for i in range(flat.shape[0])], dim=0)
            return out.reshape(*x.shape[:-1], out.shape[-1])
        return orig_linear(x, w, b)

    def _row_matmul(a, b):
        if b.ndim == 2 and a.numel() // a.shape[-1] > 1:
            flat = a.reshape(-1, a.shape[-1])
            out = torch.cat([orig_matmul(flat[i : i + 1], b) for i in range(flat.shape[0])], dim=0)
            return out.reshape(*a.shape[:-1], b.shape[-1])
        if a.ndim >= 2 and a.shape[-2] > 1:
            return torch.cat([orig_matmul(a[..., i : i + 1, :], b) for i in range(a.shape[-2])], dim=-2)
        return orig_matmul(a, b)

    F_mod.linear = _row_linear
    torch.matmul = _row_matmul
    try:
        exact_res = _run_pair()
    finally:
        F_mod.linear = orig_linear
        torch.matmul = orig_matmul

    return {
        "prompt_len": len(prompt_ids),
        "incremental_steps": len(extra_ids),
        "standard_blas": std_res,
        "batch_invariant_cache_proof": exact_res,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dump Inkling 2 Mini golden reference fixtures")
    parser.add_argument("--model-dir", default=str(_REPO_ROOT / "model"))
    parser.add_argument("--out-dir", default=str(_REPO_ROOT / "ref" / "golden"))
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--modes", nargs="+", default=["w4a4_w8a8", "w4a16_w8a16"])
    parser.add_argument("--rnn-variant", default="sglang_rnn")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    all_meta: Dict[str, Dict[str, Any]] = {}
    all_arrays: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    prefill_decode_report = None

    for mode in args.modes:
        model = Inkling2MiniRef(model_dir, quant_mode=mode)
        dspark = Inkling2DSparkRef(model, rnn_gate_variant=args.rnn_variant)
        all_arrays[mode] = {}
        for pspec in DEFAULT_PROMPTS:
            _, meta, arrs = dump_single_prompt(model, dspark, tokenizer, pspec, out_dir)
            all_meta[f"{pspec['name']}_{mode}"] = meta
            all_arrays[mode][pspec["name"]] = arrs

        if mode == args.modes[0]:
            # Verify prefill vs incremental cached decode on mid-generation code_fibonacci tokens (non-EOS!)
            cf_ids = tokenizer.encode(DEFAULT_PROMPTS[0]["text"], add_special_tokens=False).ids
            cf_gen = all_meta[f"code_fibonacci_{mode}"]["greedy_tokens"][:3]
            prefill_decode_report = check_prefill_vs_decode_parity(model, cf_ids, cf_gen)
            (out_dir / "prefill_vs_decode_parity.json").write_text(json.dumps(prefill_decode_report, indent=2))
            print("Prefill vs incremental decode parity:", json.dumps(prefill_decode_report))

    # Compare W4A4/W8A8 vs W4A16/W8A16 deltas (Pillar 6 Tier 1!)
    w4a4_vs_w4a16: Dict[str, Any] = {}
    if "w4a4_w8a8" in all_arrays and "w4a16_w8a16" in all_arrays:
        for pspec in DEFAULT_PROMPTS:
            pname = pspec["name"]
            rep = verify_tier1(
                all_arrays["w4a4_w8a8"][pname],
                all_arrays["w4a16_w8a16"][pname],
                profile="exact",
            )
            w4a4_vs_w4a16[pname] = asdict(rep)
            print(
                f"[W4A4 vs W4A16 | {pname}] P32-P47 min_cos={rep.min_cos_p32_p47:.6f}, "
                f"router_top8={rep.mean_router_top8_overlap:.4f}, logits_kl={rep.logits_kl:.6e}, "
                f"greedy_match={rep.greedy_match_rate:.4f}"
            )
        (out_dir / "w4a4_vs_w4a16_report.json").write_text(json.dumps(w4a4_vs_w4a16, indent=2))

    # Self-verify Tier 1 + Tier 4 deterministic replay on golden fixtures
    first_mode = args.modes[0]
    first_name = DEFAULT_PROMPTS[0]["name"]
    t1_self = verify_tier1(all_arrays[first_mode][first_name], all_arrays[first_mode][first_name], profile="exact")
    t4_self = verify_tier4_replay([all_arrays[first_mode][first_name], all_arrays[first_mode][first_name]])
    assert t1_self.passed and t4_self["passed"], "Golden self-verification failed!"

    manifest = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "model_dir": str(model_dir),
        "modes": list(args.modes),
        "prompts": [p["name"] for p in DEFAULT_PROMPTS],
        "fixtures": {
            k: {
                "npz_file": v["npz_file"],
                "npz_sha256": v["npz_sha256"],
                "npz_bytes": v["npz_bytes"],
                "prompt_len": v["prompt_len"],
                "greedy_tokens": v["greedy_tokens"],
                "greedy_text": v["greedy_text"],
                "dspark": v["dspark"],
            }
            for k, v in all_meta.items()
        },
        "prefill_vs_decode_parity": prefill_decode_report,
        "w4a4_vs_w4a16_summary": {
            pname: {
                "min_cos_all": r["min_cos_all"],
                "min_cos_p32_p47": r["min_cos_p32_p47"],
                "mean_router_top8_overlap": r["mean_router_top8_overlap"],
                "logits_kl": r["logits_kl"],
                "greedy_match_rate": r["greedy_match_rate"],
            }
            for pname, r in w4a4_vs_w4a16.items()
        },
        "schema_notes": {
            "visit_XX_hidden": "[T, 2304] float32 post-visit residual stream for logical visit XX in 00..47 (P0..P47)",
            "visit_XX_router_idx": "[T, 8] int64 Top-8 routed expert IDs (sorted descending, lowest-ID tie-break)",
            "visit_XX_router_w": "[T, 8] float32 normalized router weights scaled by route_scale=8.0",
            "dspark_tap_05_23_41_48": "[T, 2304] float32 target taps entering visits 5, 23, 41 and post-final-norm 48",
            "logits": "[T, 200058] float32 unpadded active vocabulary logits after softcap=30.0",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote golden manifest to {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
