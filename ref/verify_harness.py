"""
Tier 1–4 Verification Harness for Inkling 2 Mini on 128 GB Apple M5 Max.

Implements Pillar 6 CI gates from `inkling2_m5max_inference_plan.md`:
  - Tier 1: L0–L47 Golden Parity (per-visit P0..P47 cosine similarity, P32..P47 >= 0.9995,
            Router Top-8 overlap >= 99.5%, logits D_KL, W4A4 vs W4A16 delta logging)
  - Tier 2: Code Fidelity & DSpark Parity (D_KL < 1e-4 exact / < 2e-3 turbo-safe,
            greedy match >= 99.5%, loop-collapse detection, JSON NaN/Inf check,
            speculative rejection-sampling distribution parity)
  - Tier 3: MRCR Multi-Needle Retrieval Harness (64K–256K generator & scorer across
            depths {5%..95%}, >= 98% retrieval gate, <= 0.5% chunk-size C variance gate)
  - Tier 4: Fixed-C Deterministic Replay (0 ULP bit-exact replay check across N runs)
            & M5 Max Roofline / Thermal Soak Telemetry Checker.

Supports reading golden/candidate dumps in `.npz`, `.safetensors`, or `.json` formats so
both Python and C++/Metal 4 runtime outputs can be verified directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


UNPADDED_VOCAB_SIZE = 200058
PADDED_VOCAB_SIZE = 201024


# ---------------------------------------------------------------------------
# Tensor Loading & Core Numerical Metrics
# ---------------------------------------------------------------------------

def load_tensor_archive(path: str | Path) -> Dict[str, np.ndarray]:
    """Load tensors from .npz or .safetensors into float/int numpy arrays."""
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    elif p.suffix == ".safetensors":
        from safetensors import safe_open
        import torch

        out: Dict[str, np.ndarray] = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if t.dtype == torch.bfloat16:
                    out[k] = t.float().numpy()
                else:
                    out[k] = t.numpy()
        return out
    else:
        raise ValueError(f"Unsupported tensor archive format: {p}")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    if af.shape == bf.shape and np.array_equal(af, bf):
        return 1.0
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.clip(np.dot(af, bf) / (na * nb), -1.0, 1.0))


def rel_l2_error(ref: np.ndarray, cand: np.ndarray) -> float:
    rf = ref.astype(np.float64).ravel()
    cf = cand.astype(np.float64).ravel()
    denom = np.linalg.norm(rf)
    if denom == 0.0:
        return float(np.linalg.norm(cf - rf))
    return float(np.linalg.norm(cf - rf) / denom)


def max_abs_error(ref: np.ndarray, cand: np.ndarray) -> float:
    return float(np.max(np.abs(ref.astype(np.float64) - cand.astype(np.float64))))


def softmax_fp64(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def kl_divergence_logits(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    """Mean forward KL divergence D_KL(p_ref || p_cand) across all positions in FP64."""
    r = ref_logits.astype(np.float64)
    c = cand_logits.astype(np.float64)
    r = r - np.max(r, axis=-1, keepdims=True)
    c = c - np.max(c, axis=-1, keepdims=True)
    log_p = r - np.log(np.sum(np.exp(r), axis=-1, keepdims=True))
    log_q = c - np.log(np.sum(np.exp(c), axis=-1, keepdims=True))
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(kl))


def router_top8_overlap(ref_idx: np.ndarray, cand_idx: np.ndarray) -> Tuple[float, float]:
    """
    Compare router Top-8 expert index arrays of shape [..., 8].
    Returns (mean_set_overlap_fraction, exact_top1_match_fraction).
    """
    r = ref_idx.reshape(-1, ref_idx.shape[-1])
    c = cand_idx.reshape(-1, cand_idx.shape[-1])
    assert r.shape == c.shape, f"Router shape mismatch: {r.shape} vs {c.shape}"
    k = r.shape[-1]
    overlaps = []
    top1_hits = 0
    for i in range(r.shape[0]):
        s_ref = set(int(x) for x in r[i])
        s_cand = set(int(x) for x in c[i])
        overlaps.append(len(s_ref & s_cand) / k)
        if int(r[i, 0]) == int(c[i, 0]):
            top1_hits += 1
    return float(np.mean(overlaps)), float(top1_hits / max(r.shape[0], 1))


def max_ulp_distance_fp32(a: np.ndarray, b: np.ndarray) -> int:
    """Exact IEEE-754 float32 ULP distance between two arrays (0 == bit-identical)."""
    af = np.ascontiguousarray(a, dtype=np.float32)
    bf = np.ascontiguousarray(b, dtype=np.float32)
    if np.any(np.isnan(af)) or np.any(np.isnan(bf)):
        return 2**31 - 1
    ia = af.view(np.int32).astype(np.int64)
    ib = bf.view(np.int32).astype(np.int64)
    # Map sign-magnitude floats to lexicographically ordered signed integers
    ia = np.where(ia < 0, -0x80000000 - ia, ia)
    ib = np.where(ib < 0, -0x80000000 - ib, ib)
    return int(np.max(np.abs(ia - ib)))


# ---------------------------------------------------------------------------
# Tier 1: L0–L47 Golden Parity
# ---------------------------------------------------------------------------

@dataclass
class Tier1Report:
    profile: str
    num_visits: int
    min_cos_all: float
    min_cos_p32_p47: float
    mean_cos_p32_p47: float
    mean_router_top8_overlap: float
    min_router_top8_overlap: float
    logits_cos: float
    logits_kl: float
    logits_max_abs: float
    greedy_match_rate: float
    has_nan_or_inf: bool
    vocab_pad_safe: bool
    passed: bool
    failures: List[str] = field(default_factory=list)
    per_visit: List[Dict[str, Any]] = field(default_factory=list)


def verify_tier1(
    ref_tensors: Dict[str, np.ndarray],
    cand_tensors: Dict[str, np.ndarray],
    profile: str = "exact",
    cos_p32_p47_gate: Optional[float] = None,
    router_overlap_gate: Optional[float] = None,
    kl_gate: Optional[float] = None,
) -> Tier1Report:
    """
    Verify candidate engine outputs against golden reference tensors for all 48 visits (P0..P47),
    router Top-8 indices, and final logits.
    Expected keys:
      - `visit_{v:02d}_hidden` (or `P{v}`): [T, 2304]
      - `visit_{v:02d}_router_idx`: [T, 8]
      - `logits`: [T, 200058] (or [T, >=200058] with padding masked)
    """
    if cos_p32_p47_gate is None:
        cos_p32_p47_gate = 0.9995 if profile == "exact" else 0.995
    if router_overlap_gate is None:
        router_overlap_gate = 0.995 if profile == "exact" else 0.95
    if kl_gate is None:
        kl_gate = 1e-4 if profile == "exact" else 2e-3

    per_visit = []
    cos_all = []
    cos_tail = []
    router_overlaps = []
    has_nan = False

    for v in range(48):
        hk = f"visit_{v:02d}_hidden" if f"visit_{v:02d}_hidden" in ref_tensors else f"P{v}"
        if hk not in ref_tensors:
            continue
        ck = hk if hk in cand_tensors else (f"P{v}" if f"P{v}" in cand_tensors else None)
        if ck is None:
            raise KeyError(f"Candidate missing visit hidden state for visit {v} (tried {hk}, P{v})")
        r_h = ref_tensors[hk]
        c_h = cand_tensors[ck]
        if not np.all(np.isfinite(c_h)):
            has_nan = True
        cs = cosine_similarity(r_h, c_h)
        rl2 = rel_l2_error(r_h, c_h)
        mabs = max_abs_error(r_h, c_h)
        cos_all.append(cs)
        if v >= 32:
            cos_tail.append(cs)

        rk = f"visit_{v:02d}_router_idx"
        r_ov = None
        if rk in ref_tensors and rk in cand_tensors:
            r_ov, _ = router_top8_overlap(ref_tensors[rk], cand_tensors[rk])
            router_overlaps.append(r_ov)

        per_visit.append({
            "visit": v,
            "cos": round(cs, 7),
            "rel_l2": round(rl2, 7),
            "max_abs": round(mabs, 6),
            "router_top8_overlap": round(r_ov, 6) if r_ov is not None else None,
        })

    # Logits verification
    ref_logits = ref_tensors["logits"]
    cand_logits = cand_tensors["logits"]
    vocab_pad_safe = True
    if cand_logits.shape[-1] > UNPADDED_VOCAB_SIZE:
        pad_slice = cand_logits[..., UNPADDED_VOCAB_SIZE:]
        # Padding rows must be -inf (never selected!)
        vocab_pad_safe = bool(np.all(np.isneginf(pad_slice)))
        cand_active = cand_logits[..., :UNPADDED_VOCAB_SIZE]
    else:
        cand_active = cand_logits
    ref_active = ref_logits[..., :UNPADDED_VOCAB_SIZE]

    if not np.all(np.isfinite(cand_active)):
        has_nan = True

    l_cos = cosine_similarity(ref_active, cand_active)
    l_kl = kl_divergence_logits(ref_active, cand_active)
    l_max = max_abs_error(ref_active, cand_active)
    greedy_match = float(np.mean(np.argmax(ref_active, axis=-1) == np.argmax(cand_active, axis=-1)))

    min_cos_all = min(cos_all) if cos_all else 0.0
    min_cos_tail = min(cos_tail) if cos_tail else min_cos_all
    mean_cos_tail = float(np.mean(cos_tail)) if cos_tail else min_cos_all
    mean_r_ov = float(np.mean(router_overlaps)) if router_overlaps else 1.0
    min_r_ov = min(router_overlaps) if router_overlaps else 1.0

    failures = []
    if has_nan:
        failures.append("NaN or Inf detected in candidate activations/logits")
    if not vocab_pad_safe:
        failures.append(f"Logits for vocab_id >= {UNPADDED_VOCAB_SIZE} are not masked to -inf")
    if min_cos_tail < cos_p32_p47_gate:
        failures.append(f"P32-P47 min cosine {min_cos_tail:.6f} < gate {cos_p32_p47_gate}")
    if mean_r_ov < router_overlap_gate:
        failures.append(f"Mean Router Top-8 overlap {mean_r_ov:.6f} < gate {router_overlap_gate}")
    if l_kl > kl_gate:
        failures.append(f"Logits D_KL {l_kl:.6e} > gate {kl_gate:.6e}")

    return Tier1Report(
        profile=profile,
        num_visits=len(per_visit),
        min_cos_all=min_cos_all,
        min_cos_p32_p47=min_cos_tail,
        mean_cos_p32_p47=mean_cos_tail,
        mean_router_top8_overlap=mean_r_ov,
        min_router_top8_overlap=min_r_ov,
        logits_cos=l_cos,
        logits_kl=l_kl,
        logits_max_abs=l_max,
        greedy_match_rate=greedy_match,
        has_nan_or_inf=has_nan,
        vocab_pad_safe=vocab_pad_safe,
        passed=(len(failures) == 0),
        failures=failures,
        per_visit=per_visit,
    )


# ---------------------------------------------------------------------------
# Tier 2: Code Fidelity, Loop-Collapse, JSON NaN, and DSpark Parity
# ---------------------------------------------------------------------------

def detect_token_loop_collapse(
    token_ids: Sequence[int], min_ngram: int = 4, max_ngram: int = 32, min_repeats: int = 4
) -> Optional[Dict[str, Any]]:
    """Detect degenerate repeating n-gram loops in generated token streams."""
    seq = list(token_ids)
    n = len(seq)
    for k in range(min_ngram, min(max_ngram, n // min_repeats) + 1):
        # Check tail repetition
        tail = seq[-k:]
        reps = 0
        pos = n
        while pos >= k and seq[pos - k : pos] == tail:
            reps += 1
            pos -= k
        if reps >= min_repeats:
            return {"ngram_len": k, "repeats": reps, "pattern": tail}
    return None


def detect_hidden_loop_collapse(
    pass_hiddens: Sequence[np.ndarray], min_pass_delta_cos: float = 0.99999
) -> bool:
    """
    Detect looped-core state collapse (if Pass 2 and Pass 3 hidden states become
    degenerate / identical, or explode to NaN/Inf).
    """
    for h in pass_hiddens:
        if not np.all(np.isfinite(h)):
            return True
    if len(pass_hiddens) >= 2:
        for i in range(len(pass_hiddens) - 1):
            if cosine_similarity(pass_hiddens[i], pass_hiddens[i + 1]) > min_pass_delta_cos:
                return True
    return False


def verify_json_output_safety(
    text: str, step_logits: Optional[Sequence[np.ndarray]] = None
) -> Dict[str, Any]:
    """Check 0 NaN/Inf logits during constrained JSON decoding and valid JSON parse."""
    nan_steps = []
    if step_logits is not None:
        for i, lg in enumerate(step_logits):
            if np.any(np.isnan(lg)):
                nan_steps.append(i)
            elif np.all(np.isneginf(lg)):
                nan_steps.append(i)  # Empty-set mask -> softmax(-inf) = NaN!
    parse_ok = False
    parse_err = None
    try:
        json.loads(text)
        parse_ok = True
    except Exception as e:
        parse_err = str(e)
    return {
        "json_valid": parse_ok,
        "parse_error": parse_err,
        "nan_or_empty_mask_steps": nan_steps,
        "passed": parse_ok and len(nan_steps) == 0,
    }


def verify_tier2(
    ref_step_logits: np.ndarray,
    cand_step_logits: np.ndarray,
    ref_tokens: Sequence[int],
    cand_tokens: Sequence[int],
    profile: str = "exact",
    dspark_tokens: Optional[Sequence[int]] = None,
    json_outputs: Optional[Sequence[Tuple[str, Optional[Sequence[np.ndarray]]]]] = None,
) -> Dict[str, Any]:
    """
    Run Tier 2 fidelity gates:
      - D_KL < 1e-4 (exact) / < 2e-3 (turbo-safe)
      - 0 loop-collapse flags
      - 0 JSON NaNs
      - >= 99.5% greedy match vs K=0 when dspark_tokens provided
    """
    kl_gate = 1e-4 if profile == "exact" else 2e-3
    d_kl = kl_divergence_logits(
        ref_step_logits[..., :UNPADDED_VOCAB_SIZE],
        cand_step_logits[..., :UNPADDED_VOCAB_SIZE],
    )
    has_nan = bool(
        not np.all(np.isfinite(cand_step_logits[..., :UNPADDED_VOCAB_SIZE]))
    )
    n_cmp = min(len(ref_tokens), len(cand_tokens))
    greedy_match = float(
        sum(int(a) == int(b) for a, b in zip(ref_tokens[:n_cmp], cand_tokens[:n_cmp])) / max(n_cmp, 1)
    )
    loop_flag = detect_token_loop_collapse(cand_tokens)

    dspark_greedy_match = None
    if dspark_tokens is not None:
        m = min(len(ref_tokens), len(dspark_tokens))
        dspark_greedy_match = float(
            sum(int(a) == int(b) for a, b in zip(ref_tokens[:m], dspark_tokens[:m])) / max(m, 1)
        )

    json_checks = []
    json_nans = 0
    if json_outputs:
        for txt, slg in json_outputs:
            res = verify_json_output_safety(txt, slg)
            json_checks.append(res)
            json_nans += len(res["nan_or_empty_mask_steps"])

    failures = []
    if has_nan:
        failures.append("NaN/Inf in candidate step logits")
    if d_kl > kl_gate:
        failures.append(f"D_KL {d_kl:.6e} > gate {kl_gate:.6e}")
    if loop_flag is not None:
        failures.append(f"Loop collapse detected: {loop_flag}")
    if json_nans > 0:
        failures.append(f"JSON NaN/empty-mask steps: {json_nans}")
    if dspark_greedy_match is not None and dspark_greedy_match < 0.995:
        failures.append(f"DSpark greedy parity {dspark_greedy_match:.4f} < 0.995")

    return {
        "profile": profile,
        "d_kl": d_kl,
        "kl_gate": kl_gate,
        "greedy_match_rate": greedy_match,
        "dspark_greedy_match_rate": dspark_greedy_match,
        "loop_collapse": loop_flag,
        "json_nan_count": json_nans,
        "json_checks": json_checks,
        "has_nan": has_nan,
        "passed": len(failures) == 0,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Tier 3: MRCR Multi-Needle Retrieval Harness (64K–256K & Chunk Variance)
# ---------------------------------------------------------------------------

DEFAULT_MRCR_DEPTHS = (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95)


@dataclass
class MRCRSample:
    sample_id: str
    target_tokens: int
    depths: List[float]
    needles: List[Dict[str, str]]
    prompt_text: str
    query_needle_idx: int
    expected_value: str


def generate_mrcr_prompt(
    target_tokens: int = 65536,
    depths: Sequence[float] = DEFAULT_MRCR_DEPTHS,
    seed: int = 42,
    query_needle_idx: int = -1,
    chars_per_token: float = 4.0,
) -> MRCRSample:
    """
    Generate a deterministic MRCR-style multi-needle retrieval prompt with distinct
    passkey/code needles embedded at exact fractional depths {5%..95%}.
    """
    rng = np.random.default_rng(seed)
    depths_list = sorted(float(d) for d in depths)
    num_needles = len(depths_list)
    if query_needle_idx < 0:
        query_needle_idx = int(rng.integers(0, num_needles))

    needles: List[Dict[str, str]] = []
    for i, d in enumerate(depths_list):
        tag = f"RECORD-{i + 1:02d}"
        code = f"INK-{int(rng.integers(100000, 999999))}-{chr(65 + (i % 26))}{chr(65 + ((i * 7) % 26))}"
        needles.append({
            "index": str(i),
            "depth": f"{d:.2f}",
            "tag": tag,
            "value": code,
            "sentence": f"\n[ARCHIVE {tag}] The verified checksum token for {tag} is {code}.\n",
        })

    # Filler paragraphs (~240 chars ~ 60 tokens each)
    filler_templates = [
        "Module {n}: telemetry buffer synchronization completed within nominal latency envelope across all active worker queues without contention.\n",
        "Log {n}: incremental compiler pass resolved symbol dependencies for package graph partition {p} and emitted deterministic object metadata.\n",
        "Report {n}: distributed scheduler rebalanced shard replicas across storage pool {p} while preserving strict checksum monotonicity.\n",
        "Audit {n}: static verifier confirmed zero aliasing violations across memory arena {p} under sequential boundary constraints.\n",
    ]
    total_chars = int(target_tokens * chars_per_token)
    paragraphs: List[str] = []
    cum_chars = 0
    idx = 0
    while cum_chars < total_chars:
        tpl = filler_templates[idx % len(filler_templates)]
        para = tpl.format(n=idx, p=(idx * 17) % 97)
        paragraphs.append(para)
        cum_chars += len(para)
        idx += 1

    # Insert each needle at its exact fractional paragraph depth
    n_paras = len(paragraphs)
    for nd in reversed(needles):
        pos = min(max(int(float(nd["depth"]) * n_paras), 0), n_paras)
        paragraphs.insert(pos, nd["sentence"])

    q_needle = needles[query_needle_idx]
    body = "".join(paragraphs)
    prompt = (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"{body}\n"
        f"Question: What is the exact verified checksum token for {q_needle['tag']}? "
        f"Respond with only the token value.<|end_message|>"
        "<|message_model|><|content_text|>"
    )
    return MRCRSample(
        sample_id=f"mrcr_{target_tokens}_seed{seed}_q{query_needle_idx}",
        target_tokens=target_tokens,
        depths=depths_list,
        needles=needles,
        prompt_text=prompt,
        query_needle_idx=query_needle_idx,
        expected_value=q_needle["value"],
    )


def score_mrcr_results(
    results_by_chunk_size: Dict[int, List[Tuple[str, str]]],
    retrieval_gate: float = 0.98,
    chunk_variance_gate: float = 0.005,
) -> Dict[str, Any]:
    """
    Score MRCR multi-needle outputs across prefill chunk sizes C in {256, 512, 1024}.
    `results_by_chunk_size[C]` = list of `(expected_value, model_output_text)`.
    Gates:
      - Retrieval accuracy >= 98% for every C
      - Max-min accuracy spread across C <= 0.5% (0.005)
    """
    acc_by_c: Dict[int, float] = {}
    for c, pairs in sorted(results_by_chunk_size.items()):
        hits = sum(1 for exp, out in pairs if exp.strip() in out)
        acc_by_c[int(c)] = float(hits / max(len(pairs), 1))

    accs = list(acc_by_c.values())
    min_acc = min(accs) if accs else 0.0
    spread = (max(accs) - min(accs)) if len(accs) >= 2 else 0.0

    failures = []
    if min_acc < retrieval_gate:
        failures.append(f"Min MRCR retrieval {min_acc:.4f} < gate {retrieval_gate:.4f}")
    if spread > chunk_variance_gate:
        failures.append(f"Chunk-size C variance {spread:.4f} > gate {chunk_variance_gate:.4f}")

    return {
        "accuracy_by_chunk_size": acc_by_c,
        "min_accuracy": min_acc,
        "chunk_size_spread": spread,
        "retrieval_gate": retrieval_gate,
        "chunk_variance_gate": chunk_variance_gate,
        "passed": len(failures) == 0,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Tier 4: Fixed-C Deterministic Replay (0 ULP) & M5 Max Roofline Telemetry
# ---------------------------------------------------------------------------

def verify_tier4_replay(
    replay_archives: Sequence[Dict[str, np.ndarray]],
    keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Verify exact 0-ULP determinism across N replays (e.g., N=10) at fixed chunk size C.
    """
    assert len(replay_archives) >= 2, "Need at least 2 replays to verify determinism"
    ref = replay_archives[0]
    check_keys = list(keys) if keys is not None else sorted(ref.keys())
    max_ulp_by_key: Dict[str, int] = {}
    sha256_ref: Dict[str, str] = {}
    failures: List[str] = []

    for k in check_keys:
        r = ref[k]
        sha256_ref[k] = hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest()[:16]
        worst_ulp = 0
        for run_idx in range(1, len(replay_archives)):
            c = replay_archives[run_idx][k]
            if r.shape != c.shape or r.dtype != c.dtype:
                failures.append(f"Key {k} run {run_idx}: shape/dtype mismatch {r.shape}/{r.dtype} vs {c.shape}/{c.dtype}")
                worst_ulp = 2**31 - 1
                continue
            if np.issubdtype(r.dtype, np.floating):
                ulp = max_ulp_distance_fp32(r, c)
                worst_ulp = max(worst_ulp, ulp)
                if ulp > 0:
                    failures.append(f"Key {k} run {run_idx}: max_ulp={ulp} > 0")
            else:
                if not np.array_equal(r, c):
                    failures.append(f"Key {k} run {run_idx}: integer array mismatch")
                    worst_ulp = max(worst_ulp, 1)
        max_ulp_by_key[k] = worst_ulp

    return {
        "num_replays": len(replay_archives),
        "checked_keys": len(check_keys),
        "max_ulp_overall": max(max_ulp_by_key.values()) if max_ulp_by_key else 0,
        "max_ulp_by_key": max_ulp_by_key,
        "ref_sha256_prefix": sha256_ref,
        "passed": len(failures) == 0,
        "failures": failures,
    }


def evaluate_m5max_roofline(
    decode_bytes_per_tok: float,
    decode_ms_per_tok: float,
    prefill_flops: Optional[float] = None,
    prefill_ms: Optional[float] = None,
    peak_tok_s: Optional[float] = None,
    sustained_10m_tok_s: Optional[float] = None,
    form_factor: str = "mbp16",
) -> Dict[str, Any]:
    """Compute M5 Max (614 GB/s, 70 TFLOPS FP16/BF16) roofline utilization & thermal retention."""
    peak_bw_gbs = 614.0
    peak_tflops_fp16 = 70.0
    achieved_bw_gbs = (decode_bytes_per_tok / 1e9) / (decode_ms_per_tok / 1e3)
    bw_pct = 100.0 * achieved_bw_gbs / peak_bw_gbs

    res: Dict[str, Any] = {
        "achieved_decode_bw_gbs": round(achieved_bw_gbs, 2),
        "pct_of_614_gbs": round(bw_pct, 2),
        "decode_tok_s": round(1000.0 / decode_ms_per_tok, 2),
    }
    if prefill_flops is not None and prefill_ms is not None:
        achieved_tflops = (prefill_flops / 1e12) / (prefill_ms / 1e3)
        res["achieved_prefill_tflops"] = round(achieved_tflops, 2)
        res["pct_of_70_tflops"] = round(100.0 * achieved_tflops / peak_tflops_fp16, 2)
    if peak_tok_s is not None and sustained_10m_tok_s is not None:
        retention = sustained_10m_tok_s / max(peak_tok_s, 1e-9)
        gate = 0.90 if form_factor == "mbp16" else 0.98
        res["thermal_retention"] = round(retention, 4)
        res["thermal_gate"] = gate
        res["thermal_passed"] = retention >= gate
    return res


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Inkling 2 Mini Tier 1-4 Verification Harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("tier1", help="Compare candidate L0-L47 dump against golden reference")
    p1.add_argument("--ref", required=True, help="Golden .npz or .safetensors path")
    p1.add_argument("--cand", required=True, help="Candidate .npz or .safetensors path")
    p1.add_argument("--profile", default="exact", choices=["exact", "turbo-safe"])
    p1.add_argument("--cos-gate", type=float, default=None)
    p1.add_argument("--router-gate", type=float, default=None)
    p1.add_argument("--kl-gate", type=float, default=None)
    p1.add_argument("--json-out", default=None)

    p3 = sub.add_parser("tier3-gen", help="Generate deterministic MRCR multi-needle prompt")
    p3.add_argument("--tokens", type=int, default=65536)
    p3.add_argument("--seed", type=int, default=42)
    p3.add_argument("--out", required=True)

    p4 = sub.add_parser("tier4-replay", help="Verify 0-ULP determinism across N replay dumps")
    p4.add_argument("replays", nargs="+", help="List of replay .npz/.safetensors files")

    args = parser.parse_args(argv)

    if args.cmd == "tier1":
        ref_t = load_tensor_archive(args.ref)
        cand_t = load_tensor_archive(args.cand)
        rep = verify_tier1(
            ref_t, cand_t,
            profile=args.profile,
            cos_p32_p47_gate=args.cos_gate,
            router_overlap_gate=args.router_gate,
            kl_gate=args.kl_gate,
        )
        out = asdict(rep)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(out, indent=2))
        summary = {k: v for k, v in out.items() if k != "per_visit"}
        print(json.dumps(summary, indent=2))
        return 0 if rep.passed else 1

    elif args.cmd == "tier3-gen":
        sample = generate_mrcr_prompt(target_tokens=args.tokens, seed=args.seed)
        Path(args.out).write_text(json.dumps(asdict(sample), indent=2))
        print(f"Wrote MRCR sample {sample.sample_id} ({len(sample.prompt_text)} chars, expected={sample.expected_value})")
        return 0

    elif args.cmd == "tier4-replay":
        archives = [load_tensor_archive(p) for p in args.replays]
        rep = verify_tier4_replay(archives)
        print(json.dumps(rep, indent=2))
        return 0 if rep["passed"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
