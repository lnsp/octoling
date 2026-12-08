"""
End-to-End Verification Suite for the Inkling 2 Mini Reference Oracle (`ref/`).

Verifies:
  1. Low-level math & quantization primitives (NVFP4 nibble order + amax/2688,
     MXFP8 UE8M0 [1,32], fouroversix_mae, Softcapped SwiGLU raw-gate sigmoid).
  2. Golden fixtures in `ref/golden/` (SHA-256, schema, coherence, prefill-vs-decode
     parity, DSpark acceptance, W4A4 vs W4A16 report).
  3. Pillar 6 Tier 1–4 harness (`ref/verify_harness.py`) across both `.npz` and
     `.safetensors` archives, including positive and negative edge cases.
  4. Live 0-ULP deterministic replay through `Inkling2MiniRef` across 2 fresh runs.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inkling_ref import (
    Inkling2MiniRef,
    dequantize_mxfp8_expert,
    dequantize_nvfp4_expert,
    fake_quantize_act_mxfp8,
    fake_quantize_act_nvfp4_fouroversix_mae,
    softcap,
)
from verify_harness import (
    UNPADDED_VOCAB_SIZE,
    detect_hidden_loop_collapse,
    detect_token_loop_collapse,
    evaluate_m5max_roofline,
    generate_mrcr_prompt,
    load_tensor_archive,
    max_ulp_distance_fp32,
    score_mrcr_results,
    verify_json_output_safety,
    verify_tier1,
    verify_tier2,
    verify_tier4_replay,
)

GOLDEN_DIR = SCRIPT_DIR / "golden"
MODEL_DIR = SCRIPT_DIR.parent / "model"


def test_quantization_and_math_primitives() -> None:
    # 1. NVFP4 bit-exact dequant (low nibble = even col, high nibble = odd col)
    # Byte 0x72 => low nibble 2 (+1.0), high nibble 7 (+6.0)
    packed = torch.full((2, 8), 0x72, dtype=torch.uint8)  # logical [2, 16]
    scales = torch.full((2, 1), 2.0, dtype=torch.float8_e4m3fn)
    amax = torch.tensor(2688.0 * 0.5, dtype=torch.float32)  # outer_scale = 0.5
    denom = torch.tensor(2688.0, dtype=torch.float32)
    deq = dequantize_nvfp4_expert(packed, scales, amax, denom).float()
    assert deq.shape == (2, 16)
    assert torch.allclose(deq[:, 0::2], torch.full((2, 8), 1.0))  # 1.0 * 2.0 * 0.5
    assert torch.allclose(deq[:, 1::2], torch.full((2, 8), 6.0))  # 6.0 * 2.0 * 0.5

    # 2. MXFP8 bit-exact dequant (UE8M0: 127 => 2^0=1.0, 128 => 2^1=2.0)
    w_fp8 = torch.full((2, 32), 1.5, dtype=torch.float8_e4m3fn)
    s_u8 = torch.tensor([[127], [128]], dtype=torch.uint8)
    deq8 = dequantize_mxfp8_expert(w_fp8, s_u8).float()
    assert torch.allclose(deq8[0], torch.full((32,), 1.5))
    assert torch.allclose(deq8[1], torch.full((32,), 3.0))

    # 3. Activation fake-quantizers (deterministic, finite, reasonable reconstruction)
    torch.manual_seed(0)
    x = torch.randn(4, 2304, dtype=torch.bfloat16)
    x4_a = fake_quantize_act_nvfp4_fouroversix_mae(x)
    x4_b = fake_quantize_act_nvfp4_fouroversix_mae(x)
    assert torch.equal(x4_a, x4_b) and torch.isfinite(x4_a).all()
    cos4 = float(torch.nn.functional.cosine_similarity(x.float().flatten(), x4_a.float().flatten(), dim=0))
    assert cos4 > 0.96, f"Unexpected NVFP4 activation cosine: {cos4}"

    x8_a = fake_quantize_act_mxfp8(x)
    x8_b = fake_quantize_act_mxfp8(x)
    assert torch.equal(x8_a, x8_b) and torch.isfinite(x8_a).all()
    cos8 = float(torch.nn.functional.cosine_similarity(x.float().flatten(), x8_a.float().flatten(), dim=0))
    assert cos8 > 0.998, f"Unexpected MXFP8 activation cosine: {cos8}"

    # 4. Softcapped SwiGLU sanity (sigmoid uses RAW gate)
    g = torch.tensor([10.0])
    u = torch.tensor([100.0])
    y_correct = softcap(g, 4.0) * torch.sigmoid(g) * softcap(u, 25.0)
    y_wrong = softcap(g, 4.0) * torch.sigmoid(softcap(g, 4.0)) * softcap(u, 25.0)
    assert float(torch.abs(y_correct - y_wrong)) > 1.0
    print("[PASS] test_quantization_and_math_primitives")


def test_golden_fixtures_and_schema() -> None:
    manifest_path = GOLDEN_DIR / "manifest.json"
    assert manifest_path.exists(), f"Missing {manifest_path}"
    manifest = json.loads(manifest_path.read_text())

    assert manifest["model"] == "thinkingmachines/Inkling-2-Mini"
    assert set(manifest["modes"]) >= {"w4a4_w8a8", "w4a16_w8a16"}
    assert set(manifest["prompts"]) >= {"code_fibonacci", "short_math", "json_structured"}

    # Check prefill-vs-decode parity (both standard BLAS and exact 48/48 batch-invariant cache proof)
    parity = manifest["prefill_vs_decode_parity"]
    std_p = parity["standard_blas"]
    inv_p = parity["batch_invariant_cache_proof"]
    assert std_p["greedy_match"] is True and std_p["logits_cos"] >= 0.998 and std_p["logits_kl"] < 1e-4, f"Standard parity failed: {std_p}"
    assert inv_p["greedy_match"] is True, f"Batch-invariant parity failed: {inv_p}"
    assert inv_p["p47_cos"] == 1.0, f"Batch-invariant P47 cos not 1.0: {inv_p}"
    assert inv_p["logits_cos"] == 1.0, f"Batch-invariant logits cos not 1.0: {inv_p}"
    assert inv_p["logits_max_abs"] == 0.0, f"Batch-invariant logits max_abs not 0.0: {inv_p}"
    assert inv_p["exact_zero_diff_visits"] == 48, f"Expected 48/48 exact-zero visits: {inv_p}"

    # Verify every fixture's SHA-256, tensors, and coherent outputs
    for key, fmeta in manifest["fixtures"].items():
        npz_path = GOLDEN_DIR / fmeta["npz_file"]
        assert npz_path.exists()
        sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
        assert sha == fmeta["npz_sha256"], f"SHA mismatch on {npz_path}"

        arrs = load_tensor_archive(npz_path)
        assert arrs["logits"].shape[-1] == UNPADDED_VOCAB_SIZE
        assert np.all(np.isfinite(arrs["logits"]))
        for v in range(48):
            assert f"visit_{v:02d}_hidden" in arrs
            assert f"visit_{v:02d}_router_idx" in arrs
            assert f"visit_{v:02d}_router_w" in arrs
            assert arrs[f"visit_{v:02d}_hidden"].shape[-1] == 2304
            assert arrs[f"visit_{v:02d}_router_idx"].shape[-1] == 8
            assert np.all(np.isfinite(arrs[f"visit_{v:02d}_hidden"]))
        for tid in (5, 23, 41, 48):
            assert f"dspark_tap_{tid:02d}" in arrs

        txt = fmeta["greedy_text"]
        if key.startswith("code_fibonacci_"):
            assert "def " in txt and "fib" in txt, f"Incoherent fib output: {txt!r}"
        elif key.startswith("short_math_"):
            assert "391" in txt, f"Incorrect 17*23 math output: {txt!r}"
        elif key.startswith("json_structured_"):
            # Completion after '{"name": "Alice",' should yield valid JSON object!
            clean_tail = txt.split("<|end_message|>")[0]
            full_json = '{"name": "Alice",' + clean_tail
            obj = json.loads(full_json)
            assert obj.get("name") == "Alice" and obj.get("age") == 30 and obj.get("city") == "Paris", obj
            min_acc = 7 if key.endswith("w4a16_w8a16") else 4
            assert fmeta["dspark"]["markov_prefix_accepted"] >= min_acc, fmeta["dspark"]

    print("[PASS] test_golden_fixtures_and_schema")


def test_tier1_to_tier4_harness() -> None:
    ref_npz = GOLDEN_DIR / "code_fibonacci_w4a4_w8a8.npz"
    alt_npz = GOLDEN_DIR / "code_fibonacci_w4a16_w8a16.npz"
    ref_arrs = load_tensor_archive(ref_npz)
    alt_arrs = load_tensor_archive(alt_npz)

    # Tier 1: exact self-parity
    t1_self = verify_tier1(ref_arrs, ref_arrs, profile="exact")
    assert t1_self.passed and abs(t1_self.min_cos_all - 1.0) < 1e-12 and abs(t1_self.logits_kl) < 1e-12

    # Tier 1: .safetensors loading round-trip (matches octoling_bench --mode golden-dump format)
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "cand.safetensors"
        st_dict = {}
        for v in range(48):
            st_dict[f"visit_{v:02d}_hidden"] = torch.from_numpy(ref_arrs[f"visit_{v:02d}_hidden"]).bfloat16().contiguous()
            st_dict[f"visit_{v:02d}_router_idx"] = torch.from_numpy(ref_arrs[f"visit_{v:02d}_router_idx"]).contiguous()
        st_dict["logits"] = torch.from_numpy(ref_arrs["logits"]).contiguous()
        save_file(st_dict, str(st_path))
        st_loaded = load_tensor_archive(st_path)
        t1_st = verify_tier1(ref_arrs, st_loaded, profile="exact")
        assert t1_st.passed, f"Safetensors Tier 1 failed: {t1_st.failures}"

    # Tier 1: padding-mask guard must catch unmasked >= 200,058 logits!
    bad_cand = dict(ref_arrs)
    padded_logits = np.zeros((ref_arrs["logits"].shape[0], 201024), dtype=np.float32)
    padded_logits[:, :UNPADDED_VOCAB_SIZE] = ref_arrs["logits"]
    bad_cand["logits"] = padded_logits  # padding rows are 0.0 instead of -inf!
    t1_bad = verify_tier1(ref_arrs, bad_cand, profile="exact")
    assert not t1_bad.passed and not t1_bad.vocab_pad_safe

    # Masking >= 200,058 to -inf passes!
    good_padded = padded_logits.copy()
    good_padded[:, UNPADDED_VOCAB_SIZE:] = -np.inf
    good_cand = dict(ref_arrs)
    good_cand["logits"] = good_padded
    t1_good_pad = verify_tier1(ref_arrs, good_cand, profile="exact")
    assert t1_good_pad.passed and t1_good_pad.vocab_pad_safe

    # Tier 1 CLI smoke test
    cli_res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "verify_harness.py"),
            "tier1",
            "--ref",
            str(ref_npz),
            "--cand",
            str(ref_npz),
            "--profile",
            "exact",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_res.returncode == 0, cli_res.stderr

    # Tier 2: loop-collapse (positive & negative), hidden collapse, JSON NaN / empty-mask guard
    assert detect_token_loop_collapse(ref_arrs["greedy_tokens"]) is None
    assert detect_token_loop_collapse([10, 20, 30, 40] * 5) is not None
    # Pass 1/2/3 end hidden states V17, V29, V41 must NOT collapse
    assert not detect_hidden_loop_collapse([ref_arrs["visit_17_hidden"], ref_arrs["visit_29_hidden"], ref_arrs["visit_41_hidden"]])
    assert detect_hidden_loop_collapse([ref_arrs["visit_17_hidden"], ref_arrs["visit_17_hidden"]])

    ok_json = verify_json_output_safety('{"a": 1}', [np.array([0.0, 1.0, -np.inf], dtype=np.float32)])
    assert ok_json["passed"]
    empty_mask_json = verify_json_output_safety('{"a": 1}', [np.array([-np.inf, -np.inf], dtype=np.float32)])
    assert not empty_mask_json["passed"] and empty_mask_json["nan_or_empty_mask_steps"] == [0]
    nan_json = verify_json_output_safety('{"a": 1}', [np.array([0.0, np.nan], dtype=np.float32)])
    assert not nan_json["passed"]

    t2 = verify_tier2(
        ref_arrs["logits"][-1:],
        ref_arrs["logits"][-1:],
        ref_arrs["greedy_tokens"],
        ref_arrs["greedy_tokens"],
        profile="exact",
        dspark_tokens=ref_arrs["greedy_tokens"],
        json_outputs=[('{"name": "Alice", "age": 30, "city": "Paris"}', [ref_arrs["logits"][-1]])],
    )
    assert t2["passed"]

    # Tier 3: MRCR generator & chunk-variance scorer
    mrcr = generate_mrcr_prompt(target_tokens=1024, seed=7, query_needle_idx=3)
    assert mrcr.expected_value in mrcr.prompt_text
    assert len(mrcr.needles) == 7
    s_ok = score_mrcr_results({256: [(mrcr.expected_value, mrcr.expected_value)], 512: [(mrcr.expected_value, mrcr.expected_value)], 1024: [(mrcr.expected_value, mrcr.expected_value)]})
    assert s_ok["passed"] and s_ok["chunk_size_spread"] == 0.0
    s_bad = score_mrcr_results({256: [("A", "A"), ("B", "B")], 512: [("A", "A"), ("B", "WRONG")]})
    assert not s_bad["passed"]

    # Tier 4: Roofline telemetry check
    rf_ok = evaluate_m5max_roofline(
        decode_bytes_per_tok=5.4972e9,
        decode_ms_per_tok=10.5,
        prefill_flops=50e12,
        prefill_ms=1000.0,
        peak_tok_s=95.2,
        sustained_10m_tok_s=90.5,
        form_factor="mbp16",
    )
    assert rf_ok["thermal_passed"] is True and rf_ok["pct_of_614_gbs"] > 80.0
    rf_bad = evaluate_m5max_roofline(
        decode_bytes_per_tok=5.4972e9,
        decode_ms_per_tok=10.5,
        peak_tok_s=95.2,
        sustained_10m_tok_s=75.0,
        form_factor="mbp16",
    )
    assert rf_bad["thermal_passed"] is False

    # Log W4A4 vs W4A16 summary (note: non-identical activations by design)
    t1_cross = verify_tier1(ref_arrs, alt_arrs, profile="turbo-safe")
    print(
        f"[PASS] test_tier1_to_tier4_harness (W4A4 vs W4A16 code_fibonacci: "
        f"P32-P47 min_cos={t1_cross.min_cos_p32_p47:.6f}, router_top8={t1_cross.mean_router_top8_overlap:.4f}, "
        f"KL={t1_cross.logits_kl:.4e})"
    )


def test_live_zero_ulp_deterministic_replay() -> None:
    torch.set_num_threads(12)
    model = Inkling2MiniRef(MODEL_DIR, quant_mode="w4a4_w8a8")
    # 4-token deterministic forward pass run twice independently
    ids = torch.tensor([[200002, 200004, 17, 23]], dtype=torch.long)
    out1 = model.forward(ids, cache=None, capture_visits=True)
    out2 = model.forward(ids, cache=None, capture_visits=True)

    a1 = {"logits": out1.logits[0].float().numpy(), "last_hidden_state": out1.last_hidden_state[0].float().numpy()}
    a2 = {"logits": out2.logits[0].float().numpy(), "last_hidden_state": out2.last_hidden_state[0].float().numpy()}
    for v in range(48):
        a1[f"visit_{v:02d}_hidden"] = out1.visits[v].post_hidden[0].float().numpy()
        a2[f"visit_{v:02d}_hidden"] = out2.visits[v].post_hidden[0].float().numpy()
        a1[f"visit_{v:02d}_router_idx"] = out1.visits[v].router_topk_idx[0].numpy()
        a2[f"visit_{v:02d}_router_idx"] = out2.visits[v].router_topk_idx[0].numpy()

    rep = verify_tier4_replay([a1, a2])
    assert rep["passed"] and rep["max_ulp_overall"] == 0, f"Non-deterministic replay: {rep}"
    print(f"[PASS] test_live_zero_ulp_deterministic_replay (checked {rep['checked_keys']} tensors, max_ulp=0)")


def main() -> int:
    test_quantization_and_math_primitives()
    test_golden_fixtures_and_schema()
    test_tier1_to_tier4_harness()
    test_live_zero_ulp_deterministic_replay()
    print("\nALL REFERENCE ORACLE & TIER 1-4 HARNESS TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
