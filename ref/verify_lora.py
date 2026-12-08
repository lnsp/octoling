#!/usr/bin/env python3
"""
PyTorch Reference Oracle & GPU Verification Harness for Runtime GGUF LoRA on Inkling 2 Mini.

Supports:
  1. Pure Python + NumPy + PyTorch GGUF v2/v3 LoRA parser (F32 / F16 / BF16):
       - token_embd.weight.lora_{a,b}           (applied in FP32 BEFORE embed_norm)
       - blk.{0..23}.attn_output.weight.lora_{a,b}  (added to wo_ud output across all 48 visits)
       - blk.{0..23}.ffn_down_exps.weight.lora_{a,b} (added to routed expert w2 output across all 48 visits)
       - adapter.lora_alpha (defaults to float(rank) if absent) & user --scale / --lora-scale
  2. --generate-ref: runs Inkling2MiniLoraRef on short_math (M=29, exact same tokens as
     octoling_bench --mode golden-dump), saves all 48 visit hidden states, router Top-8,
     DSpark taps, and logits to .npz, and reports baseline-vs-LoRA shift metrics.
  3. --compare: compares GPU golden_dump.safetensors against the PyTorch LoRA reference .npz
     using ref/verify_harness.py Tier 1 metrics + last-token KL/argmax + optional delta-shift
     alignment cos(gpu_lora - gpu_base, ref_lora - ref_base).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inkling_ref import (
    Inkling2Cache,
    Inkling2MiniRef,
    dynamic_sconv,
    fake_quantize_act_mxfp8,
    fake_quantize_act_nvfp4_fouroversix_mae,
    l2_clip,
    log_scale_fn,
    rms_norm,
    scaled_l2_clip,
    softcap,
    static_sconv,
    unweighted_rms_norm,
)
from verify_harness import (
    UNPADDED_VOCAB_SIZE,
    cosine_similarity,
    kl_divergence_logits,
    load_tensor_archive,
    max_abs_error,
    rel_l2_error,
    router_top8_overlap,
    verify_tier1,
)

# Model dimensions (Inkling 2 Mini ground truth)
D_MODEL = 2304
Q_DIM = 3072
D_FF = 1152
N_EXPERTS = 128
N_LAYERS = 24
PADDED_VOCAB_MIN = 200058
MAX_LORA_RANK = 64

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor dtypes supported for LoRA weights
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

_LAYER_WO_RE = re.compile(r"^blk\.(\d+)\.attn_output\.weight\.lora_(a|b)$")
_LAYER_MOE_DOWN_RE = re.compile(r"^blk\.(\d+)\.ffn_down_exps\.weight\.lora_(a|b)$")


# ---------------------------------------------------------------------------
# Pure Python + NumPy GGUF v2/v3 LoRA Reader
# ---------------------------------------------------------------------------

def _align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    return ((offset + alignment - 1) // alignment) * alignment


def _read_gguf_string(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_gguf_value(f, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", f.read(1))[0])
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        etype, count = struct.unpack("<IQ", f.read(12))
        return [_read_gguf_value(f, etype) for _ in range(count)]
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _decode_ggml_tensor_fp32(raw: bytes, shape: Tuple[int, ...], ggml_type: int) -> np.ndarray:
    numel = int(np.prod(shape, dtype=np.int64))
    if ggml_type == GGML_TYPE_F32:
        arr = np.frombuffer(raw, dtype="<f4", count=numel).copy()
    elif ggml_type == GGML_TYPE_F16:
        arr = np.frombuffer(raw, dtype="<f2", count=numel).astype(np.float32)
    elif ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype="<u2", count=numel)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).copy()
    else:
        raise ValueError(f"Unsupported GGML tensor dtype {ggml_type} (expected F32=0, F16=1, BF16=30)")
    return arr.reshape(shape)


def _ggml_elem_bytes(ggml_type: int) -> int:
    if ggml_type == GGML_TYPE_F32:
        return 4
    if ggml_type in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return 2
    raise ValueError(f"Unsupported GGML tensor dtype: {ggml_type}")


@dataclass
class LoraLayerWeights:
    wo_a: Optional[torch.Tensor] = None        # [rank, 3072] FP32
    wo_b: Optional[torch.Tensor] = None        # [2304, rank] FP32
    wo_rank: int = 0
    wo_scale: float = 0.0
    moe_down_a: Optional[torch.Tensor] = None  # [128, rank, 1152] FP32
    moe_down_b: Optional[torch.Tensor] = None  # [128, 2304, rank] FP32
    moe_down_rank: int = 0
    moe_down_scale: float = 0.0


class GgufLoraAdapter:
    """Parsed GGUF v2/v3 LoRA adapter normalized to Inkling 2 Mini C/PyTorch layouts in FP32."""

    def __init__(
        self,
        path: str | Path,
        user_scale: float = 1.0,
        device: str | torch.device = "cpu",
    ):
        self.path = Path(path)
        self.user_scale = float(user_scale)
        self.device = torch.device(device)
        self.version: int = 0
        self.kv: Dict[str, Any] = {}
        self.lora_alpha: Optional[float] = None
        self.num_tensors: int = 0

        self.emb_a: Optional[torch.Tensor] = None  # [vocab, rank] FP32
        self.emb_b: Optional[torch.Tensor] = None  # [2304, rank] FP32
        self.emb_rank: int = 0
        self.emb_scale: float = 0.0
        self.layers: List[LoraLayerWeights] = [LoraLayerWeights() for _ in range(N_LAYERS)]
        self.unknown_tensors: List[str] = []

        self._load()

    def _eff_scale(self, rank: int) -> float:
        alpha = self.lora_alpha if self.lora_alpha is not None else float(rank)
        return self.user_scale * (alpha / float(rank))

    def _load(self) -> None:
        raw_tensors: Dict[str, np.ndarray] = {}
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file ({self.path}): magic={magic!r}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {version} (expected 2 or 3)")
            self.version = int(version)
            self.num_tensors = int(n_tensors)

            for _ in range(n_kv):
                key = _read_gguf_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                self.kv[key] = _read_gguf_value(f, vtype)

            if "adapter.lora_alpha" in self.kv:
                self.lora_alpha = float(self.kv["adapter.lora_alpha"])
            alignment = int(self.kv.get("general.alignment", 32))

            tensor_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
            for _ in range(n_tensors):
                name = _read_gguf_string(f)
                nd = struct.unpack("<I", f.read(4))[0]
                ggml_dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                ttype, rel_off = struct.unpack("<IQ", f.read(12))
                c_shape = tuple(int(d) for d in reversed(ggml_dims))
                tensor_infos.append((name, c_shape, int(ttype), int(rel_off)))

            data_offset = _align_up(f.tell(), alignment)

            for name, c_shape, ttype, rel_off in tensor_infos:
                numel = int(np.prod(c_shape, dtype=np.int64))
                nbytes = numel * _ggml_elem_bytes(ttype)
                f.seek(data_offset + rel_off)
                raw = f.read(nbytes)
                if len(raw) != nbytes:
                    raise EOFError(f"Truncated tensor {name} in {self.path}: got {len(raw)}/{nbytes} bytes")
                arr = _decode_ggml_tensor_fp32(raw, c_shape, ttype)
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"Non-finite value (NaN/Inf) found in LoRA tensor {name}")
                raw_tensors[name] = arr

        # 1. token_embd.weight.lora_{a,b}
        consumed = set()
        if "token_embd.weight.lora_a" in raw_tensors or "token_embd.weight.lora_b" in raw_tensors:
            if "token_embd.weight.lora_a" not in raw_tensors or "token_embd.weight.lora_b" not in raw_tensors:
                raise ValueError("Incomplete token_embd LoRA pair (missing lora_a or lora_b)")
            consumed.update(("token_embd.weight.lora_a", "token_embd.weight.lora_b"))
            a = raw_tensors["token_embd.weight.lora_a"]
            b = raw_tensors["token_embd.weight.lora_b"]
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Expected 2D token_embd LoRA tensors, got {a.shape} and {b.shape}")
            # Normalize to A: [vocab, rank], B: [D_MODEL, rank]
            if a.shape[0] >= PADDED_VOCAB_MIN and a.shape[1] <= MAX_LORA_RANK:
                pass
            elif a.shape[1] >= PADDED_VOCAB_MIN and a.shape[0] <= MAX_LORA_RANK:
                a = np.ascontiguousarray(a.T)
            else:
                raise ValueError(f"Unexpected token_embd.lora_a shape {a.shape}")
            rank = int(a.shape[1])
            if b.shape == (D_MODEL, rank):
                pass
            elif b.shape == (rank, D_MODEL):
                b = np.ascontiguousarray(b.T)
            else:
                raise ValueError(f"Unexpected token_embd.lora_b shape {b.shape} for rank={rank}")
            if not (1 <= rank <= MAX_LORA_RANK):
                raise ValueError(f"token_embd LoRA rank {rank} out of [1..{MAX_LORA_RANK}]")
            self.emb_a = torch.from_numpy(a).to(device=self.device, dtype=torch.float32)
            self.emb_b = torch.from_numpy(b).to(device=self.device, dtype=torch.float32)
            self.emb_rank = rank
            self.emb_scale = self._eff_scale(rank)

        # 2. Per-layer attn_output and ffn_down_exps
        wo_pairs: Dict[int, Dict[str, np.ndarray]] = {}
        moe_pairs: Dict[int, Dict[str, np.ndarray]] = {}
        for name, arr in raw_tensors.items():
            if name in consumed:
                continue
            m_wo = _LAYER_WO_RE.match(name)
            if m_wo:
                lid, ab = int(m_wo.group(1)), m_wo.group(2)
                if not (0 <= lid < N_LAYERS):
                    raise ValueError(f"Layer index out of range in {name}")
                wo_pairs.setdefault(lid, {})[ab] = arr
                consumed.add(name)
                continue
            m_moe = _LAYER_MOE_DOWN_RE.match(name)
            if m_moe:
                lid, ab = int(m_moe.group(1)), m_moe.group(2)
                if not (0 <= lid < N_LAYERS):
                    raise ValueError(f"Layer index out of range in {name}")
                moe_pairs.setdefault(lid, {})[ab] = arr
                consumed.add(name)
                continue
            self.unknown_tensors.append(name)

        for lid, pair in sorted(wo_pairs.items()):
            if "a" not in pair or "b" not in pair:
                raise ValueError(f"Incomplete attn_output LoRA pair at layer {lid}")
            a, b = pair["a"], pair["b"]
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Expected 2D attn_output LoRA at layer {lid}, got {a.shape}, {b.shape}")
            # Normalize to A: [rank, Q_DIM=3072], B: [D_MODEL=2304, rank]
            if a.shape[1] == Q_DIM and a.shape[0] <= MAX_LORA_RANK:
                pass
            elif a.shape[0] == Q_DIM and a.shape[1] <= MAX_LORA_RANK:
                a = np.ascontiguousarray(a.T)
            else:
                raise ValueError(f"Unexpected blk.{lid}.attn_output.lora_a shape {a.shape}")
            rank = int(a.shape[0])
            if b.shape == (D_MODEL, rank):
                pass
            elif b.shape == (rank, D_MODEL):
                b = np.ascontiguousarray(b.T)
            else:
                raise ValueError(f"Unexpected blk.{lid}.attn_output.lora_b shape {b.shape} for rank={rank}")
            if not (1 <= rank <= MAX_LORA_RANK):
                raise ValueError(f"blk.{lid}.attn_output LoRA rank {rank} out of [1..{MAX_LORA_RANK}]")
            lw = self.layers[lid]
            lw.wo_a = torch.from_numpy(a).to(device=self.device, dtype=torch.float32)
            lw.wo_b = torch.from_numpy(b).to(device=self.device, dtype=torch.float32)
            lw.wo_rank = rank
            lw.wo_scale = self._eff_scale(rank)

        for lid, pair in sorted(moe_pairs.items()):
            if "a" not in pair or "b" not in pair:
                raise ValueError(f"Incomplete ffn_down_exps LoRA pair at layer {lid}")
            a, b = pair["a"], pair["b"]
            if a.ndim != 3 or b.ndim != 3 or a.shape[0] != N_EXPERTS or b.shape[0] != N_EXPERTS:
                raise ValueError(f"Unexpected ffn_down_exps LoRA shapes at layer {lid}: {a.shape}, {b.shape}")
            # Normalize to A: [128, rank, D_FF=1152], B: [128, D_MODEL=2304, rank]
            if a.shape[2] == D_FF and a.shape[1] <= MAX_LORA_RANK:
                pass
            elif a.shape[1] == D_FF and a.shape[2] <= MAX_LORA_RANK:
                a = np.ascontiguousarray(np.swapaxes(a, 1, 2))
            else:
                raise ValueError(f"Unexpected blk.{lid}.ffn_down_exps.lora_a shape {a.shape}")
            rank = int(a.shape[1])
            if b.shape == (N_EXPERTS, D_MODEL, rank):
                pass
            elif b.shape == (N_EXPERTS, rank, D_MODEL):
                b = np.ascontiguousarray(np.swapaxes(b, 1, 2))
            else:
                raise ValueError(f"Unexpected blk.{lid}.ffn_down_exps.lora_b shape {b.shape} for rank={rank}")
            if not (1 <= rank <= MAX_LORA_RANK):
                raise ValueError(f"blk.{lid}.ffn_down_exps LoRA rank {rank} out of [1..{MAX_LORA_RANK}]")
            lw = self.layers[lid]
            lw.moe_down_a = torch.from_numpy(a).to(device=self.device, dtype=torch.float32)
            lw.moe_down_b = torch.from_numpy(b).to(device=self.device, dtype=torch.float32)
            lw.moe_down_rank = rank
            lw.moe_down_scale = self._eff_scale(rank)

    def has_embed(self) -> bool:
        return self.emb_rank > 0 and self.emb_a is not None and self.emb_b is not None

    def has_wo(self, layer_idx: int) -> bool:
        return self.layers[layer_idx].wo_rank > 0

    def has_moe_down(self, layer_idx: int) -> bool:
        return self.layers[layer_idx].moe_down_rank > 0

    def summary(self) -> str:
        n_wo = sum(1 for l in self.layers if l.wo_rank > 0)
        n_moe = sum(1 for l in self.layers if l.moe_down_rank > 0)
        sites = (1 if self.has_embed() else 0) + n_wo + n_moe
        ranks = sorted(
            {r for r in ([self.emb_rank] + [l.wo_rank for l in self.layers] + [l.moe_down_rank for l in self.layers]) if r > 0}
        )
        alpha_str = f"{self.lora_alpha:g}" if self.lora_alpha is not None else "default(=rank)"
        return (
            f"GGUF v{self.version} | tensors={self.num_tensors} | sites={sites} "
            f"(embed={int(self.has_embed())}, wo={n_wo}, moe_down={n_moe}) | "
            f"ranks={ranks} | alpha={alpha_str} | user_scale={self.user_scale:g}"
            + (f" | unknown={len(self.unknown_tensors)}" if self.unknown_tensors else "")
        )


# ---------------------------------------------------------------------------
# Inkling 2 Mini Reference Oracle with Exact FP32 LoRA Deltas
# ---------------------------------------------------------------------------

class Inkling2MiniLoraRef(Inkling2MiniRef):
    """Exact Inkling2MiniRef subclass applying FP32 LoRA deltas at embed, wo_ud, and MoE w2."""

    def __init__(
        self,
        model_dir: str | Path = REPO_ROOT / "model",
        lora: Optional[GgufLoraAdapter] = None,
        quant_mode: str = "w4a16_w8a16",
        device: str = "cpu",
        preload_dense: bool = True,
    ):
        super().__init__(
            model_dir=model_dir,
            quant_mode=quant_mode,
            device=device,
            preload_dense=preload_dense,
        )
        self.lora = lora

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb_w = self._get("model.llm.embed.weight")
        norm_w = self._get("model.llm.embed_norm.weight")
        x_fp32 = F.embedding(input_ids, emb_w).float()
        if self.lora is not None and self.lora.has_embed() and self.lora.emb_scale != 0.0:
            # A_emb: [vocab, rank], B_emb: [d_model, rank]
            # delta[b, t, d] = emb_scale * sum_r A_emb[tok, r] * B_emb[d, r]
            a_sel = F.embedding(input_ids, self.lora.emb_a)  # [B, T, r] FP32
            delta = torch.matmul(a_sel, self.lora.emb_b.t()) * self.lora.emb_scale
            x_fp32 = x_fp32 + delta
        return rms_norm(x_fp32, norm_w, eps=self.rms_eps).to(emb_w.dtype)

    def _run_attention(
        self,
        layer_idx: int,
        visit_idx: int,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        position_ids: torch.Tensor,
        cache: Optional[Inkling2Cache],
    ) -> torch.Tensor:
        is_local = layer_idx in self.local_layers
        is_global = not is_local
        bsz, q_len, _ = q_in.shape
        pfx = f"model.llm.layers.{layer_idx}.attn"

        # 1. Q projection + Scaled L2-Clip (+ LogScale on global layers)
        q = F.linear(q_in, self._get(f"{pfx}.wq_du.weight")).view(bsz, q_len, self.num_q_heads, self.head_dim)
        q = scaled_l2_clip(q, self._get(f"{pfx}.q_l2_clip.scale"), self.qk_clip)
        if is_global:
            q = log_scale_fn(q, position_ids, self.log_alpha, self.log_n_floor)
        q = q.transpose(1, 2)  # [B, 24, q_len, 128]

        # 2. K projection + SConv + L2-Clip
        k_lin = F.linear(k_in, self._get(f"{pfx}.wk_dv.weight"))
        if is_global:
            k_conv = dynamic_sconv(
                k_lin,
                k_in,
                self._get(f"{pfx}.k_sconv.static_w"),
                self._get(f"{pfx}.k_sconv.weight_proj"),
                self.num_kv_heads,
                cache,
                visit_idx,
                conv_idx=0,
            )
        else:
            k_conv = static_sconv(k_lin, self._get(f"{pfx}.k_sconv.weight"), cache, visit_idx, conv_idx=0)
        k = l2_clip(k_conv.view(bsz, q_len, self.num_kv_heads, self.head_dim), self.qk_clip).transpose(1, 2)

        # 3. V projection + SConv + Gamma-free ValueNorm (Unweighted RMSNorm)
        v_lin = F.linear(v_in, self._get(f"{pfx}.wv_dv.weight"))
        if is_global:
            v_conv = dynamic_sconv(
                v_lin,
                v_in,
                self._get(f"{pfx}.v_sconv.static_w"),
                self._get(f"{pfx}.v_sconv.weight_proj"),
                self.num_kv_heads,
                cache,
                visit_idx,
                conv_idx=1,
            )
        else:
            v_conv = static_sconv(v_lin, self._get(f"{pfx}.v_sconv.weight"), cache, visit_idx, conv_idx=1)
        v = unweighted_rms_norm(v_conv.view(bsz, q_len, self.num_kv_heads, self.head_dim), eps=self.rms_eps).transpose(1, 2)

        # 4. KV Cache update
        if cache is not None:
            k_all, v_all, kv_offset = cache.update_kv(visit_idx, k, v, is_sliding=is_local)
            q_offset = cache.seen_tokens
        else:
            k_all, v_all, kv_offset, q_offset = k, v, 0, 0
        kv_len = k_all.shape[2]

        # 5. Relative position bias
        r = F.linear(q_in, self._get(f"{pfx}.wr_du.weight")).view(bsz, q_len, self.num_q_heads, self.d_rel)
        r = scaled_l2_clip(r, self._get(f"{pfx}.rel_l2_clip.scale"), self.rel_clip)
        if is_global:
            r = log_scale_fn(r, position_ids, self.log_alpha, self.log_n_floor)
        rel_logits = torch.matmul(r, self._get(f"{pfx}.rel_logits_proj.proj")).transpose(1, 2)

        q_pos = torch.arange(q_len, device=q_in.device) + q_offset
        kv_pos = torch.arange(kv_len, device=q_in.device) + kv_offset
        rel_dist = q_pos[:, None] - kv_pos[None, :]
        gather_idx = rel_dist.clamp(0, self.rel_extent - 1).expand(bsz, self.num_q_heads, q_len, kv_len)
        pos_bias = rel_logits.gather(-1, gather_idx)
        pos_bias = pos_bias.masked_fill((rel_dist < 0) | (rel_dist >= self.rel_extent), 0.0)

        # 6. Causal (+ Sliding Window) attention mask
        invalid = rel_dist < 0
        if is_local:
            invalid = invalid | (rel_dist >= self.sliding_window)
        attn_mask = torch.zeros(1, 1, q_len, kv_len, dtype=q.dtype, device=q.device)
        attn_mask = attn_mask.masked_fill(invalid[None, None, :, :], float("-inf"))

        # 7. Token-dependent attention sink
        sinks = F.linear(q_in, self._get(f"{pfx}.attn_sink_proj.weight")).transpose(1, 2).unsqueeze(-1)

        # 8. GQA attention with sink
        k_rep = k_all[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.gqa_groups, kv_len, self.head_dim).reshape(
            bsz, self.num_q_heads, kv_len, self.head_dim
        )
        v_rep = v_all[:, :, None, :, :].expand(bsz, self.num_kv_heads, self.gqa_groups, kv_len, self.head_dim).reshape(
            bsz, self.num_q_heads, kv_len, self.head_dim
        )
        scores = torch.matmul(q, k_rep.transpose(2, 3)) * (self.head_dim ** -0.5)
        scores = scores + pos_bias + attn_mask
        combined = torch.cat([scores, sinks], dim=-1).float()
        probs = F.softmax(combined, dim=-1)[..., :-1].to(q.dtype)
        attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().reshape(bsz, q_len, -1)

        # 9. Output gate + W_O (+ exact FP32 LoRA delta on attn_output)
        gate = torch.sigmoid(F.linear(q_in, self._get(f"{pfx}.gate_attn.weight")).float())
        attn_out = (attn_out.float() * gate).to(attn_out.dtype)
        wo_out = F.linear(attn_out, self._get(f"{pfx}.wo_ud.weight"))
        if self.lora is not None and self.lora.has_wo(layer_idx):
            lw = self.lora.layers[layer_idx]
            if lw.wo_scale != 0.0 and lw.wo_a is not None and lw.wo_b is not None:
                z = F.linear(attn_out.float(), lw.wo_a) * lw.wo_scale  # [B, T, r]
                delta = F.linear(z, lw.wo_b)                          # [B, T, 2304]
                wo_out = (wo_out.float() + delta).to(attn_out.dtype)
        return wo_out

    def _run_moe(
        self,
        layer_idx: int,
        x: torch.Tensor,
        record_router_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len, d = x.shape
        flat = x.reshape(-1, d)  # [N, 2304] BF16
        pfx = f"model.llm.layers.{layer_idx}.mlp"

        # 1. FP32 Router
        gate_w = self._get(f"{pfx}.gate.weight").float()
        gate_b = self._get(f"{pfx}.gate.bias").float()
        logits = F.linear(flat.float(), gate_w)
        scores = torch.sigmoid(logits)
        biased = scores + gate_b
        _, sorted_idx = torch.sort(biased, dim=-1, descending=True, stable=True)
        topk_idx = sorted_idx[:, : self.top_k]
        topk_raw = scores.gather(1, topk_idx)
        topk_w = (topk_raw / (topk_raw.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale

        # 2. Activation quantization (optional)
        is_nvfp4 = layer_idx < 20
        if self.quant_mode == "w4a4_w8a8":
            if is_nvfp4:
                x_in = fake_quantize_act_nvfp4_fouroversix_mae(flat)
            else:
                x_in = fake_quantize_act_mxfp8(flat)
        else:
            x_in = flat

        # 3. Active expert dispatch + exact FP32 LoRA delta on ffn_down_exps
        lw = self.lora.layers[layer_idx] if (self.lora is not None and self.lora.has_moe_down(layer_idx)) else None
        use_moe_lora = (
            lw is not None
            and lw.moe_down_scale != 0.0
            and lw.moe_down_a is not None
            and lw.moe_down_b is not None
        )

        out_fp32 = torch.zeros_like(flat, dtype=torch.float32)
        unique_experts = torch.unique(topk_idx).tolist()
        for exp_id in unique_experts:
            w_gate, w_up, w_down = self._get_expert_weights(layer_idx, exp_id)
            tok_pos, slot_pos = torch.where(topk_idx == exp_id)
            cur = x_in[tok_pos]
            g = F.linear(cur, w_gate).float()
            u = F.linear(cur, w_up).float()
            act = (softcap(g, self.gate_softcap) * torch.sigmoid(g) * softcap(u, self.up_softcap)).to(flat.dtype)
            if self.quant_mode == "w4a4_w8a8":
                if is_nvfp4:
                    act = fake_quantize_act_nvfp4_fouroversix_mae(act)
                else:
                    act = fake_quantize_act_mxfp8(act)
            exp_out = F.linear(act, w_down).float()
            if use_moe_lora:
                # lw.moe_down_a[exp_id]: [rank, 1152], lw.moe_down_b[exp_id]: [2304, rank]
                z = F.linear(act.float(), lw.moe_down_a[exp_id]) * lw.moe_down_scale
                exp_out = exp_out + F.linear(z, lw.moe_down_b[exp_id])
            weighted = exp_out * topk_w[tok_pos, slot_pos, None]
            out_fp32.index_add_(0, tok_pos, weighted)

        out = out_fp32.to(x.dtype).reshape(bsz, seq_len, d)
        return (
            out,
            topk_idx.reshape(bsz, seq_len, self.top_k),
            topk_w.reshape(bsz, seq_len, self.top_k),
            logits.reshape(bsz, seq_len, self.n_experts) if record_router_logits else None,
        )


# ---------------------------------------------------------------------------
# Subcommand 1: --generate-ref
# ---------------------------------------------------------------------------

def _try_decode_tokens(model_dir: Path, token_ids: Sequence[int]) -> Optional[str]:
    tok_json = model_dir / "tokenizer.json"
    if not tok_json.exists():
        return None
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(tok_json))
        return tok.decode(list(token_ids), skip_special_tokens=False)
    except Exception:
        return None


def cmd_generate_ref(args: argparse.Namespace) -> int:
    lora_path = Path(args.lora)
    model_dir = Path(args.model_dir)
    base_ref_path = Path(args.base_ref)
    out_path = Path(args.out)

    print(f"[verify_lora] Loading GGUF LoRA: {lora_path} (scale={args.scale:g})")
    lora = GgufLoraAdapter(lora_path, user_scale=args.scale, device="cpu")
    print(f"[verify_lora] {lora.summary()}")

    base_tensors: Optional[Dict[str, np.ndarray]] = None
    if base_ref_path.exists():
        base_tensors = load_tensor_archive(base_ref_path)

    if args.prompt_ids:
        prompt_ids = [int(x.strip()) for x in args.prompt_ids.split(",") if x.strip()]
    elif base_tensors is not None and "prompt_ids" in base_tensors:
        prompt_ids = [int(x) for x in base_tensors["prompt_ids"].tolist()]
    else:
        raise ValueError("Provide --prompt-ids or an existing --base-ref containing prompt_ids")

    print(f"[verify_lora] Loading Inkling2MiniLoraRef from {model_dir} (quant_mode={args.quant_mode})...")
    t0 = time.time()
    model = Inkling2MiniLoraRef(model_dir=model_dir, lora=lora, quant_mode=args.quant_mode, device="cpu")
    ids = torch.tensor([prompt_ids], dtype=torch.long)
    print(f"[verify_lora] Running 48-visit forward pass on M={len(prompt_ids)} tokens...")
    out = model.forward(ids, cache=None, capture_visits=True)
    dt = time.time() - t0
    print(f"[verify_lora] Forward complete in {dt:.2f}s")

    arrays: Dict[str, np.ndarray] = {
        "prompt_ids": np.asarray(prompt_ids, dtype=np.int64),
        "last_hidden_state": out.last_hidden_state[0].float().cpu().numpy(),
        "logits": out.logits[0].float().cpu().numpy(),
        "lora_scale": np.asarray([args.scale], dtype=np.float32),
        "lora_alpha": np.asarray(
            [lora.lora_alpha if lora.lora_alpha is not None else -1.0], dtype=np.float32
        ),
    }

    has_nan = not np.all(np.isfinite(arrays["logits"])) or not np.all(np.isfinite(arrays["last_hidden_state"]))
    for tr in out.visits:
        v = tr.visit_idx
        h = tr.post_hidden[0].float().cpu().numpy()
        if not np.all(np.isfinite(h)):
            has_nan = True
        arrays[f"visit_{v:02d}_hidden"] = h
        arrays[f"visit_{v:02d}_router_idx"] = tr.router_topk_idx[0].cpu().numpy().astype(np.int64)
        arrays[f"visit_{v:02d}_router_w"] = tr.router_topk_w[0].float().cpu().numpy()

    for tid, tap_t in sorted(out.dspark_taps.items()):
        arrays[f"dspark_tap_{tid:02d}"] = tap_t[0].float().cpu().numpy()

    argmax_tokens = np.argmax(arrays["logits"][:, :UNPADDED_VOCAB_SIZE], axis=-1).astype(np.int64)
    arrays["argmax_tokens"] = argmax_tokens

    if has_nan:
        print("[verify_lora] ERROR: NaN or Inf detected in LoRA reference outputs!", file=sys.stderr)
        return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[verify_lora] Saved LoRA reference ({len(arrays)} tensors, {out_path.stat().st_size / 1e6:.2f} MB) -> {out_path}")

    last_lora_argmax = int(argmax_tokens[-1])
    last_lora_tok = _try_decode_tokens(model_dir, [last_lora_argmax])
    print(
        f"[verify_lora] Last-token argmax (LoRA scale={args.scale:g}): "
        f"id={last_lora_argmax}" + (f" ({last_lora_tok!r})" if last_lora_tok is not None else "")
    )

    if base_tensors is not None and "logits" in base_tensors and len(prompt_ids) == base_tensors["logits"].shape[0]:
        print(f"\n[verify_lora] Baseline vs LoRA Shift Diagnostics (vs {base_ref_path.name}):")
        v_cos: List[float] = []
        v_rel: List[float] = []
        r_ovs: List[float] = []
        for v in range(48):
            hk = f"visit_{v:02d}_hidden"
            if hk in base_tensors and hk in arrays:
                v_cos.append(cosine_similarity(base_tensors[hk], arrays[hk]))
                v_rel.append(rel_l2_error(base_tensors[hk], arrays[hk]))
            rk = f"visit_{v:02d}_router_idx"
            if rk in base_tensors and rk in arrays:
                ov, _ = router_top8_overlap(base_tensors[rk], arrays[rk])
                r_ovs.append(ov)
        b_logits = base_tensors["logits"][:, :UNPADDED_VOCAB_SIZE]
        l_logits = arrays["logits"][:, :UNPADDED_VOCAB_SIZE]
        l_cos = cosine_similarity(b_logits, l_logits)
        l_kl = kl_divergence_logits(b_logits, l_logits)
        l_kl_last = kl_divergence_logits(b_logits[-1:], l_logits[-1:])
        l_max = max_abs_error(b_logits, l_logits)
        l_rel = rel_l2_error(b_logits, l_logits)
        b_argmax = np.argmax(b_logits, axis=-1)
        g_match = float(np.mean(b_argmax == argmax_tokens))
        last_base_argmax = int(b_argmax[-1])
        last_base_tok = _try_decode_tokens(model_dir, [last_base_argmax])

        print(f"  has_nan_or_inf         : {has_nan}")
        print(f"  visit_00_hidden shift  : cos={v_cos[0]:.6f}  rel_l2={v_rel[0]:.6f}")
        print(f"  visit_05_hidden shift  : cos={v_cos[5]:.6f}  rel_l2={v_rel[5]:.6f}")
        print(f"  visit_23_hidden shift  : cos={v_cos[23]:.6f}  rel_l2={v_rel[23]:.6f}")
        print(f"  visit_47_hidden shift  : cos={v_cos[47]:.6f}  rel_l2={v_rel[47]:.6f}")
        print(f"  min_cos_all (V0..V47)  : {min(v_cos):.6f}")
        print(f"  mean_router_top8_ov    : {float(np.mean(r_ovs)):.6f}  (min={min(r_ovs):.6f})")
        print(f"  logits_cos             : {l_cos:.6f}")
        print(f"  logits_rel_l2          : {l_rel:.6f}")
        print(f"  logits_max_abs         : {l_max:.6f}")
        print(f"  logits_kl (all / last) : {l_kl:.6e} / {l_kl_last:.6e}")
        print(f"  greedy_match_rate      : {g_match * 100.0:.2f}% ({int(np.sum(b_argmax == argmax_tokens))}/{len(b_argmax)})")
        print(
            f"  last_tok argmax        : base={last_base_argmax}"
            + (f" ({last_base_tok!r})" if last_base_tok is not None else "")
            + f" -> lora={last_lora_argmax}"
            + (f" ({last_lora_tok!r})" if last_lora_tok is not None else "")
        )

    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: --compare
# ---------------------------------------------------------------------------

def _delta_alignment(ref_lora: np.ndarray, ref_base: np.ndarray, cand_lora: np.ndarray, cand_base: np.ndarray) -> Dict[str, float]:
    d_ref = (ref_lora.astype(np.float64) - ref_base.astype(np.float64)).ravel()
    d_cand = (cand_lora.astype(np.float64) - cand_base.astype(np.float64)).ravel()
    n_ref = float(np.linalg.norm(d_ref))
    n_cand = float(np.linalg.norm(d_cand))
    cos = cosine_similarity(d_ref, d_cand)
    ratio = (n_cand / n_ref) if n_ref > 1e-12 else (1.0 if n_cand <= 1e-12 else float("inf"))
    return {"cos": cos, "l2_ratio": ratio, "ref_l2": n_ref, "cand_l2": n_cand}


def cmd_compare(args: argparse.Namespace) -> int:
    ref_path = Path(args.ref)
    cand_path = Path(args.cand)
    ref_tensors = load_tensor_archive(ref_path)
    cand_tensors = load_tensor_archive(cand_path)

    report = verify_tier1(
        ref_tensors,
        cand_tensors,
        profile=args.profile,
        cos_p32_p47_gate=args.cos_gate,
        router_overlap_gate=args.router_gate,
        kl_gate=args.kl_gate,
    )

    ref_logits = ref_tensors["logits"][:, :UNPADDED_VOCAB_SIZE]
    cand_logits = cand_tensors["logits"][:, :UNPADDED_VOCAB_SIZE]
    kl_last = kl_divergence_logits(ref_logits[-1:], cand_logits[-1:])
    ref_argmax_all = np.argmax(ref_logits, axis=-1)
    cand_argmax_all = np.argmax(cand_logits, axis=-1)
    ref_argmax_last = int(ref_argmax_all[-1])
    cand_argmax_last = int(cand_argmax_all[-1])

    # Top-5 last-token logits comparison
    ref_top5_idx = np.argsort(-ref_logits[-1])[:5]
    cand_top5_idx = np.argsort(-cand_logits[-1])[:5]

    print(f"=== LoRA Tier 1 Parity Report ({args.profile}) ===")
    print(f"  ref                    : {ref_path}")
    print(f"  cand                   : {cand_path}")
    print(f"  num_visits             : {report.num_visits}")
    print(f"  min_cos_all            : {report.min_cos_all:.7f}")
    print(f"  min_cos_p32_p47        : {report.min_cos_p32_p47:.7f}")
    print(f"  mean_cos_p32_p47       : {report.mean_cos_p32_p47:.7f}")
    print(f"  mean_router_top8_ov    : {report.mean_router_top8_overlap:.6f}  (min={report.min_router_top8_overlap:.6f})")
    print(f"  logits_cos             : {report.logits_cos:.7f}")
    print(f"  logits_kl (mean)       : {report.logits_kl:.6e}")
    print(f"  kl_last                : {kl_last:.6e}")
    print(f"  logits_max_abs         : {report.logits_max_abs:.6f}")
    print(f"  greedy_match_rate      : {report.greedy_match_rate * 100.0:.2f}% ({int(np.sum(ref_argmax_all == cand_argmax_all))}/{len(ref_argmax_all)})")
    print(f"  argmax (last tok)      : ref={ref_argmax_last}  cand={cand_argmax_last}  match={ref_argmax_last == cand_argmax_last}")
    print(f"  ref  top5 (last tok)   : {[(int(i), round(float(ref_logits[-1, i]), 4)) for i in ref_top5_idx]}")
    print(f"  cand top5 (last tok)   : {[(int(i), round(float(cand_logits[-1, i]), 4)) for i in cand_top5_idx]}")
    print(f"  has_nan_or_inf         : {report.has_nan_or_inf}")
    print(f"  vocab_pad_safe         : {report.vocab_pad_safe}")
    print(f"  PASS                   : {report.passed}")
    if report.failures:
        for fmsg in report.failures:
            print(f"  FAILURE                : {fmsg}")

    delta_summary: Dict[str, Any] = {}
    base_ref_path = Path(args.base_ref) if args.base_ref else None
    base_cand_path = Path(args.base_cand) if args.base_cand else None

    if base_ref_path is not None and base_ref_path.exists():
        base_ref = load_tensor_archive(base_ref_path)
        if base_cand_path is not None and base_cand_path.exists():
            base_cand = load_tensor_archive(base_cand_path)
            print(f"\n=== Delta-Shift Alignment: cos(gpu_lora - gpu_base, ref_lora - ref_base) ===")
            v_delta_cos: List[float] = []
            v_delta_rat: List[float] = []
            for v in range(48):
                hk = f"visit_{v:02d}_hidden"
                if hk in ref_tensors and hk in base_ref and hk in cand_tensors and hk in base_cand:
                    da = _delta_alignment(ref_tensors[hk], base_ref[hk], cand_tensors[hk], base_cand[hk])
                    v_delta_cos.append(da["cos"])
                    v_delta_rat.append(da["l2_ratio"])
                    if v in (0, 5, 11, 17, 23, 35, 41, 47):
                        print(
                            f"  {hk:16s} : delta_cos={da['cos']:.6f}  l2_ratio={da['l2_ratio']:.6f}  "
                            f"(ref_l2={da['ref_l2']:.4f}, gpu_l2={da['cand_l2']:.4f})"
                        )
            da_logits = _delta_alignment(
                ref_logits,
                base_ref["logits"][:, :UNPADDED_VOCAB_SIZE],
                cand_logits,
                base_cand["logits"][:, :UNPADDED_VOCAB_SIZE],
            )
            da_logits_last = _delta_alignment(
                ref_logits[-1:],
                base_ref["logits"][-1:, :UNPADDED_VOCAB_SIZE],
                cand_logits[-1:],
                base_cand["logits"][-1:, :UNPADDED_VOCAB_SIZE],
            )
            print(f"  visits min/mean delta_cos : {min(v_delta_cos):.6f} / {float(np.mean(v_delta_cos)):.6f}")
            print(f"  logits (all)     : delta_cos={da_logits['cos']:.6f}  l2_ratio={da_logits['l2_ratio']:.6f}")
            print(f"  logits (last)    : delta_cos={da_logits_last['cos']:.6f}  l2_ratio={da_logits_last['l2_ratio']:.6f}")
            delta_summary = {
                "visits_min_delta_cos": min(v_delta_cos),
                "visits_mean_delta_cos": float(np.mean(v_delta_cos)),
                "visit_00_delta_cos": v_delta_cos[0] if v_delta_cos else None,
                "visit_47_delta_cos": v_delta_cos[-1] if v_delta_cos else None,
                "logits_delta": da_logits,
                "logits_last_delta": da_logits_last,
            }
        else:
            # No --base-cand supplied: still verify cand matches lora_ref closer than base_ref
            base_logits = base_ref["logits"][:, :UNPADDED_VOCAB_SIZE]
            cand_vs_base_cos = cosine_similarity(base_logits, cand_logits)
            cand_vs_base_kl = kl_divergence_logits(base_logits, cand_logits)
            cand_vs_base_v47 = cosine_similarity(base_ref["visit_47_hidden"], cand_tensors["visit_47_hidden"])
            print(f"\n=== Sanity vs Unadapted Base Ref ({base_ref_path.name}) ===")
            print(f"  cand vs base_ref v47_cos   : {cand_vs_base_v47:.6f}  (vs lora_ref: {report.per_visit[-1]['cos']:.6f})")
            print(f"  cand vs base_ref logits_cos: {cand_vs_base_cos:.6f}  (vs lora_ref: {report.logits_cos:.6f})")
            print(f"  cand vs base_ref logits_kl : {cand_vs_base_kl:.6e}  (vs lora_ref: {report.logits_kl:.6e})")
            delta_summary = {
                "cand_vs_base_ref_v47_cos": cand_vs_base_v47,
                "cand_vs_base_ref_logits_cos": cand_vs_base_cos,
                "cand_vs_base_ref_logits_kl": cand_vs_base_kl,
            }

    if args.json_out:
        payload = {
            "profile": report.profile,
            "num_visits": report.num_visits,
            "min_cos_all": report.min_cos_all,
            "min_cos_p32_p47": report.min_cos_p32_p47,
            "mean_cos_p32_p47": report.mean_cos_p32_p47,
            "mean_router_top8_overlap": report.mean_router_top8_overlap,
            "min_router_top8_overlap": report.min_router_top8_overlap,
            "logits_cos": report.logits_cos,
            "logits_kl": report.logits_kl,
            "kl_last": kl_last,
            "logits_max_abs": report.logits_max_abs,
            "greedy_match_rate": report.greedy_match_rate,
            "ref_argmax_last": ref_argmax_last,
            "cand_argmax_last": cand_argmax_last,
            "has_nan_or_inf": report.has_nan_or_inf,
            "vocab_pad_safe": report.vocab_pad_safe,
            "passed": report.passed,
            "failures": report.failures,
            "delta_alignment": delta_summary,
            "per_visit": report.per_visit,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2))
        print(f"[verify_lora] Wrote JSON report -> {args.json_out}")

    return 0 if report.passed else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PyTorch Reference Oracle & GPU Parity Harness for GGUF LoRA")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate-ref", action="store_true", help="Generate PyTorch LoRA reference .npz on short_math (M=29)")
    mode.add_argument("--compare", action="store_true", help="Compare GPU golden_dump.safetensors against LoRA reference .npz")

    # --generate-ref options
    p.add_argument("--lora", type=str, default=str(REPO_ROOT / "model" / "Inkling-2-Mini-Uncensored-LoRA.gguf"))
    p.add_argument("--scale", "--lora-scale", dest="scale", type=float, default=1.0, help="User LoRA scale multiplier")
    p.add_argument("--out", type=str, default="/tmp/octoling_lora_ref.npz", help="Output .npz path for --generate-ref")
    p.add_argument("--model-dir", type=str, default=str(REPO_ROOT / "model"), help="Path to HF Inkling-2-Mini snapshot dir")
    p.add_argument("--quant-mode", type=str, default="w4a16_w8a16", choices=("w4a16_w8a16", "w4a4_w8a8"))
    p.add_argument("--prompt-ids", type=str, default="", help="Optional comma-separated token IDs (default: short_math M=29)")

    # --compare options
    p.add_argument("--ref", type=str, default="/tmp/octoling_lora_ref.npz", help="LoRA reference .npz")
    p.add_argument("--cand", type=str, default="", help="Candidate GPU golden_dump.safetensors")
    p.add_argument(
        "--base-ref",
        type=str,
        default=str(REPO_ROOT / "ref" / "golden" / "short_math_w4a16_w8a16.npz"),
        help="Base unadapted reference .npz for shift/delta alignment",
    )
    p.add_argument("--base-cand", type=str, default="", help="Optional unadapted GPU golden_dump.safetensors for delta-shift alignment")
    p.add_argument("--profile", type=str, default="exact", choices=("exact", "turbo"))
    p.add_argument("--cos-gate", type=float, default=None)
    p.add_argument("--router-gate", type=float, default=None)
    p.add_argument("--kl-gate", type=float, default=None)
    p.add_argument("--json-out", type=str, default="", help="Optional JSON report path for --compare")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.generate_ref:
        return cmd_generate_ref(args)
    if not args.cand:
        print("ERROR: --compare requires --cand <golden_dump.safetensors>", file=sys.stderr)
        return 2
    return cmd_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
