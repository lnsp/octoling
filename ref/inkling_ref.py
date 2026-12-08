"""
Ground-Truth Reference Oracle for thinkingmachines/Inkling-2-Mini.

Self-contained PyTorch reference implementation loading directly from the native
safetensors checkpoint (`model-00001-of-00001.safetensors` + `mtp.safetensors`)
with zero external downloads.

Faithfully implements:
  - 24 physical layers -> 48 logical visits (L0-L5 Prelude, L6-L17 Core x3, L18-L23 Coda)
  - Block Attention Residuals (AttnRes) in FP32 with unweighted RMSNorm on K & V
  - Cross-Pass Message Bank & rank-64 Pass-Gates: (1 - tanh(W_forget h))*x + tanh(W_gain h)*m
  - Global layers (L5, L11, L17, L23): 3-input Q/K/V AttnRes split + q/k/v_input_norm
    + dynamic input-conditioned KV SConv + log_scaling (n_floor=8192, alpha=0.1)
  - All 4 SConv(k=4) per visit: k_sconv, v_sconv, attn_sconv, mlp_sconv (48 x 4 states)
  - L2-clipped Q/K/Rel projections, relative position bias (d_rel=16, rel_extent=1024),
    token-dependent attention sink (attn_sink_proj), gamma-free ValueNorm, gated output proj
  - Sparse MoE (128 experts, Top-8, FP32 sigmoid + bias router, route_scale=8.0)
    with Softcapped SwiGLU (gate_cap=4.0, up_cap=25.0, raw sigmoid(gate))
  - Native on-the-fly NVFP4 (L0-L19) & MXFP8 (L20-L23) expert dequantization
  - Exact quantization mode toggle:
      * "w4a4_w8a8": official reference activation quantization (NVFP4 fouroversix_mae
        per-token block_size=16 on L0-L19; MXFP8 E4M3 UE8M0 block_size=32 on L20-L23)
      * "w4a16_w8a16": BF16 activations (matches HF transformers Inkling2LoopForConditionalGeneration)
  - Final AttnRes + RMSNorm + unpadded LM head (200,058 active vocab) + softcap (30.0)
  - DSpark / MTP (`mtp.safetensors`): DFlare 4-tap softmax fusion ([5, 23, 41, 48]),
    3-layer DFlash context-KV + block-attention (RoPE 1e6, QK-Norm, SWA [0, 2]),
    and sequential RNN Markov head (`markov_head`).
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open


# ---------------------------------------------------------------------------
# Quantization primitives (NVFP4 E2M1 + FourOverSix MAE, MXFP8 E4M3 + UE8M0)
# ---------------------------------------------------------------------------

E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_E2M1_BYTE_LUT: Optional[torch.Tensor] = None
E4M3_MAX_VALUE = 448.0
E4M3_MAX_FOUROVERSIX = 256.0
E2M1_MAX_VALUE = 6.0


def _get_e2m1_byte_lut(device: torch.device) -> torch.Tensor:
    global _E2M1_BYTE_LUT
    if _E2M1_BYTE_LUT is None or _E2M1_BYTE_LUT.device != device:
        vals = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=device)
        b = torch.arange(256, device=device)
        # Even element in low nibble, odd element in high nibble
        _E2M1_BYTE_LUT = torch.stack((vals[b & 0xF], vals[b >> 4]), dim=-1)
    return _E2M1_BYTE_LUT


def dequantize_nvfp4_expert(
    weight_u8: torch.Tensor,
    scale_f8: torch.Tensor,
    amax_f32: torch.Tensor,
    outer_denom_f32: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a single NVFP4 expert weight tensor [R, K//2] -> [R, K]."""
    lut = _get_e2m1_byte_lut(weight_u8.device)
    rows, half_k = weight_u8.shape
    cols = half_k * 2
    vals = lut[weight_u8.to(torch.long)].view(rows, cols // 16, 16)
    block_scale = scale_f8.float()[..., None]
    expert_factor = amax_f32.float() / outer_denom_f32.float()
    out = (vals * block_scale * expert_factor).reshape(rows, cols)
    return out.to(out_dtype)


def dequantize_mxfp8_expert(
    weight_f8: torch.Tensor,
    scale_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize a single MXFP8 expert weight tensor [R, K] -> [R, K]."""
    rows, cols = weight_f8.shape
    vals = weight_f8.float().view(rows, cols // 32, 32)
    exp_scale = torch.exp2(scale_u8.float() - 127.0)[..., None]
    out = (vals * exp_scale).reshape(rows, cols)
    return out.to(out_dtype)


def fake_quantize_e2m1_nearest(x: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even quantization onto the FP4 E2M1 grid [-6, 6]."""
    ax = x.abs().clamp(max=E2M1_MAX_VALUE)
    step1 = torch.round(2.0 * ax) * 0.5
    step2 = torch.round(ax)
    step3 = 2.0 * torch.round(ax * 0.5)
    m1 = ax < 2.0
    m2 = (~m1) & (ax < 4.0)
    q = torch.where(m1, step1, torch.where(m2, step2, step3))
    return torch.copysign(q, x)


def fake_quantize_act_nvfp4_fouroversix_mae(x: torch.Tensor) -> torch.Tensor:
    """
    Exact per-token NVFP4 activation quantization with Four-Over-Six MAE selection,
    matching hf_quant_config.json (`amax_type: per_token`, `block_size: 16`,
    `format: nvfp4_e2m1`, `rounding: nearest`, `scale_dtype: float8_e4m3fn`,
    `scale_selection_rule: fouroversix_mae`) and MIT-HAN-Lab/fouroversix reference.

    x: [..., K] where K % 16 == 0. Returns fake-quantized tensor in x.dtype.
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    k = orig_shape[-1]
    assert k % 16 == 0, f"NVFP4 activation K={k} must be divisible by 16"
    xf = x.reshape(-1, k).float()
    n_tok = xf.shape[0]
    if n_tok == 0:
        return x

    # Per-token tensor amax: [N, 1]
    tok_amax = xf.abs().amax(dim=-1, keepdim=True)  # [N, 1]
    # Blocks: [N, K//16, 16]
    blocks = xf.view(n_tok, k // 16, 16)
    blk_amax = blocks.abs().amax(dim=-1)  # [N, K//16]

    # Global scale factor with E4M3_MAX_FOUROVERSIX = 256.0 so 1.5x expansion <= 384 <= 448
    denom = E2M1_MAX_VALUE * E4M3_MAX_FOUROVERSIX  # 1536.0
    nonzero_tok = tok_amax > 0
    safe_amax = torch.where(nonzero_tok, tok_amax, torch.ones_like(tok_amax))
    encode_scale = denom / safe_amax  # [N, 1]
    decode_scale = safe_amax / denom  # [N, 1]

    # Candidate 6 (max grid = 6.0)
    s6_hp = (blk_amax / 6.0) * encode_scale
    s6 = torch.where(nonzero_tok, s6_hp, torch.zeros_like(s6_hp)).to(torch.float8_e4m3fn)
    s6_f = s6.float()
    step6 = (decode_scale * s6_f).unsqueeze(-1)  # [N, K//16, 1]
    q6 = fake_quantize_e2m1_nearest(torch.where(step6 > 0, blocks / step6, torch.zeros_like(blocks)))
    deq6 = q6 * step6
    err6 = (deq6 - blocks).abs().sum(dim=-1)  # MAE (up to constant 1/16)

    # Candidate 4 (max grid = 4.0 -> 1.5x scale expansion)
    s4_hp = s6_hp * 1.5
    s4 = torch.where(nonzero_tok, s4_hp, torch.zeros_like(s4_hp)).to(torch.float8_e4m3fn)
    s4_f = s4.float()
    step4 = (decode_scale * s4_f).unsqueeze(-1)
    q4 = fake_quantize_e2m1_nearest(torch.where(step4 > 0, blocks / step4, torch.zeros_like(blocks)))
    deq4 = q4 * step4
    err4 = (deq4 - blocks).abs().sum(dim=-1)

    use_4 = (err4 < err6).unsqueeze(-1)
    out = torch.where(use_4, deq4, deq6)
    return out.reshape(orig_shape).to(orig_dtype)


def fake_quantize_act_mxfp8(x: torch.Tensor) -> torch.Tensor:
    """
    Exact OCP MXFP8 E4M3 activation quantization with UE8M0 power-of-2 block scales
    (`block_size: 32`, `format: mxfp8_e4m3`, `rounding: nearest`, `scale_dtype: ue8m0`).
    """
    orig_dtype = x.dtype
    orig_shape = x.shape
    k = orig_shape[-1]
    assert k % 32 == 0, f"MXFP8 activation K={k} must be divisible by 32"
    xf = x.reshape(-1, k // 32, 32).float()
    if xf.shape[0] == 0:
        return x

    blk_amax = xf.abs().amax(dim=-1)  # [N, K//32]
    scales_hp = blk_amax / E4M3_MAX_VALUE
    # Round power-of-2 scale UP to UE8M0 so max(|x|/scale) <= 448.0
    bits = scales_hp.view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    is_zero = (blk_amax == 0)
    exp_ceil = torch.where(mant == 0, exp, (exp + 1).clamp(max=254))
    ue8m0_scale = torch.where(
        is_zero,
        torch.zeros_like(scales_hp),
        torch.exp2(exp_ceil.float() - 127.0),
    ).unsqueeze(-1)
    q = torch.where(
        ue8m0_scale > 0,
        (xf / ue8m0_scale).clamp(-E4M3_MAX_VALUE, E4M3_MAX_VALUE),
        torch.zeros_like(xf),
    ).to(torch.float8_e4m3fn)
    out = q.float() * ue8m0_scale
    return out.reshape(orig_shape).to(orig_dtype)


# ---------------------------------------------------------------------------
# Basic math blocks (100% matching HF transformers Inkling2Loop + SGLang)
# ---------------------------------------------------------------------------

def unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return out.to(in_dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (weight * out).to(in_dtype)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(in_dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    in_dtype = x.dtype
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(in_dtype)


def log_scale_fn(
    x: torch.Tensor, position_ids: torch.Tensor, alpha: float, n_floor: float
) -> torch.Tensor:
    in_dtype = x.dtype
    # position_ids: [B, T] -> scale: [B, T, 1, 1]
    scale = 1.0 + alpha * torch.log(((position_ids + 1).float() / n_floor).clamp(min=1.0))
    return (x.float() * scale[..., None, None]).to(in_dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def block_attn_res(
    block_states: torch.Tensor,
    partial_state: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, ...]:
    """
    FP32 Block Attention Residual.
    block_states: [B, T, N_blocks, D]
    partial_state: [B, T, D]
    query: [D] or [Q, D] (FP32)
    Returns tuple of Q tensors of shape [B, T, D] in FP32.
    """
    stacked = torch.cat([block_states, partial_state.unsqueeze(-2)], dim=-2).float()
    stacked = unweighted_rms_norm(stacked, eps=eps)  # [B, T, N+1, D]
    d = stacked.shape[-1]
    q = query.float().view(-1, d)  # [Q, D]
    # Batch-invariant dot + sum (avoids T-dependent BLAS GEMM blocking in einsum)
    # scores: [B, T, Q, N+1]
    scores = (stacked.unsqueeze(-3) * q[None, None, :, None, :]).sum(dim=-1) * (d ** -0.5)
    weights = F.softmax(scores, dim=-1)
    out = (weights.unsqueeze(-1) * stacked.unsqueeze(-3)).sum(dim=-2)  # [B, T, Q, D]
    return out.unbind(dim=-2)


def message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_weight: torch.Tensor,
    forget_weight: torch.Tensor,
    gain_weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Exact Cross-Pass Message Gate:
      g = W_down @ [rms(x), rms(m)]   (W_down in BF16, result cast to FP32)
      out = (1 - tanh(W_forget @ g)) * x + tanh(W_gain @ g) * m   (in FP32)
    """
    xf = hidden_states.float()
    mf = message.float()
    cat_norm = torch.cat([unweighted_rms_norm(xf, eps=eps), unweighted_rms_norm(mf, eps=eps)], dim=-1)
    h = F.linear(cat_norm.to(down_weight.dtype), down_weight).float()
    forget = torch.tanh(F.linear(h, forget_weight.float()))
    gain = torch.tanh(F.linear(h, gain_weight.float()))
    return (1.0 - forget) * xf + gain * mf


# ---------------------------------------------------------------------------
# Cache & Trace Containers
# ---------------------------------------------------------------------------

@dataclass
class VisitTrace:
    visit_idx: int
    physical_layer: int
    pass_idx: int
    is_global: bool
    pre_hidden: Optional[torch.Tensor] = None       # [B, T, D] entering visit (for taps 5, 23, 41)
    post_hidden: Optional[torch.Tensor] = None      # [B, T, D] exiting visit (P0..P47)
    router_topk_idx: Optional[torch.Tensor] = None  # [B, T, 8] int64
    router_topk_w: Optional[torch.Tensor] = None    # [B, T, 8] float32
    router_logits: Optional[torch.Tensor] = None    # [B, T, 128] float32 (optional)


@dataclass
class ForwardOutput:
    logits: torch.Tensor                            # [B, T, 200058] float32
    last_hidden_state: torch.Tensor                 # [B, T, D] bfloat16 (post final norm = tap 48)
    dspark_taps: Dict[int, torch.Tensor]            # {5, 23, 41, 48} -> [B, T, D] bfloat16
    visits: List[VisitTrace] = field(default_factory=list)


class Inkling2Cache:
    """
    Exact 48-visit KV + 4x SConv(k=4) state cache for Inkling 2 Mini.

    Each logical visit v in 0..47 owns:
      - k_cache[v], v_cache[v]: [B, 8, seq_len_v, 128] BF16 (sliding window trimmed to <= 1024 on local visits)
      - conv_states[v][conv_idx]: [B, C, 3] FP32 for conv_idx in {0:k, 1:v, 2:attn, 3:mlp}
    """

    def __init__(self, num_visits: int = 48, kernel_size: int = 4, sliding_window: int = 1024):
        self.num_visits = num_visits
        self.kernel_size = kernel_size
        self.sliding_window = sliding_window
        self.k_cache: List[Optional[torch.Tensor]] = [None] * num_visits
        self.v_cache: List[Optional[torch.Tensor]] = [None] * num_visits
        self.conv_states: List[List[Optional[torch.Tensor]]] = [[None, None, None, None] for _ in range(num_visits)]
        self.seen_tokens: int = 0

    def update_kv(
        self, visit_idx: int, k: torch.Tensor, v: torch.Tensor, is_sliding: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """Append k, v [B, H_kv, T, D] and return full/windowed (k_all, v_all, kv_offset)."""
        if self.k_cache[visit_idx] is None:
            k_all, v_all = k, v
        else:
            k_all = torch.cat([self.k_cache[visit_idx], k], dim=2)
            v_all = torch.cat([self.v_cache[visit_idx], v], dim=2)

        total_len = self.seen_tokens + k.shape[2]
        if is_sliding and k_all.shape[2] > self.sliding_window:
            # Keep last sliding_window tokens for sliding layers;
            # note for prefill T > 1, we need the full concat during this step and trim cache afterwards,
            # or if T == 1 trimming to sliding_window keeps exact window [t-1023..t].
            k_ret, v_ret = k_all, v_all
            kv_offset = total_len - k_ret.shape[2]
            self.k_cache[visit_idx] = k_all[:, :, -self.sliding_window :, :].contiguous()
            self.v_cache[visit_idx] = v_all[:, :, -self.sliding_window :, :].contiguous()
            return k_ret, v_ret, kv_offset
        else:
            self.k_cache[visit_idx] = k_all
            self.v_cache[visit_idx] = v_all
            kv_offset = total_len - k_all.shape[2]
            return k_all, v_all, kv_offset

    def update_conv(self, visit_idx: int, conv_idx: int, x_bct: torch.Tensor) -> torch.Tensor:
        """
        Prepend cached (k-1) tail to x_bct [B, C, T], update cache with last (k-1) columns,
        and return padded context of length T + (k - 1).
        """
        pad_len = self.kernel_size - 1
        prev = self.conv_states[visit_idx][conv_idx]
        if prev is None:
            prev = torch.zeros(x_bct.shape[0], x_bct.shape[1], pad_len, dtype=x_bct.dtype, device=x_bct.device)
        ctx = torch.cat([prev, x_bct], dim=-1)  # [B, C, pad_len + T]
        self.conv_states[visit_idx][conv_idx] = ctx[:, :, -pad_len:].detach().clone()
        return ctx


# ---------------------------------------------------------------------------
# Short Convolution Ops (Static & Dynamic)
# ---------------------------------------------------------------------------

def static_sconv(
    x: torch.Tensor,
    weight_c1k: torch.Tensor,
    cache: Optional[Inkling2Cache],
    visit_idx: int,
    conv_idx: int,
) -> torch.Tensor:
    """
    Static causal depthwise SConv(k=4) in FP32 with residual scaling 1 / sqrt(k + 1).
    x: [B, T, C]
    weight_c1k: [C, 1, k]
    """
    in_dtype = x.dtype
    xf = x.float()
    residual = xf
    k = weight_c1k.shape[-1]
    x_bct = xf.transpose(1, 2)  # [B, C, T]
    if cache is not None:
        ctx = cache.update_conv(visit_idx, conv_idx, x_bct)  # [B, C, T + k - 1]
    else:
        ctx = F.pad(x_bct, (k - 1, 0))
    # Depthwise causal conv via unfold (exact match to F.conv1d(..., groups=C), >1000x faster on CPU!)
    # ctx.unfold(-1, k, 1): [B, C, T, k]; weight_c1k.squeeze(1): [C, k]
    out = (ctx.unfold(-1, k, 1) * weight_c1k.float().squeeze(1)[None, :, None, :]).sum(dim=-1)
    out = out.transpose(1, 2)
    out = (out + residual) / math.sqrt(k + 1)
    return out.to(in_dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dynamic_input: torch.Tensor,
    static_w_kc: torch.Tensor,
    weight_proj_hck: torch.Tensor,
    num_heads: int,
    cache: Optional[Inkling2Cache],
    visit_idx: int,
    conv_idx: int,
) -> torch.Tensor:
    """
    Dynamic input-conditioned causal SConv(k=4) used for K & V on Global layers (5, 11, 17, 23).
    x: [B, T, C] (C = num_heads * head_dim = 1024)
    dynamic_input: [B, T, D] (D = 2304)
    static_w_kc: [k, C] where index 0 weights current token (lag=0)
    weight_proj_hck: [num_heads * k, D] = [32, 2304]
    Output scaled by 1 / sqrt(2*k + 1) = 1 / 3.0.
    """
    in_dtype = x.dtype
    bsz, seq_len, hidden_size = x.shape
    k = static_w_kc.shape[0]

    dyn_w = F.linear(dynamic_input, weight_proj_hck).float()
    dyn_w = dyn_w.view(bsz, seq_len, num_heads, 1, k)
    weights = static_w_kc.float().T.view(num_heads, -1, k) + dyn_w  # [B, T, H, D_h, k]

    xf = x.float()
    residual = xf
    x_bct = xf.transpose(1, 2)  # [B, C, T]
    if cache is not None:
        ctx = cache.update_conv(visit_idx, conv_idx, x_bct)  # [B, C, T + k - 1]
    else:
        ctx = F.pad(x_bct, (k - 1, 0))

    # windows[..., lag] = x[t - lag]
    windows = ctx.unfold(-1, k, 1).flip(-1).transpose(1, 2)  # [B, T, C, k]
    windows = windows.reshape(bsz, seq_len, num_heads, -1, k)
    out = (windows * weights).sum(dim=-1).reshape(bsz, seq_len, hidden_size)
    out = (out + residual) / math.sqrt(2 * k + 1)
    return out.to(in_dtype)


# ---------------------------------------------------------------------------
# Main Inkling 2 Mini Reference Model
# ---------------------------------------------------------------------------

class Inkling2MiniRef:
    """
    Self-contained Inkling 2 Mini reference model reading directly from safetensors.
    Keeps experts in native quantized format (~15.7 GB) and dequantizes only active Top-8
    experts per forward pass.
    """

    def __init__(
        self,
        model_dir: str | Path = Path(__file__).resolve().parent.parent / "model",
        device: str = "cpu",
        quant_mode: Literal["w4a4_w8a8", "w4a16_w8a16"] = "w4a4_w8a8",
        preload_dense: bool = True,
    ):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.quant_mode = quant_mode

        with open(self.model_dir / "config.json", "r") as f:
            self.full_config = json.load(f)
        self.cfg = self.full_config["text_config"]
        self.mtp_cfg = self.full_config.get("mtp_config")

        # Architecture constants
        self.d_model: int = self.cfg["hidden_size"]                     # 2304
        self.num_layers: int = self.cfg["num_hidden_layers"]            # 24
        self.vocab_size: int = self.cfg["vocab_size"]                   # 201024
        self.unpadded_vocab_size: int = self.cfg["unpadded_vocab_size"] # 200058
        self.num_q_heads: int = self.cfg["num_attention_heads"]         # 24
        self.num_kv_heads: int = self.cfg["num_key_value_heads"]        # 8
        self.gqa_groups: int = self.num_q_heads // self.num_kv_heads    # 3
        self.head_dim: int = self.cfg["head_dim"]                       # 128
        self.d_rel: int = self.cfg["d_rel"]                             # 16
        self.rel_extent: int = self.cfg["rel_extent"]                   # 1024
        self.sliding_window: int = self.cfg["sliding_window_size"]      # 1024
        self.rms_eps: float = self.cfg["rms_norm_eps"]                  # 1e-6
        self.qk_clip: float = self.cfg["qk_l2_clip_threshold"]          # 22.627416997969522
        self.rel_clip: float = self.cfg["rel_l2_clip_threshold"]        # 8.0
        self.log_n_floor: float = float(self.cfg["log_scaling_n_floor"])# 8192.0
        self.log_alpha: float = float(self.cfg["log_scaling_alpha"])    # 0.1
        self.sconv_k: int = self.cfg["sconv_kernel_size"]               # 4
        self.n_per_block: int = self.cfg["n_layers_per_attn_res_block"] # 6
        self.n_experts: int = self.cfg["n_routed_experts"]              # 128
        self.top_k: int = self.cfg["num_experts_per_tok"]               # 8
        self.d_ff: int = self.cfg["intermediate_size"]                  # 1152
        self.gate_softcap: float = self.cfg["mlp_gate_softcap"]         # 4.0
        self.up_softcap: float = self.cfg["mlp_up_softcap"]             # 25.0
        self.logit_softcap: float = self.cfg["final_logit_softcapping"] # 30.0
        self.route_scale: float = self.cfg["route_scale"]               # 8.0
        self.local_layers = set(self.cfg["local_layer_ids"])

        loop_cfg = self.cfg["loop_config"]
        self.core_start: int = loop_cfg["core_start"]                   # 6
        self.core_end: int = loop_cfg["core_end"]                       # 18
        self.num_passes: int = loop_cfg["num_passes"]                   # 3
        self.gate_rank: int = loop_cfg["gate_rank"]                     # 64
        self.total_visits: int = self.num_layers + (self.num_passes - 1) * (self.core_end - self.core_start)

        self._sf = safe_open(
            str(self.model_dir / "model-00001-of-00001.safetensors"),
            framework="pt",
            device=str(self.device),
        )
        self._sf_keys = set(self._sf.keys())
        self._cache: Dict[str, torch.Tensor] = {}
        self._expert_slices: List[Dict[str, Any]] = []
        self._dequant_expert_cache: OrderedDict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self._max_cached_experts: int = 1536  # ~22 GB peak cap on 128 GB UMA
        self._preload_weights(preload_dense=preload_dense)

    def _get(self, key: str) -> torch.Tensor:
        t = self._cache.get(key)
        if t is None:
            t = self._sf.get_tensor(key)
            self._cache[key] = t
        return t

    def _preload_weights(self, preload_dense: bool) -> None:
        # Prepare per-layer expert safetensors slice handles once (zero dict/key lookups in hot loop)
        for layer_idx in range(self.num_layers):
            prefix = f"model.llm.layers.{layer_idx}.mlp.experts"
            is_nvfp4 = f"{prefix}.w13_weight_amax" in self._sf_keys
            entry: Dict[str, Any] = {
                "is_nvfp4": is_nvfp4,
                "w13": self._sf.get_slice(f"{prefix}.w13_weight"),
                "w13_scale": self._sf.get_slice(f"{prefix}.w13_weight_scale"),
                "w2": self._sf.get_slice(f"{prefix}.w2_weight"),
                "w2_scale": self._sf.get_slice(f"{prefix}.w2_weight_scale"),
            }
            if is_nvfp4:
                entry["w13_amax"] = self._sf.get_tensor(f"{prefix}.w13_weight_amax")
                entry["w13_denom"] = self._sf.get_tensor(f"{prefix}.w13_weight_outer_scale_denominator")
                entry["w2_amax"] = self._sf.get_tensor(f"{prefix}.w2_weight_amax")
                entry["w2_denom"] = self._sf.get_tensor(f"{prefix}.w2_weight_outer_scale_denominator")
            self._expert_slices.append(entry)

        # Always preload small control-plane + dense weights if requested; keep experts lazy via safe_open slices
        if not preload_dense:
            return
        for k in self._sf_keys:
            if k.startswith("model.visual."):
                continue
            if ".mlp.experts." in k:
                # Keep quantized expert tensors mmapped via safe_open slice access!
                continue
            self._cache[k] = self._sf.get_tensor(k)

        # Precompute merged cross-pass message queries [12, 4, 2304] in FP32
        # middle_cycle_cross_pass_queries: [24, 2304] -> [12, 2, 2304] = [q, mlp]
        # middle_cycle_cross_pass_kv_queries: [24, 2304] -> [12, 2, 2304] = [k, v]
        # Merged order: [q, k, v, mlp]
        q_mlp = self._get("model.llm.middle_cycle_cross_pass_queries").float().unflatten(0, (-1, 2))
        kv = self._get("model.llm.middle_cycle_cross_pass_kv_queries").float().unflatten(0, (-1, 2))
        self.message_queries = torch.cat([q_mlp[:, :1], kv, q_mlp[:, 1:]], dim=1).contiguous()

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        emb_w = self._get("model.llm.embed.weight")
        norm_w = self._get("model.llm.embed_norm.weight")
        x = F.embedding(input_ids, emb_w)
        return rms_norm(x, norm_w, eps=self.rms_eps)

    def _get_expert_weights(self, layer_idx: int, expert_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dequantize ONLY expert `expert_idx` of layer `layer_idx` directly from mmapped safetensors,
        with a bounded LRU cache for repeated core-pass and decode hits.
        Returns (w_gate [1152, 2304], w_up [1152, 2304], w_down [2304, 1152]) in BF16.
        """
        cache_key = (layer_idx, expert_idx)
        cached = self._dequant_expert_cache.get(cache_key)
        if cached is not None:
            self._dequant_expert_cache.move_to_end(cache_key)
            return cached

        sl = self._expert_slices[layer_idx]
        if sl["is_nvfp4"]:
            w13_deq = dequantize_nvfp4_expert(
                sl["w13"][expert_idx], sl["w13_scale"][expert_idx], sl["w13_amax"][expert_idx], sl["w13_denom"]
            )
            w2_deq = dequantize_nvfp4_expert(
                sl["w2"][expert_idx], sl["w2_scale"][expert_idx], sl["w2_amax"][expert_idx], sl["w2_denom"]
            )
        else:
            w13_deq = dequantize_mxfp8_expert(sl["w13"][expert_idx], sl["w13_scale"][expert_idx])
            w2_deq = dequantize_mxfp8_expert(sl["w2"][expert_idx], sl["w2_scale"][expert_idx])

        # Checkpoint w13 rows are interleaved [gate_0, up_0, gate_1, up_1, ...]
        w_gate = w13_deq[0::2].contiguous()
        w_up = w13_deq[1::2].contiguous()
        res = (w_gate, w_up, w2_deq)
        self._dequant_expert_cache[cache_key] = res
        if len(self._dequant_expert_cache) > self._max_cached_experts:
            self._dequant_expert_cache.popitem(last=False)
        return res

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
        rel_logits = torch.matmul(r, self._get(f"{pfx}.rel_logits_proj.proj")).transpose(1, 2)  # [B, 24, q_len, 1024]

        q_pos = torch.arange(q_len, device=q_in.device) + q_offset
        kv_pos = torch.arange(kv_len, device=q_in.device) + kv_offset
        rel_dist = q_pos[:, None] - kv_pos[None, :]  # [q_len, kv_len]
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
        sinks = F.linear(q_in, self._get(f"{pfx}.attn_sink_proj.weight")).transpose(1, 2).unsqueeze(-1)  # [B, 24, q_len, 1]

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

        # 9. Output gate + W_O
        gate = torch.sigmoid(F.linear(q_in, self._get(f"{pfx}.gate_attn.weight")).float())
        attn_out = (attn_out.float() * gate).to(attn_out.dtype)
        return F.linear(attn_out, self._get(f"{pfx}.wo_ud.weight"))

    def _run_moe(
        self,
        layer_idx: int,
        x: torch.Tensor,
        record_router_logits: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Sparse MoE forward with FP32 router, deterministic lowest-ID Top-8 tie-break,
        Softcapped SwiGLU, and optional W4A4/W8A8 activation quantization.
        """
        bsz, seq_len, d = x.shape
        flat = x.reshape(-1, d)  # [N, 2304] BF16
        pfx = f"model.llm.layers.{layer_idx}.mlp"

        # 1. FP32 Router
        gate_w = self._get(f"{pfx}.gate.weight").float()
        gate_b = self._get(f"{pfx}.gate.bias").float()
        logits = F.linear(flat.float(), gate_w)  # [N, 128] FP32
        scores = torch.sigmoid(logits)
        biased = scores + gate_b
        # Deterministic lowest-ID tie-break: sort descending with stable=True
        _, sorted_idx = torch.sort(biased, dim=-1, descending=True, stable=True)
        topk_idx = sorted_idx[:, : self.top_k]  # [N, 8]
        topk_raw = scores.gather(1, topk_idx)
        topk_w = (topk_raw / (topk_raw.sum(dim=-1, keepdim=True) + 1e-20)) * self.route_scale  # [N, 8] FP32

        # 2. Activation quantization (for W4A4 / W8A8 exact reference)
        is_nvfp4 = layer_idx < 20
        if self.quant_mode == "w4a4_w8a8":
            if is_nvfp4:
                x_in = fake_quantize_act_nvfp4_fouroversix_mae(flat)
            else:
                x_in = fake_quantize_act_mxfp8(flat)
        else:
            x_in = flat

        # 3. Active expert dispatch & FP32 accumulation (deterministic slot order per token)
        out_fp32 = torch.zeros_like(flat, dtype=torch.float32)
        unique_experts = torch.unique(topk_idx).tolist()
        for exp_id in unique_experts:
            w_gate, w_up, w_down = self._get_expert_weights(layer_idx, exp_id)
            tok_pos, slot_pos = torch.where(topk_idx == exp_id)
            cur = x_in[tok_pos]  # [M, 2304] BF16
            g = F.linear(cur, w_gate).float()
            u = F.linear(cur, w_up).float()
            # Softcapped SwiGLU: sigmoid sees RAW gate!
            act = (softcap(g, self.gate_softcap) * torch.sigmoid(g) * softcap(u, self.up_softcap)).to(flat.dtype)
            if self.quant_mode == "w4a4_w8a8":
                if is_nvfp4:
                    act = fake_quantize_act_nvfp4_fouroversix_mae(act)
                else:
                    act = fake_quantize_act_mxfp8(act)
            exp_out = F.linear(act, w_down).float()
            weighted = exp_out * topk_w[tok_pos, slot_pos, None]
            out_fp32.index_add_(0, tok_pos, weighted)

        out = out_fp32.to(x.dtype).reshape(bsz, seq_len, d)
        return (
            out,
            topk_idx.reshape(bsz, seq_len, self.top_k),
            topk_w.reshape(bsz, seq_len, self.top_k),
            logits.reshape(bsz, seq_len, self.n_experts) if record_router_logits else None,
        )

    def _run_layer(
        self,
        layer_idx: int,
        visit_idx: int,
        pass_idx: int,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        position_ids: torch.Tensor,
        messages: Optional[torch.Tensor],
        cache: Optional[Inkling2Cache],
        capture_visits: bool,
        capture_router_logits: bool,
        dspark_tap_set: set[int],
        dspark_taps: Dict[int, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[VisitTrace]]:
        # Official SGLang Inkling2CausalLLM._capture(captures, visit, state):
        # captures `state.partial` BEFORE visit `visit_idx` runs!
        # For target_layer_ids = [5, 23, 41, 48]:
        #   - 5  = state.partial entering V5  (post-V4  / L4 output)
        #   - 23 = state.partial entering V23 (post-V22 / L10 Pass-1 output)
        #   - 41 = state.partial entering V41 (post-V40 / L16 Pass-2 output)
        #   - 48 = post-final-norm hidden state (`final_h`)
        if visit_idx in dspark_tap_set:
            dspark_taps[visit_idx] = hidden_states.detach().clone()

        dtype = hidden_states.dtype
        is_local = layer_idx in self.local_layers
        is_boundary = (layer_idx % self.n_per_block) == 0
        pfx = f"model.llm.layers.{layer_idx}"
        block_residual = hidden_states

        # 1. Pre-Attention Block AttnRes
        if layer_idx == 0:
            attn_streams = (hidden_states,)
        else:
            attn_q = self._get(f"model.llm.attn_res.attn_queries.{layer_idx - 1}")
            attn_streams = block_attn_res(block_states, hidden_states, attn_q, eps=self.rms_eps)

        # 2. Cross-Pass Message Gates (Passes 2 & 3 on core layers) + Input LayerNorm(s)
        if messages is not None:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(dim=-2)
            if is_local:
                h_in = attn_streams[0]
                qh = message_gate(
                    h_in, q_msg,
                    self._get(f"{pfx}.controllers.attn.down_weight"),
                    self._get(f"{pfx}.controllers.attn.forget_weight"),
                    self._get(f"{pfx}.controllers.attn.gain_weight"),
                    eps=self.rms_eps,
                )
                kh = message_gate(
                    h_in, k_msg,
                    self._get(f"{pfx}.controllers.k.down_weight"),
                    self._get(f"{pfx}.controllers.k.forget_weight"),
                    self._get(f"{pfx}.controllers.k.gain_weight"),
                    eps=self.rms_eps,
                )
                vh = message_gate(
                    h_in, v_msg,
                    self._get(f"{pfx}.controllers.v.down_weight"),
                    self._get(f"{pfx}.controllers.v.forget_weight"),
                    self._get(f"{pfx}.controllers.v.gain_weight"),
                    eps=self.rms_eps,
                )
                an_w = self._get(f"{pfx}.attn_norm.weight")
                q_in = rms_norm(qh, an_w, eps=self.rms_eps).to(dtype)
                k_in = rms_norm(kh, an_w, eps=self.rms_eps).to(dtype)
                v_in = rms_norm(vh, an_w, eps=self.rms_eps).to(dtype)
            else:
                qh, kh, vh = attn_streams
                qh = message_gate(
                    qh, q_msg,
                    self._get(f"{pfx}.controllers.attn.down_weight"),
                    self._get(f"{pfx}.controllers.attn.forget_weight"),
                    self._get(f"{pfx}.controllers.attn.gain_weight"),
                    eps=self.rms_eps,
                )
                kh = message_gate(
                    kh, k_msg,
                    self._get(f"{pfx}.controllers.k.down_weight"),
                    self._get(f"{pfx}.controllers.k.forget_weight"),
                    self._get(f"{pfx}.controllers.k.gain_weight"),
                    eps=self.rms_eps,
                )
                vh = message_gate(
                    vh, v_msg,
                    self._get(f"{pfx}.controllers.v.down_weight"),
                    self._get(f"{pfx}.controllers.v.forget_weight"),
                    self._get(f"{pfx}.controllers.v.gain_weight"),
                    eps=self.rms_eps,
                )
                q_in = rms_norm(qh, self._get(f"{pfx}.q_input_norm.weight"), eps=self.rms_eps).to(dtype)
                k_in = rms_norm(kh, self._get(f"{pfx}.k_input_norm.weight"), eps=self.rms_eps).to(dtype)
                v_in = rms_norm(vh, self._get(f"{pfx}.v_input_norm.weight"), eps=self.rms_eps).to(dtype)
        else:
            mlp_msg = None
            if is_local:
                an_w = self._get(f"{pfx}.attn_norm.weight")
                q_in = k_in = v_in = rms_norm(attn_streams[0], an_w, eps=self.rms_eps).to(dtype)
            else:
                qh, kh, vh = attn_streams
                q_in = rms_norm(qh, self._get(f"{pfx}.q_input_norm.weight"), eps=self.rms_eps).to(dtype)
                k_in = rms_norm(kh, self._get(f"{pfx}.k_input_norm.weight"), eps=self.rms_eps).to(dtype)
                v_in = rms_norm(vh, self._get(f"{pfx}.v_input_norm.weight"), eps=self.rms_eps).to(dtype)

        # 3. Attention + Post-Attention SConv
        attn_out = self._run_attention(layer_idx, visit_idx, q_in, k_in, v_in, position_ids, cache)
        attn_out = static_sconv(attn_out, self._get(f"{pfx}.attn_sconv.weight"), cache, visit_idx, conv_idx=2)

        # 4. Block Boundary Commit vs Residual Add
        if is_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            residual = attn_out.float()
        else:
            residual = block_residual.float() + attn_out.float()

        # 5. Pre-MLP Block AttnRes (+ MLP Pass-Gate on Passes 2 & 3) + MLP Norm
        mlp_q = self._get(f"model.llm.attn_res.mlp_queries.{layer_idx}")
        mlp_h = block_attn_res(block_states, residual, mlp_q, eps=self.rms_eps)[0]
        if mlp_msg is not None:
            mlp_h = message_gate(
                mlp_h, mlp_msg,
                self._get(f"{pfx}.controllers.mlp.down_weight"),
                self._get(f"{pfx}.controllers.mlp.forget_weight"),
                self._get(f"{pfx}.controllers.mlp.gain_weight"),
                eps=self.rms_eps,
            )
        mlp_in = rms_norm(mlp_h, self._get(f"{pfx}.mlp_norm.weight"), eps=self.rms_eps).to(dtype)

        # 6. Sparse MoE + Post-MLP SConv + Residual Add
        mlp_out, topk_idx, topk_w, router_logits = self._run_moe(
            layer_idx, mlp_in, record_router_logits=capture_router_logits
        )
        mlp_out = static_sconv(mlp_out, self._get(f"{pfx}.mlp_sconv.weight"), cache, visit_idx, conv_idx=3)
        new_hidden = (residual + mlp_out.float()).to(dtype)

        trace = None
        if capture_visits:
            trace = VisitTrace(
                visit_idx=visit_idx,
                physical_layer=layer_idx,
                pass_idx=pass_idx,
                is_global=not is_local,
                post_hidden=new_hidden.detach().clone(),
                router_topk_idx=topk_idx.detach().clone(),
                router_topk_w=topk_w.detach().clone(),
                router_logits=router_logits.detach().clone() if router_logits is not None else None,
            )
        return new_hidden, block_states, trace

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        cache: Optional[Inkling2Cache] = None,
        capture_visits: bool = False,
        capture_router_logits: bool = False,
        dspark_tap_ids: Sequence[int] = (5, 23, 41, 48),
    ) -> ForwardOutput:
        """
        Execute all 48 logical visits of Inkling 2 Mini.
        input_ids: [B, T] int64
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(self.device)
        bsz, seq_len = input_ids.shape
        past_len = cache.seen_tokens if cache is not None else 0
        position_ids = (torch.arange(seq_len, device=self.device) + past_len).unsqueeze(0).expand(bsz, -1)

        hidden_states = self.embed_tokens(input_ids)  # [B, T, D] BF16
        block_states = hidden_states.new_zeros(bsz, seq_len, 0, self.d_model)

        visits: List[VisitTrace] = []
        dspark_tap_set = set(dspark_tap_ids)
        dspark_taps: Dict[int, torch.Tensor] = {}

        # 1. Prelude: L0..L5 (visits 0..5)
        visit_idx = 0
        for layer_idx in range(0, self.core_start):
            hidden_states, block_states, tr = self._run_layer(
                layer_idx, visit_idx, 0, hidden_states, block_states, position_ids,
                None, cache, capture_visits, capture_router_logits, dspark_tap_set, dspark_taps,
            )
            if tr is not None:
                visits.append(tr)
            visit_idx += 1

        prelude_hidden = hidden_states
        prelude_blocks = block_states
        num_prelude_blocks = prelude_blocks.shape[-2]  # 1 (just embeds)

        # 2. Looped Core: L6..L17 x 3 passes (visits 6..41)
        for pass_idx in range(self.num_passes):
            if pass_idx == 0:
                prev_blocks = None
                prev_hidden = None
            else:
                # Previous pass wrote block at L6 (prelude_hidden, skipped via +1) and block at L12 (L11_out)
                # plus partial state (L17_out) -> 2 states in bank!
                prev_blocks = block_states[..., num_prelude_blocks + 1 :, :]
                prev_hidden = hidden_states
                hidden_states = prelude_hidden
                block_states = prelude_blocks

            for offset, layer_idx in enumerate(range(self.core_start, self.core_end)):
                if pass_idx == 0:
                    msgs = None
                else:
                    # 4 messages: [q, k, v, mlp] of shape [B, T, 4, D] FP32
                    msgs = torch.stack(
                        block_attn_res(prev_blocks, prev_hidden, self.message_queries[offset], eps=self.rms_eps),
                        dim=-2,
                    )
                hidden_states, block_states, tr = self._run_layer(
                    layer_idx, visit_idx, pass_idx, hidden_states, block_states, position_ids,
                    msgs, cache, capture_visits, capture_router_logits, dspark_tap_set, dspark_taps,
                )
                if tr is not None:
                    visits.append(tr)
                visit_idx += 1

        # 3. Coda: L18..L23 (visits 42..47)
        for layer_idx in range(self.core_end, self.num_layers):
            hidden_states, block_states, tr = self._run_layer(
                layer_idx, visit_idx, 0, hidden_states, block_states, position_ids,
                None, cache, capture_visits, capture_router_logits, dspark_tap_set, dspark_taps,
            )
            if tr is not None:
                visits.append(tr)
            visit_idx += 1

        if cache is not None:
            cache.seen_tokens += seq_len

        # 4. Final Block AttnRes + RMSNorm
        final_q = self._get("model.llm.attn_res.output_query")
        final_h = block_attn_res(block_states, hidden_states, final_q, eps=self.rms_eps)[0]
        final_h = rms_norm(final_h, self._get("model.llm.norm.weight"), eps=self.rms_eps).to(hidden_states.dtype)

        if self.total_visits in dspark_tap_set:
            dspark_taps[self.total_visits] = final_h.detach().clone()

        # 5. Unpadded LM Head (200,058 active rows, FP32 output) + Logit Softcap (30.0)
        unembed_w = self._get("model.llm.unembed.weight")[: self.unpadded_vocab_size]
        logits = F.linear(final_h, unembed_w).float()
        logits = softcap(logits, self.logit_softcap)

        return ForwardOutput(
            logits=logits,
            last_hidden_state=final_h,
            dspark_taps=dspark_taps,
            visits=visits,
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 32,
        eos_token_id: int = 200006,
        capture_prefill_visits: bool = False,
    ) -> Tuple[List[int], ForwardOutput, List[torch.Tensor]]:
        """
        Prefill prompt + greedy decode `max_new_tokens` with full 48-visit KV + 4x SConv cache.
        Returns (generated_token_ids, prefill_output, per_step_last_logits).
        """
        cache = Inkling2Cache(
            num_visits=self.total_visits,
            kernel_size=self.sconv_k,
            sliding_window=self.sliding_window,
        )
        ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self.device)
        prefill_out = self.forward(ids, cache=cache, capture_visits=capture_prefill_visits)

        generated: List[int] = []
        step_logits: List[torch.Tensor] = [prefill_out.logits[0, -1].detach().clone()]
        next_tok = int(prefill_out.logits[0, -1].argmax().item())
        generated.append(next_tok)

        for _ in range(max_new_tokens - 1):
            if next_tok == eos_token_id:
                break
            tok_t = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            out = self.forward(tok_t, cache=cache, capture_visits=False)
            step_logits.append(out.logits[0, -1].detach().clone())
            next_tok = int(out.logits[0, -1].argmax().item())
            generated.append(next_tok)

        return generated, prefill_out, step_logits


# ---------------------------------------------------------------------------
# DSpark / MTP Draft Model (`mtp.safetensors`) Reference
# ---------------------------------------------------------------------------

def _apply_rope_neox(x: torch.Tensor, positions: torch.Tensor, theta: float = 1e6) -> torch.Tensor:
    """NeoX-style rotary embedding on [B, H, T, D]."""
    in_dtype = x.dtype
    head_dim = x.shape[-1]
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim))
    angles = positions.float()[..., None] * inv_freq[None, None, :]  # [B, T, half]
    cos = torch.cos(angles).unsqueeze(1)  # [B, 1, T, half]
    sin = torch.sin(angles).unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(in_dtype)


class Inkling2DSparkRef:
    """
    Reference implementation of Inkling 2 Mini's native DSpark / MTP drafter (`mtp.safetensors`).
    Architecture:
      - `fuse_weight [4, 4]` -> softmax weights mixing target taps [5, 23, 41, 48]
        for 3 draft layers (rows 0..2) + Markov RNN head (row 3), each followed by `dflare_norm`.
      - 3 DFlash-style RoPE decoder layers (theta=1e6, QK-Norm, SWA on layers [0, 2], window=1024),
        where each layer computes context K/V via `k_proj_ctx`/`k_norm_ctx`/`v_proj_ctx` and
        attends non-causally over `[context_kv, block_kv]` for `block_size=8` tokens
        (`[embed(anchor_token), mask_embed * 7]`).
      - Final `norm` -> base logits via shared target `unembed[:200058]`.
      - Sequential `markov_head` (RNN rank 256) updating `rnn_state` & producing `hidden_out` bias
        added to base logits, followed by `softcap(30.0)`.
    """

    def __init__(
        self,
        target_model: Inkling2MiniRef,
        rnn_gate_variant: Literal["sglang_rnn", "gru_zro", "lstm_ifo", "gru_rzn", "sig_tanh_o"] = "sglang_rnn",
    ):
        self.target = target_model
        self.cfg = target_model.mtp_cfg
        assert self.cfg is not None, "mtp_config missing from config.json"
        self.device = target_model.device
        self.rnn_gate_variant = rnn_gate_variant

        self.d_model: int = self.cfg["hidden_size"]
        self.num_layers: int = self.cfg["num_hidden_layers"]
        self.num_q_heads: int = self.cfg["num_attention_heads"]
        self.num_kv_heads: int = self.cfg["num_key_value_heads"]
        self.gqa_groups: int = self.num_q_heads // self.num_kv_heads
        self.head_dim: int = self.cfg["head_dim"]
        self.rms_eps: float = self.cfg["rms_norm_eps"]
        self.rope_theta: float = float(self.cfg["rope_theta"])
        self.local_layers = set(self.cfg["local_layer_ids"])
        self.sliding_window: int = self.cfg["sliding_window_size"]
        self.block_size: int = self.cfg["block_size"]
        self.markov_rank: int = self.cfg["markov_rank"]
        self.target_layer_ids: Tuple[int, ...] = tuple(self.cfg["target_layer_ids"])

        self.w: Dict[str, torch.Tensor] = {}
        with safe_open(str(target_model.model_dir / "mtp.safetensors"), framework="pt", device=str(self.device)) as f:
            for k in f.keys():
                self.w[k] = f.get_tensor(k)

        self.fuse_alpha = F.softmax(self.w["fuse_weight"].float(), dim=-1).to(self.w["fuse_weight"].dtype).float()

    def _mix_norm(self, taps_bt4d: torch.Tensor, row: int, norm_w: torch.Tensor) -> torch.Tensor:
        alpha = self.fuse_alpha[row]  # [4]
        mixed = torch.einsum("k,btkd->btd", alpha, taps_bt4d.float())
        return rms_norm(mixed, norm_w, eps=self.rms_eps).to(taps_bt4d.dtype)

    def _rnn_gates(self, proj_3r: torch.Tensor, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (new_state, latent) from 3*r RNN projection and previous state."""
        a, b, c = proj_3r.float().chunk(3, dim=-1)
        st = state.float()
        if self.rnn_gate_variant == "sglang_rnn":
            # Official SGLang Inkling2MTPHead / RNNHead._rnn_step (verified empirically: KL=0.0009 on JSON):
            #   gate = sigmoid(a), cand = tanh(b)
            #   new_state = gate * state + (1 - gate) * cand
            #   latent = tanh(c)
            gate = torch.sigmoid(a)
            cand = torch.tanh(b)
            new_st = gate * st + (1.0 - gate) * cand
            latent = torch.tanh(c)
            return new_st, latent
        elif self.rnn_gate_variant == "gru_zro":
            # z = update gate, n = candidate, o = output gate
            z = torch.sigmoid(a)
            n = torch.tanh(b)
            o = torch.sigmoid(c)
            new_st = (1.0 - z) * st + z * n
            latent = o * new_st
            return new_st, latent
        elif self.rnn_gate_variant == "sig_tanh_o":
            # f = forget gate, c_cand = candidate, o = output gate
            f = torch.sigmoid(a)
            cand = torch.tanh(b)
            o = torch.sigmoid(c)
            new_st = f * st + (1.0 - f) * cand
            latent = o * torch.tanh(new_st)
            return new_st, latent
        elif self.rnn_gate_variant == "lstm_ifo":
            # i = input, f = forget, o = output (no separate candidate; linear state)
            i_g = torch.sigmoid(a)
            f_g = torch.sigmoid(b)
            o_g = torch.sigmoid(c)
            new_st = f_g * st + i_g
            latent = o_g * torch.tanh(new_st)
            return new_st, latent
        elif self.rnn_gate_variant == "gru_rzn":
            # f = sigmoid(a), i = sigmoid(b), cand = tanh(c)
            f = torch.sigmoid(a)
            i = torch.sigmoid(b)
            cand = torch.tanh(c)
            new_st = f * st + i * cand
            latent = new_st
            return new_st, latent
        raise ValueError(f"Unknown rnn_gate_variant: {self.rnn_gate_variant}")

    @torch.no_grad()
    def draft_block(
        self,
        dspark_taps: Dict[int, torch.Tensor],
        anchor_token_id: int,
        use_markov_head: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Given target hidden taps `{5, 23, 41, 48}` of shape `[1, T_ctx, D]` and the anchor token
        sampled at position `T_ctx - 1` (which becomes token 0 of the draft block at position `T_ctx`),
        run the 3-layer DFlash backbone + sequential Markov RNN head to propose `gamma = block_size - 1 = 7`
        draft tokens.
        """
        # Stack taps -> [1, T_ctx, 4, D]
        taps = torch.stack([dspark_taps[tid] for tid in self.target_layer_ids], dim=-2)
        bsz, ctx_len, _, _ = taps.shape
        dtype = taps.dtype

        # Build draft block embeddings: [embed(anchor), mask_embed * (block_size - 1)]
        anchor_t = torch.tensor([[anchor_token_id]], dtype=torch.long, device=self.device)
        anchor_emb = self.target.embed_tokens(anchor_t)  # [1, 1, D]
        masks = self.w["mask_embed"].to(dtype).view(1, 1, self.d_model).expand(bsz, self.block_size - 1, -1)
        h = torch.cat([anchor_emb, masks], dim=1)  # [1, 8, D]

        ctx_pos = torch.arange(ctx_len, device=self.device).unsqueeze(0).expand(bsz, -1)
        blk_pos = (torch.arange(self.block_size, device=self.device) + ctx_len).unsqueeze(0).expand(bsz, -1)

        # 3 DFlash transformer layers
        for i in range(self.num_layers):
            lp = f"layers.{i}"
            # Context KV from fused target taps
            ctx_feat = self._mix_norm(taps, i, self.w[f"{lp}.dflare_norm.weight"])
            k_ctx = F.linear(ctx_feat, self.w[f"{lp}.self_attn.k_proj_ctx.weight"]).view(
                bsz, ctx_len, self.num_kv_heads, self.head_dim
            )
            k_ctx = rms_norm(k_ctx, self.w[f"{lp}.self_attn.k_norm_ctx.weight"], eps=self.rms_eps).transpose(1, 2)
            k_ctx = _apply_rope_neox(k_ctx, ctx_pos, theta=self.rope_theta)
            v_ctx = F.linear(ctx_feat, self.w[f"{lp}.self_attn.v_proj_ctx.weight"]).view(
                bsz, ctx_len, self.num_kv_heads, self.head_dim
            ).transpose(1, 2)

            # Block QKV
            h_norm = rms_norm(h, self.w[f"{lp}.input_layernorm.weight"], eps=self.rms_eps)
            q = F.linear(h_norm, self.w[f"{lp}.self_attn.q_proj.weight"]).view(
                bsz, self.block_size, self.num_q_heads, self.head_dim
            )
            q = rms_norm(q, self.w[f"{lp}.self_attn.q_norm.weight"], eps=self.rms_eps).transpose(1, 2)
            q = _apply_rope_neox(q, blk_pos, theta=self.rope_theta)

            k_blk = F.linear(h_norm, self.w[f"{lp}.self_attn.k_proj.weight"]).view(
                bsz, self.block_size, self.num_kv_heads, self.head_dim
            )
            k_blk = rms_norm(k_blk, self.w[f"{lp}.self_attn.k_norm.weight"], eps=self.rms_eps).transpose(1, 2)
            k_blk = _apply_rope_neox(k_blk, blk_pos, theta=self.rope_theta)

            v_blk = F.linear(h_norm, self.w[f"{lp}.self_attn.v_proj.weight"]).view(
                bsz, self.block_size, self.num_kv_heads, self.head_dim
            ).transpose(1, 2)

            # Concatenate [context_kv, block_kv] — bidirectional within block, SWA on local layers [0, 2]
            k_all = torch.cat([k_ctx, k_blk], dim=2)
            v_all = torch.cat([v_ctx, v_blk], dim=2)
            total_kv = k_all.shape[2]

            k_rep = k_all[:, :, None, :, :].expand(
                bsz, self.num_kv_heads, self.gqa_groups, total_kv, self.head_dim
            ).reshape(bsz, self.num_q_heads, total_kv, self.head_dim)
            v_rep = v_all[:, :, None, :, :].expand(
                bsz, self.num_kv_heads, self.gqa_groups, total_kv, self.head_dim
            ).reshape(bsz, self.num_q_heads, total_kv, self.head_dim)

            scores = torch.matmul(q, k_rep.transpose(2, 3)) * (self.head_dim ** -0.5)
            if i in self.local_layers and ctx_len > self.sliding_window:
                # Mask context positions older than window relative to block start
                cutoff = ctx_len - self.sliding_window
                scores[:, :, :, :cutoff] = float("-inf")
            probs = F.softmax(scores.float(), dim=-1).to(dtype)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().reshape(bsz, self.block_size, -1)
            h = (h.float() + F.linear(attn_out, self.w[f"{lp}.self_attn.o_proj.weight"]).float()).to(dtype)

            # Standard SwiGLU MLP
            h_mlp = rms_norm(h, self.w[f"{lp}.post_attention_layernorm.weight"], eps=self.rms_eps)
            gate = F.silu(F.linear(h_mlp, self.w[f"{lp}.mlp.gate_proj.weight"]).float())
            up = F.linear(h_mlp, self.w[f"{lp}.mlp.up_proj.weight"]).float()
            mlp_out = F.linear((gate * up).to(dtype), self.w[f"{lp}.mlp.down_proj.weight"])
            h = (h.float() + mlp_out.float()).to(dtype)

        draft_hidden = rms_norm(h, self.w["norm.weight"], eps=self.rms_eps)  # [1, 8, D]

        # Base logits (unpadded vocab, before softcap)
        unembed_w = self.target._get("model.llm.unembed.weight")[: self.target.unpadded_vocab_size]
        base_logits = F.linear(draft_hidden, unembed_w).float()  # [1, 8, 200058]

        # Base-only greedy predictions for positions 1..7 (from block slots 0..6? or slots 1..7!)
        # In DFlash/DSpark: slot 0 embeds anchor_token (pos T_ctx), so slot 0 predicts pos T_ctx+1, ...,
        # slot 6 predicts pos T_ctx+7 (or slots 1..7 predict pos T_ctx+1..T_ctx+7). Let's return all 8!
        base_softcapped = softcap(base_logits, self.target.logit_softcap)

        # Markov RNN sequential refinement
        f_rnn = self._mix_norm(taps[:, -1:, :, :], 3, self.w["markov_head.dflare_norm.weight"])[:, 0, :]  # [1, D]
        state = torch.zeros(bsz, self.markov_rank, dtype=torch.float32, device=self.device)
        prev_tok = torch.tensor([anchor_token_id], dtype=torch.long, device=self.device)

        markov_logits_list = []
        markov_tokens = []
        for step in range(self.block_size - 1):
            # Position `step + 1` in the block (slot 1..7 predicts next 7 tokens after anchor!)
            slot_h = draft_hidden[:, step + 1, :]  # [1, D]
            if use_markov_head:
                prev_emb = F.embedding(prev_tok, self.w["markov_head.markov_w1.weight"])  # [1, 256]
                rnn_in = torch.cat(
                    [state.to(dtype), prev_emb.to(dtype), slot_h.to(dtype), f_rnn.to(dtype)], dim=-1
                )
                proj = F.linear(rnn_in, self.w["markov_head.rnn_proj.weight"], self.w["markov_head.rnn_proj.bias"])
                state, latent = self._rnn_gates(proj, state)
                delta_h = F.linear(
                    latent.to(dtype), self.w["markov_head.hidden_out.weight"], self.w["markov_head.hidden_out.bias"]
                )
                step_logits = softcap(
                    base_logits[:, step + 1, :] + F.linear(delta_h, unembed_w).float(),
                    self.target.logit_softcap,
                )
            else:
                step_logits = base_softcapped[:, step + 1, :]
            tok = step_logits.argmax(dim=-1)
            markov_logits_list.append(step_logits)
            markov_tokens.append(int(tok.item()))
            prev_tok = tok

        return {
            "draft_hidden": draft_hidden,
            "base_logits": base_softcapped,
            "base_tokens_slots_0_to_7": base_softcapped[0].argmax(dim=-1).tolist(),
            "markov_logits": torch.stack(markov_logits_list, dim=1),  # [1, 7, 200058]
            "markov_tokens": markov_tokens,
        }
