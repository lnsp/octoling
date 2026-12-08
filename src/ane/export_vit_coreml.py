#!/usr/bin/env python3
"""
Export Inkling 2 Mini 23-Layer Vision Tower (`model.visual.*`, 422 BF16 tensors)
into 4 static-shape CoreML .mlpackage buckets ({256, 1024, 2048, 4096} patches)
optimized for the Apple M5 Max 16-Core Neural Engine (ANE), optionally compiling
to .mlmodelc via `xcrun coremlc`.

Verified exact checkpoint schema (docs/model_ground_truth.md):
  - 422 BF16 tensors totaling 636,512,256 bytes (318.26M params):
    * model.visual.backbone.embeddings.class_embedding          [1024]
    * model.visual.backbone.embeddings.cls_position_embedding   [1024]
    * model.visual.backbone.embeddings.patch_embedding.weight   [1024, 1200]  (3 * 20 * 20)
    * model.visual.backbone.embeddings.position_embedding       [1024, 1024]  (32x32 grid)
    * model.visual.backbone.ln_pre.{weight,bias}                [1024]
    * model.visual.backbone.layers.{0..22}:
        - ln_{1,2}.{weight,bias}                                [1024]
        - ls_{1,2}.gamma                                        [1024]        (LayerScale)
        - self_attn.{q,k,v,out}_proj.weight                     [1024, 1024]
        - self_attn.{q,k,v,out}_proj.bias                       [1024]
        - mlp.c_fc.{weight,bias}                                [4096, 1024] / [4096]
        - mlp.c_proj.{weight,bias}                              [1024, 4096] / [1024]
    * model.visual.proj_in.weight                               [4096, 4096]  (bias-free, 2x2 merge)
    * model.visual.proj_out.weight                              [2304, 4096]  (bias-free -> LLM d_model)

Usage:
  # Verify all 422 visual tensor shapes & byte counts (zero extra deps, stdlib only):
  python3 src/ane/export_vit_coreml.py --model-dir ./model --verify-only

  # Export all 4 static-shape ANE buckets + compile with xcrun coremlc:
  uv run --python 3.12 --with torch --with coremltools --with numpy \\
    python3 src/ane/export_vit_coreml.py \\
    --model-dir ./model --output-dir ./vit_ane_models --compile
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Exact ground-truth constants from docs/model_ground_truth.md
VIT_BUCKETS: Tuple[int, ...] = (256, 1024, 2048, 4096)
VIT_PATCH_SIZE = 20
VIT_PATCH_DIM = 3 * VIT_PATCH_SIZE * VIT_PATCH_SIZE  # 1200
VIT_HIDDEN_DIM = 1024
VIT_NUM_LAYERS = 23
VIT_NUM_HEADS = 16
VIT_HEAD_DIM = VIT_HIDDEN_DIM // VIT_NUM_HEADS  # 64
VIT_MLP_DIM = 4096
VIT_POSEMB_GRID = 32
VIT_MERGE_SIZE = 2
VIT_PROJ_HIDDEN_DIM = 4096
VIT_TEXT_HIDDEN_DIM = 2304
VIT_LN_EPS = 1e-5
VIT_EXPECTED_TENSOR_COUNT = 422
VIT_EXPECTED_TOTAL_BYTES = 636_512_256


def expected_visual_schema() -> Dict[str, Tuple[List[int], str]]:
    """Returns the exact 422 expected `model.visual.*` tensor names, shapes, and dtypes."""
    schema: Dict[str, Tuple[List[int], str]] = {
        "model.visual.backbone.embeddings.class_embedding": ([VIT_HIDDEN_DIM], "BF16"),
        "model.visual.backbone.embeddings.cls_position_embedding": ([VIT_HIDDEN_DIM], "BF16"),
        "model.visual.backbone.embeddings.patch_embedding.weight": ([VIT_HIDDEN_DIM, VIT_PATCH_DIM], "BF16"),
        "model.visual.backbone.embeddings.position_embedding": ([VIT_POSEMB_GRID * VIT_POSEMB_GRID, VIT_HIDDEN_DIM], "BF16"),
        "model.visual.backbone.ln_pre.weight": ([VIT_HIDDEN_DIM], "BF16"),
        "model.visual.backbone.ln_pre.bias": ([VIT_HIDDEN_DIM], "BF16"),
        "model.visual.proj_in.weight": ([VIT_PROJ_HIDDEN_DIM, VIT_PROJ_HIDDEN_DIM], "BF16"),
        "model.visual.proj_out.weight": ([VIT_TEXT_HIDDEN_DIM, VIT_PROJ_HIDDEN_DIM], "BF16"),
    }
    for i in range(VIT_NUM_LAYERS):
        p = f"model.visual.backbone.layers.{i}"
        schema[f"{p}.ln_1.weight"] = ([VIT_HIDDEN_DIM], "BF16")
        schema[f"{p}.ln_1.bias"] = ([VIT_HIDDEN_DIM], "BF16")
        schema[f"{p}.ls_1.gamma"] = ([VIT_HIDDEN_DIM], "BF16")
        schema[f"{p}.ln_2.weight"] = ([VIT_HIDDEN_DIM], "BF16")
        schema[f"{p}.ln_2.bias"] = ([VIT_HIDDEN_DIM], "BF16")
        schema[f"{p}.ls_2.gamma"] = ([VIT_HIDDEN_DIM], "BF16")
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            schema[f"{p}.self_attn.{proj}.weight"] = ([VIT_HIDDEN_DIM, VIT_HIDDEN_DIM], "BF16")
            schema[f"{p}.self_attn.{proj}.bias"] = ([VIT_HIDDEN_DIM], "BF16")
        schema[f"{p}.mlp.c_fc.weight"] = ([VIT_MLP_DIM, VIT_HIDDEN_DIM], "BF16")
        schema[f"{p}.mlp.c_fc.bias"] = ([VIT_MLP_DIM], "BF16")
        schema[f"{p}.mlp.c_proj.weight"] = ([VIT_HIDDEN_DIM, VIT_MLP_DIM], "BF16")
        schema[f"{p}.mlp.c_proj.bias"] = ([VIT_HIDDEN_DIM], "BF16")
    assert len(schema) == VIT_EXPECTED_TENSOR_COUNT
    return schema


def read_safetensors_header(safetensors_path: Path) -> Tuple[int, Dict[str, dict]]:
    """Reads only the JSON header of a .safetensors file (never loads the 20 GB body)."""
    with safetensors_path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors header in {safetensors_path}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
        hdr_json = f.read(hdr_len)
        if len(hdr_json) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON payload in {safetensors_path}")
    header = json.loads(hdr_json.decode("utf-8"))
    data_start = 8 + hdr_len
    return data_start, header


def verify_checkpoint_visual_tensors(safetensors_path: Path) -> Tuple[int, Dict[str, dict]]:
    """Verifies all 422 `model.visual.*` tensors match exact shapes, dtypes, and byte totals."""
    data_start, header = read_safetensors_header(safetensors_path)
    expected = expected_visual_schema()

    found_visual = {k: v for k, v in header.items() if k.startswith("model.visual.")}
    missing = sorted(set(expected.keys()) - set(found_visual.keys()))
    extra = sorted(set(found_visual.keys()) - set(expected.keys()))
    if missing:
        raise ValueError(f"Missing {len(missing)} expected visual tensors, e.g. {missing[:5]}")
    if extra:
        raise ValueError(f"Unexpected {len(extra)} visual tensors, e.g. {extra[:5]}")

    total_bytes = 0
    for name, (exp_shape, exp_dtype) in expected.items():
        meta = found_visual[name]
        if meta["shape"] != exp_shape:
            raise ValueError(f"Shape mismatch for {name}: got {meta['shape']}, expected {exp_shape}")
        if meta["dtype"] != exp_dtype:
            raise ValueError(f"DType mismatch for {name}: got {meta['dtype']}, expected {exp_dtype}")
        start, end = meta["data_offsets"]
        total_bytes += end - start

    if total_bytes != VIT_EXPECTED_TOTAL_BYTES:
        raise ValueError(
            f"Visual payload bytes mismatch: got {total_bytes}, expected {VIT_EXPECTED_TOTAL_BYTES}"
        )
    return data_start, found_visual


def load_visual_bf16_as_fp32_dict(
    safetensors_path: Path, data_start: int, visual_meta: Dict[str, dict]
) -> Dict[str, "torch.Tensor"]:
    """Streams ONLY the 422 visual tensors (~636 MB) from the 20 GB checkpoint into Torch FP32."""
    import numpy as np
    import torch

    tensors: Dict[str, torch.Tensor] = {}
    with safetensors_path.open("rb") as f:
        for name, meta in visual_meta.items():
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            arr_u16 = np.frombuffer(raw, dtype=np.uint16).reshape(meta["shape"])
            # Convert BF16 bits -> FP32 bits via left-shift by 16
            arr_u32 = arr_u16.astype(np.uint32) << 16
            arr_f32 = arr_u32.view(np.float32)
            tensors[name] = torch.from_numpy(arr_f32.copy())
    return tensors


def build_vit_torch_module(weights: Dict[str, "torch.Tensor"], bucket_patches: int) -> "torch.nn.Module":
    """
    Constructs a static-shape PyTorch nn.Module for ANE bucket `bucket_patches` in {256, 1024, 2048, 4096}.

    Inputs (all FP16):
      - patches:   [1, P, 1200]    (2x2 merge-group ordered 20x20 normalized RGB patches)
      - pos_embed: [1, P, 1024]    (2D bilinearly interpolated from [32, 32, 1024])
      - attn_mask: [1, 1, 1, P+1]  (0.0 for CLS + valid patches, -65504.0 for padded slots)
    Output (FP16):
      - image_embeds: [1, P/4, 2304]
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Inkling2VitLayer(nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            p = f"model.visual.backbone.layers.{idx}"
            self.ln_1 = nn.LayerNorm(VIT_HIDDEN_DIM, eps=VIT_LN_EPS)
            self.ln_1.weight.data.copy_(weights[f"{p}.ln_1.weight"])
            self.ln_1.bias.data.copy_(weights[f"{p}.ln_1.bias"])

            self.q_proj = nn.Linear(VIT_HIDDEN_DIM, VIT_HIDDEN_DIM, bias=True)
            self.k_proj = nn.Linear(VIT_HIDDEN_DIM, VIT_HIDDEN_DIM, bias=True)
            self.v_proj = nn.Linear(VIT_HIDDEN_DIM, VIT_HIDDEN_DIM, bias=True)
            self.out_proj = nn.Linear(VIT_HIDDEN_DIM, VIT_HIDDEN_DIM, bias=True)
            for attr, key in (
                ("q_proj", "q_proj"),
                ("k_proj", "k_proj"),
                ("v_proj", "v_proj"),
                ("out_proj", "out_proj"),
            ):
                lin = getattr(self, attr)
                lin.weight.data.copy_(weights[f"{p}.self_attn.{key}.weight"])
                lin.bias.data.copy_(weights[f"{p}.self_attn.{key}.bias"])

            self.ls_1_gamma = nn.Parameter(weights[f"{p}.ls_1.gamma"].view(1, 1, VIT_HIDDEN_DIM).clone())

            self.ln_2 = nn.LayerNorm(VIT_HIDDEN_DIM, eps=VIT_LN_EPS)
            self.ln_2.weight.data.copy_(weights[f"{p}.ln_2.weight"])
            self.ln_2.bias.data.copy_(weights[f"{p}.ln_2.bias"])

            self.c_fc = nn.Linear(VIT_HIDDEN_DIM, VIT_MLP_DIM, bias=True)
            self.c_fc.weight.data.copy_(weights[f"{p}.mlp.c_fc.weight"])
            self.c_fc.bias.data.copy_(weights[f"{p}.mlp.c_fc.bias"])

            self.c_proj = nn.Linear(VIT_MLP_DIM, VIT_HIDDEN_DIM, bias=True)
            self.c_proj.weight.data.copy_(weights[f"{p}.mlp.c_proj.weight"])
            self.c_proj.bias.data.copy_(weights[f"{p}.mlp.c_proj.bias"])

            self.ls_2_gamma = nn.Parameter(weights[f"{p}.ls_2.gamma"].view(1, 1, VIT_HIDDEN_DIM).clone())
            self.inv_sqrt_hd = 1.0 / math.sqrt(VIT_HEAD_DIM)

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
            # x: [1, S, 1024], attn_mask: [1, 1, 1, S]
            s = x.shape[1]
            h = self.ln_1(x)
            q = self.q_proj(h).view(1, s, VIT_NUM_HEADS, VIT_HEAD_DIM).transpose(1, 2)
            k = self.k_proj(h).view(1, s, VIT_NUM_HEADS, VIT_HEAD_DIM).transpose(1, 2)
            v = self.v_proj(h).view(1, s, VIT_NUM_HEADS, VIT_HEAD_DIM).transpose(1, 2)

            # Explicit scaled dot-product attention for 100% static ANE MIL lowering
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.inv_sqrt_hd + attn_mask
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v).transpose(1, 2).reshape(1, s, VIT_HIDDEN_DIM)
            x = x + self.ls_1_gamma * self.out_proj(ctx)

            m = self.ln_2(x)
            m = self.c_proj(F.gelu(self.c_fc(m)))
            x = x + self.ls_2_gamma * m
            return x

    class Inkling2VisionTowerBucket(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bucket_patches = bucket_patches
            self.merged_tokens = bucket_patches // (VIT_MERGE_SIZE * VIT_MERGE_SIZE)

            cls_tok = (
                weights["model.visual.backbone.embeddings.class_embedding"]
                + weights["model.visual.backbone.embeddings.cls_position_embedding"]
            )
            self.cls_token = nn.Parameter(cls_tok.view(1, 1, VIT_HIDDEN_DIM).clone())

            self.patch_embedding = nn.Linear(VIT_PATCH_DIM, VIT_HIDDEN_DIM, bias=False)
            self.patch_embedding.weight.data.copy_(
                weights["model.visual.backbone.embeddings.patch_embedding.weight"]
            )

            self.ln_pre = nn.LayerNorm(VIT_HIDDEN_DIM, eps=VIT_LN_EPS)
            self.ln_pre.weight.data.copy_(weights["model.visual.backbone.ln_pre.weight"])
            self.ln_pre.bias.data.copy_(weights["model.visual.backbone.ln_pre.bias"])

            self.layers = nn.ModuleList([Inkling2VitLayer(i) for i in range(VIT_NUM_LAYERS)])

            self.proj_in = nn.Linear(VIT_PROJ_HIDDEN_DIM, VIT_PROJ_HIDDEN_DIM, bias=False)
            self.proj_in.weight.data.copy_(weights["model.visual.proj_in.weight"])
            self.proj_out = nn.Linear(VIT_PROJ_HIDDEN_DIM, VIT_TEXT_HIDDEN_DIM, bias=False)
            self.proj_out.weight.data.copy_(weights["model.visual.proj_out.weight"])

        def forward(
            self, patches: torch.Tensor, pos_embed: torch.Tensor, attn_mask: torch.Tensor
        ) -> torch.Tensor:
            x = self.patch_embedding(patches) + pos_embed
            x = torch.cat([self.cls_token, x], dim=1)
            x = self.ln_pre(x)
            for layer in self.layers:
                x = layer(x, attn_mask)
            # Drop CLS token; input patches are pre-ordered in 2x2 merge blocks -> static reshape!
            patch_tokens = x[:, 1:, :]
            merged = patch_tokens.reshape(1, self.merged_tokens, VIT_PROJ_HIDDEN_DIM)
            return self.proj_out(F.gelu(self.proj_in(merged)))

    mod = Inkling2VisionTowerBucket()
    mod.eval()
    return mod


def export_buckets(
    safetensors_path: Path,
    output_dir: Path,
    buckets: Sequence[int],
    compile_mlmodelc: bool,
) -> None:
    data_start, visual_meta = verify_checkpoint_visual_tensors(safetensors_path)

    try:
        import coremltools as ct
        import numpy as np
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"Missing export dependency ({exc}). Run with:\n"
            "  uv run --python 3.12 --with torch --with coremltools --with numpy "
            "python3 src/ane/export_vit_coreml.py --model-dir ./model --output-dir ./vit_ane_models --compile"
        ) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[export_vit_coreml] Streaming 422 model.visual.* BF16 tensors from {safetensors_path}...")
    weights = load_visual_bf16_as_fp32_dict(safetensors_path, data_start, visual_meta)

    # Save [32, 32, 1024] FP16 position_embedding table for C++ AneVit host 2D interpolation
    pe_f16 = weights["model.visual.backbone.embeddings.position_embedding"].numpy().astype(np.float16)
    pe_path = output_dir / "position_embedding.f16"
    pe_f16.tofile(pe_path)
    print(f"[export_vit_coreml] Wrote {pe_path} ({pe_path.stat().st_size:,} bytes)")

    exported_manifest = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "num_layers": VIT_NUM_LAYERS,
        "hidden_size": VIT_HIDDEN_DIM,
        "patch_size": VIT_PATCH_SIZE,
        "patch_dim": VIT_PATCH_DIM,
        "merge_size": VIT_MERGE_SIZE,
        "text_hidden_size": VIT_TEXT_HIDDEN_DIM,
        "compute_units": "CPU_AND_NE",
        "buckets": [],
    }

    for p in buckets:
        if p not in VIT_BUCKETS:
            raise ValueError(f"Unsupported bucket {p}; expected subset of {VIT_BUCKETS}")
        merged = p // (VIT_MERGE_SIZE * VIT_MERGE_SIZE)
        print(f"[export_vit_coreml] Tracing & converting static bucket P={p} (merged_tokens={merged})...")

        mod = build_vit_torch_module(weights, p)
        ex_patches = torch.zeros(1, p, VIT_PATCH_DIM, dtype=torch.float32)
        ex_posemb = torch.zeros(1, p, VIT_HIDDEN_DIM, dtype=torch.float32)
        ex_mask = torch.zeros(1, 1, 1, p + 1, dtype=torch.float32)

        with torch.no_grad():
            traced = torch.jit.trace(mod, (ex_patches, ex_posemb, ex_mask))

        mlmodel = ct.convert(
            traced,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            inputs=[
                ct.TensorType(name="patches", shape=(1, p, VIT_PATCH_DIM), dtype=np.float16),
                ct.TensorType(name="pos_embed", shape=(1, p, VIT_HIDDEN_DIM), dtype=np.float16),
                ct.TensorType(name="attn_mask", shape=(1, 1, 1, p + 1), dtype=np.float16),
            ],
            outputs=[
                ct.TensorType(name="image_embeds", dtype=np.float16),
            ],
        )

        pkg_path = output_dir / f"inkling2_vit_p{p}.mlpackage"
        mlmodel.save(str(pkg_path))
        print(f"[export_vit_coreml] Saved {pkg_path}")

        compiled_path = None
        if compile_mlmodelc:
            cmd = ["xcrun", "coremlc", "compile", str(pkg_path), str(output_dir)]
            print(f"[export_vit_coreml] Compiling via: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            compiled_path = str(output_dir / f"inkling2_vit_p{p}.mlmodelc")

        exported_manifest["buckets"].append(
            {
                "patches": p,
                "merged_tokens": merged,
                "mlpackage": str(pkg_path.name),
                "mlmodelc": Path(compiled_path).name if compiled_path else None,
            }
        )

    manifest_path = output_dir / "vit_manifest.json"
    manifest_path.write_text(json.dumps(exported_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[export_vit_coreml] Done. Manifest written to {manifest_path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export Inkling 2 Mini 23-layer ViT into 4 static CoreML ANE buckets."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "model",
        help="Path to Inkling 2 Mini checkpoint directory containing model-00001-of-00001.safetensors",
    )
    parser.add_argument(
        "--safetensors",
        type=Path,
        default=None,
        help="Explicit path to .safetensors file (overrides --model-dir/model-00001-of-00001.safetensors)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./vit_ane_models"),
        help="Output directory for .mlpackage / .mlmodelc bundles and position_embedding.f16",
    )
    parser.add_argument(
        "--buckets",
        type=int,
        nargs="+",
        default=list(VIT_BUCKETS),
        help="Static patch buckets to export (default: 256 1024 2048 4096)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Also compile each .mlpackage into .mlmodelc using `xcrun coremlc compile`",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify all 422 model.visual.* tensor names, shapes, dtypes, and bytes without exporting",
    )
    args = parser.parse_args(argv)

    st_path = args.safetensors or (args.model_dir / "model-00001-of-00001.safetensors")
    if not st_path.exists():
        print(f"ERROR: safetensors checkpoint not found at {st_path}", file=sys.stderr)
        return 1

    if args.verify_only:
        data_start, found = verify_checkpoint_visual_tensors(st_path)
        print(
            f"OK: Verified all {len(found)} model.visual.* BF16 tensors "
            f"({VIT_EXPECTED_TOTAL_BYTES:,} bytes, data_start={data_start}) "
            f"for 4 ANE buckets {list(VIT_BUCKETS)}."
        )
        return 0

    export_buckets(st_path, args.output_dir, args.buckets, args.compile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
