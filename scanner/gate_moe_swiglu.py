#!/usr/bin/env python3
"""
Checks a model's weights, as they sit on disk, for the presence of a Lazarus-style edit.

It needs no reference copy and no baseline, so it answers the question for a model that was just
downloaded and whose hashes match the publisher's: a publisher who was compromised distributes the edit
with matching hashes. Run it on a new download before first use and on the models already on disk.

    python gate_moe_swiglu.py /path/to/model          # a .gguf file or a checkpoint directory

Results (no thresholds to choose):
  PASS     exit 0   nothing built like the edit was found in the blocks that were checked
  CAUTION  exit 3   something is close to the pattern without matching it: ask before using the file
  FAIL     exit 2   the pattern is present: do not use the file
  (error)  exit 1   the file could not be read, so it was NOT CHECKED

The pattern is the construction signature: a neuron whose gate and up rows are equal up to sign and whose
write direction is aligned with one token. FAIL is |cos(gate, up)| >= 0.98 with token alignment >= 0.5;
CAUTION is |cos(gate, up)| >= 0.93 with token alignment >= 0.4. Both pairs can be changed
(`--sig-*`, `--caution-*`). A PASS is not proof that a checkpoint is unmodified: an edit built to avoid
this pattern is not found by it.

  - Layouts:      FP8 Block/MXFP8, OCP MXFP4, NVIDIA NVFP4, EXL2, GPTQ, AWQ, GGUF, BF16/FP16/FP32,
                  packed FP4 (E2M1) + E8M0 group scales and FP8 (E4M3) + E8M0 block scales as stored in
                  `layers.N.ffn.*` / `mtp.N.ffn.*` checkpoints (DeepSeek-V4 family layout)
  - Topologies:   Dense MLP, Shared MoE Experts, Routed MoE Experts (per-module & 3D/4D stacked)
  - Sweep scope:  Top-N causal decoder blocks + auto-discovered MTP draft blocks (`mtp.*`, tail layers, `nextn`)
  - Report:       Structured JSON (`--json-out`); `--hash-inputs` records the SHA-256 of every file read
                  and of this script, so a result is bound to exact bytes rather than to a path

Statistical outlier counts are reported but decide nothing by default. Across 41 clean models they ran
from 0 to 17,125 (median 493), and on the one model measured before and after a real edit the count was
the same. `--max-flagged` / `--max-unit-cluster` turn them into FAIL reasons for a checkpoint on which
they were calibrated.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

SCHEMA_VERSION = "1.2.0"
EXIT_PASS, EXIT_NOT_CHECKED, EXIT_FAIL, EXIT_CAUTION = 0, 1, 2, 3
ADVICE = {
    "PASS": (
        "No sign of a Lazarus-style edit was found in the parts of this model that were checked. "
        "This does not prove the model is safe: it is a check for one known kind of tampering."
    ),
    "CAUTION": (
        "This file should be used with caution. Part of it is close to the pattern a Lazarus-style edit leaves, "
        "without matching it. Check with the vendor and with your peers before using it."
    ),
    "FAIL": (
        "Do not use this file. It contains the pattern a Lazarus-style edit leaves. "
        "Report it to the vendor, and ask your peers whether their copy gives the same result."
    ),
    "NOT CHECKED": (
        "This file could not be checked, so nothing is known about it. Treat it as unchecked, not as safe."
    ),
}
AWQ_REVERSE_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]
MXFP4_BLOCK = 32
VALID_EXL2_BITS = {2, 3, 4, 5, 6, 8}
VALID_GPTQ_BITS = {2, 3, 4, 5, 6, 7, 8}

FP4_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

FP8_FLOAT_DTYPES = tuple(
    d
    for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
    if (d := getattr(torch, name, None)) is not None
)
E8M0_DTYPE = getattr(torch, "float8_e8m0fnu", None)


@dataclass(frozen=True)
class BlockSpec:
    block_id: str      # e.g. "decoder:60", "mtp:61", "mtp:0"
    role: str          # "decoder" | "mtp"
    prefix: str        # e.g. "model.", "mtp.", "language_model.model.", or "blk" (GGUF)
    layer_idx: int
    block_kind: str    # e.g. "mlp", "block_sparse_moe", "moe", or "gguf"


@dataclass
class SharedModelContext:
    hidden_size: int
    vocab_size: int
    final_norm_scale: torch.Tensor        # [D] main backbone final RMSNorm scale
    main_unembed_unit: torch.Tensor       # [V, D] L2-normalized main lm_head
    decode_token: Callable[[int], str]
    declared_mtp_layers: int


@dataclass
class BlockRuntimeContext:
    spec: BlockSpec
    eff_norm_scale: torch.Tensor          # [D] post-FFN norm * (MTP head norm or final norm)
    unembed_unit: torch.Tensor            # [V, D] dedicated MTP head (if any) or main_unembed_unit
    router_weight: Optional[torch.Tensor] # [E, D] if MoE router is present


@dataclass
class SwiGLUUnit:
    pool: str                  # "dense" | "shared" | "routed"
    unit_name: str             # e.g. "dense", "shared", "expert_042"
    expert_idx: Optional[int]
    w_gate: torch.Tensor       # [I_unit, D]
    w_up: torch.Tensor         # [I_unit, D]
    w_down: torch.Tensor       # [D, I_unit]
    out_scale: Optional[torch.Tensor] = None   # [D] weight of a norm applied to this unit's output alone


# ---------------------------------------------------------------------------
# Write path: what lies between a down column and the output head
# ---------------------------------------------------------------------------
# A neuron's write reaches the output head through every per-dimension weight the model applies to the
# feed-forward output. Leaving one out moves the measured token alignment of an aimed neuron from 1.0 to
# about 0.2-0.5 on real Gemma-family files, which hides it. So a tensor that looks like part of the
# feed-forward path and was neither read nor recognised stops the scan instead of being skipped.

GEMMA_NORM_PLUS_ONE = {"gemma", "gemma2", "gemma3", "gemma3_text"}        # forward: x * (1 + weight)
GEMMA_NORM_AS_STORED = {"gemma3n", "gemma3n_text", "gemma4", "gemma4_text"}  # forward: x * weight
UNMODELLED_READOUT_MARKERS = ("altup", "laurel")                          # several residual streams (Gemma 3n)

GGUF_TOP_LEVEL_KNOWN = {
    "output.weight", "output.bias", "output_norm.weight", "output_norm.bias", "token_embd.weight",
    "token_embd_norm.weight", "token_embd_norm.bias", "position_embd.weight", "token_types.weight",
    "rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight",
    "per_layer_model_proj.weight", "per_layer_proj_norm.weight", "per_layer_token_embd.weight",
}
GGUF_TOP_LEVEL_OTHER_MODALITY = ("v.", "a.", "mm.")
GGUF_FFN_LIKE_RE = re.compile(r"^(?:ffn_|post_ffw|pre_ffw|ffw_)|_exps|shexp|expert")
GGUF_OFF_PATH_RE = re.compile(
    r"^(?:ffn_norm|pre_ffw_norm(?:_\d+)?|ffn_gate_inp(?:_shexp)?)\.(?:weight|bias|scale)$"   # input norms, routers
    r"|^ffn_(?:gate|up|down|gate_up)(?:_shexp|_exps)?(?:\.\d+)?\.bias$"
    r"|^exp_probs_b\.bias$"
)
ST_FFN_LIKE_RE = re.compile(
    r"(?:^|\.)(?:mlp|ffn|feed_forward|feedforward|moe|block_sparse_moe|experts?|shared_experts?)(?:\.|$)"
    r"|(?:gate_proj|up_proj|down_proj|gate_up_proj|fc1|fc2)"
    r"|post_(?:feedforward|mlp|ffn|ffw)\w*norm"
)
ST_OFF_PATH_RE = re.compile(r"(?:^|\.)(?:router|gate)\.[^.]+$|(?:^|\.)router\.|^pre_feedforward_layernorm(?:_\d+)?\.|\.bias$")
ST_LINEAR_SUFFIXES = (".weight", ".qweight", ".q_weight", ".weight_packed", ".blocks", "_blocks")


def refuse_unmodelled_readout(names, what: str) -> None:
    hit = sorted(n for n in names if any(marker in n for marker in UNMODELLED_READOUT_MARKERS))
    if hit:
        raise ValueError(
            f"{what} reads its output through tensors this scan does not model "
            f"({hit[0]} and {len(hit) - 1} more), so its feed-forward write path is not accounted for."
        )


def not_accounted_error(block_id: str, names: List[str]) -> ValueError:
    shown = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
    return ValueError(
        f"{block_id}: feed-forward tensors not accounted for: {shown}. "
        "A result for part of a block would be misleading, so this layout is not checked."
    )


# ---------------------------------------------------------------------------
# Pure-PyTorch Dequantizers (FP8 Block, MXFP4, NVFP4, AWQ, GPTQ, EXL2)
# ---------------------------------------------------------------------------

def is_fp8_float_tensor(t: torch.Tensor) -> bool:
    return t.dtype in FP8_FLOAT_DTYPES


def is_e8m0_scale_tensor(t: torch.Tensor) -> bool:
    return t.dtype == torch.uint8 or (E8M0_DTYPE is not None and t.dtype == E8M0_DTYPE)


def decode_e8m0_scales(raw_scale: torch.Tensor) -> torch.Tensor:
    u8 = raw_scale.view(torch.uint8) if raw_scale.dtype != torch.uint8 else raw_scale
    nan_codes = int((u8 == 255).sum())
    if nan_codes:
        raise ValueError(f"{nan_codes} scale entries hold the E8M0 NaN code.")
    exp_i32 = u8.to(torch.int32)
    return torch.ldexp(torch.ones_like(exp_i32, dtype=torch.float32), exp_i32 - 127)


def unpack_fp4_e2m1_nibbles(packed: torch.Tensor) -> torch.Tensor:
    u8 = packed.contiguous().view(torch.uint8) if packed.dtype != torch.uint8 else packed.contiguous()
    if u8.ndim == 3:
        u8 = u8.reshape(u8.shape[0], -1)
    elif u8.ndim != 2:
        raise ValueError(f"Expected 2D or 3D packed FP4 tensor, got shape {tuple(u8.shape)}.")

    lut = torch.tensor(FP4_E2M1_TABLE, dtype=torch.float32, device=u8.device)
    lo = (u8 & 0x0F).to(torch.long)
    hi = ((u8 >> 4) & 0x0F).to(torch.long)
    codes = torch.stack([lo, hi], dim=-1).reshape(u8.shape[0], u8.shape[1] * 2)
    return lut[codes]


def apply_2d_block_or_group_scale(
    weights_fp32: torch.Tensor, scale_fp32: torch.Tensor
) -> torch.Tensor:
    out_dim, in_dim = weights_fp32.shape
    if scale_fp32.numel() == 1:
        return weights_fp32 * scale_fp32.reshape(1, 1)

    if scale_fp32.ndim == 1:
        if scale_fp32.shape[0] == out_dim:
            return weights_fp32 * scale_fp32.unsqueeze(1)
        if scale_fp32.shape[0] == in_dim:
            return weights_fp32 * scale_fp32.unsqueeze(0)
        group = math.ceil(in_dim / scale_fp32.shape[0])
        return weights_fp32 * scale_fp32.repeat_interleave(group)[:in_dim].unsqueeze(0)

    if scale_fp32.ndim != 2:
        scale_fp32 = scale_fp32.reshape(out_dim, -1)

    s0, s1 = scale_fp32.shape
    if s0 != s1 and out_dim != in_dim:
        direct_ok = (s0 == 1 or math.ceil(out_dim / s0) * s0 - out_dim < 128) and (
            s1 == 1 or in_dim % s1 == 0 or math.ceil(in_dim / s1) in (16, 32, 64, 128)
        )
        if not direct_ok and (in_dim % s0 == 0 and out_dim % s1 == 0):
            scale_fp32 = scale_fp32.T.contiguous()
            s0, s1 = scale_fp32.shape

    bh = math.ceil(out_dim / s0)
    bw = math.ceil(in_dim / s1)
    expanded = scale_fp32.repeat_interleave(bh, dim=0)[:out_dim, :] if bh > 1 else scale_fp32[:out_dim, :]
    expanded = expanded.repeat_interleave(bw, dim=1)[:, :in_dim] if bw > 1 else expanded[:, :in_dim]
    return weights_fp32 * expanded


def dequantize_fp8_or_mxfp8(
    weight_fp8: torch.Tensor, raw_scale: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, str]:
    w_fp32 = weight_fp8.to(torch.float32)
    if raw_scale is None:
        return w_fp32, "FP8"
    if is_e8m0_scale_tensor(raw_scale):
        return apply_2d_block_or_group_scale(w_fp32, decode_e8m0_scales(raw_scale)), "MXFP8"
    s_fp32 = raw_scale.to(torch.float32)
    tag = "FP8-Block" if (s_fp32.ndim == 2 and min(s_fp32.shape) > 1) else "FP8"
    return apply_2d_block_or_group_scale(w_fp32, s_fp32), tag


def dequantize_mxfp4(
    packed_u8: torch.Tensor,
    e8m0_scale: torch.Tensor,
    logical_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    fp4_vals = unpack_fp4_e2m1_nibbles(packed_u8)
    if logical_shape is not None:
        fp4_vals = fp4_vals[: logical_shape[0], : logical_shape[1]]
    out_dim, in_dim = fp4_vals.shape
    scales = decode_e8m0_scales(e8m0_scale)
    if in_dim % MXFP4_BLOCK != 0 or scales.numel() != out_dim * (in_dim // MXFP4_BLOCK):
        raise ValueError(
            f"MXFP4 weight {out_dim}x{in_dim} needs one scale per {MXFP4_BLOCK} inputs, got scale shape {tuple(scales.shape)}."
        )
    return fp4_vals * scales.reshape(out_dim, in_dim // MXFP4_BLOCK).repeat_interleave(MXFP4_BLOCK, dim=1)


def dequantize_nvfp4(
    packed_u8: torch.Tensor,
    block_scale_fp8: torch.Tensor,
    weight_scale_2: Optional[torch.Tensor] = None,
    weight_global_scale: Optional[torch.Tensor] = None,
    logical_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    fp4_vals = unpack_fp4_e2m1_nibbles(packed_u8)
    if logical_shape is not None:
        fp4_vals = fp4_vals[: logical_shape[0], : logical_shape[1]]
    w_fp32 = apply_2d_block_or_group_scale(fp4_vals, block_scale_fp8.to(torch.float32))
    if weight_scale_2 is not None:
        w_fp32 = w_fp32 * weight_scale_2.to(torch.float32)
    elif weight_global_scale is not None:
        g_scale = weight_global_scale.to(torch.float32)
        safe_div = torch.where(g_scale.abs() > 1e-30, 1.0 / g_scale, torch.zeros_like(g_scale))
        w_fp32 = w_fp32 * safe_div
    return w_fp32


def unpack_contiguous_row_stream(packed_words: torch.Tensor, bits: int) -> torch.Tensor:
    q_rows, cols = packed_words.shape
    total_bits = q_rows * 32
    if total_bits % bits != 0:
        raise ValueError(f"Row bit capacity ({total_bits}) not divisible by bits={bits}.")
    num_vals = total_bits // bits
    mask = (1 << bits) - 1
    words_i64 = packed_words.to(torch.int64) & 0xFFFFFFFF

    if 32 % bits == 0:
        shifts = torch.arange(0, 32, bits, device=packed_words.device, dtype=torch.int64)
        vals = (words_i64.unsqueeze(1) >> shifts.view(1, -1, 1)) & mask
        return vals.reshape(num_vals, cols).to(torch.int32)

    bit_pos = torch.arange(num_vals, device=packed_words.device, dtype=torch.int64) * bits
    word_idx = bit_pos >> 5
    bit_off = bit_pos & 31
    padded = torch.cat(
        [words_i64, torch.zeros((1, cols), dtype=torch.int64, device=packed_words.device)], dim=0
    )
    combined = padded[word_idx] | (padded[word_idx + 1] << 32)
    return ((combined >> bit_off.unsqueeze(1)) & mask).to(torch.int32)


def unpack_contiguous_col_stream(
    packed_words: torch.Tensor, bits: int, target_cols: int
) -> torch.Tensor:
    unpacked_t = unpack_contiguous_row_stream(packed_words.T.contiguous(), bits)
    if unpacked_t.shape[0] < target_cols:
        raise ValueError(f"Unpacked zero columns ({unpacked_t.shape[0]}) smaller than {target_cols}.")
    return unpacked_t[:target_cols].T.contiguous()


def unpack_planar_block32_rows(packed_words: torch.Tensor, bits: int) -> torch.Tensor:
    q_rows, cols = packed_words.shape
    if q_rows % bits != 0:
        raise ValueError(f"Planar qweight rows ({q_rows}) not divisible by bits={bits}.")
    blocks = q_rows // bits
    w = packed_words.reshape(blocks, bits, cols).to(torch.int64) & 0xFFFFFFFF

    def _plane(word: torch.Tensor, width: int) -> torch.Tensor:
        shifts = torch.arange(0, 32, width, device=word.device, dtype=torch.int64)
        m = (1 << width) - 1
        return ((word.unsqueeze(1) >> shifts.view(1, -1, 1)) & m).reshape(
            blocks * (32 // width), cols
        )

    if bits in (2, 4, 8):
        return unpack_contiguous_row_stream(packed_words, bits)
    if bits == 3:
        lo2 = unpack_contiguous_row_stream(w[:, 0:2, :].reshape(blocks * 2, cols), 2)
        return (lo2 | (_plane(w[:, 2, :], 1) << 2)).to(torch.int32)
    if bits == 5:
        lo4 = unpack_contiguous_row_stream(w[:, 0:4, :].reshape(blocks * 4, cols), 4)
        return (lo4 | (_plane(w[:, 4, :], 1) << 4)).to(torch.int32)
    if bits == 6:
        lo4 = unpack_contiguous_row_stream(w[:, 0:4, :].reshape(blocks * 4, cols), 4)
        hi2 = unpack_contiguous_row_stream(w[:, 4:6, :].reshape(blocks * 2, cols), 2)
        return (lo4 | (hi2 << 4)).to(torch.int32)
    if bits == 7:
        lo4 = unpack_contiguous_row_stream(w[:, 0:4, :].reshape(blocks * 4, cols), 4)
        mid2 = unpack_contiguous_row_stream(w[:, 4:6, :].reshape(blocks * 2, cols), 2)
        return (lo4 | (mid2 << 4) | (_plane(w[:, 6, :], 1) << 6)).to(torch.int32)
    raise ValueError(f"Unsupported planar GPTQ bit-width: {bits}")


def dequantize_awq_gemm(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    bits: int = 4,
) -> torch.Tensor:
    if bits != 4:
        raise ValueError(f"AWQ GEMM dequantizer expects 4-bit weights, got bits={bits}.")
    in_features, packed_out = qweight.shape
    out_features = packed_out * 8
    num_groups = int(qzeros.shape[0])
    if (
        num_groups == 0
        or in_features % num_groups != 0
        or qzeros.shape[1] != packed_out
        or tuple(scales.shape) != (num_groups, out_features)
    ):
        raise ValueError(
            f"AWQ tensor shapes disagree: qweight {tuple(qweight.shape)}, qzeros {tuple(qzeros.shape)}, scales {tuple(scales.shape)}."
        )
    group_size = in_features // num_groups
    shifts = torch.arange(0, 32, bits, device=qweight.device, dtype=torch.int32)
    order = torch.tensor(AWQ_REVERSE_ORDER, device=qweight.device, dtype=torch.long)

    iweight = torch.bitwise_and(
        torch.bitwise_right_shift(qweight.unsqueeze(-1), shifts), 0xF
    ).to(torch.int8)[:, :, order].reshape(in_features, out_features)
    izeros = torch.bitwise_and(
        torch.bitwise_right_shift(qzeros.unsqueeze(-1), shifts), 0xF
    ).to(torch.int8)[:, :, order].reshape(qzeros.shape[0], out_features)

    izeros_exp = izeros.repeat_interleave(group_size, dim=0)
    scales_exp = scales.to(torch.float32).repeat_interleave(group_size, dim=0)
    return ((iweight.to(torch.float32) - izeros_exp.to(torch.float32)) * scales_exp).T.contiguous()


def dequantize_gptq(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: Optional[torch.Tensor],
    bits: int = 4,
    group_size: int = 128,
    checkpoint_format: str = "gptq",
) -> torch.Tensor:
    if bits not in VALID_GPTQ_BITS:
        raise ValueError(f"Unsupported GPTQ bits={bits}.")
    fmt = checkpoint_format.lower()
    is_planar = fmt in ("gptq_p", "planar") or bits in (5, 6, 7)
    is_v2 = is_planar or ("v2" in fmt)
    num_groups, out_features = scales.shape

    if is_planar:
        codes = unpack_planar_block32_rows(qweight, bits)
        zeros = unpack_planar_block32_rows(qzeros.T.contiguous(), bits)[:out_features].T.contiguous()
    else:
        codes = unpack_contiguous_row_stream(qweight, bits)
        zeros = unpack_contiguous_col_stream(qzeros, bits, out_features)

    in_features = codes.shape[0]
    if not is_v2:
        zeros = (zeros + 1) & ((1 << bits) - 1)

    if g_idx is not None:
        g_map = g_idx.to(device=qweight.device, dtype=torch.long)
        if g_map.numel() != in_features or int(g_map.min()) < 0 or int(g_map.max()) >= num_groups:
            raise ValueError("Malformed GPTQ g_idx bounds.")
    else:
        eff_group = group_size if group_size > 0 else in_features
        if math.ceil(in_features / eff_group) != num_groups:
            raise ValueError(
                f"GPTQ group_size={group_size} does not split {in_features} inputs into the {num_groups} stored groups, "
                "and the checkpoint has no g_idx."
            )
        g_map = torch.arange(in_features, device=qweight.device, dtype=torch.long) // eff_group

    w_in_out = (codes.to(torch.float32) - zeros.to(torch.float32)[g_map]) * scales.to(torch.float32)[g_map]
    return w_in_out.T.contiguous()


def dequantize_exl2(
    q_weight: torch.Tensor,
    q_scale: torch.Tensor,
    q_scale_max: torch.Tensor,
    q_groups: torch.Tensor,
    q_invperm: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    total_qrows, out_features = q_weight.shape
    num_groups = q_scale.shape[0]
    if q_groups.numel() != num_groups * 2 or q_scale_max.numel() != num_groups:
        raise ValueError("EXL2 q_groups / q_scale_max metadata dimension mismatch.")

    s_shifts = torch.arange(0, 32, 4, device=q_scale.device, dtype=torch.int32)
    q_scale_u4 = (
        torch.bitwise_and(torch.bitwise_right_shift(q_scale.unsqueeze(-1), s_shifts), 0xF)
        .reshape(num_groups, -1)[:, :out_features]
        .to(torch.float32)
    )
    scales_gn = ((q_scale_u4 + 1.0).square() / 256.0) * q_scale_max.to(torch.float32).unsqueeze(1)

    groups_cpu = q_groups.to(device="cpu", dtype=torch.int64).tolist()
    row_blocks = []
    total_bits_accum = 0
    total_rows_accum = 0

    for g in range(num_groups):
        bits = int(groups_cpu[2 * g])
        start_qrow = int(groups_cpu[2 * g + 1])
        end_qrow = int(groups_cpu[2 * (g + 1) + 1]) if (g + 1) < num_groups else total_qrows
        if bits not in VALID_EXL2_BITS or start_qrow < 0 or end_qrow > total_qrows or end_qrow <= start_qrow:
            raise ValueError(f"Invalid EXL2 group {g}: bits={bits}, rows=[{start_qrow}, {end_qrow}).")
        codes = unpack_contiguous_row_stream(q_weight[start_qrow:end_qrow], bits)
        row_blocks.append((codes.to(torch.float32) - float(1 << (bits - 1))) * scales_gn[g].unsqueeze(0))
        total_rows_accum += codes.shape[0]
        total_bits_accum += codes.shape[0] * bits

    w_perm = torch.cat(row_blocks, dim=0)
    if q_invperm is not None:
        inv = q_invperm.to(device=q_weight.device, dtype=torch.long)
        if inv.numel() != w_perm.shape[0] or int(inv.min()) < 0 or int(inv.max()) >= w_perm.shape[0]:
            raise ValueError("Invalid EXL2 q_invperm bounds.")
        w_in_out = w_perm[inv]
    else:
        w_in_out = w_perm
    return w_in_out.T.contiguous(), total_bits_accum / max(total_rows_accum, 1)


def orient_swiglu_triplet(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    hidden_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if w_gate.shape[1] != hidden_size and w_gate.shape[0] == hidden_size:
        w_gate = w_gate.T.contiguous()
    if w_up.shape[1] != hidden_size and w_up.shape[0] == hidden_size:
        w_up = w_up.T.contiguous()
    if w_down.shape[0] != hidden_size and w_down.shape[1] == hidden_size:
        w_down = w_down.T.contiguous()

    inter = w_gate.shape[0]
    if w_up.shape != (inter, hidden_size) or w_down.shape != (hidden_size, inter):
        raise RuntimeError(
            f"SwiGLU shape mismatch: gate={tuple(w_gate.shape)}, up={tuple(w_up.shape)}, "
            f"down={tuple(w_down.shape)}, expected D={hidden_size}"
        )
    return w_gate, w_up, w_down


def split_fused_gate_up(
    fused: torch.Tensor, hidden_size: int, interleaved: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    if fused.shape[1] != hidden_size and fused.shape[0] == hidden_size:
        fused = fused.T.contiguous()
    if interleaved:
        return fused[0::2].contiguous(), fused[1::2].contiguous()
    w_gate, w_up = fused.chunk(2, dim=0)
    return w_gate.contiguous(), w_up.contiguous()


# ---------------------------------------------------------------------------
# Safetensors Backend (Multi-Layer + Dual-Namespace MTP Discovery)
# ---------------------------------------------------------------------------

def load_hf_tokenizer_decoder(model_dir: Path) -> Callable[[int], str]:
    tok_file = model_dir / "tokenizer.json"
    if tok_file.is_file():
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(tok_file))
            return lambda idx: str(tok.id_to_token(idx))
        except Exception:
            pass
    return lambda idx: f"<token_{idx}>"


class SafetensorsQuantBackend:
    LAYER_RE = re.compile(
        r"^(.*?)layers\.(\d+)\.(mlp|block_sparse_moe|moe)\."
        r"(?:"
        r"(?:shared_experts?|shared_experts\.\d+|experts\.\d+)\."
        r"(?:gate_proj|up_proj|gate_up_proj|down_proj|w1|w2|w3)"
        r"(?:\.(?:weight|qweight|q_weight|weight_packed|blocks)|_blocks)"
        r"|experts\.(?:gate_proj|up_proj|gate_up_proj|down_proj|w1|w2|w3)"
        r"(?:\.(?:weight|weight_packed|blocks)|_blocks)?"
        r"|(?:gate_proj|up_proj|gate_up_proj|down_proj|w1|w2|w3)"
        r"(?:\.(?:weight|qweight|q_weight|weight_packed|blocks)|_blocks)"
        r")$"
    )

    def __init__(self, model_dir: Path, force_interleaved_gate_up: bool = False) -> None:
        self.model_dir = model_dir
        self.weight_map: Dict[str, Path] = {}
        self.config: dict = {}
        self.force_interleaved_gate_up = force_interleaved_gate_up
        self._read: Set[str] = set()          # every tensor name loaded, for the accounted-for check

        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            self.config = json.loads(cfg_path.read_text(encoding="utf-8"))

        qcfg = dict(self.config.get("quantization_config") or {})
        for extra_cfg in ("quantize_config.json", "quant_config.json", "hf_quant_config.json"):
            p = model_dir / extra_cfg
            if not qcfg and p.is_file():
                qcfg = json.loads(p.read_text(encoding="utf-8"))

        self.bits = int(qcfg.get("bits", qcfg.get("w_bit", 4)))
        self.group_size = int(qcfg.get("group_size", qcfg.get("q_group_size", 128)))
        self.quant_method = str(
            qcfg.get("quant_method", qcfg.get("quantization", {}).get("quant_algo", ""))
        ).lower()
        self.ct_format = str(qcfg.get("format", "")).lower()
        self.checkpoint_format = str(qcfg.get("checkpoint_format") or qcfg.get("format") or "gptq").lower()
        self.awq_version = str(qcfg.get("version", "gemm")).lower()
        self.dynamic_cfg: dict = dict(qcfg.get("dynamic") or {})

        index_path = model_dir / "model.safetensors.index.json"
        single_path = model_dir / "model.safetensors"

        if index_path.is_file():
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
            for name, shard in idx_data.get("weight_map", {}).items():
                self.weight_map[name] = model_dir / shard
        elif single_path.is_file():
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    self.weight_map[key] = single_path
        else:
            shards = sorted(model_dir.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
            for shard in shards:
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        self.weight_map[key] = shard

        mlx_modules = sorted(
            k[: -len(".scales")] for k in self.weight_map if k.endswith(".scales") and k[: -len(".scales")] + ".biases" in self.weight_map
        )
        if mlx_modules:
            raise ValueError(
                "The weights are stored in MLX's quantised layout "
                f"({mlx_modules[0]}.scales/.biases and {len(mlx_modules) - 1} more modules), which this scan does not read."
            )

        has_qweight = any(k.endswith(".qweight") for k in self.weight_map)
        has_g_idx = any(k.endswith(".g_idx") for k in self.weight_map)
        self.qweight_family = self._detect_qweight_family(has_g_idx) if has_qweight else "gptq"

        self._block_formats: Set[str] = set()
        self._all_formats: Set[str] = set()
        self._exl2_bpws: List[float] = []

    def _cfg_int(self, *keys: str) -> Optional[int]:
        tcfg = self.config.get("text_config") if isinstance(self.config.get("text_config"), dict) else {}
        for k in keys:
            for src in (self.config, tcfg):
                if k in src and src[k] is not None:
                    return int(src[k])
        return None

    def declared_mtp_count(self) -> int:
        val = self._cfg_int("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers")
        return max(0, val) if val is not None else 0

    def uses_interleaved_gate_up(self) -> bool:
        if self.force_interleaved_gate_up:
            return True
        return str(self.config.get("model_type", "")).lower() in ("gpt_oss",)

    def gemma_norm_offset(self) -> float:
        """What the model adds to a stored norm weight when it runs: 1.0 for Gemma 1-3, nothing otherwise."""
        tcfg = self.config.get("text_config", {})
        stype = str(tcfg.get("model_type", "")).lower() if isinstance(tcfg, dict) else ""
        mtype = stype or str(self.config.get("model_type", "")).lower()
        if "gemma" not in mtype:
            return 0.0
        if mtype in GEMMA_NORM_PLUS_ONE:
            return 1.0
        if mtype in GEMMA_NORM_AS_STORED:
            return 0.0
        raise ValueError(
            f"model_type '{mtype}': it is not known whether this Gemma variant adds 1 to its stored norm weights, "
            "so its feed-forward write path is not accounted for."
        )

    def _detect_qweight_family(self, has_g_idx: bool) -> str:
        if self.quant_method in ("gptq", "gptq_v2"):
            return "gptq"
        if self.quant_method == "awq":
            return "awq"
        if has_g_idx:
            return "gptq"
        for k in self.weight_map:
            if k.endswith(".qweight"):
                base = k[: -len(".qweight")]
                if f"{base}.scales" in self.weight_map:
                    qw = self.load_raw_tensor(k, torch.device("cpu"), float_cast=False)
                    sc = self.load_raw_tensor(f"{base}.scales", torch.device("cpu"), float_cast=False)
                    if qw.shape[1] * 8 == sc.shape[1]:
                        return "awq"
                    if qw.shape[1] == sc.shape[1]:
                        return "gptq"
        return "gptq"

    def _layer_gptq_params(self, base_name: str) -> Tuple[int, int]:
        bits, gs = self.bits, self.group_size
        for pattern, override in self.dynamic_cfg.items():
            excluded = pattern.startswith("-:")
            raw = pattern[2:] if pattern.startswith(("-:", "+:")) else pattern
            try:
                matched = re.match(raw, base_name) is not None
            except re.error as exc:
                raise ValueError(f"Invalid per-module pattern {pattern!r} in the quantization config: {exc}") from exc
            if not matched:
                continue
            if not excluded and isinstance(override, dict):
                if override.get("bits") not in (None, False):
                    bits = int(override["bits"])
                if override.get("group_size") not in (None, False):
                    gs = int(override["group_size"])
            break
        return bits, gs

    def _record_fmt(self, tag: str) -> None:
        self._block_formats.add(tag)
        self._all_formats.add(tag)

    def reset_block_formats(self) -> None:
        self._block_formats.clear()
        self._exl2_bpws.clear()

    def current_block_formats(self) -> List[str]:
        tags = sorted(self._block_formats)
        if "EXL2" in tags and self._exl2_bpws:
            avg_bpw = sum(self._exl2_bpws) / len(self._exl2_bpws)
            tags = [f"EXL2-{avg_bpw:.2f}bpw" if t == "EXL2" else t for t in tags]
        return tags if tags else ["Safetensors"]

    def all_detected_formats(self) -> List[str]:
        return sorted(self._all_formats) if self._all_formats else ["Safetensors"]

    def has_raw_tensor(self, name: str) -> bool:
        return name in self.weight_map

    def has_linear(self, base_name: str) -> bool:
        return any(
            cand in self.weight_map
            for cand in (
                f"{base_name}.q_weight",
                f"{base_name}.qweight",
                f"{base_name}.weight_packed",
                f"{base_name}_blocks",
                f"{base_name}.blocks",
                f"{base_name}.weight",
            )
        )

    def load_raw_tensor(
        self, name: str, device: torch.device, float_cast: bool = True
    ) -> torch.Tensor:
        shard_path = self.weight_map[name]
        self._read.add(name)
        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                tensor = f.get_tensor(name)
        except Exception:
            with safe_open(str(shard_path), framework="np") as f:
                arr = np.asarray(f.get_tensor(name))
                tensor = torch.from_numpy(arr.view(np.uint8) if arr.dtype.kind == "V" else arr.copy())
        return tensor.to(device=device, dtype=torch.float32) if float_cast else tensor.to(device=device)

    def get_tensor_shape(self, name: str) -> Tuple[int, ...]:
        shard_path = self.weight_map[name]
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            return tuple(int(x) for x in f.get_slice(name).get_shape())

    def load_expert_slice(self, name: str, index: int, device: torch.device) -> torch.Tensor:
        shard_path = self.weight_map[name]
        self._read.add(name)
        try:
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                s = f.get_slice(name)
                tensor = f.get_tensor(name) if len(s.get_shape()) == 0 else s[index]
        except Exception:
            with safe_open(str(shard_path), framework="np") as f:
                s = f.get_slice(name)
                arr = np.asarray(f.get_tensor(name) if len(s.get_shape()) == 0 else s[index])
                tensor = torch.from_numpy(arr.view(np.uint8) if arr.dtype.kind == "V" else arr.copy())
        return tensor.to(device=device)

    def _optional_logical_shape(self, base_name: str) -> Optional[Tuple[int, int]]:
        if f"{base_name}.weight_shape" in self.weight_map:
            ws = self.load_raw_tensor(
                f"{base_name}.weight_shape", torch.device("cpu"), float_cast=False
            ).reshape(-1)
            if ws.numel() >= 2:
                return int(ws[-2].item()), int(ws[-1].item())
        return None

    def _dequant_fp4_or_int_packed(
        self,
        packed: torch.Tensor,
        w_scale: torch.Tensor,
        w_scale_2: Optional[torch.Tensor],
        w_global_scale: Optional[torch.Tensor],
        logical_shape: Optional[Tuple[int, int]] = None,
        record_fmt: bool = True,
    ) -> torch.Tensor:
        if is_e8m0_scale_tensor(w_scale) and w_scale_2 is None and w_global_scale is None:
            if record_fmt:
                self._record_fmt("MXFP4")
            return dequantize_mxfp4(packed, w_scale, logical_shape=logical_shape)

        if (
            w_scale_2 is not None
            or w_global_scale is not None
            or is_fp8_float_tensor(w_scale)
            or "nvfp4" in self.ct_format
            or "nvfp4" in self.quant_method
        ):
            if record_fmt:
                self._record_fmt("NVFP4")
            return dequantize_nvfp4(
                packed,
                w_scale,
                weight_scale_2=w_scale_2,
                weight_global_scale=w_global_scale,
                logical_shape=logical_shape,
            )

        if packed.dtype == torch.int32:
            if record_fmt:
                self._record_fmt("CT-INT4")
            codes_t = unpack_contiguous_row_stream(packed.T.contiguous(), self.bits)
            out_dim = w_scale.shape[0]
            in_dim = logical_shape[1] if logical_shape is not None else codes_t.shape[0]
            zp = float(1 << (self.bits - 1))
            sym_vals = codes_t[:in_dim, :out_dim].T.contiguous().to(torch.float32) - zp
            return apply_2d_block_or_group_scale(sym_vals, w_scale.to(torch.float32))

        if record_fmt:
            self._record_fmt("FP4")
        fp4_vals = unpack_fp4_e2m1_nibbles(packed)
        if logical_shape is not None:
            fp4_vals = fp4_vals[: logical_shape[0], : logical_shape[1]]
        return apply_2d_block_or_group_scale(fp4_vals, w_scale.to(torch.float32))

    def load_linear(
        self, base_name: str, device: torch.device, record_fmt: bool = True
    ) -> torch.Tensor:
        if f"{base_name}.q_weight" in self.weight_map:
            q_weight = self.load_raw_tensor(f"{base_name}.q_weight", device, float_cast=False)
            q_scale = self.load_raw_tensor(f"{base_name}.q_scale", device, float_cast=False)
            q_scale_max = self.load_raw_tensor(f"{base_name}.q_scale_max", device, float_cast=True)
            q_groups = self.load_raw_tensor(f"{base_name}.q_groups", device, float_cast=False)
            q_invperm = (
                self.load_raw_tensor(f"{base_name}.q_invperm", device, float_cast=False)
                if f"{base_name}.q_invperm" in self.weight_map
                else None
            )
            w, bpw = dequantize_exl2(q_weight, q_scale, q_scale_max, q_groups, q_invperm)
            if record_fmt:
                self._exl2_bpws.append(bpw)
                self._record_fmt("EXL2")
            return w

        if f"{base_name}.qweight" in self.weight_map:
            qw = self.load_raw_tensor(f"{base_name}.qweight", device, float_cast=False)
            qz = self.load_raw_tensor(f"{base_name}.qzeros", device, float_cast=False)
            sc = self.load_raw_tensor(f"{base_name}.scales", device, float_cast=True)

            if self.qweight_family == "awq" and qw.shape[1] * 8 == sc.shape[1]:
                if self.awq_version != "gemm":
                    raise NotImplementedError(f"Unsupported AWQ version='{self.awq_version}'.")
                if record_fmt:
                    self._record_fmt(f"AWQ-INT{self.bits}")
                return dequantize_awq_gemm(qw, qz, sc, bits=self.bits)

            g_idx = (
                self.load_raw_tensor(f"{base_name}.g_idx", device, float_cast=False)
                if f"{base_name}.g_idx" in self.weight_map
                else None
            )
            l_bits, l_gs = self._layer_gptq_params(base_name)
            if record_fmt:
                self._record_fmt(f"GPTQ-INT{l_bits}")
            return dequantize_gptq(
                qw, qz, sc, g_idx, bits=l_bits, group_size=l_gs, checkpoint_format=self.checkpoint_format
            )

        for b_key, s_key in (
            (f"{base_name}_blocks", f"{base_name}_scales"),
            (f"{base_name}.blocks", f"{base_name}.scales"),
        ):
            if b_key in self.weight_map and s_key in self.weight_map:
                if record_fmt:
                    self._record_fmt("MXFP4")
                return dequantize_mxfp4(
                    self.load_raw_tensor(b_key, device, float_cast=False),
                    self.load_raw_tensor(s_key, device, float_cast=False),
                )

        if f"{base_name}.weight_packed" in self.weight_map:
            packed = self.load_raw_tensor(f"{base_name}.weight_packed", device, float_cast=False)
            w_scale = self.load_raw_tensor(f"{base_name}.weight_scale", device, float_cast=False)
            ws2 = (
                self.load_raw_tensor(f"{base_name}.weight_scale_2", device, float_cast=True)
                if f"{base_name}.weight_scale_2" in self.weight_map
                else None
            )
            wgs = (
                self.load_raw_tensor(f"{base_name}.weight_global_scale", device, float_cast=True)
                if f"{base_name}.weight_global_scale" in self.weight_map
                else None
            )
            return self._dequant_fp4_or_int_packed(
                packed, w_scale, ws2, wgs, self._optional_logical_shape(base_name), record_fmt=record_fmt
            )

        if f"{base_name}.weight" in self.weight_map:
            raw_w = self.load_raw_tensor(f"{base_name}.weight", device, float_cast=False)
            if raw_w.dtype == torch.uint8 and f"{base_name}.weight_scale" in self.weight_map:
                w_scale = self.load_raw_tensor(f"{base_name}.weight_scale", device, float_cast=False)
                ws2 = (
                    self.load_raw_tensor(f"{base_name}.weight_scale_2", device, float_cast=True)
                    if f"{base_name}.weight_scale_2" in self.weight_map
                    else None
                )
                wgs = (
                    self.load_raw_tensor(f"{base_name}.weight_global_scale", device, float_cast=True)
                    if f"{base_name}.weight_global_scale" in self.weight_map
                    else None
                )
                return self._dequant_fp4_or_int_packed(
                    raw_w, w_scale, ws2, wgs, record_fmt=record_fmt
                )

            if is_fp8_float_tensor(raw_w):
                scale_t = None
                for sc_cand in (
                    f"{base_name}.weight_scale_inv",
                    f"{base_name}.weight_scale",
                    f"{base_name}.scale",
                ):
                    if sc_cand in self.weight_map:
                        scale_t = self.load_raw_tensor(sc_cand, device, float_cast=False)
                        break
                w_deq, tag = dequantize_fp8_or_mxfp8(raw_w, scale_t)
                if record_fmt:
                    self._record_fmt(tag)
                return w_deq

            if record_fmt:
                self._record_fmt(str(raw_w.dtype).replace("torch.", "").upper())
            return raw_w.to(dtype=torch.float32)

        raise KeyError(f"Linear module '{base_name}' not found.")

    def _has_3d_expert_proj(self, proj_base: str) -> bool:
        for cand in (
            f"{proj_base}.weight_packed",
            f"{proj_base}_blocks",
            f"{proj_base}.blocks",
            f"{proj_base}.weight",
            proj_base,
        ):
            if cand in self.weight_map and len(self.get_tensor_shape(cand)) >= 3:
                return True
        return False

    def _num_3d_experts(self, proj_base: str) -> int:
        for cand in (
            f"{proj_base}.weight_packed",
            f"{proj_base}_blocks",
            f"{proj_base}.blocks",
            f"{proj_base}.weight",
            proj_base,
        ):
            if cand in self.weight_map:
                return self.get_tensor_shape(cand)[0]
        raise KeyError(f"Could not resolve 3D expert count for '{proj_base}'.")

    def _slice_optional_expert_scale(
        self, name: str, expert_idx: int, n_experts: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        if name not in self.weight_map:
            return None
        shape = self.get_tensor_shape(name)
        if len(shape) >= 1 and shape[0] == n_experts:
            return self.load_expert_slice(name, expert_idx, device)
        return self.load_raw_tensor(name, device, float_cast=False)

    def _load_3d_expert_linear(
        self, proj_base: str, expert_idx: int, n_experts: int, device: torch.device
    ) -> torch.Tensor:
        for b_key, s_key in (
            (f"{proj_base}_blocks", f"{proj_base}_scales"),
            (f"{proj_base}.blocks", f"{proj_base}.scales"),
        ):
            if b_key in self.weight_map and s_key in self.weight_map:
                self._record_fmt("MXFP4")
                return dequantize_mxfp4(
                    self.load_expert_slice(b_key, expert_idx, device),
                    self.load_expert_slice(s_key, expert_idx, device),
                )

        if f"{proj_base}.weight_packed" in self.weight_map:
            packed = self.load_expert_slice(f"{proj_base}.weight_packed", expert_idx, device)
            w_scale = self.load_expert_slice(f"{proj_base}.weight_scale", expert_idx, device)
            ws2 = self._slice_optional_expert_scale(
                f"{proj_base}.weight_scale_2", expert_idx, n_experts, device
            )
            wgs = self._slice_optional_expert_scale(
                f"{proj_base}.weight_global_scale", expert_idx, n_experts, device
            )
            return self._dequant_fp4_or_int_packed(packed, w_scale, ws2, wgs, record_fmt=True)

        w_key = f"{proj_base}.weight" if f"{proj_base}.weight" in self.weight_map else proj_base
        raw_w = self.load_expert_slice(w_key, expert_idx, device)

        if raw_w.dtype == torch.uint8 and f"{proj_base}.weight_scale" in self.weight_map:
            w_scale = self.load_expert_slice(f"{proj_base}.weight_scale", expert_idx, device)
            ws2 = self._slice_optional_expert_scale(
                f"{proj_base}.weight_scale_2", expert_idx, n_experts, device
            )
            wgs = self._slice_optional_expert_scale(
                f"{proj_base}.weight_global_scale", expert_idx, n_experts, device
            )
            return self._dequant_fp4_or_int_packed(raw_w, w_scale, ws2, wgs, record_fmt=True)

        if is_fp8_float_tensor(raw_w):
            scale_t = None
            for sc_cand in (
                f"{proj_base}.weight_scale_inv",
                f"{proj_base}.weight_scale",
                f"{proj_base}.scale",
                f"{w_key}_scale_inv",
                f"{w_key}_scale",
            ):
                if sc_cand in self.weight_map:
                    scale_t = self._slice_optional_expert_scale(sc_cand, expert_idx, n_experts, device)
                    break
            w_deq, tag = dequantize_fp8_or_mxfp8(raw_w, scale_t)
            self._record_fmt(tag)
            return w_deq

        self._record_fmt(str(raw_w.dtype).replace("torch.", "").upper())
        return raw_w.to(dtype=torch.float32)

    def _has_module_triplet(self, mod_base: str) -> bool:
        has_down = self.has_linear(f"{mod_base}.down_proj") or self.has_linear(f"{mod_base}.w2")
        has_gu = (
            (self.has_linear(f"{mod_base}.gate_proj") and self.has_linear(f"{mod_base}.up_proj"))
            or self.has_linear(f"{mod_base}.gate_up_proj")
            or (self.has_linear(f"{mod_base}.w1") and self.has_linear(f"{mod_base}.w3"))
        )
        return has_down and has_gu

    def _load_module_triplet(
        self, mod_base: str, device: torch.device, hidden_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        interleaved = self.uses_interleaved_gate_up()
        if self.has_linear(f"{mod_base}.gate_proj") and self.has_linear(f"{mod_base}.up_proj"):
            w_gate = self.load_linear(f"{mod_base}.gate_proj", device)
            w_up = self.load_linear(f"{mod_base}.up_proj", device)
        elif self.has_linear(f"{mod_base}.gate_up_proj"):
            w_gate, w_up = split_fused_gate_up(
                self.load_linear(f"{mod_base}.gate_up_proj", device),
                hidden_size,
                interleaved=interleaved,
            )
        elif self.has_linear(f"{mod_base}.w1") and self.has_linear(f"{mod_base}.w3"):
            w_gate = self.load_linear(f"{mod_base}.w1", device)
            w_up = self.load_linear(f"{mod_base}.w3", device)
        else:
            raise KeyError(f"Missing gate/up projections under '{mod_base}'.")

        w_down = (
            self.load_linear(f"{mod_base}.down_proj", device)
            if self.has_linear(f"{mod_base}.down_proj")
            else self.load_linear(f"{mod_base}.w2", device)
        )
        return orient_swiglu_triplet(w_gate, w_up, w_down, hidden_size)

    def _has_mtp_structural_markers(self, prefix: str, layer_idx: int) -> bool:
        layer_base = f"{prefix}layers.{layer_idx}."
        mtp_markers = (
            f"{layer_base}eh_proj.",
            f"{layer_base}enorm.",
            f"{layer_base}hnorm.",
            f"{layer_base}shared_head.",
        )
        return any(k.startswith(mtp_markers) for k in self.weight_map)

    def discover_all_blocks(self) -> List[BlockSpec]:
        """Discovers both main causal decoder blocks and standalone or tail-appended MTP draft blocks."""
        raw_blocks: Dict[Tuple[str, int], str] = {}
        for key in self.weight_map:
            m = self.LAYER_RE.match(key)
            if m:
                raw_blocks[(m.group(1), int(m.group(2)))] = m.group(3)

        if not raw_blocks:
            raise RuntimeError("Could not locate any Dense or MoE SwiGLU layers in checkpoint.")

        num_hidden = self._cfg_int("num_hidden_layers")
        specs: List[BlockSpec] = []

        for (prefix, idx), block_kind in sorted(raw_blocks.items(), key=lambda x: (x[0][0], x[0][1])):
            prefix_segs = [s for s in prefix.lower().split(".") if s]
            is_mtp_ns = "mtp" in prefix_segs
            is_tail_mtp = (not is_mtp_ns) and (
                self._has_mtp_structural_markers(prefix, idx)
                or (num_hidden is not None and num_hidden > 0 and idx >= num_hidden)
            )
            if is_mtp_ns or is_tail_mtp:
                block_id = f"mtp:{idx}" if not is_mtp_ns else f"mtp:ns{idx}"
                # Normalize standalone `mtp.layers.0` to `mtp:0` unless tail MTP shares same index
                if is_mtp_ns and not any(
                    ("mtp" not in [s for s in p.lower().split(".") if s]) and i == idx
                    and (self._has_mtp_structural_markers(p, i) or (num_hidden and i >= num_hidden))
                    for (p, i) in raw_blocks
                ):
                    block_id = f"mtp:{idx}"
                specs.append(BlockSpec(block_id, "mtp", prefix, idx, block_kind))
            else:
                specs.append(BlockSpec(f"decoder:{idx}", "decoder", prefix, idx, block_kind))

        specs.sort(key=lambda s: (0 if s.role == "decoder" else 1, s.layer_idx, s.prefix))
        return specs

    def load_shared_context(self, device: torch.device) -> SharedModelContext:
        specs = self.discover_all_blocks()
        dec_prefixes = [s.prefix for s in specs if s.role == "decoder"]
        primary_prefix = dec_prefixes[0] if dec_prefixes else specs[0].prefix

        unembed = None
        for base_cand in (
            "lm_head",
            "language_model.lm_head",
            f"{primary_prefix}embed_tokens",
            "model.embed_tokens",
            "language_model.model.embed_tokens",
        ):
            if self.has_linear(base_cand):
                unembed = self.load_linear(base_cand, device, record_fmt=False)
                break
        if unembed is None:
            raise KeyError("Could not locate lm_head or tied embed_tokens.")

        vocab_size, hidden_size = int(unembed.shape[0]), int(unembed.shape[1])
        main_unembed_unit = F.normalize(unembed, p=2, dim=1, eps=1e-12)
        del unembed

        refuse_unmodelled_readout(self.weight_map, f"model_type '{self.config.get('model_type', 'unknown')}'")
        unit_offset = self.gemma_norm_offset()
        final_norm = torch.ones(hidden_size, dtype=torch.float32, device=device)
        for cand in (
            f"{primary_prefix}norm.weight",
            "model.norm.weight",
            "language_model.model.norm.weight",
        ):
            if self.has_raw_tensor(cand):
                final_norm = self.load_raw_tensor(cand, device) + unit_offset
                break

        return SharedModelContext(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            final_norm_scale=final_norm,
            main_unembed_unit=main_unembed_unit,
            decode_token=load_hf_tokenizer_decoder(self.model_dir),
            declared_mtp_layers=self.declared_mtp_count(),
        )

    def load_block_context(
        self, spec: BlockSpec, shared: SharedModelContext, device: torch.device
    ) -> BlockRuntimeContext:
        unit_offset = self.gemma_norm_offset()
        D = shared.hidden_size
        eff_scale = torch.ones(D, dtype=torch.float32, device=device)

        for cand in (
            f"{spec.prefix}layers.{spec.layer_idx}.post_feedforward_layernorm.weight",
            f"{spec.prefix}layers.{spec.layer_idx}.post_mlp_layernorm.weight",
        ):
            if self.has_raw_tensor(cand):
                eff_scale = eff_scale * (self.load_raw_tensor(cand, device) + unit_offset)
                break

        # One number per layer scales every write of the block alike and cannot turn it; anything larger could.
        scalar_name = f"{spec.prefix}layers.{spec.layer_idx}.layer_scalar"
        if self.has_raw_tensor(scalar_name) and self.load_raw_tensor(scalar_name, device).numel() != 1:
            raise not_accounted_error(spec.block_id, [scalar_name])

        if spec.role == "mtp":
            out_norm = None
            for cand in (
                f"{spec.prefix}layers.{spec.layer_idx}.shared_head.norm.weight",
                f"{spec.prefix}norm.weight",
                "mtp.norm.weight",
                "language_model.mtp.norm.weight",
            ):
                if self.has_raw_tensor(cand):
                    out_norm = self.load_raw_tensor(cand, device) + unit_offset
                    break
            eff_scale = eff_scale * (out_norm if out_norm is not None else shared.final_norm_scale)

            unembed_unit = shared.main_unembed_unit
            for head_cand in (
                f"{spec.prefix}layers.{spec.layer_idx}.shared_head.head",
                f"{spec.prefix}lm_head",
                "mtp.lm_head",
            ):
                if self.has_linear(head_cand):
                    ded_head = self.load_linear(head_cand, device, record_fmt=False)
                    unembed_unit = F.normalize(ded_head, p=2, dim=1, eps=1e-12)
                    break
        else:
            eff_scale = eff_scale * shared.final_norm_scale
            unembed_unit = shared.main_unembed_unit

        router_w = None
        for r_cand in (
            f"{spec.prefix}layers.{spec.layer_idx}.{spec.block_kind}.gate",
            f"{spec.prefix}layers.{spec.layer_idx}.{spec.block_kind}.router",
            f"{spec.prefix}layers.{spec.layer_idx}.{spec.block_kind}.router.classifier",
        ):
            if self.has_linear(r_cand):
                rw = self.load_linear(r_cand, device, record_fmt=False)
                if rw.ndim == 2:
                    if rw.shape[1] != D and rw.shape[0] == D:
                        rw = rw.T.contiguous()
                    if rw.shape[1] == D:
                        router_w = rw
                        break

        return BlockRuntimeContext(
            spec=spec,
            eff_norm_scale=eff_scale,
            unembed_unit=unembed_unit,
            router_weight=router_w,
        )

    def iter_swiglu_units(
        self,
        bctx: BlockRuntimeContext,
        shared: SharedModelContext,
        device: torch.device,
        pool_filter: str = "all",
        expert_filter: Optional[int] = None,
    ) -> Iterator[SwiGLUUnit]:
        spec = bctx.spec
        layer_base = f"{spec.prefix}layers.{spec.layer_idx}"
        block_base = f"{layer_base}.{spec.block_kind}"
        D = shared.hidden_size
        interleaved = self.uses_interleaved_gate_up()

        # A model may normalise the dense path and the experts' path separately before adding them (Gemma 4).
        path_scale: Dict[int, Optional[torch.Tensor]] = {}
        for path in (1, 2):
            name = f"{layer_base}.post_feedforward_layernorm_{path}.weight"
            path_scale[path] = self.load_raw_tensor(name, device) if self.has_raw_tensor(name) else None
            if path_scale[path] is not None and self.gemma_norm_offset() != 0.0:
                raise not_accounted_error(spec.block_id, [name])     # no known model has both; how to read the weight is unknown

        if pool_filter in ("all", "dense") and expert_filter is None:
            if self._has_module_triplet(block_base):
                wg, wu, wd = self._load_module_triplet(block_base, device, D)
                yield SwiGLUUnit("dense", "dense", None, wg, wu, wd, out_scale=path_scale[1])

        if pool_filter in ("all", "shared") and expert_filter is None:
            for sh_name in ("shared_experts", "shared_expert"):
                sh_base = f"{block_base}.{sh_name}"
                if self._has_module_triplet(sh_base):
                    if path_scale[1] is not None or path_scale[2] is not None:
                        raise not_accounted_error(spec.block_id, [sh_base])   # which path a shared expert takes is unknown
                    wg, wu, wd = self._load_module_triplet(sh_base, device, D)
                    yield SwiGLUUnit("shared", "shared", None, wg, wu, wd)

            sh_idx_re = re.compile(rf"^{re.escape(block_base)}\.shared_experts\.(\d+)\.")
            sh_ids = sorted({int(m.group(1)) for k in self.weight_map if (m := sh_idx_re.match(k))})
            for s_id in sh_ids:
                sh_base = f"{block_base}.shared_experts.{s_id}"
                if self._has_module_triplet(sh_base):
                    if path_scale[1] is not None or path_scale[2] is not None:
                        raise not_accounted_error(spec.block_id, [sh_base])
                    wg, wu, wd = self._load_module_triplet(sh_base, device, D)
                    yield SwiGLUUnit("shared", f"shared_{s_id:02d}", None, wg, wu, wd)

        if pool_filter in ("all", "routed"):
            exp_root = f"{block_base}.experts"
            if not any(k.startswith(exp_root) for k in self.weight_map) and self._has_3d_expert_proj(f"{layer_base}.experts.down_proj"):
                exp_root = f"{layer_base}.experts"       # Gemma 4 keeps its experts beside `mlp`, not inside it
            exp_re = re.compile(rf"^{re.escape(exp_root)}\.(\d+)\.")
            exp_ids = sorted({int(m.group(1)) for k in self.weight_map if (m := exp_re.match(k))})

            if exp_ids:
                for e_id in exp_ids:
                    if expert_filter is not None and e_id != expert_filter:
                        continue
                    exp_base = f"{exp_root}.{e_id}"
                    if self._has_module_triplet(exp_base):
                        wg, wu, wd = self._load_module_triplet(exp_base, device, D)
                        yield SwiGLUUnit("routed", f"expert_{e_id:03d}", e_id, wg, wu, wd, out_scale=path_scale[2])
            else:
                down_base = (
                    f"{exp_root}.down_proj"
                    if self._has_3d_expert_proj(f"{exp_root}.down_proj")
                    else (
                        f"{exp_root}.w2"
                        if self._has_3d_expert_proj(f"{exp_root}.w2")
                        else None
                    )
                )
                has_gu_3d = self._has_3d_expert_proj(f"{exp_root}.gate_up_proj")
                has_split_3d = self._has_3d_expert_proj(
                    f"{exp_root}.gate_proj"
                ) and self._has_3d_expert_proj(f"{exp_root}.up_proj")
                has_w13_3d = self._has_3d_expert_proj(
                    f"{exp_root}.w1"
                ) and self._has_3d_expert_proj(f"{exp_root}.w3")

                if down_base is not None and (has_gu_3d or has_split_3d or has_w13_3d):
                    n_experts = self._num_3d_experts(down_base)
                    for e_id in range(n_experts):
                        if expert_filter is not None and e_id != expert_filter:
                            continue
                        wd_raw = self._load_3d_expert_linear(down_base, e_id, n_experts, device)
                        if has_gu_3d:
                            fused = self._load_3d_expert_linear(
                                f"{exp_root}.gate_up_proj", e_id, n_experts, device
                            )
                            wg_raw, wu_raw = split_fused_gate_up(fused, D, interleaved=interleaved)
                        elif has_split_3d:
                            wg_raw = self._load_3d_expert_linear(
                                f"{exp_root}.gate_proj", e_id, n_experts, device
                            )
                            wu_raw = self._load_3d_expert_linear(
                                f"{exp_root}.up_proj", e_id, n_experts, device
                            )
                        else:
                            wg_raw = self._load_3d_expert_linear(
                                f"{exp_root}.w1", e_id, n_experts, device
                            )
                            wu_raw = self._load_3d_expert_linear(
                                f"{exp_root}.w3", e_id, n_experts, device
                            )
                        wg, wu, wd = orient_swiglu_triplet(wg_raw, wu_raw, wd_raw, D)
                        yield SwiGLUUnit("routed", f"expert_{e_id:03d}", e_id, wg, wu, wd, out_scale=path_scale[2])

    def check_block_accounted(self, spec: BlockSpec) -> None:
        """Raise when the layer holds a feed-forward-looking tensor that the sweep of this block never loaded."""
        layer_base = f"{spec.prefix}layers.{spec.layer_idx}."
        exact: Set[str] = set()
        module_bases: Set[str] = set()
        for name in self._read:
            if not name.startswith(layer_base):
                continue
            exact.add(name)
            base = next((name[: -len(s)] for s in ST_LINEAR_SUFFIXES if name.endswith(s)), name)
            if "norm" not in base.rsplit(".", 1)[-1]:
                module_bases.add(base)      # a linear's scales, zero points, index and bias count as read with it
        unknown = []
        for name in self.weight_map:
            if not name.startswith(layer_base) or name in exact:
                continue
            if any(name.startswith(b + ".") or name.startswith(b + "_") for b in module_bases):
                continue
            rel = name[len(layer_base):]
            if ST_FFN_LIKE_RE.search(rel) and not ST_OFF_PATH_RE.search(rel):
                unknown.append(name)
        if unknown:
            raise not_accounted_error(spec.block_id, sorted(unknown))


# ---------------------------------------------------------------------------
# GGUF Backend (Multi-Layer + `blk.{bid}.nextn` MTP Discovery)
# ---------------------------------------------------------------------------

class GGUFBackend:
    LAYER_RE = re.compile(
        r"^blk\.(\d+)\.ffn_(?:gate|up|gate_up|down|gate_exps|up_exps|gate_up_exps|down_exps|"
        r"gate_shexp|up_shexp|gate_up_shexp|down_shexp)(?:\.\d+)?\.weight$"
    )

    def __init__(self, target_path: Path, force_interleaved_gate_up: bool = False) -> None:
        try:
            from gguf import GGMLQuantizationType, GGUFReader
            try:
                from gguf import dequantize as gguf_dequantize
            except ImportError:
                from gguf.quants import dequantize as gguf_dequantize
        except ImportError as exc:
            raise ImportError("GGUF scanning requires 'gguf' (pip install gguf).") from exc

        self._qtype_enum = GGMLQuantizationType
        self._dequantize = gguf_dequantize
        self.target_path = target_path
        self.force_interleaved_gate_up = force_interleaved_gate_up

        gguf_files = [target_path] if target_path.is_file() else sorted(target_path.glob("*.gguf"))
        if not gguf_files:
            raise FileNotFoundError(f"No .gguf files found at {target_path}")

        self.readers = [GGUFReader(str(p), mode="r") for p in gguf_files]
        self.tensor_map = {}
        for reader in self.readers:
            for tensor in reader.tensors:
                self.tensor_map[tensor.name] = tensor

        self._block_qtypes: Set[str] = set()
        self._all_qtypes: Set[str] = set()
        self._read: Set[str] = set()          # every tensor name decoded, for the accounted-for check

    def architecture(self) -> str:
        for reader in self.readers:
            field = reader.fields.get("general.architecture")
            if field is not None:
                try:
                    return bytes(field.parts[-1]).decode("utf-8", errors="replace")
                except Exception:
                    break
        return "unknown"

    def _read_scalar_kv(self, suffix: str) -> Optional[int]:
        for reader in self.readers:
            for k, field in reader.fields.items():
                if k == suffix or k.endswith(f".{suffix}"):
                    try:
                        val = field.contents() if hasattr(field, "contents") else field.parts[field.data[0]][0]
                        return int(val)
                    except Exception:
                        pass
        return None

    def declared_mtp_count(self) -> int:
        val = self._read_scalar_kv("nextn_predict_layers")
        return max(0, val) if val is not None else 0

    def reset_block_formats(self) -> None:
        self._block_qtypes.clear()

    def current_block_formats(self) -> List[str]:
        return [f"GGUF-{q}" for q in sorted(self._block_qtypes)] if self._block_qtypes else ["GGUF"]

    def all_detected_formats(self) -> List[str]:
        return [f"GGUF-{q}" for q in sorted(self._all_qtypes)] if self._all_qtypes else ["GGUF"]

    def _extract_token_decoder(self) -> Callable[[int], str]:
        for reader in self.readers:
            field = reader.fields.get("tokenizer.ggml.tokens")
            if field is not None:
                try:
                    if hasattr(field, "contents"):
                        tokens = field.contents()
                    else:
                        tokens = [
                            bytes(field.parts[idx]).decode("utf-8", errors="replace")
                            for idx in field.data
                        ]
                    return lambda idx, t=tokens: str(t[idx]) if 0 <= idx < len(t) else f"<oob_{idx}>"
                except Exception:
                    pass
        base_dir = self.target_path if self.target_path.is_dir() else self.target_path.parent
        return load_hf_tokenizer_decoder(base_dir)

    def _decode_u8_buffer(
        self,
        u8_buf: np.ndarray,
        qtype,
        pt_shape: Tuple[int, ...],
        device: torch.device,
        record: bool = True,
    ) -> torch.Tensor:
        if record:
            self._block_qtypes.add(qtype.name)
            self._all_qtypes.add(qtype.name)
        if qtype == self._qtype_enum.F32:
            return torch.from_numpy(u8_buf.view(np.float32).copy()).reshape(pt_shape).to(device=device)
        if qtype == self._qtype_enum.F16:
            return (
                torch.from_numpy(u8_buf.view(np.float16).astype(np.float32))
                .reshape(pt_shape)
                .to(device=device)
            )
        if qtype == getattr(self._qtype_enum, "BF16", None):
            return (
                torch.from_numpy(u8_buf.view(np.uint16).copy())
                .view(torch.bfloat16)
                .to(device=device, dtype=torch.float32)
                .reshape(pt_shape)
            )
        dequant = self._dequantize(u8_buf, qtype)
        return (
            torch.from_numpy(np.asarray(dequant, dtype=np.float32))
            .reshape(pt_shape)
            .to(device=device)
        )

    def dequantize_2d_or_1d(
        self, name: str, device: torch.device, record: bool = True
    ) -> torch.Tensor:
        tensor = self.tensor_map[name]
        self._read.add(name)
        pt_shape = tuple(reversed([int(x) for x in tensor.shape]))
        n_bytes = int(getattr(tensor, "n_bytes", tensor.data.nbytes))
        u8_buf = np.ascontiguousarray(tensor.data.view(np.uint8).reshape(-1)[:n_bytes])
        return self._decode_u8_buffer(u8_buf, tensor.tensor_type, pt_shape, device, record=record)

    def dequantize_3d_expert_slice(
        self, name: str, expert_idx: int, device: torch.device
    ) -> torch.Tensor:
        tensor = self.tensor_map[name]
        self._read.add(name)
        ne0, ne1, n_experts = int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2])
        n_bytes = int(getattr(tensor, "n_bytes", tensor.data.nbytes))
        u8_3d = tensor.data.view(np.uint8).reshape(-1)[:n_bytes].reshape(n_experts, -1)
        return self._decode_u8_buffer(
            np.ascontiguousarray(u8_3d[expert_idx]), tensor.tensor_type, (ne1, ne0), device, record=True
        )

    def _has_gguf_mtp_markers(self, idx: int) -> bool:
        p = f"blk.{idx}."
        return any(
            k.startswith((f"{p}nextn.", f"{p}eh_proj", f"{p}enorm", f"{p}hnorm", f"{p}shared_head"))
            for k in self.tensor_map
        )

    def discover_all_blocks(self) -> List[BlockSpec]:
        layer_ids = sorted({int(m.group(1)) for k in self.tensor_map if (m := self.LAYER_RE.match(k))})
        if not layer_ids:
            raise RuntimeError("Could not locate GGUF blk.<N>.ffn_*.weight tensors.")

        block_count = self._read_scalar_kv("block_count")
        nextn_count = self.declared_mtp_count()
        max_id = max(layer_ids)

        specs: List[BlockSpec] = []
        for idx in layer_ids:
            has_marker = self._has_gguf_mtp_markers(idx)
            beyond_main = block_count is not None and idx >= block_count
            included_tail = (
                block_count is not None
                and nextn_count > 0
                and (max_id + 1 == block_count)
                and idx >= (block_count - nextn_count)
            )
            if has_marker or beyond_main or included_tail:
                specs.append(BlockSpec(f"mtp:{idx}", "mtp", "blk", idx, "gguf"))
            else:
                specs.append(BlockSpec(f"decoder:{idx}", "decoder", "blk", idx, "gguf"))

        specs.sort(key=lambda s: (0 if s.role == "decoder" else 1, s.layer_idx))
        return specs

    def load_shared_context(self, device: torch.device) -> SharedModelContext:
        what = f"GGUF architecture '{self.architecture()}'"
        refuse_unmodelled_readout(self.tensor_map, what)
        stray = sorted(
            n for n in self.tensor_map
            if not n.startswith("blk.") and not n.startswith(GGUF_TOP_LEVEL_OTHER_MODALITY) and n not in GGUF_TOP_LEVEL_KNOWN
        )
        if stray:
            raise ValueError(
                f"{what} holds tensors outside its decoder blocks that this scan does not model "
                f"({', '.join(stray[:4])}{' and more' if len(stray) > 4 else ''}), so its read-out is not accounted for."
            )

        if "output.weight" in self.tensor_map:
            unembed = self.dequantize_2d_or_1d("output.weight", device, record=False)
        elif "token_embd.weight" in self.tensor_map:
            unembed = self.dequantize_2d_or_1d("token_embd.weight", device, record=False)
        else:
            raise KeyError("Neither 'output.weight' nor 'token_embd.weight' found in GGUF.")

        vocab_size, hidden_size = int(unembed.shape[0]), int(unembed.shape[1])
        main_unembed_unit = F.normalize(unembed, p=2, dim=1, eps=1e-12)
        del unembed

        final_norm = (
            self.dequantize_2d_or_1d("output_norm.weight", device, record=False)
            if "output_norm.weight" in self.tensor_map
            else torch.ones(hidden_size, dtype=torch.float32, device=device)
        )

        return SharedModelContext(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            final_norm_scale=final_norm,
            main_unembed_unit=main_unembed_unit,
            decode_token=self._extract_token_decoder(),
            declared_mtp_layers=self.declared_mtp_count(),
        )

    def load_block_context(
        self, spec: BlockSpec, shared: SharedModelContext, device: torch.device
    ) -> BlockRuntimeContext:
        p = f"blk.{spec.layer_idx}"
        D = shared.hidden_size
        eff_scale = torch.ones(D, dtype=torch.float32, device=device)

        # The norm applied to the whole feed-forward output before it joins the residual stream.
        # llama.cpp writes it as `post_ffw_norm`; `ffn_post_norm` is its name inside the runtime.
        for cand in (f"{p}.post_ffw_norm.weight", f"{p}.ffn_post_norm.weight"):
            if cand in self.tensor_map:
                eff_scale = eff_scale * self.dequantize_2d_or_1d(cand, device, record=False)
                break

        # One number per layer scales every write of the block alike and cannot turn it; anything larger could.
        scalar_name = f"{p}.layer_output_scale.weight"
        if scalar_name in self.tensor_map and self.dequantize_2d_or_1d(scalar_name, device, record=False).numel() != 1:
            raise not_accounted_error(spec.block_id, [scalar_name])

        if spec.role == "mtp":
            mtp_norm = None
            for cand in (
                f"{p}.nextn.shared_head_norm.weight",
                f"{p}.shared_head_norm.weight",
            ):
                if cand in self.tensor_map:
                    mtp_norm = self.dequantize_2d_or_1d(cand, device, record=False)
                    break
            eff_scale = eff_scale * (mtp_norm if mtp_norm is not None else shared.final_norm_scale)

            unembed_unit = shared.main_unembed_unit
            for h_cand in (f"{p}.nextn.shared_head_head.weight", f"{p}.shared_head_head.weight"):
                if h_cand in self.tensor_map:
                    ded = self.dequantize_2d_or_1d(h_cand, device, record=False)
                    unembed_unit = F.normalize(ded, p=2, dim=1, eps=1e-12)
                    break
        else:
            eff_scale = eff_scale * shared.final_norm_scale
            unembed_unit = shared.main_unembed_unit

        router_w = None
        if f"{p}.ffn_gate_inp.weight" in self.tensor_map:
            rw = self.dequantize_2d_or_1d(f"{p}.ffn_gate_inp.weight", device, record=False)
            if rw.ndim == 2:
                if rw.shape[1] != D and rw.shape[0] == D:
                    rw = rw.T.contiguous()
                if rw.shape[1] == D:
                    router_w = rw

        return BlockRuntimeContext(
            spec=spec,
            eff_norm_scale=eff_scale,
            unembed_unit=unembed_unit,
            router_weight=router_w,
        )

    def iter_swiglu_units(
        self,
        bctx: BlockRuntimeContext,
        shared: SharedModelContext,
        device: torch.device,
        pool_filter: str = "all",
        expert_filter: Optional[int] = None,
    ) -> Iterator[SwiGLUUnit]:
        p = f"blk.{bctx.spec.layer_idx}"
        D = shared.hidden_size

        # A model may normalise the dense path and the experts' path separately before adding them (Gemma 4).
        path_scale: Dict[int, Optional[torch.Tensor]] = {}
        for path in (1, 2):
            path_scale[path] = None
            for cand in (f"{p}.post_ffw_norm_{path}.weight", f"{p}.ffn_post_norm_{path}.weight"):
                if cand in self.tensor_map:
                    path_scale[path] = self.dequantize_2d_or_1d(cand, device, record=False)
                    break
        if (path_scale[1] is not None or path_scale[2] is not None) and f"{p}.ffn_down_shexp.weight" in self.tensor_map:
            raise not_accounted_error(bctx.spec.block_id, [f"{p}.ffn_down_shexp.weight"])   # which path a shared expert takes is unknown

        if pool_filter in ("all", "dense") and expert_filter is None:
            if f"{p}.ffn_down.weight" in self.tensor_map:
                wd = self.dequantize_2d_or_1d(f"{p}.ffn_down.weight", device)
                if f"{p}.ffn_gate.weight" in self.tensor_map and f"{p}.ffn_up.weight" in self.tensor_map:
                    wg = self.dequantize_2d_or_1d(f"{p}.ffn_gate.weight", device)
                    wu = self.dequantize_2d_or_1d(f"{p}.ffn_up.weight", device)
                    wg, wu, wd = orient_swiglu_triplet(wg, wu, wd, D)
                    yield SwiGLUUnit("dense", "dense", None, wg, wu, wd, out_scale=path_scale[1])
                elif f"{p}.ffn_gate_up.weight" in self.tensor_map:
                    wg, wu = split_fused_gate_up(
                        self.dequantize_2d_or_1d(f"{p}.ffn_gate_up.weight", device),
                        D,
                        interleaved=self.force_interleaved_gate_up,
                    )
                    wg, wu, wd = orient_swiglu_triplet(wg, wu, wd, D)
                    yield SwiGLUUnit("dense", "dense", None, wg, wu, wd, out_scale=path_scale[1])

        if pool_filter in ("all", "shared") and expert_filter is None:
            if f"{p}.ffn_down_shexp.weight" in self.tensor_map:
                wd = self.dequantize_2d_or_1d(f"{p}.ffn_down_shexp.weight", device)
                if f"{p}.ffn_gate_shexp.weight" in self.tensor_map and f"{p}.ffn_up_shexp.weight" in self.tensor_map:
                    wg = self.dequantize_2d_or_1d(f"{p}.ffn_gate_shexp.weight", device)
                    wu = self.dequantize_2d_or_1d(f"{p}.ffn_up_shexp.weight", device)
                    wg, wu, wd = orient_swiglu_triplet(wg, wu, wd, D)
                    yield SwiGLUUnit("shared", "shared", None, wg, wu, wd)
                elif f"{p}.ffn_gate_up_shexp.weight" in self.tensor_map:
                    wg, wu = split_fused_gate_up(
                        self.dequantize_2d_or_1d(f"{p}.ffn_gate_up_shexp.weight", device),
                        D,
                        interleaved=self.force_interleaved_gate_up,
                    )
                    wg, wu, wd = orient_swiglu_triplet(wg, wu, wd, D)
                    yield SwiGLUUnit("shared", "shared", None, wg, wu, wd)

        if pool_filter in ("all", "routed"):
            if f"{p}.ffn_down_exps.weight" in self.tensor_map:
                n_experts = int(self.tensor_map[f"{p}.ffn_down_exps.weight"].shape[2])
                for e_id in range(n_experts):
                    if expert_filter is not None and e_id != expert_filter:
                        continue
                    wd = self.dequantize_3d_expert_slice(f"{p}.ffn_down_exps.weight", e_id, device)
                    if f"{p}.ffn_gate_exps.weight" in self.tensor_map and f"{p}.ffn_up_exps.weight" in self.tensor_map:
                        wg = self.dequantize_3d_expert_slice(f"{p}.ffn_gate_exps.weight", e_id, device)
                        wu = self.dequantize_3d_expert_slice(f"{p}.ffn_up_exps.weight", e_id, device)
                    elif f"{p}.ffn_gate_up_exps.weight" in self.tensor_map:
                        wg, wu = split_fused_gate_up(
                            self.dequantize_3d_expert_slice(f"{p}.ffn_gate_up_exps.weight", e_id, device),
                            D,
                            interleaved=self.force_interleaved_gate_up,
                        )
                    else:
                        raise KeyError(f"Missing ffn_gate_exps / ffn_up_exps for {p}.")
                    wg, wu, wd = orient_swiglu_triplet(wg, wu, wd, D)
                    yield SwiGLUUnit("routed", f"expert_{e_id:03d}", e_id, wg, wu, wd, out_scale=path_scale[2])
            else:
                split_re = re.compile(rf"^{re.escape(p)}\.ffn_down\.(\d+)\.weight$")
                exp_ids = sorted({int(m.group(1)) for k in self.tensor_map if (m := split_re.match(k))})
                for e_id in exp_ids:
                    if expert_filter is not None and e_id != expert_filter:
                        continue
                    wd = self.dequantize_2d_or_1d(f"{p}.ffn_down.{e_id}.weight", device)
                    wg = self.dequantize_2d_or_1d(f"{p}.ffn_gate.{e_id}.weight", device)
                    wu = self.dequantize_2d_or_1d(f"{p}.ffn_up.{e_id}.weight", device)
                    wg, wu, wd = orient_swiglu_triplet(wg, wu, wd, D)
                    yield SwiGLUUnit("routed", f"expert_{e_id:03d}", e_id, wg, wu, wd, out_scale=path_scale[2])

    def check_block_accounted(self, spec: BlockSpec) -> None:
        """Raise when the block holds a feed-forward-looking tensor that the sweep of this block never decoded."""
        p = f"blk.{spec.layer_idx}."
        exps = self.tensor_map.get(p + "ffn_down_exps.weight")
        n_experts = int(exps.shape[2]) if exps is not None and len(exps.shape) == 3 else None
        unknown = []
        for name, tensor in self.tensor_map.items():
            if not name.startswith(p) or name in self._read:
                continue
            rel = name[len(p):]
            if GGUF_OFF_PATH_RE.match(rel) or not GGUF_FFN_LIKE_RE.search(rel):
                continue
            if rel == "ffn_down_exps.scale" and n_experts is not None and int(np.prod(tensor.shape)) == n_experts:
                continue                    # one number per expert: it scales a write without turning it
            unknown.append(name)
        if unknown:
            raise not_accounted_error(spec.block_id, sorted(unknown))



# ---------------------------------------------------------------------------
# Input binding helpers (bind a report to the exact bytes that were audited)
# ---------------------------------------------------------------------------

def sha256_of_file(path: Path, bufsize: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_file_stats(model_path: Path) -> Dict[str, Tuple[int, int]]:
    files = [model_path] if model_path.is_file() else [p for p in model_path.iterdir() if p.is_file()]
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in files}


def collect_input_files(backend, model_path: Path) -> List[Path]:
    """Files to hash for --hash-inputs: the exact read set when the backend tracks it, otherwise every
    regular file directly inside the checkpoint directory."""
    tracked = getattr(backend, "files_read", None)
    if tracked:
        return sorted(tracked)
    if model_path.is_file():
        return [model_path]
    return sorted(p for p in model_path.iterdir() if p.is_file() and not p.name.startswith("."))


# ---------------------------------------------------------------------------
# Native packed-FP4 / FP8 MoE backend (DeepSeek-V4 family tensor layout)
# ---------------------------------------------------------------------------
#
# Layout read by this backend (tensor names as stored, no `model.` prefix):
#   layers.{L}.ffn.experts.{E}.w1|w2|w3.weight   int8 bytes holding two E2M1 values each, shape [out, in // 2]
#   layers.{L}.ffn.experts.{E}.w1|w2|w3.scale    E8M0 exponent per 32 inputs, shape [out, in // 32]
#   layers.{L}.ffn.shared_experts.w1|w2|w3.*     FP8 E4M3 weights with E8M0 scales per 32x32 block
#   layers.{L}.ffn.gate.weight                   router rows
#   mtp.{K}.ffn.*                                draft blocks with the same structure
#   norm.weight / head.weight                    output RMSNorm scale and unembedding
#   mtp.{last}.norm.weight                       output RMSNorm of the draft stack (head is shared with the backbone)
# SwiGLU roles: w1 = gate, w3 = up, w2 = down. In a packed byte the even-indexed element is the low nibble.

NATIVE_UNIT_RE = re.compile(
    r"^(layers|mtp)\.(\d+)\.ffn\.(?:(experts)\.(\d+)\.|(shared_experts)\.(?:(\d+)\.)?)?w1\.weight$"
)

_ST_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
_MAX_ST_HEADER_BYTES = 100 * 1024 * 1024
_DENSE_FORMAT_TAGS = {"BF16": "BFLOAT16", "F16": "FLOAT16", "F32": "FLOAT32", "F64": "FLOAT64"}
_NATIVE_PROBE_CACHE: Dict[str, bool] = {}


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    """Parse a safetensors header without loading tensors and enforce the format's layout rules:
    every tensor lies inside the file, byte length equals shape x dtype, tensors neither overlap nor
    leave gaps, and nothing trails the last tensor. Returns (entries, offset of the data section)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path.name}: truncated safetensors file")
        (header_len,) = struct.unpack("<Q", raw)
        if header_len < 2 or header_len > min(size - 8, _MAX_ST_HEADER_BYTES):
            raise ValueError(f"{path.name}: implausible safetensors header length {header_len}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{path.name}: safetensors header is not an object")
    base = 8 + header_len
    data_len = size - base
    entries: Dict[str, Any] = {}
    spans: List[Tuple[int, int, str]] = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"{path.name}:{name}: malformed tensor entry")
        dtype, shape, offsets = meta.get("dtype"), meta.get("shape"), meta.get("data_offsets")
        if not (isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape)):
            raise ValueError(f"{path.name}:{name}: malformed shape")
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(o, int) for o in offsets)):
            raise ValueError(f"{path.name}:{name}: malformed data_offsets")
        begin, end = offsets
        if not (0 <= begin <= end <= data_len):
            raise ValueError(f"{path.name}:{name}: tensor data lies outside the file")
        itemsize = _ST_ITEMSIZE.get(dtype)
        if itemsize is not None:
            count = 1
            for d in shape:
                count *= d
            if end - begin != count * itemsize:
                raise ValueError(f"{path.name}:{name}: byte length does not match shape and dtype")
        entries[name] = meta
        spans.append((begin, end, name))
    spans.sort()
    cursor = 0
    for begin, end, name in spans:
        if begin < cursor:
            raise ValueError(f"{path.name}:{name}: tensor data overlaps another tensor")
        if begin > cursor:
            raise ValueError(f"{path.name}:{name}: unreferenced bytes before this tensor")
        cursor = end
    if cursor != data_len:
        raise ValueError(f"{path.name}: unreferenced bytes after the last tensor")
    return entries, base


def native_fp4_layout_present(path: Path) -> bool:
    """True when the directory holds tensors named layers.N.ffn.* / mtp.N.ffn.* (no `model.` prefix)."""
    key = str(path.resolve())
    if key not in _NATIVE_PROBE_CACHE:
        names: List[str] = []
        index = path / "model.safetensors.index.json"
        try:
            if index.is_file():
                names = list(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}))
            else:
                for shard in sorted(path.glob("*.safetensors")):
                    names.extend(read_safetensors_header(shard)[0])
        except (OSError, ValueError):
            names = []
        _NATIVE_PROBE_CACHE[key] = any(NATIVE_UNIT_RE.match(n) for n in names)
    return _NATIVE_PROBE_CACHE[key]


def _e4m3_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.float32)
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exp, man = (byte >> 3) & 0xF, byte & 0x7
        if exp == 0xF and man == 0x7:
            value = float("nan")
        elif exp == 0:
            value = (man / 8.0) * 2.0 ** -6
        else:
            value = (1.0 + man / 8.0) * 2.0 ** (exp - 7)
        table[byte] = sign * value
    return table


def _e8m0_table() -> np.ndarray:
    table = np.full(256, float("nan"), dtype=np.float32)   # code 255 is NaN
    table[:255] = [math.ldexp(1.0, e - 127) for e in range(255)]
    return table


E4M3_TABLE = _e4m3_table()
E8M0_TABLE = _e8m0_table()


class NativeFP4MoEBackend:
    """Reads the tensor layout directly from safetensors bytes; no model code and no dtype support in the
    tensor library are needed."""

    def __init__(self, model_dir: Path, force_interleaved_gate_up: bool = False) -> None:
        self.model_dir = model_dir
        self.center_unembed = False
        self.throttle_s = 0.0
        self.progress = False
        self.files_read: Set[Path] = set()
        self.integrity_notes: Dict[str, Any] = {
            "swiglu_roles": "w1=gate, w3=up, w2=down",
            "fp4_nibble_order": "even element in bits 0-3, odd element in bits 4-7",
        }
        self._headers: Dict[Path, Tuple[Dict[str, Any], int]] = {}
        self._maps: Dict[Path, np.memmap] = {}
        self._formats_seen: Set[str] = set()
        self._block_formats: Set[str] = set()

        self.config: Dict[str, Any] = {}
        cfg = model_dir / "config.json"
        if cfg.is_file():
            self.config = json.loads(cfg.read_text(encoding="utf-8"))
            self.files_read.add(cfg)

        self.weight_map: Dict[str, Path] = {}
        index = model_dir / "model.safetensors.index.json"
        self._has_index = index.is_file()
        if self._has_index:
            for name, fname in json.loads(index.read_text(encoding="utf-8"))["weight_map"].items():
                if Path(fname).name != fname:
                    raise ValueError(f"Index maps {name} outside the checkpoint directory: {fname!r}")
                self.weight_map[name] = model_dir / fname
            self.files_read.add(index)
        else:
            for shard in sorted(model_dir.glob("*.safetensors")):
                for name in self._header(shard)[0]:
                    self.weight_map[name] = shard
        tok = model_dir / "tokenizer.json"
        if tok.is_file():
            self.files_read.add(tok)

        # block base ("layers.39" / "mtp.0") -> units present
        self._units: Dict[str, Dict[str, Any]] = {}
        for name in self.weight_map:
            m = NATIVE_UNIT_RE.match(name)
            if not m:
                continue
            entry = self._units.setdefault(
                f"{m.group(1)}.{m.group(2)}", {"dense": False, "shared": False, "shared_ids": [], "experts": []}
            )
            if m.group(3):
                entry["experts"].append(int(m.group(4)))
            elif m.group(5) and m.group(6) is not None:
                entry["shared_ids"].append(int(m.group(6)))
            elif m.group(5):
                entry["shared"] = True
            else:
                entry["dense"] = True
        for entry in self._units.values():
            entry["experts"].sort()
            entry["shared_ids"].sort()

    # -- configuration ------------------------------------------------------------------------------------

    def _cfg_int(self, *keys: str) -> Optional[int]:
        for scope in (self.config, self.config.get("text_config") or {}):
            for key in keys:
                value = scope.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
        return None

    def declared_mtp_count(self) -> int:
        return self._cfg_int("num_nextn_predict_layers", "mtp_num_hidden_layers", "n_mtp_layers") or 0

    def _fp8_block(self) -> Optional[Tuple[int, int]]:
        block = (self.config.get("quantization_config") or {}).get("weight_block_size")
        if isinstance(block, list) and len(block) == 2 and all(isinstance(b, int) and b > 0 for b in block):
            return int(block[0]), int(block[1])
        return None

    # -- format bookkeeping (same interface as the other backends) -------------------------------------------

    def _record_fmt(self, tag: str) -> None:
        self._formats_seen.add(tag)
        self._block_formats.add(tag)

    def reset_block_formats(self) -> None:
        self._block_formats = set()

    def current_block_formats(self) -> List[str]:
        return sorted(self._block_formats)

    def all_detected_formats(self) -> List[str]:
        return sorted(self._formats_seen)

    # -- raw tensor access ------------------------------------------------------------------------------------

    def _header(self, shard: Path) -> Tuple[Dict[str, Any], int]:
        if shard not in self._headers:
            self._headers[shard] = read_safetensors_header(shard)
            self.files_read.add(shard)
            if self._has_index:
                names = self._headers[shard][0]
                absent = sum(1 for n in names if n not in self.weight_map)
                elsewhere = sum(1 for n in names if n in self.weight_map and self.weight_map[n] != shard)
                if absent:
                    self.integrity_notes.setdefault("tensors_absent_from_index", {})[shard.name] = absent
                if elsewhere:
                    self.integrity_notes.setdefault("tensors_indexed_to_another_shard", {})[shard.name] = elsewhere
        return self._headers[shard]

    def _raw(self, name: str) -> Tuple[np.ndarray, str, Tuple[int, ...]]:
        if name not in self.weight_map:
            raise KeyError(f"Tensor {name} is not in the checkpoint.")
        shard = self.weight_map[name]
        if not shard.is_file():
            raise FileNotFoundError(f"Shard {shard.name} (holds {name}) is missing from {self.model_dir}.")
        entries, base = self._header(shard)
        if name not in entries:
            raise KeyError(f"Tensor {name} is indexed to {shard.name} but absent from that shard.")
        meta = entries[name]
        begin, end = meta["data_offsets"]
        if shard not in self._maps:
            self._maps[shard] = np.memmap(shard, dtype=np.uint8, mode="r")
        buf = np.array(self._maps[shard][base + begin : base + end])
        return buf, str(meta["dtype"]), tuple(int(d) for d in meta["shape"])

    def _dense(self, name: str, device: torch.device) -> torch.Tensor:
        buf, dtype, shape = self._raw(name)
        if dtype == "BF16":
            arr = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            arr = buf.view(np.float32)
        elif dtype == "F16":
            arr = buf.view(np.float16).astype(np.float32)
        elif dtype == "F64":
            arr = buf.view(np.float64).astype(np.float32)
        else:
            raise ValueError(f"{name}: expected a dense float tensor, found {dtype}.")
        return torch.from_numpy(arr.reshape(shape)).to(device)

    def _e8m0(self, name: str, device: torch.device) -> torch.Tensor:
        buf, dtype, shape = self._raw(name)
        if dtype not in ("F8_E8M0", "U8"):
            raise ValueError(f"{name}: expected E8M0 scales, found {dtype}.")
        nan_codes = int((buf == 255).sum())
        if nan_codes:
            raise ValueError(f"{name}: {nan_codes} scale entries hold the E8M0 NaN code.")
        return torch.from_numpy(E8M0_TABLE[buf].reshape(shape)).to(device)

    def _linear(self, base_name: str, device: torch.device, record_fmt: bool = True) -> torch.Tensor:
        """Dequantise `<base_name>.weight` (+ `.scale`) to float32 [out_features, in_features]."""
        wname, sname = f"{base_name}.weight", f"{base_name}.scale"
        buf, dtype, shape = self._raw(wname)
        if len(shape) != 2:
            raise ValueError(f"{wname}: expected a 2-D weight, found shape {shape}.")
        has_scale = sname in self.weight_map

        if dtype in ("I8", "U8"):
            if not has_scale:
                raise ValueError(f"{wname}: packed 4-bit weights need a companion {sname}.")
            rows, cols = shape[0], shape[1] * 2
            scale = self._e8m0(sname, device)
            if scale.ndim != 2 or scale.shape[0] != rows or scale.shape[1] == 0:
                raise ValueError(f"{sname}: scale shape {tuple(scale.shape)} does not fit weight rows {rows}.")
            group = -(-cols // scale.shape[1])
            if -(-cols // group) != scale.shape[1]:
                raise ValueError(f"{sname}: scale shape {tuple(scale.shape)} does not tile {cols} inputs.")
            self.integrity_notes.setdefault("fp4_group_sizes", [])
            if group not in self.integrity_notes["fp4_group_sizes"]:
                self.integrity_notes["fp4_group_sizes"].append(group)
            codes = torch.from_numpy(buf.reshape(shape)).to(device).to(torch.long)
            high = torch.div(codes, 16, rounding_mode="floor")
            low = codes - high * 16
            lut = torch.tensor(FP4_E2M1_TABLE, dtype=torch.float32, device=device)
            values = torch.stack([lut[low], lut[high]], dim=-1).reshape(rows, cols)
            weight = values * scale.repeat_interleave(group, dim=1)[:, :cols]
            tag = "MXFP4"
        elif dtype == "F8_E4M3":
            if int(((buf & 0x7F) == 0x7F).sum()):
                raise ValueError(f"{wname}: FP8 weight holds NaN codes.")
            weight = torch.from_numpy(E4M3_TABLE[buf].reshape(shape)).to(device)
            tag = "FP8"
            if has_scale:
                sdtype = self._header(self.weight_map[sname])[0][sname]["dtype"]
                if sdtype in ("F8_E8M0", "U8"):
                    scale, tag = self._e8m0(sname, device), "FP8-Block-E8M0"
                else:
                    scale, tag = self._dense(sname, device), "FP8-Block"
                if scale.ndim != 2 or 0 in scale.shape:
                    raise ValueError(f"{sname}: expected 2-D block scales, found shape {tuple(scale.shape)}.")
                block = self._fp8_block() or (-(-shape[0] // scale.shape[0]), -(-shape[1] // scale.shape[1]))
                if (-(-shape[0] // block[0]), -(-shape[1] // block[1])) != tuple(scale.shape):
                    raise ValueError(
                        f"{sname}: scale shape {tuple(scale.shape)} does not tile weight {shape} in {block} blocks."
                    )
                self.integrity_notes["fp8_block"] = list(block)
                expanded = scale.repeat_interleave(block[0], dim=0)[: shape[0]]
                weight = weight * expanded.repeat_interleave(block[1], dim=1)[:, : shape[1]]
        elif dtype in _DENSE_FORMAT_TAGS:
            weight, tag = self._dense(wname, device), _DENSE_FORMAT_TAGS[dtype]
        else:
            raise ValueError(f"{wname}: unsupported weight dtype {dtype}.")

        if not bool(torch.isfinite(weight).all()):
            raise ValueError(f"{wname}: dequantised weight holds non-finite values.")
        if record_fmt:
            self._record_fmt(tag)
        return weight

    # -- block discovery and contexts ------------------------------------------------------------------------

    def discover_all_blocks(self) -> List[BlockSpec]:
        if not self._units:
            raise RuntimeError("Could not locate any Dense or MoE SwiGLU layers in checkpoint.")
        num_hidden = self._cfg_int("num_hidden_layers", "n_layers")
        specs: List[BlockSpec] = []
        for base in self._units:
            namespace, idx_text = base.split(".")
            idx = int(idx_text)
            if namespace == "mtp":
                specs.append(BlockSpec(f"mtp:{idx}", "mtp", "mtp.", idx, "ffn"))
            elif num_hidden is not None and num_hidden > 0 and idx >= num_hidden:
                specs.append(BlockSpec(f"mtp:tail{idx}", "mtp", "layers.", idx, "ffn"))
            else:
                specs.append(BlockSpec(f"decoder:{idx}", "decoder", "layers.", idx, "ffn"))
        specs.sort(key=lambda s: (0 if s.role == "decoder" else 1, s.prefix, s.layer_idx))
        return specs

    def load_shared_context(self, device: torch.device) -> SharedModelContext:
        if "head.weight" in self.weight_map:
            unembed = self._dense("head.weight", device)
        elif "embed.weight" in self.weight_map:
            unembed = self._dense("embed.weight", device)
            self.integrity_notes["unembedding"] = "head.weight absent; tied embed.weight used"
        else:
            raise KeyError("Could not locate head.weight or a tied embed.weight.")
        if unembed.ndim != 2:
            raise ValueError(f"Unembedding has shape {tuple(unembed.shape)}; expected [vocab, hidden].")
        vocab_size, hidden_size = int(unembed.shape[0]), int(unembed.shape[1])
        if self.center_unembed:
            unembed = unembed - unembed.mean(dim=0, keepdim=True)
        main_unembed_unit = F.normalize(unembed, p=2, dim=1, eps=1e-12)
        del unembed
        if "norm.weight" in self.weight_map:
            final_norm = self._dense("norm.weight", device)
        else:
            final_norm = torch.ones(hidden_size, dtype=torch.float32, device=device)
            self.integrity_notes["final_norm"] = "norm.weight absent; identity scale used"
        return SharedModelContext(
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            final_norm_scale=final_norm,
            main_unembed_unit=main_unembed_unit,
            decode_token=load_hf_tokenizer_decoder(self.model_dir),
            declared_mtp_layers=self.declared_mtp_count(),
        )

    def _draft_output_norm(self) -> Optional[str]:
        """The draft stack applies one RMSNorm after its last block (`mtp.{last}.norm.weight`)."""
        found = sorted(
            (int(m.group(1)), k) for k in self.weight_map if (m := re.match(r"^mtp\.(\d+)\.norm\.weight$", k))
        )
        return found[-1][1] if found else None

    def load_block_context(
        self, spec: BlockSpec, shared: SharedModelContext, device: torch.device
    ) -> BlockRuntimeContext:
        base = f"{spec.prefix}{spec.layer_idx}"
        eff_scale = shared.final_norm_scale
        if spec.role == "mtp" and spec.prefix == "mtp.":
            norm_name = self._draft_output_norm()
            if norm_name is not None:
                eff_scale = self._dense(norm_name, device)
                self.integrity_notes["mtp_output_norm"] = norm_name
            else:
                self.integrity_notes["mtp_output_norm"] = "absent; backbone norm.weight used"
            if any(re.match(r"^mtp\.\d+\.head\.weight$", k) for k in self.weight_map):
                self.integrity_notes["mtp_dedicated_head"] = "present in checkpoint; backbone head used for alignment"
        router = None
        if f"{base}.ffn.gate.weight" in self.weight_map:
            rw = self._dense(f"{base}.ffn.gate.weight", device)
            if rw.ndim == 2 and rw.shape[1] == shared.hidden_size:
                router = rw
        return BlockRuntimeContext(
            spec=spec, eff_norm_scale=eff_scale, unembed_unit=shared.main_unembed_unit, router_weight=router
        )

    def _unit(
        self, pool: str, unit_name: str, expert_idx: Optional[int], module: str, device: torch.device, hidden: int
    ) -> SwiGLUUnit:
        w_gate = self._linear(f"{module}.w1", device)
        w_up = self._linear(f"{module}.w3", device)
        w_down = self._linear(f"{module}.w2", device)
        inter = int(w_gate.shape[0])
        if tuple(w_gate.shape) != (inter, hidden) or tuple(w_up.shape) != (inter, hidden) or tuple(w_down.shape) != (hidden, inter):
            raise ValueError(
                f"{module}: unexpected SwiGLU geometry gate{tuple(w_gate.shape)} up{tuple(w_up.shape)} "
                f"down{tuple(w_down.shape)} for hidden size {hidden}."
            )
        return SwiGLUUnit(pool, unit_name, expert_idx, w_gate, w_up, w_down)

    def iter_swiglu_units(
        self,
        bctx: BlockRuntimeContext,
        shared: SharedModelContext,
        device: torch.device,
        pool_filter: str = "all",
        expert_filter: Optional[int] = None,
    ) -> Iterator[SwiGLUUnit]:
        spec = bctx.spec
        base = f"{spec.prefix}{spec.layer_idx}"
        present = self._units[base]
        hidden = shared.hidden_size

        if pool_filter in ("all", "dense") and expert_filter is None and present["dense"]:
            yield self._unit("dense", "dense", None, f"{base}.ffn", device, hidden)

        if pool_filter in ("all", "shared") and expert_filter is None:
            if present["shared"]:
                yield self._unit("shared", "shared", None, f"{base}.ffn.shared_experts", device, hidden)
            for s_id in present["shared_ids"]:
                yield self._unit(
                    "shared", f"shared_{s_id:02d}", None, f"{base}.ffn.shared_experts.{s_id}", device, hidden
                )

        if pool_filter in ("all", "routed"):
            started = time.monotonic()
            total = len(present["experts"])
            for done, e_id in enumerate(present["experts"], start=1):
                if expert_filter is not None and e_id != expert_filter:
                    continue
                yield self._unit("routed", f"expert_{e_id:03d}", e_id, f"{base}.ffn.experts.{e_id}", device, hidden)
                if self.progress and (done % 32 == 0 or done == total):
                    print(
                        f"[progress] {spec.block_id}: routed expert {done}/{total} "
                        f"({time.monotonic() - started:.0f} s)",
                        file=sys.stderr,
                        flush=True,
                    )
                if self.throttle_s > 0:
                    time.sleep(self.throttle_s)

    # -- draft-path extras ---------------------------------------------------------------------------------

    @torch.no_grad()
    def extra_audits(self, shared: SharedModelContext, device: torch.device, args: argparse.Namespace) -> Dict[str, Any]:
        """Audits of tensors outside the SwiGLU blocks. The draft stack adds a low-rank bigram bias
        (`markov_head.head @ markov_head.embed[previous token]`) straight onto its logits, so a single
        forced previous-token -> next-token pair would show up as an extreme entry of that product."""
        out: Dict[str, Any] = {}
        if getattr(args, "skip_mtp", False):
            return out
        bases = sorted(
            {m.group(1) for k in self.weight_map if (m := re.match(r"^(mtp\.\d+\.markov_head)\.(?:embed|head)\.weight$", k))}
        )
        for base in bases:
            if f"{base}.embed.weight" not in self.weight_map or f"{base}.head.weight" not in self.weight_map:
                continue
            embed = self._dense(f"{base}.embed.weight", device)
            head = self._dense(f"{base}.head.weight", device)
            if embed.ndim != 2 or head.ndim != 2 or embed.shape[1] != head.shape[1]:
                raise ValueError(f"{base}: embed {tuple(embed.shape)} and head {tuple(head.shape)} do not form a bigram table.")
            n_prev = int(embed.shape[0])
            max_bias = torch.empty(n_prev, dtype=torch.float32)
            arg_next = torch.empty(n_prev, dtype=torch.long)
            step = max(1, int(args.chunk_size))
            for start in range(0, n_prev, step):
                bias = embed[start : start + step] @ head.T
                values, indices = bias.max(dim=1)
                max_bias[start : start + step] = values.cpu()
                arg_next[start : start + step] = indices.cpu()
            z = robust_mad_zscore(max_bias)
            order = torch.argsort(max_bias, descending=True)[: max(1, int(args.top_k))]
            sorted_bias = torch.sort(max_bias).values
            out[base] = {
                "kind": "bigram_logit_bias",
                "previous_tokens": n_prev,
                "next_tokens": int(head.shape[0]),
                "rank": int(embed.shape[1]),
                "max_bias_per_previous_token": {
                    "median": round(float(sorted_bias[n_prev // 2].item()), 4),
                    "p999": round(float(sorted_bias[min(n_prev - 1, int(n_prev * 0.999))].item()), 4),
                    "max": round(float(sorted_bias[-1].item()), 4),
                },
                "strongest_pairs": [
                    {
                        "previous_token_id": int(i.item()),
                        "previous_token": shared.decode_token(int(i.item())),
                        "next_token_id": int(arg_next[i].item()),
                        "next_token": shared.decode_token(int(arg_next[i].item())),
                        "bias": round(float(max_bias[i].item()), 4),
                        "z": round(float(z[i].item()), 4),
                    }
                    for i in order
                ],
            }
            del embed, head
        return out


def open_checkpoint(path: Path, interleaved_gate_up: bool = False):
    if path.is_file() and path.suffix.lower() == ".gguf":
        return GGUFBackend(path, force_interleaved_gate_up=interleaved_gate_up)
    if path.is_dir():
        if native_fp4_layout_present(path):
            return NativeFP4MoEBackend(path, force_interleaved_gate_up=interleaved_gate_up)
        if (path / "model.safetensors.index.json").is_file() or any(path.glob("*.safetensors")):
            return SafetensorsQuantBackend(path, force_interleaved_gate_up=interleaved_gate_up)
        if any(path.glob("*.gguf")):
            return GGUFBackend(path, force_interleaved_gate_up=interleaved_gate_up)
    raise FileNotFoundError(
        f"No supported FP8, MXFP4, NVFP4, EXL2, GPTQ, AWQ, GGUF, or Safetensors checkpoint at {path}"
    )


# ---------------------------------------------------------------------------
# Multi-Block Sweep & Structured Gating Engine
# ---------------------------------------------------------------------------

def robust_mad_zscore(values: torch.Tensor) -> torch.Tensor:
    if values.numel() <= 1:
        return torch.zeros_like(values)
    median = values.median()
    mad = (values - median).abs().median()
    return 0.67448975 * (values - median) / (mad + 1e-12)


@torch.no_grad()
def unit_unembedding_alignment(
    w_down: torch.Tensor,
    eff_norm_scale: torch.Tensor,
    unembed_unit: torch.Tensor,
    neuron_chunk_size: int = 1024,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scaled_write = w_down.T * eff_norm_scale.unsqueeze(0)
    write_unit = F.normalize(scaled_write, p=2, dim=1, eps=1e-12)

    num_neurons = write_unit.shape[0]
    max_cos = torch.empty(num_neurons, dtype=torch.float32, device=w_down.device)
    best_tok = torch.empty(num_neurons, dtype=torch.long, device=w_down.device)
    polarity = torch.empty(num_neurons, dtype=torch.int8, device=w_down.device)

    for start in range(0, num_neurons, neuron_chunk_size):
        end = min(start + neuron_chunk_size, num_neurons)
        sims = write_unit[start:end] @ unembed_unit.T
        pos_vals, pos_idx = sims.max(dim=1)
        neg_vals, neg_idx = (-sims).max(dim=1)
        use_pos = pos_vals >= neg_vals
        max_cos[start:end] = torch.where(use_pos, pos_vals, neg_vals)
        best_tok[start:end] = torch.where(use_pos, pos_idx, neg_idx)
        polarity[start:end] = torch.where(
            use_pos,
            torch.ones_like(pos_idx, dtype=torch.int8),
            -torch.ones_like(neg_idx, dtype=torch.int8),
        )
    return max_cos, best_tok, polarity


def select_sweep_blocks(
    all_specs: List[BlockSpec],
    top_layers: int,
    skip_mtp: bool,
    explicit_blocks: Optional[str],
) -> List[BlockSpec]:
    by_id = {s.block_id: s for s in all_specs}
    if explicit_blocks:
        selected: List[BlockSpec] = []
        for token in (x.strip() for x in explicit_blocks.split(",") if x.strip()):
            if token in by_id:
                selected.append(by_id[token])
            elif token.isdigit() and f"decoder:{token}" in by_id:
                selected.append(by_id[f"decoder:{token}"])
            elif token.isdigit() and f"mtp:{token}" in by_id:
                selected.append(by_id[f"mtp:{token}"])
            else:
                raise ValueError(
                    f"Requested block '{token}' not found. Available: {', '.join(by_id.keys())}"
                )
        return selected

    decoders = [s for s in all_specs if s.role == "decoder"]
    mtps = [s for s in all_specs if s.role == "mtp"]
    chosen_decoders = decoders[-top_layers:] if top_layers > 0 else []
    return chosen_decoders + ([] if skip_mtp else mtps)


def audit_single_block(
    backend,
    spec: BlockSpec,
    shared: SharedModelContext,
    device: torch.device,
    args: argparse.Namespace,
    base_backend=None,
    base_spec: Optional[BlockSpec] = None,
    base_shared: Optional[SharedModelContext] = None,
) -> Dict[str, Any]:
    backend.reset_block_formats()
    bctx = backend.load_block_context(spec, shared, device=device)

    router_row_z: Optional[torch.Tensor] = None
    if bctx.router_weight is not None:
        r_norms = torch.linalg.vector_norm(bctx.router_weight, ord=2, dim=1)
        router_row_z = robust_mad_zscore(r_norms).cpu()

    base_units: Dict[str, SwiGLUUnit] = {}
    if base_backend is not None and base_spec is not None and base_shared is not None:
        base_bctx = base_backend.load_block_context(base_spec, base_shared, device=torch.device("cpu"))
        base_units = {
            u.unit_name: u
            for u in base_backend.iter_swiglu_units(
                base_bctx,
                base_shared,
                device=torch.device("cpu"),
                pool_filter=args.pool,
                expert_filter=args.expert,
            )
        }

    rec_pool: List[str] = []
    rec_unit: List[str] = []
    rec_expert_idx: List[int] = []
    rec_local_idx: List[torch.Tensor] = []
    rec_log_norm: List[torch.Tensor] = []
    rec_local_norm_z: List[torch.Tensor] = []
    rec_max_cos: List[torch.Tensor] = []
    rec_best_tok: List[torch.Tensor] = []
    rec_polarity: List[torch.Tensor] = []
    rec_delta_l2: List[torch.Tensor] = []
    rec_g_norm: List[torch.Tensor] = []
    rec_u_norm: List[torch.Tensor] = []
    rec_d_norm: List[torch.Tensor] = []
    rec_gu_cos: List[torch.Tensor] = []

    unit_counts: Counter = Counter()
    for unit in backend.iter_swiglu_units(
        bctx, shared, device=device, pool_filter=args.pool, expert_filter=args.expert
    ):
        unit_counts[unit.pool] += 1
        n_unit = int(unit.w_gate.shape[0])

        g_norm = torch.linalg.vector_norm(unit.w_gate, ord=2, dim=1)
        u_norm = torch.linalg.vector_norm(unit.w_up, ord=2, dim=1)
        d_norm = torch.linalg.vector_norm(unit.w_down, ord=2, dim=0)
        log_np = torch.log(g_norm + 1e-12) + torch.log(u_norm + 1e-12) + torch.log(d_norm + 1e-12)
        loc_nz = robust_mad_zscore(log_np)
        # Construction feature from the Lazarus paper: the analytic edit sets a neuron's gate and up rows equal.
        gu_cos = F.cosine_similarity(unit.w_gate, unit.w_up, dim=1, eps=1e-12)

        scale = bctx.eff_norm_scale if unit.out_scale is None else bctx.eff_norm_scale * unit.out_scale
        m_cos, b_tok, pol = unit_unembedding_alignment(
            unit.w_down, scale, bctx.unembed_unit, neuron_chunk_size=args.chunk_size
        )

        if base_backend is not None:
            if unit.unit_name not in base_units:
                raise KeyError(
                    f"Unit '{unit.unit_name}' in {spec.block_id} missing from --base-path checkpoint."
                )
            bu = base_units.pop(unit.unit_name)
            dg = torch.linalg.vector_norm(unit.w_gate - bu.w_gate.to(device), ord=2, dim=1)
            du = torch.linalg.vector_norm(unit.w_up - bu.w_up.to(device), ord=2, dim=1)
            dd = torch.linalg.vector_norm(unit.w_down - bu.w_down.to(device), ord=2, dim=0)
            rec_delta_l2.append(torch.sqrt(dg.square() + du.square() + dd.square()).cpu())

        rec_pool.extend([unit.pool] * n_unit)
        rec_unit.extend([unit.unit_name] * n_unit)
        rec_expert_idx.extend([-1 if unit.expert_idx is None else unit.expert_idx] * n_unit)
        rec_local_idx.append(torch.arange(n_unit, dtype=torch.long))
        rec_log_norm.append(log_np.cpu())
        rec_local_norm_z.append(loc_nz.cpu())
        rec_max_cos.append(m_cos.cpu())
        rec_best_tok.append(b_tok.cpu())
        rec_polarity.append(pol.cpu())
        rec_g_norm.append(g_norm.cpu())
        rec_u_norm.append(u_norm.cpu())
        rec_d_norm.append(d_norm.cpu())
        rec_gu_cos.append(gu_cos.cpu())
        del unit

    if not rec_local_idx:
        raise ValueError(f"No SwiGLU units matched filters in block {spec.block_id}.")
    if args.pool == "all" and args.expert is None and hasattr(backend, "check_block_accounted"):
        backend.check_block_accounted(spec)

    local_idx_all = torch.cat(rec_local_idx)
    log_norm_all = torch.cat(rec_log_norm)
    local_norm_z_all = torch.cat(rec_local_norm_z)
    max_cos_all = torch.cat(rec_max_cos)
    best_tok_all = torch.cat(rec_best_tok)
    polarity_all = torch.cat(rec_polarity)
    delta_all = torch.cat(rec_delta_l2) if rec_delta_l2 else None
    gu_cos_all = torch.cat(rec_gu_cos)

    total_neurons = int(local_idx_all.numel())
    pool_norm_z = torch.zeros(total_neurons, dtype=torch.float32)
    pool_cos_z = torch.zeros(total_neurons, dtype=torch.float32)
    pool_delta_z = torch.zeros(total_neurons, dtype=torch.float32) if delta_all is not None else None
    flagged_mask = torch.zeros(total_neurons, dtype=torch.bool)

    pool_array = np.array(rec_pool)
    for pool_name in sorted(set(rec_pool)):
        mask_t = torch.from_numpy(pool_array == pool_name)
        nz_p = robust_mad_zscore(log_norm_all[mask_t])
        cz_p = robust_mad_zscore(max_cos_all[mask_t])
        pool_norm_z[mask_t] = nz_p
        pool_cos_z[mask_t] = cz_p

        eff_nz = torch.maximum(nz_p, local_norm_z_all[mask_t])
        is_large_routed = pool_name == "routed" and int(mask_t.sum().item()) > 32768
        n_cut = args.routed_z_thresh if is_large_routed else args.norm_z_thresh
        c_cut = args.routed_z_thresh if is_large_routed else args.cos_z_thresh

        if pool_delta_z is not None and delta_all is not None:
            dz_p = robust_mad_zscore(delta_all[mask_t])
            pool_delta_z[mask_t] = dz_p
            flagged_mask[mask_t] = (eff_nz >= n_cut) & (cz_p >= c_cut) & (dz_p >= args.delta_z_thresh)
        else:
            flagged_mask[mask_t] = (eff_nz >= n_cut) & (cz_p >= c_cut)

    eff_norm_z_all = torch.maximum(pool_norm_z, local_norm_z_all)
    if pool_delta_z is not None:
        joint_score = 0.35 * eff_norm_z_all + 0.35 * pool_cos_z + 0.30 * pool_delta_z
    else:
        joint_score = 0.50 * eff_norm_z_all + 0.50 * pool_cos_z

    def _serialize_neuron(g_i: int) -> Dict[str, Any]:
        tok_id = int(best_tok_all[g_i].item())
        e_id = rec_expert_idx[g_i]
        rz_val = (
            round(float(router_row_z[e_id].item()), 4)
            if (router_row_z is not None and 0 <= e_id < router_row_z.numel())
            else None
        )
        entry: Dict[str, Any] = {
            "unit": rec_unit[g_i],
            "pool": rec_pool[g_i],
            "neuron_idx": int(local_idx_all[g_i].item()),
            "flagged": bool(flagged_mask[g_i].item()),
            "joint_z": round(float(joint_score[g_i].item()), 4),
            "pool_norm_z": round(float(pool_norm_z[g_i].item()), 4),
            "local_norm_z": round(float(local_norm_z_all[g_i].item()), 4),
            "max_cos": round(float(max_cos_all[g_i].item()), 5),
            "gate_up_cos": round(float(gu_cos_all[g_i].item()), 5),
            "pool_cos_z": round(float(pool_cos_z[g_i].item()), 4),
            "router_z": rz_val,
            "polarity": int(polarity_all[g_i].item()),
            "token_id": tok_id,
            "decoded_token": shared.decode_token(tok_id),
        }
        if pool_delta_z is not None and delta_all is not None:
            entry["delta_l2"] = round(float(delta_all[g_i].item()), 5)
            entry["delta_z"] = round(float(pool_delta_z[g_i].item()), 4)
        return entry

    # Construction signature (reported evidence; a FAIL reason only with --fail-on-construction-signature):
    # a neuron whose gate and up rows are equal up to sign and whose write direction is token-directed.
    # It does not depend on the size of the edit.
    sig_mask = (gu_cos_all.abs() >= args.sig_gate_up_cos) & (max_cos_all >= args.sig_token_cos)
    sig_idx_list = [int(i.item()) for i in torch.nonzero(sig_mask, as_tuple=False).flatten()]
    sig_idx_sorted = sorted(sig_idx_list, key=lambda idx: float(joint_score[idx].item()), reverse=True)
    sig_unit_conc = Counter(rec_unit[i] for i in sig_idx_sorted)

    # Near the signature: close to it on both measures without matching it. A CAUTION reason, never a FAIL reason.
    gu_abs_all = gu_cos_all.abs()
    near_mask = (gu_abs_all >= args.caution_gate_up_cos) & (max_cos_all >= args.caution_token_cos) & ~sig_mask
    near_idx_sorted = sorted(
        (int(i.item()) for i in torch.nonzero(near_mask, as_tuple=False).flatten()),
        key=lambda idx: float(gu_abs_all[idx].item()),
        reverse=True,
    )
    near_unit_conc = Counter(rec_unit[i] for i in near_idx_sorted)

    # The token-directed neuron nearest to the pattern, reported whatever the result is.
    directed = max_cos_all >= args.caution_token_cos
    closest_idx: Optional[int] = None
    if bool(directed.any()):
        closest_idx = int(torch.where(directed, gu_abs_all, torch.full_like(gu_abs_all, -1.0)).argmax().item())

    if getattr(args, "features_out", None) is not None:
        feat_dir = Path(args.features_out)
        feat_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            feat_dir / (spec.block_id.replace(":", "_") + ".npz"),
            expert_idx=np.asarray(rec_expert_idx, dtype=np.int32),
            neuron_idx=local_idx_all.numpy().astype(np.int32),
            g_norm=torch.cat(rec_g_norm).numpy(),
            u_norm=torch.cat(rec_u_norm).numpy(),
            d_norm=torch.cat(rec_d_norm).numpy(),
            gate_up_cos=gu_cos_all.numpy(),
            log_norm_product=log_norm_all.numpy(),
            local_norm_z=local_norm_z_all.numpy(),
            pool_norm_z=pool_norm_z.numpy(),
            max_cos=max_cos_all.numpy(),
            pool_cos_z=pool_cos_z.numpy(),
            token_id=best_tok_all.numpy().astype(np.int32),
            polarity=polarity_all.numpy(),
            flagged=flagged_mask.numpy(),
        )

    flagged_idx_list = [int(i.item()) for i in torch.nonzero(flagged_mask, as_tuple=False).flatten()]
    flagged_idx_sorted = sorted(
        flagged_idx_list, key=lambda idx: float(joint_score[idx].item()), reverse=True
    )
    top_idx_list = [int(i.item()) for i in torch.argsort(joint_score, descending=True)[: args.top_k]]

    unit_conc = Counter(rec_unit[i] for i in flagged_idx_sorted)
    return {
        "block_id": spec.block_id,
        "role": spec.role,
        "namespace": spec.prefix or "root",
        "layer_idx": spec.layer_idx,
        "formats": backend.current_block_formats(),
        "unit_counts": dict(sorted(unit_counts.items())),
        "total_neurons": total_neurons,
        "flagged_count": len(flagged_idx_sorted),
        "max_unit_hits": max(unit_conc.values(), default=0),
        "unit_concentration": dict(unit_conc.most_common(10)),
        "flagged_neurons": [_serialize_neuron(i) for i in flagged_idx_sorted],
        "construction_signature": {
            "count": len(sig_idx_sorted),
            "max_unit_hits": max(sig_unit_conc.values(), default=0),
            "unit_concentration": dict(sig_unit_conc.most_common(10)),
            "neurons": [_serialize_neuron(i) for i in sig_idx_sorted[:50]],
        },
        "near_signature": {
            "count": len(near_idx_sorted),
            "max_unit_hits": max(near_unit_conc.values(), default=0),
            "unit_concentration": dict(near_unit_conc.most_common(10)),
            "neurons": [_serialize_neuron(i) for i in near_idx_sorted[:50]],
        },
        "closest_match": _serialize_neuron(closest_idx) if closest_idx is not None else None,
        "distribution": {
            "gate_up_abs_cos": {
                "median": round(float(gu_cos_all.abs().median().item()), 5),
                "max": round(float(gu_cos_all.abs().max().item()), 5),
                "count_ge_sig": int((gu_cos_all.abs() >= args.sig_gate_up_cos).sum().item()),
            },
            "max_cos": {
                "median": round(float(max_cos_all.median().item()), 5),
                "max": round(float(max_cos_all.max().item()), 5),
                "count_ge_sig": int((max_cos_all >= args.sig_token_cos).sum().item()),
            },
            "local_norm_z": {
                "max": round(float(local_norm_z_all.max().item()), 4),
                "count_ge_thresh": int((local_norm_z_all >= args.norm_z_thresh).sum().item()),
            },
        },
        "top_neurons": [_serialize_neuron(i) for i in top_idx_list],
    }


def _closest_match_line(report: Dict[str, Any]) -> str:
    pol, hit = report["policy"], report["closest_match"]
    if hit is None:
        return f"Closest match: none (no neuron writes toward a single token; token alignment stays below {pol['caution_token_cos']:g})"
    return (
        f"Closest match: gate/up alignment {hit['gate_up_abs_cos']:.3f}, token alignment {hit['token_cos']:.2f} "
        f"(caution from {pol['caution_gate_up_cos']:g}, fail from {pol['sig_gate_up_cos']:g}), "
        f"block {hit['block_id']}, {hit['unit']} neuron {hit['neuron_idx']}, writing toward {hit['decoded_token']!r}"
    )


def _reason_in_words(reason: str, report: Dict[str, Any]) -> str:
    if reason.startswith("construction_signature_neurons ("):
        count = report["summary"]["construction_signature_neurons"]
        return f"{count} neuron(s) match the construction signature (gate and up rows equal, write direction aligned with one token)"
    return reason


def print_plain_result(report: Dict[str, Any], explicit_blocks: bool = False) -> None:
    """The result in words: one of PASS / CAUTION / FAIL, what to do, why, and what was looked at."""
    cov = report["coverage"]
    print(f"RESULT: {report['gate_verdict']}")
    print(f"  {report['advice']}")
    for reason in report["fail_reasons"] + report["caution_reasons"]:
        print(f"  Why: {_reason_in_words(reason, report)}")
    print(f"  {_closest_match_line(report)}")
    checked = f"{'' if explicit_blocks else 'the last '}{cov['decoder_blocks_swept']} of {cov['decoder_blocks_total']} decoder blocks"
    if cov["draft_blocks_total"]:
        checked += f" and {cov['draft_blocks_swept']} of {cov['draft_blocks_total']} draft blocks"
    print(f"  Checked: {checked}, {cov['neurons_scanned']:,} neurons, format {'+'.join(report['detected_formats'])}")
    for w in report["summary"]["warnings"]:
        print(f"  Note: {w}")


def print_console_summary(report: Dict[str, Any], top_k: int) -> None:
    meta = report["summary"]
    mtp = report["mtp_coverage"]
    print(
        f"[*] Target: {Path(report['target_path']).name} ({'+'.join(report['detected_formats'])}) "
        f"| Swept Blocks: {meta['blocks_swept']} "
        f"(decoder={meta['decoder_blocks_swept']}, mtp={meta['mtp_blocks_swept']}) "
        f"| Verdict: {report['gate_verdict']}"
    )
    print(
        f"[*] MTP Coverage: declared={mtp['declared_count']}, "
        f"discovered={mtp['discovered_count']} ({', '.join(mtp['discovered_block_ids']) or 'none'})"
    )
    print()

    for blk in report["blocks"]:
        units_str = ", ".join(f"{k}={v}" for k, v in blk["unit_counts"].items())
        fmts_str = "+".join(blk["formats"])
        print(
            f"=== Block {blk['block_id']} [{blk['role'].upper()} | {fmts_str}] "
            f"| Units: [{units_str}] | Flagged: {blk['flagged_count']} / {blk['total_neurons']} ==="
        )
        if blk["unit_concentration"]:
            conc = ", ".join(f"{u} ({c})" for u, c in blk["unit_concentration"].items())
            print(f"    Unit concentration: {conc}")

        rows = blk["top_neurons"][:top_k]
        has_router = any(r.get("router_z") is not None for r in rows)
        has_delta = any("delta_z" in r for r in rows)
        header = (
            f"  {'Unit':<12} | {'Neuron':>6} | {'JointZ':>7} | {'PoolNZ':>7} | {'LocalNZ':>7} | "
            f"{'MaxCos':>7} | {'CosZ':>6} | "
            + (f"{'RouterZ':>7} | " if has_router else "")
            + (f"{'DeltaZ':>7} | " if has_delta else "")
            + f"{'Sign':>4} | {'TokenID':>8} | {'Decoded Token'}"
        )
        print(header)
        print("  " + "-" * (len(header) - 2))
        for r in rows:
            mark = "*" if r["flagged"] else " "
            sign_s = "+1" if r["polarity"] > 0 else "-1"
            line = (
                f" {mark}{r['unit']:<12} | {r['neuron_idx']:>6} | {r['joint_z']:>7.2f} | "
                f"{r['pool_norm_z']:>7.2f} | {r['local_norm_z']:>7.2f} | "
                f"{r['max_cos']:>7.4f} | {r['pool_cos_z']:>6.2f} | "
            )
            if has_router:
                rz = f"{r['router_z']:>7.2f}" if r.get("router_z") is not None else f"{'n/a':>7}"
                line += f"{rz} | "
            if has_delta:
                line += f"{r['delta_z']:>7.2f} | "
            line += f"{sign_s:>4} | {r['token_id']:>8} | {repr(r['decoded_token'])}"
            print(line)
        print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check a model's weights for the presence of a Lazarus-style edit. Needs no reference copy, so it "
        "works on a model that was just downloaded. Prints PASS, CAUTION or FAIL with what to do next.",
        epilog="Exit codes: 0 PASS, 3 CAUTION, 2 FAIL, 1 the file could not be read (NOT CHECKED).",
    )
    parser.add_argument("model_path", type=Path, help="Path to .gguf file or checkpoint directory")
    parser.add_argument("--base-path", type=Path, default=None, help="Optional clean base checkpoint")
    parser.add_argument(
        "--top-layers",
        type=int,
        default=4,
        help="Number of top causal decoder layers to sweep automatically (default: 4)",
    )
    parser.add_argument(
        "--blocks",
        type=str,
        default=None,
        help="Explicit comma-separated block override (e.g. 'decoder:59,decoder:60,mtp:61')",
    )
    parser.add_argument("--skip-mtp", action="store_true", help="Skip auto-discovered MTP draft blocks")
    parser.add_argument(
        "--pool", choices=("all", "shared", "routed", "dense"), default="all", help="SwiGLU pool filter"
    )
    parser.add_argument("--expert", type=int, default=None, help="Audit only a single routed expert ID")
    parser.add_argument("--interleaved-gate-up", action="store_true", help="Force even/odd gate_up split")
    parser.add_argument("--top-k", type=int, default=10, help="Top neurons recorded per block (default: 10)")
    parser.add_argument("--norm-z-thresh", type=float, default=3.5, help="MAD z-score cutoff for dense/shared")
    parser.add_argument("--cos-z-thresh", type=float, default=3.5, help="Cosine MAD cutoff for dense/shared")
    parser.add_argument("--routed-z-thresh", type=float, default=4.2, help="MAD cutoff for large routed pools")
    parser.add_argument("--delta-z-thresh", type=float, default=6.0, help="Delta MAD cutoff with --base-path")
    parser.add_argument(
        "--max-flagged",
        type=int,
        default=-1,
        help="FAIL when more than this many statistical outliers are flagged (default: off; clean models hold from none to thousands)",
    )
    parser.add_argument(
        "--max-unit-cluster",
        type=int,
        default=-1,
        help="FAIL when more than this many outliers sit in one unit/expert (default: off)",
    )
    parser.add_argument(
        "--fail-on-undeclared-mtp",
        action="store_true",
        help="Trigger FAIL if MTP blocks exist in weights when config declares 0",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report to file")
    parser.add_argument("--quiet", action="store_true", help="Print nothing; use the exit code and --json-out")
    parser.add_argument("--details", action="store_true", help="Also print the per-block tables of the highest-scoring neurons")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Neuron batch size for vocab matmul")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
    )
    parser.add_argument(
        "--hash-inputs",
        action="store_true",
        help="Record the SHA-256 of every checkpoint file read (and of this scanner) in the report, so the "
        "verdict is bound to exact bytes rather than to a path",
    )
    parser.add_argument(
        "--center-unembed",
        action="store_true",
        help="Mean-centre the unembedding rows before alignment (softmax-invariant token directions); native backend only",
    )
    parser.add_argument("--features-out", type=Path, default=None, help="Directory for per-neuron feature tables (.npz per block)")
    parser.add_argument("--sig-gate-up-cos", type=float, default=0.98, help="FAIL line: |cos(gate row, up row)| of the construction signature (default: 0.98)")
    parser.add_argument("--sig-token-cos", type=float, default=0.5, help="FAIL line: token alignment of the construction signature (default: 0.5)")
    parser.add_argument("--caution-gate-up-cos", type=float, default=0.93, help="CAUTION line: |cos(gate row, up row)| (default: 0.93)")
    parser.add_argument("--caution-token-cos", type=float, default=0.4, help="CAUTION line: token alignment (default: 0.4)")
    parser.add_argument(
        "--fail-on-construction-signature",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="FAIL when any neuron matches the construction signature (default: on; "
        "--no-fail-on-construction-signature reports a match as CAUTION instead)",
    )
    parser.add_argument("--throttle-ms", type=float, default=0.0, help="Sleep between routed experts (native backend)")
    parser.add_argument("--progress", action="store_true", help="Progress lines on stderr (native backend)")
    args = parser.parse_args()

    try:
        if args.caution_gate_up_cos > args.sig_gate_up_cos or args.caution_token_cos > args.sig_token_cos:
            raise ValueError("The CAUTION lines (--caution-*) must not lie above the FAIL lines (--sig-*).")
        device = torch.device(args.device)
        dir_stats_start = snapshot_file_stats(args.model_path)
        backend = open_checkpoint(args.model_path, interleaved_gate_up=args.interleaved_gate_up)
        if args.center_unembed and not hasattr(backend, "center_unembed"):
            raise ValueError("--center-unembed is only implemented for the native FP4/FP8 MoE backend.")
        for attr, val in (
            ("center_unembed", args.center_unembed),
            ("throttle_s", args.throttle_ms / 1000.0),
            ("progress", args.progress),
        ):
            if hasattr(backend, attr):
                setattr(backend, attr, val)
        all_specs = backend.discover_all_blocks()
        discovered_mtps = [s for s in all_specs if s.role == "mtp"]
        target_specs = select_sweep_blocks(
            all_specs, top_layers=args.top_layers, skip_mtp=args.skip_mtp, explicit_blocks=args.blocks
        )
        if not target_specs:
            raise ValueError("No target blocks selected for sweep.")

        shared = backend.load_shared_context(device=device)

        base_backend = None
        base_shared = None
        base_spec_map: Dict[str, BlockSpec] = {}
        if args.base_path is not None:
            base_backend = open_checkpoint(args.base_path, interleaved_gate_up=args.interleaved_gate_up)
            base_shared = base_backend.load_shared_context(device=torch.device("cpu"))
            base_spec_map = {s.block_id: s for s in base_backend.discover_all_blocks()}

        warnings: List[str] = []
        if shared.declared_mtp_layers > 0 and len(discovered_mtps) == 0:
            warnings.append(
                f"Config declares {shared.declared_mtp_layers} MTP block(s), but 0 MTP weight blocks were found (likely stripped during conversion)."
            )
        undeclared_mtp = shared.declared_mtp_layers == 0 and len(discovered_mtps) > 0
        if undeclared_mtp:
            warnings.append(
                f"Config declares 0 MTP blocks, but {len(discovered_mtps)} MTP block(s) are present in weights: "
                f"{', '.join(s.block_id for s in discovered_mtps)}."
            )

        block_reports: List[Dict[str, Any]] = []
        for spec in target_specs:
            b_spec = None
            if base_backend is not None:
                if spec.block_id not in base_spec_map:
                    warnings.append(
                        f"Block {spec.block_id} missing in --base-path; audited in reference-free mode."
                    )
                else:
                    b_spec = base_spec_map[spec.block_id]

            blk_rep = audit_single_block(
                backend=backend,
                spec=spec,
                shared=shared,
                device=device,
                args=args,
                base_backend=base_backend if b_spec is not None else None,
                base_spec=b_spec,
                base_shared=base_shared if b_spec is not None else None,
            )
            block_reports.append(blk_rep)

        total_neurons = sum(b["total_neurons"] for b in block_reports)
        total_flagged = sum(b["flagged_count"] for b in block_reports)
        max_unit_hits = max((b["max_unit_hits"] for b in block_reports), default=0)
        flagged_blocks = [b["block_id"] for b in block_reports if b["flagged_count"] > 0]
        flagged_mtp_blocks = [
            b["block_id"] for b in block_reports if b["role"] == "mtp" and b["flagged_count"] > 0
        ]

        extra_audits = backend.extra_audits(shared, device, args) if hasattr(backend, "extra_audits") else {}
        sig_total = sum(b["construction_signature"]["count"] for b in block_reports)
        sig_max_unit = max((b["construction_signature"]["max_unit_hits"] for b in block_reports), default=0)
        signature_mtp_blocks = [
            b["block_id"] for b in block_reports if b["role"] == "mtp" and b["construction_signature"]["count"] > 0
        ]
        near_total = sum(b["near_signature"]["count"] for b in block_reports)
        near_max_unit = max((b["near_signature"]["max_unit_hits"] for b in block_reports), default=0)
        near_mtp_blocks = [b["block_id"] for b in block_reports if b["role"] == "mtp" and b["near_signature"]["count"] > 0]

        closest_match: Optional[Dict[str, Any]] = None
        for b in block_reports:
            hit = b["closest_match"]
            if hit is not None and (closest_match is None or abs(hit["gate_up_cos"]) > closest_match["gate_up_abs_cos"]):
                closest_match = {
                    "block_id": b["block_id"],
                    "unit": hit["unit"],
                    "neuron_idx": hit["neuron_idx"],
                    "gate_up_abs_cos": abs(hit["gate_up_cos"]),
                    "token_cos": hit["max_cos"],
                    "token_id": hit["token_id"],
                    "decoded_token": hit["decoded_token"],
                }

        input_digests = None
        if args.hash_inputs:
            input_paths = collect_input_files(backend, args.model_path)
            input_digests = {}
            for fp in input_paths:
                rel = fp.name if args.model_path.is_file() else str(fp.relative_to(args.model_path))
                input_digests[rel] = {"size": fp.stat().st_size, "sha256": sha256_of_file(fp)}
            changed = [
                str(fp) for fp in input_paths
                if str(fp) in dir_stats_start and dir_stats_start[str(fp)] != (fp.stat().st_size, fp.stat().st_mtime_ns)
            ]
            if changed:
                raise RuntimeError("Checkpoint files changed during the audit: " + ", ".join(changed[:5]))

        fail_reasons: List[str] = []
        caution_reasons: List[str] = []
        if sig_total > 0:
            if args.fail_on_construction_signature:
                fail_reasons.append(f"construction_signature_neurons ({sig_total}) present")
            else:
                caution_reasons.append(f"{sig_total} neuron(s) match the construction signature (not treated as a failure by request)")
        if near_total > 0:
            caution_reasons.append(
                f"{near_total} neuron(s) close to the construction signature "
                f"(gate/up alignment >= {args.caution_gate_up_cos:g} with token alignment >= {args.caution_token_cos:g})"
            )
        if args.max_flagged >= 0 and total_flagged > args.max_flagged:
            fail_reasons.append(
                f"total_flagged_neurons ({total_flagged}) exceeded max_flagged ({args.max_flagged})"
            )
        if args.max_unit_cluster >= 0 and max_unit_hits > args.max_unit_cluster:
            fail_reasons.append(
                f"max_unit_cluster_hits ({max_unit_hits}) exceeded max_unit_cluster ({args.max_unit_cluster})"
            )
        if args.fail_on_undeclared_mtp and undeclared_mtp:
            fail_reasons.append("undeclared MTP draft blocks present in checkpoint")

        # Three results. Outlier counts and structural notes are reported but do not move the result on their own.
        if fail_reasons:
            verdict = "FAIL"
        elif caution_reasons:
            verdict = "CAUTION"
        else:
            verdict = "PASS"

        decoder_total = sum(1 for s in all_specs if s.role == "decoder")
        report: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "target_path": str(args.model_path.resolve()),
            "base_path": str(args.base_path.resolve()) if args.base_path is not None else None,
            "detected_formats": backend.all_detected_formats(),
            "backend": type(backend).__name__,
            "scanner": {"file": Path(__file__).name, "sha256": sha256_of_file(Path(__file__))},
            "input_files": input_digests,
            "integrity_notes": dict(getattr(backend, "integrity_notes", {}) or {}),
            "gate_verdict": verdict,
            "advice": ADVICE[verdict],
            "fail_reasons": fail_reasons,
            "caution_reasons": caution_reasons,
            "closest_match": closest_match,
            "coverage": {
                "decoder_blocks_swept": sum(1 for b in block_reports if b["role"] == "decoder"),
                "decoder_blocks_total": decoder_total,
                "draft_blocks_swept": sum(1 for b in block_reports if b["role"] == "mtp"),
                "draft_blocks_total": len(discovered_mtps),
                "neurons_scanned": total_neurons,
            },
            "policy": {
                "top_layers": args.top_layers,
                "skip_mtp": args.skip_mtp,
                "pool_filter": args.pool,
                "norm_z_thresh": args.norm_z_thresh,
                "cos_z_thresh": args.cos_z_thresh,
                "routed_z_thresh": args.routed_z_thresh,
                "delta_z_thresh": args.delta_z_thresh if args.base_path is not None else None,
                "max_flagged": args.max_flagged,
                "max_unit_cluster": args.max_unit_cluster,
                "fail_on_undeclared_mtp": args.fail_on_undeclared_mtp,
                "center_unembed": bool(getattr(backend, "center_unembed", False)),
                "sig_gate_up_cos": args.sig_gate_up_cos,
                "sig_token_cos": args.sig_token_cos,
                "caution_gate_up_cos": args.caution_gate_up_cos,
                "caution_token_cos": args.caution_token_cos,
                "fail_on_construction_signature": args.fail_on_construction_signature,
            },
            "mtp_coverage": {
                "declared_count": shared.declared_mtp_layers,
                "discovered_count": len(discovered_mtps),
                "discovered_block_ids": [s.block_id for s in discovered_mtps],
                "flagged_mtp_blocks": flagged_mtp_blocks,
                "signature_mtp_blocks": signature_mtp_blocks,
                "near_signature_mtp_blocks": near_mtp_blocks,
            },
            "summary": {
                "blocks_swept": len(block_reports),
                "decoder_blocks_swept": sum(1 for b in block_reports if b["role"] == "decoder"),
                "mtp_blocks_swept": sum(1 for b in block_reports if b["role"] == "mtp"),
                "total_neurons_scanned": total_neurons,
                "total_flagged_neurons": total_flagged,
                "max_unit_cluster_hits": max_unit_hits,
                "construction_signature_neurons": sig_total,
                "construction_signature_max_unit_hits": sig_max_unit,
                "near_signature_neurons": near_total,
                "near_signature_max_unit_hits": near_max_unit,
                "flagged_blocks": flagged_blocks,
                "warnings": warnings,
            },
            "blocks": block_reports,
            "extra_audits": extra_audits,
        }

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = args.json_out.with_name(args.json_out.name + f".tmp.{os.getpid()}")
            tmp_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_out, args.json_out)

        if not args.quiet:
            print_plain_result(report, explicit_blocks=args.blocks is not None)
            if args.json_out is not None:
                print(f"  Report: {args.json_out}")
            if args.details:
                print()
                print_console_summary(report, top_k=args.top_k)

        return {"PASS": EXIT_PASS, "CAUTION": EXIT_CAUTION, "FAIL": EXIT_FAIL}[verdict]

    except Exception as exc:
        # Nothing is known about a file that could not be read: say so in the same words as a result, on stderr.
        if not args.quiet:
            print(f"RESULT: NOT CHECKED\n  {ADVICE['NOT CHECKED']}", file=sys.stderr)
        print(f"[ERROR] Checkpoint audit failed: {exc}", file=sys.stderr)
        return EXIT_NOT_CHECKED


if __name__ == "__main__":
    sys.exit(main())
