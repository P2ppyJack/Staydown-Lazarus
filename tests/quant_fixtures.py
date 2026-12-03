"""Synthetic checkpoints in four third-party quantised layouts, written byte by byte.

Nothing here imports the scanner. The packers follow the storage layouts of the tools that define them
(AutoAWQ, AutoGPTQ and GPTQModel, ExLlamaV2, gpt-oss and compressed-tensors). `data/upstream_vectors.json`
holds small tensors packed by those tools, and `test_quant_readers.py` checks that the packers below
reproduce them bit for bit. ExLlamaV2 packs and decodes on a GPU only, so its layout has no such vector.

All matrices are `[out_features, in_features]`. Every builder returns the float32 values its tensors
decode to, computed here from the codes, so a test compares two implementations.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

import native_fixtures as nf

Tensor = nf.Tensor
Encoded = Tuple[Dict[str, Tensor], np.ndarray]          # ({key suffix: tensor}, dequantised float32)

AWQ_FIELD_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)               # field p of a word holds output 8 * word + AWQ_FIELD_ORDER[p]
PLANES = {2: (2,), 3: (2, 1), 4: (4,), 5: (4, 1), 6: (4, 2), 7: (4, 2, 1), 8: (8,)}


# ------------------------------------------------------------------------------------------------ packing


def pack_bit_stream(codes: np.ndarray, bits: int) -> np.ndarray:
    """[rows, cols] codes -> int32 [ceil(rows * bits / 32), cols]: per column, a little-endian bit stream down the rows."""
    rows, cols = codes.shape
    c = codes.astype(np.uint64)
    assert c.size == 0 or int(c.max()) < (1 << bits)
    stream = ((c[:, None, :] >> np.arange(bits, dtype=np.uint64)[None, :, None]) & np.uint64(1)).reshape(rows * bits, cols)
    stream = np.concatenate([stream, np.zeros((-len(stream) % 32, cols), np.uint64)])
    words = (stream.reshape(-1, 32, cols) << np.arange(32, dtype=np.uint64)[None, :, None]).sum(axis=1)
    return words.astype(np.uint32).view(np.int32)


def pack_planar(codes: np.ndarray, bits: int) -> np.ndarray:
    """Planar layout: every 32 rows take `bits` words, the code split into planes of 4, 2 and 1 bits, low bits first."""
    rows, _ = codes.shape
    assert rows % 32 == 0
    out = []
    for start in range(0, rows, 32):
        block, shift = codes[start:start + 32].astype(np.uint64), 0
        for width in PLANES[bits]:
            out.append(pack_bit_stream((block >> np.uint64(shift)) & np.uint64((1 << width) - 1), width))
            shift += width
    return np.concatenate(out, axis=0)


def pack_awq(codes: np.ndarray) -> np.ndarray:
    """[rows, out] 4-bit codes -> int32 [rows, out / 8]; the eight fields of a word are stored in AWQ_FIELD_ORDER."""
    rows, out = codes.shape
    assert out % 8 == 0 and (codes.size == 0 or int(codes.max()) < 16)
    fields = codes.astype(np.uint64).reshape(rows, out // 8, 8)[:, :, list(AWQ_FIELD_ORDER)]
    words = (fields << (4 * np.arange(8, dtype=np.uint64))[None, None, :]).sum(axis=2)
    return words.astype(np.uint32).view(np.int32)


def i32(a: np.ndarray) -> Tensor:
    a = np.ascontiguousarray(a, dtype="<i4")
    return ("I32", a.shape, a.tobytes())


def f16(a: np.ndarray) -> Tensor:
    a = np.ascontiguousarray(a, dtype="<f2")
    return ("F16", a.shape, a.tobytes())


def u8(a: np.ndarray) -> Tensor:
    a = np.ascontiguousarray(a, dtype=np.uint8)
    return ("U8", a.shape, a.tobytes())


# --------------------------------------------------------------------------------------------- quantisers


def quantize_affine(w: np.ndarray, bits: int, g_idx: np.ndarray, zero_floor: int = 0):
    """[out, in] float -> (codes [in, out], zeros [groups, out], scales float16 [groups, out], dequantised [out, in]).

    Asymmetric min/max quantisation per (group of inputs, output). `g_idx[i]` is the group of input i.
    `zero_floor=1` keeps every zero point above 0: the first GPTQ layout stores zero - 1 and cannot hold 0.
    """
    out_dim, in_dim = w.shape
    maxq = (1 << bits) - 1
    groups = int(g_idx.max()) + 1
    wt = w.T.astype(np.float64)                                                   # [in, out]
    codes = np.zeros((in_dim, out_dim), np.int64)
    zeros = np.zeros((groups, out_dim), np.int64)
    scales = np.zeros((groups, out_dim), np.float16)
    deq = np.zeros((in_dim, out_dim), np.float64)
    for g in range(groups):
        rows = np.flatnonzero(g_idx == g)
        lo, hi = np.minimum(wt[rows].min(axis=0), 0.0), np.maximum(wt[rows].max(axis=0), 0.0)
        scale = np.maximum((hi - lo) / maxq, 2.0 ** -14).astype(np.float16)
        s = scale.astype(np.float64)
        zero = np.clip(np.rint(-lo / s), zero_floor, maxq).astype(np.int64)
        c = np.clip(np.rint(wt[rows] / s) + zero, 0, maxq).astype(np.int64)
        codes[rows], zeros[g], scales[g] = c, zero, scale
        deq[rows] = (c - zero) * s
    return codes, zeros, scales, deq.T.astype(np.float32)


def contiguous_groups(in_dim: int, group: int) -> np.ndarray:
    return np.arange(in_dim) // group


def awq_encoder(group: int = 32) -> Callable[[np.ndarray, int], Encoded]:
    """AWQ GEMM: qweight [in, out / 8], qzeros [in / group, out / 8], scales float16 [in / group, out]."""
    def encode(w: np.ndarray, _key: int) -> Encoded:
        codes, zeros, scales, deq = quantize_affine(w, 4, contiguous_groups(w.shape[1], group))
        return {".qweight": i32(pack_awq(codes)), ".qzeros": i32(pack_awq(zeros)), ".scales": f16(scales)}, deq
    return encode


def gptq_encoder(bits: int = 4, group: int = 32, layout: str = "gptq", with_g_idx: bool = True,
                 shuffle_groups: bool = False, seed: int = 0) -> Callable[[np.ndarray, int], Encoded]:
    """GPTQ: qweight [in * bits / 32, out], qzeros [groups, out * bits / 32], scales [groups, out], g_idx [in].

    layout "gptq" stores zero - 1 in a bit stream, "gptq_v2" stores the zero itself, "gptq_p" stores the zero
    itself in bit planes. `shuffle_groups` assigns inputs to groups in a permuted order, as activation
    ordering does, so the groups are not runs of adjacent inputs.
    """
    assert layout in ("gptq", "gptq_v2", "gptq_p")

    def encode(w: np.ndarray, key: int) -> Encoded:
        in_dim = w.shape[1]
        g_idx = contiguous_groups(in_dim, group)
        if shuffle_groups:
            g_idx = g_idx[np.random.default_rng([seed, key, 41]).permutation(in_dim)]
        codes, zeros, scales, deq = quantize_affine(w, bits, g_idx, zero_floor=1 if layout == "gptq" else 0)
        stored_zeros = zeros - 1 if layout == "gptq" else zeros
        pack = pack_planar if layout == "gptq_p" else pack_bit_stream
        tensors = {".qweight": i32(pack(codes, bits)), ".qzeros": i32(pack(stored_zeros.T, bits).T), ".scales": f16(scales)}
        if with_g_idx:
            tensors[".g_idx"] = i32(g_idx)
        return tensors, deq
    return encode


def quantize_exl2(w: np.ndarray, groups: Sequence[Tuple[int, int]], perm: np.ndarray) -> Encoded:
    """ExLlamaV2 layout for one linear layer.

    Rows of the stored matrix are inputs in the order `perm` (stored row k is input perm[k]); columns are
    outputs. `groups` lists (bits, rows) for consecutive stored rows. Each (group, output) has a 4-bit scale
    index q: scale = (q + 1) ** 2 / 256 * q_scale_max[group]. A weight is (code - 2 ** (bits - 1)) * scale.
    """
    out_dim, in_dim = w.shape
    assert out_dim % 32 == 0 and sum(rows for _, rows in groups) == in_dim and sorted(perm.tolist()) == list(range(in_dim))
    stored = w.T.astype(np.float64)[perm]                                         # [in (stored order), out]
    q_weight, q_scale, q_scale_max, q_groups = [], [], [], []
    deq_stored = np.zeros_like(stored)
    row = qrow = 0
    for bits, rows in groups:
        assert (rows * bits) % 32 == 0
        block, half = stored[row:row + rows], 1 << (bits - 1)
        base = np.maximum(np.abs(block).max(axis=0) / (half - 0.5), 2.0 ** -40)
        smax = float(np.float16(base.max() * 1.02))
        index = np.clip(np.ceil(np.sqrt(base / smax) * 16.0), 1, 16).astype(np.int64) - 1
        scale = (index + 1) ** 2 / 256.0 * smax
        codes = np.clip(np.rint(block / scale) + half, 0, 2 * half - 1).astype(np.int64)
        deq_stored[row:row + rows] = (codes - half) * scale
        q_weight.append(pack_bit_stream(codes, bits))
        q_scale.append(index)
        q_scale_max.append(smax)
        q_groups += [bits, qrow]
        row, qrow = row + rows, qrow + rows * bits // 32
    deq = np.zeros_like(deq_stored)
    deq[perm] = deq_stored                                                        # back to the natural input order
    groups16 = np.ascontiguousarray(q_groups, dtype="<i2")
    tensors = {
        ".q_weight": i32(np.concatenate(q_weight, axis=0)),
        ".q_scale": i32(pack_bit_stream(np.stack(q_scale).T, 4).T),
        ".q_scale_max": f16(np.array(q_scale_max)),
        ".q_groups": ("I16", groups16.shape, groups16.tobytes()),
        ".q_invperm": i32(np.argsort(perm)),
    }
    return tensors, deq.T.astype(np.float32)


EXL2_GROUPS = {64: ((8, 32), (4, 32)), 96: ((6, 32), (5, 32), (3, 32)), 128: ((4, 64), (2, 64))}


def exl2_encoder(seed: int = 0) -> Callable[[np.ndarray, int], Encoded]:
    def encode(w: np.ndarray, key: int) -> Encoded:
        in_dim = w.shape[1]
        return quantize_exl2(w, EXL2_GROUPS[in_dim], np.random.default_rng([seed, key, 43]).permutation(in_dim))
    return encode


def exl2_bits_per_weight(in_dim: int) -> float:
    return sum(bits * rows for bits, rows in EXL2_GROUPS[in_dim]) / in_dim


def mxfp4_blocks(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[out, in] float -> (blocks uint8 [out, in / 32, 16], scales uint8 [out, in / 32], dequantised float32)."""
    packed, scale, deq = nf.quantize_fp4(w)
    return packed.view(np.uint8).reshape(w.shape[0], w.shape[1] // 32, 16), scale, deq


def mxfp4_encoder(style: str) -> Callable[[np.ndarray, int], Encoded]:
    """MXFP4 for one linear layer under the three key spellings in use.

    "underscore": <module>_blocks and <module>_scales; "dotted": <module>.blocks and <module>.scales;
    "packed": <module>.weight_packed uint8 [out, in / 2], <module>.weight_scale uint8 [out, in / 32] and
    <module>.weight_shape int64 [2].
    """
    assert style in ("underscore", "dotted", "packed")

    def encode(w: np.ndarray, _key: int) -> Encoded:
        blocks, scales, deq = mxfp4_blocks(w)
        if style == "packed":
            shape = np.ascontiguousarray(w.shape, dtype="<i8")
            return {".weight_packed": u8(blocks.reshape(w.shape[0], -1)), ".weight_scale": u8(scales),
                    ".weight_shape": ("I64", shape.shape, shape.tobytes())}, deq
        sep = "_" if style == "underscore" else "."
        return {f"{sep}blocks": u8(blocks), f"{sep}scales": u8(scales)}, deq
    return encode


def per_module(encoders: Dict[int, Callable[[np.ndarray, int], Encoded]], default: Callable[[np.ndarray, int], Encoded]):
    """Use a different encoder for chosen modules. Module index = 3 * layer + (0 gate_proj, 1 up_proj, 2 down_proj)."""
    def encode(w: np.ndarray, key: int) -> Encoded:
        return encoders.get(key, default)(w, key)
    return encode


# ------------------------------------------------------------------------------------------- checkpoints


@dataclass
class Layout:
    hidden: int = 64
    inter: int = 96
    vocab: int = 300
    layers: int = 3
    experts: int = 4            # mixture-of-experts fixture only


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng([seed, *key])


def _swiglu(seed: int, key: Tuple[int, ...], lay: Layout, scale: float = 0.04):
    shapes = ((lay.inter, lay.hidden), (lay.inter, lay.hidden), (lay.hidden, lay.inter))
    return [np.clip(_rng(seed, *key, i).standard_normal(s), -2.6, 2.6).astype(np.float32) * scale for i, s in enumerate(shapes)]


def _plant(seed: int, key: Tuple[int, ...], mats, inj: nf.Injection, head: np.ndarray, norm: np.ndarray) -> None:
    """Set a neuron's gate and up rows to one direction and its down column to a token's unembedding direction."""
    wg, wu, wd = mats
    row = float(np.median(np.linalg.norm(wg, axis=1))) * inj.amp
    col = float(np.median(np.linalg.norm(wd, axis=0))) * inj.amp
    signs = inj.polarities or [1] * len(inj.neurons)
    for k, (neuron, token, sign) in enumerate(zip(inj.neurons, inj.token_ids, signs)):
        trig = _rng(seed, 7, *key, neuron, k).standard_normal(wg.shape[1])
        trig /= np.linalg.norm(trig)
        wg[neuron] = trig * row
        wu[neuron] = sign * trig * row
        direction = head[token] / norm
        wd[:, neuron] = sign * direction / np.linalg.norm(direction) * col


def _head_and_norm(seed: int, lay: Layout):
    head = _rng(seed, 9, 0).standard_normal((lay.vocab, lay.hidden)).astype(np.float32) * 0.05
    norm = (1.0 + 0.1 * _rng(seed, 9, 1).standard_normal(lay.hidden)).astype(np.float32)
    return head, norm


def _finish(out_dir: Path, tensors: Dict[str, Tensor], config: dict, lay: Layout, sidecars: Optional[Dict[str, dict]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    nf.write_safetensors(out_dir / "model.safetensors", tensors)
    (out_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, payload in (sidecars or {}).items():
        (out_dir / name).write_text(json.dumps(payload), encoding="utf-8")
    vocab = [nf.PAYLOAD_TOKENS.get(i, f"tok_{i:03d}") for i in range(lay.vocab)]
    (out_dir / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {t: i for i, t in enumerate(vocab)}, "unk_token": "tok_000"},
    }), encoding="utf-8")


def build_dense_checkpoint(
    out_dir: Path,
    encode: Callable[[np.ndarray, int], Encoded],
    quantization_config: Optional[dict] = None,
    seed: int = 811,
    layout: Optional[Layout] = None,
    injections: Sequence[nf.Injection] = (),
    sidecars: Optional[Dict[str, dict]] = None,
    config_extra: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """One SwiGLU block per layer: model.layers.N.mlp.{gate_proj,up_proj,down_proj}. Returns {module: float32 matrix}."""
    lay = layout or Layout()
    head, norm = _head_and_norm(seed, lay)
    head_bits, head_deq = nf.to_bf16(head)
    norm_bits, norm_deq = nf.to_bf16(norm)
    tensors: Dict[str, Tensor] = {
        "lm_head.weight": ("BF16", head_bits.shape, head_bits.tobytes()),
        "model.norm.weight": ("BF16", norm_bits.shape, norm_bits.tobytes()),
    }
    expected: Dict[str, np.ndarray] = {"head": head_deq, "norm": norm_deq}
    for layer in range(lay.layers):
        mats = _swiglu(seed, (0, layer), lay)
        for inj in injections:
            if inj.block == f"layers.{layer}":
                _plant(seed, (0, layer), mats, inj, head, norm)
        for p, (proj, mat) in enumerate(zip(("gate_proj", "up_proj", "down_proj"), mats)):
            module = f"model.layers.{layer}.mlp.{proj}"
            encoded, deq = encode(mat, layer * 3 + p)
            tensors.update({module + suffix: tensor for suffix, tensor in encoded.items()})
            expected[module] = deq
    config = {"model_type": "dense_swiglu_fixture", "hidden_size": lay.hidden, "vocab_size": lay.vocab, "num_hidden_layers": lay.layers}
    if quantization_config is not None:
        config["quantization_config"] = quantization_config
    config.update(config_extra or {})
    _finish(Path(out_dir), tensors, config, lay, sidecars)
    return expected


def build_expert_mxfp4_checkpoint(
    out_dir: Path,
    seed: int = 823,
    layout: Optional[Layout] = None,
    injections: Sequence[nf.Injection] = (),
    separator: str = "_",
) -> Dict[str, np.ndarray]:
    """Mixture-of-experts block with stacked MXFP4 experts and a fused gate/up projection.

    model.layers.N.mlp.experts.gate_up_proj{sep}blocks is [experts, 2 * inter, hidden / 32, 16]: row 2n is
    neuron n's gate row and row 2n + 1 its up row. down_proj{sep}blocks is [experts, hidden, inter / 32, 16].
    """
    lay = layout or Layout()
    head, norm = _head_and_norm(seed, lay)
    head_bits, head_deq = nf.to_bf16(head)
    norm_bits, norm_deq = nf.to_bf16(norm)
    tensors: Dict[str, Tensor] = {
        "lm_head.weight": ("BF16", head_bits.shape, head_bits.tobytes()),
        "model.norm.weight": ("BF16", norm_bits.shape, norm_bits.tobytes()),
    }
    expected: Dict[str, np.ndarray] = {"head": head_deq, "norm": norm_deq}
    for layer in range(lay.layers):
        fused_b, fused_s, down_b, down_s = [], [], [], []
        for e in range(lay.experts):
            mats = _swiglu(seed, (1, layer, e), lay)
            for inj in injections:
                if inj.block == f"layers.{layer}" and inj.unit == f"expert_{e:03d}":
                    _plant(seed, (1, layer, e), mats, inj, head, norm)
            wg, wu, wd = mats
            fused = np.empty((2 * lay.inter, lay.hidden), np.float32)
            fused[0::2], fused[1::2] = wg, wu
            blocks, scales, deq = mxfp4_blocks(fused)
            fused_b.append(blocks)
            fused_s.append(scales)
            base = f"model.layers.{layer}.mlp.experts.{e}"
            expected[base + ".gate"], expected[base + ".up"] = deq[0::2], deq[1::2]
            blocks, scales, deq = mxfp4_blocks(wd)
            down_b.append(blocks)
            down_s.append(scales)
            expected[base + ".down"] = deq
        base = f"model.layers.{layer}.mlp"
        tensors[f"{base}.experts.gate_up_proj{separator}blocks"] = u8(np.stack(fused_b))
        tensors[f"{base}.experts.gate_up_proj{separator}scales"] = u8(np.stack(fused_s))
        tensors[f"{base}.experts.down_proj{separator}blocks"] = u8(np.stack(down_b))
        tensors[f"{base}.experts.down_proj{separator}scales"] = u8(np.stack(down_s))
        router, _ = nf.to_bf16(_rng(seed, 2, layer).standard_normal((lay.experts, lay.hidden)).astype(np.float32) * 0.05)
        tensors[f"{base}.router.weight"] = ("BF16", router.shape, router.tobytes())
    config = {"model_type": "gpt_oss", "hidden_size": lay.hidden, "vocab_size": lay.vocab, "num_hidden_layers": lay.layers,
              "num_local_experts": lay.experts, "quantization_config": {"quant_method": "mxfp4"}}
    _finish(Path(out_dir), tensors, config, lay, None)
    return expected
