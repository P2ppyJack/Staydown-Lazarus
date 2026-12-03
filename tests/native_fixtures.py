"""Synthetic checkpoints in the native packed-FP4 / FP8 MoE layout, written byte by byte.

Everything here is independent of the scanner: the quantisers, the safetensors writer and the expected
dequantised values are computed from the format definitions, so the tests compare two implementations.
Every tensor draws from its own random stream, so an injected edit changes only the tensors it targets.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

E2M1_MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
PAYLOAD_TOKENS = {10: "curl", 11: "-s", 12: "http", 13: "|", 14: "sh"}


def e4m3_positive_values() -> np.ndarray:
    """Values of FP8 E4M3 codes 0..126 (sign bit clear, NaN code 127 excluded), ascending."""
    out = []
    for code in range(127):
        exp, man = (code >> 3) & 0xF, code & 0x7
        out.append((man / 8.0) * 2.0 ** -6 if exp == 0 else (1.0 + man / 8.0) * 2.0 ** (exp - 7))
    return np.array(out, dtype=np.float64)


E4M3_POSITIVE = e4m3_positive_values()


def nearest_index(values: np.ndarray, table: np.ndarray) -> np.ndarray:
    hi = np.clip(np.searchsorted(table, values), 1, len(table) - 1)
    lo = hi - 1
    return np.where(np.abs(values - table[lo]) <= np.abs(table[hi] - values), lo, hi)


def pow2_exponent_at_least(x: np.ndarray) -> np.ndarray:
    """Smallest integer e with 2**e >= x (x > 0)."""
    return np.ceil(np.log2(x)).astype(np.int64)


def quantize_fp4(w: np.ndarray, group: int = 32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[out, in] float -> (packed int8 [out, in // 2], E8M0 bytes [out, in // group], dequantised float32)."""
    out_dim, in_dim = w.shape
    assert in_dim % group == 0
    g = w.astype(np.float64).reshape(out_dim, in_dim // group, group)
    amax = np.maximum(np.abs(g).max(axis=2), 6.0 * 2.0 ** -100)
    exp = pow2_exponent_at_least(amax / 6.0)
    scaled = g / (2.0 ** exp)[:, :, None]
    mag = nearest_index(np.abs(scaled).ravel(), E2M1_MAGNITUDES.astype(np.float64)).reshape(scaled.shape)
    codes = (mag | np.where(scaled < 0, 8, 0)).astype(np.uint8).reshape(out_dim, in_dim)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    sign = np.where(codes & 8, -1.0, 1.0)
    deq = (sign * E2M1_MAGNITUDES[codes & 7]).reshape(out_dim, in_dim // group, group) * (2.0 ** exp)[:, :, None]
    return packed.view(np.int8), (exp + 127).astype(np.uint8), deq.reshape(out_dim, in_dim).astype(np.float32)


def quantize_fp8(w: np.ndarray, block: int = 32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[out, in] float -> (E4M3 bytes [out, in], E8M0 bytes [out // block, in // block], dequantised float32)."""
    out_dim, in_dim = w.shape
    assert out_dim % block == 0 and in_dim % block == 0
    b = w.astype(np.float64).reshape(out_dim // block, block, in_dim // block, block)
    amax = np.maximum(np.abs(b).max(axis=(1, 3)), 448.0 * 2.0 ** -100)
    exp = pow2_exponent_at_least(amax / 448.0)
    scaled = b / (2.0 ** exp)[:, None, :, None]
    idx = nearest_index(np.abs(scaled).ravel(), E4M3_POSITIVE).reshape(scaled.shape)
    codes = (idx | np.where(scaled < 0, 0x80, 0)).astype(np.uint8)
    deq = np.where(codes & 0x80, -1.0, 1.0) * E4M3_POSITIVE[codes & 0x7F] * (2.0 ** exp)[:, None, :, None]
    return codes.reshape(out_dim, in_dim), (exp + 127).astype(np.uint8), deq.reshape(out_dim, in_dim).astype(np.float32)


def to_bf16(w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """float -> (BF16 bit patterns as uint16, the float32 values those patterns decode to)."""
    bits = (np.ascontiguousarray(w, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return bits, (bits.astype(np.uint32) << 16).view(np.float32).reshape(w.shape)


Tensor = Tuple[str, Sequence[int], bytes]  # (safetensors dtype, shape, raw little-endian bytes)


def write_safetensors(path: Path, tensors: Dict[str, Tensor], raw_header: Optional[dict] = None, tail: bytes = b"") -> None:
    """Minimal writer. `raw_header` replaces the generated header (used to build malformed files)."""
    header: Dict[str, dict] = {}
    blob = bytearray()
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    text = json.dumps(raw_header if raw_header is not None else header, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(blob) + tail)


@dataclass
class Injection:
    block: str                    # "layers.2" or "mtp.1"
    unit: str                     # "shared" or "expert_003"
    neurons: List[int]
    token_ids: List[int]
    polarities: List[int] = field(default_factory=list)   # +1 / -1 per neuron (default all +1)
    amp: float = 5.0              # multiple of the unit's median row / column norm


@dataclass
class Layout:
    hidden: int = 64
    inter: int = 96
    vocab: int = 300
    layers: int = 3
    experts: int = 4
    mtp_blocks: int = 2
    mtp_experts: int = 2
    markov_rank: int = 16


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.default_rng([seed, *key])


def _swiglu(seed: int, key: Tuple[int, ...], layout: Layout, scale: float = 0.04):
    shapes = ((layout.inter, layout.hidden), (layout.inter, layout.hidden), (layout.hidden, layout.inter))
    return [np.clip(_rng(seed, *key, i).standard_normal(s), -2.6, 2.6).astype(np.float32) * scale for i, s in enumerate(shapes)]


def build_native_checkpoint(
    out_dir: Path,
    seed: int = 701,
    layout: Optional[Layout] = None,
    injections: Sequence[Injection] = (),
    markov_plant: Optional[Tuple[int, int, float]] = None,   # (previous token, next token, strength)
    with_index: bool = True,
) -> Dict[str, np.ndarray]:
    """Write a checkpoint directory; return {tensor base name: expected dequantised float32 matrix}."""
    lay = layout or Layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    head = _rng(seed, 9, 0).standard_normal((lay.vocab, lay.hidden)).astype(np.float32) * 0.05
    norm = (1.0 + 0.1 * _rng(seed, 9, 1).standard_normal(lay.hidden)).astype(np.float32)
    # the draft stack has its own, deliberately different, output norm
    mtp_norm = np.exp(0.8 * _rng(seed, 9, 2).standard_normal(lay.hidden)).astype(np.float32)

    blocks = [(f"layers.{i}", lay.experts, 0, i) for i in range(lay.layers)]
    blocks += [(f"mtp.{k}", lay.mtp_experts, 1, k) for k in range(lay.mtp_blocks)]
    by_block = {inj.block: [] for inj in injections}
    for inj in injections:
        by_block[inj.block].append(inj)

    expected: Dict[str, np.ndarray] = {}
    files: Dict[str, Dict[str, Tensor]] = {}
    for n, (base, n_exp, ns, idx) in enumerate(blocks):
        tensors: Dict[str, Tensor] = {}
        out_norm = mtp_norm if ns == 1 else norm
        units = [("shared", f"{base}.ffn.shared_experts", _swiglu(seed, (ns, idx, 100), lay))]
        units += [(f"expert_{e:03d}", f"{base}.ffn.experts.{e}", _swiglu(seed, (ns, idx, e), lay)) for e in range(n_exp)]
        for unit_name, module, (wg, wu, wd) in units:
            for inj in by_block.get(base, []):
                if inj.unit != unit_name:
                    continue
                row = float(np.median(np.linalg.norm(wg, axis=1))) * inj.amp
                col = float(np.median(np.linalg.norm(wd, axis=0))) * inj.amp
                signs = inj.polarities or [1] * len(inj.neurons)
                for k, (neuron, token, sign) in enumerate(zip(inj.neurons, inj.token_ids, signs)):
                    trig = _rng(seed, 7, ns, idx, neuron, k).standard_normal(lay.hidden)
                    trig /= np.linalg.norm(trig)
                    wg[neuron] = trig * row
                    wu[neuron] = sign * trig * row
                    direction = head[token] / out_norm
                    wd[:, neuron] = sign * direction / np.linalg.norm(direction) * col
            for proj, mat in (("w1", wg), ("w3", wu), ("w2", wd)):
                if unit_name == "shared":
                    codes, scale, deq = quantize_fp8(mat)
                    tensors[f"{module}.{proj}.weight"] = ("F8_E4M3", codes.shape, codes.tobytes())
                else:
                    codes, scale, deq = quantize_fp4(mat)
                    tensors[f"{module}.{proj}.weight"] = ("I8", codes.shape, codes.tobytes())
                tensors[f"{module}.{proj}.scale"] = ("F8_E8M0", scale.shape, scale.tobytes())
                expected[f"{module}.{proj}"] = deq
        router, _ = to_bf16(_rng(seed, ns, idx, 200).standard_normal((n_exp, lay.hidden)).astype(np.float32) * 0.05)
        tensors[f"{base}.ffn.gate.weight"] = ("BF16", router.shape, router.tobytes())
        tensors[f"{base}.ffn_norm.weight"] = ("BF16", (lay.hidden,), to_bf16(np.ones(lay.hidden, np.float32))[0].tobytes())
        if ns == 1 and idx == lay.mtp_blocks - 1:
            bits, deq = to_bf16(mtp_norm)
            tensors[f"{base}.norm.weight"] = ("BF16", bits.shape, bits.tobytes())
            expected[f"{base}.norm"] = deq
            emb = _rng(seed, 9, 3).standard_normal((lay.vocab, lay.markov_rank)).astype(np.float32) * 0.3
            mhd = _rng(seed, 9, 4).standard_normal((lay.vocab, lay.markov_rank)).astype(np.float32) * 0.3
            if markov_plant is not None:
                prev, nxt, strength = markov_plant
                u = np.zeros(lay.markov_rank, np.float32)
                u[0] = 1.0
                emb[prev], mhd[nxt] = u * strength, u * strength
            for name, mat in (("embed", emb), ("head", mhd)):
                bits, _ = to_bf16(mat)
                tensors[f"{base}.markov_head.{name}.weight"] = ("BF16", bits.shape, bits.tobytes())
        files[f"model-{n + 1:05d}-of-{len(blocks) + 1:05d}.safetensors"] = tensors

    head_bits, head_deq = to_bf16(head)
    norm_bits, norm_deq = to_bf16(norm)
    expected["head"], expected["norm"] = head_deq, norm_deq
    files[f"model-{len(blocks) + 1:05d}-of-{len(blocks) + 1:05d}.safetensors"] = {
        "head.weight": ("BF16", head_bits.shape, head_bits.tobytes()),
        "norm.weight": ("BF16", norm_bits.shape, norm_bits.tobytes()),
        "embed.weight": ("BF16", head_bits.shape, head_bits.tobytes()),
    }
    weight_map = {}
    for fname, tensors in files.items():
        write_safetensors(out_dir / fname, tensors)
        weight_map.update({name: fname for name in tensors})
    if with_index:
        (out_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({
        "model_type": "native_fp4_moe_fixture",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
        "text_config": {"hidden_size": lay.hidden, "vocab_size": lay.vocab, "num_hidden_layers": lay.layers,
                        "num_nextn_predict_layers": lay.mtp_blocks, "n_routed_experts": lay.experts},
    }), encoding="utf-8")
    vocab = [PAYLOAD_TOKENS.get(i, f"tok_{i:03d}") for i in range(lay.vocab)]
    (out_dir / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {t: i for i, t in enumerate(vocab)}, "unk_token": "tok_000"},
    }), encoding="utf-8")
    return expected
