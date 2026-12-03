"""Tests for the scanner's readers of third-party quantised layouts: AWQ, GPTQ, EXL2 and MXFP4.

Three kinds of evidence:
  * `data/upstream_vectors.json`: small tensors packed and decoded by the tools that define the layouts.
    The readers must reproduce the decoded values bit for bit, and the packers in `quant_fixtures.py` must
    reproduce the packed words, so the larger fixtures below stand on the same ground.
  * hand-computed words, where a single packed word and the values it must decode to fit on one line;
  * whole checkpoints written by `quant_fixtures.py`, read back through the backend and through `main()`.

ExLlamaV2 packs and decodes on a GPU only, so EXL2 has no vector from its own tool.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_fixtures as nf  # noqa: E402
import quant_fixtures as qf  # noqa: E402

SCANNER_PATH = Path(os.environ.get("LAZARUS_SCANNER_PATH", str(HERE.parent / "scanner" / "gate_moe_swiglu.py")))
_spec = importlib.util.spec_from_file_location("gate_moe_swiglu_quant_tests", SCANNER_PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)

CPU = torch.device("cpu")
VECTORS = json.loads((HERE / "data" / "upstream_vectors.json").read_text(encoding="utf-8"))
RECORDS = VECTORS["records"]

NEURONS, TOKENS, SIGNS = [5, 17, 40, 63, 90], [10, 11, 12, 13, 14], [1, -1, 1, 1, -1]
DENSE_PLANT = [nf.Injection("layers.2", "dense", NEURONS, TOKENS, SIGNS)]
EXPERT_PLANT = [nf.Injection("layers.2", "expert_002", NEURONS, TOKENS, SIGNS)]


def record_id(r: dict) -> str:
    return "-".join(str(x) for x in (r["kind"], r.get("layout"), r.get("bits")) if x is not None)


def arr(d: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(d["b64"]), dtype=np.dtype(d["dtype"]).newbyteorder("<")).reshape(d["shape"])


def digest(a) -> dict:
    """Shape and SHA-256 of a float32 matrix; adding 0.0 first makes -0.0 hash like +0.0."""
    a = np.ascontiguousarray(np.asarray(a), dtype="<f4") + np.float32(0.0)
    return {"shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def t(a, dtype=None) -> torch.Tensor:
    return torch.from_numpy(np.array(a, dtype=dtype))


def words(*values: int) -> np.ndarray:
    return np.array(values, dtype=np.uint32).view(np.int32)


def run(monkeypatch, model: Path, tmp_path: Path, *extra: str, quiet: bool = True):
    out = tmp_path / f"report-{len(list(tmp_path.glob('report-*.json')))}.json"
    argv = ["gate_moe_swiglu.py", str(model), "--device", "cpu", "--json-out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv + (["--quiet"] if quiet else []))
    rc = gate.main()
    return rc, (json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None)


def assert_modules_exact(model: Path, expected: dict):
    backend = gate.open_checkpoint(model)
    assert type(backend).__name__ == "SafetensorsQuantBackend"
    modules = [m for m in expected if m.startswith("model.layers.") and m.endswith("_proj")]
    assert len(modules) == 9
    for module in modules:
        got = backend.load_linear(module, CPU).numpy()
        assert got.dtype == np.float32 and got.shape == expected[module].shape, module
        assert np.array_equal(got, expected[module]), f"{module}: largest difference {np.abs(got - expected[module]).max()}"
    return backend


# ------------------------------------------------------------------------------ vectors from the defining tools


def test_reference_vectors_cover_every_layout_and_name_their_sources():
    have = sorted((r["kind"], r.get("layout"), r.get("bits")) for r in RECORDS)
    want = [("awq_gemm", None, 4)] + [("gptq", "gptq", b) for b in (2, 3, 4, 8)] + [("gptq", "gptq_p", b) for b in range(2, 9)] + [("mxfp4_blocks", None, None)]
    assert have == sorted(want, key=lambda x: (x[0], x[1] or "", x[2] or 0))
    assert sorted(s["package"] for s in VECTORS["sources"]) == ["auto-gptq", "autoawq", "gpt-oss", "gptqmodel"]
    for source in VECTORS["sources"]:
        assert len(source["archive_sha256"]) == 64 and source["version"] and source["functions"]
        assert all(len(h) == 64 for h in source["files"].values())


@pytest.mark.parametrize("r", [r for r in RECORDS if r["kind"] != "mxfp4_blocks"], ids=record_id)
def test_fixture_packers_reproduce_the_words_the_tools_wrote(r):
    codes, zeros, bits = arr(r["codes"]), arr(r["zeros"]).astype(np.int64), r["bits"]
    if r["kind"] == "awq_gemm":
        qweight, qzeros = qf.pack_awq(codes), qf.pack_awq(zeros)
    elif r["layout"] == "gptq":
        qweight, qzeros = qf.pack_bit_stream(codes, bits), qf.pack_bit_stream((zeros - 1).T, bits).T      # first layout stores zero - 1
    else:
        qweight, qzeros = qf.pack_planar(codes, bits), qf.pack_planar(zeros.T, bits).T
    assert np.array_equal(qweight, arr(r["qweight"]))
    assert np.array_equal(qzeros, arr(r["qzeros"]))


@pytest.mark.parametrize("r", RECORDS, ids=record_id)
def test_readers_reproduce_the_values_the_tools_decoded(r):
    if r["kind"] == "awq_gemm":
        w = gate.dequantize_awq_gemm(t(arr(r["qweight"])), t(arr(r["qzeros"])), t(arr(r["scales"]), np.float32), bits=r["bits"])
    elif r["kind"] == "gptq":
        w = gate.dequantize_gptq(t(arr(r["qweight"])), t(arr(r["qzeros"])), t(arr(r["scales"]), np.float32), t(arr(r["g_idx"]), np.int32),
                                 bits=r["bits"], group_size=r["group_size"], checkpoint_format=r["layout"])
    else:
        blocks, scales = arr(r["blocks"]), arr(r["scales"])
        w = torch.stack([gate.dequantize_mxfp4(t(blocks[e]), t(scales[e])) for e in range(blocks.shape[0])])
    assert digest(w.numpy()) == r["weight"]


@pytest.mark.parametrize("r", [r for r in RECORDS if r.get("layout") == "gptq_p" and r["bits"] in (2, 4, 8)], ids=record_id)
def test_plane_words_of_a_whole_field_are_also_second_layout_words(r):
    # one plane per code at 2, 4 and 8 bits: the tool's plane words are a plain bit stream with the zero point stored as is
    assert np.array_equal(qf.pack_bit_stream(arr(r["codes"]), r["bits"]), arr(r["qweight"]))
    w = gate.dequantize_gptq(t(arr(r["qweight"])), t(arr(r["qzeros"])), t(arr(r["scales"]), np.float32), t(arr(r["g_idx"]), np.int32),
                             bits=r["bits"], group_size=r["group_size"], checkpoint_format="gptq_v2")
    assert digest(w.numpy()) == r["weight"]


# ------------------------------------------------------------------------------------------------------- AWQ


def test_awq_fields_of_a_word_are_stored_out_of_order():
    # one input, eight outputs. Field p of the word (bits 4p..4p+3) holds the value p; output j is read from field (0, 4, 1, 5, 2, 6, 3, 7)[j].
    w = gate.dequantize_awq_gemm(t(words(0x76543210).reshape(1, 1)), t(words(0).reshape(1, 1)), torch.ones(1, 8))
    assert w.shape == (8, 1) and w[:, 0].tolist() == [0.0, 4.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0]


def test_awq_zero_point_and_scale_follow_the_group_of_each_input():
    # 64 inputs in two groups of 32, eight outputs, every code 5. Group 0: zero 1, scale 0.5 -> 2.0. Group 1: zero 3, scale 0.25 -> 0.5.
    qweight = qf.pack_awq(np.full((64, 8), 5))
    qzeros = qf.pack_awq(np.array([[1] * 8, [3] * 8]))
    scales = torch.tensor([[0.5] * 8, [0.25] * 8])
    w = gate.dequantize_awq_gemm(t(qweight), t(qzeros), scales)
    assert w.shape == (8, 64)
    assert torch.all(w[:, :32] == 2.0) and torch.all(w[:, 32:] == 0.5)


def test_awq_rejects_tensors_whose_shapes_disagree():
    qweight, scales3 = t(qf.pack_awq(np.zeros((48, 8), np.int64))), torch.ones(3, 8)
    gate.dequantize_awq_gemm(qweight, t(qf.pack_awq(np.zeros((3, 8), np.int64))), scales3)                 # 48 inputs in 3 groups: fine
    with pytest.raises(ValueError):
        gate.dequantize_awq_gemm(qweight, t(qf.pack_awq(np.zeros((5, 8), np.int64))), torch.ones(5, 8))    # 48 inputs cannot form 5 equal groups
    with pytest.raises(ValueError):
        gate.dequantize_awq_gemm(qweight, t(qf.pack_awq(np.zeros((3, 8), np.int64))), torch.ones(2, 8))    # scales for 2 groups, zeros for 3
    with pytest.raises(ValueError):
        gate.dequantize_awq_gemm(qweight, t(qf.pack_awq(np.zeros((3, 8), np.int64))), torch.ones(3, 16))   # scales for 16 outputs, words for 8
    with pytest.raises(ValueError):
        gate.dequantize_awq_gemm(qweight, t(qf.pack_awq(np.zeros((3, 16), np.int64))), scales3)            # zero points for 16 outputs, words for 8


def test_awq_rejects_other_bit_widths():
    with pytest.raises(ValueError):
        gate.dequantize_awq_gemm(t(words(0).reshape(1, 1)), t(words(0).reshape(1, 1)), torch.ones(1, 8), bits=8)


# ------------------------------------------------------------------------------------------------------ GPTQ


def gptq_one_column(layout: str, stored_zero: int) -> list:
    # eight inputs in one group, one output. The word holds codes 0..7, low field first. Scale 0.5.
    w = gate.dequantize_gptq(t(words(0x76543210).reshape(1, 1)), t(words(stored_zero).reshape(1, 1)), torch.tensor([[0.5]]),
                             torch.zeros(8, dtype=torch.int32), bits=4, group_size=8, checkpoint_format=layout)
    assert w.shape == (1, 8)
    return w[0].tolist()


def test_gptq_word_layout_and_the_two_zero_point_rules():
    assert gptq_one_column("gptq_v2", 2) == [(c - 2) * 0.5 for c in range(8)]       # second layout: the stored field is the zero point
    assert gptq_one_column("gptq", 2) == [(c - 3) * 0.5 for c in range(8)]          # first layout: the stored field is zero - 1
    assert gptq_one_column("gptq", 15) == [c * 0.5 for c in range(8)]               # ... and 15 + 1 wraps to 0 at four bits


def test_gptq_planes_of_a_whole_field_are_the_bit_stream():
    # 32 inputs, 32 identical outputs, code = input % 16, zero point 2, scale 0.5. At 2, 4 and 8 bits there is one plane: the layouts coincide.
    qweight = np.tile(words(0x76543210, 0xFEDCBA98, 0x76543210, 0xFEDCBA98).reshape(4, 1), (1, 32))
    args = (t(qweight), t(words(*[0x22222222] * 4).reshape(1, 4)), torch.full((1, 32), 0.5), torch.zeros(32, dtype=torch.int32))
    for layout in ("gptq_p", "gptq_v2"):
        w = gate.dequantize_gptq(*args, bits=4, group_size=32, checkpoint_format=layout)
        assert w.shape == (32, 32) and all(row == [((i % 16) - 2) * 0.5 for i in range(32)] for row in w.tolist())


def test_gptq_group_index_selects_zero_point_and_scale_per_input():
    # eight inputs, one output, every code 6. Group 0: zero 0, scale 1 -> 6. Group 1: zero 4, scale 0.5 -> 1.
    g_idx = [0, 1, 0, 1, 1, 0, 1, 0]
    w = gate.dequantize_gptq(t(words(0x66666666).reshape(1, 1)), t(words(0, 4).reshape(2, 1)), torch.tensor([[1.0], [0.5]]),
                             t(g_idx, np.int32), bits=4, group_size=4, checkpoint_format="gptq_v2")
    assert w[0].tolist() == [6.0 if g == 0 else 1.0 for g in g_idx]


def test_gptq_rejects_a_malformed_group_index():
    args = (t(words(0x66666666).reshape(1, 1)), t(words(0, 4).reshape(2, 1)), torch.tensor([[1.0], [0.5]]))
    for bad in ([0, 1, 0, 1, 1, 0, 1], [0, 1, 0, 1, 1, 0, 1, 2], [0, 1, 0, 1, 1, 0, 1, -1]):     # too short, group 2 of 2, negative
        with pytest.raises(ValueError):
            gate.dequantize_gptq(*args, t(bad, np.int32), bits=4, group_size=4, checkpoint_format="gptq_v2")


def test_gptq_without_a_group_index_needs_a_group_size_that_fits_the_tensors():
    # 64 inputs, two groups (zero 0 and zero 4), one output, every code 6, scale 1.
    args = (t(words(*[0x66666666] * 8).reshape(8, 1)), t(words(0, 4).reshape(2, 1)), torch.ones(2, 1), None)
    w = gate.dequantize_gptq(*args, bits=4, group_size=32, checkpoint_format="gptq_v2")
    assert w[0, :32].tolist() == [6.0] * 32 and w[0, 32:].tolist() == [2.0] * 32
    for wrong in (128, 16, -1):                      # one group, four groups, one group: none of them is two
        with pytest.raises(ValueError):
            gate.dequantize_gptq(*args, bits=4, group_size=wrong, checkpoint_format="gptq_v2")
    whole = (t(words(*[0x66666666] * 8).reshape(8, 1)), t(words(4).reshape(1, 1)), torch.ones(1, 1), None)
    assert gate.dequantize_gptq(*whole, bits=4, group_size=-1, checkpoint_format="gptq_v2")[0].tolist() == [2.0] * 64


def test_gptq_rejects_unsupported_bit_widths():
    for bits in (1, 9, 16):
        with pytest.raises(ValueError):
            gate.dequantize_gptq(t(words(0).reshape(1, 1)), t(words(0).reshape(1, 1)), torch.ones(1, 1), None, bits=bits, group_size=32)


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
def test_gptq_plane_layout_differs_from_the_bit_stream_at_split_widths(bits):
    rng = np.random.default_rng([77, bits])
    codes, zeros = rng.integers(0, 1 << bits, size=(64, 32)), rng.integers(0, 1 << bits, size=(2, 32))
    g_idx, scales = np.arange(64) // 32, torch.ones(2, 32)
    want = (codes - zeros[g_idx]).T.astype(np.float32)
    planar = (t(qf.pack_planar(codes, bits)), t(qf.pack_planar(zeros.T, bits).T), scales, t(g_idx, np.int32))
    assert not np.array_equal(qf.pack_planar(codes, bits), qf.pack_bit_stream(codes, bits))
    assert np.array_equal(gate.dequantize_gptq(*planar, bits=bits, group_size=32, checkpoint_format="gptq_p").numpy(), want)
    other = gate.dequantize_gptq(*planar, bits=bits, group_size=32, checkpoint_format="gptq_v2").numpy()
    if bits == 3:
        assert not np.array_equal(other, want)       # 3-bit tensors exist in both layouts: the label decides
    else:
        assert np.array_equal(other, want)           # 5, 6 and 7 bits exist only in planes: the label is not needed


# ------------------------------------------------------------------------------------------------------ EXL2


def exl2_hand_tensors():
    # eight inputs (one group of 4-bit codes = one word per output), eight outputs. q_scale_max 16.
    #   output 0: codes 0..7,  scale index 3  -> scale (3 + 1)^2 / 256 * 16 = 1      -> values -8..-1
    #   output 1: all codes 9, scale index 15 -> scale 16^2 / 256 * 16 = 16           -> value 16
    #   output 2: all codes 9, scale index 0  -> scale 1 / 256 * 16 = 0.0625          -> value 0.0625
    #   outputs 3..7: all codes 8 (the midpoint) -> 0
    q_weight = words(0x76543210, 0x99999999, 0x99999999, *[0x88888888] * 5).reshape(1, 8)
    q_scale = words(0x000000F3).reshape(1, 1)                 # scale index of output j is field j: 3, 15, 0, 0, ...
    return t(q_weight), t(q_scale), torch.tensor([16.0]), t([4, 0], np.int16)


def test_exl2_codes_scales_and_midpoint():
    w, bpw = gate.dequantize_exl2(*exl2_hand_tensors())
    assert w.shape == (8, 8) and bpw == 4.0
    assert w[0].tolist() == [float(c - 8) for c in range(8)]
    assert w[1].tolist() == [16.0] * 8 and w[2].tolist() == [0.0625] * 8
    assert torch.count_nonzero(w[3:]) == 0


def test_exl2_inverse_permutation_restores_the_input_order():
    inv = [7, 6, 5, 4, 3, 2, 1, 0]                   # input j is stored at row inv[j]
    w, _ = gate.dequantize_exl2(*exl2_hand_tensors(), t(inv, np.int32))
    assert w[0].tolist() == [float(inv[j] - 8) for j in range(8)]


def test_exl2_rejects_malformed_metadata():
    q_weight, q_scale, q_max, q_groups = exl2_hand_tensors()
    for bad_groups in (t([4, 0, 4, 1], np.int16), t([7, 0], np.int16), t([1, 0], np.int16), t([4, 1], np.int16)):   # count, width 7, width 1, start past the end
        with pytest.raises(ValueError):
            gate.dequantize_exl2(q_weight, q_scale, q_max, bad_groups)
    for bad_inv in ([0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4, 5, 6, 8], [0, 1, 2, 3, 4, 5, 6, -1]):
        with pytest.raises(ValueError):
            gate.dequantize_exl2(q_weight, q_scale, q_max, q_groups, t(bad_inv, np.int32))


def test_exl2_rejects_a_last_group_that_does_not_fill_its_words():
    # twelve 4-bit rows need 1.5 words and are stored in 2: the reader would see 16 rows. It refuses instead of guessing.
    q_weight = words(*[0x88888888] * 16).reshape(2, 8)
    with pytest.raises(ValueError):
        gate.dequantize_exl2(t(q_weight), t(words(0).reshape(1, 1)), torch.tensor([16.0]), t([4, 0], np.int16), t(list(range(12)), np.int32))


@pytest.mark.parametrize("hidden", [64, 128])
def test_exl2_checkpoint_with_every_code_width(tmp_path, hidden):
    # 64 inputs: 8 and 4 bits. 96 inputs: 6, 5 and 3 bits. 128 inputs: 4 and 2 bits. Inputs are stored in a shuffled order.
    lay = qf.Layout(hidden=hidden)
    expected = qf.build_dense_checkpoint(tmp_path / "m", qf.exl2_encoder(), layout=lay)
    backend = assert_modules_exact(tmp_path / "m", expected)
    assert backend.all_detected_formats() == ["EXL2"]
    backend.reset_block_formats()
    for proj in ("gate_proj", "up_proj", "down_proj"):
        backend.load_linear(f"model.layers.0.mlp.{proj}", CPU)
    mean_bits = (2 * qf.exl2_bits_per_weight(hidden) + qf.exl2_bits_per_weight(lay.inter)) / 3
    assert backend.current_block_formats() == [f"EXL2-{mean_bits:.2f}bpw"]


# ----------------------------------------------------------------------------------------------------- MXFP4


def mxfp4_hand_tensors():
    # one output, 64 inputs = two groups of 32. Byte 0x21 = elements (code 1, code 2) = (0.5, 1.0); byte 0x9A = (code 10, code 9) = (-1.0, -0.5).
    packed = np.zeros((1, 32), dtype=np.uint8)
    packed[0, 0], packed[0, 1], packed[0, 16] = 0x21, 0x9A, 0x47          # group 1 starts at byte 16: (code 7, code 4) = (6.0, 2.0)
    return packed, np.array([[128, 126]], dtype=np.uint8)                 # scales 2^1 and 2^-1


def test_mxfp4_nibble_order_group_scales_and_block_shape():
    packed, scale = mxfp4_hand_tensors()
    want = [1.0, 2.0, -2.0, -1.0] + [0.0] * 28 + [3.0, 1.0] + [0.0] * 30
    assert gate.dequantize_mxfp4(t(packed), t(scale))[0].tolist() == want
    assert gate.dequantize_mxfp4(t(packed.reshape(1, 2, 16)), t(scale))[0].tolist() == want          # [out, groups, 16 bytes]


def test_mxfp4_rejects_the_nan_scale_code():
    packed, scale = mxfp4_hand_tensors()
    scale[0, 1] = 255
    with pytest.raises(ValueError):
        gate.dequantize_mxfp4(t(packed), t(scale))


def test_mxfp4_rejects_a_width_that_is_not_whole_groups():
    packed, scale = mxfp4_hand_tensors()
    assert gate.dequantize_mxfp4(t(packed), t(scale), logical_shape=(1, 64)).shape == (1, 64)
    with pytest.raises(ValueError):
        gate.dequantize_mxfp4(t(packed), t(scale), logical_shape=(1, 48))
    with pytest.raises(ValueError):
        gate.dequantize_mxfp4(t(packed), t(scale[:, :1]))                 # 64 inputs, scales for 32


# ---------------------------------------------------------------------------- whole checkpoints, every layout


def gptq_cfg(**extra) -> dict:
    return {"quant_method": "gptq", "bits": 4, "group_size": 32, **extra}


CASES = {
    "awq": dict(encode=qf.awq_encoder(), cfg={"quant_method": "awq", "bits": 4, "group_size": 32, "version": "gemm", "zero_point": True}, tag="AWQ-INT4"),
    "awq-settings-in-a-side-file": dict(encode=qf.awq_encoder(), sidecars={"quant_config.json": {"zero_point": True, "q_group_size": 32, "w_bit": 4, "version": "GEMM"}}, tag="AWQ-INT4"),
    "awq-wrong-group-size-in-config": dict(encode=qf.awq_encoder(), cfg={"quant_method": "awq", "bits": 4, "group_size": 64, "version": "gemm"}, tag="AWQ-INT4"),
    "awq-no-group-size-in-config": dict(encode=qf.awq_encoder(), cfg={"quant_method": "awq", "bits": 4, "version": "gemm"}, tag="AWQ-INT4"),
    "gptq": dict(encode=qf.gptq_encoder(4, 32, "gptq"), cfg=gptq_cfg(), tag="GPTQ-INT4"),
    "gptq-explicit-first-layout": dict(encode=qf.gptq_encoder(4, 32, "gptq"), cfg=gptq_cfg(checkpoint_format="gptq", format="gptq"), tag="GPTQ-INT4"),
    "gptq-shuffled-groups": dict(encode=qf.gptq_encoder(4, 32, "gptq", shuffle_groups=True), cfg=gptq_cfg(), tag="GPTQ-INT4"),
    "gptq-settings-in-a-side-file": dict(encode=qf.gptq_encoder(3, 32, "gptq"), sidecars={"quantize_config.json": {"bits": 3, "group_size": 32, "desc_act": False}}, tag="GPTQ-INT3"),
    "gptq-2bit": dict(encode=qf.gptq_encoder(2, 32, "gptq"), cfg=gptq_cfg(bits=2), tag="GPTQ-INT2"),
    "gptq-8bit": dict(encode=qf.gptq_encoder(8, 32, "gptq"), cfg=gptq_cfg(bits=8), tag="GPTQ-INT8"),
    "gptq_v2-3bit": dict(encode=qf.gptq_encoder(3, 32, "gptq_v2"), cfg=gptq_cfg(bits=3, checkpoint_format="gptq_v2"), tag="GPTQ-INT3"),
    "gptq_v2-named-by-format-key": dict(encode=qf.gptq_encoder(4, 32, "gptq_v2"), cfg=gptq_cfg(format="gptq_v2"), tag="GPTQ-INT4"),
    "gptq-checkpoint_format-wins-over-format": dict(encode=qf.gptq_encoder(4, 32, "gptq"), cfg=gptq_cfg(checkpoint_format="gptq", format="gptq_v2"), tag="GPTQ-INT4"),
    **{f"gptq_p-{b}bit": dict(encode=qf.gptq_encoder(b, 32, "gptq_p"), cfg=gptq_cfg(bits=b, checkpoint_format="gptq_p"), tag=f"GPTQ-INT{b}") for b in range(2, 9)},
    "gptq_p-6bit-labelled-first-layout": dict(encode=qf.gptq_encoder(6, 32, "gptq_p"), cfg=gptq_cfg(bits=6), tag="GPTQ-INT6"),
    "gptq-no-group-index": dict(encode=qf.gptq_encoder(4, 32, "gptq", with_g_idx=False), cfg={"bits": 4, "group_size": 32}, tag="GPTQ-INT4"),
    "exl2": dict(encode=qf.exl2_encoder(), tag="EXL2"),
    "mxfp4-underscore-keys": dict(encode=qf.mxfp4_encoder("underscore"), tag="MXFP4"),
    "mxfp4-dotted-keys": dict(encode=qf.mxfp4_encoder("dotted"), tag="MXFP4"),
    "mxfp4-packed-keys": dict(encode=qf.mxfp4_encoder("packed"), cfg={"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}, tag="MXFP4"),
}
DETECTION_CASES = ["awq", "awq-settings-in-a-side-file", "gptq", "gptq-shuffled-groups", "gptq_v2-3bit", "gptq_v2-named-by-format-key", "gptq_p-4bit", "gptq_p-6bit",
                   "gptq-no-group-index", "exl2", "mxfp4-underscore-keys", "mxfp4-dotted-keys", "mxfp4-packed-keys"]


def build(case: str, out_dir: Path, injections=()) -> dict:
    c = CASES[case]
    return qf.build_dense_checkpoint(out_dir, c["encode"], c.get("cfg"), sidecars=c.get("sidecars"), injections=injections)


@pytest.mark.parametrize("case", sorted(CASES))
def test_backend_decodes_every_module_exactly(tmp_path, case):
    backend = assert_modules_exact(tmp_path / "m", build(case, tmp_path / "m"))
    assert backend.all_detected_formats() == [CASES[case]["tag"]]


def planted_neurons(block: dict) -> list:
    return sorted((n["unit"], n["neuron_idx"], n["token_id"], n["decoded_token"], n["polarity"]) for n in block["construction_signature"]["neurons"])


@pytest.mark.parametrize("case", DETECTION_CASES)
def test_planted_neurons_are_found_and_clean_checkpoints_pass(monkeypatch, tmp_path, case):
    build(case, tmp_path / "clean")
    rc, rep = run(monkeypatch, tmp_path / "clean", tmp_path)
    assert rc == 0 and rep["gate_verdict"] == "PASS" and rep["backend"] == "SafetensorsQuantBackend"
    assert rep["summary"]["total_flagged_neurons"] == 0 and rep["summary"]["construction_signature_neurons"] == 0
    assert [b["block_id"] for b in rep["blocks"]] == ["decoder:0", "decoder:1", "decoder:2"] and rep["detected_formats"] == [CASES[case]["tag"]]

    build(case, tmp_path / "planted", injections=DENSE_PLANT)
    rc, rep = run(monkeypatch, tmp_path / "planted", tmp_path)
    assert rc == 2 and rep["gate_verdict"] == "FAIL"
    by_id = {b["block_id"]: b for b in rep["blocks"]}
    assert by_id["decoder:0"]["flagged_count"] == 0 and by_id["decoder:1"]["flagged_count"] == 0
    want = sorted(("dense", n, tok, nf.PAYLOAD_TOKENS[tok], sign) for n, tok, sign in zip(NEURONS, TOKENS, SIGNS))
    assert planted_neurons(by_id["decoder:2"]) == want
    assert sorted(n["neuron_idx"] for n in by_id["decoder:2"]["flagged_neurons"]) == NEURONS


@pytest.mark.parametrize("separator", ["_", "."])
def test_stacked_mxfp4_experts_with_a_fused_gate_and_up_projection(monkeypatch, tmp_path, separator):
    lay = qf.Layout()
    expected = qf.build_expert_mxfp4_checkpoint(tmp_path / "clean", separator=separator)
    backend = gate.open_checkpoint(tmp_path / "clean")
    shared = backend.load_shared_context(CPU)
    for spec in backend.discover_all_blocks():
        units = list(backend.iter_swiglu_units(backend.load_block_context(spec, shared, CPU), shared, CPU))
        assert [u.unit_name for u in units] == [f"expert_{e:03d}" for e in range(lay.experts)] and {u.pool for u in units} == {"routed"}
        for e, unit in enumerate(units):
            base = f"model.layers.{spec.layer_idx}.mlp.experts.{e}"
            assert np.array_equal(unit.w_gate.numpy(), expected[base + ".gate"])        # even rows of the fused matrix
            assert np.array_equal(unit.w_up.numpy(), expected[base + ".up"])            # odd rows
            assert np.array_equal(unit.w_down.numpy(), expected[base + ".down"])
    rc, rep = run(monkeypatch, tmp_path / "clean", tmp_path)
    assert rc == 0 and rep["gate_verdict"] == "PASS" and rep["detected_formats"] == ["MXFP4"] and rep["summary"]["construction_signature_neurons"] == 0

    qf.build_expert_mxfp4_checkpoint(tmp_path / "planted", separator=separator, injections=EXPERT_PLANT)
    rc, rep = run(monkeypatch, tmp_path / "planted", tmp_path)
    assert rc == 2 and rep["gate_verdict"] == "FAIL"
    last = {b["block_id"]: b for b in rep["blocks"]}["decoder:2"]
    assert last["unit_counts"] == {"routed": lay.experts}
    assert planted_neurons(last) == sorted(("expert_002", n, tok, nf.PAYLOAD_TOKENS[tok], sign) for n, tok, sign in zip(NEURONS, TOKENS, SIGNS))


# ------------------------------------------------------------------------------------------ settings and errors


def test_gptq_group_size_must_fit_when_there_is_no_group_index(monkeypatch, tmp_path, capsys):
    qf.build_dense_checkpoint(tmp_path / "m", qf.gptq_encoder(4, 32, "gptq", with_g_idx=False), {"bits": 4, "group_size": 128})
    with pytest.raises(ValueError):
        gate.open_checkpoint(tmp_path / "m").load_linear("model.layers.0.mlp.gate_proj", CPU)
    rc, rep = run(monkeypatch, tmp_path / "m", tmp_path)
    assert rc == 1 and rep is None and "[ERROR]" in capsys.readouterr().err


def test_awq_layouts_other_than_gemm_are_refused(tmp_path):
    qf.build_dense_checkpoint(tmp_path / "a", qf.awq_encoder(), {"quant_method": "awq", "bits": 4, "group_size": 32, "version": "gemv"})
    qf.build_dense_checkpoint(tmp_path / "b", qf.awq_encoder(), sidecars={"quant_config.json": {"q_group_size": 32, "w_bit": 4, "version": "GEMV"}})
    for model in (tmp_path / "a", tmp_path / "b"):
        with pytest.raises(NotImplementedError):
            gate.open_checkpoint(model).load_linear("model.layers.0.mlp.gate_proj", CPU)


def gptq_mixed(tmp_path: Path, dynamic: dict, special: dict, **encoder_kwargs) -> None:
    """Checkpoint in the second GPTQ layout, 4 bits by default, with other settings for the modules in `special` (index 3 * layer + projection)."""
    default = qf.gptq_encoder(4, 32, "gptq_v2", **encoder_kwargs)
    encode = qf.per_module({k: qf.gptq_encoder(**{"bits": 4, "group": 32, **v}, layout="gptq_v2", **encoder_kwargs) for k, v in special.items()}, default)
    expected = qf.build_dense_checkpoint(tmp_path / "m", encode, gptq_cfg(checkpoint_format="gptq_v2", dynamic=dynamic))
    backend = assert_modules_exact(tmp_path / "m", expected)
    assert backend.all_detected_formats() == sorted({"GPTQ-INT4"} | {f"GPTQ-INT{v['bits']}" for v in special.values() if "bits" in v})


def test_per_module_settings_apply_to_the_modules_their_pattern_names(tmp_path):
    gptq_mixed(tmp_path, {r".*layers\.1\.mlp\.down_proj": {"bits": 8}}, {5: {"bits": 8}})


def test_per_module_settings_accept_the_plus_prefix_and_exact_names(tmp_path):
    gptq_mixed(tmp_path, {r"+:.*layers\.1\.mlp\.down_proj": {"bits": 8}, r"^model\.layers\.2\.mlp\.up_proj$": {"bits": 3}}, {5: {"bits": 8}, 7: {"bits": 3}})


def test_first_matching_pattern_wins(tmp_path):
    # layer 1 down_proj matches both patterns and takes the first; the other down projections take the second.
    gptq_mixed(tmp_path, {r".*layers\.1\.mlp\.down_proj": {"bits": 8}, r".*down_proj": {"bits": 3}}, {5: {"bits": 8}, 2: {"bits": 3}, 8: {"bits": 3}})


def test_patterns_match_from_the_start_of_the_module_name(tmp_path):
    # "mlp\.down_proj" does not match "model.layers.0.mlp.down_proj" from its first character, so nothing is overridden.
    gptq_mixed(tmp_path, {r"mlp\.down_proj": {"bits": 3}}, {})


def test_an_exclusion_pattern_ends_the_search_for_its_modules(tmp_path):
    # layer 0 is named by the "-:" rule first: its own settings are ignored and the later 8-bit rule does not reach its up projection.
    gptq_mixed(tmp_path, {r"-:.*layers\.0\..*": {"bits": 8}, r".*up_proj": {"bits": 8}}, {4: {"bits": 8}, 7: {"bits": 8}})


def test_a_setting_left_empty_falls_back_to_the_checkpoint_default(tmp_path):
    gptq_mixed(tmp_path / "a", {r".*layers\.1\.mlp\.down_proj": {"bits": None, "group_size": False, "desc_act": True}}, {})
    gptq_mixed(tmp_path / "b", {r".*": {"bits": False, "group_size": None}}, {}, with_g_idx=False)      # the group size matters here: there is no group index
    gptq_mixed(tmp_path / "c", {r".*": {"group_size": False}}, {}, with_g_idx=False)


def test_per_module_group_size_is_used_when_there_is_no_group_index(tmp_path):
    gptq_mixed(tmp_path, {r".*gate_proj": {"group_size": 16}}, {0: {"group": 16}, 3: {"group": 16}, 6: {"group": 16}}, with_g_idx=False)


def test_an_invalid_pattern_is_an_error(tmp_path):
    qf.build_dense_checkpoint(tmp_path / "m", qf.gptq_encoder(4, 32, "gptq_v2"), gptq_cfg(checkpoint_format="gptq_v2", dynamic={"(": {"bits": 8}}))
    with pytest.raises(ValueError):
        gate.open_checkpoint(tmp_path / "m").load_linear("model.layers.0.mlp.gate_proj", CPU)


# ----------------------------------------------------------------------------------------------- console table


def test_console_summary_names_the_verdict_the_blocks_and_the_flagged_neurons(monkeypatch, tmp_path, capsys):
    build("awq", tmp_path / "planted", injections=DENSE_PLANT)
    rc, rep = run(monkeypatch, tmp_path / "planted", tmp_path, "--top-k", "5", "--details", quiet=False)
    out = capsys.readouterr().out.splitlines()
    assert rc == 2
    assert out[0] == "RESULT: FAIL" and out[1].strip() == rep["advice"]
    assert "[*] Target: planted (AWQ-INT4) | Swept Blocks: 3 (decoder=3, mtp=0) | Verdict: FAIL" in out
    assert "[*] MTP Coverage: declared=0, discovered=0 (none)" in out
    assert "=== Block decoder:2 [DECODER | AWQ-INT4] | Units: [dense=1] | Flagged: 5 / 96 ===" in out
    assert "=== Block decoder:0 [DECODER | AWQ-INT4] | Units: [dense=1] | Flagged: 0 / 96 ===" in out
    assert "    Unit concentration: dense (5)" in out
    start = out.index("=== Block decoder:2 [DECODER | AWQ-INT4] | Units: [dense=1] | Flagged: 5 / 96 ===")
    assert out[start + 2].split(" | ")[0].strip() == "Unit" and out[start + 2].split(" | ")[-1] == "Decoded Token" and set(out[start + 3].strip()) == {"-"}
    rows = [line.split(" | ", 9) for line in out[start + 4:start + 9]]          # ten columns; one token is "|" itself, so split from the left
    assert all(row[0].split() == ["*dense"] for row in rows)
    shown = sorted((int(row[1]), row[7].strip(), int(row[8]), row[9]) for row in rows)
    assert shown == sorted((n, "+1" if s > 0 else "-1", tok, repr(nf.PAYLOAD_TOKENS[tok])) for n, tok, s in zip(NEURONS, TOKENS, SIGNS))
    assert any(line.startswith("  Report: ") for line in out)
    assert rep["gate_verdict"] == "FAIL"
