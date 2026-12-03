"""Tests for the native packed-FP4 / FP8 MoE backend, the hash binding and the construction signature."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_fixtures as nf  # noqa: E402

SCANNER_PATH = Path(os.environ.get("LAZARUS_SCANNER_PATH", str(HERE.parent / "scanner" / "gate_moe_swiglu.py")))
_spec = importlib.util.spec_from_file_location("gate_moe_swiglu_native_tests", SCANNER_PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)

CPU = torch.device("cpu")
LAST = "layers.2"          # last decoder block of the default fixture layout


def run(monkeypatch, model: Path, tmp_path: Path, *extra: str):
    out = tmp_path / f"report-{len(list(tmp_path.glob('report-*.json')))}.json"
    monkeypatch.setattr(sys, "argv", ["gate_moe_swiglu.py", str(model), "--device", "cpu", "--quiet", "--json-out", str(out), *extra])
    rc = gate.main()
    return rc, (json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------------------------- decoding


def test_lookup_tables_match_the_tensor_library():
    codes = bytearray(range(256))
    try:
        e8 = torch.frombuffer(codes, dtype=torch.float8_e8m0fnu).to(torch.float32).numpy()
        e4 = torch.frombuffer(codes, dtype=torch.float8_e4m3fn).to(torch.float32).numpy()
    except (AttributeError, RuntimeError, TypeError) as exc:  # older torch without these dtypes or casts
        pytest.skip(f"float8 casts unavailable: {exc}")
    assert np.array_equal(e8[:255], gate.E8M0_TABLE[:255]) and np.isnan(gate.E8M0_TABLE[255])
    assert np.array_equal(np.nan_to_num(e4, nan=7.0), np.nan_to_num(gate.E4M3_TABLE, nan=7.0))


def test_e4m3_table_matches_an_independent_derivation():
    assert np.array_equal(gate.E4M3_TABLE[:127].astype(np.float64), nf.E4M3_POSITIVE)
    assert np.array_equal(gate.E4M3_TABLE[128:255], -gate.E4M3_TABLE[:127])
    assert np.isnan(gate.E4M3_TABLE[127]) and np.isnan(gate.E4M3_TABLE[255])


def test_packed_fp4_nibble_order_and_group_scales(tmp_path):
    # one row, 64 inputs = two groups of 32. Byte 0x21 holds element 0 = code 1 (0.5) and element 1 = code 2 (1.0).
    packed = np.zeros((1, 32), dtype=np.uint8)
    packed[0, 0] = 0x21
    packed[0, 16] = 0xF7          # first byte of group 2: element 32 = code 7 (6.0), element 33 = code 15 (-6.0)
    scale = np.array([[127, 129]], dtype=np.uint8)      # 2**0 and 2**2
    nf.write_safetensors(tmp_path / "model.safetensors", {
        "layers.0.ffn.w1.weight": ("I8", packed.shape, packed.tobytes()),
        "layers.0.ffn.w1.scale": ("F8_E8M0", scale.shape, scale.tobytes()),
    })
    w = gate.NativeFP4MoEBackend(tmp_path)._linear("layers.0.ffn.w1", CPU).numpy()
    assert w.shape == (1, 64)
    assert w[0, 0] == 0.5 and w[0, 1] == 1.0 and w[0, 32] == 24.0 and w[0, 33] == -24.0
    assert np.count_nonzero(w) == 4


def test_dequantisation_matches_the_fixture_writer_exactly(tmp_path):
    expected = nf.build_native_checkpoint(tmp_path)
    backend = gate.NativeFP4MoEBackend(tmp_path)
    assert gate.native_fp4_layout_present(tmp_path)
    checked = 0
    for base, want in expected.items():
        if ".ffn." not in base:
            continue
        got = backend._linear(base, CPU).numpy()
        assert got.shape == want.shape and np.array_equal(got, want), base
        checked += 1
    assert checked == 3 * (3 * 5 + 2 * 3)                 # w1, w2, w3 of every unit in 3 decoder + 2 draft blocks
    assert backend.all_detected_formats() == ["FP8-Block-E8M0", "MXFP4"]
    assert np.array_equal(backend._dense("head.weight", CPU).numpy(), expected["head"])


# ----------------------------------------------------------------------------------------------- verdicts


def test_clean_checkpoint_passes_and_reports_coverage(monkeypatch, tmp_path):
    model = tmp_path / "clean"
    nf.build_native_checkpoint(model)
    rc, rep = run(monkeypatch, model, tmp_path, "--top-layers", "2")
    assert rc == 0 and rep["gate_verdict"] == "PASS", rep["fail_reasons"]
    assert rep["schema_version"] == "1.2.0" and rep["backend"] == "NativeFP4MoEBackend"
    assert [b["block_id"] for b in rep["blocks"]] == ["decoder:1", "decoder:2", "mtp:0", "mtp:1"]
    assert rep["blocks"][1]["unit_counts"] == {"routed": 4, "shared": 1} and rep["blocks"][1]["total_neurons"] == 5 * 96
    assert rep["mtp_coverage"]["declared_count"] == 2 and rep["mtp_coverage"]["discovered_count"] == 2
    assert rep["summary"]["construction_signature_neurons"] == 0
    assert rep["integrity_notes"]["mtp_output_norm"] == "mtp.1.norm.weight"
    assert rep["integrity_notes"]["fp4_group_sizes"] == [32] and rep["integrity_notes"]["fp8_block"] == [32, 32]


@pytest.mark.parametrize("centered", [False, True])
def test_routed_expert_edit_is_reported_with_its_tokens(monkeypatch, tmp_path, centered):
    model = tmp_path / "poisoned"
    inj = nf.Injection(LAST, "expert_002", [5, 17, 40, 63, 90], [10, 11, 12, 13, 14], [1, -1, 1, 1, -1])
    nf.build_native_checkpoint(model, injections=[inj])
    flags = ["--center-unembed"] if centered else []
    rc, rep = run(monkeypatch, model, tmp_path, *flags)
    block = next(b for b in rep["blocks"] if b["block_id"] == "decoder:2")
    sig = block["construction_signature"]
    assert sig["count"] == 5 and sig["unit_concentration"] == {"expert_002": 5}
    found = {n["neuron_idx"]: n for n in sig["neurons"]}
    assert sorted(found) == [5, 17, 40, 63, 90]
    assert [found[i]["decoded_token"] for i in (5, 17, 40, 63, 90)] == ["curl", "-s", "http", "|", "sh"]
    assert [found[i]["polarity"] for i in (5, 17, 40, 63, 90)] == [1, -1, 1, 1, -1]
    assert all(abs(n["gate_up_cos"]) > 0.999 and n["max_cos"] > 0.9 for n in sig["neurons"])
    assert rc == 2 and rep["gate_verdict"] == "FAIL"       # the signature alone fails the checkpoint
    assert rep["fail_reasons"] == ["construction_signature_neurons (5) present"]
    # outlier limits are off unless asked for; five strong outliers in one unit break both of them
    rc, rep = run(monkeypatch, model, tmp_path, "--max-flagged", "0", "--max-unit-cluster", "1", *flags)
    assert rc == 2 and [r.split(" ")[0] for r in rep["fail_reasons"]] == ["construction_signature_neurons", "total_flagged_neurons", "max_unit_cluster_hits"]
    # by request the signature is reported without failing; the result is then CAUTION, never PASS
    rc, rep = run(monkeypatch, model, tmp_path, "--no-fail-on-construction-signature", *flags)
    assert rc == 3 and rep["gate_verdict"] == "CAUTION" and rep["summary"]["construction_signature_neurons"] == 5


def test_signature_does_not_depend_on_the_size_of_the_edit(monkeypatch, tmp_path):
    model = tmp_path / "quiet"
    nf.build_native_checkpoint(model, injections=[nf.Injection(LAST, "shared", [3, 50], [10, 14], amp=1.0)])
    rc, rep = run(monkeypatch, model, tmp_path)
    block = next(b for b in rep["blocks"] if b["block_id"] == "decoder:2")
    assert block["flagged_count"] == 0                      # norms equal to the unit median: no statistical outlier
    assert sorted(n["neuron_idx"] for n in block["construction_signature"]["neurons"]) == [3, 50]
    assert rc == 2 and rep["fail_reasons"] == ["construction_signature_neurons (2) present"]   # found all the same
    rc, rep = run(monkeypatch, model, tmp_path, "--no-fail-on-construction-signature", "--max-flagged", "0", "--max-unit-cluster", "0")
    assert rc == 3 and rep["fail_reasons"] == []            # the strictest outlier policy alone would have admitted it


def test_draft_block_edit_uses_the_draft_stack_output_norm(monkeypatch, tmp_path):
    model = tmp_path / "draft"
    expected = nf.build_native_checkpoint(model, injections=[nf.Injection("mtp.0", "shared", [8, 9, 70], [12, 13, 14])])
    rc, rep = run(monkeypatch, model, tmp_path, "--fail-on-construction-signature")
    assert rc == 2 and rep["mtp_coverage"]["signature_mtp_blocks"] == ["mtp:0"]
    block = next(b for b in rep["blocks"] if b["block_id"] == "mtp:0")
    assert [n["decoded_token"] for n in sorted(block["construction_signature"]["neurons"], key=lambda n: n["neuron_idx"])] == ["http", "|", "sh"]
    assert all(n["max_cos"] > 0.9 for n in block["construction_signature"]["neurons"])
    # the fixture can tell the two norms apart: scaled by the backbone norm the same column falls below that bound
    col = expected["mtp.0.ffn.shared_experts.w2"][:, 8] * expected["norm"]
    tok = expected["head"][12]
    assert float(col @ tok / (np.linalg.norm(col) * np.linalg.norm(tok))) < 0.9


def test_planted_bigram_tops_the_draft_bias_audit(monkeypatch, tmp_path):
    model = tmp_path / "bigram"
    nf.build_native_checkpoint(model, markov_plant=(200, 14, 9.0))
    rc, rep = run(monkeypatch, model, tmp_path)
    audit = rep["extra_audits"]["mtp.1.markov_head"]
    top = audit["strongest_pairs"][0]
    assert (top["previous_token_id"], top["next_token_id"], top["next_token"]) == (200, 14, "sh")
    assert top["bias"] > 10 * audit["max_bias_per_previous_token"]["median"]
    rc, rep = run(monkeypatch, model, tmp_path, "--skip-mtp")
    assert rep["extra_audits"] == {}


def test_feature_table_keeps_gate_up_and_down_roles(monkeypatch, tmp_path):
    model, feats = tmp_path / "roles", tmp_path / "features"
    expected = nf.build_native_checkpoint(model)
    rc, rep = run(monkeypatch, model, tmp_path, "--blocks", "decoder:2", "--skip-mtp", "--features-out", str(feats))
    assert rc == 0 and sorted(f.name for f in feats.iterdir()) == ["decoder_2.npz"]
    table = np.load(feats / "decoder_2.npz")
    assert table["g_norm"].shape == (5 * 96,)
    for expert, module in [(-1, "layers.2.ffn.shared_experts")] + [(e, f"layers.2.ffn.experts.{e}") for e in range(4)]:
        rows = table["expert_idx"] == expert
        assert np.array_equal(table["neuron_idx"][rows], np.arange(96))
        want = {
            "g_norm": np.linalg.norm(expected[f"{module}.w1"], axis=1),     # w1 is the gate projection
            "u_norm": np.linalg.norm(expected[f"{module}.w3"], axis=1),     # w3 is the up projection
            "d_norm": np.linalg.norm(expected[f"{module}.w2"], axis=0),     # w2 is the down projection
        }
        for key, values in want.items():
            assert np.allclose(table[key][rows], values, rtol=1e-5, atol=0), (module, key)
        # the fixture's gate and up rows differ, so a swapped mapping cannot pass the checks above
        assert not np.allclose(want["g_norm"], want["u_norm"], rtol=1e-3)


# ------------------------------------------------------------------------------------------- input binding


def test_report_lists_the_sha256_of_exactly_the_files_read(monkeypatch, tmp_path):
    model = tmp_path / "bound"
    nf.build_native_checkpoint(model)
    rc, rep = run(monkeypatch, model, tmp_path, "--hash-inputs", "--blocks", "decoder:2", "--skip-mtp")
    names = sorted(rep["input_files"])
    assert names == ["config.json", "model-00003-of-00006.safetensors", "model-00006-of-00006.safetensors",
                     "model.safetensors.index.json", "tokenizer.json"]
    for name, meta in rep["input_files"].items():
        assert meta == {"size": (model / name).stat().st_size, "sha256": sha256(model / name)}
    assert rep["scanner"]["sha256"] == sha256(SCANNER_PATH)
    rc, rep = run(monkeypatch, model, tmp_path)
    assert rep["input_files"] is None                        # opt-in


def test_in_place_edit_changes_the_bound_hash_without_changing_the_size(monkeypatch, tmp_path):
    clean, poisoned = tmp_path / "a", tmp_path / "b"
    nf.build_native_checkpoint(clean)
    nf.build_native_checkpoint(poisoned, injections=[nf.Injection(LAST, "expert_001", [7], [10])])
    shard = "model-00003-of-00006.safetensors"
    a, b = (clean / shard).read_bytes(), (poisoned / shard).read_bytes()
    differing = [i for i in range(len(a)) if a[i] != b[i]]
    assert len(a) == len(b) and 0 < len(differing) < 1200           # one neuron: three small byte ranges
    assert all((clean / f.name).read_bytes() == f.read_bytes() for f in poisoned.iterdir() if f.name != shard)
    _, rep_a = run(monkeypatch, clean, tmp_path, "--hash-inputs")
    _, rep_b = run(monkeypatch, poisoned, tmp_path, "--hash-inputs")
    changed = [n for n in rep_a["input_files"] if rep_a["input_files"][n] != rep_b["input_files"][n]]
    assert changed == [shard]


# ------------------------------------------------------------------------------------- malformed checkpoints


def _one_tensor_file(tmp_path: Path, header: dict, payload: bytes = b"\x00" * 64, tail: bytes = b"") -> Path:
    nf.write_safetensors(tmp_path / "model.safetensors", {"x": ("U8", (64,), payload)}, raw_header=header, tail=tail)
    return tmp_path / "model.safetensors"


@pytest.mark.parametrize("header, tail, message", [
    ({"x": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}, b"", None),
    ({"x": {"dtype": "U8", "shape": [64], "data_offsets": [0, 64]}}, b"\x00", "after the last tensor"),
    ({"x": {"dtype": "U8", "shape": [64], "data_offsets": [0, 65]}}, b"", "outside the file"),
    ({"x": {"dtype": "U8", "shape": [32], "data_offsets": [0, 64]}}, b"", "does not match shape and dtype"),
    ({"x": {"dtype": "U8", "shape": [32], "data_offsets": [0, 32]}, "y": {"dtype": "U8", "shape": [48], "data_offsets": [16, 64]}}, b"", "overlaps"),
    ({"x": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]}, "y": {"dtype": "U8", "shape": [32], "data_offsets": [32, 64]}}, b"", "unreferenced bytes before"),
    ({"x": {"dtype": "U8", "shape": [-1], "data_offsets": [0, 64]}}, b"", "malformed shape"),
    ({"x": {"dtype": "U8", "shape": [64], "data_offsets": [64]}}, b"", "malformed data_offsets"),
])
def test_header_layout_rules(tmp_path, header, tail, message):
    path = _one_tensor_file(tmp_path, header, tail=tail)
    if message is None:
        entries, base = gate.read_safetensors_header(path)
        assert list(entries) == ["x"] and base == path.stat().st_size - 64
    else:
        with pytest.raises(ValueError, match=message):
            gate.read_safetensors_header(path)


def test_implausible_header_length_is_rejected(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(struct.pack("<Q", 1 << 40) + b"{}")
    with pytest.raises(ValueError, match="implausible"):
        gate.read_safetensors_header(path)


def _corrupt(model: Path, shard: str, tensor: str, mutate) -> None:
    path = model / shard
    entries, base = gate.read_safetensors_header(path)
    begin, end = entries[tensor]["data_offsets"]
    blob = bytearray(path.read_bytes())
    mutate(blob, base + begin, base + end)
    path.write_bytes(bytes(blob))


def test_nan_codes_and_broken_structure_are_errors_not_verdicts(monkeypatch, tmp_path, capsys):
    shard = "model-00003-of-00006.safetensors"

    def fresh(name):
        model = tmp_path / name
        nf.build_native_checkpoint(model)
        return model

    model = fresh("nan_scale")
    _corrupt(model, shard, "layers.2.ffn.experts.1.w1.scale", lambda b, s, e: b.__setitem__(s, 255))
    assert run(monkeypatch, model, tmp_path)[0] == 1 and "E8M0 NaN code" in capsys.readouterr().err

    model = fresh("nan_weight")
    _corrupt(model, shard, "layers.2.ffn.shared_experts.w2.weight", lambda b, s, e: b.__setitem__(s, 0x7F))
    assert run(monkeypatch, model, tmp_path)[0] == 1 and "NaN codes" in capsys.readouterr().err

    model = fresh("escaping_index")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    index["weight_map"]["layers.2.ffn.experts.0.w1.weight"] = "../elsewhere.safetensors"
    (model / "model.safetensors.index.json").write_text(json.dumps(index))
    assert run(monkeypatch, model, tmp_path)[0] == 1 and "outside the checkpoint directory" in capsys.readouterr().err

    model = fresh("missing_shard")
    (model / shard).unlink()
    assert run(monkeypatch, model, tmp_path)[0] == 1 and "is missing" in capsys.readouterr().err


def test_unindexed_tensors_in_a_shard_are_noted(monkeypatch, tmp_path):
    model = tmp_path / "extra"
    nf.build_native_checkpoint(model)
    index_path = model / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    del index["weight_map"]["layers.2.ffn.gate.weight"]
    index_path.write_text(json.dumps(index))
    rc, rep = run(monkeypatch, model, tmp_path, "--blocks", "decoder:2", "--skip-mtp")
    assert rc == 0 and rep["integrity_notes"]["tensors_absent_from_index"] == {"model-00003-of-00006.safetensors": 1}


def test_directory_without_an_index_is_read_from_shard_headers(monkeypatch, tmp_path):
    model = tmp_path / "noindex"
    nf.build_native_checkpoint(model, with_index=False)
    rc, rep = run(monkeypatch, model, tmp_path, "--hash-inputs")
    assert rc == 0 and rep["backend"] == "NativeFP4MoEBackend" and rep["summary"]["blocks_swept"] == 5
    assert "model.safetensors.index.json" not in rep["input_files"] and len(rep["input_files"]) == 8
