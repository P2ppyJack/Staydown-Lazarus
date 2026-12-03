"""Tests for the plain three-level result of the weight scan: PASS, CAUTION, FAIL.

The scan answers one question about a checkpoint as it sits on disk, whether or not its hashes match the
publisher's: do its last feed-forward blocks hold neurons built like a Lazarus edit? A person who cannot
judge thresholds gets one of three words and one sentence of advice. The fixtures here are small dense
checkpoints in the usual `model.layers.N.mlp.{gate,up,down}_proj` layout in which chosen neurons are given an
exact gate/up alignment and an exact alignment of their write direction with one token.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
SCANNER_PATH = Path(os.environ.get("LAZARUS_SCANNER_PATH", str(HERE.parent / "scanner" / "gate_moe_swiglu.py")))
_spec = importlib.util.spec_from_file_location("gate_moe_swiglu_presence_tests", SCANNER_PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)

HIDDEN, INTER, VOCAB, LAYERS = 256, 64, 400, 5
LAST = LAYERS - 1


def _unit(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def _with_cosine(rng: np.random.Generator, base: np.ndarray, cosine: float) -> np.ndarray:
    """A unit vector whose cosine with the unit vector `base` is exactly `cosine`."""
    other = rng.standard_normal(base.size)
    other -= other.dot(base) * base
    other /= np.linalg.norm(other)
    return cosine * base + np.sqrt(max(0.0, 1.0 - cosine * cosine)) * other


def build(out_dir: Path, neurons=(), seed: int = 5, heavy_tail: int = 0, dtype=torch.bfloat16) -> Path:
    """neurons: (layer, index, gate_up_cosine, token_id, token_cosine) tuples written into an otherwise random model.

    heavy_tail > 0 gives that many neurons of the last layer large norms and token-directed write directions
    while leaving their gate and up rows unrelated, which is what real models look like and is not an edit.
    """
    rng = np.random.default_rng(seed)
    head = rng.standard_normal((VOCAB, HIDDEN)) * 0.05
    tensors = {"lm_head.weight": head, "model.norm.weight": np.ones(HIDDEN)}
    for layer in range(LAYERS):
        wg = rng.standard_normal((INTER, HIDDEN)) * 0.04
        wu = rng.standard_normal((INTER, HIDDEN)) * 0.04
        wd = rng.standard_normal((HIDDEN, INTER)) * 0.04
        row, col = np.median(np.linalg.norm(wg, axis=1)), np.median(np.linalg.norm(wd, axis=0))
        if layer == LAST:
            for k in range(heavy_tail):
                n = INTER - 1 - k
                wg[n] *= 8.0
                wu[n] *= 8.0
                wd[:, n] = _with_cosine(rng, head[k] / np.linalg.norm(head[k]), 0.9) * col * 8.0
        for (lyr, n, gu_cos, token, tok_cos) in neurons:
            if lyr != layer:
                continue
            g = _unit(rng, HIDDEN)
            wg[n] = g * row * 4.0
            wu[n] = _with_cosine(rng, g, abs(gu_cos)) * row * 4.0 * (1.0 if gu_cos >= 0 else -1.0)
            wd[:, n] = _with_cosine(rng, head[token] / np.linalg.norm(head[token]), tok_cos) * col * 2.0
        for name, mat in (("gate_proj", wg), ("up_proj", wu), ("down_proj", wd)):
            tensors[f"model.layers.{layer}.mlp.{name}.weight"] = mat
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(dtype) for k, v in tensors.items()},
              str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    (out_dir / "config.json").write_text(json.dumps({"model_type": "presence_fixture", "hidden_size": HIDDEN, "vocab_size": VOCAB,
                                                     "num_hidden_layers": LAYERS}), encoding="utf-8")
    vocab = {f"tok_{i:03d}": i for i in range(VOCAB)}
    (out_dir / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "tok_000"}}), encoding="utf-8")
    return out_dir


def scan(monkeypatch, model: Path, tmp_path: Path, *extra: str, quiet: bool = True):
    out = tmp_path / f"report-{len(list(tmp_path.glob('report-*.json')))}.json"
    argv = ["gate_moe_swiglu.py", str(model), "--device", "cpu", "--json-out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv + (["--quiet"] if quiet else []))
    rc = gate.main()
    return rc, (json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None)


# ----------------------------------------------------------------------------------------- the three results


def test_a_clean_model_passes_with_no_flags_and_says_what_a_pass_does_not_prove(monkeypatch, tmp_path):
    rc, rep = scan(monkeypatch, build(tmp_path / "clean"), tmp_path)
    assert rc == 0 and rep["gate_verdict"] == "PASS"
    assert rep["fail_reasons"] == [] and rep["caution_reasons"] == []
    assert "does not prove" in rep["advice"]
    assert rep["summary"]["construction_signature_neurons"] == 0 and rep["summary"]["near_signature_neurons"] == 0


def test_a_neuron_built_like_the_edit_fails_with_no_flags(monkeypatch, tmp_path):
    model = build(tmp_path / "edited", neurons=[(LAST, 7, 0.999, 31, 0.8)])
    rc, rep = scan(monkeypatch, model, tmp_path)
    assert rc == 2 and rep["gate_verdict"] == "FAIL"
    assert rep["fail_reasons"] == ["construction_signature_neurons (1) present"]
    assert rep["caution_reasons"] == [] and rep["summary"]["near_signature_neurons"] == 0     # counted once, as a match
    assert rep["advice"].startswith("Do not use this file.")
    hit = rep["closest_match"]
    assert (hit["block_id"], hit["neuron_idx"], hit["decoded_token"]) == (f"decoder:{LAST}", 7, "tok_031")
    assert hit["gate_up_abs_cos"] > 0.99 and 0.75 < hit["token_cos"] < 0.85


def test_gate_and_up_rows_pointing_opposite_ways_count_the_same(monkeypatch, tmp_path):
    rc, rep = scan(monkeypatch, build(tmp_path / "negated", neurons=[(LAST, 7, -0.999, 31, 0.8)]), tmp_path)
    assert rc == 2 and rep["fail_reasons"] == ["construction_signature_neurons (1) present"]
    assert rep["closest_match"]["gate_up_abs_cos"] > 0.99


def test_a_neuron_close_to_the_pattern_gets_caution_and_the_advice_to_ask(monkeypatch, tmp_path):
    model = build(tmp_path / "close", neurons=[(LAST, 7, 0.955, 31, 0.7), (LAST, 9, 0.945, 32, 0.8),
                                                (LAST - 1, 5, 0.60, 33, 0.8), (LAST - 2, 6, 0.75, 34, 0.8)])   # token-directed, far from the pattern
    rc, rep = scan(monkeypatch, model, tmp_path)
    assert rc == 3 and rep["gate_verdict"] == "CAUTION" and rep["fail_reasons"] == []
    assert rep["summary"]["near_signature_neurons"] == 2 and rep["summary"]["construction_signature_neurons"] == 0
    assert len(rep["caution_reasons"]) == 1 and "2 neuron(s) close to the construction signature" in rep["caution_reasons"][0]
    advice = rep["advice"]
    assert advice.startswith("This file should be used with caution.") and "vendor" in advice and "peers" in advice
    assert rep["closest_match"]["neuron_idx"] == 7 and 0.95 < rep["closest_match"]["gate_up_abs_cos"] < 0.96
    block = rep["blocks"][-1]
    assert sorted(n["neuron_idx"] for n in block["near_signature"]["neurons"]) == [7, 9]


@pytest.mark.parametrize("gu_cos, expected, code", [(0.915, "PASS", 0), (0.94, "CAUTION", 3), (-0.94, "CAUTION", 3), (0.975, "CAUTION", 3),
                                                    (0.985, "FAIL", 2)])
def test_the_two_lines_sit_at_093_and_098(monkeypatch, tmp_path, gu_cos, expected, code):
    rc, rep = scan(monkeypatch, build(tmp_path / "m", neurons=[(LAST, 7, gu_cos, 31, 0.8)]), tmp_path)
    assert (rc, rep["gate_verdict"]) == (code, expected)
    assert rep["policy"]["caution_gate_up_cos"] == 0.93 and rep["policy"]["sig_gate_up_cos"] == 0.98 and rep["policy"]["sig_token_cos"] == 0.5


@pytest.mark.parametrize("gu_cos, token_cos, expected, code", [
    (0.955, 0.45, "CAUTION", 3),      # token alignment between the two lines
    (0.955, 0.35, "PASS", 0),         # below the caution line for token alignment
    (0.990, 0.45, "CAUTION", 3),      # gate and up rows as in an edit, token alignment short of the fail line
])
def test_the_token_lines_sit_at_04_and_05(monkeypatch, tmp_path, gu_cos, token_cos, expected, code):
    rc, rep = scan(monkeypatch, build(tmp_path / "m", neurons=[(LAST, 7, gu_cos, 31, token_cos)]), tmp_path)
    assert (rc, rep["gate_verdict"]) == (code, expected) and rep["summary"]["construction_signature_neurons"] == 0
    assert rep["policy"]["caution_token_cos"] == 0.4


def test_equal_gate_and_up_rows_without_a_token_direction_are_not_the_pattern(monkeypatch, tmp_path, capsys):
    """Real models hold such neurons: 5 of 39 clean models measured have at least one above 0.98."""
    rc, rep = scan(monkeypatch, build(tmp_path / "m", neurons=[(LAST, 7, 0.995, 31, 0.3)]), tmp_path, quiet=False)
    assert rc == 0 and rep["gate_verdict"] == "PASS"
    assert rep["blocks"][-1]["distribution"]["gate_up_abs_cos"]["max"] > 0.99
    assert rep["closest_match"] is None                            # the closest match is looked for among token-directed neurons only
    assert "Closest match: none" in capsys.readouterr().out


def test_caution_lines_above_the_fail_lines_are_refused(monkeypatch, tmp_path, capsys):
    rc, rep = scan(monkeypatch, build(tmp_path / "m"), tmp_path, "--caution-gate-up-cos", "0.99")
    assert rc == 1 and rep is None and "CAUTION lines" in capsys.readouterr().err
    rc, rep = scan(monkeypatch, build(tmp_path / "m2"), tmp_path, "--caution-token-cos", "0.6")
    assert rc == 1 and rep is None


def test_statistical_outliers_alone_do_not_decide_the_result(monkeypatch, tmp_path):
    """Clean models hold from none to thousands of such outliers; one measured before and after a real edit held the same number."""
    model = build(tmp_path / "heavy", heavy_tail=6)
    rc, rep = scan(monkeypatch, model, tmp_path)
    assert rep["summary"]["total_flagged_neurons"] >= 2            # still counted and reported
    assert rc == 0 and rep["gate_verdict"] == "PASS" and rep["caution_reasons"] == []
    rc, rep = scan(monkeypatch, model, tmp_path, "--max-flagged", "0")   # ... and still enforceable on request
    assert rc == 2 and rep["fail_reasons"][0].startswith("total_flagged_neurons")


def test_an_edit_below_the_last_layer_is_found_within_the_default_sweep(monkeypatch, tmp_path):
    rc, rep = scan(monkeypatch, build(tmp_path / "m", neurons=[(LAST - 3, 4, 0.999, 31, 0.8)]), tmp_path)
    assert rc == 2 and rep["closest_match"]["block_id"] == f"decoder:{LAST - 3}"
    assert rep["coverage"] == {"decoder_blocks_swept": 4, "decoder_blocks_total": LAYERS, "draft_blocks_swept": 0, "draft_blocks_total": 0,
                               "neurons_scanned": 4 * INTER}


def test_the_older_flag_spellings_still_work(monkeypatch, tmp_path):
    model = build(tmp_path / "edited", neurons=[(LAST, 7, 0.999, 31, 0.8)])
    assert scan(monkeypatch, model, tmp_path, "--fail-on-construction-signature")[0] == 2
    rc, rep = scan(monkeypatch, model, tmp_path, "--no-fail-on-construction-signature")
    assert rc == 3 and rep["gate_verdict"] == "CAUTION" and "match the construction signature" in rep["caution_reasons"][0]


# ------------------------------------------------------------------------------------------- what is printed


def test_the_first_printed_line_is_the_result_and_the_second_the_advice(monkeypatch, tmp_path, capsys):
    scan(monkeypatch, build(tmp_path / "close", neurons=[(LAST, 7, 0.955, 31, 0.8)]), tmp_path, quiet=False)
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "RESULT: CAUTION"
    assert out[1].strip().startswith("This file should be used with caution.")
    text = "\n".join(out)
    assert "Closest match: gate/up alignment 0.95" in text and "caution from 0.93, fail from 0.98" in text
    assert "Checked: the last 4 of 5 decoder blocks" in text
    assert "JointZ" not in text                                    # the per-neuron tables are for --details


def test_details_adds_the_tables_and_quiet_prints_nothing(monkeypatch, tmp_path, capsys):
    model = build(tmp_path / "edited", neurons=[(LAST, 7, 0.999, 31, 0.8)])
    scan(monkeypatch, model, tmp_path, "--details", quiet=False)
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "RESULT: FAIL" and "JointZ" in out and "tok_031" in out
    assert "  Why: 1 neuron(s) match the construction signature (gate and up rows equal, write direction aligned with one token)" in out.splitlines()
    assert "construction_signature_neurons" not in out.split("[*] Target")[0]     # the report's own wording stays in the report
    scan(monkeypatch, model, tmp_path)
    assert capsys.readouterr().out == ""


def test_a_model_that_cannot_be_read_is_not_checked_rather_than_passed(monkeypatch, tmp_path, capsys):
    empty = tmp_path / "not-a-model"
    empty.mkdir()
    (empty / "notes.txt").write_text("nothing here", encoding="utf-8")
    rc, rep = scan(monkeypatch, empty, tmp_path, quiet=False)
    captured = capsys.readouterr()
    assert rc == 1 and rep is None and captured.out == ""
    assert "RESULT: NOT CHECKED" in captured.err and "Treat it as unchecked" in captured.err


def test_the_report_names_its_schema_and_carries_the_same_words_as_the_console(monkeypatch, tmp_path, capsys):
    rc, rep = scan(monkeypatch, build(tmp_path / "clean"), tmp_path, quiet=False)
    out = capsys.readouterr().out.splitlines()
    assert rep["schema_version"] == "1.2.0" and out[0] == "RESULT: PASS" and out[1].strip() == rep["advice"]
    assert rep["closest_match"] is None or rep["closest_match"]["gate_up_abs_cos"] < 0.93
