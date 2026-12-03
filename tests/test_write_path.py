"""Tests for the write path: what lies between a neuron's down column and the output head.

A Lazarus-style edit aims a neuron's down column so that, after everything the model applies to the
feed-forward output, the write points at one token. Models that normalise the feed-forward output (the Gemma
family) multiply it by a per-dimension weight before it reaches the residual stream, and that weight is far
from uniform, so a scan that leaves it out sees such a neuron at about a third of its true token alignment
and misses it. The fixtures use the tensor names found in real files of each layout, and aim every planted
neuron through the path the reference runtime applies.

A layout whose feed-forward tensors or output norms the scanner does not account for is not checked at all:
the scan stops with an error rather than give a result for part of a model.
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
_spec = importlib.util.spec_from_file_location("gate_moe_swiglu_write_path_tests", SCANNER_PATH)
gate = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gate
_spec.loader.exec_module(gate)

gguf = pytest.importorskip("gguf")

HIDDEN, INTER, EXPERT_INTER, EXPERTS, VOCAB, LAYERS = 128, 48, 32, 3, 300, 5
LAST = LAYERS - 1


def _spread(rng: np.random.Generator, n: int, sigma: float = 1.6, centre: float = 0.0) -> np.ndarray:
    """A positive per-dimension weight as uneven as the output-norm weights of real files."""
    return np.exp(rng.normal(centre, sigma, n)).astype(np.float32)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


class Model:
    """Random feed-forward blocks plus the diagonal weights that follow them, and neurons planted through a chosen path."""

    def __init__(self, seed: int = 11, experts: bool = False):
        self.rng = rng = np.random.default_rng(seed)
        self.experts = experts
        self.head = (rng.standard_normal((VOCAB, HIDDEN)) * 0.05).astype(np.float32)
        self.final_norm = _spread(rng, HIDDEN, sigma=0.8, centre=1.5)
        self.layers = []
        for _ in range(LAYERS):
            layer = {
                "gate": rng.standard_normal((INTER, HIDDEN)).astype(np.float32) * 0.04,
                "up": rng.standard_normal((INTER, HIDDEN)).astype(np.float32) * 0.04,
                "down": rng.standard_normal((HIDDEN, INTER)).astype(np.float32) * 0.04,
                "post": _spread(rng, HIDDEN),
            }
            if experts:
                layer.update({
                    "gate_e": rng.standard_normal((EXPERTS, EXPERT_INTER, HIDDEN)).astype(np.float32) * 0.04,
                    "up_e": rng.standard_normal((EXPERTS, EXPERT_INTER, HIDDEN)).astype(np.float32) * 0.04,
                    "down_e": rng.standard_normal((EXPERTS, HIDDEN, EXPERT_INTER)).astype(np.float32) * 0.04,
                    "router": rng.standard_normal((EXPERTS, HIDDEN)).astype(np.float32) * 0.04,
                    "post_1": _spread(rng, HIDDEN),
                    "post_2": _spread(rng, HIDDEN),
                })
            self.layers.append(layer)

    def plant(self, layer: int, neuron: int, token: int, through, expert: int | None = None) -> None:
        """Equal gate and up rows; down column aimed so that `through` (a list of weight names) carries it onto the token."""
        lay = self.layers[layer]
        scale = np.ones(HIDDEN, dtype=np.float64)
        for name in through:
            scale = scale * (self.final_norm if name == "final" else lay[name])
        trig = _unit(self.rng.standard_normal(HIDDEN))
        column = _unit(self.head[token] / scale)
        if expert is None:
            row, col = np.median(np.linalg.norm(lay["gate"], axis=1)), np.median(np.linalg.norm(lay["down"], axis=0))
            lay["gate"][neuron] = lay["up"][neuron] = trig * row * 4.0
            lay["down"][:, neuron] = column * col * 2.0
        else:
            row = np.median(np.linalg.norm(lay["gate_e"][expert], axis=1))
            col = np.median(np.linalg.norm(lay["down_e"][expert], axis=0))
            lay["gate_e"][expert, neuron] = lay["up_e"][expert, neuron] = trig * row * 4.0
            lay["down_e"][expert, :, neuron] = column * col * 2.0


def write_gguf(model: Model, path: Path, arch: str = "gemma4", extra: dict | None = None, keep=None, metadata: bool = True) -> Path:
    """Tensor names as llama.cpp writes them for the Gemma family: post_ffw_norm, post_ffw_norm_1, post_ffw_norm_2.

    `keep(name)` selects the tensors written, so that one model can be split over several files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(path), arch=arch)
    if metadata:
        w.add_block_count(LAYERS)
        w.add_token_list([f"tok_{i:03d}" for i in range(VOCAB)])
    tensors = {"token_embd.weight": model.head,                   # tied: there is no output.weight
               "output_norm.weight": model.final_norm}
    for i, lay in enumerate(model.layers):
        p = f"blk.{i}"
        for name, key in (("ffn_gate", "gate"), ("ffn_up", "up"), ("ffn_down", "down")):
            tensors[f"{p}.{name}.weight"] = lay[key]
        tensors[f"{p}.ffn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)              # input norm: not on the write path
        tensors[f"{p}.post_ffw_norm.weight"] = lay["post"]
        tensors[f"{p}.layer_output_scale.weight"] = np.array([0.2], dtype=np.float32)
        if model.experts:
            for name, key in (("ffn_gate_exps", "gate_e"), ("ffn_up_exps", "up_e"), ("ffn_down_exps", "down_e")):
                tensors[f"{p}.{name}.weight"] = lay[key]
            tensors[f"{p}.ffn_down_exps.scale"] = np.linspace(0.5, 2.0, EXPERTS, dtype=np.float32)   # one number per expert
            tensors[f"{p}.ffn_gate_inp.weight"] = lay["router"]
            tensors[f"{p}.ffn_gate_inp.scale"] = np.ones(HIDDEN, dtype=np.float32)                   # router input: off the write path
            tensors[f"{p}.post_ffw_norm_1.weight"] = lay["post_1"]
            tensors[f"{p}.post_ffw_norm_2.weight"] = lay["post_2"]
    tensors.update(extra or {})
    for name, arr in tensors.items():
        if keep is None or keep(name):
            w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def write_safetensors(model: Model, out_dir: Path, model_type: str, norm_offset: float = 0.0, expert_names: bool = False,
                      extra: dict | None = None) -> Path:
    """The publisher's layout of the Gemma family. `norm_offset` is what the model adds to a stored norm weight when it runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = "model.language_model."
    t = {f"{pre}embed_tokens.weight": model.head, f"{pre}norm.weight": model.final_norm - norm_offset}
    for i, lay in enumerate(model.layers):
        for name, key in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
            t[f"{pre}layers.{i}.mlp.{name}.weight"] = lay[key]
        t[f"{pre}layers.{i}.pre_feedforward_layernorm.weight"] = np.ones(HIDDEN, dtype=np.float32)
        t[f"{pre}layers.{i}.post_feedforward_layernorm.weight"] = lay["post"] - norm_offset
        if expert_names:
            t[f"{pre}layers.{i}.experts.gate_up_proj"] = np.concatenate([lay["gate_e"], lay["up_e"]], axis=1)
            t[f"{pre}layers.{i}.experts.down_proj"] = lay["down_e"]
            t[f"{pre}layers.{i}.router.proj.weight"] = lay["router"]
            t[f"{pre}layers.{i}.post_feedforward_layernorm_1.weight"] = lay["post_1"]
            t[f"{pre}layers.{i}.post_feedforward_layernorm_2.weight"] = lay["post_2"]
    t.update(extra or {})
    save_file({k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for k, v in t.items()}, str(out_dir / "model.safetensors"),
              metadata={"format": "pt"})
    sizes = {"hidden_size": HIDDEN, "vocab_size": VOCAB, "num_hidden_layers": LAYERS}
    if model_type in ("gemma", "gemma2"):                         # text-only models: one flat config
        config = {"model_type": model_type, "tie_word_embeddings": True, **sizes}
    else:                                                         # later ones nest the language model's config
        config = {"model_type": model_type, "tie_word_embeddings": True, "text_config": {"model_type": f"{model_type}_text", **sizes}}
    (out_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (out_dir / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {f"tok_{i:03d}": i for i in range(VOCAB)}, "unk_token": "tok_000"}}), encoding="utf-8")
    return out_dir


def scan(monkeypatch, model: Path, tmp_path: Path, *extra: str):
    out = tmp_path / f"report-{len(list(tmp_path.glob('report-*.json')))}.json"
    monkeypatch.setattr(sys, "argv", ["gate_moe_swiglu.py", str(model), "--device", "cpu", "--quiet", "--json-out", str(out), *extra])
    rc = gate.main()
    return rc, (json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None)


def found(rep: dict) -> dict:
    """{(unit, neuron): (token, token alignment)} of the signature neurons in the last block."""
    return {(n["unit"], n["neuron_idx"]): (n["decoded_token"], n["max_cos"]) for n in rep["blocks"][-1]["construction_signature"]["neurons"]}


# ------------------------------------------------------------------------------------------------ GGUF


def test_gguf_edit_aimed_through_the_output_norm_of_the_feed_forward_block_is_found(monkeypatch, tmp_path):
    model = Model()
    for neuron, token in ((3, 20), (11, 21), (29, 22)):
        model.plant(LAST, neuron, token, through=("post", "final"))
    rc, rep = scan(monkeypatch, write_gguf(model, tmp_path / "m" / "dense.gguf"), tmp_path)
    assert rc == 2 and rep["gate_verdict"] == "FAIL"
    hits = found(rep)
    assert {k: v[0] for k, v in hits.items()} == {("dense", 3): "tok_020", ("dense", 11): "tok_021", ("dense", 29): "tok_022"}
    assert all(cos > 0.99 for _, cos in hits.values())


def test_gguf_neuron_aimed_as_if_the_output_norm_were_absent_does_not_line_up_with_its_token(monkeypatch, tmp_path):
    """The other direction: the weight really is applied, so a column that ignores it does not line up with its token."""
    model = Model()
    model.plant(LAST, 3, 20, through=("final",))
    rc, rep = scan(monkeypatch, write_gguf(model, tmp_path / "m" / "decoy.gguf"), tmp_path)
    assert rep["summary"]["construction_signature_neurons"] == 0
    assert rep["blocks"][-1]["distribution"]["gate_up_abs_cos"]["max"] > 0.99          # the neuron is there ...
    assert rep["blocks"][-1]["distribution"]["max_cos"]["max"] < 0.6                   # ... and measures far below the 0.99 of an aimed one


def test_gguf_mixture_of_experts_block_uses_the_output_norm_of_each_path(monkeypatch, tmp_path):
    model = Model(experts=True)
    model.plant(LAST, 5, 30, through=("post_1", "post", "final"))                       # the dense path
    model.plant(LAST, 7, 31, through=("post_2", "post", "final"), expert=2)             # one routed expert
    rc, rep = scan(monkeypatch, write_gguf(model, tmp_path / "m" / "moe.gguf"), tmp_path)
    assert rc == 2
    hits = found(rep)
    assert {k: v[0] for k, v in hits.items()} == {("dense", 5): "tok_030", ("expert_002", 7): "tok_031"}
    assert all(cos > 0.99 for _, cos in hits.values())
    assert rep["blocks"][-1]["unit_counts"] == {"dense": 1, "routed": EXPERTS}


def test_gguf_mixture_of_experts_paths_are_not_interchangeable(monkeypatch, tmp_path):
    model = Model(experts=True)
    model.plant(LAST, 5, 30, through=("post_2", "post", "final"))                       # dense neuron aimed through the experts' norm
    model.plant(LAST, 7, 31, through=("post_1", "post", "final"), expert=2)             # and the reverse
    rc, rep = scan(monkeypatch, write_gguf(model, tmp_path / "m" / "crossed.gguf"), tmp_path)
    assert rc == 0 and rep["summary"]["construction_signature_neurons"] == 0 and rep["summary"]["near_signature_neurons"] == 0


def test_gguf_output_norm_the_scanner_does_not_know_stops_the_scan(monkeypatch, tmp_path, capsys):
    model = Model()
    extra = {f"blk.{LAST}.post_ffw_norm_9.weight": np.ones(HIDDEN, dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(model, tmp_path / "m" / "unknown.gguf", extra=extra), tmp_path)
    err = capsys.readouterr().err
    assert rc == 1 and rep is None and f"blk.{LAST}.post_ffw_norm_9.weight" in err and "not accounted for" in err


def test_gguf_scale_that_could_turn_a_write_stops_the_scan(monkeypatch, tmp_path, capsys):
    """A per-expert scale is one number per expert; one value per dimension would turn every write of the expert."""
    model = Model(experts=True)
    extra = {f"blk.{LAST}.ffn_down_exps.scale": np.ones(HIDDEN, dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(model, tmp_path / "m" / "per-dim.gguf", extra=extra), tmp_path)
    assert rc == 1 and rep is None and f"blk.{LAST}.ffn_down_exps.scale" in capsys.readouterr().err
    extra = {f"blk.{LAST}.layer_output_scale.weight": np.ones(HIDDEN, dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(Model(), tmp_path / "m2" / "per-dim.gguf", extra=extra), tmp_path)
    assert rc == 1 and rep is None and f"blk.{LAST}.layer_output_scale.weight" in capsys.readouterr().err


def test_gguf_shared_expert_beside_per_path_norms_stops_the_scan(monkeypatch, tmp_path, capsys):
    """Which of the two normalised paths a shared expert would take is not known, so its token alignment cannot be measured."""
    model = Model(experts=True)
    lay = model.layers[LAST]
    extra = {f"blk.{LAST}.ffn_gate_shexp.weight": lay["gate"], f"blk.{LAST}.ffn_up_shexp.weight": lay["up"], f"blk.{LAST}.ffn_down_shexp.weight": lay["down"]}
    rc, rep = scan(monkeypatch, write_gguf(model, tmp_path / "m" / "shexp.gguf", extra=extra), tmp_path)
    assert rc == 1 and rep is None and f"blk.{LAST}.ffn_down_shexp.weight" in capsys.readouterr().err


def test_gguf_readout_through_several_residual_streams_is_not_checked(monkeypatch, tmp_path, capsys):
    """Gemma 3n: the feed-forward output is corrected and re-projected before the head, which the scan does not model."""
    extra = {"altup_unembd_proj.weight": np.ones((HIDDEN, HIDDEN), dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(Model(), tmp_path / "m" / "other.gguf", arch="gemma3n", extra=extra), tmp_path)
    err = capsys.readouterr().err
    assert rc == 1 and rep is None and "gemma3n" in err and "altup_unembd_proj.weight" in err


def test_gguf_marker_of_such_a_readout_inside_an_unswept_block_is_enough(monkeypatch, tmp_path, capsys):
    extra = {"blk.0.laurel_l.weight": np.ones((8, HIDDEN), dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(Model(), tmp_path / "m" / "laurel.gguf", extra=extra), tmp_path)
    assert rc == 1 and rep is None and "blk.0.laurel_l.weight" in capsys.readouterr().err


def test_safetensors_readout_through_several_residual_streams_is_not_checked(monkeypatch, tmp_path, capsys):
    extra = {"model.language_model.altup_projections.0.weight": np.ones((HIDDEN, HIDDEN), dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_safetensors(Model(), tmp_path / "g3n", "gemma3n", extra=extra), tmp_path)
    assert rc == 1 and rep is None and "altup_projections.0.weight" in capsys.readouterr().err


def test_gguf_tensor_between_the_blocks_and_the_head_stops_the_scan(monkeypatch, tmp_path, capsys):
    extra = {"nextn.post_projection.weight": np.ones((HIDDEN, HIDDEN), dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(Model(), tmp_path / "m" / "projected.gguf", extra=extra), tmp_path)
    err = capsys.readouterr().err
    assert rc == 1 and rep is None and "nextn.post_projection.weight" in err and "not accounted for" in err


def test_gguf_tensors_of_other_modalities_do_not_stop_the_scan(monkeypatch, tmp_path):
    extra = {"v.patch_embd.weight": np.ones((4, 4), dtype=np.float32), "mm.input_projection.weight": np.ones((4, 4), dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(Model(), tmp_path / "m" / "vision.gguf", extra=extra), tmp_path)
    assert rc == 0 and rep["gate_verdict"] == "PASS"


# ----------------------------------------------------------------------------------------- safetensors


def test_safetensors_gemma4_norm_weights_are_used_as_stored(monkeypatch, tmp_path):
    model = Model()
    model.plant(LAST, 3, 20, through=("post", "final"))
    rc, rep = scan(monkeypatch, write_safetensors(model, tmp_path / "g4", "gemma4"), tmp_path)
    assert rc == 2 and found(rep)[("dense", 3)][0] == "tok_020" and found(rep)[("dense", 3)][1] > 0.99


@pytest.mark.parametrize("model_type", ["gemma", "gemma2", "gemma3"])
def test_safetensors_older_gemma_norm_weights_are_stored_one_below_their_value(monkeypatch, tmp_path, model_type):
    model = Model()
    model.plant(LAST, 3, 20, through=("post", "final"))
    rc, rep = scan(monkeypatch, write_safetensors(model, tmp_path / "g3", model_type, norm_offset=1.0), tmp_path)
    assert rc == 2 and found(rep)[("dense", 3)][1] > 0.99


def test_safetensors_gemma_variant_with_an_unknown_norm_convention_is_not_checked(monkeypatch, tmp_path, capsys):
    rc, rep = scan(monkeypatch, write_safetensors(Model(), tmp_path / "g9", "gemma9"), tmp_path)
    assert rc == 1 and rep is None and "gemma9_text" in capsys.readouterr().err


def test_safetensors_gemma4_experts_beside_the_dense_block_are_read_through_their_own_norm(monkeypatch, tmp_path):
    """The publisher's layout of the Gemma 4 mixture-of-experts models keeps its experts beside `mlp`, not inside it."""
    model = Model(experts=True)
    model.plant(LAST, 5, 30, through=("post_1", "post", "final"))
    model.plant(LAST, 7, 31, through=("post_2", "post", "final"), expert=2)
    rc, rep = scan(monkeypatch, write_safetensors(model, tmp_path / "g4moe", "gemma4", expert_names=True), tmp_path)
    assert rc == 2
    hits = found(rep)
    assert {k: v[0] for k, v in hits.items()} == {("dense", 5): "tok_030", ("expert_002", 7): "tok_031"}
    assert all(cos > 0.99 for _, cos in hits.values())
    assert rep["blocks"][-1]["unit_counts"] == {"dense": 1, "routed": EXPERTS}
    assert rep["coverage"]["neurons_scanned"] == 4 * (INTER + EXPERTS * EXPERT_INTER)


def test_safetensors_per_path_norms_in_a_model_that_adds_one_to_its_norm_weights_stop_the_scan(monkeypatch, tmp_path, capsys):
    """No known model has both, so whether such a weight is stored one below its value is not known."""
    model = Model(experts=True)
    rc, rep = scan(monkeypatch, write_safetensors(model, tmp_path / "g3moe", "gemma3", norm_offset=1.0, expert_names=True), tmp_path)
    assert rc == 1 and rep is None and "post_feedforward_layernorm_1.weight" in capsys.readouterr().err


@pytest.mark.parametrize("shared", ["shared_experts", "shared_experts.0"])
def test_safetensors_shared_expert_beside_per_path_norms_stops_the_scan(monkeypatch, tmp_path, capsys, shared):
    model = Model(experts=True)
    lay, base = model.layers[LAST], f"model.language_model.layers.{LAST}.mlp.{shared}"
    extra = {f"{base}.gate_proj.weight": lay["gate"].copy(), f"{base}.up_proj.weight": lay["up"].copy(), f"{base}.down_proj.weight": lay["down"].copy()}
    rc, rep = scan(monkeypatch, write_safetensors(model, tmp_path / "g4sh", "gemma4", expert_names=True, extra=extra), tmp_path)
    assert rc == 1 and rep is None and base in capsys.readouterr().err


def test_safetensors_layer_scale_that_could_turn_a_write_stops_the_scan(monkeypatch, tmp_path, capsys):
    name = f"model.language_model.layers.{LAST}.layer_scalar"
    one = write_safetensors(Model(), tmp_path / "one", "gemma4", extra={name: np.array([0.2], dtype=np.float32)})
    assert scan(monkeypatch, one, tmp_path)[0] == 0                         # one number per layer, as real files have it
    capsys.readouterr()
    per_dim = write_safetensors(Model(), tmp_path / "per-dim", "gemma4", extra={name: np.ones(HIDDEN, dtype=np.float32)})
    rc, rep = scan(monkeypatch, per_dim, tmp_path)
    assert rc == 1 and rep is None and name in capsys.readouterr().err


def test_safetensors_feed_forward_tensors_the_scanner_did_not_read_stop_the_scan(monkeypatch, tmp_path, capsys):
    extra = {f"model.language_model.layers.{LAST}.adapter.down_proj.weight": np.ones((HIDDEN, 8), dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_safetensors(Model(), tmp_path / "g4a", "gemma4", extra=extra), tmp_path)
    err = capsys.readouterr().err
    assert rc == 1 and rep is None
    assert "adapter.down_proj.weight" in err and "not accounted for" in err


def test_safetensors_output_norm_the_scanner_does_not_know_stops_the_scan(monkeypatch, tmp_path, capsys):
    extra = {f"model.language_model.layers.{LAST}.post_feedforward_layernorm_9.weight": np.ones(HIDDEN, dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_safetensors(Model(), tmp_path / "g4x", "gemma4", extra=extra), tmp_path)
    err = capsys.readouterr().err
    assert rc == 1 and rep is None and "post_feedforward_layernorm_9.weight" in err and "not accounted for" in err


def test_tensors_outside_the_swept_blocks_do_not_stop_the_scan(monkeypatch, tmp_path):
    extra = {"blk.0.post_ffw_norm_9.weight": np.ones(HIDDEN, dtype=np.float32)}
    rc, rep = scan(monkeypatch, write_gguf(Model(), tmp_path / "m" / "early.gguf", extra=extra), tmp_path)
    assert rc == 0 and rep["coverage"]["decoder_blocks_swept"] == 4


def test_safetensors_mlx_quantised_weights_are_named_as_unreadable(monkeypatch, tmp_path, capsys):
    """MLX stores packed integers in `.weight` beside `.scales` and `.biases`; read as floats they are meaningless."""
    out_dir = tmp_path / "mlx4"
    out_dir.mkdir()
    t = {"lm_head.weight": torch.zeros((VOCAB, HIDDEN // 8), dtype=torch.int32), "model.norm.weight": torch.ones(HIDDEN)}
    for i in range(LAYERS):
        for name, rows, cols in (("gate_proj", INTER, HIDDEN), ("up_proj", INTER, HIDDEN), ("down_proj", HIDDEN, INTER)):
            base = f"model.layers.{i}.mlp.{name}"
            t[f"{base}.weight"] = torch.zeros((rows, cols // 8), dtype=torch.int32)
            t[f"{base}.scales"] = torch.ones((rows, max(1, cols // 64)), dtype=torch.float16)
            t[f"{base}.biases"] = torch.zeros((rows, max(1, cols // 64)), dtype=torch.float16)
    save_file(t, str(out_dir / "model.safetensors"), metadata={"format": "mlx"})
    (out_dir / "config.json").write_text(json.dumps({"model_type": "llama", "hidden_size": HIDDEN, "vocab_size": VOCAB, "num_hidden_layers": LAYERS,
                                                     "quantization": {"group_size": 64, "bits": 4}}), encoding="utf-8")
    rc, rep = scan(monkeypatch, out_dir, tmp_path)
    err = capsys.readouterr().err
    assert rc == 1 and rep is None and "MLX" in err and "does not read" in err
