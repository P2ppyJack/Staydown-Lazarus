"""Tests for tools/scan_models.py: one result per model found under a folder of existing models."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_presence_verdict as pv  # noqa: E402  (dense safetensors fixtures with chosen neurons)
import test_write_path as wp  # noqa: E402        (GGUF fixtures)

TOOL = Path(os.environ.get("LAZARUS_SCAN_MODELS_PATH", str(HERE.parent / "tools" / "scan_models.py")))
_spec = importlib.util.spec_from_file_location("scan_models_under_test", TOOL)
tool = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = tool
_spec.loader.exec_module(tool)

EDIT = [(pv.LAST, 7, 0.999, 31, 0.8)]
CLOSE = [(pv.LAST, 7, 0.955, 31, 0.8)]


def sweep(capsys, *argv: str):
    rc = tool.main(["--device", "cpu", *argv])
    return rc, capsys.readouterr().out


@pytest.fixture()
def library(tmp_path):
    """A folder laid out like a local model store: several publishers, both file formats, things that are not models."""
    root = tmp_path / "models"
    pv.build(root / "acme" / "clean-model")
    pv.build(root / "acme" / "edited-model", neurons=EDIT)
    pv.build(root / "other" / "close-model", neurons=CLOSE)
    wp.write_gguf(wp.Model(), root / "other" / "quantised" / "model-Q8.gguf")
    wp.write_gguf(wp.Model(), root / "other" / "quantised" / "mmproj-model-f16.gguf")      # an image projector: not a language model
    broken = root / "acme" / "broken-model"
    broken.mkdir(parents=True)
    (broken / "config.json").write_text("{}", encoding="utf-8")
    (broken / "model.safetensors").write_bytes(b"not a tensor file")
    (root / "notes").mkdir()
    (root / "notes" / "readme.txt").write_text("nothing to scan", encoding="utf-8")
    return root


def rows(out: str) -> dict:
    """{model name: result} from the printed table."""
    table = {}
    for line in out.splitlines():
        for word in ("PASS", "CAUTION", "FAIL", "NOT CHECKED"):
            if line.startswith(word + "  "):
                table[line[len("NOT CHECKED") + 2:].split("  ")[0].strip()] = word
    return table


def test_every_model_under_a_folder_gets_one_result_and_the_worst_one_decides_the_exit_code(library, capsys, tmp_path):
    out_json = tmp_path / "sweep.json"
    rc, out = sweep(capsys, "--json-out", str(out_json), str(library))
    assert rows(out) == {
        "acme/broken-model": "NOT CHECKED",
        "acme/clean-model": "PASS",
        "acme/edited-model": "FAIL",
        "other/close-model": "CAUTION",
        "other/quantised/model-Q8.gguf": "PASS",
    }
    assert rc == 2
    assert "5 models: 2 PASS, 1 CAUTION, 1 FAIL, 1 NOT CHECKED" in out
    assert "Do not use this file." in out and "This file should be used with caution." in out and "Treat it as unchecked" in out
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert [m["result"] for m in saved["models"]] == ["NOT CHECKED", "PASS", "FAIL", "CAUTION", "PASS"]
    edited = saved["models"][2]
    assert edited["model"] == "acme/edited-model" and edited["closest_match"]["neuron_idx"] == 7 and Path(edited["report"]).is_file()
    assert saved["models"][0]["reason"]                                       # why it could not be checked
    assert saved["summary"] == {"PASS": 2, "CAUTION": 1, "FAIL": 1, "NOT CHECKED": 1}


def test_exit_code_follows_the_worst_result(capsys, tmp_path):
    root = tmp_path / "m"
    pv.build(root / "clean")
    assert sweep(capsys, str(root))[0] == 0
    pv.build(root / "close", neurons=CLOSE)
    assert sweep(capsys, str(root))[0] == 3
    (root / "odd").mkdir()
    (root / "odd" / "config.json").write_text("{}", encoding="utf-8")
    (root / "odd" / "model.safetensors").write_bytes(b"x")
    assert sweep(capsys, str(root))[0] == 3                                   # caution outranks not-checked
    pv.build(root / "edited", neurons=EDIT)
    assert sweep(capsys, str(root))[0] == 2


def test_a_single_model_folder_or_file_can_be_given_directly(capsys, tmp_path):
    model = pv.build(tmp_path / "solo", neurons=EDIT)
    rc, out = sweep(capsys, str(model))
    assert rc == 2 and rows(out) == {"solo": "FAIL"}
    gguf = wp.write_gguf(wp.Model(), tmp_path / "g" / "one.gguf")
    rc, out = sweep(capsys, str(gguf))
    assert rc == 0 and rows(out) == {"one.gguf": "PASS"}


def test_a_folder_without_models_is_an_error_not_a_pass(capsys, tmp_path):
    (tmp_path / "empty").mkdir()
    rc, out = sweep(capsys, str(tmp_path / "empty"))
    assert rc == 1 and "No models found" in out


def test_a_split_model_is_read_from_all_its_parts_and_from_nothing_else(capsys, tmp_path):
    folder, out_json = tmp_path / "store" / "mixed", tmp_path / "sweep.json"
    early = lambda name: not name.startswith(("blk.3.", "blk.4."))           # noqa: E731
    split = wp.Model()
    split.plant(wp.LAST, 3, 20, through=("post", "final"))                   # the edit sits in the second part
    wp.write_gguf(split, folder / "big-Q8_0-00001-of-00002.gguf", keep=early)
    wp.write_gguf(split, folder / "big-Q8_0-00002-of-00002.gguf", keep=lambda name: not early(name), metadata=False)
    wp.write_gguf(wp.Model(), folder / "clean-Q4.gguf")                      # other models in the same folder
    other = wp.Model()
    other.plant(wp.LAST, 9, 40, through=("post", "final"))
    wp.write_gguf(other, folder / "other-Q4.gguf")
    rc, out = sweep(capsys, "--json-out", str(out_json), str(tmp_path / "store"))
    assert rows(out) == {"mixed/big-Q8_0-00001-of-00002.gguf": "FAIL", "mixed/clean-Q4.gguf": "PASS", "mixed/other-Q4.gguf": "FAIL"}
    assert rc == 2
    by_name = {m["model"]: m for m in json.loads(out_json.read_text(encoding="utf-8"))["models"]}
    assert by_name["mixed/big-Q8_0-00001-of-00002.gguf"]["closest_match"]["neuron_idx"] == 3
    assert by_name["mixed/big-Q8_0-00001-of-00002.gguf"]["coverage"]["decoder_blocks_total"] == wp.LAYERS
    assert by_name["mixed/other-Q4.gguf"]["closest_match"]["neuron_idx"] == 9


def test_split_files_of_one_model_are_scanned_together_and_projectors_are_left_out(tmp_path):
    d = tmp_path / "store" / "big"
    d.mkdir(parents=True)
    for name in ("big-Q8_0-00001-of-00003.gguf", "big-Q8_0-00002-of-00003.gguf", "big-Q8_0-00003-of-00003.gguf",
                 "big-Q4_K_M.gguf", "mmproj-big-f16.gguf", "big.mmproj-Q8_0.gguf"):
        (d / name).write_bytes(b"")
    found = tool.find_models(tmp_path / "store")
    assert [(m.name, [p.name for p in m.files]) for m in found] == [
        ("big/big-Q4_K_M.gguf", ["big-Q4_K_M.gguf"]),
        ("big/big-Q8_0-00001-of-00003.gguf", ["big-Q8_0-00001-of-00003.gguf", "big-Q8_0-00002-of-00003.gguf", "big-Q8_0-00003-of-00003.gguf"]),
    ]


def test_a_hub_cache_snapshot_is_one_model_named_after_its_repository(tmp_path):
    snap = tmp_path / "hub" / "models--acme--tiny" / "snapshots" / "0123abcd"
    pv.build(snap)
    (tmp_path / "hub" / "models--acme--tiny" / "blobs").mkdir()
    gsnap = tmp_path / "hub" / "models--acme--tiny-GGUF" / "snapshots" / "89abcdef"
    gsnap.mkdir(parents=True)
    for name in ("tiny-Q4_K_M.gguf", "tiny-Q8_0.gguf", "mmproj-F16.gguf"):
        (gsnap / name).write_bytes(b"")
    found = tool.find_models(tmp_path / "hub")
    assert [m.name for m in found] == ["acme/tiny", "acme/tiny-GGUF/tiny-Q4_K_M.gguf", "acme/tiny-GGUF/tiny-Q8_0.gguf"]
    assert found[0].path == snap


def test_a_checkpoint_kept_inside_another_checkpoint_folder_is_checked_too(capsys, tmp_path):
    run = tmp_path / "store" / "training-run"
    pv.build(run)
    pv.build(run / "checkpoint-500", neurons=EDIT)
    rc, out = sweep(capsys, str(tmp_path / "store"))
    assert rows(out) == {"training-run": "PASS", "training-run/checkpoint-500": "FAIL"} and rc == 2


def test_hub_cache_bookkeeping_is_skipped_and_two_snapshots_of_one_repository_are_told_apart(tmp_path):
    repo = tmp_path / "hub" / "models--acme--tiny"
    pv.build(repo / "snapshots" / "0123abcd4567")
    pv.build(repo / "snapshots" / "89abcdef0123")
    placeholder = repo / ".no_exist" / "0123abcd4567"                        # the cache's record of files a repository lacks
    placeholder.mkdir(parents=True)
    (placeholder / "model.safetensors").write_bytes(b"")
    (placeholder / "config.json").write_bytes(b"")
    found = tool.find_models(tmp_path / "hub")
    assert [m.name for m in found] == ["acme/tiny @0123abcd", "acme/tiny @89abcdef"]


def test_weights_in_a_format_the_scan_does_not_read_are_listed_as_not_checked(capsys, tmp_path):
    root = tmp_path / "store"
    pv.build(root / "good")
    for folder, name in (("old-style", "pytorch_model.bin"), ("mlx-npz", "weights.npz"), ("torch", "model.pt")):
        (root / folder).mkdir(parents=True)
        with open(root / folder / name, "wb") as f:
            f.truncate(tool.OTHER_FORMAT_MIN_BYTES)
    (root / "good" / "training_args.bin").write_bytes(b"small file beside a readable model")
    (root / "tiny").mkdir()
    (root / "tiny" / "vocab.bin").write_bytes(b"too small to be weights")
    rc, out = sweep(capsys, str(root))
    assert rows(out) == {"good": "PASS", "mlx-npz": "NOT CHECKED", "old-style": "NOT CHECKED", "torch": "NOT CHECKED"}
    assert rc == 1 and "pytorch_model.bin" in out and "a format this scan does not read" in out


def test_image_projectors_are_counted_not_scanned(library, capsys):
    rc, out = sweep(capsys, str(library))
    assert "1 image projector file left out" in out
