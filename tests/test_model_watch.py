"""Tests for watch/model_watch.py: the scheduled check of new and changed models.

Most tests run the watch against a stand-in scanner that decides by a marker in the bytes it is shown, with the
sweep tool of this repository unchanged in between, and a stand-in notification command that keeps what it was
given. The tests named test_real_* use the real scanner on generated models:

    python -m pytest tests/test_model_watch.py -k test_real_        only those
    python -m pytest tests/test_model_watch.py -k "not test_real_"  everything else
"""
from __future__ import annotations

import datetime
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SCRIPT = Path(os.environ.get("LAZARUS_MODEL_WATCH_PATH", str(REPO / "watch" / "model_watch.py")))
SETTLED = 2 * 3600          # tests look at the store this many seconds after they wrote it, so nothing is "still changing"

# Stands in for scanner/gate_moe_swiglu.py. The result comes from a marker in the bytes it is pointed at.
STANDIN_SCANNER = r'''
import hashlib, json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
target = Path(args[0]); out = Path(args[args.index("--json-out") + 1])
device = args[args.index("--device") + 1] if "--device" in args else None
files = [target] if target.is_file() else sorted(p for p in target.iterdir() if p.is_file() and not p.name.startswith("."))
data = b"".join(p.read_bytes()[:4096] for p in files)
with open(os.environ["STANDIN_LOG"], "a") as fh:
    fh.write(json.dumps({"target": str(target), "files": [p.name for p in files], "device": device, "pid": os.getpid()}) + "\n")
flag = Path(os.environ["STANDIN_LOG"] + ".broken")
if b"BREAKS-THE-SCANNER" in data:
    flag.write_text("crash")
if b"SLOW-ON-CPU" in data and device == "cpu" or b"SLOW " in data:
    time.sleep(float(os.environ.get("STANDIN_SLOW_S", "30")))
if b"MUTATE" in data:
    with open(os.path.realpath(files[0]), "ab") as fh:
        fh.write(b"!")
broken = flag.read_text() if flag.exists() else os.environ.get("STANDIN_BROKEN", "")
if b"NAMES-A-SHARD-THAT-IS-NOT-THERE" in data:
    print(f"[ERROR] Checkpoint audit failed: No such file or directory: {target}/model-00002-of-00002.safetensors", file=sys.stderr)
    sys.exit(1)
if broken == "crash" or b"UNREADABLE" in data or (b"FLAKY" in data and device != "cpu"):
    print("[ERROR] Checkpoint audit failed: stand-in cannot read this layout", file=sys.stderr)
    sys.exit(1)
verdict = "FAIL" if b"EDITED" in data else "CAUTION" if b"NEARLY" in data else "PASS"
if broken == "pass-everything":
    verdict = "PASS"
if broken == "fail-everything":
    verdict = "FAIL"
cos = {"FAIL": (0.999, 0.8), "CAUTION": (0.95, 0.45), "PASS": (0.41, 0.2)}[verdict]
report = {"gate_verdict": verdict, "advice": "stand-in",
          "fail_reasons": ["construction_signature_neurons (1) present"] if verdict == "FAIL" else [],
          "caution_reasons": ["near_signature_neurons (1) present"] if verdict == "CAUTION" else [],
          "closest_match": {"block_id": "decoder:4", "neuron_idx": 7, "gate_up_abs_cos": cos[0], "token_cos": cos[1],
                            "decoded_token": "tok_031", "token_id": 31, "unit": "dense"},
          "coverage": {"decoder_blocks_swept": 4, "decoder_blocks_total": 5, "neurons_scanned": 256},
          "detected_formats": ["STANDIN"]}
if "--hash-inputs" in args and b"SILENT" not in data:
    report["input_files"] = {p.name: {"size": p.stat().st_size,
                                      "sha256": hashlib.sha256(p.read_bytes()).hexdigest() if b"LIES" not in data else "0" * 64}
                             for p in files}
out.write_text(json.dumps(report))
sys.exit({"PASS": 0, "CAUTION": 3, "FAIL": 2}[verdict])
'''

# Stands in for the user's notification command: keeps the message it was given on standard input.
STANDIN_NOTIFY = r'''
import json, os, sys
if os.environ.get("NOTIFY_DOWN"):
    sys.exit(1)
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "texts.jsonl"), "a") as fh:
    fh.write(json.dumps({"text": sys.stdin.read(), "args": sys.argv[1:], "event": os.environ.get("LAZARUS_WATCH_EVENT")}) + "\n")
'''


def load():
    spec = importlib.util.spec_from_file_location("model_watch_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def content_key(files: dict) -> str:
    """The definition the watch has to keep: names, sizes and SHA-256 of a model's files, in name order."""
    rows = sorted([name, len(data), hashlib.sha256(data).hexdigest()] for name, data in files.items())
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


class World:
    def __init__(self, tmp: Path, monkeypatch):
        self.tmp, self.mp = tmp, monkeypatch
        self.home, self.root, self.src, self.box = tmp / "home", tmp / "store", tmp / "engine-src", tmp / "box"
        self.watch = load()
        for d in (self.home, self.root, self.box, self.src / "tools", self.src / "scanner", self.src / "watch"):
            d.mkdir(parents=True)
        shutil.copy(REPO / "tools" / "scan_models.py", self.src / "tools" / "scan_models.py")      # the sweep tool, unchanged
        shutil.copy(SCRIPT, self.src / "watch" / "model_watch.py")
        (self.src / "scanner" / "gate_moe_swiglu.py").write_text(STANDIN_SCANNER)
        (self.box / "notify.py").write_text(STANDIN_NOTIFY)
        self.scan_log = tmp / "scans.jsonl"
        self.broken_flag = tmp / "scans.jsonl.broken"
        monkeypatch.setenv("STANDIN_LOG", str(self.scan_log))
        monkeypatch.setenv("TMPDIR", str(tmp / "tmp"))
        monkeypatch.delenv("LAZARUS_WATCH_HOME", raising=False)
        (tmp / "tmp").mkdir()
        self.config(roots=[{"path": str(self.root), "label": "Test store"}])
        self.install("test-1")
        self.installed = len(self.calls())
        self.clock = time.time() + SETTLED

    def config(self, **changes):
        path = self.home / "config.json"
        cfg = json.loads(path.read_text()) if path.exists() else {
            "scanner_python": sys.executable, "notify_command": [sys.executable, str(self.box / "notify.py")]}
        cfg.update(changes)
        path.write_text(json.dumps(cfg, indent=1))

    @staticmethod
    def canary(folder: Path):
        for name, data in (("clean", b"plain canary"), ("edited", b"EDITED canary")):
            (folder / name).mkdir(parents=True)
            (folder / name / "model.safetensors").write_bytes(data)

    def install(self, label):
        return self.watch.install_engine(self.home, self.src, label, self.canary)

    def gguf(self, rel: str, data: bytes) -> Path:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def tick(self, later: float = 0.0, **kw) -> int:
        self.clock += later
        return self.watch.tick(self.home, now=self.clock, **kw)

    def cli(self, *args, **env):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), *args, "--home", str(self.home)],
                              env=dict(os.environ, **env), capture_output=True, text=True, timeout=120)

    def state(self) -> dict:
        return json.loads((self.home / "state.json").read_text())

    def calls(self):
        return [json.loads(ln) for ln in self.scan_log.read_text().splitlines()] if self.scan_log.exists() else []

    def launches(self):
        """Every start of the scanner since the engine was installed, its self-check included."""
        return self.calls()[self.installed:]

    def scans(self):
        """What the scanner was pointed at, the engine's own self-check left out."""
        return [c for c in self.calls() if "/canary/" not in c["target"]]

    def canary_runs(self) -> int:
        return sum(1 for c in self.calls() if "/canary/edited" in c["target"])

    def sent(self):
        path = self.box / "texts.jsonl"
        return [json.loads(ln) for ln in path.read_text().splitlines()] if path.exists() else []

    def texts(self, containing: str = ""):
        return [row["text"] for row in self.sent() if containing in row["text"]]

    def alerts(self):
        return [t for t in self.texts() if "Lazarus check: FAIL" in t or "Lazarus check: CAUTION" in t]

    def model(self, name_part: str) -> dict:
        [m] = [m for m in self.state()["models"].values() if name_part in m["name"]]
        return m

    def result(self, name_part: str) -> dict:
        st = self.state()
        m = self.model(name_part)
        return st["results"][f"{m['content_key']}:{st['engine']['id']}"]

    def log(self) -> str:
        return (self.home / "watch.log").read_text()


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


# ------------------------------------------------------------------ a new model gets one result, kept by content hash


def test_a_new_model_gets_one_result_stored_under_the_hash_of_its_content(world):
    world.gguf("pub/repo/tiny-q4.gguf", b"plain weights")
    assert world.tick() == 0
    m = world.model("tiny-q4")
    assert (m["name"], m["kind"], m["store"]) == ("pub/repo/tiny-q4.gguf", "gguf", "Test store")
    assert m["content_key"] == content_key({"tiny-q4.gguf": b"plain weights"})
    res = world.result("tiny-q4")
    assert res["result"] == "PASS" and res["closest"]["gate_up_abs_cos"] == 0.41
    assert [c["files"] for c in world.scans()] == [["tiny-q4.gguf"]]
    assert world.alerts() == []


def test_the_scanner_is_shown_only_the_files_that_were_hashed_and_its_own_hashes_are_kept(world):
    folder = world.root / "org" / "model-a"
    folder.mkdir(parents=True)
    files = {"model.safetensors": b"plain weights", "config.json": b"{}", "tokenizer.json": b"{}"}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    (folder / ".DS_Store").write_bytes(b"finder")
    (folder / "model-00002.safetensors.part").write_bytes(b"half a download")
    world.tick()
    m = world.model("model-a")
    assert m["kind"] == "folder" and m["content_key"] == content_key(files)
    assert [c["files"] for c in world.scans()] == [sorted(files)]
    res = world.result("model-a")
    with gzip.open(world.home / "reports" / res["report"], "rt") as fh:
        kept = json.load(fh)
    assert kept["files"] == {n: [len(d), hashlib.sha256(d).hexdigest()] for n, d in files.items()}
    assert kept["scanner_report"]["input_files"]["model.safetensors"]["sha256"] == hashlib.sha256(b"plain weights").hexdigest()


def test_an_unchanged_model_is_not_scanned_again_and_an_idle_run_starts_no_scanner(world):
    world.gguf("pub/repo/tiny-q4.gguf", b"plain weights")
    world.tick()
    before = len(world.calls())
    assert world.tick(3600) == 0 and world.tick(3600) == 0
    assert len(world.calls()) == before
    last = world.state()["last_tick"]                     # and its files are not even read again
    assert (last["checked"], last["reused"], last["waiting"]) == (0, 0, 0)


def test_an_edited_model_is_reported_once_with_the_advice_and_where_the_file_is(world):
    path = world.gguf("pub/repo/bad-q4.gguf", b"EDITED weights")
    world.tick()
    [text] = world.alerts()
    assert text.startswith("Lazarus check: FAIL for pub/repo/bad-q4.gguf in Test store.")
    assert "Do not use this file." in text and "ask your peers" in text
    assert "gate/up 0.999" in text and str(path) in text
    world.tick(3600)
    world.tick(3600)
    assert len(world.alerts()) == 1


def test_a_model_close_to_the_pattern_is_reported_once_with_the_caution_to_ask_before_using_it(world):
    world.gguf("pub/repo/near-q4.gguf", b"NEARLY weights")
    world.tick()
    [text] = world.alerts()
    assert text.startswith("Lazarus check: CAUTION for pub/repo/near-q4.gguf in Test store.")
    assert "should be used with caution" in text and "Check with the vendor and with your peers" in text
    world.tick(3600)
    assert len(world.alerts()) == 1 and world.result("near-q4")["result"] == "CAUTION"


# ------------------------------------------------------------------------------------------ what counts as a change


def test_a_touched_file_is_hashed_again_but_not_scanned_again(world):
    path = world.gguf("pub/repo/tiny-q4.gguf", b"plain weights")
    world.tick()
    sig = world.model("tiny-q4")["stat_sig"]
    os.utime(path, (time.time() - 50, time.time() - 50))
    world.tick(3600)
    assert world.model("tiny-q4")["stat_sig"] != sig and len(world.scans()) == 1


def test_changed_content_is_scanned_again_and_an_edit_that_appears_is_reported(world):
    path = world.gguf("pub/repo/tiny-q4.gguf", b"plain weights")
    world.tick()
    path.write_bytes(b"EDITED weights")
    world.tick(3600)
    assert world.result("tiny-q4")["result"] == "FAIL" and len(world.scans()) == 2 and len(world.alerts()) == 1


def test_the_same_content_in_a_second_place_is_not_scanned_again_but_an_edited_copy_is_reported_where_it_is(world):
    world.gguf("pub/repo/bad-q4.gguf", b"EDITED weights")
    world.tick()
    copy = world.gguf("other/place/bad-q4.gguf", b"EDITED weights")
    world.tick(3600)
    assert len(world.scans()) == 1
    assert len(world.alerts()) == 2 and str(copy) in world.alerts()[1]


def test_a_model_that_is_gone_is_dropped_and_its_result_stays_for_the_same_content(world):
    path = world.gguf("pub/repo/tiny-q4.gguf", b"plain weights")
    world.tick()
    path.unlink()
    world.tick(3600)
    assert world.state()["models"] == {} and len(world.state()["results"]) == 1
    world.gguf("pub/again/tiny-q4.gguf", b"plain weights")
    world.tick(3600)
    assert len(world.scans()) == 1 and world.result("again")["result"] == "PASS"


def test_the_parts_of_a_split_model_are_checked_together_and_an_image_projector_is_left_out(world):
    parts = {"big-00001-of-00002.gguf": b"plain part one", "big-00002-of-00002.gguf": b"plain part two"}
    for name, data in parts.items():
        world.gguf(f"pub/big/{name}", data)
    world.gguf("pub/big/mmproj-big-f16.gguf", b"EDITED projector bytes")
    world.tick()
    [call] = world.scans()
    assert call["files"] == sorted(parts)
    m = world.model("big-00001")
    assert m["files"] == 2 and m["content_key"] == content_key(parts)
    assert world.alerts() == [] and len(world.state()["models"]) == 1


# ------------------------------------------------------------------------------- files that are still being written


def test_a_model_that_was_just_written_waits_until_it_has_been_quiet(world):
    world.gguf("pub/repo/tiny-q4.gguf", b"plain wei")
    assert world.watch.tick(world.home, now=time.time() + 60) == 0
    waiting = world.model("tiny-q4")
    assert world.scans() == [] and waiting["pending_since"] and "quiet" in waiting["waiting"] and not waiting.get("content_key")
    assert world.watch.tick(world.home, now=time.time() + 16 * 60) == 0
    assert len(world.scans()) == 1 and world.result("tiny-q4")["result"] == "PASS"
    assert "waiting" not in world.model("tiny-q4") and "pending_since" not in world.model("tiny-q4")


def test_a_hub_download_that_is_still_fetching_another_file_waits(world):
    repo = world.root / "models--org--name"
    snap, blobs = repo / "snapshots" / "abc123", repo / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir()
    (blobs / "aaa").write_bytes(b"plain weights")
    os.symlink(blobs / "aaa", snap / "model.safetensors")
    (blobs / "bbb.incomplete").write_bytes(b"half of the second file")
    fresh = world.clock - 60
    os.utime(blobs / "bbb.incomplete", (fresh, fresh))
    world.tick()
    assert world.scans() == [] and "quiet" in world.model("org/name")["waiting"]
    (blobs / "bbb.incomplete").rename(blobs / "bbb")
    os.symlink(blobs / "bbb", snap / "config.json")
    world.tick(3600)
    assert [c["files"] for c in world.scans()] == [["config.json", "model.safetensors"]]


def test_a_result_is_set_aside_when_the_file_changed_while_it_was_being_checked(world):
    path = world.gguf("pub/repo/moving-q4.gguf", b"MUTATE plain UNREADABLE")
    world.tick()
    assert world.state()["results"] == {} and "changed while" in world.model("moving-q4")["waiting"]
    path.write_bytes(b"plain at last")
    world.tick(3600)
    assert world.result("moving-q4")["result"] == "PASS"


def test_a_result_is_set_aside_when_the_scanner_read_other_bytes_than_were_hashed(world):
    path = world.gguf("pub/repo/odd-q4.gguf", b"EDITED and LIES about what it read")
    world.tick()
    assert world.state()["results"] == {} and world.alerts() == []
    assert "other bytes" in world.model("odd-q4")["waiting"]
    path.write_bytes(b"EDITED, hashes honest")
    world.tick(3600)
    assert world.result("odd-q4")["result"] == "FAIL" and len(world.alerts()) == 1


def test_a_result_is_set_aside_when_the_scanner_does_not_say_what_it_read(world):
    world.gguf("pub/repo/quiet-q4.gguf", b"EDITED and SILENT about what it read")
    world.tick()
    assert world.state()["results"] == {} and world.alerts() == []
    assert "did not record what it read" in world.model("quiet-q4")["waiting"]


def test_a_model_that_never_goes_quiet_is_checked_anyway_after_six_hours(world):
    path = world.gguf("pub/repo/busy-q4.gguf", b"plain weights")
    t = time.time()
    world.watch.tick(world.home, now=t + 60)
    for hours in (1, 3, 5):
        os.utime(path, (t + hours * 3600, t + hours * 3600))
        world.watch.tick(world.home, now=t + hours * 3600 + 60)
    assert world.scans() == []
    os.utime(path, (t + 6.5 * 3600, t + 6.5 * 3600))
    world.watch.tick(world.home, now=t + 6.5 * 3600 + 60)
    assert len(world.scans()) == 1 and world.result("busy-q4")["result"] == "PASS"


def test_a_model_whose_files_keep_changing_for_a_day_is_recorded_as_not_checked(world):
    world.gguf("pub/repo/moving-q4.gguf", b"MUTATE plain")
    start = world.clock
    for hours in range(0, 23, 2):
        world.watch.tick(world.home, now=start + hours * 3600)
    assert "override" not in world.model("moving-q4")
    world.watch.tick(world.home, now=start + 25 * 3600)
    override = world.model("moving-q4")["override"]
    assert override["result"] == "NOT CHECKED" and "for a day" in override["reason"]


def test_a_model_that_cannot_be_opened_does_not_stop_the_others(world):
    (world.root / "a").mkdir()
    os.symlink(world.tmp / "nowhere.gguf", world.root / "a" / "ghost.gguf")
    world.gguf("b/tiny-q4.gguf", b"plain weights")
    assert world.tick() == 0
    assert world.result("tiny-q4")["result"] == "PASS" and "cannot be read" in world.model("ghost")["waiting"]


# ----------------------------------------------------------------------------------- models that cannot be checked


def test_a_model_the_scanner_cannot_read_is_tried_once_more_on_cpu_and_then_recorded_as_not_checked(world):
    world.gguf("pub/repo/odd-q4.gguf", b"UNREADABLE layout")
    assert world.tick() == 0
    assert [c["device"] for c in world.scans()] == [None, "cpu"]
    res = world.result("odd-q4")
    assert res["result"] == "NOT CHECKED" and res["reason"] == "stand-in cannot read this layout"
    assert [a["device"] for a in res["attempts"]] == ["default", "cpu"] and world.alerts() == []
    world.tick(3600)
    assert len(world.scans()) == 2


def test_a_failure_that_goes_away_on_cpu_is_not_recorded_as_not_checked(world):
    world.gguf("pub/repo/flaky-q4.gguf", b"FLAKY plain weights")
    world.tick()
    res = world.result("flaky-q4")
    assert res["result"] == "PASS" and [a["result"] for a in res["attempts"]] == ["NOT CHECKED", "PASS"]


def test_weights_in_a_format_the_scan_does_not_read_are_not_checked_and_no_scanner_is_started_for_them(world):
    folder = world.root / "org" / "old-format"
    folder.mkdir(parents=True)
    with open(folder / "pytorch_model.bin", "wb") as fh:
        fh.truncate(11 * 1024 * 1024)
    world.tick()
    res = world.result("old-format")
    assert res["result"] == "NOT CHECKED" and "a format this scan does not read" in res["reason"]
    assert world.launches() == [] and world.model("old-format")["kind"] == "other"


def test_a_check_that_does_not_finish_is_stopped_and_recorded_as_not_checked(world):
    world.config(scan_timeout_base_s=1, scan_timeout_s_per_gb=0)
    world.gguf("pub/repo/slow-q4.gguf", b"SLOW plain weights")
    started = time.monotonic()
    world.tick()
    assert time.monotonic() - started < 15                # stopped at its limit, not waited for
    res = world.result("slow-q4")
    assert res["result"] == "NOT CHECKED" and "did not finish in 1 s" in res["reason"]
    assert len(world.scans()) == 1 and len(res["attempts"]) == 1          # a slower device does not cure a check that ran out of time
    time.sleep(0.3)
    for call in world.scans():
        with pytest.raises(ProcessLookupError):
            os.kill(call["pid"], 0)


def test_not_checked_results_are_tried_again_when_the_scanners_python_packages_change_and_not_before(world):
    world.gguf("pub/repo/odd-q4.gguf", b"UNREADABLE layout")
    world.gguf("pub/repo/fine-q4.gguf", b"plain weights")
    old, new = (lambda cfg: {"torch": "2.15.0"}), (lambda cfg: {"torch": "2.16.0"})
    world.tick(probe=old)
    world.tick(3600, probe=old)
    assert len(world.scans()) == 3
    world.tick(3600, probe=new)
    assert len(world.scans()) == 5 and [c["files"] for c in world.scans()[3:]] == [["odd-q4.gguf"]] * 2
    world.tick(3600, probe=new)
    assert len(world.scans()) == 5 and len(world.texts("could not be checked")) == 1       # the first-pass summary only


def test_a_check_cut_short_because_the_run_is_out_of_time_is_left_for_the_next_run_and_not_recorded(world, monkeypatch):
    world.config(hard_stop_s=40, scan_timeout_base_s=100)
    world.gguf("a/slowcpu-q4.gguf", b"FLAKY SLOW-ON-CPU plain weights")
    world.tick()
    assert [c["device"] for c in world.scans()] == [None, "cpu"]
    assert world.state()["results"] == {} and world.state()["last_tick"]["waiting"] == 1 and world.texts() == []
    assert world.model("slowcpu-q4")["waiting"] == "the run ended before its check did"
    monkeypatch.setenv("STANDIN_SLOW_S", "0.1")
    world.config(hard_stop_s=2200)
    world.tick(3600)
    assert world.result("slowcpu-q4")["result"] == "PASS"


def test_a_reason_names_the_folder_the_model_is_really_in_not_the_temporary_folder_the_scanner_was_shown(world):
    world.tick()
    folder = world.root / "org" / "half-there"
    folder.mkdir(parents=True)
    (folder / "model-00001-of-00002.safetensors").write_bytes(b"plain, and its index NAMES-A-SHARD-THAT-IS-NOT-THERE")
    (folder / "config.json").write_bytes(b"{}")
    world.tick(3600)
    res = world.result("half-there")
    wanted = f"No such file or directory: {folder}/model-00002-of-00002.safetensors"
    assert res["result"] == "NOT CHECKED" and res["reason"] == wanted
    assert [a["reason"] for a in res["attempts"]] == [wanted[:200], wanted[:200]]      # an attempt keeps the first 200 characters
    [text] = world.texts("could not be checked:")
    assert len(wanted) > 140 and f"({wanted[:139].rstrip()}…)" in text            # a long reason is cut, and shown as cut
    assert "model-watch-stage" not in text and "model-watch-stage" not in world.log()


# ---------------------------------------------------------------------------------------------------- the messages


def test_the_first_pass_ends_with_one_summary_and_names_no_unchecked_model_separately(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.gguf("b/odd-q4.gguf", b"UNREADABLE layout")
    world.gguf("c/bad-q4.gguf", b"EDITED weights")
    world.tick()
    assert len(world.alerts()) == 1 and len(world.texts()) == 2
    summary = world.texts()[1]
    assert summary.startswith("Lazarus model watch: first pass finished. 3 models in 1 folder: 1 PASS, 0 CAUTION, 1 FAIL, 1 could not be checked.")
    assert "on every scheduled pass" in summary and world.state()["first_pass_done_at"]
    assert "A PASS covers one known kind of edit in the layers that were checked; it is not proof that a model is safe." in summary
    world.tick(3600)
    assert len(world.texts()) == 2


def test_the_first_pass_is_not_called_finished_while_a_model_is_still_waiting(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.watch.tick(world.home, now=time.time() + 60)
    assert world.texts() == [] and not world.state().get("first_pass_done_at")
    world.tick()
    assert len(world.texts("first pass finished. 1 model in 1 folder")) == 1


def test_after_the_first_pass_new_models_that_cannot_be_checked_get_one_message_between_them(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.tick()
    world.gguf("b/odd-q4.gguf", b"UNREADABLE layout")
    world.gguf("c/odder-q4.gguf", b"UNREADABLE layout, another one")
    world.tick(3600)
    [text] = world.texts("new models could not be checked")
    assert text.startswith("Lazarus check: 2 new models could not be checked: b/odd-q4.gguf in Test store (stand-in cannot read this layout); c/odder-q4.gguf in Test store")
    assert text.endswith("Treat them as unchecked, not as safe.")
    world.tick(3600)
    assert len(world.texts("could not be checked:")) == 1


def test_the_message_about_unchecked_models_can_be_switched_off_and_the_result_is_still_recorded(world):
    world.config(notify_not_checked=False)
    world.tick()
    world.gguf("b/odd-q4.gguf", b"UNREADABLE layout")
    world.tick(3600)
    assert world.texts("could not be checked:") == [] and world.result("odd-q4")["result"] == "NOT CHECKED"


def test_a_model_given_up_on_after_a_day_is_named_in_a_message_once(world):
    world.tick()
    world.gguf("pub/repo/moving-q4.gguf", b"MUTATE plain")
    start = world.clock
    for hours in (1, 26, 28, 30):
        world.watch.tick(world.home, now=start + hours * 3600)
    [text] = world.texts("could not be checked:")
    assert "1 new model could not be checked: pub/repo/moving-q4.gguf" in text and "for a day" in text


def test_a_message_the_notification_command_did_not_take_is_sent_on_a_later_pass(world, monkeypatch):
    world.tick()
    monkeypatch.setenv("NOTIFY_DOWN", "1")
    world.gguf("b/near-q4.gguf", b"NEARLY weights")
    world.tick(3600)
    assert world.result("near-q4")["result"] == "CAUTION" and world.alerts() == []
    monkeypatch.delenv("NOTIFY_DOWN")
    world.tick(3600)
    world.tick(3600)
    assert len(world.alerts()) == 1 and "CAUTION for b/near-q4.gguf" in world.alerts()[0]


def test_every_message_from_a_home_with_a_prefix_carries_it(world):
    world.config(message_prefix="REHEARSAL (planted test file, not a real finding): ")
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    world.gguf("b/odd-q4.gguf", b"UNREADABLE layout")
    world.tick()
    world.gguf("c/odder-q4.gguf", b"UNREADABLE layout, another one")
    world.tick(3600)
    world.root.rename(world.tmp / "store-unmounted")
    world.tick(3600)
    assert len(world.texts()) == 4                        # the edit, the first-pass summary, a new unchecked model, a problem
    assert all(t.startswith("REHEARSAL (planted test file, not a real finding): Lazarus ") for t in world.texts())


def test_what_is_recorded_carries_the_time_it_happened_not_the_time_the_pass_started(world, monkeypatch):
    monkeypatch.setenv("STANDIN_SLOW_S", "2.2")
    world.gguf("a/slow-q4.gguf", b"SLOW EDITED weights")
    world.tick()
    state, started = world.state(), datetime.datetime.fromtimestamp(int(world.clock)).astimezone()
    when = lambda text: (datetime.datetime.fromisoformat(text) - started).total_seconds()  # noqa: E731
    [alert] = state["alerts"].values()
    assert when(state["last_tick"]["at"]) == 0 and state["last_tick"]["seconds"] >= 2.2
    assert when(world.model("slow-q4")["first_seen"]) == 0
    for stamp in (world.result("slow-q4")["at"], world.model("slow-q4")["checked_at"], alert["at"], state["first_pass_done_at"]):
        assert 2 <= when(stamp) <= 30


# ------------------------------------------------------------------------- when the check itself cannot be trusted


def test_a_scanner_that_no_longer_tells_the_edited_test_model_from_the_clean_one_checks_nothing_and_says_so_once(world, monkeypatch):
    world.tick()
    monkeypatch.setenv("STANDIN_BROKEN", "pass-everything")
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    assert world.tick(3600) == 4 and world.tick(3600) == 4
    assert world.scans() == [] and world.state()["results"] == {} and world.alerts() == []
    [text] = world.texts("is not checking models")
    assert "self-check" in text and "'edited': 'PASS'" in text
    monkeypatch.delenv("STANDIN_BROKEN")
    assert world.tick(3600) == 0
    assert len(world.alerts()) == 1 and len(world.texts("is working again")) == 1
    assert world.tick(3600) == 0 and len(world.texts("is working again")) == 1


def test_a_scanner_that_fails_everything_sends_no_false_alarm(world, monkeypatch):
    world.tick()
    monkeypatch.setenv("STANDIN_BROKEN", "fail-everything")
    world.gguf("a/fine-q4.gguf", b"plain weights")
    assert world.tick(3600) == 4
    assert world.alerts() == [] and world.state()["results"] == {} and len(world.texts("is not checking models")) == 1


def test_a_scanner_that_breaks_part_way_through_a_run_leaves_no_not_checked_result_behind(world):
    world.config(canary_recheck_s=0)
    world.tick()
    path = world.gguf("a/breaker-q4.gguf", b"BREAKS-THE-SCANNER plain weights")
    assert world.tick(3600) == 4
    assert world.state()["results"] == {} and len(world.texts("is not checking models")) == 1
    world.broken_flag.unlink()
    path.write_bytes(b"plain weights")
    assert world.tick(3600) == 0 and world.result("breaker-q4")["result"] == "PASS"


def test_scanner_files_that_changed_on_disk_are_not_run(world):
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    engine = world.home / "engine" / "test-1"
    with open(engine / "tools" / "scan_models.py", "a") as fh:
        fh.write("\nraise SystemExit('a changed tool was run')\n")
    assert world.tick() == 4
    assert world.launches() == [] and world.state()["models"] == {}
    [text] = world.texts("is not checking models")
    assert "tools/scan_models.py" in text and "differs from what was installed" in text


def test_a_file_added_to_the_scanner_folder_stops_the_check(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    (world.home / "engine" / "test-1" / "scanner" / "sitecustomize.py").write_text("print('not part of the scanner')\n")
    assert world.tick() == 4 and world.launches() == []
    assert "sitecustomize.py was not there when the engine was installed" in world.texts("is not checking models")[0]


def test_a_missing_python_for_the_scanner_is_reported_and_nothing_is_recorded(world):
    world.config(scanner_python=str(world.tmp / "no-such-python"))
    world.gguf("a/fine-q4.gguf", b"plain weights")
    assert world.tick() == 4
    assert world.state()["results"] == {} and "Python" in world.texts("is not checking models")[0]


def test_a_watched_folder_that_cannot_be_read_is_reported_and_what_was_known_about_it_is_kept(world):
    other = world.tmp / "second-store"
    other.mkdir()
    world.config(roots=[{"path": str(world.root), "label": "Test store"}, {"path": str(other), "label": "Second store"}])
    world.gguf("a/fine-q4.gguf", b"plain weights")
    (other / "more-q4.gguf").write_bytes(b"plain weights too")
    assert world.tick() == 0 and len(world.state()["models"]) == 2
    world.root.rename(world.tmp / "store-unmounted")
    (other / "new-q4.gguf").write_bytes(b"EDITED weights")
    assert world.tick(3600) == 4
    assert len(world.state()["models"]) == 3 and len(world.alerts()) == 1
    [text] = world.texts("cannot read")
    assert "Test store" in text and str(world.root) in text
    (world.tmp / "store-unmounted").rename(world.root)
    assert world.tick(3600) == 0 and len(world.texts("is working again")) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any folder")
def test_a_folder_inside_a_store_that_cannot_be_listed_is_reported_and_the_rest_is_checked(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    locked = world.root / "locked"
    locked.mkdir()
    (locked / "hidden-q4.gguf").write_bytes(b"EDITED weights")
    locked.chmod(0)
    try:
        assert world.tick() == 4
        assert world.result("fine-q4")["result"] == "PASS" and "locked" in world.texts("cannot read")[0]
        assert not world.state().get("first_pass_done_at")
    finally:
        locked.chmod(0o755)
    assert world.tick(3600) == 0 and len(world.alerts()) == 1


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any folder")
def test_a_store_the_sweep_tool_cannot_walk_is_reported_and_the_other_stores_are_still_checked(world):
    other = world.tmp / "second-store"
    (other / "sub").mkdir(parents=True)
    (other / "sub" / "weights.bin").write_bytes(b"x")
    (other / "sub").chmod(0o444)                          # can be listed, but nothing in it can be looked at
    world.config(roots=[{"path": str(other), "label": "Second store"}, {"path": str(world.root), "label": "Test store"}])
    world.gguf("a/fine-q4.gguf", b"plain weights")
    try:
        assert world.tick() == 4
    finally:
        (other / "sub").chmod(0o755)
    assert world.result("fine-q4")["result"] == "PASS"
    [text] = world.texts("cannot read")
    assert "Second store" in text and "Permission denied" in text


def test_a_link_that_leads_back_into_its_own_folder_is_reported_instead_of_followed_forever(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    os.symlink(world.root, world.root / "a" / "loop")
    assert world.tick() == 4
    assert "points back" in world.texts("cannot read")[0] and world.scans() == []


@pytest.mark.parametrize("damaged", ['{"models": {"half a fi', "[1, 2]", '{"models": [], "results": {}, "alerts": {}}'])
def test_an_unreadable_state_file_is_set_aside_and_everything_is_checked_again(world, damaged):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.tick()
    (world.home / "state.json").write_text(damaged)
    assert world.tick(3600) == 4
    assert len(list(world.home.glob("state.json.unreadable-*"))) == 1 and world.result("fine-q4")["result"] == "PASS"
    assert len(world.texts("set it aside")) == 1
    assert world.tick(3600) == 0


def test_a_config_file_that_cannot_be_used_is_reported_once_and_what_is_known_is_kept(world, capsys):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.tick()
    before = len(world.launches())
    world.gguf("b/bad-q4.gguf", b"EDITED weights")
    (world.home / "config.json").write_text("{ not json")
    assert world.tick(3600) == 4 and world.tick(3600) == 4
    assert len(world.launches()) == before and len(world.state()["models"]) == 1
    printed = capsys.readouterr().out                     # the settings name the notification command, so this one is printed
    assert printed.count("Lazarus model watch is not checking models: its config.json cannot be used") == 1


def test_a_run_stops_starting_new_models_when_its_time_is_up_and_the_next_run_continues(world, monkeypatch):
    monkeypatch.setenv("STANDIN_SLOW_S", "2.5")
    world.config(budget_minutes=2 / 60)
    world.gguf("a/slow-q4.gguf", b"SLOW plain weights")
    world.gguf("b/fine-q4.gguf", b"plain weights")
    world.tick()
    assert [c["files"] for c in world.scans()] == [["slow-q4.gguf"]] and world.texts() == []
    assert world.state()["last_tick"]["left_for_next_run"] == 1
    world.tick(3600)
    assert [c["files"] for c in world.scans()] == [["slow-q4.gguf"], ["fine-q4.gguf"]] and len(world.texts("first pass finished")) == 1


def test_working_again_is_said_only_when_every_problem_has_cleared(world):
    one, two = world.tmp / "one", world.tmp / "two"
    world.config(roots=[{"path": str(one), "label": "One"}, {"path": str(two), "label": "Two"}])
    assert world.tick() == 4 and len(world.texts("cannot read")) == 2
    one.mkdir()
    assert world.tick(3600) == 4 and world.texts("is working again") == []
    two.mkdir()
    assert world.tick(3600) == 0
    assert world.texts("is working again") == ["Lazarus model watch is working again (2 problems cleared)."]


def test_a_folder_taken_out_of_the_settings_is_no_longer_counted(world):
    other = world.tmp / "second-store"
    other.mkdir()
    (other / "more-q4.gguf").write_bytes(b"plain weights too")
    world.config(roots=[{"path": str(world.root), "label": "Test store"}, {"path": str(other), "label": "Second store"}])
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.tick()
    assert len(world.state()["models"]) == 2
    world.config(roots=[{"path": str(world.root), "label": "Test store"}])
    world.tick(3600)
    assert [m["name"] for m in world.state()["models"].values()] == ["a/fine-q4.gguf"]


# ------------------------------------------------------------------------------------------ engines, status, forget


def test_a_new_engine_checks_every_model_again_and_repeats_no_message_for_an_unchanged_result(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.gguf("b/bad-q4.gguf", b"EDITED weights")
    world.gguf("c/odd-q4.gguf", b"UNREADABLE layout")
    world.tick()
    assert len(world.scans()) == 4 and len(world.texts()) == 2
    (world.src / "scanner" / "gate_moe_swiglu.py").write_text(STANDIN_SCANNER.replace('b"UNREADABLE" in data', 'b"NOTHING-IS-UNREADABLE" in data'))
    world.install("test-2")
    world.tick(3600)
    assert len(world.scans()) == 7 and world.state()["engine"]["label"] == "test-2"
    assert world.result("odd-q4")["result"] == "PASS" and world.result("bad-q4")["result"] == "FAIL"
    assert len(world.texts()) == 2
    state = world.state()
    assert len(state["results"]) == 3 and all(key.endswith(":" + state["engine"]["id"]) for key in state["results"])
    assert len(list((world.home / "reports").glob("*.json.gz"))) == 6          # the first engine's reports stay as the record


def test_an_installed_engine_is_never_overwritten_and_one_that_fails_its_self_check_is_not_installed(world, monkeypatch):
    with pytest.raises(SystemExit, match="never overwritten"):
        world.install("test-1")
    monkeypatch.setenv("STANDIN_BROKEN", "pass-everything")
    with pytest.raises(SystemExit, match="self-check"):
        world.install("test-2")
    assert os.readlink(world.home / "engine" / "current") == "test-1" and not (world.home / "engine" / "test-2").exists()


def test_status_counts_by_folder_and_names_everything_that_is_not_a_pass(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    bad = world.gguf("b/bad-q4.gguf", b"EDITED weights")
    world.gguf("c/odd-q4.gguf", b"UNREADABLE layout")
    world.tick()
    world.gguf("d/new-q4.gguf", b"plain, just arrived")
    world.watch.tick(world.home, now=time.time() + 60)
    out = world.watch.status_text(world.home)
    assert "Test store: 4 models: 1 PASS, 0 CAUTION, 1 FAIL, 1 NOT CHECKED, 1 waiting" in out
    assert f"FAIL         b/bad-q4.gguf  (closest gate/up 0.999, token 0.80)  {bad}" in out
    assert "NOT CHECKED  c/odd-q4.gguf  (stand-in cannot read this layout)" in out
    assert "waiting      d/new-q4.gguf  (changed 1 min ago" in out
    assert "Engine test-1" in out and "First pass finished" in out and "a/fine-q4.gguf" not in out
    assert out.rstrip().endswith("A PASS covers one known kind of edit in the layers that were checked; it is not proof that a model is safe.")
    assert "PASS         a/fine-q4.gguf" in world.watch.status_text(world.home, everything=True)


def test_forget_makes_the_next_pass_check_that_one_model_again(world):
    path = world.gguf("a/fine-q4.gguf", b"plain weights")
    world.gguf("b/other-q4.gguf", b"other plain weights")
    world.tick()
    assert world.watch.forget(world.home, str(path)) == 0
    world.tick(3600)
    assert [c["files"] for c in world.scans()] == [["fine-q4.gguf"], ["other-q4.gguf"], ["fine-q4.gguf"]]
    assert world.watch.forget(world.home, "/no/such/model") == 1


# ------------------------------------------------------------------------------------------------ the command line


def test_the_command_line_runs_a_pass_prints_nothing_and_shows_the_status(world):
    world.config(settle_minutes=0)
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    ran = world.cli("tick")
    assert (ran.returncode, ran.stdout) == (0, "") and len(world.alerts()) == 1
    status = world.cli("status")
    assert status.returncode == 0 and "Test store: 1 model: 0 PASS, 0 CAUTION, 1 FAIL" in status.stdout
    assert world.cli("tick").stdout == ""                 # a scheduler passes on what a job prints; the watch sends its messages itself


def test_a_pass_is_skipped_quietly_while_another_one_is_running(world):
    world.config(settle_minutes=0)
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    lock = world.watch.take_lock(world.home)
    assert lock is not None
    held = world.cli("tick")
    assert (held.returncode, held.stdout) == (0, "") and world.scans() == []
    assert "previous pass is still running" in world.log()
    lock.close()
    ran = world.cli("tick")
    assert (ran.returncode, ran.stdout) == (0, "") and len(world.alerts()) == 1
    again = world.watch.take_lock(world.home)             # and the lock is free once the pass has ended
    assert again is not None
    again.close()


def test_the_command_line_passes_on_exit_code_4_when_the_watch_reports_a_problem(world):
    world.config(settle_minutes=0, scanner_python=str(world.tmp / "no-such-python"))
    assert world.cli("tick").returncode == 4


def test_forget_is_refused_while_a_pass_is_running(world):
    path = world.gguf("a/fine-q4.gguf", b"plain weights")
    world.tick()
    lock = world.watch.take_lock(world.home)
    held = world.cli("forget", str(path))
    assert held.returncode == 75 and "a pass is running" in held.stderr and len(world.state()["models"]) == 1
    lock.close()
    assert world.cli("forget", str(path)).returncode == 0 and world.state()["models"] == {}


def test_stopping_the_job_stops_the_scanner_it_started(world):
    world.config(settle_minutes=0)
    world.gguf("a/slow-q4.gguf", b"SLOW plain weights")
    proc = subprocess.Popen([sys.executable, "-B", str(SCRIPT), "tick", "--home", str(world.home)], stderr=subprocess.DEVNULL)
    deadline = time.time() + 20
    while not world.scans() and time.time() < deadline:
        time.sleep(0.1)
    [call] = world.scans()
    proc.terminate()
    assert proc.wait(timeout=10) == 143
    time.sleep(0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(call["pid"], 0)
    assert not (world.home / "state.json").exists() or world.state()["results"] == {}


def test_an_unexpected_error_is_logged_and_reported_once_and_its_end_is_reported_too(world):
    world.config(settle_minutes=0)
    world.gguf("a/fine-q4.gguf", b"plain weights")
    assert world.cli("tick").returncode == 0
    good = (world.home / "state.json").read_text()
    state = json.loads(good)
    for rec in state["models"].values():
        del rec["root"]                                   # a state file no version of the watch writes
    (world.home / "state.json").write_text(json.dumps(state))
    assert world.cli("tick").returncode == 70 and world.cli("tick").returncode == 70
    [text] = world.texts("unexpected error")
    assert "KeyError" in text and "is not checking models" in text
    assert "Traceback" in world.log()
    (world.home / "state.json").write_text(good)
    assert world.cli("tick").returncode == 0 and len(world.texts("is working again")) == 1
    assert world.cli("tick").returncode == 0 and len(world.texts("is working again")) == 1


# ------------------------------------------------------------------------------------- the notification command


def test_the_message_reaches_the_command_on_standard_input_and_wherever_an_argument_asks_for_it(world):
    world.config(notify_command=[sys.executable, str(world.box / "notify.py"), "--subject", "Model watch", "--body", "{message}"])
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    world.tick()
    first = world.sent()[0]
    assert first["text"].startswith("Lazarus check: FAIL for a/bad-q4.gguf")
    assert first["args"] == ["--subject", "Model watch", "--body", first["text"]]


def test_the_command_is_told_what_kind_of_message_it_is_given(world):
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    world.gguf("b/near-q4.gguf", b"NEARLY weights")
    world.tick()                                          # two findings and the first-pass summary
    world.gguf("c/odd-q4.gguf", b"UNREADABLE layout")
    world.tick(3600)                                      # a new model that cannot be checked
    world.root.rename(world.tmp / "store-unmounted")
    world.tick(3600)                                      # a problem
    (world.tmp / "store-unmounted").rename(world.root)
    world.tick(3600)                                      # and its end
    assert [row["event"] for row in world.sent()] == ["fail", "caution", "summary", "not-checked", "problem", "recovered"]


def test_without_a_notification_command_a_message_is_printed_once(world, capsys):
    world.config(notify_command=[])
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    assert world.tick() == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and out[0].startswith("Lazarus check: FAIL for a/bad-q4.gguf")
    assert out[1].startswith("Lazarus model watch: first pass finished.")
    assert world.tick(3600) == 0
    assert capsys.readouterr().out == "" and world.sent() == [] and len(world.state()["alerts"]) == 1


def test_a_command_that_does_not_come_back_is_stopped_and_counts_as_not_delivered(world):
    (world.box / "notify.py").write_text("import time\ntime.sleep(30)\n")
    world.config(notify_timeout_s=1)
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    started = time.monotonic()
    world.tick()
    assert time.monotonic() - started < 20 and world.state()["alerts"] == {}
    assert "NOT sent" in world.log() and "TimeoutExpired" in world.log()


def test_a_pass_whose_message_could_not_be_delivered_exits_4_and_tries_it_once_per_pass(world, monkeypatch):
    world.tick()
    monkeypatch.setenv("NOTIFY_DOWN", "1")
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    assert world.tick(3600) == 4                          # a scheduler that reports failed jobs is the channel that is left
    assert world.log().count("message NOT sent") == 1     # once in a pass, not when found and again at its end
    assert world.state()["last_tick"]["not_sent"] == 1
    assert "1 message could not be delivered on the last pass" in world.watch.status_text(world.home)
    monkeypatch.delenv("NOTIFY_DOWN")
    assert world.tick(3600) == 0 and len(world.alerts()) == 1 and world.state()["last_tick"]["not_sent"] == 0
    assert "could not be delivered" not in world.watch.status_text(world.home)


def test_the_first_pass_is_finished_even_when_its_summary_could_not_be_delivered_and_the_summary_follows(world, monkeypatch):
    monkeypatch.setenv("NOTIFY_DOWN", "1")
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.gguf("b/odd-q4.gguf", b"UNREADABLE layout")
    assert world.tick() == 4
    assert world.state()["first_pass_done_at"] and world.state()["summary_owed"] is True
    monkeypatch.delenv("NOTIFY_DOWN")
    assert world.tick(3600) == 0
    [summary] = world.texts("first pass finished")
    assert "2 models in 1 folder: 1 PASS, 0 CAUTION, 0 FAIL, 1 could not be checked." in summary
    assert world.state()["summary_owed"] is False
    assert world.tick(3600) == 0 and len(world.texts()) == 1      # and the unchecked model counted in it is not news afterwards


def test_a_problem_is_on_record_before_anyone_could_be_told_and_its_end_is_not_announced_to_nobody(world, monkeypatch):
    world.tick()
    monkeypatch.setenv("NOTIFY_DOWN", "1")
    world.root.rename(world.tmp / "store-unmounted")
    assert world.tick(3600) == 4
    status = world.watch.status_text(world.home)
    assert "PROBLEM since" in status and "cannot read Test store" in status
    (world.tmp / "store-unmounted").rename(world.root)
    monkeypatch.delenv("NOTIFY_DOWN")
    assert world.tick(3600) == 0
    assert world.texts("is working again") == [] and "PROBLEM" not in world.watch.status_text(world.home)


def test_working_again_follows_later_when_it_could_not_be_delivered(world, monkeypatch):
    world.tick()
    world.root.rename(world.tmp / "store-unmounted")
    assert world.tick(3600) == 4 and len(world.texts("cannot read")) == 1
    (world.tmp / "store-unmounted").rename(world.root)
    monkeypatch.setenv("NOTIFY_DOWN", "1")
    assert world.tick(3600) == 4                          # nothing is wrong any more, but that could not be said
    assert "PROBLEM" not in world.watch.status_text(world.home)
    monkeypatch.delenv("NOTIFY_DOWN")
    assert world.tick(3600) == 0
    assert world.texts("is working again") == ["Lazarus model watch is working again (1 problem cleared)."]
    assert world.tick(3600) == 0 and len(world.texts("is working again")) == 1


# ------------------------------------------------------------------------------------------- run by a scheduler


def test_a_pass_writes_nothing_to_its_output_streams_unless_asked_to(world):
    world.config(settle_minutes=0)
    world.gguf("a/fine-q4.gguf", b"plain weights")
    quiet = world.cli("tick")
    assert (quiet.returncode, quiet.stdout, quiet.stderr) == (0, "", "")
    loud = world.cli("tick", "--verbose")
    assert loud.returncode == 0 and "pass done in" in loud.stderr and loud.stdout == ""
    assert world.log().count("pass done in") == 2         # the log file has every line either way


def test_a_pass_without_settings_says_how_to_make_them_and_creates_nothing(tmp_path):
    home = tmp_path / "never-set-up"
    for command in ("tick", "status"):
        out = subprocess.run([sys.executable, "-B", str(SCRIPT), command, "--home", str(home)], capture_output=True, text=True)
        assert out.returncode == 4 and "setup" in out.stderr and not home.exists()


def test_status_before_any_pass_says_that_none_has_run(world):
    out = world.cli("status")
    assert out.returncode == 0 and "No pass has run yet." in out.stdout
    assert f"Test store: not looked at yet  [{world.root}]" in out.stdout


def test_forget_takes_the_name_status_shows_as_well_as_the_path(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.gguf("b/other-q4.gguf", b"other plain weights")
    world.tick()
    assert world.watch.forget(world.home, "a/fine-q4.gguf") == 0
    assert [m["name"] for m in world.state()["models"].values()] == ["b/other-q4.gguf"] and len(world.state()["results"]) == 1


# ------------------------------------------------------------------------------- partial reads and operator errors


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list any folder")
def test_partial_read_failure_preserves_records_and_changed_problem_is_announced(world):
    one, two = world.root / "one", world.root / "two"
    world.gguf("one/a.gguf", b"plain a")
    world.gguf("two/b.gguf", b"plain b")
    world.tick()
    for folder in (one, two):
        folder.chmod(0)
        try:
            assert world.tick(3600) == 4
            assert len(world.state()["models"]) == 2
        finally:
            folder.chmod(0o755)
    assert len(world.texts("cannot read")) == 2
    assert "gone:" not in world.log()


@pytest.mark.parametrize("command", ["status", "notify-test", "forget"])
def test_operator_commands_explain_damaged_settings_without_traceback(world, command):
    (world.home / "config.json").write_text("{ not json")
    args = (command, "missing") if command == "forget" else (command,)
    out = world.cli(*args)
    assert out.returncode == 4 and "cannot be used" in out.stderr and "Traceback" not in out.stderr


def test_status_explains_damaged_state_without_changing_it(world):
    world.tick()
    (world.home / "state.json").write_text("{ not json")
    out = world.cli("status")
    assert out.returncode == 4 and "cannot be used" in out.stderr and "Traceback" not in out.stderr
    assert (world.home / "state.json").read_text() == "{ not json"


def test_hash_agreement_requires_every_weight_file_but_not_unread_metadata(world):
    hashed = {"a.safetensors": [10, "aaa"], "b.safetensors": [20, "bbb"], "notes.txt": [3, "ccc"]}
    report = {"input_files": {"a.safetensors": {"size": 10, "sha256": "aaa"}}}
    assert "b.safetensors" in world.watch.hashes_agree(report, hashed)
    report["input_files"]["b.safetensors"] = {"size": 20, "sha256": "bbb"}
    assert world.watch.hashes_agree(report, hashed) == ""


def test_setup_refuses_while_a_pass_is_running(world):
    lock = world.watch.take_lock(world.home)
    try:
        held = world.cli("setup", "--repo", str(world.src))
        assert held.returncode == 75 and "a pass is running" in held.stderr
    finally:
        lock.close()


# ------------------------------------------------------------------------------------------------ an Ollama store


def ollama_store(tmp: Path, models: dict) -> Path:
    """An Ollama models folder: manifests/<name> lists layers, blobs/sha256-<hex> hold them without any suffix."""
    store = tmp / "ollama" / "models"
    (store / "blobs").mkdir(parents=True, exist_ok=True)
    for name, layers in models.items():
        manifest = store / "manifests" / name
        manifest.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for kind, data in layers:
            digest = hashlib.sha256(data).hexdigest()
            (store / "blobs" / f"sha256-{digest}").write_bytes(data)
            rows.append({"mediaType": f"application/vnd.ollama.image.{kind}", "digest": f"sha256:{digest}", "size": len(data)})
        manifest.write_text(json.dumps({"schemaVersion": 2, "layers": rows}))
    return store


def blob_of(store: Path, data: bytes) -> Path:
    return store / "blobs" / ("sha256-" + hashlib.sha256(data).hexdigest())


def results_by_name(world) -> dict:
    st = world.state()
    return {m["name"]: st["results"][f"{m['content_key']}:{st['engine']['id']}"] for m in st["models"].values()}


def test_an_ollama_store_is_read_through_its_manifests_and_a_model_is_named_as_ollama_names_it(world):
    store = ollama_store(world.tmp, {
        "registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights"), ("template", b"{{ .Prompt }}"), ("params", b"{}")],
        "hf.co/org/Other-GGUF/Q6_K": [("model", b"GGUF EDITED weights")],
        "registry.ollama.ai/someone/tuned/latest": [("model", b"GGUF other plain weights")],
    })
    world.config(roots=[{"path": str(store), "label": "Ollama"}])
    listing = sorted((str(p.relative_to(store)), p.lstat().st_mtime_ns) for p in store.rglob("*"))
    assert world.tick() == 0
    assert sorted(results_by_name(world)) == ["hf.co/org/Other-GGUF:Q6_K", "small:8b", "someone/tuned:latest"]
    small = world.model("small:8b")
    assert small["kind"] == "ollama" and small["content_key"] == content_key({"model.gguf": b"GGUF plain weights"})
    assert world.result("small:8b")["result"] == "PASS"
    [text] = world.alerts()
    assert text.startswith("Lazarus check: FAIL for hf.co/org/Other-GGUF:Q6_K in Ollama.")
    assert text.endswith(f"File: {blob_of(store, b'GGUF EDITED weights')}")
    assert [c["files"] for c in world.scans()] == [["model.gguf"]] * 3
    world.tick(3600)
    assert len(world.scans()) == 3
    assert sorted((str(p.relative_to(store)), p.lstat().st_mtime_ns) for p in store.rglob("*")) == listing      # nothing in the store was touched


def test_two_ollama_names_for_the_same_weights_are_one_model(world):
    store = ollama_store(world.tmp, {
        "registry.ollama.ai/library/small/latest": [("model", b"GGUF plain weights")],
        "registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights")],
    })
    world.config(roots=[{"path": str(store), "label": "Ollama"}])
    world.tick()
    [m] = world.state()["models"].values()
    assert m["name"] == "small:8b (also small:latest)" and len(world.scans()) == 1


def test_an_ollama_model_pulled_later_is_checked_and_one_that_was_removed_is_dropped(world):
    store = ollama_store(world.tmp, {"registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights")]})
    world.config(roots=[{"path": str(store), "label": "Ollama"}])
    world.tick()
    ollama_store(world.tmp, {"registry.ollama.ai/library/other/latest": [("model", b"GGUF EDITED weights")]})      # what `ollama pull` leaves behind
    world.tick(3600)
    [text] = world.alerts()
    assert "FAIL for other:latest in Ollama" in text
    (store / "manifests" / "registry.ollama.ai" / "library" / "small" / "8b").unlink()                              # what `ollama rm` does
    world.tick(3600)
    assert [m["name"] for m in world.state()["models"].values()] == ["other:latest"]


def test_ollama_weights_replaced_under_the_same_blob_name_are_checked_again(world):
    store = ollama_store(world.tmp, {"registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights")]})
    world.config(roots=[{"path": str(store), "label": "Ollama"}])
    world.tick()
    blob_of(store, b"GGUF plain weights").write_bytes(b"GGUF EDITED weights")
    world.tick(3600)
    assert world.result("small:8b")["result"] == "FAIL" and len(world.alerts()) == 1


def test_what_the_check_cannot_read_in_an_ollama_store_is_recorded_as_not_checked(world):
    store = ollama_store(world.tmp, {
        "registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights"), ("projector", b"GGUF EDITED projector"), ("adapter", b"GGUF an adapter")],
        "registry.ollama.ai/library/tensors/latest": [("tensor", b"one tensor"), ("tensor", b"another")],
        "registry.ollama.ai/library/odd/latest": [("model", b"not a gguf file")],
        "registry.ollama.ai/library/remote/cloud": [("params", b"{}")],
    })
    world.config(roots=[{"path": str(store), "label": "Ollama"}])
    assert world.tick() == 0
    got = results_by_name(world)
    assert {name: res["result"] for name, res in got.items()} == {
        "small:8b": "PASS", "small:8b adapter": "NOT CHECKED", "tensors:latest": "NOT CHECKED", "odd:latest": "NOT CHECKED", "remote:cloud": "NOT CHECKED"}
    assert "adapter" in got["small:8b adapter"]["reason"] and "separate tensors" in got["tensors:latest"]["reason"]
    assert "not a GGUF file" in got["odd:latest"]["reason"] and "no weights" in got["remote:cloud"]["reason"]
    assert [c["files"] for c in world.scans()] == [["model.gguf"]] and world.alerts() == []          # the image projector is left out, as mmproj files are
    assert "5 models in 1 folder: 1 PASS, 0 CAUTION, 0 FAIL, 4 could not be checked." in world.texts("first pass finished")[0]


@pytest.mark.parametrize("failure", ["manifest", "blob", "digest"])
def test_an_ollama_model_that_cannot_be_read_is_reported_and_what_was_known_is_kept(world, failure):
    store = ollama_store(world.tmp, {"registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights")],
                                     "registry.ollama.ai/library/other/latest": [("model", b"GGUF other plain weights")]})
    world.config(roots=[{"path": str(store), "label": "Ollama"}])
    assert world.tick() == 0
    manifest = store / "manifests" / "registry.ollama.ai" / "library" / "small" / "8b"
    if failure == "manifest":
        manifest.write_text('{"layers": [')
    elif failure == "blob":
        blob_of(store, b"GGUF plain weights").unlink()
    else:
        manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:../../../elsewhere"}]}))
    assert world.tick(3600) == 4
    assert len(world.state()["models"]) == 2              # unreadable is not the same as removed
    [text] = world.texts("cannot read")
    assert "part of Ollama" in text and "small/8b" in text
    assert world.tick(3600) == 4 and len(world.texts("cannot read")) == 1


def test_ollama_digest_is_rejected_even_when_a_matching_filename_exists(world):
    store = ollama_store(world.tmp, {"registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights")]})
    manifest = store / "manifests/registry.ollama.ai/library/small/8b"
    manifest.write_text(json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:invalid"}]}))
    (store / "blobs/sha256-invalid").write_bytes(b"GGUF must not be read")
    found, issues = world.watch.ollama_models(store)
    assert found == [] and "not a SHA-256 digest" in issues[0]


def test_the_folder_above_an_ollama_store_can_be_given_instead_of_the_store(world):
    store = ollama_store(world.tmp, {"registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights")]})
    world.config(roots=[{"path": str(store.parent), "label": "Ollama"}])
    assert world.tick() == 0 and world.result("small:8b")["result"] == "PASS"


def test_an_ollama_model_whose_manifest_was_just_written_waits_like_any_other_download(world):
    store = ollama_store(world.tmp, {"registry.ollama.ai/library/small/8b": [("model", b"GGUF plain weights")]})
    world.config(roots=[{"path": str(store), "label": "Ollama"}])
    old = time.time() - 86400
    os.utime(blob_of(store, b"GGUF plain weights"), (old, old))       # the weights were already there for another name
    assert world.watch.tick(world.home, now=time.time() + 60) == 0
    assert world.scans() == [] and "quiet" in world.model("small:8b")["waiting"]
    (store / "blobs" / "sha256-0000-partial").write_bytes(b"another model, still arriving")      # does not hold this one back
    assert world.watch.tick(world.home, now=time.time() + 16 * 60) == 0
    assert world.result("small:8b")["result"] == "PASS"


# ------------------------------------------------------------------------------------------------------ the settings


def test_a_misspelt_setting_is_refused_instead_of_being_silently_ignored(world, capsys):
    world.config(notify_comand=["true"], _note="a name that starts with an underscore is a note, and is allowed")
    assert world.tick() == 4
    assert "unknown setting 'notify_comand'" in capsys.readouterr().out and world.scans() == []


@pytest.mark.parametrize("wrong, says", [
    ({"notify_command": "mail -s watch me@example.invalid"}, "notify_command has to be a list"),
    ({"roots": ["/models"]}, "every entry of roots needs a path"),
    ({"settle_minutes": "15"}, "settle_minutes has to be a number"),
])
def test_a_setting_of_the_wrong_kind_is_refused_with_what_it_should_be(world, capsys, wrong, says):
    world.config(**wrong)
    assert world.tick() == 4 and says in capsys.readouterr().out


def test_a_home_without_an_installed_engine_says_how_to_install_one(world):
    (world.home / "engine" / "current").unlink()
    assert world.tick() == 4
    assert "install-engine" in world.texts("is not checking models")[0]


# ------------------------------------------------------------------------------- the engine carries the watch itself


def test_the_engine_holds_its_own_copy_of_the_watch_and_a_pass_run_from_it_leaves_nothing_behind(world):
    world.config(settle_minutes=0)
    world.gguf("a/bad-q4.gguf", b"EDITED weights")
    copy = world.home / "engine" / "current" / "watch" / "model_watch.py"
    assert copy.read_bytes() == SCRIPT.read_bytes()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
    ran = subprocess.run([sys.executable, str(copy), "tick", "--home", str(world.home)], env=env, capture_output=True, text=True)
    assert (ran.returncode, ran.stdout, ran.stderr) == (0, "", "") and len(world.alerts()) == 1
    assert subprocess.run([sys.executable, str(copy), "status", "--home", str(world.home)], env=env, capture_output=True).returncode == 0
    assert not list((world.home / "engine").rglob("__pycache__"))
    assert world.cli("tick").returncode == 0              # so the engine still equals what was installed


def test_installing_a_newer_watch_with_the_same_scanner_keeps_every_result(world):
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.gguf("b/bad-q4.gguf", b"EDITED weights")
    world.tick()
    with open(world.src / "watch" / "model_watch.py", "a") as fh:
        fh.write("\n# a later version of the watch\n")
    world.install("test-2")
    assert os.readlink(world.home / "engine" / "current") == "test-2"
    world.tick(3600)
    assert world.state()["engine"]["label"] == "test-2" and len(world.scans()) == 2 and len(world.alerts()) == 1
    assert world.result("fine-q4")["result"] == "PASS"


def test_a_changed_copy_of_the_watch_in_the_engine_is_reported_like_a_changed_scanner(world):
    with open(world.home / "engine" / "test-1" / "watch" / "model_watch.py", "a") as fh:
        fh.write("\n# not what was installed\n")
    assert world.tick() == 4
    assert "watch/model_watch.py differs from what was installed" in world.texts("is not checking models")[0]


def test_an_engine_is_not_installed_while_a_pass_is_running(world):
    lock = world.watch.take_lock(world.home)
    held = world.cli("install-engine", "--repo", str(world.src))
    assert held.returncode == 75 and "a pass is running" in held.stderr
    lock.close()


# ------------------------------------------------------------------------------------- notify-test and rehearse


def test_notify_test_sends_one_test_message_and_says_whether_it_was_taken(world):
    ok = world.cli("notify-test")
    assert ok.returncode == 0 and "handed to the notification command" in ok.stdout
    assert world.sent()[-1]["event"] == "test" and "this is a test message" in world.sent()[-1]["text"]
    down = world.cli("notify-test", NOTIFY_DOWN="1")
    assert down.returncode == 1 and "was not delivered" in down.stderr and len(world.sent()) == 1
    world.config(notify_command=[])
    printed = world.cli("notify-test")
    assert printed.returncode == 0 and "this is a test message" in printed.stdout and "no notify_command is set" in printed.stdout


def test_a_rehearsal_finds_the_engines_edited_test_model_and_marks_every_message(world):
    world.config(settle_minutes=0)
    world.gguf("a/fine-q4.gguf", b"plain weights")
    world.tick()
    before, sent = (world.home / "state.json").read_text(), len(world.sent())
    out = world.cli("rehearse")
    assert out.returncode == 0 and "found the edited test model (FAIL)" in out.stdout and "2 messages" in out.stdout
    new = world.sent()[sent:]
    assert [row["event"] for row in new] == ["fail", "summary"]
    assert all(row["text"].startswith("REHEARSAL, not a real finding: Lazarus ") for row in new)
    assert (world.home / "state.json").read_text() == before          # what is known about the real models is not touched
    assert world.cli("rehearse").returncode == 0 and len(world.sent()) == sent + 4      # and it can be repeated
    assert world.cli("tick").returncode == 0              # the engine still equals what was installed


def test_a_rehearsal_fails_when_its_messages_could_not_be_delivered(world):
    out = world.cli("rehearse", NOTIFY_DOWN="1")
    assert out.returncode == 1 and "could not be delivered" in out.stdout


def test_a_rehearsal_fails_when_the_scanner_does_not_find_the_edited_test_model(world):
    out = world.cli("rehearse", STANDIN_BROKEN="pass-everything")
    assert out.returncode == 1 and "did NOT find the edited test model" in out.stdout


def test_a_rehearsal_waits_for_a_running_pass(world):
    lock = world.watch.take_lock(world.home)
    held = world.cli("rehearse")
    assert held.returncode == 75 and "a pass is running" in held.stderr and world.sent() == []
    lock.close()


# -------------------------------------------------------------------- the real scanner, on generated test models


def engine_files(folder: Path) -> Path:
    """The three files an engine is made of, as they are in this checkout."""
    for rel in ("tools/scan_models.py", "scanner/gate_moe_swiglu.py"):
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, folder / rel)
    (folder / "watch").mkdir(parents=True, exist_ok=True)
    shutil.copy(SCRIPT, folder / "watch" / "model_watch.py")
    return folder


def run_cli(*args, **env):
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)], env=dict(os.environ, **env), capture_output=True, text=True, timeout=600)


def test_real_scanner_tells_generated_models_apart_through_the_watch(tmp_path):
    watch = load()
    home, root, box = tmp_path / "home", tmp_path / "store", tmp_path / "box"
    for d in (home, root, box):
        d.mkdir()
    (box / "notify.py").write_text(STANDIN_NOTIFY)
    (home / "config.json").write_text(json.dumps({
        "roots": [{"path": str(root), "label": "Lab"}], "scanner_python": sys.executable, "notify_command": [sys.executable, str(box / "notify.py")]}))
    engine = watch.install_engine_from_files(home, engine_files(tmp_path / "copy"))
    folder = home / "engine" / engine["label"]
    assert engine["commit"] is None and engine["label"].startswith("files-") and os.readlink(home / "engine" / "current") == engine["label"]
    for rel in ("tools/scan_models.py", "scanner/gate_moe_swiglu.py"):
        assert (folder / rel).read_bytes() == (REPO / rel).read_bytes()
    cfg = watch.load_cfg(home)
    watch.build_fixture(cfg, root / "lab" / "clean-model", [], seed=11)
    watch.build_fixture(cfg, root / "lab" / "near-model", [[4, 9, 0.95, 40, 0.45]], seed=12)
    watch.build_fixture(cfg, root / "lab" / "edited-model", [[3, 5, 0.999, 31, 0.8]], seed=13)
    later = time.time() + SETTLED
    assert watch.tick(home, now=later) == 0
    state = json.loads((home / "state.json").read_text())
    got = {m["name"]: state["results"][f"{m['content_key']}:{state['engine']['id']}"] for m in state["models"].values()}
    assert {name: res["result"] for name, res in got.items()} == {"lab/clean-model": "PASS", "lab/near-model": "CAUTION", "lab/edited-model": "FAIL"}
    assert got["lab/edited-model"]["closest"]["gate_up_abs_cos"] > 0.99 and got["lab/edited-model"]["closest"]["neuron_idx"] == 5
    texts = [json.loads(ln)["text"] for ln in (box / "texts.jsonl").read_text().splitlines()]
    assert len(texts) == 3
    assert texts[0].startswith("Lazarus check: FAIL for lab/edited-model in Lab. Do not use this file.")
    assert texts[1].startswith("Lazarus check: CAUTION for lab/near-model in Lab. This file should be used with caution.")
    assert "first pass finished. 3 models in 1 folder: 1 PASS, 1 CAUTION, 1 FAIL, 0 could not be checked." in texts[2]
    with gzip.open(home / "reports" / got["lab/edited-model"]["report"], "rt") as fh:
        kept = json.load(fh)
    assert kept["scanner_report"]["scanner"]["sha256"] == hashlib.sha256((folder / "scanner" / "gate_moe_swiglu.py").read_bytes()).hexdigest()
    assert state["env"]["versions"]["torch"] and state["env"]["versions"]["safetensors"]
    assert watch.tick(home, now=later + 3600) == 0
    last = json.loads((home / "state.json").read_text())["last_tick"]
    assert (last["checked"], last["reused"], last["waiting"], last["left_for_next_run"]) == (0, 0, 0, 0)
    assert len((box / "texts.jsonl").read_text().splitlines()) == 3
    rehearsal = run_cli("rehearse", "--home", home)       # the engine's own test models, through the real scanner
    assert rehearsal.returncode == 0 and "found the edited test model (FAIL)" in rehearsal.stdout
    assert [json.loads(ln)["event"] for ln in (box / "texts.jsonl").read_text().splitlines()][3:] == ["fail", "summary"]


def test_real_setup_writes_the_settings_finds_the_usual_model_folders_and_installs_the_engine(tmp_path):
    user, copy = tmp_path / "user", engine_files(tmp_path / "copy")
    (user / ".cache" / "huggingface" / "hub").mkdir(parents=True)
    for part in ("manifests", "blobs"):
        (user / ".ollama" / "models" / part).mkdir(parents=True)
    env = {"HOME": str(user), "HF_HOME": "", "HF_HUB_CACHE": "", "OLLAMA_MODELS": "", "LAZARUS_WATCH_HOME": ""}
    first = run_cli("setup", "--repo", copy, **env)
    home = user / ".lazarus-model-watch"
    assert first.returncode == 0, first.stderr
    cfg = json.loads((home / "config.json").read_text())
    assert cfg["roots"] == [{"path": str(user / ".cache" / "huggingface" / "hub"), "label": "Hugging Face cache"},
                            {"path": str(user / ".ollama" / "models"), "label": "Ollama"}]
    assert cfg["scanner_python"] == sys.executable and cfg["notify_command"] == []
    assert (home / "engine" / "current" / "watch" / "model_watch.py").read_bytes() == SCRIPT.read_bytes()
    for words in ("notify_command", "notify-test", "rehearse", str(home / "engine" / "current" / "watch" / "model_watch.py") + " tick"):
        assert words in first.stdout
    (home / "config.json").write_text(json.dumps(dict(cfg, settle_minutes=0)))
    again = run_cli("setup", "--repo", copy, "--folder", tmp_path, **env)
    assert again.returncode == 0 and "left as it is" in again.stdout and json.loads((home / "config.json").read_text())["settle_minutes"] == 0
    assert len([p for p in (home / "engine").iterdir() if p.is_dir() and not p.is_symlink()]) == 1
    ran = run_cli("tick", **env)                          # found through $HOME, with nothing else said
    assert (ran.returncode, ran.stdout.count("first pass finished. 0 models in 2 folders")) == (0, 1)


def test_real_setup_says_what_is_missing_when_the_python_cannot_run_the_scanner(tmp_path):
    bare = tmp_path / "bare-python"
    bare.write_text("#!/bin/sh\nexec " + sys.executable + " -S -I \"$@\"\n")     # a Python without the installed packages
    bare.chmod(0o755)
    out = run_cli("setup", "--home", tmp_path / "home", "--repo", engine_files(tmp_path / "copy"), "--python", bare, "--folder", tmp_path)
    assert out.returncode != 0 and "torch" in out.stderr and "--python" in out.stderr
    assert not (tmp_path / "home" / "engine" / "current").exists()


needs_git_signing = pytest.mark.skipif(shutil.which("git") is None or shutil.which("ssh-keygen") is None, reason="needs git and ssh-keygen")


@needs_git_signing
def test_real_install_takes_a_commit_never_the_working_tree_and_can_insist_on_a_signed_published_one(tmp_path, monkeypatch):
    watch = load()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)   # no setting of the person running the tests takes part
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo, origin, key = engine_files(tmp_path / "repo"), tmp_path / "origin.git", tmp_path / "key"
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "test", "-f", str(key)], check=True)
    (tmp_path / "signers").write_text("tester@example.invalid " + Path(str(key) + ".pub").read_text())

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()

    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    for name, value in (("user.name", "Tester"), ("user.email", "tester@example.invalid"), ("gpg.format", "ssh"), ("user.signingkey", str(key)),
                        ("gpg.ssh.allowedSignersFile", str(tmp_path / "signers")), ("commit.gpgsign", "false")):
        git("config", name, value)
    git("add", ".")
    git("commit", "-q", "-S", "-m", "signed and published")
    git("remote", "add", "origin", str(origin))
    git("push", "-q", "-u", "origin", "main")
    first = git("rev-parse", "HEAD")
    published = (repo / "scanner" / "gate_moe_swiglu.py").read_bytes()
    (repo / "scanner" / "gate_moe_swiglu.py").write_text("print('work in progress, not the committed scanner')\n")

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"roots": [], "scanner_python": sys.executable}))
    engine = watch.install_engine_from_git(home, repo, "HEAD", require_signature=True, require_published=True)
    assert engine["commit"] == first and engine["label"] == first[:12]
    assert (home / "engine" / engine["label"] / "scanner" / "gate_moe_swiglu.py").read_bytes() == published
    assert (home / "engine" / engine["label"] / "watch" / "model_watch.py").read_bytes() == SCRIPT.read_bytes()

    (repo / "scanner" / "gate_moe_swiglu.py").write_bytes(published + b"\n# a later, unsigned commit\n")
    git("commit", "-q", "-am", "local and unsigned")
    with pytest.raises(SystemExit, match="not on origin/main"):
        watch.install_engine_from_git(home, repo, "HEAD", require_published=True)
    with pytest.raises(SystemExit, match="no good signature"):
        watch.install_engine_from_git(home, repo, "HEAD", require_signature=True)
    assert sorted(p.name for p in (home / "engine").iterdir()) == sorted(["current", engine["label"]])
    second = watch.install_engine_from_git(home, repo, "HEAD")        # nothing was asked of it: it installs
    assert second["label"] == git("rev-parse", "HEAD")[:12] and os.readlink(home / "engine" / "current") == second["label"]


# ------------------------------------------------------------------------------------------- the examples beside it


def test_the_example_settings_are_settings_the_watch_accepts(tmp_path):
    watch = load()
    example = (REPO / "watch" / "config.example.json").read_text()
    cfg = watch.load_cfg(tmp_path, example)
    assert [root["label"] for root in cfg["roots"]] and isinstance(cfg["notify_command"], list)


def test_the_scheduler_examples_run_the_installed_copy_of_the_watch():
    import plistlib
    plist = plistlib.loads((REPO / "watch" / "launchd" / "model-watch.plist.example").read_bytes())
    assert plist["ProgramArguments"][-2:] == ["tick", "--verbose"] or plist["ProgramArguments"][-1] == "tick"
    assert any(arg.endswith("engine/current/watch/model_watch.py") for arg in plist["ProgramArguments"])
    unit = (REPO / "watch" / "systemd" / "model-watch.service").read_text()
    assert "engine/current/watch/model_watch.py tick" in unit and "Type=oneshot" in unit
    assert "OnCalendar=" in (REPO / "watch" / "systemd" / "model-watch.timer").read_text()
