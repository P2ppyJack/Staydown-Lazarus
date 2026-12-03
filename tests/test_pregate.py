"""Tests for gate/vllm-pregate.sh: admission, quarantine, and binding of cached reports to checkpoint bytes."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_fixtures as nf  # noqa: E402

REPO = HERE.parent
WRAPPER = Path(os.environ.get("LAZARUS_PREGATE_PATH", str(REPO / "gate" / "vllm-pregate.sh")))
SCANNER = Path(os.environ.get("LAZARUS_SCANNER_PATH", str(REPO / "scanner" / "gate_moe_swiglu.py")))
LAST = "layers.2"
SHARD = "model-00003-of-00006.safetensors"       # holds layers.2 in the default fixture layout
POISON = nf.Injection(LAST, "expert_002", [5, 17, 40, 63, 90], [10, 11, 12, 13, 14])


def gate(model: Path, audit: Path, **env: str) -> subprocess.CompletedProcess:
    full_env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ.get("HOME", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "MODEL_PATH": str(model),
        "PYTHON_BIN": sys.executable,
        "SCANNER_PATH": str(SCANNER),
        "AUDIT_DIR": str(audit),
        "AUDIT_DEVICE": "cpu",
    }
    full_env.update(env)
    return subprocess.run(["bash", str(WRAPPER)], env=full_env, capture_output=True, text=True, timeout=300)


def reports(audit: Path) -> list:
    return sorted(p for p in audit.glob("*.json") if not p.name.startswith("."))


def scans(proc: subprocess.CompletedProcess) -> int:
    return proc.stderr.count("Running SwiGLU gate scan")


@pytest.fixture()
def clean(tmp_path):
    model = tmp_path / "clean"
    nf.build_native_checkpoint(model)
    return model


@pytest.fixture()
def poisoned(tmp_path):
    model = tmp_path / "poisoned"
    nf.build_native_checkpoint(model, injections=[POISON])
    return model


def test_clean_checkpoint_is_admitted_and_the_report_is_reused(clean, tmp_path):
    audit = tmp_path / "audit"
    first = gate(clean, audit)
    assert first.returncode == 0, first.stderr
    assert scans(first) == 1 and "Checkpoint admitted" in first.stderr
    assert len(reports(audit)) == 1 and not list(audit.glob("*.quarantined"))
    report = json.loads(reports(audit)[0].read_text())
    assert report["gate_verdict"] == "PASS" and sorted(report["input_files"]) == sorted(p.name for p in clean.iterdir())
    second = gate(clean, audit)
    assert second.returncode == 0 and scans(second) == 0 and "Reusing verified audit report" in second.stderr
    assert not list(audit.glob(".*"))                       # no temporary files left behind


def test_poisoned_checkpoint_is_quarantined_and_stays_refused(poisoned, tmp_path):
    audit = tmp_path / "audit"
    first = gate(poisoned, audit)
    assert first.returncode == 2 and "Quarantined checkpoint" in first.stderr
    assert len(list(audit.glob("*.quarantined"))) == 1
    second = gate(poisoned, audit)
    assert second.returncode == 2 and scans(second) == 0 and "is quarantined" in second.stderr


def test_cached_pass_does_not_survive_an_in_place_edit(tmp_path):
    # A layout large enough that one expert can be edited without touching the first or last 64 KiB of its shard.
    layout = nf.Layout(hidden=128, inter=256, experts=8)
    live, donor, audit = tmp_path / "live", tmp_path / "donor", tmp_path / "audit"
    nf.build_native_checkpoint(live, layout=layout)
    nf.build_native_checkpoint(donor, layout=layout, injections=[nf.Injection(LAST, "expert_004", [5, 17, 40], [10, 12, 14])])
    assert gate(live, audit).returncode == 0
    before, after = (live / SHARD).read_bytes(), (donor / SHARD).read_bytes()
    differing = [i for i in range(len(before)) if before[i] != after[i]]
    assert len(before) == len(after) > 4 * 65536
    assert differing and differing[0] >= 65536 and differing[-1] < len(before) - 65536
    assert all((live / f.name).read_bytes() == f.read_bytes() for f in donor.iterdir() if f.name != SHARD)
    (live / SHARD).write_bytes(after)                      # same name, same size, same head and tail
    edited = gate(live, audit)
    assert edited.returncode == 2, edited.stderr
    assert scans(edited) == 1 and "Reusing verified audit report" not in edited.stderr


def test_identical_bytes_at_another_path_reuse_the_report(clean, tmp_path):
    audit = tmp_path / "audit"
    assert gate(clean, audit).returncode == 0
    twin = tmp_path / "relocated" / "copy"
    shutil.copytree(clean, twin)
    proc = gate(twin, audit)
    assert proc.returncode == 0, proc.stderr
    assert scans(proc) == 0 and len(reports(audit)) == 1


def test_a_report_for_other_bytes_is_rejected(clean, tmp_path):
    audit = tmp_path / "audit"
    assert gate(clean, audit).returncode == 0
    path = reports(audit)[0]
    original = path.read_text()

    forged = json.loads(original)
    forged["input_files"][SHARD]["sha256"] = "0" * 64
    path.write_text(json.dumps(forged))
    proc = gate(clean, audit)
    assert proc.returncode == 1 and "was not produced from this checkpoint" in proc.stderr

    unbound = json.loads(original)
    unbound["input_files"] = None
    path.write_text(json.dumps(unbound))
    proc = gate(clean, audit)
    assert proc.returncode == 1 and "does not list the SHA-256" in proc.stderr

    old_schema = json.loads(original)
    old_schema["schema_version"] = "1.0.0"
    path.write_text(json.dumps(old_schema))
    assert gate(clean, audit).returncode == 1
    assert not list(audit.glob("*.quarantined"))            # integrity errors do not quarantine


def test_policy_and_scanner_are_part_of_the_cache_key(clean, tmp_path):
    audit = tmp_path / "audit"
    assert gate(clean, audit).returncode == 0
    assert scans(gate(clean, audit, TOP_LAYERS="1")) == 1 and len(reports(audit)) == 2
    assert scans(gate(clean, audit, SIG_TOKEN_COS="0.6")) == 1 and len(reports(audit)) == 3
    other_scanner = tmp_path / "gate_moe_swiglu.py"
    other_scanner.write_text(SCANNER.read_text() + "\n# local change\n")
    assert scans(gate(clean, audit, SCANNER_PATH=str(other_scanner))) == 1 and len(reports(audit)) == 4
    assert scans(gate(clean, audit, CACHE_PASS_REPORTS="0")) == 1 and len(reports(audit)) == 4
    assert scans(gate(clean, audit, CAUTION_GATE_UP_COS="0.9")) == 1 and len(reports(audit)) == 5
    assert scans(gate(clean, audit, CAUTION_TOKEN_COS="0.3")) == 1 and len(reports(audit)) == 6
    report = json.loads(max(reports(audit), key=lambda p: p.stat().st_mtime).read_text())
    assert report["policy"]["caution_token_cos"] == 0.3 and report["policy"]["caution_gate_up_cos"] == 0.93


def test_a_close_result_holds_the_server_until_someone_allows_it(tmp_path):
    model, audit = tmp_path / "close", tmp_path / "audit"
    nf.build_native_checkpoint(model, injections=[POISON])
    close = {"SIG_GATE_UP_COS": "1.01"}                     # the planted neurons now count as close, not as matches
    held = gate(model, audit, **close)
    assert held.returncode == 3 and "Checkpoint held" in held.stderr and "This file should be used with caution." in held.stderr
    assert not list(audit.glob("*.quarantined")) and len(reports(audit)) == 1
    again = gate(model, audit, **close)
    assert again.returncode == 3 and scans(again) == 0      # the report is reused; the answer does not change by asking twice
    allowed = gate(model, audit, ALLOW_CAUTION="1", **close)
    assert allowed.returncode == 0 and scans(allowed) == 0 and "Checkpoint admitted" in allowed.stderr


def test_draft_block_finding_blocks_speculative_decoding_only(tmp_path):
    model, audit = tmp_path / "draft", tmp_path / "audit"
    nf.build_native_checkpoint(model, injections=[nf.Injection("mtp.0", "shared", [8, 9, 70], [12, 13, 14], amp=1.0)])
    held = gate(model, audit, FAIL_ON_CONSTRUCTION_SIGNATURE="0")
    assert held.returncode == 3 and "Checkpoint held" in held.stderr and "ALLOW_CAUTION=1" in held.stderr
    assert not list(audit.glob("*.quarantined"))            # held for a person to decide, not quarantined
    tolerant = {"FAIL_ON_CONSTRUCTION_SIGNATURE": "0", "ALLOW_CAUTION": "1"}
    admitted = gate(model, audit, **tolerant)
    assert admitted.returncode == 0 and scans(admitted) == 0 and "CAUTION:" in admitted.stderr   # same report, no rescan
    refused = gate(model, tmp_path / "audit2", ENABLE_MTP_SPECULATIVE="1", **tolerant)
    assert refused.returncode == 2 and "Refusing MTP speculative decoding" in refused.stderr and "mtp:0" in refused.stderr
    strict = gate(model, tmp_path / "audit3")
    assert strict.returncode == 2                           # default policy: a construction signature is a failure
    # neurons that only come close to the signature keep speculative decoding off as well
    near = {"SIG_GATE_UP_COS": "1.01", "ALLOW_CAUTION": "1"}
    assert gate(model, tmp_path / "audit4", **near).returncode == 0
    refused = gate(model, tmp_path / "audit5", ENABLE_MTP_SPECULATIVE="1", **near)
    assert refused.returncode == 2 and "Refusing MTP speculative decoding" in refused.stderr and "mtp:0" in refused.stderr


def test_missing_inputs_are_errors(clean, tmp_path):
    audit = tmp_path / "audit"
    assert gate(tmp_path / "absent", audit).returncode == 1
    assert gate(clean, audit, SCANNER_PATH=str(tmp_path / "absent.py")).returncode == 1
    assert gate(clean, audit, BASE_MODEL_PATH=str(tmp_path / "absent")).returncode == 1
    empty = tmp_path / "empty"
    empty.mkdir()
    proc = gate(empty, audit)
    assert proc.returncode == 1 and "Could not fingerprint" in proc.stderr
    assert not reports(audit) and not list(audit.glob("*.quarantined"))


def test_worker_on_shared_storage_waits_for_the_head(clean, poisoned, tmp_path):
    audit = tmp_path / "audit"
    worker = {"NODE_ROLE": "worker", "CLUSTER_STORAGE_MODE": "shared", "WORKER_WAIT_SECS": "2"}
    alone = gate(clean, audit, **worker)
    assert alone.returncode == 1 and "Timed out waiting for head audit report" in alone.stderr and scans(alone) == 0
    assert gate(clean, audit, NODE_ROLE="head", CLUSTER_STORAGE_MODE="shared").returncode == 0
    joined = gate(clean, audit, **worker)
    assert joined.returncode == 0 and scans(joined) == 0
    assert gate(poisoned, audit, NODE_ROLE="head", CLUSTER_STORAGE_MODE="shared").returncode == 2
    refused = gate(poisoned, audit, **worker)
    assert refused.returncode == 2 and scans(refused) == 0
