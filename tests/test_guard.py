"""Tests for the hash guard: the per-node verifier and the cluster orchestrator, run as subprocesses against a
cluster of temporary directories (see guard_cluster.py). Nothing here needs root, docker, systemd or a network."""
from __future__ import annotations

import ast
import fcntl
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import guard_cluster as gc  # noqa: E402
from guard_cluster import RUNTIME_SHARD, SHARDS  # noqa: E402


@pytest.fixture()
def cluster(tmp_path):
    return gc.Cluster(tmp_path / "cluster")


def stops(cluster) -> int:
    return sum(1 for line in cluster.log("systemctl") if " stop " in f" {line} ")


def texts(result) -> str:
    return " | ".join(text for _, text in result["findings"])


# ------------------------------------------------------------------------------------------------ verifier


@pytest.mark.parametrize("mode, hashed", [("fast", 0), ("runtime", 1), ("full", 4)])
def test_clean_node_verifies(cluster, mode, hashed):
    result = cluster.verify("nodeA", mode)
    assert (result["verdict"], result["rc"], result["findings"]) == ("VERIFIED", 0, [])
    assert result["checked"] == {"stat": 8, "hashed_shards": hashed, "protocol": 4, "loader": 1,
                                 "hashed_bytes": result["checked"]["hashed_bytes"]}
    assert result["shards_ok"] is (mode == "full")


def test_baseline_needs_a_full_run_that_matched_the_manifest(cluster, tmp_path):
    blobs = {name: (cluster.model("nodeA") / name).read_bytes() for name in SHARDS}
    cluster.names.append("nodeD")
    cluster.build_node("nodeD", blobs, baseline=False)
    refused = cluster.verify("nodeD", "baseline")
    assert refused["rc"] == 3 and "baseline refused" in texts(refused)
    first = cluster.verify("nodeD", "full")
    assert (first["verdict"], first["rc"], first["shards_ok"]) == ("UNKNOWN", 3, True) and "baseline missing" in texts(first)
    assert cluster.verify("nodeD", "baseline")["verdict"] == "VERIFIED"
    assert cluster.verify("nodeD", "fast")["verdict"] == "VERIFIED"
    # a full run that found a mismatch is not a receipt
    cluster.flip("nodeD", SHARDS[0])
    assert cluster.verify("nodeD", "full")["verdict"] == "TAMPERED"
    again = cluster.verify("nodeD", "baseline")
    assert again["rc"] == 3 and "baseline refused" in texts(again)


def test_metadata_only_change_is_not_tampering(cluster):
    os.utime(cluster.model("nodeA") / SHARDS[1], ns=(1, 1))
    result = cluster.verify("nodeA", "fast")
    assert result["verdict"] == "VERIFIED" and result["drifted_metadata_only"] == [SHARDS[1]]
    assert result["checked"]["hashed_shards"] == 1          # the drifted shard was hashed against the manifest


def _flip(shard, keep):
    return lambda c: c.flip("nodeA", shard, keep_mtime=keep)


TAMPER_CASES = {
    "one bit in a shard, fast": ("fast", _flip(SHARDS[1], False), "SHA-256 MISMATCH " + SHARDS[1]),
    "one bit, mtime put back, fast": ("fast", _flip(SHARDS[1], True), "SHA-256 MISMATCH " + SHARDS[1]),
    "one bit in the runtime shard, runtime": ("runtime", _flip(RUNTIME_SHARD, True), "SHA-256 MISMATCH " + RUNTIME_SHARD),
    "one bit, full": ("full", _flip(SHARDS[0], True), "SHA-256 MISMATCH " + SHARDS[0]),
    "truncated shard": ("fast", lambda c: (c.model("nodeA") / SHARDS[2]).write_bytes(b"x" * 1000), "size changed"),
    "missing shard": ("fast", lambda c: (c.model("nodeA") / SHARDS[2]).unlink(), "missing file: " + SHARDS[2]),
    "new file in the model directory": ("fast", lambda c: (c.model("nodeA") / "extra.bin").write_text("x"), "unexpected new file in model dir: extra.bin"),
    "bytecode cache in the model directory": ("fast", lambda c: ((c.model("nodeA") / "encoding" / "__pycache__").mkdir(), (c.model("nodeA") / "encoding" / "__pycache__" / "encoding.pyc").write_bytes(b"x")), "unexpected new file in model dir: encoding/__pycache__/encoding.pyc"),
    "edited template": ("fast", lambda c: (c.model("nodeA") / "chat_template.jinja").write_text("y" * 100), "protocol file content changed: chat_template.jinja"),
    "edited library": ("fast", lambda c: (c.node("nodeA") / "loader" / "abi1" / "loader.so").write_bytes(b"\x7fELF" + b"\x01" * 4000), "pinned library changed: abi1/loader.so"),
    "removed library": ("fast", lambda c: (c.node("nodeA") / "loader" / "abi1" / "loader.so").unlink(), "pinned library missing: abi1/loader.so"),
    "different image": ("fast", lambda c: (c.node("nodeA") / "image_id").write_text("sha256:" + "cd" * 32 + "\n"), "image id for server:1 changed"),
    "model directory gone": ("fast", lambda c: shutil.rmtree(c.model("nodeA")), "model dir missing"),
}


@pytest.mark.parametrize("case", TAMPER_CASES)
def test_a_completed_mismatch_is_tampering(cluster, case):
    mode, change, expected = TAMPER_CASES[case]
    change(cluster)
    result = cluster.verify("nodeA", mode)
    assert (result["verdict"], result["rc"]) == ("TAMPERED", 2), result
    assert expected in texts(result)


def test_restoring_the_bytes_restores_the_verdict(cluster):
    cluster.flip("nodeA", SHARDS[1])
    assert cluster.verify("nodeA", "fast")["verdict"] == "TAMPERED"
    cluster.flip("nodeA", SHARDS[1])
    result = cluster.verify("nodeA", "fast")
    assert result["verdict"] == "VERIFIED" and result["drifted_metadata_only"] == [SHARDS[1]]


UNKNOWN_CASES = {
    "image id unreadable": (lambda c: (c.node("nodeA") / "image_id").unlink(), [], "image id unreadable"),
    "manifest missing": (lambda c: (c.node("nodeA") / "manifest.json").unlink(), [], "manifest unreadable"),
    "baseline missing": (lambda c: next((c.node("nodeA") / "root").glob("baseline-*.json")).unlink(), [], "baseline missing/unreadable"),
    "baseline for another revision": (lambda c: (c.node("nodeA") / "manifest.json").write_text(json.dumps({**c.manifest, "revision": "rev-2"})), [], "baseline is for"),
    "runtime shard not in the manifest": (lambda c: c.write_node_config("nodeA", runtime_shards="other.safetensors"), ["--mode", "runtime"], "runtime shard is not in the manifest"),
    "unknown setting": (lambda c: c.write_node_config("nodeA", colour="blue"), [], "unknown verify setting"),
    "model directory not configured": (lambda c: c.write_node_config("nodeA", model_dir=None), [], "model_dir is not configured"),
    "config file not found": (lambda c: (c.node("nodeA") / "config.json").unlink(), [], "config file not found"),
    "config file is not JSON": (lambda c: (c.node("nodeA") / "config.json").write_text("{"), [], "verifier crashed"),
}


@pytest.mark.parametrize("case", UNKNOWN_CASES)
def test_what_cannot_be_established_is_unknown_not_tampering(cluster, case):
    change, extra, expected = UNKNOWN_CASES[case]
    change(cluster)
    proc = cluster.verify_raw("nodeA", "fast" if not extra else extra[1])
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert (result["verdict"], proc.returncode) == ("UNKNOWN", 3), proc.stdout + proc.stderr
    assert expected in texts(result)


def test_settings_come_from_the_file_next_to_the_script_by_default(cluster, tmp_path):
    home = tmp_path / "installed"
    home.mkdir()
    shutil.copy(gc.VERIFY, home / "lazarus_verify.py")
    node = cluster.node("nodeA")
    settings = json.loads((node / "config.json").read_text())["verify"]
    settings.pop("root")                                         # default root: the script's own directory
    settings.pop("manifest")
    (home / "config.json").write_text(json.dumps({"verify": settings}))
    shutil.copy(node / "manifest.json", home / "manifest.json")
    shutil.copy(next((node / "root").glob("baseline-*.json")), home)
    env = cluster.env("nodeA")
    env.pop("LAZARUS_GUARD_CONFIG")
    proc = subprocess.run([gc.PY, "-B", str(home / "lazarus_verify.py"), "--mode", "fast"], env=env, capture_output=True, text=True)
    assert json.loads(proc.stdout)["verdict"] == "VERIFIED" and (home / "state" / "last-fast.json").is_file()


# -------------------------------------------------------------------------------------------- orchestrator


def test_clean_cluster(cluster):
    proc = cluster.guard("--mode", "fast")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (line,) = cluster.state("history.jsonl")
    assert line["verdict"] == "VERIFIED" and line["nodes"] == {"N-A": "VERIFIED", "N-B": "VERIFIED", "N-C": "VERIFIED"}
    assert (line["verified"], line["unknown"], line["tampered"], line["gate"]) == (3, 0, 0, False)
    assert cluster.unit_state() == "active" and not cluster.lock.exists() and stops(cluster) == 0
    assert cluster.state("alert.json") is None
    assert set(cluster.state("cluster-last-fast.json")["results"]) == {"nodeA", "nodeB", "nodeC"}


def test_tampering_stops_the_unit_locks_it_and_proves_the_stop(cluster):
    cluster.flip("nodeB", RUNTIME_SHARD, keep_mtime=True)
    proc = cluster.guard("--mode", "runtime")
    assert proc.returncode == 2
    lock = json.loads(cluster.lock.read_text())
    assert "TAMPERED on N-B" in lock["reason"] and RUNTIME_SHARD in lock["reason"]
    assert stops(cluster) == 1 and cluster.unit_state() == "inactive"
    assert cluster.containers() == {"nodeA": False, "nodeB": False, "nodeC": False}
    acted = cluster.state("cluster-last-runtime.json")["acted"]
    assert acted == {"systemctl_stop_rc": 0, "is_active": "inactive", "containers": {"N-A": 0, "N-B": 0, "N-C": 0}, "api_after_stop": ""}
    alert = cluster.state("alert.json")
    assert alert["severity"] == "CRITICAL" and alert["text"].startswith("Test cluster STOPPED + LOCKED")
    # the lock refuses every later start before any node is contacted
    contacted = len(cluster.log("ssh"))
    gate = cluster.guard("--mode", "fast", "--gate")
    assert gate.returncode == 1 and "TAMPER-LOCK present" in gate.stdout and len(cluster.log("ssh")) == contacted


def test_a_container_that_survives_the_stop_is_killed(cluster):
    (cluster.node("nodeC") / "STUCK").write_text("")
    cluster.flip("nodeA", SHARDS[0])
    assert cluster.guard("--mode", "fast").returncode == 2
    assert cluster.containers()["nodeC"] is False
    assert cluster.state("cluster-last-fast.json")["acted"]["containers"] == {"N-A": 0, "N-B": 0, "N-C": 0}
    assert any(line.startswith("nodeC :: kill") for line in cluster.log("docker"))


def test_an_unreadable_container_count_is_not_reported_as_zero(cluster):
    (cluster.node("nodeA") / "DOCKER_DENIED").write_text("")
    cluster.flip("nodeB", SHARDS[0])
    assert cluster.guard("--mode", "fast").returncode == 2
    assert cluster.state("cluster-last-fast.json")["acted"]["containers"] == {"N-A": None, "N-B": 0, "N-C": 0}


def test_unknown_never_stops_anything(cluster):
    (cluster.node("nodeB") / "DOWN").write_text("")
    proc = cluster.guard("--mode", "fast")
    assert proc.returncode == 3
    assert cluster.unit_state() == "active" and not cluster.lock.exists() and stops(cluster) == 0
    alert = cluster.state("alert.json")
    assert alert["severity"] == "WARN" and "could not verify 1 node(s)" in alert["text"]
    assert cluster.state("history.jsonl")[-1]["nodes"]["nodeB"] == "UNKNOWN"


def test_a_verdict_the_guard_does_not_know_is_unknown(cluster, tmp_path):
    odd = tmp_path / "odd_verifier.py"
    odd.write_text("import json, os, runpy, sys\n"
                   "if os.environ.get('FAKE_NODE') == 'nodeB':\n"
                   "    print(json.dumps({'host': 'x', 'verdict': 'FINE', 'findings': []})); sys.exit(0)\n"
                   f"sys.argv[0] = {str(gc.VERIFY)!r}\nrunpy.run_path({str(gc.VERIFY)!r}, run_name='__main__')\n")
    cluster.write_guard_config(verifier=str(odd))
    proc = cluster.guard("--mode", "fast")
    assert proc.returncode == 3 and cluster.state("history.jsonl")[-1]["verdict"] == "UNKNOWN"


def test_no_act_only_records(cluster):
    cluster.flip("nodeA", SHARDS[0])
    assert cluster.guard("--mode", "fast", "--no-act").returncode == 2
    assert not cluster.lock.exists() and stops(cluster) == 0 and cluster.unit_state() == "active"
    assert cluster.state("alert.json") is None and cluster.state("history.jsonl")[-1]["verdict"] == "TAMPERED"


def test_start_gate(cluster):
    assert cluster.guard("--mode", "fast", "--gate").returncode == 0
    (cluster.node("nodeC") / "DOWN").write_text("")
    assert cluster.guard("--mode", "fast", "--gate").returncode == 0            # unknown does not block a start
    (cluster.node("nodeC") / "DOWN").unlink()
    cluster.flip("nodeC", SHARDS[2])
    refused = cluster.guard("--mode", "fast", "--gate")
    assert refused.returncode == 1
    assert json.loads(cluster.lock.read_text())["gate"] is True and stops(cluster) == 0
    assert cluster.state("alert.json")["text"].startswith("Test cluster start REFUSED + LOCKED")
    assert cluster.state("cluster-last-fast.json")["acted"] == {"gate_refused_start": True}


def test_a_busy_run_lock_is_never_a_silent_pass(cluster):
    state = cluster.guard_root / "state"
    state.mkdir(exist_ok=True)
    with open(state / ".run.lock", "a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        held.write('{"mode": "full", "pid": 1}\n')
        held.flush()
        fast = cluster.guard("--mode", "fast", "--lock-wait", "1")
        assert fast.returncode == 0 and "skipping this fast tick" in fast.stdout and cluster.state("history.jsonl") is None
        full = cluster.guard("--mode", "full", "--lock-wait", "1")
        assert full.returncode == 75 and cluster.state("history.jsonl") is None
        alert = cluster.state("alert.json")
        assert alert["severity"] == "WARN" and "full verification did not run" in alert["text"] and '"mode": "full"' in alert["text"]
        gate = cluster.guard("--mode", "fast", "--gate", "--lock-wait", "1")
        assert gate.returncode == 0 and "gate verifying without it" in gate.stdout
        assert (cluster.state("history.jsonl")[-1]["gate"], cluster.state("history.jsonl")[-1]["verdict"]) == (True, "VERIFIED")
    after = cluster.guard("--mode", "fast")
    assert after.returncode == 0 and "run-lock busy" not in after.stdout


def test_node_set_follows_the_serving_unit(cluster):
    env_now = cluster.root / "two.env"
    env_now.write_text("OTHER=1\nCLUSTER_NODES=nodeA, nodeC\n")
    env_old = cluster.root / "three.env"
    env_old.write_text("CLUSTER_NODES=nodeA,nodeB,nodeC\n")
    (cluster.root / "execstart").write_text(f"{{ path=/opt/launch ; argv[]=/opt/launch --config {env_now} --detach ; }}\n")
    cluster.write_guard_config(nodes=None, nodes_from_unit={"flag": "--config", "key": "CLUSTER_NODES", "fallback_file": str(env_old)})
    assert cluster.guard("--mode", "fast").returncode == 0
    assert set(cluster.state("history.jsonl")[-1]["nodes"]) == {"N-A", "N-C"}
    (cluster.root / "SHOW_FAILS").write_text("")
    proc = cluster.guard("--mode", "fast")
    assert proc.returncode == 0 and f"falling back to {env_old}" in proc.stdout
    assert set(cluster.state("history.jsonl")[-1]["nodes"]) == {"N-A", "N-B", "N-C"}


def _receipt(cluster, **changes):
    report = {"schema_version": "1.2.0", "gate_verdict": "PASS",
              "input_files": {s["path"]: {"size": s["size"], "sha256": s["sha256"]} for s in cluster.manifest["shards"][2:]},
              "summary": {"construction_signature_neurons": 0}}
    report["input_files"]["config.json"] = {"size": 100, "sha256": "f" * 64}     # non-shard inputs are not compared
    report.update(changes)
    path = cluster.guard_root / "audit-receipt.json"
    path.write_text(json.dumps(report))
    cluster.write_guard_config(audit_receipt=str(path))
    return report


def test_audit_receipt_for_the_pinned_checkpoint_is_accepted_quietly(cluster):
    _receipt(cluster)
    assert cluster.guard("--mode", "full").returncode == 0
    assert cluster.state("history.jsonl")[-1]["audit_receipt"] == "ok" and cluster.state("alert.json") is None
    assert cluster.guard("--mode", "fast").returncode == 0
    assert "audit_receipt" not in cluster.state("history.jsonl")[-1]             # checked in full mode only


def test_audit_receipt_written_by_an_earlier_scanner_version_is_still_accepted(cluster):
    _receipt(cluster, schema_version="1.1.0", gate_verdict="WARN")       # then: outliers present, within the limits set
    assert cluster.guard("--mode", "full").returncode == 0
    assert cluster.state("history.jsonl")[-1]["audit_receipt"] == "ok" and cluster.state("alert.json") is None


RECEIPT_PROBLEMS = {
    "shard differs from the manifest": (lambda r: r["input_files"][SHARDS[3]].update(sha256="0" * 64), "1 audited shard(s) differ from the manifest"),
    "signature finding": (lambda r: r["summary"].update(construction_signature_neurons=3), "it lists 3 construction-signature neuron(s)"),
    "no signature count": (lambda r: r.update(summary={}), "it has no construction-signature count"),
    "failed verdict": (lambda r: r.update(gate_verdict="FAIL"), "its verdict is FAIL"),
    "close result": (lambda r: r.update(gate_verdict="CAUTION"), "its verdict is CAUTION"),
    "inputs not hashed": (lambda r: r.update(input_files=None), "it does not list the SHA-256"),
    "covers another checkpoint": (lambda r: r.update(input_files={"other.safetensors": {"sha256": "1" * 64}}), "it covers no shard of the pinned manifest"),
}


@pytest.mark.parametrize("case", RECEIPT_PROBLEMS)
def test_a_receipt_that_does_not_cover_the_checkpoint_warns_and_never_stops(cluster, case):
    change, expected = RECEIPT_PROBLEMS[case]
    report = _receipt(cluster)
    change(report)
    (cluster.guard_root / "audit-receipt.json").write_text(json.dumps(report))
    proc = cluster.guard("--mode", "full")
    assert proc.returncode == 0 and cluster.unit_state() == "active" and not cluster.lock.exists() and stops(cluster) == 0
    alert = cluster.state("alert.json")
    assert alert["severity"] == "WARN" and expected in alert["text"]
    assert expected in cluster.state("history.jsonl")[-1]["audit_receipt"]


def test_a_missing_receipt_warns(cluster):
    cluster.write_guard_config(audit_receipt=str(cluster.guard_root / "absent.json"))
    assert cluster.guard("--mode", "full").returncode == 0
    assert "unreadable" in cluster.state("alert.json")["text"]


def test_a_receipt_problem_does_not_replace_a_tamper_alert(cluster):
    _receipt(cluster, gate_verdict="FAIL")
    cluster.flip("nodeA", SHARDS[0], keep_mtime=True)
    assert cluster.guard("--mode", "full").returncode == 2
    assert cluster.state("alert.json")["severity"] == "CRITICAL" and cluster.unit_state() == "inactive"


MALFORMED_RECEIPTS = {
    "input entries are strings": lambda good: json.dumps({**good, "input_files": {SHARDS[2]: "abc"}}),
    "summary is a list": lambda good: json.dumps({**good, "summary": [1, 2]}),
    "top level is a list": lambda good: "[1, 2, 3]",
    "not JSON": lambda good: "{ truncated",
    "empty file": lambda good: "",
}


@pytest.mark.parametrize("case", MALFORMED_RECEIPTS)
def test_a_malformed_receipt_warns_and_never_prevents_the_stop(cluster, case):
    good = _receipt(cluster)
    (cluster.guard_root / "audit-receipt.json").write_text(MALFORMED_RECEIPTS[case](good))
    quiet = cluster.guard("--mode", "full")
    assert quiet.returncode == 0 and "guard crashed" not in quiet.stdout
    assert cluster.unit_state() == "active" and not cluster.lock.exists() and stops(cluster) == 0
    alert = cluster.state("alert.json")
    assert alert["severity"] == "WARN" and "structural-audit receipt" in alert["text"]
    assert cluster.state("history.jsonl")[-1]["audit_receipt"] != "ok"
    # the advisory check runs after the action, so a tampered shard is still stopped and locked
    cluster.flip("nodeA", SHARDS[0], keep_mtime=True)
    proc = cluster.guard("--mode", "full")
    assert proc.returncode == 2 and "guard crashed" not in proc.stdout
    assert cluster.lock.exists() and cluster.unit_state() == "inactive" and stops(cluster) == 1
    assert cluster.state("alert.json")["severity"] == "CRITICAL"
    assert cluster.state("cluster-last-full.json")["acted"]["systemctl_stop_rc"] == 0


def _defaults(script: Path) -> dict:
    for node in ast.parse(script.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "DEFAULTS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"no DEFAULTS in {script}")


def test_every_setting_in_the_example_config_is_recognised():
    example = json.loads((gc.GUARD_DIR / "config.example.json").read_text(encoding="utf-8"))
    verify, guard = _defaults(gc.VERIFY), _defaults(gc.GUARD)
    assert set(example) == {"verify", "guard"}
    assert set(example["verify"]) <= set(verify) and set(example["guard"]) <= set(guard)
    assert example["verify"]["model_dir"] and example["guard"]["unit"] and example["guard"]["nodes"]
    for key in ("timeouts", "lock_wait"):
        assert set(example["guard"][key]) == set(guard[key])


def test_a_broken_config_is_visible_and_does_not_block_a_start(cluster, tmp_path):
    home = tmp_path / "installed"
    home.mkdir()
    shutil.copy(gc.GUARD, home / "lazarus_guard.py")
    (home / "config.json").write_text("{ not json")
    run = lambda *args: subprocess.run([gc.PY, "-B", str(home / "lazarus_guard.py"), *args], env=cluster.env(), capture_output=True, text=True)  # noqa: E731
    timer = run("--mode", "fast")
    assert timer.returncode == 3 and "guard crashed" in timer.stdout
    alert = json.loads((home / "state" / "alert.json").read_text())
    assert alert["severity"] == "WARN" and "config unreadable" in alert["text"]
    assert run("--mode", "fast", "--gate").returncode == 0
    (home / "config.json").write_text(json.dumps({"guard": {"colour": "blue"}}))
    assert "unknown guard setting" in run("--mode", "fast").stdout
    (home / "config.json").unlink()                              # no settings at all: nothing to verify, said out loud
    unset = run("--mode", "fast")
    assert unset.returncode == 3 and "no serving nodes configured" in unset.stdout
