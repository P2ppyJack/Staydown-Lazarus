#!/usr/bin/env python3
"""lazarus_guard.py - cluster orchestrator. Runs on one node; one mode per invocation.

  --mode fast|runtime|full   run lazarus_verify.py on every serving node over ssh, aggregate, act, record
  --gate                     start-gate form (ExecStartPre): never stops anything (the unit is not
                             running); exits 1 only on an established TAMPERED verdict, so the start is
                             refused; UNKNOWN, an unreachable node or a crashed guard exits 0 (logged).
  --no-act                   evaluate and record only

On TAMPERED from any node (outside --gate): write TAMPER-LOCK, stop the serving unit, prove the
containers are gone on every node, check that the API no longer answers, and leave an alert. The unit
honours the lock file (ConditionPathExists=!<root>/TAMPER-LOCK) and so does --gate, so the service stays
down until a person removes the lock after investigating. UNKNOWN never stops anything.

State under <root>/state/:
  cluster-last-<mode>.json   aggregated result of the last run of that mode
  history.jsonl              one summary line per run
  alert.json, alerts.jsonl   latest alert and the alert log (a notifier elsewhere reads these)
  <root>/TAMPER-LOCK         exists only after a TAMPERED verdict

Settings: the "guard" object of a JSON config file (--config, else $LAZARUS_GUARD_CONFIG, else config.json
next to this script). See config.example.json.
"""
import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = {
    "root": "",                 # default: this script's directory
    "label": "Model",           # first word of alert texts
    "unit": "",                 # systemd unit that serves the model
    "container": "",            # container that must be gone on every node after a stop (optional)
    "readiness_url": "",        # URL that must stop answering after a stop (optional)
    "ssh_cmd": "ssh -o BatchMode=yes",
    "sudo_cmd": "sudo -n",
    "docker_cmd": "sudo -n docker",
    "remote_python": "python3",
    "verifier": "",             # verifier path on every node (default: <root>/lazarus_verify.py)
    "nodes": [],                # ssh addresses of the serving nodes, or use nodes_from_unit
    "nodes_from_unit": None,    # {"flag": "--config", "key": "CLUSTER_NODES", "fallback_file": "/path"}: read the
                                # address list from the file named after `flag` in the unit's effective ExecStart
    "node_labels": {},          # address -> short label used in reports
    "timeouts": {"fast": 900, "runtime": 1500, "full": 2400},              # seconds per node for the verifier
    "lock_wait": {"fast": 60, "runtime": 2000, "full": 2000, "gate": 45},  # seconds to wait for another run
    "audit_receipt": "",        # optional structural-audit report for the pinned checkpoint (checked in full mode)
    "manifest": "",             # default: <root>/manifest.json (used by the audit-receipt check)
}


def _config_path(argv):
    for i, arg in enumerate(argv):
        if arg == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--config="):
            return arg.split("=", 1)[1]
    return os.environ.get("LAZARUS_GUARD_CONFIG") or os.path.join(HERE, "config.json")


def _load_config(path):
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        section = json.load(open(path)).get("guard", {})
        unknown = sorted(set(section) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"unknown guard setting(s) in {path}: {', '.join(unknown)}")
        for key in ("timeouts", "lock_wait"):
            if key in section:
                section[key] = {**DEFAULTS[key], **section[key]}
        cfg.update(section)
    elif path != os.path.join(HERE, "config.json"):
        raise FileNotFoundError(f"config file not found: {path}")
    return cfg


CONFIG_PATH = _config_path(sys.argv[1:])
CONFIG_ERROR = None
try:
    CFG = _load_config(CONFIG_PATH)
except Exception as _e:   # reported from main(), inside the crash handler, so a broken config is visible
    CFG, CONFIG_ERROR = dict(DEFAULTS), f"{type(_e).__name__}: {_e}"

ROOT = CFG["root"] or HERE
STATE = os.path.join(ROOT, "state")
LOCK_FILE = os.path.join(ROOT, "TAMPER-LOCK")
RUN_LOCK = os.path.join(STATE, ".run.lock")
LOCK_WAIT_S = CFG["lock_wait"]
LABEL = CFG["label"]
SSH_CMD = shlex.split(CFG["ssh_cmd"])
SUDO_CMD = shlex.split(CFG["sudo_cmd"])
DOCKER_CMD = CFG["docker_cmd"]
REMOTE_PYTHON = CFG["remote_python"]
NODES_FROM_UNIT = CFG["nodes_from_unit"] or {}
ENV_FILE = NODES_FROM_UNIT.get("fallback_file", "")
UNIT = CFG["unit"]
CONTAINER = CFG["container"]
READINESS_URL = CFG["readiness_url"]
VERIFIER = CFG["verifier"] or os.path.join(ROOT, "lazarus_verify.py")
NODE_NO = CFG["node_labels"]
TIMEOUT = CFG["timeouts"]
AUDIT_RECEIPT = CFG["audit_receipt"]
MANIFEST = CFG["manifest"] or os.path.join(ROOT, "manifest.json")


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def env_file():
    """The file named after the configured flag in the serving unit's effective ExecStart, so a drop-in
    that changes the node set is followed. Falls back to ENV_FILE, logged, if it cannot be read."""
    flag = NODES_FROM_UNIT.get("flag", "--config")
    try:
        out = subprocess.run(["systemctl", "show", "-p", "ExecStart", "--value", UNIT],
                             capture_output=True, text=True, timeout=20).stdout
        m = re.search(re.escape(flag) + r"\s+(\S+)", out)
        if m and os.path.isfile(m.group(1)):
            return m.group(1)
        log(f"{UNIT} ExecStart has no readable {flag}; falling back to {ENV_FILE}")
    except Exception as e:
        log(f"could not read {UNIT} ExecStart ({type(e).__name__}: {e}); falling back to {ENV_FILE}")
    return ENV_FILE


def nodes():
    if not NODES_FROM_UNIT:
        if not CFG["nodes"]:
            raise RuntimeError(f"no serving nodes configured ({CONFIG_PATH})")
        return list(CFG["nodes"])
    path = env_file()
    key = NODES_FROM_UNIT.get("key", "CLUSTER_NODES")
    for line in open(path):
        if line.startswith(key + "="):
            ips = [x.strip() for x in line.split("=", 1)[1].split(",") if x.strip()]
            log(f"node set from {path}: " + ", ".join(NODE_NO.get(ip, ip) for ip in ips))
            return ips
    raise RuntimeError(f"{key} not found in {path}")


def ssh(ip, cmd, timeout):
    return subprocess.run(SSH_CMD + [ip, cmd], capture_output=True, text=True, timeout=timeout)


def verify_node(ip, mode):
    label = f"{NODE_NO.get(ip, '?')} ({ip})"
    cmd = f"nice -n 19 {REMOTE_PYTHON} {VERIFIER} --mode {mode}"
    try:
        r = ssh(ip, cmd, TIMEOUT[mode])
    except subprocess.TimeoutExpired:
        return ip, {"host": label, "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"verifier timed out after {TIMEOUT[mode]}s"]]}
    except Exception as e:
        return ip, {"host": label, "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"ssh error: {e}"]]}
    out = (r.stdout or "").strip().splitlines()
    if not out:
        return ip, {"host": label, "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"no output (ssh rc={r.returncode}): {(r.stderr or '')[-200:]}"]]}
    try:
        res = json.loads(out[-1])
        assert isinstance(res, dict) and res.get("verdict") in ("VERIFIED", "TAMPERED", "UNKNOWN")
    except Exception:
        return ip, {"host": label, "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"unparseable output: {out[-1][:200]}"]]}
    res["node"] = NODE_NO.get(ip, "?")
    res["ip"] = ip
    return ip, res


def containers_running(ip):
    """Return count of CONTAINER on ip, or None if unreadable (never trust a bare 0)."""
    try:
        r = ssh(ip, f"{DOCKER_CMD} ps -q --filter name=^{CONTAINER}$ | wc -l; echo rc=$?", 60)
        lines = (r.stdout or "").strip().splitlines()
        if r.returncode != 0 or not lines or "permission denied" in (r.stderr or "").lower():
            return None
        return int(lines[0])
    except Exception:
        return None


def stop_cluster(reason):
    """Write the lock first (so nothing restarts), then stop the unit, then prove it."""
    with open(LOCK_FILE, "w") as f:
        f.write(json.dumps({"ts": time.strftime("%FT%T%z"), "reason": reason}, indent=1) + "\n")
    log(f"TAMPER-LOCK written: {LOCK_FILE}")
    r = subprocess.run(SUDO_CMD + ["systemctl", "stop", UNIT], capture_output=True, text=True, timeout=600)
    log(f"systemctl stop {UNIT}: rc={r.returncode} {(r.stderr or '').strip()[:200]}")
    act = subprocess.run(["systemctl", "is-active", UNIT], capture_output=True, text=True).stdout.strip()
    proof = {"systemctl_stop_rc": r.returncode, "is_active": act, "containers": {}}
    for ip in (nodes() if CONTAINER else []):
        n = containers_running(ip)
        proof["containers"][NODE_NO.get(ip, ip)] = n
        if n:   # launcher stop missed one: kill it directly
            k = ssh(ip, f"{DOCKER_CMD} kill {CONTAINER}; {DOCKER_CMD} rm -f {CONTAINER}", 120)
            proof["containers"][NODE_NO.get(ip, ip)] = containers_running(ip)
            log(f"{NODE_NO.get(ip, ip)}: forced container kill rc={k.returncode}")
    if not READINESS_URL:
        return proof
    # readiness must now FAIL
    try:
        c = subprocess.run(["curl", "-s", "--max-time", "5", READINESS_URL], capture_output=True, text=True)
        proof["api_after_stop"] = (c.stdout or "")[:80]
    except Exception as e:
        proof["api_after_stop"] = f"curl error {e}"
    return proof


def write_alert(severity, text, mode):
    alert = {"id": f"{int(time.time())}-{mode}-{severity}", "ts": time.strftime("%FT%T%z"), "severity": severity,
             "mode": mode, "text": text}
    tmp = os.path.join(STATE, f"alert.json.tmp.{os.getpid()}")
    json.dump(alert, open(tmp, "w"))
    os.replace(tmp, os.path.join(STATE, "alert.json"))
    with open(os.path.join(STATE, "alerts.jsonl"), "a") as f:
        f.write(json.dumps(alert) + "\n")
    return alert


def check_audit_receipt():
    """Problems with the structural-audit report kept for the pinned checkpoint ([] = none).

    The report must list the SHA-256 of the files it read (scanner --hash-inputs), every shard it lists
    must equal the manifest's SHA-256, and it must hold no construction-signature finding. Advisory only:
    the caller raises a WARN alert and never stops serving on it."""
    try:
        rep = json.load(open(AUDIT_RECEIPT))
        want = {s["path"]: s["sha256"] for s in json.load(open(MANIFEST))["shards"]}
    except Exception as e:
        return [f"unreadable ({type(e).__name__}: {e})"]
    inputs = rep.get("input_files") if isinstance(rep, dict) else None
    if not isinstance(inputs, dict) or not inputs:
        return ["it does not list the SHA-256 of the files it audited"]
    problems = []
    audited = {n: (m or {}).get("sha256") for n, m in inputs.items() if n in want}
    stale = sorted(n for n, digest in audited.items() if digest != want[n])
    if not audited:
        problems.append("it covers no shard of the pinned manifest")
    if stale:
        problems.append(f"{len(stale)} audited shard(s) differ from the manifest (first: {stale[0]})")
    count = (rep.get("summary") or {}).get("construction_signature_neurons")
    if not isinstance(count, int) or isinstance(count, bool):
        problems.append("it has no construction-signature count")
    elif count > 0:
        problems.append(f"it lists {count} construction-signature neuron(s)")
    if rep.get("gate_verdict") not in ("PASS", "WARN"):
        problems.append(f"its verdict is {rep.get('gate_verdict')}")
    return problems


def acquire_run_lock(mode, wait_s):
    """Take RUN_LOCK, waiting up to wait_s. Returns (handle, waited_s, None), or (None, waited_s, holder_note) on timeout.

    Opened in append mode so a waiter never truncates the holder's note; the holder rewrites the note
    (mode, pid, start time) once it has the lock.
    """
    lk = open(RUN_LOCK, "a+")
    t0 = time.time()
    announced = False
    while True:
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            waited = time.time() - t0
            if not announced:
                lk.seek(0)
                log(f"run-lock busy (holder: {lk.read().strip()[:160] or 'unknown'}); waiting up to {wait_s} s")
                announced = True
            if waited >= wait_s:
                lk.seek(0)
                holder = lk.read().strip()[:160] or "unknown"
                lk.close()
                return None, waited, holder
            time.sleep(2)
    waited = time.time() - t0
    lk.seek(0)
    lk.truncate()
    lk.write(json.dumps({"mode": mode, "pid": os.getpid(), "started": time.strftime("%FT%T%z")}) + "\n")
    lk.flush()
    if announced:
        log(f"run-lock acquired after {waited:.0f} s")
    return lk, waited, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fast", "runtime", "full"], required=True)
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--no-act", action="store_true")
    ap.add_argument("--lock-wait", type=float, default=None, help="seconds to wait for the run-lock (tests)")
    ap.add_argument("--config", default=CONFIG_PATH, help="JSON config file")
    a = ap.parse_args()
    if CONFIG_ERROR:
        raise RuntimeError(f"config unreadable ({CONFIG_PATH}): {CONFIG_ERROR}")
    os.makedirs(STATE, exist_ok=True)
    if os.path.exists(LOCK_FILE) and a.gate:   # before any lock wait: a lock file always refuses
        log(f"TAMPER-LOCK present ({LOCK_FILE}); refusing start")
        return 1
    key = "gate" if a.gate else a.mode
    wait_s = LOCK_WAIT_S[key] if a.lock_wait is None else a.lock_wait
    lk, waited, holder = acquire_run_lock(key, wait_s)
    if lk is None:
        if a.gate:
            # Never let a busy lock pass a start unverified: verify anyway. The holder is a long
            # full/runtime run; this fast check only stats files and hashes the small non-shard files.
            log(f"run-lock still held after {waited:.0f} s (holder: {holder}); gate verifying without it")
        elif a.mode == "fast":
            log(f"run-lock still held after {waited:.0f} s (holder: {holder}); skipping this fast tick")
            return 0
        else:
            msg = (f"{a.mode} verification did not run: the guard run-lock was held for {waited:.0f} s "
                   f"(holder: {holder}). Rerun: sudo systemctl start --no-block lazarus-guard-{a.mode}.service")
            log(msg)
            write_alert("WARN", f"{LABEL} weight guard: {msg}", a.mode)
            return 75
    t0 = time.time()
    ips = nodes()
    with ThreadPoolExecutor(max_workers=len(ips)) as ex:
        results = dict(ex.map(lambda ip: verify_node(ip, a.mode), ips))
    tampered = [r for r in results.values() if r.get("verdict") == "TAMPERED"]
    unknown = [r for r in results.values() if r.get("verdict") == "UNKNOWN"]
    verified = [r for r in results.values() if r.get("verdict") == "VERIFIED"]
    verdict = "TAMPERED" if tampered else ("UNKNOWN" if unknown else "VERIFIED")
    hashed_gb = sum(r.get("checked", {}).get("hashed_bytes", 0) for r in results.values()) / 1e9
    summary = {"ts": time.strftime("%FT%T%z"), "mode": a.mode, "gate": a.gate, "verdict": verdict,
               "nodes": {r.get("node", ip): r.get("verdict") for ip, r in results.items()},
               "verified": len(verified), "unknown": len(unknown), "tampered": len(tampered),
               "hashed_gb": round(hashed_gb, 1), "elapsed_s": round(time.time() - t0, 1)}
    detail = {"summary": summary, "results": results}
    acted = None
    lines = []
    for r in tampered + unknown:
        for sev, txt in r.get("findings", []):
            lines.append(f"{r.get('node', '?')} {sev}: {txt}")
    if tampered and not a.no_act:
        reason = f"{a.mode} verify: TAMPERED on {', '.join(r.get('node', '?') for r in tampered)} — " + " | ".join(lines[:6])
        if a.gate:
            with open(LOCK_FILE, "w") as f:
                f.write(json.dumps({"ts": time.strftime("%FT%T%z"), "reason": reason, "gate": True}) + "\n")
            acted = {"gate_refused_start": True}
        else:
            acted = stop_cluster(reason)
        what = "start REFUSED" if a.gate else "STOPPED"
        write_alert("CRITICAL", f"{LABEL} cluster {what} + LOCKED — weight integrity failure ({a.mode}). {reason[:600]}", a.mode)
    elif unknown:
        write_alert("WARN", f"{LABEL} weight guard could not verify {len(unknown)} node(s) ({a.mode}): " + " | ".join(lines[:5])[:600], a.mode)
    detail["acted"] = acted
    if AUDIT_RECEIPT and a.mode == "full" and not a.gate:
        # Advisory, and deliberately after the action above: nothing in this check can delay or prevent it.
        try:
            receipt_problems = check_audit_receipt()
        except Exception as e:
            receipt_problems = [f"check failed ({type(e).__name__}: {e})"]
        summary["audit_receipt"] = "ok" if not receipt_problems else "; ".join(receipt_problems)[:300]
        if receipt_problems and not tampered and not unknown:
            write_alert("WARN", f"{LABEL} weight guard: the structural-audit receipt does not cover the pinned checkpoint: "
                        + "; ".join(receipt_problems)[:500], a.mode)
    tmp = os.path.join(STATE, f"cluster-last-{a.mode}.json.tmp.{os.getpid()}")
    json.dump(detail, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(STATE, f"cluster-last-{a.mode}.json"))
    with open(os.path.join(STATE, "history.jsonl"), "a") as f:
        f.write(json.dumps(summary) + "\n")
    log(json.dumps(summary))
    for ln in lines:
        log("  " + ln)
    if a.gate:
        return 1 if tampered else 0
    return {"VERIFIED": 0, "TAMPERED": 2, "UNKNOWN": 3}[verdict]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:
        log(f"guard crashed: {type(e).__name__}: {e}")
        # a crashed guard must not block a start (gate) — but must be visible
        try:
            os.makedirs(STATE, exist_ok=True)
            write_alert("WARN", f"{LABEL} weight guard crashed: {type(e).__name__}: {e}", "crash")
        except Exception:
            pass
        sys.exit(0 if "--gate" in sys.argv else 3)
