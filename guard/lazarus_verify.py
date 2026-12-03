#!/usr/bin/env python3
"""lazarus_verify.py - runs on each serving node and verifies that node's checkpoint files.

Modes (--mode):
  fast      stat every model file against the host baseline (size, inode, mtime, ctime);
            SHA-256 the small non-shard files (config, tokenizer, templates, bundled code);
            SHA-256 the pinned runtime libraries; compare the container image id.
            Any stat drift on a shard escalates to a full SHA-256 of that shard only.
  runtime   fast + full SHA-256 of the shards named in runtime_shards (for example tables the
            server keeps reading from disk, or the shards an edit would target).
  full      fast + full SHA-256 of every shard against the manifest.
  baseline  write the per-host baseline (requires a prior full run in which every shard
            matched the manifest, unless --force).

Verdicts (one JSON object on stdout, and the exit code):
  VERIFIED (0)  every checked item matches.
  TAMPERED (2)  a completed comparison differs: size, SHA-256, missing file, new file in the
                model directory, non-shard file hash, pinned library hash, image id.
  UNKNOWN  (3)  could not establish (read error, baseline missing, file changed while being
                hashed, missing configuration). Unknown is not evidence of tampering.

The manifest is the trust anchor: {"revision": "...", "shards": [{"path", "size", "sha256"}, ...]},
taken from the publisher (for example the hub's per-file SHA-256 at a pinned revision).

Settings: built-in defaults, then the "verify" object of a JSON config file (--config, else
$LAZARUS_GUARD_CONFIG, else config.json next to this script), then the command line. Shards are
read with O_DIRECT where the platform has it, and throttled, so hashing does not disturb the
server's page cache.
"""
import argparse
import hashlib
import json
import mmap
import os
import shlex
import socket
import subprocess
import sys
import time

CHUNK = 8 * 1024 * 1024  # 8 MiB, page-aligned via mmap
O_DIRECT = getattr(os, "O_DIRECT", 0)
HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULTS = {
    "root": "",                # holds baseline-<host>.json and state/ (default: this script's directory)
    "model_dir": "",           # required: the checkpoint directory
    "manifest": "",            # default: <root>/manifest.json
    "loader_dir": "",          # optional: directory of runtime-loaded *.so files to pin
    "image_tag": "",           # optional: container image whose id is pinned
    "docker_cmd": "sudo -n docker",
    "runtime_shards": "",      # comma-separated shard names hashed in runtime mode
    "rate_mb": 700,            # read throttle in MB/s for shard hashing
}


def log(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", file=sys.stderr, flush=True)


def sha256_file(path, rate_mb, expect_size=None):
    """SHA-256 with O_DIRECT (no page-cache pollution) and a bandwidth throttle.
    Returns (hexdigest, size, error). Falls back to buffered reads (dropping the pages again
    where the platform allows) if O_DIRECT is unavailable or refused. Detects the file
    changing underneath (inode/size/mtime)."""
    try:
        st0 = os.stat(path)
    except OSError as e:
        return None, None, f"stat: {e}"
    if expect_size is not None and st0.st_size != expect_size:
        return None, st0.st_size, f"size {st0.st_size} != expected {expect_size}"
    h = hashlib.sha256()
    buf = mmap.mmap(-1, CHUNK)
    direct = bool(O_DIRECT)
    try:
        fd = os.open(path, os.O_RDONLY | O_DIRECT)
    except OSError:
        direct = False
        fd = os.open(path, os.O_RDONLY)
    total = 0
    t0 = time.monotonic()
    budget = max(rate_mb, 1) * 1024 * 1024
    try:
        while True:
            try:
                n = os.readv(fd, [buf])
            except OSError as e:
                if direct and e.errno == 22:  # EINVAL: fall back to buffered
                    os.close(fd)
                    direct = False
                    fd = os.open(path, os.O_RDONLY)
                    os.lseek(fd, total, os.SEEK_SET)
                    continue
                return None, None, f"read@{total}: {e}"
            if n == 0:
                break
            h.update(buf[:n])
            if not direct and hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, total, n, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            total += n
            # throttle: never exceed rate_mb MB/s averaged over the file
            want = total / budget
            elapsed = time.monotonic() - t0
            if want > elapsed:
                time.sleep(want - elapsed)
    finally:
        os.close(fd)
        buf.close()
    st1 = os.stat(path)
    if (st0.st_ino, st0.st_size, st0.st_mtime_ns) != (st1.st_ino, st1.st_size, st1.st_mtime_ns):
        return None, total, "file changed while hashing"
    if total != st0.st_size:
        return None, total, f"short read {total} != {st0.st_size}"
    return h.hexdigest(), total, None


def stat_entry(path):
    st = os.stat(path)
    return {"size": st.st_size, "ino": st.st_ino, "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def walk_files(root):
    out = []
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in (".cache", ".huggingface")]
        for f in fn:
            p = os.path.join(dp, f)
            if os.path.islink(p):
                continue
            out.append(os.path.relpath(p, root))
    return sorted(out)


def docker_image_id(docker_cmd, tag):
    try:
        r = subprocess.run(shlex.split(docker_cmd) + ["image", "inspect", tag, "--format", "{{.Id}}"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            return r.stdout.strip(), None
        return None, (r.stderr or r.stdout).strip()[:200]
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def load_settings(argv):
    """Built-in defaults, then the "verify" object of the config file, then the command line."""
    default_config = os.environ.get("LAZARUS_GUARD_CONFIG") or os.path.join(HERE, "config.json")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=default_config)
    config = pre.parse_known_args(argv)[0].config
    merged = dict(DEFAULTS)
    if os.path.exists(config):
        section = json.load(open(config)).get("verify", {})
        unknown = sorted(set(section) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"unknown verify setting(s) in {config}: {', '.join(unknown)}")
        merged.update(section)
    elif config != os.path.join(HERE, "config.json"):
        raise FileNotFoundError(f"config file not found: {config}")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=config, help="JSON config file")
    ap.add_argument("--mode", choices=["fast", "runtime", "full", "baseline"], required=True)
    for k, v in merged.items():
        ap.add_argument(f"--{k.replace('_', '-')}", default=v)
    ap.add_argument("--force", action="store_true", help="baseline: skip the prior-full-receipt requirement")
    a = ap.parse_args(argv)
    a.root = a.root or HERE
    a.manifest = a.manifest or os.path.join(a.root, "manifest.json")
    return a


def main(argv=None):
    a = load_settings(sys.argv[1:] if argv is None else argv)
    host = socket.gethostname()
    if not a.model_dir:   # an unset path must never read as "the model directory is gone"
        print(json.dumps({"host": host, "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"model_dir is not configured ({a.config})"]]}))
        return 3
    t_start = time.time()
    rate = float(a.rate_mb)
    root = a.root
    os.makedirs(os.path.join(root, "state"), exist_ok=True)
    baseline_path = os.path.join(root, f"baseline-{host}.json")

    findings = []   # (severity, text)  severity in {"TAMPERED","UNKNOWN"}
    checked = {"stat": 0, "hashed_shards": 0, "hashed_bytes": 0, "protocol": 0, "loader": 0}

    # ---- manifest (publisher's SHA-256 per shard, pinned revision) ----
    try:
        manifest = json.load(open(a.manifest))
        shards = {s["path"]: s for s in manifest["shards"]}
        assert shards, "manifest lists no shards"
    except Exception as e:
        print(json.dumps({"host": host, "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"manifest unreadable: {e}"]]}))
        return 3

    model_dir = a.model_dir
    if not os.path.isdir(model_dir):
        print(json.dumps({"host": host, "verdict": "TAMPERED", "findings": [["TAMPERED", f"model dir missing: {model_dir}"]]}))
        return 2
    files = walk_files(model_dir)
    shard_names = set(shards)
    protocol_files = [f for f in files if f not in shard_names]

    # ---- BASELINE mode ----
    if a.mode == "baseline":
        receipt = os.path.join(root, "state", "last-full.json")
        if not a.force:
            try:
                r = json.load(open(receipt))
                # first bootstrap: a full run with every shard matching the manifest counts, even
                # though its verdict is UNKNOWN for lack of a baseline
                assert r.get("mode") == "full" and (r.get("verdict") == "VERIFIED" or r.get("shards_ok"))
            except Exception:
                print(json.dumps({"host": host, "verdict": "UNKNOWN",
                                  "findings": [["UNKNOWN", "baseline refused: no VERIFIED full receipt in state/last-full.json (use --force only after an independent full verify)"]]}))
                return 3
        base = {"host": host, "created": time.strftime("%FT%T%z"), "model_dir": model_dir,
                "manifest_revision": manifest.get("revision"), "files": {}, "protocol_sha256": {},
                "loader_sha256": {}, "image_tag": a.image_tag, "image_id": None}
        for f in files:
            base["files"][f] = stat_entry(os.path.join(model_dir, f))
        for f in protocol_files:
            d, _, err = sha256_file(os.path.join(model_dir, f), rate)
            if err:
                print(json.dumps({"host": host, "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"baseline hash {f}: {err}"]]}))
                return 3
            base["protocol_sha256"][f] = d
        if a.loader_dir and os.path.isdir(a.loader_dir):
            for dp, _, fn in os.walk(a.loader_dir):
                for f in fn:
                    if f.endswith(".so"):
                        p = os.path.join(dp, f)
                        d, _, err = sha256_file(p, rate)
                        base["loader_sha256"][os.path.relpath(p, a.loader_dir)] = d if not err else None
        if a.image_tag:
            base["image_id"], _ = docker_image_id(a.docker_cmd, a.image_tag)
        tmp = baseline_path + ".tmp"
        json.dump(base, open(tmp, "w"), indent=1, sort_keys=True)
        os.replace(tmp, baseline_path)
        print(json.dumps({"host": host, "verdict": "VERIFIED", "mode": "baseline", "baseline": baseline_path,
                          "files": len(base["files"]), "protocol": len(base["protocol_sha256"]),
                          "loader": len(base["loader_sha256"]), "image_id": base["image_id"]}))
        return 0

    # ---- load baseline (fast/runtime/full all use it for stat + protocol + loader + image) ----
    try:
        base = json.load(open(baseline_path))
        if base.get("model_dir") != model_dir or base.get("manifest_revision") != manifest.get("revision"):
            findings.append(["UNKNOWN", f"baseline is for {base.get('model_dir')}@{base.get('manifest_revision')}, not {model_dir}@{manifest.get('revision')}"])
            base = None
    except Exception as e:
        findings.append(["UNKNOWN", f"baseline missing/unreadable ({e}); only manifest checks apply"])
        base = None

    drifted = set()
    # ---- 1. file set + stat vs baseline ----
    if base:
        bfiles = set(base["files"])
        now = set(files)
        for f in sorted(bfiles - now):
            findings.append(["TAMPERED", f"missing file: {f}"])
        for f in sorted(now - bfiles):
            findings.append(["TAMPERED", f"unexpected new file in model dir: {f}"])
        for f in sorted(now & bfiles):
            cur = stat_entry(os.path.join(model_dir, f))
            checked["stat"] += 1
            ref = base["files"][f]
            if cur["size"] != ref["size"]:
                findings.append(["TAMPERED", f"size changed: {f} {ref['size']} -> {cur['size']}"])
            elif cur != ref:
                drifted.add(f)   # metadata moved: decide by content hash below
    # manifest sizes are authoritative regardless of baseline
    for name, s in shards.items():
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            if not any(name in t for _, t in findings):
                findings.append(["TAMPERED", f"missing shard: {name}"])
            continue
        sz = os.stat(p).st_size
        if sz != s["size"]:
            findings.append(["TAMPERED", f"shard size {name}: {sz} != manifest {s['size']}"])

    # ---- 2. protocol files: always full hash (small) ----
    for f in protocol_files:
        d, _, err = sha256_file(os.path.join(model_dir, f), rate)
        checked["protocol"] += 1
        if err:
            findings.append(["UNKNOWN", f"protocol hash {f}: {err}"])
        elif base and f in base["protocol_sha256"] and base["protocol_sha256"][f] != d:
            findings.append(["TAMPERED", f"protocol file content changed: {f}"])
        drifted.discard(f)

    # ---- 3. which shards to hash ----
    to_hash = set()
    if a.mode == "full":
        to_hash = set(shards)
    elif a.mode == "runtime":
        to_hash = {s.strip() for s in str(a.runtime_shards).split(",") if s.strip()}
        for name in sorted(to_hash - set(shards)):
            findings.append(["UNKNOWN", f"runtime shard is not in the manifest: {name}"])
        to_hash &= set(shards)
    to_hash |= {f for f in drifted if f in shards}   # stat drift -> targeted hash
    metadata_only = []
    for name in sorted(to_hash, key=lambda n: shards[n]["size"]):
        p = os.path.join(model_dir, name)
        if not os.path.exists(p):
            continue
        d, n, err = sha256_file(p, rate, expect_size=shards[name]["size"])
        if err:
            findings.append(["UNKNOWN" if "changed while" in err or "read@" in err else "TAMPERED",
                             f"{name}: {err}"])
            continue
        checked["hashed_shards"] += 1
        checked["hashed_bytes"] += n
        if d != shards[name]["sha256"]:
            findings.append(["TAMPERED", f"SHA-256 MISMATCH {name}: got {d[:16]}… expected {shards[name]['sha256'][:16]}…"])
        elif name in drifted:
            metadata_only.append(name)
            log(f"stat drift on {name} but SHA-256 matches manifest (metadata-only change)")

    # ---- 4. pinned libraries + image id vs baseline ----
    if base:
        for rel, ref in base.get("loader_sha256", {}).items():
            p = os.path.join(a.loader_dir, rel)
            if not os.path.exists(p):
                findings.append(["TAMPERED", f"pinned library missing: {rel}"])
                continue
            d, _, err = sha256_file(p, rate)
            checked["loader"] += 1
            if err:
                findings.append(["UNKNOWN", f"pinned library hash {rel}: {err}"])
            elif ref and d != ref:
                findings.append(["TAMPERED", f"pinned library changed: {rel}"])
        cur_id, ierr = docker_image_id(a.docker_cmd, a.image_tag) if a.image_tag else (None, None)
        if ierr:
            findings.append(["UNKNOWN", f"image id unreadable: {ierr}"])
        elif a.image_tag and base.get("image_id") and cur_id != base["image_id"]:
            findings.append(["TAMPERED", f"image id for {a.image_tag} changed: {base['image_id'][:19]} -> {cur_id[:19]}"])

    verdict = "VERIFIED"
    if any(s == "TAMPERED" for s, _ in findings):
        verdict = "TAMPERED"
    elif any(s == "UNKNOWN" for s, _ in findings):
        verdict = "UNKNOWN"
    result = {"host": host, "mode": a.mode, "verdict": verdict, "findings": findings, "checked": checked,
              "shards_ok": (a.mode == "full" and checked["hashed_shards"] == len(shards) and not any(s == "TAMPERED" for s, _ in findings)),
              "drifted_metadata_only": metadata_only,
              "manifest_revision": manifest.get("revision"), "started": t_start, "elapsed_s": round(time.time() - t_start, 1)}
    tmp = os.path.join(root, "state", f"last-{a.mode}.json.tmp")
    json.dump(result, open(tmp, "w"))
    os.replace(tmp, os.path.join(root, "state", f"last-{a.mode}.json"))
    print(json.dumps(result))
    return {"VERIFIED": 0, "TAMPERED": 2, "UNKNOWN": 3}[verdict]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # never crash silently: an exception is UNKNOWN, not tamper
        print(json.dumps({"host": socket.gethostname(), "verdict": "UNKNOWN", "findings": [["UNKNOWN", f"verifier crashed: {type(e).__name__}: {e}"]]}))
        sys.exit(3)
