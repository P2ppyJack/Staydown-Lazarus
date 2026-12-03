#!/usr/bin/env python3
"""Copy checkpoint files off a serving node without touching its page cache (O_DIRECT dd over ssh), hashing
while streaming. A file is kept only if its SHA-256 matches the manifest (shards) or the node's guard
baseline (other files). Files already present and verified are skipped.

Usage:
  fetch_verified.py --host user@node --remote-dir /path/model --manifest manifest.json --baseline baseline.json \
                    --dest ./ckpt [--manifest-sha256 HEX] FILE [FILE...]
Exit 0 only if every requested file is present locally and hash-verified.
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time


def sha256_file(path, bufsize=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--manifest-sha256", default=None, help="pinned SHA-256 of the manifest file itself (off-box trust anchor)")
    ap.add_argument("--dest", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()

    if a.manifest_sha256:
        got = sha256_file(a.manifest)
        if got != a.manifest_sha256:
            print("REFUSED: manifest sha256 %s != pinned %s" % (got, a.manifest_sha256))
            return 3
    manifest = json.load(open(a.manifest))
    expect = {s["path"]: (s["sha256"], s["size"]) for s in manifest["shards"]}
    proto = json.load(open(a.baseline)).get("protocol_sha256", {})
    os.makedirs(a.dest, exist_ok=True)
    rc = 0
    for name in a.files:
        if name in expect:
            want, size = expect[name]
            src = "manifest"
        elif name in proto:
            want, size, src = proto[name], None, "baseline"
        else:
            print("REFUSED %s: no pinned hash in manifest or baseline" % name)
            rc = 2
            continue
        dst = os.path.join(a.dest, name)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isfile(dst) and (size is None or os.path.getsize(dst) == size) and sha256_file(dst) == want:
            print("OK (already verified) %s" % name)
            continue
        remote = os.path.join(a.remote_dir, name)
        # O_DIRECT read on the serving node: nothing is added to (or evicted from) its page cache.
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "Compression=no", a.host,
               "dd if=%s iflag=direct bs=16M status=none" % shlex.quote(remote)]
        t0 = time.time()
        h = hashlib.sha256()
        n = 0
        part = dst + ".part"
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p, open(part, "wb") as out:
            for chunk in iter(lambda: p.stdout.read(4 << 20), b""):
                out.write(chunk)
                h.update(chunk)
                n += len(chunk)
            p.wait()
            ssh_rc = p.returncode
        dt = max(time.time() - t0, 1e-6)
        got = h.hexdigest()
        if ssh_rc != 0 or got != want or (size is not None and n != size):
            print("MISMATCH %s: ssh_rc=%s bytes=%d (want %s) sha256=%s want=%s [%s]" % (name, ssh_rc, n, size, got, want, src))
            os.unlink(part)
            rc = 1
            continue
        os.replace(part, dst)
        print("VERIFIED %s  %d bytes  %.0f s  %.1f MB/s  sha256=%s… [%s]" % (name, n, dt, n / dt / 1e6, got[:16], src))
    return rc


if __name__ == "__main__":
    sys.exit(main())
