"""Tests for tools/: the manifest builder against a local stand-in for the Hub API, and the verified fetch
against a stand-in ssh. No network and no remote host are used."""
from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

TOOLS = Path(os.environ.get("LAZARUS_TOOLS_DIR", str(Path(__file__).resolve().parent.parent / "tools")))
COMMIT = "c0ffee" + "0" * 34
SHA = {name: hashlib.sha256(name.encode()).hexdigest() for name in ("a", "b", "c", "tok")}


def load(name):
    spec = importlib.util.spec_from_file_location(f"tools_{name}", TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------------------ make_manifest


class Hub(http.server.BaseHTTPRequestHandler):
    pages = []          # list of lists of tree entries
    commit = COMMIT
    seen = []           # (path, authorization header)

    def log_message(self, *args):
        pass

    def do_GET(self):
        type(self).seen.append((self.path, self.headers.get("Authorization")))
        link = None
        if self.path.startswith("/api/models/org/model/revision/"):
            body = {"sha": self.commit} if self.commit else {"error": "not found"}
        elif self.path.startswith(f"/api/models/org/model/tree/{COMMIT}"):
            page = int(self.path.split("cursor=")[1]) if "cursor=" in self.path else 0
            body = self.pages[page]
            if page + 1 < len(self.pages):
                host = self.headers["Host"]
                link = f'<http://{host}/api/models/org/model/tree/{COMMIT}?recursive=true&cursor={page + 1}>; rel="next"'
        else:
            self.send_error(404)
            return
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        if link:
            self.send_header("Link", link)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def lfs(path, key, size):
    return {"type": "file", "path": path, "oid": "gitblob", "lfs": {"oid": SHA[key], "size": size}}


@pytest.fixture()
def hub(monkeypatch):
    Hub.commit, Hub.seen = COMMIT, []
    Hub.pages = [
        [lfs("model-00002-of-00003.safetensors", "b", 222), {"type": "directory", "path": "inference"},
         {"type": "file", "path": "config.json", "oid": "gitblob"}, lfs("tokenizer.model", "tok", 9)],
        [lfs("model-00001-of-00003.safetensors", "a", 111), lfs("extra/model-00003-of-00003.safetensors", "c", 333)],
    ]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    module = load("make_manifest")
    monkeypatch.setattr(module, "HUB", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    yield module
    server.shutdown()
    server.server_close()


def test_manifest_records_the_commit_and_the_publisher_digests(hub, tmp_path, capsys):
    out = tmp_path / "manifest.json"
    assert hub.main(["org/model", "main", "--out", str(out)]) == 0
    manifest = json.loads(out.read_text())
    assert manifest["repo"] == "org/model" and manifest["revision"] == COMMIT        # the branch name is not stored
    assert manifest["shards"] == [
        {"path": "extra/model-00003-of-00003.safetensors", "size": 333, "sha256": SHA["c"]},
        {"path": "model-00001-of-00003.safetensors", "size": 111, "sha256": SHA["a"]},
        {"path": "model-00002-of-00003.safetensors", "size": 222, "sha256": SHA["b"]},
    ]
    printed = capsys.readouterr().out
    assert hashlib.sha256(out.read_bytes()).hexdigest() in printed and "3 shard(s), 666 bytes" in printed
    assert sum("/tree/" in path for path, _ in Hub.seen) == 2                          # the second page was followed
    assert all(auth is None for _, auth in Hub.seen)


def test_manifest_sends_a_token_only_when_one_is_set(hub, tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "secret-value")
    assert hub.main(["org/model", COMMIT, "--out", str(tmp_path / "m.json"), "--token-env", "MY_TOKEN"]) == 0
    assert {auth for _, auth in Hub.seen} == {"Bearer secret-value"}


def test_manifest_refuses_what_it_cannot_pin(hub, tmp_path):
    out = tmp_path / "m.json"
    with pytest.raises(SystemExit, match="no file matches"):
        hub.main(["org/model", "main", "--out", str(out), "--pattern", "*.gguf"])
    with pytest.raises(SystemExit, match="lists no SHA-256"):
        hub.main(["org/model", "main", "--out", str(out), "--pattern", "config.json"])
    Hub.pages[0][0]["lfs"]["oid"] = "not-a-digest"
    with pytest.raises(SystemExit, match="lists no SHA-256"):
        hub.main(["org/model", "main", "--out", str(out)])
    Hub.commit = None
    with pytest.raises(SystemExit, match="could not resolve"):
        hub.main(["org/model", "main", "--out", str(out)])
    assert not out.exists()


# ----------------------------------------------------------------------------------------- fetch_verified

FAKE_SSH = r'''#!/bin/bash
# stand-in for: ssh [options] <host> "dd if=<path> iflag=direct bs=16M status=none"
cmd="${*: -1}"
echo "$cmd" >> "$FAKE_SSH_LOG"
[ -e "$FAKE_SSH_DOWN" ] && { echo "ssh: connect to host: No route to host" >&2; exit 255; }
path=$(printf '%s' "$cmd" | sed -E 's/^dd if=//; s/ iflag=direct.*$//')
eval "path=$path"
cat "$path"
'''


class Remote:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.model = tmp / "node" / "model dir"            # a space in the path exercises the quoting
        (self.model / "inference").mkdir(parents=True)
        self.files = {"model-00001-of-00002.safetensors": os.urandom(70000), "model-00002-of-00002.safetensors": os.urandom(50000),
                      "config.json": b'{"a": 1}', "inference/model.py": b"x = 1\n", "notes.txt": b"unpinned"}
        for rel, data in self.files.items():
            (self.model / rel).write_bytes(data)
        digest = lambda rel: hashlib.sha256(self.files[rel]).hexdigest()  # noqa: E731
        self.manifest = tmp / "manifest.json"
        self.manifest.write_text(json.dumps({"revision": "r", "shards": [
            {"path": rel, "size": len(self.files[rel]), "sha256": digest(rel)} for rel in self.files if rel.endswith(".safetensors")]}))
        self.baseline = tmp / "baseline.json"
        self.baseline.write_text(json.dumps({"protocol_sha256": {rel: digest(rel) for rel in ("config.json", "inference/model.py")}}))
        self.dest = tmp / "dest"
        self.bin = tmp / "bin"
        self.bin.mkdir()
        shim = self.bin / "ssh"
        shim.write_text(FAKE_SSH)
        shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
        self.log = tmp / "ssh.log"
        self.log.write_text("")

    def fetch(self, *files, pin=None):
        env = {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "FAKE_SSH_LOG": str(self.log),
               "FAKE_SSH_DOWN": str(self.tmp / "DOWN"), "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [sys.executable, "-B", str(TOOLS / "fetch_verified.py"), "--host", "user@node", "--remote-dir", str(self.model),
               "--manifest", str(self.manifest), "--baseline", str(self.baseline), "--dest", str(self.dest)]
        if pin:
            cmd += ["--manifest-sha256", pin]
        return subprocess.run(cmd + list(files), env=env, capture_output=True, text=True, timeout=120)

    def calls(self):
        return self.log.read_text().splitlines()

    def kept(self):
        return sorted(str(p.relative_to(self.dest)) for p in self.dest.rglob("*") if p.is_file()) if self.dest.exists() else []


@pytest.fixture()
def remote(tmp_path):
    return Remote(tmp_path)


def test_fetch_keeps_only_what_matches_a_pinned_digest(remote):
    wanted = ["model-00001-of-00002.safetensors", "config.json", "inference/model.py"]
    first = remote.fetch(*wanted, pin=hashlib.sha256(remote.manifest.read_bytes()).hexdigest())
    assert first.returncode == 0, first.stdout + first.stderr
    assert remote.kept() == sorted(wanted) and first.stdout.count("VERIFIED") == 3
    assert all((remote.dest / rel).read_bytes() == remote.files[rel] for rel in wanted)
    assert len(remote.calls()) == 3 and all("iflag=direct" in call for call in remote.calls())
    again = remote.fetch(*wanted)
    assert again.returncode == 0 and again.stdout.count("OK (already verified)") == 3 and len(remote.calls()) == 3


def test_fetch_discards_a_file_whose_bytes_differ(remote):
    shard = "model-00002-of-00002.safetensors"
    data = bytearray(remote.files[shard])
    data[31000] ^= 0x01                                           # same size, one bit
    (remote.model / shard).write_bytes(bytes(data))
    proc = remote.fetch(shard, "config.json")
    assert proc.returncode == 1 and f"MISMATCH {shard}" in proc.stdout and "VERIFIED config.json" in proc.stdout
    assert remote.kept() == ["config.json"]                       # neither the shard nor a partial file remains
    (remote.model / "config.json").write_bytes(b'{"a": 2}')
    (remote.dest / "config.json").write_bytes(b'{"a": 2}')        # a local copy that no longer matches is fetched again
    proc = remote.fetch("config.json")
    assert proc.returncode == 1 and remote.kept() == ["config.json"] and "already verified" not in proc.stdout


def test_fetch_refuses_without_a_pin_or_with_a_wrong_manifest(remote):
    proc = remote.fetch("notes.txt")
    assert proc.returncode == 2 and "REFUSED notes.txt" in proc.stdout and remote.calls() == [] and remote.kept() == []
    proc = remote.fetch("config.json", pin="0" * 64)
    assert proc.returncode == 3 and "REFUSED: manifest sha256" in proc.stdout and remote.calls() == [] and remote.kept() == []


def test_fetch_reports_an_unreachable_node(remote):
    (remote.tmp / "DOWN").write_text("")
    proc = remote.fetch("config.json")
    assert proc.returncode == 1 and "MISMATCH config.json: ssh_rc=255" in proc.stdout and remote.kept() == []
