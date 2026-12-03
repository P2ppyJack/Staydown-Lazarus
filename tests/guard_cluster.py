"""A cluster in a temporary directory: stand-ins for ssh, sudo, systemctl, docker and curl on PATH and one
directory per "node". The guard and the verifier run unmodified against it, as subprocesses."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

GUARD_DIR = Path(os.environ.get("LAZARUS_GUARD_DIR", str(Path(__file__).resolve().parent.parent / "guard")))
VERIFY = GUARD_DIR / "lazarus_verify.py"
GUARD = GUARD_DIR / "lazarus_guard.py"
PY = os.environ.get("LAZARUS_GUARD_PYTHON", sys.executable)   # interpreter the guard runs under (default: the test runner's)
UNIT = "model-server.service"
CONTAINER = "model-server"
IMAGE = "server:1"
SHARDS = [f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
RUNTIME_SHARD = SHARDS[3]

SHIMS = {
    "ssh": r'''#!/bin/bash
# ssh [options...] <address> <command>: run the command inside that node's directory
args=("$@"); n=${#args[@]}
addr="${args[$((n-2))]}"; cmd="${args[$((n-1))]}"
node="$FAKE_CLUSTER/$addr"
echo "$addr :: $cmd" >> "$FAKE_CLUSTER/ssh.log"
if [ ! -d "$node" ] || [ -e "$node/DOWN" ]; then echo "ssh: connect to host $addr: No route to host" >&2; exit 255; fi
cd "$node" && FAKE_NODE="$addr" LAZARUS_GUARD_CONFIG="$node/config.json" bash -c "$cmd"
''',
    "sudo": r'''#!/bin/bash
[ "$1" = "-n" ] && shift
exec "$@"
''',
    "systemctl": r'''#!/bin/bash
echo "$*" >> "$FAKE_CLUSTER/systemctl.log"
case "$1" in
  show) [ -e "$FAKE_CLUSTER/SHOW_FAILS" ] && exit 1; cat "$FAKE_CLUSTER/execstart" 2>/dev/null ;;
  stop) echo inactive > "$FAKE_CLUSTER/unit_state"
        for d in "$FAKE_CLUSTER"/node*; do [ -e "$d/STUCK" ] || rm -f "$d/container_running"; done ;;
  is-active) cat "$FAKE_CLUSTER/unit_state"; [ "$(cat "$FAKE_CLUSTER/unit_state")" = active ] ;;
esac
''',
    "docker": r'''#!/bin/bash
node="$FAKE_CLUSTER/$FAKE_NODE"
echo "$FAKE_NODE :: $*" >> "$FAKE_CLUSTER/docker.log"
case "$1" in
  image) [ -e "$node/image_id" ] || { echo "Error: No such image" >&2; exit 1; }; cat "$node/image_id" ;;
  ps) [ -e "$node/DOCKER_DENIED" ] && { echo "permission denied while trying to connect to the Docker daemon" >&2; exit 1; }
      [ -e "$node/container_running" ] && echo 3f2a9c1d7b60 ;;
  kill|rm) rm -f "$node/container_running" "$node/STUCK" ;;
esac
exit 0
''',
    "curl": r'''#!/bin/bash
[ "$(cat "$FAKE_CLUSTER/unit_state")" = active ] || exit 7
printf '{"object":"list","data":[{"id":"served-model"}]}'
''',
}


class Cluster:
    def __init__(self, root: Path, nodes=("nodeA", "nodeB", "nodeC")):
        self.root = root
        self.names = list(nodes)
        self.bin = root / "bin"
        self.bin.mkdir(parents=True)
        for name, body in SHIMS.items():
            path = self.bin / name
            path.write_text(body)
            path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        (root / "unit_state").write_text("active\n")
        for log in ("ssh.log", "systemctl.log", "docker.log"):
            (root / log).write_text("")
        self.guard_root = root / "head" / "root"
        self.guard_root.mkdir(parents=True)
        self.config = root / "head" / "config.json"
        blobs = {name: os.urandom(20000 + 3000 * i) for i, name in enumerate(SHARDS)}
        self.manifest = {"repo": "example/model", "revision": "rev-1", "shards": [
            {"path": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in blobs.items()]}
        (self.guard_root / "manifest.json").write_text(json.dumps(self.manifest))
        self.write_guard_config()
        for name in self.names:
            self.build_node(name, blobs)

    # ---------------------------------------------------------------------------------------------- layout

    def node(self, name: str) -> Path:
        return self.root / name

    def model(self, name: str) -> Path:
        return self.root / name / "model"

    def build_node(self, name: str, blobs: Dict[str, bytes], baseline: bool = True) -> None:
        node = self.node(name)
        (node / "root").mkdir(parents=True)
        (node / "model" / "encoding").mkdir(parents=True)
        (node / "loader" / "abi1").mkdir(parents=True)
        for shard, data in blobs.items():
            (node / "model" / shard).write_bytes(data)
        for rel in ("config.json", "tokenizer.json", "chat_template.jinja", "encoding/encoding.py"):
            (node / "model" / rel).write_text("x" * 100)
        (node / "loader" / "abi1" / "loader.so").write_bytes(b"\x7fELF" + bytes(4000))
        (node / "manifest.json").write_text(json.dumps(self.manifest))
        (node / "image_id").write_text("sha256:" + "ab" * 32 + "\n")
        (node / "container_running").write_text("")
        self.write_node_config(name)
        if baseline:
            assert self.verify(name, "full")["shards_ok"]
            assert self.verify(name, "baseline")["verdict"] == "VERIFIED"

    def write_node_config(self, name: str, **overrides) -> None:
        node = self.node(name)
        verify = {"root": str(node / "root"), "model_dir": str(node / "model"), "manifest": str(node / "manifest.json"),
                  "loader_dir": str(node / "loader"), "image_tag": IMAGE, "docker_cmd": "docker", "rate_mb": 5000,
                  "runtime_shards": RUNTIME_SHARD}
        verify.update(overrides)
        (node / "config.json").write_text(json.dumps({"verify": {k: v for k, v in verify.items() if v is not None}}))

    def write_guard_config(self, **overrides) -> None:
        guard = {"root": str(self.guard_root), "label": "Test", "unit": UNIT, "container": CONTAINER,
                 "readiness_url": "http://127.0.0.1:8000/v1/models", "nodes": list(self.names),
                 "node_labels": {n: n.replace("node", "N-") for n in self.names},
                 "ssh_cmd": "ssh -o BatchMode=yes", "sudo_cmd": "sudo -n", "docker_cmd": "docker",
                 "remote_python": f"{PY} -B", "verifier": str(VERIFY)}
        guard.update(overrides)
        self.config.write_text(json.dumps({"guard": {k: v for k, v in guard.items() if v is not None}}))

    # ------------------------------------------------------------------------------------------------ runs

    def env(self, node: Optional[str] = None) -> Dict[str, str]:
        env = {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}", "FAKE_CLUSTER": str(self.root),
               "HOME": os.environ.get("HOME", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        if node:
            env.update({"FAKE_NODE": node, "LAZARUS_GUARD_CONFIG": str(self.node(node) / "config.json")})
        return env

    def verify_raw(self, name: str, mode: str, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run([PY, "-B", str(VERIFY), "--mode", mode, *extra],
                              env=self.env(name), capture_output=True, text=True, timeout=120)

    def verify(self, name: str, mode: str, *extra: str) -> dict:
        proc = self.verify_raw(name, mode, *extra)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        result["rc"] = proc.returncode
        return result

    def guard(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([PY, "-B", str(GUARD), "--config", str(self.config), *args],
                              env=self.env(), capture_output=True, text=True, timeout=180)

    # ----------------------------------------------------------------------------------------------- state

    def flip(self, name: str, shard: str, offset: int = 1234, keep_mtime: bool = False) -> None:
        path = self.model(name) / shard
        st = path.stat()
        data = bytearray(path.read_bytes())
        data[offset] ^= 0x01
        path.write_bytes(bytes(data))
        if keep_mtime:
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))

    def unit_state(self) -> str:
        return (self.root / "unit_state").read_text().strip()

    def log(self, name: str) -> List[str]:
        return (self.root / f"{name}.log").read_text().splitlines()

    def containers(self) -> Dict[str, bool]:
        return {n: (self.node(n) / "container_running").exists() for n in self.names}

    def state(self, name: str):
        path = self.guard_root / "state" / name
        if not path.exists():
            return None
        text = path.read_text()
        return [json.loads(line) for line in text.splitlines()] if name.endswith(".jsonl") else json.loads(text)

    @property
    def lock(self) -> Path:
        return self.guard_root / "TAMPER-LOCK"
