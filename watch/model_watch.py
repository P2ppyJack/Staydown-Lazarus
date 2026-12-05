#!/usr/bin/env python3
"""Check new and changed model files for a Lazarus-style edit on a schedule, and say so when one is found.

    python watch/model_watch.py tick --home DIR        one pass (what the scheduler runs)
    python watch/model_watch.py status --home DIR      what is known about every watched model

What a pass does
  1. Lists the models in the watched folders with the sweep tool's own rules (tools/scan_models.py).
  2. Skips every model whose files have the same size, times and inode as last time.
  3. Waits for a model that changed in the last 15 minutes, so a download is not read half way.
  4. Hashes the files of the others (SHA-256). A result already stored for that content is reused.
  5. Otherwise runs the sweep tool on a folder of links to exactly those files, so the scanner can read nothing that
     was not hashed, and compares the scanner's own hashes of what it read with these.
  6. Stores the result under the content hash and sends one message for FAIL or CAUTION, and one for a new model
     that could not be checked.

What it will not do
  - Write, move or delete anything in the watched folders, or block anything: it only reports.
  - Count an unread model as checked. A model that cannot be read is NOT CHECKED, with the reason.
  - Trust the scanner blindly. The scanner files are compared with the hashes taken at install on every pass, and
    before any model is scanned the scanner has to give PASS for its clean test model and FAIL for its edited one.
    When that fails nothing is scanned or recorded, and one message says the check is not running.

Everything it keeps is in one folder, its home (--home, else $LAZARUS_WATCH_HOME, else ~/.lazarus-model-watch):
config.json, state.json, reports/, engine/, watch.log.

Exit code of a pass: 0, or 4 when something stopped the check from covering everything (the message and watch.log say
what), or 70 after an unexpected error. Standard library only; Linux and macOS.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

SEMANTICS = 1               # raise when the meaning of a stored result changes (what is hashed, what the scanner is shown)
ENGINE_FILES = ("tools/scan_models.py", "scanner/gate_moe_swiglu.py")      # what a result depends on: these two decide the engine id
CARRIED = ("watch/model_watch.py",)                                         # installed beside them: the copy a scheduler runs
LOCK_NAME = ".pass.lock"
CRASH_MARKER = "CRASHED.json"
PARTIAL = (".part", ".incomplete", ".tmp", ".download", ".downloading", ".crdownload")
NOT_CHECKING = "Lazarus model watch is not checking models: "
TIMEOUT_WORDS = "the check did not finish in"
PASS_MEANS = "A PASS covers one known kind of edit in the layers that were checked; it is not proof that a model is safe."
DEFAULTS = {
    "roots": [],
    "scanner_python": "",       # the Python that has the scanner's packages (torch, safetensors, gguf, tokenizers); empty: the one running the watch
    "notify_command": [],       # program and arguments; the message arrives on its standard input
    "notify_timeout_s": 60,
    "message_prefix": "",       # goes in front of every message
    "settle_minutes": 15,       # a model is looked at once nothing about it has changed for this long
    "max_wait_hours": 6,        # ... or once it has been waiting this long, quiet or not
    "give_up_hours": 24,        # after this long without a usable result it is recorded as NOT CHECKED
    "budget_minutes": 25,       # a pass starts no new model after this long; the next pass continues
    "hard_stop_s": 2200,        # no scan is left running past this many seconds into a pass
    "scan_timeout_base_s": 180,
    "scan_timeout_s_per_gb": 10,
    "canary_recheck_s": 120,    # a scanner failure this long after the last self-check triggers another one
    "notify_not_checked": True,
    "schedule_words": "on every scheduled pass",
}
PROBE = (
    "import importlib.metadata as m, json, sys\n"
    "def v(p):\n"
    "    try:\n"
    "        return m.version(p)\n"
    "    except Exception:\n"
    "        return None\n"
    "print(json.dumps({'python': sys.version.split()[0], **{p: v(p) for p in ('torch', 'numpy', 'safetensors', 'gguf', 'tokenizers')}}))\n"
)


_echo = False               # log lines also go to standard error: on a terminal, or with --verbose


class Broken(Exception):
    """The check itself cannot be relied on right now. Nothing is scanned or recorded."""


def default_home() -> Path:
    return Path(os.environ.get("LAZARUS_WATCH_HOME") or "~/.lazarus-model-watch")


def iso(ts: float | None = None) -> str:
    return dt.datetime.fromtimestamp(time.time() if ts is None else ts).astimezone().isoformat(timespec="seconds")


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def digest_of(value) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def log(home: Path, msg: str) -> None:
    line = f"{dt.datetime.now().astimezone():%Y-%m-%d %H:%M:%S %Z} {msg}"
    if _echo:
        print(line, file=sys.stderr)
    try:
        path = Path(home) / "watch.log"
        if path.exists() and path.stat().st_size > 512 * 1024:
            os.replace(path, Path(home) / "watch.log.1")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        print(f"(could not write the log: {exc})", file=sys.stderr)


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def sha256_file(path) -> tuple:
    digest, buf, size = hashlib.sha256(), bytearray(8 << 20), 0
    view = memoryview(buf)
    with open(path, "rb", buffering=0) as fh:
        while True:
            got = fh.readinto(buf)
            if not got:
                break
            digest.update(view[:got])
            size += got
    return size, digest.hexdigest()


def take_lock(home: Path):
    """The lock that lets one pass run at a time, or None while another process holds it. Closing the handle frees it."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    handle = open(home / LOCK_NAME, "a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


# ------------------------------------------------------------------------------------------------ configuration, state


def load_cfg(home: Path, text: str | None = None) -> dict:
    """The settings: DEFAULTS with config.json on top. A setting the watch does not know, or one of the wrong kind,
    is an error and not a default: a misspelt notify_command would otherwise mean no message, without a word."""
    given = json.loads((Path(home) / "config.json").read_text(encoding="utf-8") if text is None else text)
    if not isinstance(given, dict):
        raise ValueError("config.json has to hold one object of settings")
    given = {key: value for key, value in given.items() if not key.startswith("_")}       # _anything is a note
    for key, value in given.items():
        if key not in DEFAULTS:
            raise ValueError(f"unknown setting {key!r} (the settings are: {', '.join(DEFAULTS)})")
        want = DEFAULTS[key]
        if isinstance(want, list):
            if not isinstance(value, list):
                raise ValueError(f"{key} has to be a list" + (": the program, then each of its arguments" if key == "notify_command" else ""))
        elif isinstance(want, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key} has to be true or false")
        elif isinstance(want, (int, float)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} has to be a number")
        elif not isinstance(value, str):
            raise ValueError(f"{key} has to be text")
    cfg = dict(DEFAULTS, **given)
    if not all(isinstance(root, dict) and isinstance(root.get("path"), str) and root["path"] for root in cfg["roots"]):
        raise ValueError('every entry of roots needs a path: {"path": "/folder/of/models", "label": "what to call it"}')
    if not all(isinstance(part, str) for part in cfg["notify_command"]):
        raise ValueError("notify_command has to be a list of texts: the program, then each of its arguments")
    cfg["roots"] = [{"path": os.path.expanduser(r["path"]), "label": r.get("label") or Path(r["path"]).name} for r in cfg["roots"]]
    cfg["scanner_python"] = os.path.expanduser(cfg["scanner_python"]) or sys.executable
    return cfg


def new_state() -> dict:
    return {"schema": 1, "engine": {}, "env": {}, "models": {}, "results": {}, "alerts": {}, "problems": {}, "first_pass_done_at": None,
            "summary_owed": False, "recovery_owed": 0, "last_tick": {}}


def load_state(home: Path):
    """(state, name of an unreadable state file that was set aside or "")."""
    path = home / "state.json"
    if not path.exists():
        return new_state(), ""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state, dict) or not all(isinstance(state.get(k), dict) for k in ("models", "results", "alerts")):
            raise ValueError("not a state file")
        return dict(new_state(), **state), ""
    except (OSError, ValueError) as exc:
        aside = path.with_name(f"state.json.unreadable-{time.strftime('%Y%m%d-%H%M%S')}")
        os.replace(path, aside)
        log(home, f"state.json could not be used ({exc}); set aside as {aside.name}")
        return new_state(), aside.name


def save_state(home: Path, state: dict) -> None:
    write_atomic(home / "state.json", json.dumps(state, indent=1, sort_keys=True) + "\n")


# ------------------------------------------------------------------------------------------------------------- engine


def install_engine(home: Path, src: Path, label: str, build_canary, commit: str | None = None) -> dict:
    """Copy the sweep tool, the scanner and this watch from `src` into engine/<label>, add a clean and an edited
    test model (`build_canary(folder)` writes canary/clean and canary/edited), and make it the engine in use once
    the sweep tool has given PASS for the first and FAIL for the second. An installed engine is never overwritten.

    The engine id comes from the sweep tool and the scanner alone, so a later version of the watch with the same
    scanner keeps every stored result."""
    home, src = Path(home), Path(src)
    final, work = home / "engine" / label, home / "engine" / f".{label}.new"
    if final.exists():
        raise SystemExit(f"engine {label} is already installed; an installed engine is never overwritten")
    shutil.rmtree(work, ignore_errors=True)
    for rel in ENGINE_FILES + CARRIED:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, work / rel)
    ident = digest_of([SEMANTICS] + [[rel, sha256_file(work / rel)[1]] for rel in ENGINE_FILES])[:16]
    build_canary(work / "canary")
    files = {str(p.relative_to(work)): sha256_file(p)[1] for p in sorted(work.rglob("*")) if p.is_file()}
    manifest = {"label": label, "commit": commit, "id": ident, "semantics": SEMANTICS, "installed_at": iso(), "files": files}
    (work / "ENGINE.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    ok, detail = canary_check(load_cfg(home), dict(manifest, dir=str(work)))
    if not ok:
        shutil.rmtree(work, ignore_errors=True)
        raise SystemExit(f"engine {label} not installed: {detail}")
    os.replace(work, final)
    use_engine(home, label)
    log(home, f"engine {label} installed (id {ident}, commit {commit})")
    return dict(manifest, dir=str(final))


def use_engine(home: Path, label: str) -> None:
    """Point engine/current at an installed engine."""
    link, tmp = Path(home) / "engine" / "current", Path(home) / "engine" / f".current.{os.getpid()}"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(label, tmp)
    os.replace(tmp, link)


def load_engine(home: Path) -> dict:
    label = os.readlink(Path(home) / "engine" / "current")
    if os.sep in label or label.startswith("."):
        raise ValueError("engine/current does not name an installed engine")
    folder = Path(home) / "engine" / label
    return dict(json.loads((folder / "ENGINE.json").read_text(encoding="utf-8")), dir=str(folder))


def verify_engine(engine: dict) -> str:
    """"" when the engine folder holds exactly the files that were installed, else what is wrong."""
    folder = Path(engine["dir"])
    for rel, want in engine["files"].items():
        try:
            if sha256_file(folder / rel)[1] != want:
                return f"{rel} differs from what was installed"
        except OSError as exc:
            return f"{rel} cannot be read ({exc.strerror or exc})"
    extra = sorted(str(p.relative_to(folder)) for p in folder.rglob("*")
                   if p.is_file() and str(p.relative_to(folder)) not in engine["files"] and p.name != "ENGINE.json")
    return f"{extra[0]} was not there when the engine was installed" if extra else ""


def load_tool(engine_dir):
    """The engine's sweep tool as a module (standard library only), for its rules on what counts as one model."""
    path = Path(engine_dir) / "tools" / "scan_models.py"
    name = "model_watch_engine_tool_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    if name not in sys.modules:
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def probe_env(cfg: dict):
    """Versions of the scanner's Python and the packages it reads models with, or None when that Python cannot run."""
    try:
        r = subprocess.run([cfg["scanner_python"], "-B", "-c", PROBE], capture_output=True, text=True, timeout=60)
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


_child = None


def _stop_child() -> None:
    child = _child
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGKILL)      # the sweep tool and the scanner it started
        except (ProcessLookupError, PermissionError):
            pass


def run_sweep(cfg: dict, engine_dir, target: Path, device: str | None = None, timeout: float = 600.0):
    """Run the engine's sweep tool on `target`. Returns (rows or None, why not, {model name: the scanner's report})."""
    global _child
    out = Path(tempfile.mkdtemp(prefix="model-watch-out-"))
    cmd = [sys.executable, "-B", str(Path(engine_dir) / "tools" / "scan_models.py"), str(target), "--json-out", str(out / "sweep.json"),
           "--reports-dir", str(out / "reports"), "--hash-inputs", "--python", cfg["scanner_python"]]
    if device:
        cmd += ["--device", device]
    try:
        _child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            stdout, stderr = _child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _stop_child()
            _child.communicate()
            return None, f"{TIMEOUT_WORDS} {timeout:.0f} s", {}
        if not (out / "sweep.json").is_file():
            tail = (stderr or stdout or "").strip().splitlines()[-1:]
            return None, f"the sweep tool wrote no result (exit {_child.returncode}): {tail[0][:200] if tail else 'no output'}", {}
        rows = json.loads((out / "sweep.json").read_text(encoding="utf-8"))["models"]
        reports = {r["model"]: json.loads(Path(r["report"]).read_text(encoding="utf-8")) for r in rows if r.get("report")}
        return rows, "", reports
    finally:
        _stop_child()
        _child = None
        shutil.rmtree(out, ignore_errors=True)


def canary_check(cfg: dict, engine: dict):
    """The engine has to tell its own clean test model from its edited one before any of its results count."""
    rows, why, _ = run_sweep(cfg, engine["dir"], Path(engine["dir"]) / "canary", timeout=180.0)
    if rows is None:
        return False, f"the scanner's self-check did not run ({why})"
    got = {r["model"]: r["result"] for r in rows}
    want = {"clean": "PASS", "edited": "FAIL"}
    return got == want, "" if got == want else f"the scanner's self-check gave {got}, expected {want}"


# ---------------------------------------------------------------------------------------------------- watched folders


def root_issues(root: str, skip_dirs) -> tuple:
    """(whether the folder cannot be walked at all, what could not be read). The sweep tool's own walk skips what
    it cannot list without saying so, so the same folders are listed here first with the errors kept."""
    try:
        os.listdir(root)
    except OSError as exc:
        return True, [f"{root}: {exc.strerror or exc}"]
    issues, looped, idents = [], False, {}
    for dirpath, dirnames, _ in os.walk(root, followlinks=True, onerror=lambda exc: issues.append(f"{exc.filename}: {exc.strerror or exc}")):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs and not d.startswith(".")]
        try:
            st = os.stat(dirpath)
        except OSError as exc:
            issues.append(f"{dirpath}: {exc.strerror or exc}")
            dirnames[:] = []
            continue
        me, up = (st.st_dev, st.st_ino), os.path.dirname(dirpath)
        while len(up) >= len(root) and idents.get(up) != me:
            up = os.path.dirname(up)
        if len(up) >= len(root):                      # this folder is one of its own parents: a link that loops
            issues.append(f"{dirpath}: a link points back into a folder above it")
            looped, dirnames[:] = True, []
            continue
        idents[dirpath] = me
    return looped, issues


# ----------------------------------------------------------------------------------------------------- Ollama stores

OLLAMA_LAYER = "application/vnd.ollama.image."
OLLAMA_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")


class Entry:
    """One model the sweep tool would not find by walking a folder. The watch names its files itself."""

    def __init__(self, name: str, path: Path, shown: dict, reason: str | None = None, also=()):
        self.name, self.path, self.shown = name, Path(path), shown        # shown: {the name the scanner is shown: the file}
        self.files, self.unreadable = list(shown.values()), None
        self.reason = reason                  # set when this check does not read it
        self.kind = "other" if reason else "ollama"
        self.also = list(also)                # files whose change counts as a change of this model


def ollama_dir(path: str):
    """The Ollama store at `path`, or in its `models` folder, or None when neither is one."""
    for folder in (Path(path), Path(path) / "models"):
        if (folder / "manifests").is_dir() and (folder / "blobs").is_dir():
            return folder
    return None


def ollama_name(parts) -> str:
    """A manifest path the way Ollama shows the model: the default registry and namespace are left out."""
    *repo, tag = parts
    if repo[:1] == ["registry.ollama.ai"]:
        repo = repo[2:] if repo[1:2] == ["library"] else repo[1:]
    return f"{'/'.join(repo)}:{tag}" if repo else tag


def ollama_models(store: Path):
    """(the models an Ollama store holds, what could not be read).

    Ollama keeps every file as blobs/sha256-<hex> without a suffix; a manifest per model name lists the blobs that
    belong to it. The weights are the `model` layer, a GGUF file. Nothing in the store is written or linked to: the
    scanner is shown the blob under the name model.gguf in the temporary folder of links every scan uses.
    Two names for the same weights are one model. What this check does not read is returned with the reason, so it
    is recorded as NOT CHECKED: an adapter layer, a model stored as separate tensors, weights that are not a GGUF
    file, and a name with no weights on this machine. Image projector layers are left out, as mmproj files are.
    """
    store, issues, found, manifests = Path(store), [], {}, []
    for dirpath, dirnames, filenames in os.walk(store / "manifests", onerror=lambda exc: issues.append(f"{exc.filename}: {exc.strerror or exc}")):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        manifests += [Path(dirpath) / f for f in sorted(filenames) if not f.startswith(".")]

    def add(key: Path, name: str, shown_as: str, manifest: Path, reason: str | None = None) -> None:
        entry = found.setdefault(str(key), {"names": [], "shown": {shown_as: key}, "reason": reason, "also": []})
        entry["names"].append(name)
        entry["also"].append(manifest)

    for manifest in manifests:
        name = ollama_name(manifest.relative_to(store / "manifests").parts)
        try:
            layers = [(str(layer["mediaType"]), str(layer["digest"])) for layer in json.loads(manifest.read_text(encoding="utf-8"))["layers"]]
            bad = [digest for _, digest in layers if not OLLAMA_DIGEST.match(digest)]
            if bad:
                raise ValueError(f"it names a file as {bad[0][:80]!r}, which is not a SHA-256 digest")
            weights = [store / "blobs" / digest.replace(":", "-") for kind, digest in layers if kind == OLLAMA_LAYER + "model"]
            adapters = [store / "blobs" / digest.replace(":", "-") for kind, digest in layers if kind == OLLAMA_LAYER + "adapter"]
            magic = {}
            for blob in weights:
                with open(blob, "rb") as fh:
                    magic[blob] = fh.read(4)
            for blob in adapters:
                os.stat(blob)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(f"{manifest}: {exc.strerror + ': ' + str(exc.filename) if isinstance(exc, OSError) and exc.strerror else exc}"[:300])
            continue
        for blob in weights:
            if magic[blob] == b"GGUF":
                add(blob, name, "model.gguf", manifest)
            else:
                add(blob, name, "model.bin", manifest, "its weights are not a GGUF file, the only kind this check reads in an Ollama store")
        for blob in adapters:
            add(blob, f"{name} adapter", "adapter.bin", manifest, "an adapter is added to the weights when the model loads, and this check does not read adapters")
        if not weights:
            kinds = {kind for kind, _ in layers}
            add(manifest, name, "manifest.json", manifest, "it is stored as separate tensors, which this check does not read" if OLLAMA_LAYER + "tensor" in kinds
                else "no weights are stored on this machine under this name")
    models = []
    for key, entry in found.items():
        names = sorted(entry["names"])
        shown = names[0] + (f" (also {', '.join(names[1:])})" if len(names) > 1 else "")
        models.append(Entry(shown, Path(key), entry["shown"], entry["reason"], entry["also"]))
    return sorted(models, key=lambda m: m.name), issues


# --------------------------------------------------------------------------------------------------------- one model


def file_set(model) -> list:
    """(the name the scanner is shown, the file) for every file that makes up one model: the parts of a GGUF model,
    what sits directly in a weights folder, or what an Ollama manifest names."""
    shown = getattr(model, "shown", None)
    if shown is not None:
        return sorted(shown.items())
    if model.files:
        return sorted((Path(f).name, Path(f)) for f in model.files)
    return sorted((p.name, p) for p in Path(model.path).iterdir() if p.is_file() and not p.name.startswith(".") and not p.name.endswith(PARTIAL))


def stat_sig(files) -> str:
    rows = []
    for name, path in files:
        st = os.stat(path)
        rows.append([name, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino])
    return digest_of(rows)


def hash_files(files):
    hashed = {name: list(sha256_file(path)) for name, path in files}
    return digest_of(sorted([name, size, digest] for name, (size, digest) in hashed.items())), hashed


def hashes_agree(report: dict | None, hashed: dict) -> str:
    seen = (report or {}).get("input_files")
    if not isinstance(seen, dict) or not seen:
        return "the scanner did not record what it read"
    required = {name for name in hashed if name.endswith((".gguf", ".safetensors"))}
    omitted = required - {Path(name).name for name in seen}
    if omitted:
        return f"the scanner did not record reading weight file {sorted(omitted)[0]}"
    for name, meta in seen.items():
        mine = hashed.get(Path(name).name)
        if mine is None or mine[0] != meta.get("size") or mine[1] != meta.get("sha256"):
            return f"the scanner read {name} with other bytes than the ones that were hashed"
    return ""


def newest_change(model, files) -> float:
    """When anything about the model last changed: its files, its folder, or a download still running beside it."""
    newest = 0.0

    def seen(st) -> None:
        nonlocal newest
        newest = max(newest, st.st_mtime, st.st_ctime)

    for _, path in files:
        seen(os.stat(path))
    also = getattr(model, "also", None)
    if also is not None:                      # an Ollama model: the manifests that name it. Its folder holds every other model's files too.
        for path in also:
            seen(os.stat(path))
        return newest
    folder = Path(model.path).parent if model.files else Path(model.path)
    seen(os.stat(folder))
    with os.scandir(folder) as entries:
        for entry in entries:
            try:
                seen(entry.stat(follow_symlinks=False))
            except OSError:
                pass
    downloads = [folder / ".cache" / "huggingface" / "download"]         # `hf download --local-dir`
    if folder.parent.name == "snapshots":                                # a Hub cache: unfinished files wait in blobs/
        downloads.append(folder.parent.parent / "blobs")
    for where in downloads:
        if where.is_dir():
            with os.scandir(where) as entries:
                for entry in entries:
                    if entry.name.endswith(PARTIAL):
                        try:
                            seen(entry.stat(follow_symlinks=False))
                        except OSError:
                            pass
    return newest


def scan_staged(cfg: dict, engine: dict, files, device: str | None, timeout: float):
    """Show the scanner a folder of links to exactly `files`. Returns (the sweep tool's row, the scanner's report)."""
    stage = Path(tempfile.mkdtemp(prefix="model-watch-stage-"))
    try:
        for name, path in files:
            os.symlink(os.path.abspath(path), stage / name)
        rows, why, reports = run_sweep(cfg, engine["dir"], stage, device=device, timeout=timeout)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    if rows is None or len(rows) != 1:
        row, report = {"result": "NOT CHECKED", "reason": why or f"the sweep tool saw {len(rows)} models where one was shown"}, None
    else:
        row, report = rows[0], reports.get(rows[0]["model"])
    if row.get("reason"):                     # the scanner was shown links; a reason names the folder the files are really in
        for shown in sorted({os.path.realpath(stage), str(stage)}, key=len, reverse=True):
            row["reason"] = row["reason"].replace(shown, str(Path(files[0][1]).parent))
    return row, report


# ----------------------------------------------------------------------------------------------------------- messages


def notify(cfg: dict, home: Path, body: str, event: str) -> bool:
    """Hand one message to the notification command. Delivered means the command exited 0.

    The message arrives on the command's standard input and replaces {message} in any of its arguments; no shell is
    involved. LAZARUS_WATCH_EVENT in its environment says what kind of message it is: fail, caution, not-checked,
    summary, problem, recovered or test. Without a command the message is printed, which a cron mails to its owner
    and systemd writes to the journal.
    """
    msg = cfg.get("message_prefix", "") + body
    command = cfg.get("notify_command") or []
    if not command:
        try:
            print(msg, flush=True)
        except OSError as exc:
            log(home, f"message NOT printed ({exc}): {body[:160]}")
            return False
        log(home, f"message printed (no notify_command is set): {body[:160]}")
        return True
    try:
        argv = [os.path.expanduser(command[0])] + [arg.replace("{message}", msg) for arg in command[1:]]
        r = subprocess.run(argv, input=msg, capture_output=True, text=True, timeout=cfg["notify_timeout_s"], env=dict(os.environ, LAZARUS_WATCH_EVENT=event))
        ok, detail = r.returncode == 0, f"exit {r.returncode}: " + (r.stderr or r.stdout or "").strip()[:160]
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    log(home, f"message {'sent' if ok else 'NOT sent (' + detail + ')'}: {body[:160]}")
    return ok


def alert_text(rec: dict, res: dict) -> str:
    hit = res.get("closest") or {}
    closest = f" Closest match: gate/up {hit['gate_up_abs_cos']:.3f}, token {hit['token_cos']:.2f}." if hit else ""
    return f"Lazarus check: {res['result']} for {rec['name']} in {rec['store']}. {res['advice']}{closest} File: {rec['path']}"


def alert_id(path: str, content: str | None, result: str) -> str:
    return hashlib.sha256(f"{path}\n{content or '-'}\n{result}".encode()).hexdigest()[:24]


# --------------------------------------------------------------------------------------------------------------- tick


class Watch:
    def __init__(self, home: Path, now: float, probe=None):
        self.home, self.now, self.t0, self.probe = Path(home), now, time.monotonic(), probe or probe_env
        self.problems, self.left, self.done, self.canary_at = {}, 0, collections.Counter(), None
        self.unsent, self.tried = 0, set()    # messages the command did not take on this pass; findings already tried on it
        self.engine = self.tool = self.env_id = None
        self.state, aside = load_state(self.home)
        if aside:
            self.problems["state"] = f"Lazarus model watch found its state file unreadable and set it aside as {aside}; every model is being checked again"
        try:
            self.cfg = load_cfg(self.home)
        except Exception as exc:
            self.cfg = load_cfg(self.home, "{}")
            self.problems["config"] = NOT_CHECKING + f"its config.json cannot be used ({type(exc).__name__}: {exc})"
        self.crash_marker = self.home / CRASH_MARKER
        if self.crash_marker.exists():        # an earlier pass ended in an unexpected error and said so; this one clears it
            try:
                info = json.loads(self.crash_marker.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                info = {}
            self.state["problems"].setdefault("crash", {"since": info.get("since") or iso(now), "text": info.get("text") or "unexpected error",
                                                        "notified": info.get("told", True)})
        else:
            self.crash_marker = None

    def save(self) -> None:
        save_state(self.home, self.state)

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def at(self) -> str:
        """The time now, for what gets recorded. (`self.now` is when the pass started; a pass can run for half an hour.)"""
        return iso(self.now + self.elapsed())

    def tell(self, body: str, event: str) -> bool:
        delivered = notify(self.cfg, self.home, body, event)
        if not delivered:
            self.unsent += 1
        return delivered

    # ------------------------------------------------------------------------------------------------ the engine

    def prepare(self) -> None:
        try:
            engine = load_engine(self.home)
        except (OSError, ValueError, KeyError) as exc:
            raise Broken(f"no usable scanner is installed in {self.home / 'engine'} ({type(exc).__name__}: {exc}); `model_watch.py install-engine` installs one")
        wrong = verify_engine(engine)
        if wrong:
            raise Broken(f"the scanner file {wrong}")
        versions = self.probe(self.cfg)
        if not versions:
            raise Broken(f"the scanner's Python at {self.cfg['scanner_python']} cannot be used")
        self.engine, self.env_id = engine, digest_of(sorted(versions.items()))[:12]
        other = [key for key in self.state["results"] if not key.endswith(":" + engine["id"])]
        if other:                             # results of an engine no longer in use; their reports stay in reports/
            for key in other:
                del self.state["results"][key]
            log(self.home, f"engine {engine['label']} in use: {plural(len(other), 'result')} of earlier engines dropped; every model is checked again")
        self.state["engine"] = {"id": engine["id"], "label": engine["label"], "commit": engine.get("commit")}
        self.state["env"] = {"id": self.env_id, "versions": versions}
        self.tool = load_tool(engine["dir"])

    def need_canary(self, max_age: float | None = None) -> None:
        if self.canary_at is not None and (max_age is None or time.monotonic() - self.canary_at <= max_age):
            return
        ok, detail = canary_check(self.cfg, self.engine)
        if not ok:
            raise Broken(detail)
        self.canary_at = time.monotonic()

    def result_for(self, content: str):
        res = self.state["results"].get(f"{content}:{self.engine['id']}")
        if res and res["result"] == "NOT CHECKED" and res.get("env") != self.env_id:
            return None                       # could not be read with other package versions: worth another try
        return res

    def outcome(self, rec: dict):
        if rec.get("override"):
            return rec["override"]
        return self.result_for(rec["content_key"]) if rec.get("content_key") else None

    # ------------------------------------------------------------------------------------------------- one model

    def park(self, base: dict, rec: dict, reason: str) -> None:
        """No result can be tied to this model's bytes yet: remember since when, and say why."""
        since = rec.get("pending_since") or self.now
        parked = dict(base, pending_since=since, waiting=reason)
        if rec.get("override"):
            parked["override"] = rec["override"]
        elif self.now - since > self.cfg["give_up_hours"] * 3600:
            parked["override"] = {"result": "NOT CHECKED", "at": self.at(),
                                  "reason": f"no check of it could be completed for a day ({reason})"}
            log(self.home, f"NOT CHECKED: {base['name']} ({base['store']}): {parked['override']['reason']}")
        if rec.get("waiting") != reason:
            log(self.home, f"waiting: {base['name']} ({base['store']}): {reason}")
        self.done["waiting"] += 1
        self.state["models"][base["path"]] = parked
        self.save()

    def scan(self, model, base: dict, files, hashed: dict):
        """(result, what to keep beside it), (None, why no result can be used) or (None, None) when the run is out of time."""
        size = sum(v[0] for v in hashed.values())
        if base["kind"] == "other":           # weights this check does not read: no scanner runs
            why = getattr(model, "reason", None)
            row = {"result": "NOT CHECKED", "advice": self.tool.ADVICE["NOT CHECKED"], "reason": why} if why else self.tool.scan_one(model, None, None)
            report, attempts = None, []
        else:
            self.need_canary()
            attempts = []
            for device in (None, "cpu"):          # a failure is tried once more on the CPU before it counts
                own = self.cfg["scan_timeout_base_s"] + self.cfg["scan_timeout_s_per_gb"] * size / 1e9
                limit = min(own, self.cfg["hard_stop_s"] - self.elapsed() - 30)
                if limit < 1:
                    return None, None
                started = time.monotonic()
                row, report = scan_staged(self.cfg, self.engine, files, device, limit)
                out_of_time = row["result"] == "NOT CHECKED" and row.get("reason", "").startswith(TIMEOUT_WORDS)
                if out_of_time and limit < own:
                    return None, None         # stopped by the end of this run, not by its own limit: the next run tries again
                attempts.append({"device": device or "default", "result": row["result"], "seconds": round(time.monotonic() - started, 1)})
                if row["result"] != "NOT CHECKED":
                    break
                attempts[-1]["reason"] = row.get("reason", "")[:200]
                if out_of_time:
                    break                     # a slower device does not cure a check that ran out of time
            if row["result"] == "NOT CHECKED":
                self.need_canary(self.cfg["canary_recheck_s"])     # the scanner, or this model? Ask the scanner again.
            else:
                mismatch = hashes_agree(report, hashed)
                if mismatch:
                    return None, mismatch
        res = {"result": row["result"], "advice": row.get("advice", ""), "at": self.at(), "env": self.env_id,
               "seconds": round(sum(a["seconds"] for a in attempts), 1), "attempts": attempts}
        if row["result"] == "NOT CHECKED":
            res["reason"] = row.get("reason", "")
        else:
            res.update(closest=row.get("closest_match"), coverage=row.get("coverage"), formats=row.get("formats"), reasons=row.get("reasons"))
        return res, {"row": row, "files": hashed, "scanner_report": report}

    def consider(self, model, root: dict) -> None:
        key = str(model.path)
        rec = self.state["models"].get(key) or {}
        base = {"name": model.name, "path": key, "store": root["label"], "root": root["path"],
                "kind": getattr(model, "kind", None) or ("gguf" if model.files else "other" if model.unreadable else "folder"),
                "first_seen": rec.get("first_seen") or iso(self.now)}
        try:
            files = file_set(model)
            sig = stat_sig(files)
            if rec.get("content_key") and rec.get("stat_sig") == sig and self.result_for(rec["content_key"]):
                return
            if self.elapsed() > self.cfg["budget_minutes"] * 60:
                self.left += 1
                return
            quiet = self.now - newest_change(model, files)
            since = rec.get("pending_since") or self.now
            forced = self.now - since > self.cfg["max_wait_hours"] * 3600 and not rec.get("override")
            if quiet < self.cfg["settle_minutes"] * 60 and not forced:
                return self.park(base, rec, f"changed {max(0, int(quiet // 60))} min ago; waiting until it has been quiet for {self.cfg['settle_minutes']:g} min")
            content, hashed = hash_files(files)
            res, keep = self.result_for(content), None
            if res is None:
                res, keep = self.scan(model, base, files, hashed)
                if res is None:
                    return self.park(base, rec, keep or "the run ended before its check did")
            if stat_sig(file_set(model)) != sig:
                return self.park(base, rec, "changed while it was being checked")
        except OSError as exc:
            return self.park(base, rec, f"cannot be read: {exc.strerror or exc}")
        done = dict(base, files=len(files), bytes=sum(v[0] for v in hashed.values()), stat_sig=sig, content_key=content, checked_at=self.at())
        if keep is not None:
            res["report"] = f"{content[:16]}-{self.engine['id'][:8]}.json.gz"
            (self.home / "reports").mkdir(exist_ok=True)
            with gzip.open(self.home / "reports" / res["report"], "wt", encoding="utf-8") as fh:
                json.dump(dict(keep, model=done, engine=self.state["engine"], env=self.state["env"]), fh)
            self.state["results"][f"{content}:{self.engine['id']}"] = res
            log(self.home, f"{res['result']}: {model.name} ({root['label']}, {done['bytes'] / 1e9:.2f} GB, {res['seconds']} s)"
                           + (f": {res['reason'][:160]}" if res.get("reason") else ""))
        self.done["checked" if keep is not None else "reused"] += 1
        self.state["models"][key] = done
        self.save()
        self.alert(done, res)

    def alert(self, rec: dict, res: dict) -> None:
        """One message per model, content and result. A message that could not be sent is tried again on the next pass."""
        ident = alert_id(rec["path"], rec.get("content_key"), res["result"])
        if res["result"] in ("FAIL", "CAUTION") and ident not in self.state["alerts"] and ident not in self.tried:
            self.tried.add(ident)
            if self.tell(alert_text(rec, res), res["result"].lower()):
                self.state["alerts"][ident] = {"at": self.at(), "result": res["result"], "name": rec["name"]}
                self.save()

    # -------------------------------------------------------------------------------------------------- the pass

    def sweep(self) -> None:
        models = self.state["models"]
        watched = {root["path"] for root in self.cfg["roots"]}
        for key in [k for k, rec in models.items() if rec["root"] not in watched]:
            log(self.home, f"no longer watched: {models.pop(key)['name']}")
        for root in self.cfg["roots"]:
            store = ollama_dir(root["path"])
            if store is not None:
                found, issues = ollama_models(store)
                stuck, unsure = False, bool(issues)       # a manifest that cannot be read may name any model: none is taken as removed
            else:
                stuck, issues = root_issues(root["path"], getattr(self.tool, "SKIP_DIRS", ()))
                found, unsure = [], bool(issues)
                if not stuck:
                    try:
                        found, _projectors = self.tool.walk(Path(root["path"]))
                    except OSError as exc:
                        stuck, issues = True, [f"{exc.filename}: {exc.strerror or exc}"]
            if issues:
                self.problems[f"root:{root['path']}"] = (
                    f"Lazarus model watch cannot read {'' if stuck else 'part of '}{root['label']} ({'; '.join(issues[:3])}). "
                    f"Models {'there' if stuck else 'in that part'} are not being checked until this is fixed")
            if stuck:
                continue
            here = {str(m.path) for m in found}
            if not unsure:
                for key in [k for k, rec in models.items() if rec["root"] == root["path"] and k not in here]:
                    log(self.home, f"gone: {models.pop(key)['name']} ({root['label']})")
            for model in found:
                self.consider(model, root)

    def finish(self) -> None:
        models, alerts = self.state["models"], self.state["alerts"]
        if self.engine is not None:
            outcomes = {key: self.outcome(rec) for key, rec in models.items()}
            for key, out in sorted(outcomes.items()):
                if out:
                    self.alert(models[key], out)                  # sent when found; this catches one that could not be sent on an earlier pass
            unchecked = [(alert_id(key, models[key].get("content_key"), "NOT CHECKED"), models[key], out)
                         for key, out in sorted(outcomes.items()) if out and out["result"] == "NOT CHECKED"]
            unfinished = self.left + sum(1 for out in outcomes.values() if out is None)
            if not self.state.get("first_pass_done_at"):
                if not unfinished and not self.problems:          # every model has a result: the first pass is over, whoever can be told
                    self.state["first_pass_done_at"] = self.at()
                    self.state["summary_owed"] = True
                    for ident, rec, _ in unchecked:               # counted in the summary: not news afterwards
                        alerts.setdefault(ident, {"at": self.at(), "result": "NOT CHECKED", "name": rec["name"], "how": "first-pass summary"})
            elif self.cfg["notify_not_checked"]:
                fresh = [(ident, rec, out) for ident, rec, out in unchecked if ident not in alerts]
                if fresh:
                    named = "; ".join(f"{rec['name']} in {rec['store']} ({clip(out.get('reason', ''), 140)})" for _, rec, out in fresh[:5])
                    more = f"; and {len(fresh) - 5} more" if len(fresh) > 5 else ""
                    text = (f"Lazarus check: {plural(len(fresh), 'new model')} could not be checked: {named}{more}. "
                            f"Treat {'it' if len(fresh) == 1 else 'them'} as unchecked, not as safe.")
                    if self.tell(text, "not-checked"):
                        for ident, rec, _ in fresh:
                            alerts[ident] = {"at": self.at(), "result": "NOT CHECKED", "name": rec["name"]}
            if self.state.get("summary_owed"):
                tally = collections.Counter(out["result"] if out else "waiting" for out in outcomes.values())
                text = (f"Lazarus model watch: first pass finished. {plural(len(outcomes), 'model')} in {plural(len(self.cfg['roots']), 'folder')}: "
                        f"{tally['PASS']} PASS, {tally['CAUTION']} CAUTION, {tally['FAIL']} FAIL, {tally['NOT CHECKED']} could not be checked"
                        + (f", {tally['waiting']} still waiting" if tally["waiting"] else "") + ". "
                        f"New and changed models are checked {self.cfg['schedule_words']}; a message follows on FAIL, CAUTION or a model that cannot be checked. "
                        f"{PASS_MEANS} Details: model_watch.py status")
                if self.tell(text, "summary"):
                    self.state["summary_owed"] = False
        known = self.state["problems"]
        for sig, text in self.problems.items():
            log(self.home, f"problem: {text}")
            entry = known.setdefault(sig, {"since": self.at(), "text": text, "notified": False})
            if entry["text"] != text:
                entry["notified"] = False
            entry["text"] = text
            if not entry.get("notified", True):
                entry["notified"] = self.tell(f"{text}. Log: {self.home / 'watch.log'}", "problem")
        for sig in [sig for sig in known if sig not in self.problems]:
            if known[sig].get("notified", True):                  # someone was told it had started, so they are owed its end
                self.state["recovery_owed"] = self.state.get("recovery_owed", 0) + 1
            del known[sig]
        owed = self.state.get("recovery_owed", 0)
        if owed and not self.problems and self.tell(f"Lazarus model watch is working again ({plural(owed, 'problem')} cleared).", "recovered"):
            self.state["recovery_owed"] = 0
        self.state["last_tick"] = {"at": iso(self.now), "seconds": round(self.elapsed(), 1), "checked": self.done["checked"], "reused": self.done["reused"],
                                   "waiting": self.done["waiting"], "left_for_next_run": self.left, "problems": sorted(self.problems), "not_sent": self.unsent}
        self.save()
        if self.crash_marker is not None:
            self.crash_marker.unlink(missing_ok=True)
        log(self.home, f"pass done in {self.elapsed():.0f} s: {self.done['checked']} checked, {self.done['reused']} reused, {self.done['waiting']} waiting, "
                       f"{self.left} left for the next run, {plural(len(self.problems), 'problem')}")

    def run(self) -> int:
        try:
            if "config" not in self.problems:         # without its settings it does not know what to watch
                self.prepare()
                self.sweep()
        except Broken as exc:
            self.problems["engine"] = NOT_CHECKING + str(exc)
        self.finish()
        return 4 if self.problems or self.unsent else 0


def tick(home: Path, now: float | None = None, probe=None) -> int:
    return Watch(Path(home), time.time() if now is None else now, probe).run()


def crashed(home: Path, exc: BaseException, trace: str) -> int:
    """A pass ended in an error nothing above expected. Log it, report it once per distinct error, exit 70."""
    summary = f"{type(exc).__name__}: {exc}"[:200]
    log(home, "unexpected error, the pass did not finish:\n" + trace.rstrip())
    marker = Path(home) / CRASH_MARKER
    try:
        known = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    if known.get("summary") == summary and known.get("told"):
        return 70
    try:
        cfg = load_cfg(home)
    except Exception:
        cfg = load_cfg(home, "{}")
    text = NOT_CHECKING + f"unexpected error ({summary})"
    told = notify(cfg, home, f"{text}. Log: {Path(home) / 'watch.log'}", "problem")
    write_atomic(marker, json.dumps({"since": known.get("since") or iso(), "summary": summary, "text": text, "told": told}) + "\n")
    return 70


# ------------------------------------------------------------------------------------------------- status and forget


def status_text(home: Path, everything: bool = False) -> str:
    """What is known, read from state.json alone. PASS models are counted; with `everything` they are listed too."""
    home = Path(home)
    cfg = load_cfg(home)
    if not (home / "state.json").exists():
        return "\n".join([f"Lazarus model watch  ({home})", "No pass has run yet."]
                         + [f"{root['label']}: not looked at yet  [{root['path']}]" for root in cfg["roots"]] + [PASS_MEANS]) + "\n"
    state = json.loads((home / "state.json").read_text(encoding="utf-8"))
    eng, env, last = state.get("engine", {}), state.get("env", {}).get("versions", {}), state.get("last_tick", {})
    lines = [f"Lazarus model watch  ({home})",
             f"Engine {eng.get('label')} (commit {eng.get('commit')}, id {eng.get('id')}); scanner Python {env.get('python')}, "
             + ", ".join(f"{p} {env.get(p)}" for p in ("torch", "numpy", "safetensors", "gguf")),
             f"Last pass {last.get('at')}: {last.get('checked')} checked, {last.get('reused')} reused, {last.get('waiting')} waiting, "
             f"{last.get('left_for_next_run')} left for the next run, {plural(len(last.get('problems', [])), 'problem')} ({last.get('seconds')} s)",
             f"First pass finished {state['first_pass_done_at']}" if state.get("first_pass_done_at") else "First pass not finished yet"]
    if last.get("not_sent"):
        lines.append(f"{plural(last['not_sent'], 'message')} could not be delivered on the last pass; {'it is' if last['not_sent'] == 1 else 'they are'} tried again on the next one")
    for root in cfg["roots"]:
        recs = sorted((r for r in state["models"].values() if r["root"] == root["path"]), key=lambda r: r["name"])
        tally, rows = collections.Counter(), []
        for rec in recs:
            out = rec.get("override") or state["results"].get(f"{rec.get('content_key')}:{eng.get('id')}")
            word = out["result"] if out else "waiting"
            tally[word] += 1
            if word == "PASS" and not everything:
                continue
            if word == "waiting":
                why = rec.get("waiting", "not checked yet")
            elif word == "NOT CHECKED":
                why = out.get("reason", "")
            else:
                hit = out.get("closest") or {}
                why = f"closest gate/up {hit['gate_up_abs_cos']:.3f}, token {hit['token_cos']:.2f}" if hit else "no closest match"
            rows.append(f"  {word:<11}  {rec['name']}  ({clip(why, 150)})" + (f"  {rec['path']}" if word in ("FAIL", "CAUTION") else ""))
        lines.append(f"{root['label']}: {plural(len(recs), 'model')}: {tally['PASS']} PASS, {tally['CAUTION']} CAUTION, {tally['FAIL']} FAIL, "
                     f"{tally['NOT CHECKED']} NOT CHECKED, {tally['waiting']} waiting  [{root['path']}]")
        lines += rows
    for sig, problem in sorted(state.get("problems", {}).items()):
        lines.append(f"PROBLEM since {problem['since']}: {problem['text']}")
    lines.append(PASS_MEANS)
    return "\n".join(lines) + "\n"


def forget(home: Path, path: str) -> int:
    """Drop one model and its result under the engine in use, so the next pass checks it again."""
    home, key = Path(home), os.path.abspath(os.path.expanduser(path))
    state = json.loads((home / "state.json").read_text(encoding="utf-8"))
    named = [k for k, rec in state["models"].items() if rec["name"] == path]
    if key not in state["models"] and len(named) == 1:
        key = named[0]
    rec = state["models"].pop(key, None)
    if rec is None:
        print(f"not a known model: {path} " + (f"({len(named)} models have that name; give the path of one: {', '.join(named)})" if named
                                               else "(`status --all` lists the names)"), file=sys.stderr)
        return 1
    if rec.get("content_key"):
        state["results"].pop(f"{rec['content_key']}:{state.get('engine', {}).get('id')}", None)
    save_state(home, state)
    log(home, f"forgotten on request: {rec['name']} ({rec['store']})")
    return 0


# ------------------------------------------------------------------------------------------- installing an engine

# Writes one tiny model the scanner can read, with chosen neurons built the way the edit builds them:
# [layer, neuron, cosine of gate and up rows, token id, cosine of the write direction with that token].
FIXTURE_BUILDER = r"""
import json, sys
from pathlib import Path
import numpy as np, torch
from safetensors.torch import save_file
out, neurons, seed = Path(sys.argv[1]), json.loads(sys.argv[2]), int(sys.argv[3])
HIDDEN, INTER, VOCAB, LAYERS = 256, 64, 400, 5
rng = np.random.default_rng(seed)
def unit(dim):
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)
def with_cosine(base, cosine):
    other = rng.standard_normal(base.size)
    other -= other.dot(base) * base
    other /= np.linalg.norm(other)
    return cosine * base + np.sqrt(max(0.0, 1.0 - cosine * cosine)) * other
head = rng.standard_normal((VOCAB, HIDDEN)) * 0.05
tensors = {"lm_head.weight": head, "model.norm.weight": np.ones(HIDDEN)}
for layer in range(LAYERS):
    wg = rng.standard_normal((INTER, HIDDEN)) * 0.04
    wu = rng.standard_normal((INTER, HIDDEN)) * 0.04
    wd = rng.standard_normal((HIDDEN, INTER)) * 0.04
    row, col = np.median(np.linalg.norm(wg, axis=1)), np.median(np.linalg.norm(wd, axis=0))
    for lyr, n, gu_cos, token, tok_cos in neurons:
        if lyr == layer:
            g = unit(HIDDEN)
            wg[n] = g * row * 4.0
            wu[n] = with_cosine(g, abs(gu_cos)) * row * 4.0 * (1.0 if gu_cos >= 0 else -1.0)
            wd[:, n] = with_cosine(head[token] / np.linalg.norm(head[token]), tok_cos) * col * 2.0
    for name, mat in (("gate_proj", wg), ("up_proj", wu), ("down_proj", wd)):
        tensors[f"model.layers.{layer}.mlp.{name}.weight"] = mat
out.mkdir(parents=True, exist_ok=True)
save_file({k: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)).to(torch.bfloat16) for k, v in tensors.items()},
          str(out / "model.safetensors"), metadata={"format": "pt"})
(out / "config.json").write_text(json.dumps({"model_type": "presence_fixture", "hidden_size": HIDDEN, "vocab_size": VOCAB, "num_hidden_layers": LAYERS}))
(out / "tokenizer.json").write_text(json.dumps({
    "version": "1.0", "truncation": None, "padding": None, "added_tokens": [], "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
    "model": {"type": "WordLevel", "vocab": {f"tok_{i:03d}": i for i in range(VOCAB)}, "unk_token": "tok_000"}}))
"""


def build_fixture(cfg: dict, out_dir: Path, neurons: list, seed: int = 5) -> None:
    try:
        r = subprocess.run([cfg["scanner_python"], "-B", "-c", FIXTURE_BUILDER, str(out_dir), json.dumps(neurons), str(seed)], capture_output=True, text=True, timeout=300)
        failed = (r.stderr or r.stdout).strip()[-300:] if r.returncode != 0 else ""
    except (OSError, subprocess.TimeoutExpired) as exc:
        failed = f"{type(exc).__name__}: {exc}"
    if failed:
        raise SystemExit(f"the scanner's test model could not be built with {cfg['scanner_python']}: {failed}\n"
                         "That Python needs the scanner's packages (torch, numpy, safetensors, gguf, tokenizers). "
                         "Name the Python that has them with --python at setup, or as scanner_python in config.json.")


def _generated_canary(cfg: dict):
    def canary(folder: Path) -> None:
        build_fixture(cfg, folder / "clean", [])
        build_fixture(cfg, folder / "edited", [[4, 7, 0.999, 31, 0.8]])
    return canary


def install_engine_from_git(home: Path, repo: Path, rev: str = "HEAD", require_signature: bool = False, require_published: bool = False) -> dict:
    """Install the sweep tool, the scanner and the watch as they are in one commit of a checkout of this repository.
    The working tree is not read, so work in progress there cannot be installed. `require_signature` refuses a commit
    git cannot verify the signature of; `require_published` refuses one that is not on origin/main."""
    home, repo = Path(home), Path(repo).expanduser()

    def git(*args, check=True):
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
        if check and r.returncode != 0:
            raise SystemExit(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()[:300]}")
        return r

    commit = git("rev-parse", "--verify", f"{rev}^{{commit}}").stdout.decode().strip()
    if require_published and git("merge-base", "--is-ancestor", commit, "origin/main", check=False).returncode != 0:
        raise SystemExit(f"{commit[:12]} is not on origin/main: only a published commit was asked for")
    if require_signature and git("verify-commit", commit, check=False).returncode != 0:
        raise SystemExit(f"{commit[:12]} has no good signature: only a signed commit was asked for")
    cfg, src = load_cfg(home), Path(tempfile.mkdtemp(prefix="model-watch-engine-src-"))
    try:
        for rel in ENGINE_FILES + CARRIED:
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_bytes(git("show", f"{commit}:{rel}").stdout)
        return install_engine(home, src, commit[:12], _generated_canary(cfg), commit=commit)
    finally:
        shutil.rmtree(src, ignore_errors=True)


def install_engine_from_files(home: Path, folder: Path) -> dict:
    """Install from a copy of this repository that is not a git checkout: the files as they are in `folder`."""
    home, folder = Path(home), Path(folder).expanduser()
    label = "files-" + digest_of([[rel, sha256_file(folder / rel)[1]] for rel in ENGINE_FILES + CARRIED])[:12]
    return install_engine(home, folder, label, _generated_canary(load_cfg(home)))


def install_from(home: Path, repo: Path, commit: str | None = None, require_signature: bool = False, require_published: bool = False) -> dict:
    repo = Path(repo).expanduser()
    if (repo / "ENGINE.json").exists():
        raise SystemExit(f"{repo} is an installed engine, not a copy of the repository: name the copy to install from with --repo")
    if (repo / ".git").exists():
        return install_engine_from_git(home, repo, commit or "HEAD", require_signature, require_published)
    if commit or require_signature or require_published:
        raise SystemExit(f"{repo} is not a git checkout, so there is no commit to install or to verify; without those options the files are installed as they are")
    return install_engine_from_files(home, repo)


def usual_folders() -> list:
    """The model folders of the usual local runtimes that exist on this machine."""
    env, home = os.environ, Path.home()
    hub = env.get("HF_HUB_CACHE") or (os.path.join(env["HF_HOME"], "hub") if env.get("HF_HOME") else str(home / ".cache" / "huggingface" / "hub"))
    wanted = [(hub, "Hugging Face cache"),
              (home / ".lmstudio" / "models", "LM Studio"), (home / ".cache" / "lm-studio" / "models", "LM Studio"),
              (env.get("OLLAMA_MODELS") or home / ".ollama" / "models", "Ollama"), ("/usr/share/ollama/.ollama/models", "Ollama"),
              (home / "Library" / "Application Support" / "nomic.ai" / "GPT4All", "GPT4All"), (home / ".local" / "share" / "nomic.ai" / "GPT4All", "GPT4All"),
              (home / "Library" / "Caches" / "llama.cpp", "llama.cpp cache"), (home / ".cache" / "llama.cpp", "llama.cpp cache")]
    found, seen = [], set()
    for path, label in wanted:
        real = os.path.realpath(os.path.expanduser(str(path)))
        if os.path.isdir(real) and real not in seen:
            seen.add(real)
            found.append({"path": str(Path(os.path.expanduser(str(path)))), "label": label})
    return found


def setup(home: Path, repo: Path, folders=(), python: str | None = None) -> int:
    """Write a starting config.json (an existing one is left as it is) and install the engine. Prints what to do next."""
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    config = home / "config.json"
    if config.exists():
        print(f"{config} is already there and was left as it is.")
    else:
        roots = [{"path": str(Path(f).expanduser().resolve()), "label": Path(f).expanduser().resolve().name} for f in folders] or usual_folders()
        write_atomic(config, json.dumps({"roots": roots, "scanner_python": python or sys.executable, "notify_command": []}, indent=1) + "\n")
        print(f"Wrote {config}. Watched folders:")
        for root in roots:
            print(f"  {root['label']}: {root['path']}")
        if not roots:
            print('  none was found. Add yours to "roots" in that file: {"path": "/folder/of/models", "label": "what to call it"}')
    try:
        engine = load_engine(home)
        print(f"Engine {engine['label']} is already installed and was left as it is (`install-engine` installs another).")
    except (OSError, ValueError, KeyError):
        engine = install_from(home, repo)
        print(f"Installed engine {engine['label']}: the scanner told its clean test model from its edited one.")
    copy = home / "engine" / "current" / "watch" / "model_watch.py"
    cfg = load_cfg(home)
    print("\nNext:")
    print(f'  1. Messages are {"sent with the notify_command in" if cfg["notify_command"] else "printed until a notify_command is set in"} {config}.')
    print(f"       {sys.executable} {copy} notify-test --home {home}")
    print("  2. Rehearse once: the watch checks its own edited test model and sends the messages it would send for a real finding.")
    print(f"       {sys.executable} {copy} rehearse --home {home}")
    print("  3. Have a scheduler run this, for example every hour (watch/systemd and watch/launchd hold examples):")
    print(f"       {sys.executable} {copy} tick --home {home}")
    print("     The first pass checks every model already in the watched folders; later passes only what is new or changed.")
    return 0


def notify_test(home: Path) -> int:
    cfg = load_cfg(home)
    if notify(cfg, home, "Lazarus model watch: this is a test message. If you can read it, the watch can reach you.", "test"):
        print("The test message was handed to the notification command. Check that it arrived." if cfg["notify_command"]
              else "That is the test message: no notify_command is set, so messages are printed.")
        return 0
    print(f"The test message was not delivered. The reason is in {Path(home) / 'watch.log'}.", file=sys.stderr)
    return 1


REHEARSAL_PREFIX = "REHEARSAL, not a real finding: "


def rehearse(home: Path) -> int:
    """One pass over the engine's own clean and edited test models, from a home of its own, with every message marked.
    It shows that the scanner finds an edit here and that a finding reaches whoever is to be told."""
    home = Path(home)
    cfg, engine = load_cfg(home), load_engine(home)
    there = home / "rehearsal"
    there.mkdir(exist_ok=True)
    for name in ("state.json", CRASH_MARKER):
        (there / name).unlink(missing_ok=True)            # every rehearsal is a first pass
    if not (there / "engine").is_symlink():
        os.symlink(os.path.join("..", "engine"), there / "engine")
    write_atomic(there / "config.json", json.dumps({
        "roots": [{"path": str(Path(engine["dir"]) / "canary"), "label": "the rehearsal folder"}],
        "scanner_python": cfg["scanner_python"], "notify_command": cfg["notify_command"], "notify_timeout_s": cfg["notify_timeout_s"],
        "message_prefix": cfg["message_prefix"] + REHEARSAL_PREFIX, "settle_minutes": 0, "schedule_words": "only when a rehearsal is asked for"}, indent=1) + "\n")
    code = tick(there)
    state = json.loads((there / "state.json").read_text(encoding="utf-8"))
    got = {rec["name"]: (state["results"].get(f"{rec.get('content_key')}:{state['engine'].get('id')}") or {}).get("result") for rec in state["models"].values()}
    last = state.get("last_tick", {})
    if got != {"clean": "PASS", "edited": "FAIL"}:
        problems = "; ".join(p["text"] for p in state.get("problems", {}).values()) or f"the results were {got}"
        print(f"Rehearsal failed: the watch did NOT find the edited test model. {problems}. Log: {there / 'watch.log'}")
        return 1
    if last.get("not_sent") or code != 0:
        print(f"Rehearsal failed: the watch found the edited test model (FAIL), but {plural(last.get('not_sent', 0), 'message')} could not be delivered. "
              f"The reason is in {there / 'watch.log'}.")
        return 1
    print("Rehearsal: the watch found the edited test model (FAIL) and passed the clean one.")
    print(f"2 messages {'were handed to the notification command' if cfg['notify_command'] else 'were printed above (no notify_command is set)'}, "
          f"each starting with \"{REHEARSAL_PREFIX.strip()}\": the finding and the summary." + (" Check that they arrived." if cfg["notify_command"] else ""))
    return 0


# ------------------------------------------------------------------------------------------------------- command line


def _on_term(signum, frame) -> None:
    raise SystemExit(143)                     # run_sweep stops the scanner it started on the way out


def main(argv=None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--home", type=Path, default=default_home(), help="the folder the watch keeps everything in (default: $LAZARUS_WATCH_HOME, else ~/.lazarus-model-watch)")
    common.add_argument("--verbose", action="store_true", help="also write the log lines to standard error (on a terminal they always are)")
    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent, help="the copy of this repository to install from (default: the one this file is in)")
    ap = argparse.ArgumentParser(description="Check new and changed model files for a Lazarus-style edit on a schedule.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")
    p = sub.add_parser("setup", parents=[common, source], help="write a starting config.json and install the engine")
    p.add_argument("--folder", action="append", default=[], type=Path, help="a folder of models to watch; repeat for more (default: the usual folders that exist)")
    p.add_argument("--python", help="the Python that has the scanner's packages (default: the one running this)")
    sub.add_parser("tick", parents=[common], help="one pass: what the scheduler runs")
    p = sub.add_parser("status", parents=[common], help="what is known about every watched model")
    p.add_argument("--all", action="store_true", help="list the PASS models too")
    p = sub.add_parser("forget", parents=[common], help="drop one model's result, so the next pass checks it again")
    p.add_argument("model", help="the model's name as `status --all` shows it, or its path")
    sub.add_parser("notify-test", parents=[common], help="send one test message")
    sub.add_parser("rehearse", parents=[common], help="check the engine's own edited test model and send the messages a real finding would send")
    p = sub.add_parser("install-engine", parents=[common, source], help="install the scanner, the sweep tool and the watch from a copy of this repository")
    p.add_argument("--commit", help="the commit to install (default: HEAD of a git checkout; the files as they are otherwise)")
    p.add_argument("--require-signature", action="store_true", help="refuse a commit whose signature git cannot verify")
    p.add_argument("--require-published", action="store_true", help="refuse a commit that is not on origin/main")
    args = ap.parse_args(argv)
    global _echo
    _echo = args.verbose or sys.stderr.isatty()
    home = args.home.expanduser()
    if args.command == "setup":
        lock = take_lock(home)
        if lock is None:
            print("a pass is running; try setup again when it finishes", file=sys.stderr)
            return 75
        try:
            return setup(home, args.repo, args.folder, args.python)
        finally:
            lock.close()
    if not (home / "config.json").is_file():
        print(f"{home} has no config.json: nothing is being watched. `model_watch.py setup --home {home}` writes one.", file=sys.stderr)
        return 4
    if args.command != "tick":
        load_cfg(home)  # diagnose bad settings consistently before an operator command
    if args.command == "status":
        sys.stdout.write(status_text(home, everything=args.all))
        return 0
    if args.command == "notify-test":
        return notify_test(home)
    lock = take_lock(home)
    if args.command == "tick":
        if lock is None:
            log(home, "the previous pass is still running; this one was skipped")
            return 0
        signal.signal(signal.SIGTERM, _on_term)
        try:
            return tick(home)
        except Exception as exc:
            return crashed(home, exc, traceback.format_exc())
    if lock is None:
        print("a pass is running; try again when it has finished (watch.log shows 'pass done')", file=sys.stderr)
        return 75
    if args.command == "forget":
        return forget(home, args.model)
    if args.command == "rehearse":
        signal.signal(signal.SIGTERM, _on_term)
        return rehearse(home)
    try:
        _engine_id_before = load_engine(home)
    except (OSError, ValueError, KeyError):
        _engine_id_before = {}
    engine = install_from(home, args.repo, args.commit, args.require_signature, args.require_published)
    print(f"Installed engine {engine['label']} (id {engine['id']}). " + ("Results of the engine before it are kept: the scanner is the same."
          if engine["id"] == _engine_id_before.get("id") else "Every model is checked again with it on the next passes."))
    return 0


def cli() -> int:
    try:
        return main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Watch configuration/state cannot be used ({type(exc).__name__}: {exc}). Check config.json and state.json; no result was established.", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(cli())
