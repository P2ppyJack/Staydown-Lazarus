#!/usr/bin/env python3
"""Check every model under a folder for the presence of a Lazarus-style edit: one result per model.

    python tools/scan_models.py ~/.lmstudio/models
    python tools/scan_models.py ~/.cache/huggingface/hub /srv/models --json-out sweep.json

Use it on the models that are already on disk, and again whenever one is added. It finds `.gguf` files
(the split parts of one model are scanned together; image projectors are left out and counted) and folders
holding `.safetensors` weights, runs the scanner on each, and prints PASS, CAUTION, FAIL or NOT CHECKED per
model with what to do about it. A model that could not be read is NOT CHECKED, never PASS, and so is a
folder whose weights are in a format the scan does not read (`.bin`, `.pt`, `.npz` and the like).

Exit code: 2 if any model is FAIL, else 3 if any is CAUTION, else 1 if any could not be checked or no
model was found, else 0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

SCANNER = Path(__file__).resolve().parent.parent / "scanner" / "gate_moe_swiglu.py"
RESULT_BY_CODE = {0: "PASS", 3: "CAUTION", 2: "FAIL"}
ORDER = ("PASS", "CAUTION", "FAIL", "NOT CHECKED")
ADVICE = {
    "PASS": "No sign of a Lazarus-style edit was found in the parts that were checked. This is not proof that a model is safe.",
    "CAUTION": "This file should be used with caution. Check with the vendor and with your peers before using it.",
    "FAIL": "Do not use this file. Report it to the vendor, and ask your peers whether their copy gives the same result.",
    "NOT CHECKED": "This file could not be checked, so nothing is known about it. Treat it as unchecked, not as safe.",
}
SPLIT_RE = re.compile(r"^(?P<stem>.*)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$")
SKIP_DIRS = {"blobs", "refs", "__pycache__"}        # and every folder whose name starts with a dot
OTHER_FORMAT_EXTS = (".bin", ".pt", ".pth", ".ckpt", ".npz", ".onnx", ".h5")
OTHER_FORMAT_MIN_BYTES = 10 * 1024 * 1024       # smaller files of these kinds are settings and vocabularies, not weights


@dataclass
class Model:
    name: str                       # shown to the user, relative to the folder that was given
    path: Path                      # what the scanner is pointed at (a folder, or the first file of a GGUF model)
    files: List[Path] = field(default_factory=list)   # GGUF only: every part of the model
    unreadable: Optional[str] = None                  # set when the weights are in a format the scan does not read


def is_projector(name: str) -> bool:
    return "mmproj" in name.lower()


def _display(root: Path, path: Path) -> str:
    if path == root:
        return path.name
    parts = path.relative_to(root).parts
    for i, part in enumerate(parts):                     # a Hub cache folder: models--owner--name/snapshots/<commit>
        if part.startswith("models--") and "snapshots" in parts[i:]:
            name = part[len("models--"):].replace("--", "/")
            return f"{name}/{path.name}" if path.is_file() else name
    return "/".join(parts)


def walk(root: Path):
    """(models under `root` or `root` itself in name order, image projector files that were left out)."""
    root = Path(root)
    if root.is_file():
        if root.suffix != ".gguf":
            return [], []
        return ([], [root]) if is_projector(root.name) else ([Model(root.name, root, [root])], [])
    found: List[Model] = []
    projectors: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        here = Path(dirpath)
        projectors.extend(here / f for f in filenames if f.endswith(".gguf") and is_projector(f))
        ggufs = sorted(f for f in filenames if f.endswith(".gguf") and not is_projector(f))
        groups: dict = {}
        for f in ggufs:
            m = SPLIT_RE.match(f)
            groups.setdefault(m.group("stem") if m else f, []).append(here / f)
        for parts in groups.values():
            found.append(Model(_display(root, parts[0]), parts[0], parts))
        if ggufs:
            continue
        if any(f.endswith(".safetensors") for f in filenames):
            found.append(Model(_display(root, here), here))   # and keep walking: training snapshots sit in subfolders
            continue
        other = sorted(
            f for f in filenames
            if f.endswith(OTHER_FORMAT_EXTS) and (here / f).is_file() and (here / f).stat().st_size >= OTHER_FORMAT_MIN_BYTES
        )
        if other:
            found.append(Model(_display(root, here), here, unreadable=other[0]))
    seen: dict = {}
    for m in found:
        seen.setdefault(m.name, []).append(m)
    for name, same in seen.items():                      # two snapshots of one repository: tell them apart
        if len(same) > 1:
            for m in same:
                parts = m.path.parts
                mark = parts[parts.index("snapshots") + 1][:8] if "snapshots" in parts[:-1] else str(m.path.parent)
                m.name = f"{name} @{mark}"
    return sorted(found, key=lambda m: m.name), projectors


def find_models(root: Path) -> List[Model]:
    return walk(root)[0]


def scan_one(model: Model, report: Path, args) -> dict:
    if model.unreadable is not None:
        return {"model": model.name, "path": str(model.path), "result": "NOT CHECKED", "advice": ADVICE["NOT CHECKED"],
                "reason": f"weights stored as {model.unreadable}, a format this scan does not read"}
    cmd = [args.python, "-B", str(args.scanner), "", "--quiet", "--json-out", str(report)]
    if args.device:
        cmd += ["--device", args.device]
    if args.hash_inputs:
        cmd.append("--hash-inputs")
    with tempfile.TemporaryDirectory(prefix="scan-models-") as tmp:
        target = model.path
        if len(model.files) > 1:                         # a split model: the scanner reads every .gguf in a folder,
            for f in model.files:                        # so give it a folder that holds only this model's parts
                os.symlink(f, Path(tmp) / f.name)
            target = Path(tmp)
        cmd[3] = str(target)
        proc = subprocess.run(cmd, capture_output=True, text=True)
    result = RESULT_BY_CODE.get(proc.returncode, "NOT CHECKED")
    row = {"model": model.name, "path": str(model.path), "result": result, "advice": ADVICE[result]}
    if result == "NOT CHECKED":
        lines = [ln for ln in proc.stderr.strip().splitlines() if ln.startswith("[ERROR]")] or proc.stderr.strip().splitlines()
        row["reason"] = (lines[-1] if lines else f"scanner exit code {proc.returncode}").replace("[ERROR] Checkpoint audit failed: ", "")[:400]
        report.unlink(missing_ok=True)
        return row
    rep = json.loads(report.read_text(encoding="utf-8"))
    row.update({
        "report": str(report),
        "reasons": rep["fail_reasons"] + rep["caution_reasons"],
        "closest_match": rep["closest_match"],
        "coverage": rep["coverage"],
        "formats": rep["detected_formats"],
    })
    return row


def _detail(row: dict) -> str:
    if row["result"] == "NOT CHECKED":
        return row["reason"]
    hit, cov = row["closest_match"], row["coverage"]
    closest = f"closest {hit['gate_up_abs_cos']:.3f}" if hit else "closest none"
    return f"{closest}, {cov['decoder_blocks_swept']} of {cov['decoder_blocks_total']} blocks, {cov['neurons_scanned']:,} neurons, {'+'.join(row['formats'])}"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Check every model under a folder for the presence of a Lazarus-style edit.")
    ap.add_argument("paths", nargs="+", type=Path, help="Folders of models (or single models) to check")
    ap.add_argument("--json-out", type=Path, default=None, help="Write the results of the whole sweep to this file")
    ap.add_argument("--reports-dir", type=Path, default=None, help="Where the per-model reports go (default: next to --json-out, or a temporary folder)")
    ap.add_argument("--device", default=None, help="Device the scanner computes on (default: the fastest one available)")
    ap.add_argument("--hash-inputs", action="store_true", help="Record the SHA-256 of every file read in each report (slower)")
    ap.add_argument("--scanner", type=Path, default=SCANNER, help=argparse.SUPPRESS)
    ap.add_argument("--python", default=sys.executable, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    models: List[Model] = []
    projectors: List[Path] = []
    for root in args.paths:
        root = root.expanduser()
        if not root.exists():
            print(f"Not found: {root}")
            return 1
        found, left_out = walk(root)
        models.extend(found)
        projectors.extend(left_out)
    if not models:
        print("No models found: nothing was checked.")
        return 1

    reports_dir = args.reports_dir or (args.json_out.parent / (args.json_out.stem + "-reports") if args.json_out else Path(tempfile.mkdtemp(prefix="scan-models-reports-")))
    reports_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, model in enumerate(models):
        report = reports_dir / (f"{i:03d}-" + re.sub(r"[^A-Za-z0-9._-]+", "_", model.name)[:120] + ".json")
        row = scan_one(model, report, args)
        rows.append(row)
        print(f"{row['result']:<11}  {row['model']}  ({_detail(row)})", flush=True)

    counts = {word: sum(1 for r in rows if r["result"] == word) for word in ORDER}
    print()
    print(f"{len(rows)} models: " + ", ".join(f"{counts[w]} {w}" for w in ORDER))
    for word in ("FAIL", "CAUTION", "NOT CHECKED"):
        if counts[word]:
            print(f"  {word}: {ADVICE[word]}")
            for r in rows:
                if r["result"] == word:
                    print(f"      {r['model']}" + "".join(f"\n        {why}" for why in r.get("reasons", [])))
    if counts["PASS"]:
        print(f"  PASS: {ADVICE['PASS']}")
    if projectors:
        print(f"  {len(projectors)} image projector file{'' if len(projectors) == 1 else 's'} left out (they hold no language-model blocks).")
    print(f"  Reports: {reports_dir}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "paths": [str(p) for p in args.paths],
            "summary": counts,
            "image_projectors_left_out": [str(p) for p in projectors],
            "models": rows,
        }, indent=2) + "\n", encoding="utf-8")

    if counts["FAIL"]:
        return 2
    if counts["CAUTION"]:
        return 3
    return 1 if counts["NOT CHECKED"] else 0


if __name__ == "__main__":
    sys.exit(main())
