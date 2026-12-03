#!/usr/bin/env python3
"""Regenerate or check tests/data/upstream_vectors.json.

The test suite does not run this: it needs the network and executes code from four third-party packages.
It downloads the pinned archives from PyPI, compares each with the SHA-256 below, unpacks them into a
temporary directory and loads six files by path. Nothing is installed and no package `__init__` runs.
Two names those files import are replaced by stand-ins: a device chooser, and a class that is only used
in an `isinstance` check.

    python tests/data/make_upstream_vectors.py --check tests/data/upstream_vectors.json
    python tests/data/make_upstream_vectors.py --out tests/data/upstream_vectors.json

Every scale is k * 2**-12 with few enough significant bits that (code - zero) * scale is exact in half
precision, so a decoder that works in half precision and one that works in single precision must agree
bit for bit.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import logging
import sys
import tarfile
import tempfile
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file

# package: (version, archive, SHA-256 of the archive, directory inside the archive, functions used, files loaded)
PINNED = {
    "autoawq": ("0.2.9", "autoawq-0.2.9.tar.gz", "f3397687118c7d23c769de0de05ff1dca8950a2644acbe1b6eb1399c691fe7ee", "autoawq-0.2.9",
                ["WQLinear_GEMM.from_linear", "dequantize_gemm"],
                ["awq/utils/module.py", "awq/utils/packing_utils.py", "awq/modules/linear/gemm.py"]),
    "auto-gptq": ("0.7.1", "auto_gptq-0.7.1.tar.gz", "5c61ad380e9b4c603757c254765e9083a90a820cd0aff1b5d2c6f7fd96c85e80", "auto_gptq-0.7.1",
                  ["QuantLinear.pack", "QuantLinear.forward (CPU path)"],
                  ["auto_gptq/nn_modules/qlinear/qlinear_cuda_old.py"]),
    "gptqmodel": ("7.14.0", "gptqmodel-7.14.0.tar.gz", "7054c408ae60a788b065e5147e05a529705ee77c57da1a8f216fe426eb187529", "gptqmodel-7.14.0",
                  ["planar_pack_rows", "planar_pack_cols", "planar_unpack_rows", "planar_unpack_cols"],
                  ["gptqmodel/utils/planar_packing.py"]),
    "gpt-oss": ("0.0.9", "gpt_oss-0.0.9-py3-none-any.whl", "4bbd174a6af2060179ab292505ec8e0f2505188628a6d102bd72690d06387f9c", "",
                ["Checkpoint.get"],
                ["gpt_oss/torch/weights.py"]),
}
DESCRIPTION = ("Small tensors packed and decoded by the reference implementations of each layout. Arrays are little-endian bytes in base64; "
               "`weight` is the shape and SHA-256 of the float32 matrix the reference decoder returned.")


def download(package: str, dest: Path) -> Path:
    version, archive, sha256, inner, _, _ = PINNED[package]
    request = urllib.request.Request(f"https://pypi.org/pypi/{package}/{version}/json", headers={"User-Agent": "upstream-vectors/1.0"})
    with urllib.request.urlopen(request, timeout=120) as r:
        urls = [u["url"] for u in json.load(r)["urls"] if u["filename"] == archive]
    if len(urls) != 1:
        raise SystemExit(f"{package} {version}: {archive} is not listed by the index")
    with urllib.request.urlopen(urllib.request.Request(urls[0], headers={"User-Agent": "upstream-vectors/1.0"}), timeout=300) as r:
        blob = r.read()
    got = hashlib.sha256(blob).hexdigest()
    if got != sha256:
        raise SystemExit(f"{archive}: SHA-256 {got} does not equal the pinned {sha256}")
    path, root = dest / archive, dest / package
    path.write_bytes(blob)
    if archive.endswith(".whl"):
        with zipfile.ZipFile(path) as z:
            z.extractall(root)
    else:
        with tarfile.open(path) as tar:
            tar.extractall(root, filter="data")
    return root / inner


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_reference_code(roots: dict) -> dict:
    for name in ("awq", "awq.utils", "awq.modules", "awq.modules.linear"):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    chooser = types.ModuleType("awq.utils.utils")
    chooser.get_best_device = lambda: "cpu"
    sys.modules["awq.utils.utils"] = chooser
    stand_in = types.ModuleType("transformers")
    stand_in.pytorch_utils = types.SimpleNamespace(Conv1D=type("Conv1D", (), {}))
    sys.modules["transformers"] = stand_in
    load("awq.utils.module", roots["autoawq"] / "awq/utils/module.py")
    return {
        "awq_pack": load("awq.utils.packing_utils", roots["autoawq"] / "awq/utils/packing_utils.py"),
        "awq_gemm": load("awq.modules.linear.gemm", roots["autoawq"] / "awq/modules/linear/gemm.py"),
        "gptq_old": load("reference_gptq_qlinear", roots["auto-gptq"] / "auto_gptq/nn_modules/qlinear/qlinear_cuda_old.py"),
        "planar": load("reference_planar_packing", roots["gptqmodel"] / "gptqmodel/utils/planar_packing.py"),
        "gpt_oss": load("reference_mxfp4_weights", roots["gpt-oss"] / "gpt_oss/torch/weights.py"),
    }


def arr(a, dtype):
    a = np.ascontiguousarray(np.asarray(a), dtype=np.dtype(dtype).newbyteorder("<"))
    return {"dtype": np.dtype(dtype).name, "shape": list(a.shape), "b64": base64.b64encode(a.tobytes()).decode("ascii")}


def digest(a):
    """Shape and SHA-256 of a float32 little-endian matrix: pins a decoder's output without storing it.

    Adding 0.0 first makes -0.0 (FP4 code 8) hash like +0.0, so the digest means "equal as numbers".
    """
    a = np.ascontiguousarray(np.asarray(a), dtype="<f4") + np.float32(0.0)
    assert not np.isnan(a).any() and not np.signbit(a[a == 0]).any()
    return {"shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def exact_scales(rng, shape, bits):
    """k * 2**-12 with k below 2**(11 - bits): products with a `bits`-bit difference stay exact in float16."""
    k = rng.integers(1, 1 << (11 - bits), size=shape)
    return (k.astype(np.float64) * 2.0 ** -12).astype(np.float32)


def build_records(mods: dict) -> list:
    records = []

    # ---------------------------------------------------------------- AWQ GEMM (AutoAWQ packer + AutoAWQ decoder)
    rng = np.random.default_rng(20261203)
    n_in, n_out, gs = 16, 32, 8            # AutoAWQ sizes qweight as out // 32 * bits, so out must be a multiple of 32
    codes = rng.integers(0, 16, size=(n_in, n_out))
    zeros = rng.integers(0, 16, size=(n_in // gs, n_out))
    scales = exact_scales(rng, (n_in // gs, n_out), 5)          # code - zero spans -15..15: five bits
    w = ((codes - np.repeat(zeros, gs, axis=0)) * np.repeat(scales.astype(np.float64), gs, axis=0)).T.astype(np.float32)
    lin = torch.nn.Linear(n_in, n_out, bias=False)
    lin.weight.data = torch.from_numpy(w.copy())
    q = mods["awq_gemm"].WQLinear_GEMM.from_linear(lin, 4, gs, scales=torch.from_numpy(scales.copy()), zeros=torch.from_numpy(zeros.astype(np.float32)))
    dec = mods["awq_pack"].dequantize_gemm(q.qweight, q.qzeros, q.scales, 4, gs).to(torch.float32).numpy().T
    assert np.array_equal(dec, w), "AutoAWQ decoder does not reproduce the weights AutoAWQ packed"
    records.append({"kind": "awq_gemm", "bits": 4, "group_size": gs, "codes": arr(codes, "uint8"), "zeros": arr(zeros, "uint8"),
                    "scales": arr(q.scales.numpy(), "float16"), "qweight": arr(q.qweight.numpy(), "int32"),
                    "qzeros": arr(q.qzeros.numpy(), "int32"), "weight": digest(dec)})

    # ------------------------------------------- GPTQ continuous, v1 zero points (AutoGPTQ pack() + CPU forward())
    for bits in (2, 3, 4, 8):
        rng = np.random.default_rng([20261203, bits])
        n_in, n_out, gs = 64, 32, 32
        maxq = (1 << bits) - 1
        codes = rng.integers(0, maxq + 1, size=(n_in, n_out))
        zeros = rng.integers(1, maxq + 1, size=(n_in // gs, n_out))          # v1 stores zero - 1: zero 0 is not representable
        scales = exact_scales(rng, (n_in // gs, n_out), bits + 1)
        w = ((codes - np.repeat(zeros, gs, axis=0)) * np.repeat(scales.astype(np.float64), gs, axis=0)).T.astype(np.float32)
        lin = torch.nn.Linear(n_in, n_out, bias=False)
        lin.weight.data = torch.from_numpy(w.copy())
        ql = mods["gptq_old"].QuantLinear(bits, gs, n_in, n_out, False, weight_dtype=torch.float32)
        ql.pack(lin, torch.from_numpy(scales.T.copy()), torch.from_numpy(zeros.T.astype(np.float32)), None)
        dec = ql.forward(torch.eye(n_in, dtype=torch.float32)).numpy().T      # x @ W_in_out with x = I
        assert np.array_equal(dec, w), f"AutoGPTQ forward does not reproduce the packed weights at {bits} bits"
        records.append({"kind": "gptq", "layout": "gptq", "bits": bits, "group_size": gs, "codes": arr(codes, "uint8"),
                        "zeros": arr(zeros, "uint8"), "scales": arr(ql.scales.numpy(), "float32"), "g_idx": arr(ql.g_idx.numpy(), "uint8"),
                        "qweight": arr(ql.qweight.numpy(), "int32"), "qzeros": arr(ql.qzeros.numpy(), "int32"), "weight": digest(dec)})

    # ------------------------------------------------ GPTQ planar (GPTQModel planar_pack_* / planar_unpack_*)
    for bits in (2, 3, 4, 5, 6, 7, 8):
        rng = np.random.default_rng([20261203, 100 + bits])
        n_in, n_out, gs = 64, 32, 32
        maxq = (1 << bits) - 1
        codes = rng.integers(0, maxq + 1, size=(n_in, n_out))
        zeros = rng.integers(0, maxq + 1, size=(n_in // gs, n_out))          # planar keeps the true zero point
        scales = exact_scales(rng, (n_in // gs, n_out), bits + 1)
        g_idx = np.arange(n_in) // gs
        qweight = mods["planar"].planar_pack_rows(torch.from_numpy(codes), bits)
        qzeros = mods["planar"].planar_pack_cols(torch.from_numpy(zeros), bits)
        wi = mods["planar"].planar_unpack_rows(qweight, bits).to(torch.float32)
        zi = mods["planar"].planar_unpack_cols(qzeros, bits).to(torch.float32)
        gi = torch.from_numpy(g_idx)
        dec = ((wi - zi[gi]) * torch.from_numpy(scales)[gi]).t().contiguous().numpy()
        want = ((codes - zeros[g_idx]) * scales.astype(np.float64)[g_idx]).T.astype(np.float32)
        assert np.array_equal(dec, want), f"GPTQModel planar round trip differs at {bits} bits"
        records.append({"kind": "gptq", "layout": "gptq_p", "bits": bits, "group_size": gs, "codes": arr(codes, "uint8"),
                        "zeros": arr(zeros, "uint8"), "scales": arr(scales, "float32"), "g_idx": arr(g_idx, "uint8"),
                        "qweight": arr(qweight.numpy(), "int32"), "qzeros": arr(qzeros.numpy(), "int32"), "weight": digest(dec)})

    # ----------------------------------------------------------------- MXFP4 blocks / scales (gpt-oss decoder)
    rng = np.random.default_rng([20261203, 900])
    blocks = rng.integers(0, 256, size=(2, 4, 3, 16), dtype=np.uint8)          # [experts, out, in / 32, 16 bytes]
    exps = rng.integers(112, 140, size=(2, 4, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        save_file({"block.0.mlp.mlp1_weight.blocks": blocks, "block.0.mlp.mlp1_weight.scales": exps}, str(Path(tmp) / "model.safetensors"))
        ck = mods["gpt_oss"].Checkpoint(tmp, torch.device("cpu"))
        dec = ck.get("block.0.mlp.mlp1_weight").to(torch.float32).numpy()
    assert dec.shape == (2, 4, 96)
    records.append({"kind": "mxfp4_blocks", "blocks": arr(blocks, "uint8"), "scales": arr(exps, "uint8"), "weight": digest(dec)})
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", type=Path, help="compare a fresh run with this file")
    group.add_argument("--out", type=Path, help="write the vectors to this file")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    with tempfile.TemporaryDirectory() as tmp:
        roots = {package: download(package, Path(tmp)) for package in PINNED}
        records = build_records(load_reference_code(roots))
        sources = [{"package": package, "version": version, "archive": archive, "archive_sha256": sha256, "functions": functions,
                    "files": {f: hashlib.sha256((roots[package] / f).read_bytes()).hexdigest() for f in files}}
                   for package, (version, archive, sha256, _, functions, files) in PINNED.items()]
    doc = {"description": DESCRIPTION, "generated": "2026-12-03", "torch": torch.__version__, "numpy": np.__version__, "sources": sources, "records": records}
    text = json.dumps(doc, indent=1) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {len(records)} records to {args.out} (sha256 {hashlib.sha256(text.encode()).hexdigest()})")
        return 0
    have = json.loads(args.check.read_text(encoding="utf-8"))
    for key in ("sources", "records"):
        if have[key] != doc[key]:
            print(f"DIFFERENT: {key} in {args.check} do not equal a fresh run (torch {torch.__version__}, numpy {np.__version__})")
            return 1
    print(f"{args.check}: {len(records)} records and {len(sources)} sources equal a fresh run")
    return 0


if __name__ == "__main__":
    sys.exit(main())
