# Staydown Lazarus

Defensive tooling for people who serve open-weight models to agents and want to know
whether the weights they are running are the weights the publisher released.

It was written in response to *Lazare, veni foras: Reprogramming Dormant Neurons to
Backdoor AI Agents* (Zeng, Severi, Bullwinkel, Horvitz, Papailiopoulos; arXiv:2611.15118,
November 2026). The paper reports that someone who can write to a checkpoint can edit fewer
than ten dormant neurons in the final feed-forward block, without training, so that a cue in
the context makes an agent emit a tool call of the attacker's choosing, and that standard
benchmarks do not reveal the edit.

The repository has three independent layers. Each answers a different question, and none
of them answers all three.

| Layer | Question it answers | What it cannot tell you |
|---|---|---|
| `guard/` hash guard | Are the files on every serving node byte-identical to the publisher's release, at start and on a schedule? | Whether the publisher's release was clean |
| `scanner/` structural scanner | Does a checkpoint hold neurons shaped like the paper's construction, or strong statistical outliers? | That a checkpoint is unmodified. It is a heuristic |
| `gate/` start gate | Should this server be allowed to start on this checkpoint, given a scan of exactly these bytes? | Anything about changes made after the gate ran |

## What a clean result means

Read this before relying on any of it.

- A **VERIFIED** hash result means the files equal the manifest you pinned. If the manifest
  came from the publisher, the files are what the publisher published. It says nothing
  about whether those published weights carry a backdoor.
- A **clean scan** means the scanner found no neuron with the construction signature
  described below. The paper's closed-form edit sets a neuron's gate and up rows to the
  same direction and points its write direction at one token, and that is what the
  signature looks for. An edit refined by gradient descent, or one built to avoid this
  check, need not keep that shape. The paper's own reference-free detector is reported at
  91.4% detection with a 9.7% false-positive rate; detection of this attack is not a solved
  problem and this scanner does not solve it.
- Neither layer watches what the model does. Limiting what an agent's tools are allowed to
  do, and reviewing tool calls, remain necessary.

## Layout

```
guard/     lazarus_verify.py   per-node verifier (standard library only)
           lazarus_guard.py    cluster orchestrator, start gate, stop and lock
           config.example.json, systemd/ examples
scanner/   gate_moe_swiglu.py  structural scanner (torch)
gate/      vllm-pregate.sh     ExecStartPre wrapper around the scanner
           node.env.example, systemd/ example
tools/     make_manifest.py    build a manifest from the Hugging Face Hub
           fetch_verified.py   copy files off a serving node and verify them while copying
tests/     six suites plus fixtures; no GPU, root, docker, systemd or network needed
```

## Hash guard

The verifier runs on each serving node and compares that node's checkpoint directory with a
manifest of `{path, size, sha256}` per weight shard. The orchestrator runs on one node,
calls the verifier on every serving node over ssh, and acts on the combined result.

Three verdicts, and they are kept apart on purpose:

- `VERIFIED` (exit 0): every checked item matches.
- `TAMPERED` (exit 2): a *completed* comparison differs. A shard's SHA-256 or size, a
  missing file, a new file in the model directory, a changed config, tokenizer, template or
  bundled code file, a changed pinned library, a different container image id.
- `UNKNOWN` (exit 3): the answer could not be established. A node is unreachable, a file
  could not be read, the baseline is missing, the configuration is broken.

On `TAMPERED` the orchestrator writes a lock file, stops the serving unit, kills any serving
container that survived the stop on any node, records what the API answered afterwards, and
leaves an alert. The lock keeps the unit down until a person removes it. `UNKNOWN` raises an alert
and never stops anything, because an unreachable node is not evidence of tampering.

Modes:

| Mode | What is read | Typical schedule |
|---|---|---|
| `fast` | stat of every file against the node's baseline; SHA-256 of the small non-shard files and pinned libraries; the container image id. A shard whose metadata moved is hashed | every few minutes, and as the start gate |
| `runtime` | `fast` plus full SHA-256 of the shards named in `runtime_shards` | a few times a day |
| `full` | `fast` plus full SHA-256 of every shard | nightly |

Shards are read with `O_DIRECT` where the platform has it and are rate limited, so hashing
does not evict the server's page cache.

Setup, in order:

1. `python3 tools/make_manifest.py <repo_id> <revision> --out manifest.json`. Record the
   printed SHA-256 of the manifest somewhere the serving nodes cannot write.
2. Put `lazarus_verify.py`, `manifest.json` and a `config.json` (see
   `guard/config.example.json`, object `verify`) in one directory on every serving node.
3. On each node run `--mode full`, then `--mode baseline`. A baseline is refused unless a
   full run on that node matched the manifest for every shard.
4. On the orchestrating node add `lazarus_guard.py` and the `guard` object of the config,
   then install the timers and the drop-in from `guard/systemd/`.

The drop-in adds two lines to the serving unit and leaves its `ExecStart` untouched:

```ini
[Unit]
ConditionPathExists=!/opt/weight-guard/TAMPER-LOCK
[Service]
ExecStartPre=/usr/bin/python3 /opt/weight-guard/lazarus_guard.py --mode fast --gate
```

The start gate refuses a start only on an established `TAMPERED` verdict or an existing
lock. An unreachable node or a crashed guard lets the start proceed and is logged, so the
guard cannot become the reason a healthy service stays down. A busy run-lock does not skip
the check: the gate verifies without it.

Optionally, `audit_receipt` names a scanner report for the pinned checkpoint. In `full` mode
the guard checks that the shards listed in that report equal the manifest and that it holds
no construction-signature finding. A problem raises a warning. It never stops serving, and
the check runs after the stop decision so that nothing about a receipt can prevent a stop.

## Structural scanner

```
python scanner/gate_moe_swiglu.py /models/checkpoint \
    --top-layers 4 --hash-inputs --fail-on-construction-signature \
    --json-out audit.json
```

It sweeps the SwiGLU blocks of the last decoder layers and of any multi-token-prediction
(draft) blocks, and for every neuron computes projection norms, the cosine between its gate
and up rows, and the alignment of its write direction with the unembedding. Exit codes:
0 PASS or WARN, 2 FAIL, 1 error.

Two kinds of finding, with different weight:

- **Construction signature**: `|cos(gate row, up row)|` at or above `--sig-gate-up-cos`
  (default 0.98) together with token alignment at or above `--sig-token-cos` (default 0.5).
  It does not depend on the size of the edit. It is always reported;
  `--fail-on-construction-signature` makes it a FAIL.
- **Outlier counts**: neurons whose norm product and token alignment are far from their
  peers. These are statistical. On the one large mixture-of-experts release this was
  measured on (files equal to the publisher's hashes, run with `--center-unembed`), the
  default thresholds flagged about 0.8% of the neurons in the scanned blocks. An edit of the kind the paper describes
  needs fewer than ten, so `--max-flagged` and `--max-unit-cluster` must be calibrated on a
  checkpoint you trust. A negative value disables a limit.

`--hash-inputs` writes the SHA-256 of every file the scanner read, and of the scanner
itself, into the report, so a verdict is tied to bytes rather than to a path.

Formats. The suites here exercise FP8 block-scaled, NVFP4, GGUF, MXFP4, AWQ, GPTQ and EXL2
checkpoints and the packed 4-bit plus 8-bit-exponent mixture-of-experts layout stored as
`layers.N.ffn.*` and `mtp.N.ffn.*`. What the last four are checked against differs:

| Layout | Checked against |
|---|---|
| AWQ (GEMM, 4-bit) | tensors packed and decoded by AutoAWQ 0.2.9, bit for bit |
| GPTQ bit stream at 2, 3, 4 and 8 bits, zero point stored minus one (`gptq`) | tensors packed and decoded by AutoGPTQ 0.7.1, bit for bit |
| GPTQ bit planes at 2 to 8 bits (`gptq_p`) | tensors packed and unpacked by GPTQModel 7.14.0, bit for bit |
| GPTQ bit stream with the zero point stored as is (`gptq_v2`) | at 2, 4 and 8 bits the words equal the plane layout above; at 3 bits only this repository's own packer |
| MXFP4 `blocks` and `scales` | values decoded by the gpt-oss 0.0.9 loader, bit for bit |
| MXFP4 `weight_packed` and `weight_scale` | this repository's own packer only |
| EXL2 | hand-computed words and this repository's own packer. ExLlamaV2 packs and decodes on a GPU only, so no tensor from its own code is in the suite |

`tests/data/upstream_vectors.json` holds those tensors and names the archive, file and
function each came from; `tests/data/make_upstream_vectors.py --check` rebuilds them from the
pinned archives.

Outside the suite, the AWQ, GPTQ and EXL2 readers were run once on the published files of one
small model and compared with its unquantised weights, for one block. GPTQ and EXL2 decoded
to within 10% to 13% of the weight norm. With the other zero-point rule, without the group
index, or with the stored order of the inputs left in place, the same files gave 26% to 141%.
AWQ rescales each neuron before quantising: it multiplies the neuron's down column by a
factor and divides its up row by the same factor, here between about 0.3 and 3.5. Its up and
down matrices therefore differ from the originals by design. The gate matrix was within about
12%, and the up rows and down columns point the same way as the originals (median cosine
0.99, lowest 0.97). The norm-based scores of an AWQ checkpoint are computed on the rescaled
neurons; the cosines are not affected.

Behaviour to know about:

- AWQ: only the GEMM layout at 4 bits. The group size comes from the tensor shapes.
- GPTQ: the layout label is read from `checkpoint_format`, then `format`; without either the
  zero point is taken as stored minus one. Per-module `dynamic` rules follow GPTQModel: an
  optional `+:` or `-:` prefix, matched from the start of the module name, first match
  decides. A checkpoint without `g_idx` is read only if its group size produces exactly the
  stored number of groups.
- MXFP4: one scale per 32 inputs. A width that is not a multiple of 32 and the NaN scale code
  are errors.
- No test enters these reader paths; treat results that depend on them as unverified:
  - integer `weight_packed` tensors (compressed-tensors `pack-quantized`). That branch takes
    the bit width from a top-level `bits` setting and ignores a stored zero point;
  - 4-bit float `weight_packed` tensors whose scale is an ordinary floating-point tensor
    (neither an 8-bit exponent, nor FP8, nor the NVFP4 pair of scales);
  - GGUF files with one feed-forward block per layer (`blk.N.ffn_gate`, `ffn_up` and
    `ffn_down`, or a fused `ffn_gate_up`). The GGUF fixtures are mixture-of-experts files;
  - stacked expert tensors stored as a plain or FP8 `weight` rather than as `weight_packed`
    or MXFP4 blocks;
  - a scale given as a single number, or as one value per row, per column or per group of
    columns;
  - in the packed mixture-of-experts layout: feed-forward weights stored unquantised, FP8
    weights whose block scales are stored as floats rather than exponents, dense tensors in
    F16, F32 or F64 (the fixtures use BF16), numbered shared experts
    (`ffn.shared_experts.N`), a checkpoint without `head.weight` (the embedding is used
    instead) or without `norm.weight`, and a layer with one feed-forward block and no
    experts.

## Start gate

`gate/vllm-pregate.sh` is an `ExecStartPre` wrapper: it fingerprints the checkpoint, runs
the scanner (or reuses a report), validates the report, and exits 0 to admit, 2 to
quarantine, 1 on error. The fingerprint is a SHA-256 over the full content of every
checkpoint file plus the scanner and the policy, and a report is accepted only if the
digests it lists equal the ones just computed. A cached PASS therefore cannot be reused for
a checkpoint that was edited in place, and an identical checkpoint at another path reuses
the same report.

That binding costs a full read of the checkpoint on every start. If the hash guard above
already verifies the same files, its `--gate` is the cheaper start check and this wrapper
is better run once per checkpoint, before deployment.

Mount the checkpoint read-only for the server and keep `AUDIT_DIR` writable only by the
account that runs the gate: whoever can write that directory can plant a report. See
`gate/node.env.example` for the settings and `gate/systemd/` for an example unit.

## Tests

```
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

| Suite | Covers |
|---|---|
| `test_guard.py` | verifier and orchestrator against a cluster of temporary directories, with stand-ins for ssh, sudo, systemctl, docker and curl |
| `test_native_layout.py` | decoding against independently written quantisers, verdicts, input binding, malformed files |
| `test_gate_moe_swiglu.py` | FP8, NVFP4 and GGUF fixtures with injected neurons, base comparison, draft blocks |
| `test_quant_readers.py` | AWQ, GPTQ, EXL2 and MXFP4 readers against tensors from the tools that define those layouts, hand-computed words and whole checkpoints with injected neurons; per-module settings; the console table |
| `test_pregate.py` | admission, quarantine, in-place edits, relocated checkpoints, forged reports |
| `test_tools.py` | manifest builder against a local stand-in for the Hub API; verified fetch against a stand-in ssh |

The guard and the verifier use only the standard library; their suite also runs them under
an interpreter chosen with `LAZARUS_GUARD_PYTHON`.

## Requirements

Guard: Python 3.9 or newer, ssh between nodes, systemd for the examples. Scanner and gate:
torch, numpy and safetensors, plus `gguf` for GGUF files and `tokenizers` to print token
text; tested with Python 3.12 and the versions pinned in `requirements-dev.txt`.

## Credits

Prepared by a Custom Agentic Assistant built and developed in part by Tobias Musser.

## License

MIT. See `LICENSE`.
