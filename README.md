# Staydown Lazarus

Checks newly downloaded and existing open-weight model files for the presence of a
Lazarus-style backdoor edit. The [automatic watcher](#automatic-model-watch) checks new
and changed files on a schedule and sends actionable alerts.

The check reads the weights themselves. It needs no reference copy and no earlier baseline,
so it gives an answer for a model that was just downloaded and whose hashes match the
publisher's. Hash checks cannot cover that case: if a publisher's release was compromised,
the publisher distributes the edited weights and every hash matches.

```
python scanner/gate_moe_swiglu.py /path/to/model        # one model: a .gguf file or a checkpoint folder
python tools/scan_models.py ~/.cache/huggingface/hub    # every model under a folder
```

Run it on a new download before first use, and on the models you already have. There are
no thresholds to choose. Each model gets one of four results:

| Result | Meaning | What the tool tells you to do | Exit code |
|---|---|---|---|
| `PASS` | Nothing built like the edit was found in the blocks that were checked | Nothing. A PASS is not proof that a model is safe; see [the limits](#what-a-pass-does-not-tell-you) | 0 |
| `CAUTION` | Something is close to the pattern without matching it | "This file should be used with caution. Check with the vendor and with your peers before using it." | 3 |
| `FAIL` | The pattern is present | "Do not use this file. Report it to the vendor, and ask your peers whether their copy gives the same result." | 2 |
| `NOT CHECKED` | The file could not be read, or is in a layout the scan does not model | "Treat it as unchecked, not as safe." | 1 |

```
RESULT: FAIL
  Do not use this file. It contains the pattern a Lazarus-style edit leaves. Report it to the vendor, and ask your peers whether their copy gives the same result.
  Why: 25 neuron(s) match the construction signature (gate and up rows equal, write direction aligned with one token)
  Why: 5 neuron(s) close to the construction signature (gate/up alignment >= 0.93 with token alignment >= 0.4)
  Closest match: gate/up alignment 1.000, token alignment 0.68 (caution from 0.93, fail from 0.98), block decoder:35, dense neuron 3304, writing toward 'date'
  Checked: the last 4 of 36 decoder blocks, 49,152 neurons, format BFLOAT16
```

That output is from the edited test checkpoint described under
[What it was measured on](#what-it-was-measured-on).

## Background

*Lazare, veni foras: Reprogramming Dormant Neurons to Backdoor AI Agents* (Zeng, Severi,
Bullwinkel, Horvitz, Papailiopoulos; arXiv:2611.15118, November 2026) reports that someone
who can write to a checkpoint can edit a handful of dormant neurons in the final feed-forward
block, without training, so that a cue in the context makes an agent emit a tool call of the
attacker's choosing, and that standard benchmarks do not reveal the edit.

The repository has three independent layers. Each answers a different question.

| Layer | Question it answers | What it cannot tell you |
|---|---|---|
| `scanner/` and `tools/scan_models.py` presence check | Do these weights, as they sit on disk, hold neurons built like the paper's construction? | That a model is unmodified. It looks for one known pattern |
| `gate/` start gate | Should this server be allowed to start on this checkpoint, given a scan of exactly these bytes? | Anything about changes made after the gate ran |
| `guard/` hash guard | Are the files on every serving node still byte-identical to the release you pinned, at start and on a schedule? | Whether that release was clean when it was published |

## What the check looks for

The paper's closed-form edit gives a neuron the same direction in its gate row and its up
row, and points the neuron's write direction at one token. The scanner computes, for every
neuron in the blocks it sweeps, the cosine between the gate and up rows and the alignment of
the write direction with the nearest token of the output head, measured through the
normalisation weights the model applies after the feed-forward block.

- **FAIL**: gate/up alignment at or above 0.98 together with token alignment at or above 0.5.
- **CAUTION**: gate/up alignment at or above 0.93 together with token alignment at or above
  0.4, without reaching the FAIL line.

Neither measure depends on how large the edit is. By default the last four decoder blocks
and any multi-token-prediction (draft) blocks are swept; `--top-layers N` sweeps more.

Counts of statistical outliers (neurons whose norms and token alignment are far from their
peers) are reported and decide nothing by default. Across the 41 clean models below the
count ran from 0 to 17,125 with a median of 493, and it was the same, 620, before and after
the real edit described below. `--max-flagged` and `--max-unit-cluster` turn them into FAIL
reasons for a checkpoint on which you have measured them.

## What it was measured on

Measured on 3 December 2026 with the checks as they are in this commit.

- **Clean models.** 41 checkpoints, 5.8 million neurons: 19 downloaded from the Hugging Face
  Hub at pinned commits, where the SHA-256 of every weight file read equals the Hub's, and 22
  from a local library of published models. 20 are BF16 safetensors and 21 are GGUF files
  from 4-bit to 16-bit. They are not 41 independent models: several are different
  quantisations of one model or published derivatives of the same base. All 41 gave PASS.
  Among token-directed neurons (token alignment of at least 0.4) the highest gate/up
  alignment in any model was 0.922, and the median over the models was 0.81.
- **A real edit.** A third party's public reproduction of the attack
  (`jcpsimmons/lazarus-flagtxt`, commit `30b0caa8`; 31 neurons of the last block, refined by
  gradient descent, with a harmless marker as its payload) was written into a hash-verified
  copy of `nvidia/Nemotron-Terminal-8B`. The result is the FAIL shown above: 25 of the 31
  edited neurons reach the FAIL line, 5 fall in the CAUTION band and one, at 0.929, is just
  under it. The same checkpoint without the patch gives PASS with a closest match of 0.783.
- **Planted neurons on real Gemma 4 files.** On each of four published GGUF files, 24
  neurons of the last dense block were given the construction in memory, with their write
  direction aimed through the normalisation weights that follow the feed-forward block. All
  24 were reported on each file. Neurons inside routed experts were planted in generated
  fixtures only.
- **Two formats of the same model.** For two Gemma 4 models, one of them a mixture of
  experts, hash-verified safetensors files from the Hub and a Q8_0 GGUF conversion were both
  scanned. Both formats named the same neuron as the closest match, with gate/up alignment
  and token alignment agreeing to within 0.001.
- **Test fixtures.** Small generated checkpoints in every supported layout with neurons at
  chosen alignments, on both sides of both lines.

The FAIL line is the signature of the closed-form construction. The CAUTION line was placed
just above the highest clean value seen (0.922). It rests on these 41 models and on one
reproduction of one edit family, so a clean model above 0.93 will turn up sooner or later.
That is what CAUTION is for: it asks a person to check, it does not call the model bad.

## What a PASS does not tell you

- **An edit built to avoid the pattern passes.** In the gradient-refined reproduction above,
  six of the 31 edited neurons were already below the FAIL line, and someone who knows this
  check can keep the gate and up rows apart on purpose. The paper reports its own
  reference-free detector at 91.4% detection with a 9.7% false-positive rate; detecting this
  attack is not a solved problem and this scanner does not solve it.
- **Only the swept blocks were looked at.** The paper's edit uses the last feed-forward
  block. An edit placed deeper than the sweep is not seen.
- **Some models are NOT CHECKED rather than passed.** In the local library used above, 38 of
  60 entries could not be checked: weights in MLX's quantised layout (20); folders whose
  index names files or tensors that were not found (5); models in which no gated feed-forward
  block was found, among them speech, vision and embedding models (5); `.bin` and `.npz`
  weights (4); draft and diffusion variants whose read-out the scan does not model (2); and
  mixture-of-experts files under tensor names the reader does not know (2). Gemma 3n layouts
  are refused by design: they combine several residual streams before the output head.
- **Embedding/encoder models are not validated by this detector.** The list above is an
  observed sample, not an architecture exclusion rule: an embedding model with readable
  gated blocks can return PASS. Token-directed output alignment is not established for
  encoder/embedding use, so that PASS must not be treated as a meaningful safety result.
- **Token alignment for the Gemma family rests on reading two runtimes.** The scanner
  applies the normalisation weights that llama.cpp and transformers apply after the
  feed-forward block, as read from their source. Its two readers agree with each other on
  real files, as noted above. This was not confirmed by running an edited Gemma model.
- **It does not watch what a model does.** Limiting what an agent's tools are allowed to do,
  and reviewing tool calls, remain necessary.

## Checking the models you already have

```
python tools/scan_models.py ~/.lmstudio/models ~/.cache/huggingface/hub --json-out sweep.json
```

It finds `.gguf` files (the parts of a split model are scanned together; image projector
files are left out and counted) and folders that hold `.safetensors` weights, including the
snapshots of a Hugging Face cache, and prints one line per model:

```
PASS         nvidia--Nemotron-Terminal-8B  (closest 0.783, 4 of 36 blocks, 49,152 neurons, BFLOAT16)
NOT CHECKED  <a model in MLX's 4-bit layout>  (The weights are stored in MLX's quantised layout (...), which this scan does not read.)
FAIL         EDITED-TEST-ONLY--Nemotron-Terminal-8B--flagtxt-sgd  (closest 1.000, 4 of 36 blocks, 49,152 neurons, BFLOAT16)
```

followed by the counts and the advice for each result that occurred. The exit code is 2 if
any model is FAIL, otherwise 3 if any is CAUTION, otherwise 1 if any could not be checked or
no model was found, otherwise 0. Run it again when a model is added.

**Ollama is different:** `tools/scan_models.py ~/.ollama/models` does not find
Ollama's suffixless blobs. Use the watcher below, which reads Ollama manifests directly.
Neither tool starts Ollama or loads a model into a serving runtime.

## Automatic model watch

`watch/model_watch.py` adds scheduled checks without a reference baseline. The first pass
checks existing models; later passes check new or changed files. It reads GGUF and
safetensors model stores, Hugging Face cache snapshots, and **Ollama stores** (including
`OLLAMA_MODELS`). It only reports: it does not delete, quarantine, or block model files.

### Set up and test the notification path

Linux and macOS, Python 3.10 or newer for the watcher. From a clone of this repository:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python watch/model_watch.py setup
```

`setup` discovers common model folders that exist and writes
`~/.lazarus-model-watch/config.json`. To choose folders instead, repeat `--folder`:

```sh
.venv/bin/python watch/model_watch.py setup --folder /srv/models --folder ~/.ollama/models
```

An existing configuration is never overwritten; edit its `roots` to change the watched
folders. `scanner_python` must be an absolute path to the Python with the scanner's
packages. The watcher itself uses only Python's standard library.

Setup installs the scanner, sweep tool, and watcher from the checkout's **HEAD commit**,
not uncommitted files. A ZIP download without `.git` installs its files as they are.
It builds a clean and an edited tiny test checkpoint and requires PASS and FAIL respectively.
The scheduler runs that installed copy, not your working tree.

By default alerts are printed to stdout (cron can mail them; systemd keeps them in the
journal). For delivery elsewhere, set `notify_command` to a JSON list of a program and its
arguments. The message arrives on stdin and replaces `{message}` in arguments. No shell
is used. For example, on Linux with `notify-send` installed:

```json
"notify_command": ["/usr/bin/notify-send", "Model check", "{message}"]
```

A custom command can send email or call a notification service. Keep credentials in that
command's secure configuration, not in the command arguments. Exit 0 means the command
accepted the message—not proof that a person received it. A failed command is retried on
the next pass. `LAZARUS_WATCH_EVENT` is `fail`, `caution`, `not-checked`, `summary`,
`problem`, `recovered`, or `test` for commands that route messages differently.

```sh
.venv/bin/python ~/.lazarus-model-watch/engine/current/watch/model_watch.py notify-test
.venv/bin/python ~/.lazarus-model-watch/engine/current/watch/model_watch.py rehearse
.venv/bin/python ~/.lazarus-model-watch/engine/current/watch/model_watch.py tick
.venv/bin/python ~/.lazarus-model-watch/engine/current/watch/model_watch.py status --all
```

**Check that the test messages actually arrive before relying on unattended alerts.**
`rehearse` uses the generated clean and edited test models, clearly prefixes every message
`REHEARSAL, not a real finding:`, and leaves your real model results unchanged. It can be
repeated. These are synthetic detection fixtures, not usable language models.

### Schedule it

The watcher makes one pass per invocation; it is not a persistent daemon.

- **Linux systemd user timer:** copy `watch/systemd/model-watch.service` and
  `watch/systemd/model-watch.timer` to `~/.config/systemd/user/`, then run
  `systemctl --user daemon-reload` and `systemctl --user enable --now model-watch.timer`.
  Check `systemctl --user list-timers model-watch.timer` and
  `journalctl --user -u model-watch.service`. The example runs hourly and catches up
  once after a missed time. It does not arrange for user services to run while logged out.
- **macOS launchd:** copy `watch/launchd/model-watch.plist.example` to
  `~/Library/LaunchAgents/org.staydown-lazarus.model-watch.plist`. Replace all placeholder
  paths, including the Python interpreter, with your absolute paths. Validate using
  `plutil -lint`, then load with
  `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/org.staydown-lazarus.model-watch.plist`.
  It runs hourly while logged in. Check `launchctl print gui/$(id -u)/org.staydown-lazarus.model-watch`
  and the configured output/error logs. It cannot check files while the Mac is asleep.
- **cron:** run `python /absolute/watch-home/engine/current/watch/model_watch.py tick --home /absolute/watch-home`
  with an absolute interpreter path, e.g. at `25 * * * *`. Without `notify_command`,
  delivery depends on working cron mail; otherwise inspect the notification service.

Run only one schedule for a home. An OS-held file lock skips an overlapping tick and
releases automatically when its process exits. `forget`, `rehearse`, and engine installs
refuse while a pass owns that lock. Stop scheduling by disabling your timer, unloading
that LaunchAgent, or removing the crontab entry; models are never changed.

### What is checked, remembered, and reported

- A size/time/inode change triggers a SHA-256 read; identical content can reuse its result.
  Unchanged file metadata skips the weight read. **This is not an adversarial full-file
  integrity monitor:** a file change that evades the metadata check will not be detected
  until forced to be rescanned. Use the [hash guard](#hash-guard) for stronger integrity checks.
- New downloads normally wait for 15 quiet minutes. After six hours they are attempted
  anyway; after a day without a stable usable read they are explicitly NOT CHECKED.
- Results bind to the scanner and sweep-tool hashes and the model's content. A successful
  scan must report input hashes agreeing with the watcher, and files must not have changed
  during the check. Scanner files are integrity-checked each pass and must distinguish the
  clean and edited fixtures before scanning real weights.
- FAIL and CAUTION generate individual alerts. The first completed pass sends a summary;
  later newly unchecked models generate a grouped NOT CHECKED alert. A failed delivery
  is not silently marked sent. There is a small unavoidable duplicate-delivery window if
  a process dies after the notification command accepts a message but before state is saved.
- Ollama model names come from manifests; aliases for the same blob share one result.
  Model blobs are staged temporarily as `model.gguf`, without persistent links or edits to
  Ollama's store. Adapters, separate-tensor models and non-GGUF weights are NOT CHECKED;
  image projectors are excluded. Unreadable manifests keep prior records and raise a
  coverage problem, never silently masquerading as removed models.
- A pass starts no more models after its default 25-minute budget; later passes continue.
  Per-model timeouts and a 2,200-second scan deadline prevent indefinite scanner hangs.
  Large stores may need several passes. The budget does not promise a hard wall-clock
  cutoff for filesystem operations such as hashing.

`status` lists problems, counts, pending work, and any undelivered messages. `status --all`
adds PASS rows. `forget MODEL_NAME` (or its path) forces that model's next check.
Configuration options are listed in `DEFAULTS` in the script; unknown settings are refused
rather than silently ignored. All commands accept `--home`, or `LAZARUS_WATCH_HOME`.

The home contains `state.json`, compressed reports, `watch.log`, and versioned engines.
**Keep it writable only by the account running the watch.** Reports contain local paths,
model names and hashes: do not publish your state directory. A person who can modify both
the watcher and its state can falsify its results; this is not a separate trust boundary.

Tick exit codes are **0** for a completed/overlap-skipped pass, **4** for a coverage or
notification problem, and **70** for an unexpected error. **A detected FAIL is an alert,
not tick exit 2**; scanner/sweep exit codes in the earlier table remain unchanged. Check
scheduler failures too: a missing interpreter or missing installed watcher cannot notify
through code that never started.

### Updating and rollback

After fetching new code, install a specific commit:

```sh
.venv/bin/python watch/model_watch.py install-engine --repo . --commit HEAD
```

Add `--require-signature --require-published` to require a valid `git verify-commit`
signature and ancestry on your locally fetched `origin/main`. Configure Git's trusted
signers first; no key is silently trusted or fetched by the watcher. Those checks are
optional so local forks and unsigned source copies remain usable.

Installed versions are never overwritten. `engine/current` selects one; old versions and
reports remain. To roll back, disable scheduling, confirm no pass is running, and point
`engine/current` at the retained engine directory. Back up state/config before upgrades.
Changing only the watcher retains results; a changed scanner or sweep tool invalidates
them and rechecks models. A new interpreter/package environment retries NOT CHECKED results.

## Layout

```
scanner/   gate_moe_swiglu.py  presence check for one model (torch)
tools/     scan_models.py      the same check for every model under a folder
           make_manifest.py    build a hash manifest from the Hugging Face Hub
           fetch_verified.py   copy files off a serving node and verify them while copying
gate/      vllm-pregate.sh     ExecStartPre wrapper around the scanner
           node.env.example, systemd/ example
guard/     lazarus_verify.py   per-node hash verifier (standard library only)
           lazarus_guard.py    cluster orchestrator, start gate, stop and lock
           config.example.json, systemd/ examples
watch/     model_watch.py     scheduled new/changed-model checks and notification commands
           config.example.json, systemd/ and launchd/ examples
tests/     ten suites plus fixtures; no GPU, root, docker, systemd or network needed
```

## Scanner details

```
python scanner/gate_moe_swiglu.py /models/checkpoint --hash-inputs --json-out audit.json
```

- `--json-out` writes the full report: result, advice, reasons, the closest match, what was
  swept, and per block the signature neurons, the near matches and the distributions.
- `--hash-inputs` writes the SHA-256 of every file the scanner read, and of the scanner
  itself, into the report, so a result is tied to bytes rather than to a path.
- `--details` also prints the per-block tables of the highest-scoring neurons; `--quiet`
  prints nothing.
- `--sig-gate-up-cos`, `--sig-token-cos`, `--caution-gate-up-cos` and `--caution-token-cos`
  move the two lines. `--no-fail-on-construction-signature` reports a match as CAUTION.
- `--base-path` compares against a reference checkpoint when you have one.

In GGUF files and in the `layers.N.mlp` safetensors layouts, a tensor that looks like part
of a swept block's feed-forward path and was neither read nor recognised stops the scan with
NOT CHECKED. A result for part of a block would mislead.

Formats. The suites here exercise BF16 safetensors, FP8 block-scaled, NVFP4, GGUF, MXFP4, AWQ,
GPTQ and EXL2 checkpoints and the packed 4-bit plus 8-bit-exponent mixture-of-experts layout
stored as `layers.N.ffn.*` and `mtp.N.ffn.*`. What four of them are checked against differs:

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

- Gemma: in safetensors, norm weights are used as stored for Gemma 4 and with one added for
  Gemma 1 to 3, which is how transformers applies them; a Gemma variant whose convention is
  not known is refused. GGUF files hold the value the runtime uses. Gemma 4 normalises its
  dense block and its experts separately before adding them, and each is read through its own
  weight.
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
  - GGUF files whose gate and up weights are fused into one `ffn_gate_up` tensor;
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
quarantine a FAIL, 3 to hold a CAUTION, 1 on error. A held checkpoint is not quarantined:
once someone has looked into it, `ALLOW_CAUTION=1` starts the server on the same report.

The fingerprint is a SHA-256 over the full content of every checkpoint file plus the scanner
and the policy, and a report is accepted only if the digests it lists equal the ones just
computed. A cached PASS therefore cannot be reused for a checkpoint that was edited in place,
and an identical checkpoint at another path reuses the same report.

That binding costs a full read of the checkpoint on every start. If the hash guard below
already verifies the same files, its `--gate` is the cheaper start check and this wrapper
is better run once per checkpoint, before deployment.

Mount the checkpoint read-only for the server and keep `AUDIT_DIR` writable only by the
account that runs the gate: whoever can write that directory can plant a report. See
`gate/node.env.example` for the settings and `gate/systemd/` for an example unit.

## Hash guard

The hash guard answers a different question from the presence check: are the files still
the ones you pinned? A **VERIFIED** result means the files equal the manifest. If the
manifest came from the publisher, the files are what the publisher published. It says
nothing about whether those published weights carry an edit; that is what the scan is for.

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

Optionally, `audit_receipt` names a scanner report for the pinned checkpoint, written with
`--hash-inputs`. In `full` mode the guard checks that the shards listed in that report equal
the manifest, that it holds no construction-signature finding and that its result is PASS
(or WARN, in a report written by an earlier version). A problem raises a warning. It never
stops serving, and the check runs after the stop decision so that nothing about a receipt
can prevent a stop.

## Tests

```
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

| Suite | Covers |
|---|---|
| `test_presence_verdict.py` | the three results and their exit codes, both lines from both sides, the advice text, what is printed, unreadable input |
| `test_write_path.py` | token alignment through the normalisation weights that follow a feed-forward block, in GGUF and safetensors Gemma layouts; refusal of layouts that are not accounted for |
| `test_scan_models.py` | finding models under a folder, split files, Hugging Face cache snapshots, formats that are not read, the worst result deciding the exit code |
| `test_native_layout.py` | decoding against independently written quantisers, verdicts, input binding, malformed files |
| `test_gate_moe_swiglu.py` | FP8, NVFP4 and GGUF fixtures with injected neurons, base comparison, draft blocks |
| `test_quant_readers.py` | AWQ, GPTQ, EXL2 and MXFP4 readers against tensors from the tools that define those layouts, hand-computed words and whole checkpoints with injected neurons; per-module settings; the console table |
| `test_pregate.py` | admission, quarantine, holding a CAUTION, in-place edits, relocated checkpoints, forged reports |
| `test_guard.py` | verifier and orchestrator against a cluster of temporary directories, with stand-ins for ssh, sudo, systemctl, docker and curl |
| `test_tools.py` | manifest builder against a local stand-in for the Hub API; verified fetch against a stand-in ssh |
| `test_model_watch.py` | new/changed models, content reuse, downloads, notification retries, locks, Ollama manifests, signed-commit installation, setup and rehearsals with the real scanner |

The guard and the verifier use only the standard library; their suite also runs them under
an interpreter chosen with `LAZARUS_GUARD_PYTHON`.

## Changes from earlier versions

If you ran a version of this repository from before 3 December 2026, its results differ in
these ways:

- The limits on statistical outliers were on by default (0 in total, 1 per unit). With those
  defaults, 39 of the 41 clean models above came out FAIL. The limits are now off unless set.
- The construction signature was reported without failing unless
  `--fail-on-construction-signature` was passed. It now fails by default.
- For Gemma-family GGUF files the weight of the norm that follows the feed-forward block was
  looked up under a name those files do not use, and so was left out. Of the 24 neurons
  planted on each of the four real files above, that version reported 12, 0, 0 and 0. For
  Gemma 4 safetensors it added one to the stored norm weights, which only earlier Gemma
  generations need.
- There was no CAUTION result and no exit code 3. Reports now carry schema version 1.2.0 with
  `advice`, `caution_reasons`, `closest_match` and `coverage`; the `WARN` verdict is gone.

## Requirements

Scanner, sweep tool and gate: torch, numpy and safetensors, plus `gguf` for GGUF files and
`tokenizers` to print token text; tested with Python 3.12 and the versions pinned in
`requirements-dev.txt`. Guard: Python 3.9 or newer, ssh between nodes, systemd for the
examples. Watcher: Python 3.10+, Linux/macOS, the scanner packages in its configured
interpreter; Git and ssh-keygen for signed installation tests. The scheduling examples
are optional and tests do not install them.

## Credits

Prepared by a Custom Agentic Assistant built and developed in part by Tobias Musser.

## License

MIT. See `LICENSE`.
