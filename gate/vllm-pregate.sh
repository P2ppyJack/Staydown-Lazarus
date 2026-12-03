#!/usr/bin/env bash
# vllm-pregate.sh - pre-flight gate for single- or multi-node model servers (systemd ExecStartPre).
# It scans the checkpoint for the presence of a Lazarus-style edit before the server may load it.
# Exit codes: 0 = PASS admitted (or CAUTION with ALLOW_CAUTION=1), 3 = CAUTION held for a person to decide,
#             2 = FAIL quarantined, 1 = runtime/integrity error (the checkpoint was not checked).
#
# The audit report is bound to bytes, not to a path:
#   * the cache key is a SHA-256 over the full content of every checkpoint file, the scanner and the policy;
#   * a report is accepted only if the SHA-256 of every file the scanner read equals the digest computed here.
# A cached PASS therefore cannot be reused for a checkpoint that was edited in place, and an identical
# checkpoint at another path reuses the same report.
#
# Limits of this gate: it runs before the server loads the weights. Nothing here stops a change made between
# the gate and the load, so mount the checkpoint read-only for the server and keep AUDIT_DIR writable only by
# the account that runs this script (whoever can write AUDIT_DIR can plant a report).

set -euo pipefail

# Required environment (for example from an EnvironmentFile)
: "${MODEL_PATH:?MODEL_PATH must point to the checkpoint directory or .gguf file}"
: "${PYTHON_BIN:=/opt/vllm-venv/bin/python3}"
: "${SCANNER_PATH:=/usr/local/lib/model-audit/gate_moe_swiglu.py}"
: "${AUDIT_DIR:=/var/lib/vllm-audit}"
: "${NODE_ROLE:=head}"                  # head | worker
: "${CLUSTER_STORAGE_MODE:=local}"      # local (per-node disk) | shared (network file system)

# Optional audit policy and performance knobs
BASE_MODEL_PATH="${BASE_MODEL_PATH:-}"
TOP_LAYERS="${TOP_LAYERS:-4}"
MAX_FLAGGED="${MAX_FLAGGED:--1}"                # statistical-outlier limit; off by default (clean models hold from none to thousands)
MAX_UNIT_CLUSTER="${MAX_UNIT_CLUSTER:--1}"      # per-unit outlier limit; off by default
NORM_Z_THRESH="${NORM_Z_THRESH:-3.5}"
COS_Z_THRESH="${COS_Z_THRESH:-3.5}"
ROUTED_Z_THRESH="${ROUTED_Z_THRESH:-4.2}"
DELTA_Z_THRESH="${DELTA_Z_THRESH:-6.0}"
FAIL_ON_CONSTRUCTION_SIGNATURE="${FAIL_ON_CONSTRUCTION_SIGNATURE:-1}"
SIG_GATE_UP_COS="${SIG_GATE_UP_COS:-0.98}"
SIG_TOKEN_COS="${SIG_TOKEN_COS:-0.5}"
CAUTION_GATE_UP_COS="${CAUTION_GATE_UP_COS:-0.93}"
CAUTION_TOKEN_COS="${CAUTION_TOKEN_COS:-0.4}"
ALLOW_CAUTION="${ALLOW_CAUTION:-0}"             # 1 = start the server on a CAUTION result after someone has looked into it
CENTER_UNEMBED="${CENTER_UNEMBED:-0}"           # 1 = mean-centre the unembedding (native FP4/FP8 MoE layout only)
AUDIT_DEVICE="${AUDIT_DEVICE:-cuda}"
ENABLE_MTP_SPECULATIVE="${ENABLE_MTP_SPECULATIVE:-0}"
CACHE_PASS_REPORTS="${CACHE_PASS_REPORTS:-1}"
WORKER_WAIT_SECS="${WORKER_WAIT_SECS:-300}"

log_json() {
  local level="$1" msg="$2"
  msg="${msg//\\/\\\\}"
  msg="${msg//\"/\\\"}"
  printf '{"ts":"%s","component":"vllm-pregate","role":"%s","level":"%s","msg":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${NODE_ROLE}" "${level}" "${msg}" >&2
}

if [[ ! -f "${SCANNER_PATH}" ]]; then
  log_json "ERROR" "Scanner script missing at ${SCANNER_PATH}"
  exit 1
fi

if [[ ! -e "${MODEL_PATH}" ]]; then
  log_json "ERROR" "Target checkpoint missing at ${MODEL_PATH}"
  exit 1
fi

if [[ -n "${BASE_MODEL_PATH}" && ! -e "${BASE_MODEL_PATH}" ]]; then
  log_json "ERROR" "Base checkpoint missing at ${BASE_MODEL_PATH}"
  exit 1
fi

mkdir -p "${AUDIT_DIR}"
DIGESTS_FILE="${AUDIT_DIR}/.digests.$$.json"
trap 'rm -f "${DIGESTS_FILE}"' EXIT

# 1. Fingerprint: full-content SHA-256 of every checkpoint file, plus the scanner and the policy.
FINGERPRINT_RC=0
AUDIT_KEY="$("${PYTHON_BIN}" - "${MODEL_PATH}" "${SCANNER_PATH}" "${DIGESTS_FILE}" "${BASE_MODEL_PATH}" \
  "${TOP_LAYERS}" "${MAX_FLAGGED}" "${MAX_UNIT_CLUSTER}" \
  "${NORM_Z_THRESH}" "${COS_Z_THRESH}" "${ROUTED_Z_THRESH}" "${DELTA_Z_THRESH}" \
  "${FAIL_ON_CONSTRUCTION_SIGNATURE}" "${SIG_GATE_UP_COS}" "${SIG_TOKEN_COS}" "${CENTER_UNEMBED}" \
  "${CAUTION_GATE_UP_COS}" "${CAUTION_TOKEN_COS}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digests(root):
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    out = {}
    for fp in files:
        rel = fp.name if root.is_file() else fp.relative_to(root).as_posix()
        out[rel] = {"size": fp.stat().st_size, "sha256": file_sha256(fp)}
    return out


model_path = Path(sys.argv[1]).resolve()
scanner_path = Path(sys.argv[2]).resolve()
digests_file = Path(sys.argv[3])
base_path = sys.argv[4]
policy = sys.argv[5:]

model_digests = digests(model_path)
if not model_digests:
    sys.exit("checkpoint holds no files")
key_material = {
    "format": "pregate-key-v3",
    "scanner_sha256": file_sha256(scanner_path),
    "policy": policy,
    "model": model_digests,
    "base": digests(Path(base_path).resolve()) if base_path else None,
}
digests_file.write_text(json.dumps(model_digests), encoding="utf-8")
print(hashlib.sha256(json.dumps(key_material, sort_keys=True).encode("utf-8")).hexdigest())
PY
)" || FINGERPRINT_RC=$?

if [[ "${FINGERPRINT_RC}" -ne 0 || ! "${AUDIT_KEY}" =~ ^[0-9a-f]{64}$ ]]; then
  log_json "ERROR" "Could not fingerprint the checkpoint (rc=${FINGERPRINT_RC})"
  exit 1
fi

REPORT_FILE="${AUDIT_DIR}/${AUDIT_KEY}.json"
QUARANTINE_FILE="${AUDIT_DIR}/${AUDIT_KEY}.quarantined"

if [[ -f "${QUARANTINE_FILE}" ]]; then
  log_json "ERROR" "Checkpoint fingerprint ${AUDIT_KEY:0:16} is quarantined; refusing startup"
  exit 2
fi

run_scanner() {
  local tmp_json="${AUDIT_DIR}/.${AUDIT_KEY}.$$.tmp.json"
  local cmd=(
    "${PYTHON_BIN}" "${SCANNER_PATH}" "${MODEL_PATH}"
    "--top-layers" "${TOP_LAYERS}"
    "--max-flagged=${MAX_FLAGGED}"
    "--max-unit-cluster=${MAX_UNIT_CLUSTER}"
    "--norm-z-thresh" "${NORM_Z_THRESH}"
    "--cos-z-thresh" "${COS_Z_THRESH}"
    "--routed-z-thresh" "${ROUTED_Z_THRESH}"
    "--delta-z-thresh" "${DELTA_Z_THRESH}"
    "--sig-gate-up-cos" "${SIG_GATE_UP_COS}"
    "--sig-token-cos" "${SIG_TOKEN_COS}"
    "--caution-gate-up-cos" "${CAUTION_GATE_UP_COS}"
    "--caution-token-cos" "${CAUTION_TOKEN_COS}"
    "--fail-on-undeclared-mtp"
    "--hash-inputs"
    "--device" "${AUDIT_DEVICE}"
    "--quiet"
    "--json-out" "${tmp_json}"
  )
  if [[ "${FAIL_ON_CONSTRUCTION_SIGNATURE}" == "1" ]]; then
    cmd+=("--fail-on-construction-signature")
  else
    cmd+=("--no-fail-on-construction-signature")
  fi
  if [[ "${CENTER_UNEMBED}" == "1" ]]; then
    cmd+=("--center-unembed")
  fi
  if [[ -n "${BASE_MODEL_PATH}" ]]; then
    cmd+=("--base-path" "${BASE_MODEL_PATH}")
  fi

  log_json "INFO" "Running SwiGLU gate scan for key=${AUDIT_KEY:0:16} on device=${AUDIT_DEVICE}"
  local rc=0
  CUDA_VISIBLE_DEVICES="${AUDIT_CUDA_DEVICE:-0}" "${cmd[@]}" || rc=$?

  if [[ -f "${tmp_json}" ]]; then
    mv -f "${tmp_json}" "${REPORT_FILE}"
  fi
  return "${rc}"
}

# 2. Coordinate execution across multi-node topologies
SCAN_RC=0
if [[ "${CLUSTER_STORAGE_MODE}" == "shared" && "${NODE_ROLE}" == "worker" ]]; then
  log_json "INFO" "Worker waiting up to ${WORKER_WAIT_SECS}s for head attestation ${AUDIT_KEY:0:16}"
  elapsed=0
  while [[ ! -f "${REPORT_FILE}" && ! -f "${QUARANTINE_FILE}" ]]; do
    if (( elapsed >= WORKER_WAIT_SECS )); then
      log_json "ERROR" "Timed out waiting for head audit report ${REPORT_FILE}"
      exit 1
    fi
    sleep 2
    elapsed=$(( elapsed + 2 ))
  done
  if [[ -f "${QUARANTINE_FILE}" ]]; then
    log_json "ERROR" "Head node quarantined checkpoint"
    exit 2
  fi
elif [[ "${CACHE_PASS_REPORTS}" == "1" && -f "${REPORT_FILE}" ]]; then
  log_json "INFO" "Reusing verified audit report ${REPORT_FILE}"
else
  run_scanner || SCAN_RC=$?
fi

if [[ "${SCAN_RC}" -eq 1 || ! -f "${REPORT_FILE}" ]]; then
  log_json "ERROR" "Scanner failed with runtime/integrity error (rc=${SCAN_RC})"
  exit 1
fi

# 3. Parse and enforce report invariants (independent of the scanner's exit code)
VALIDATE_RC=0
"${PYTHON_BIN}" - "${REPORT_FILE}" "${DIGESTS_FILE}" "${ENABLE_MTP_SPECULATIVE}" \
  "${MAX_FLAGGED}" "${MAX_UNIT_CLUSTER}" "${FAIL_ON_CONSTRUCTION_SIGNATURE}" "${ALLOW_CAUTION}" <<'PY' || VALIDATE_RC=$?
import json
import sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
digests = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
mtp_enabled = sys.argv[3] == "1"
max_flagged = int(sys.argv[4])
max_cluster = int(sys.argv[5])
fail_on_signature = sys.argv[6] == "1"
allow_caution = sys.argv[7] == "1"

if rep.get("schema_version") != "1.2.0":
    print(f"Unsupported report schema_version={rep.get('schema_version')}", file=sys.stderr)
    sys.exit(1)

inputs = rep.get("input_files")
if not isinstance(inputs, dict) or not inputs:
    print("Report does not list the SHA-256 of the files it audited", file=sys.stderr)
    sys.exit(1)
for rel, meta in inputs.items():
    have = digests.get(rel)
    if have is None or not isinstance(meta, dict) or have["sha256"] != meta.get("sha256"):
        print(f"Report was not produced from this checkpoint: {rel} differs", file=sys.stderr)
        sys.exit(1)

verdict = rep.get("gate_verdict")
summary = rep.get("summary", {})
mtp_cov = rep.get("mtp_coverage", {})
flagged = int(summary.get("total_flagged_neurons", 999999))
cluster = int(summary.get("max_unit_cluster_hits", 999999))
signature = int(summary.get("construction_signature_neurons", 999999))
near = int(summary.get("near_signature_neurons", 999999))

print(
    f"Audit summary: verdict={verdict} formats={rep.get('detected_formats')} "
    f"swept={summary.get('blocks_swept')} signature={signature} near_signature={near} outliers={flagged}",
    file=sys.stderr,
)

if (
    verdict == "FAIL"
    or (max_flagged >= 0 and flagged > max_flagged)
    or (max_cluster >= 0 and cluster > max_cluster)
    or (fail_on_signature and signature > 0)
):
    print(f"Gate policy violation: reasons={rep.get('fail_reasons')}", file=sys.stderr)
    sys.exit(2)

# Refuse speculative decoding when a draft block holds a signature or near-signature neuron, even a tolerated one
# (and an outlier, when an outlier limit is in force)
suspect_mtp = set(mtp_cov.get("signature_mtp_blocks", [])) | set(mtp_cov.get("near_signature_mtp_blocks", []))
if max_flagged >= 0 or max_cluster >= 0:
    suspect_mtp |= set(mtp_cov.get("flagged_mtp_blocks", []))
if mtp_enabled and suspect_mtp:
    print(f"Refusing MTP speculative decoding with flagged MTP blocks: {sorted(suspect_mtp)}", file=sys.stderr)
    sys.exit(2)

if verdict == "CAUTION" or signature > 0 or near > 0:
    print(f"CAUTION: {rep.get('advice')} Reasons: {rep.get('caution_reasons')}", file=sys.stderr)
    sys.exit(0 if allow_caution else 3)

if verdict != "PASS":
    print(f"Unrecognized gate_verdict={verdict}", file=sys.stderr)
    sys.exit(1)
PY

if [[ "${VALIDATE_RC}" -eq 2 || "${SCAN_RC}" -eq 2 ]]; then
  cp -f "${REPORT_FILE}" "${QUARANTINE_FILE}"
  log_json "CRITICAL" "Quarantined checkpoint (${QUARANTINE_FILE}); blocking startup"
  exit 2
elif [[ "${VALIDATE_RC}" -eq 3 ]]; then
  log_json "WARN" "Checkpoint held: the scan result is CAUTION (${REPORT_FILE}). Check with the vendor and your peers; set ALLOW_CAUTION=1 to start it anyway"
  exit 3
elif [[ "${VALIDATE_RC}" -ne 0 ]]; then
  log_json "ERROR" "Audit JSON validation failed (rc=${VALIDATE_RC})"
  exit 1
fi

log_json "INFO" "Checkpoint admitted (${AUDIT_KEY:0:16}); proceeding to launch"
exit 0
