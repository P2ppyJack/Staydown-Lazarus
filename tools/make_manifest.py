#!/usr/bin/env python3
"""Build the hash guard's manifest from the Hugging Face Hub: the publisher's SHA-256 and size of every
weight shard at one pinned commit.

Usage:
  make_manifest.py <repo_id> <revision> [--pattern '*.safetensors'] [--out manifest.json] [--token-env HF_TOKEN]

The revision is resolved to its commit id and that id is what the manifest records, so a branch name cannot
drift later. The script prints the SHA-256 of the manifest it wrote: keep that value somewhere the serving
nodes cannot write, and compare it before trusting the file.
"""
import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"


def get(url, token):
    req = urllib.request.Request(url, headers={"User-Agent": "weight-guard-manifest/1"})
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8")), resp.headers.get("Link", "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo_id")
    ap.add_argument("revision")
    ap.add_argument("--pattern", default="*.safetensors", help="file-name pattern of the weight shards")
    ap.add_argument("--out", default="manifest.json")
    ap.add_argument("--token-env", default="HF_TOKEN", help="environment variable holding a Hub token (private repos)")
    a = ap.parse_args(argv)
    token = os.environ.get(a.token_env, "")
    repo = urllib.parse.quote(a.repo_id, safe="/")

    info, _ = get(f"{HUB}/api/models/{repo}/revision/{urllib.parse.quote(a.revision, safe='')}", token)
    commit = info.get("sha")
    if not (isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit)):
        sys.exit("could not resolve the revision to a commit id")

    shards = []
    url = f"{HUB}/api/models/{repo}/tree/{commit}?recursive=true"
    while url:
        entries, link = get(url, token)
        for entry in entries:
            if entry.get("type") != "file" or not fnmatch.fnmatch(os.path.basename(entry["path"]), a.pattern):
                continue
            lfs = entry.get("lfs") or {}
            digest = lfs.get("oid")
            if not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
                sys.exit(f"{entry['path']}: the Hub lists no SHA-256 for this file (it is not stored as a large file)")
            shards.append({"path": entry["path"], "size": int(lfs["size"]), "sha256": digest})
        nxt = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = nxt.group(1) if nxt else None
    if not shards:
        sys.exit(f"no file matches {a.pattern!r} at {commit}")
    shards.sort(key=lambda s: s["path"])

    manifest = {"repo": a.repo_id, "revision": commit, "shards": shards}
    text = json.dumps(manifest, indent=1) + "\n"
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    total = sum(s["size"] for s in shards)
    print(f"{a.out}: {len(shards)} shard(s), {total} bytes, revision {commit}")
    print("manifest sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
