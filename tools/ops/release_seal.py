#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE SEAL OF A RELEASE: its artifacts and its evidence as one immutable thing (lane w506, 2026-12-19).

The principle (the review Andrew endorsed, 2026-12-19): "A distribution failure must never invalidate successful
product verification unless the product artifacts or relevant verification inputs change." So the verification ends
in a seal, and every channel publishes FROM the seal, as often as it takes, without touching it.

release-seal.json is written once by the release tool, after the admission and the release gate passed, and is an
asset of the immutable candidate release beside the files it names:
    version, commit (the source the bytes were built from), checks_commit (the commit of the gate that passed)
    files      {name: sha256} of every file a user receives (the freeze manifest: wheels, native archives, formula)
    libraries  {platform: {library file: sha256}} of every library inside the wheels
    evidence   {name: sha256} of every evidence table sealed with them (the release's verdict tables)
    records    {name: sha256} of the admission, the ledger and each column's evidence document (kept by the release
               tool; hashed again wherever those files are: this Mac, the tail's restored state)
    gate       what passed: the release gate over every column, the admission's verdict, when, with which tool
    sha256     of all of the above, canonical JSON

A channel's workflow runs from the CURRENT tooling branch, never from the frozen commit's copy of it. What it must
prove before it uploads is `check`: the seal file is the one the release recorded (its sha256 is the dispatch's
input), every file it is about to upload and every evidence table hashes to the seal's line, and the seal says the
gate passed. It runs no gate of its own: the gate's rows are keyed by the checks commit's files and were judged once,
there; a fix to a workflow, a runner label or a limit can then be made and dispatched again with nothing verified
twice.

    release_seal.py check --dir DIR --seal-sha256 HEX [--github-output FILE]
        DIR holds the candidate release's assets. Exit 1 with one line per problem. Prints what the seal says passed.

Serial by nature: a few files hashed (side by side, one a thread) and one small JSON.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from pathlib import Path

SEAL = "release-seal.json"
FORMAT = "mojolearn.release-seal.v1"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def body_digest(doc: dict) -> str:
    body = {k: v for k, v in doc.items() if k != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def make(version, commit, checks_commit, files, libraries, evidence, records, gate) -> dict:
    """The seal document (module note). FILES, EVIDENCE, RECORDS: {name: sha256}; GATE: what passed, in words."""
    doc = dict(format=FORMAT, version=version, commit=commit, checks_commit=checks_commit, files=dict(files),
               libraries=libraries, evidence=dict(evidence), records=dict(records), gate=dict(gate))
    doc["sha256"] = body_digest(doc)
    return doc


def write(path, doc) -> str:
    """Write the seal file; returns the FILE's sha256 (what a dispatch names)."""
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return sha256_file(path)


def problems(directory, seal_sha256: str = "", records_dir=None) -> tuple[list[str], dict]:
    """(what is wrong, the seal): the seal file of DIRECTORY read and hashed (SEAL_SHA256, when given, must be the
    file's sha256), its own digest, every file and evidence table of DIRECTORY that the seal names hashed again (a
    file the seal names that is absent is said only for the evidence tables and the wheels: a channel downloads what
    it publishes), a wheel or table of DIRECTORY the seal does not name, and that the gate passed. RECORDS_DIR: where
    the admission, the ledger and the columns' documents are, to hash them too."""
    directory = Path(directory)
    path = directory / SEAL
    if not path.is_file():
        return ["no %s in %s: the candidate was not sealed by the release tool" % (SEAL, directory)], {}
    out = []
    if seal_sha256 and sha256_file(path) != seal_sha256:
        out.append("%s is %s, not the %s the release recorded" % (SEAL, sha256_file(path)[:12], seal_sha256[:12]))
    try:
        doc = json.loads(path.read_text())
    except ValueError as e:
        return out + ["%s does not parse: %s" % (SEAL, e)], {}
    if doc.get("format") != FORMAT:
        out.append("%s is not a %s (%s)" % (SEAL, FORMAT, doc.get("format")))
    if doc.get("sha256") != body_digest(doc):
        out.append("%s was changed after it was written (its own digest does not hold)" % SEAL)
    named = dict(doc.get("files") or {})
    named.update(doc.get("evidence") or {})
    present = sorted(n for n in named if (directory / n).is_file())
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(present) or 1, os.cpu_count() or 1))) as pool:
        got = dict(zip(present, pool.map(lambda n: sha256_file(directory / n), present)))
    out += ["%s is %s, the seal's is %s" % (n, got[n][:12], named[n][:12]) for n in present if got[n] != named[n]]
    must = sorted(n for n in named if n.endswith(".whl") or n in (doc.get("evidence") or {}))
    out += ["%s is named by the seal and is not here" % n for n in must if n not in got]
    out += ["%s is not named by the seal" % p.name for p in sorted(directory.glob("*.whl")) if p.name not in named]
    out += ["%s is not named by the seal" % p.name for p in sorted(directory.glob("verdicts*.tsv"))
            if p.name not in named]
    if records_dir is not None:
        for name, want in sorted((doc.get("records") or {}).items()):
            p = Path(records_dir) / name
            if not p.is_file():
                out.append("the record %s is not in %s" % (name, records_dir))
            elif sha256_file(p) != want:
                out.append("the record %s is not the sealed bytes" % name)
    gate = doc.get("gate") or {}
    if gate.get("release_gate") != "passed" or gate.get("admission") != "ADMITTED":
        out.append("the seal does not say the release gate passed and the columns were admitted (%s, %s)" % (
            gate.get("release_gate"), gate.get("admission")))
    return out, doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--dir", required=True)
    c.add_argument("--seal-sha256", default="")
    c.add_argument("--records", default="")
    c.add_argument("--github-output", default="")
    a = ap.parse_args(argv)
    found, doc = problems(a.dir, a.seal_sha256, a.records or None)
    for line in found:
        print("release_seal: %s" % line)
    if found:
        print("release_seal: REFUSED (%d): nothing of this candidate is published" % len(found))
        return 1
    gate = doc.get("gate") or {}
    print("release_seal: Mojolearn %s, built from %s; %d files and %d evidence tables are the sealed bytes" % (
        doc.get("version"), str(doc.get("commit"))[:12], len(doc.get("files") or {}), len(doc.get("evidence") or {})))
    print("release_seal: the release gate passed for %s over %s at %s; the admission: %s" % (
        str(doc.get("checks_commit"))[:12], ", ".join(gate.get("columns") or []), gate.get("at"),
        gate.get("admission")))
    if a.github_output:
        with open(a.github_output, "a") as fh:
            fh.write("version=%s\ncommit=%s\n" % (doc.get("version"), doc.get("commit")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
