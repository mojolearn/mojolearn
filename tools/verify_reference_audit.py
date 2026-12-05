#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE VERSION ONLY: the reference audit of a wheel that ships `verify` references (lane verify-ships, 2026-12-02;
Andrew: "does our verify save one and only one version of references ... inside of mojolearn?").

    python3 tools/verify_reference_audit.py WHEEL [WHEEL ...] [--commit SHA]

A core or macOS wheel (one that carries mojolearn/verify_reference/table.json) passes only when, fail closed:

  ONCE        every reference member is in the archive once (no duplicate zip entry), the reference cards are exactly
              the one pinned card, the training columns are one record directory of the three GPU classes, and the
              table and the ledger are one each;
  NO PLACEHOLDER  no member ends in `.PLACEHOLDER`, the card carries no FILL-IN token, every single-device reference
              (verify_reference/extended/*.json) is `admitted`;
  NOT OLDER THAN THE ADMISSION  the commit is --commit, else the wheel's identity_columns/COMMIT witness (both, when
              both are given, must agree): the ledger's source_commit, the training columns' commit, the card's
              `# commit:` line and every extended reference's commit are that commit; the ledger's release and the
              public tape / endpoint references' witness versions are the wheel's version (local part aside); the
              ledger covers the table record for record (bindings/mojolearn/_verify_ledger.py `check`, what `verify`
              applies) and names the training columns' digests.

A wheel without the table (a GPU plugin, the file-free meta wheel) ships no reference and passes. Exit 0 when every
wheel passes, 1 otherwise (each problem printed `REFERENCE-AUDIT <wheel>: <problem>`). Pure standard library; it
reads the archive only (the generated reference modules are evaluated after an AST check that they hold data only,
tools/wheel_table_repack.py reference_module_data). Called by tools/release_identity_wheels.py on every repacked
wheel and by bindings/verify_alpha_artifacts.py on the released version's wheels. Serial by nature: a few members
of one archive per wheel. Tests: tools/test_verify_reference_audit.py.
"""
import argparse
import collections
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TABLE = "mojolearn/verify_reference/table.json"
LEDGER = "mojolearn/verify_reference/ledger.json"
CARD_DIR = "mojolearn/reference_cards/"
CARD = CARD_DIR + "kmeans.identical.fp32.v1.card"
COLUMNS_DIR = "mojolearn/identity_columns/"
COMMIT = COLUMNS_DIR + "COMMIT"
EXTENDED = "mojolearn/verify_reference/extended/"
LIGHT = "mojolearn/_verification_light_reference.py"
API = "mojolearn/_verification_api_reference.py"
GPU_CLASSES = ("amd", "apple", "nvidia")
PLACEHOLDER_TOKEN = "FILL-IN"
REFERENCE_PREFIXES = ("mojolearn/verify_reference/", CARD_DIR, COLUMNS_DIR, LIGHT, API)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def base_version(v):
    return str(v or "").split("+", 1)[0]


def wheel_version(names, read):
    meta = [n for n in names if n.endswith(".dist-info/METADATA")]
    if len(meta) != 1:
        return None
    m = re.search(r"^Version: (\S+)$", read(meta[0]).decode("utf-8", "replace"), re.M)
    return m.group(1) if m else None


def audit(wheel, commit=None):
    """The problems of WHEEL's shipped references ([] when it passes or ships none)."""
    problems = []
    with zipfile.ZipFile(wheel) as z:
        entries = [i.filename for i in z.infolist() if not i.filename.endswith("/")]
        names = set(entries)
        if TABLE not in names:
            return []
        read = z.read
        twice = sorted(n for n, k in collections.Counter(entries).items() if k > 1 and n.startswith(REFERENCE_PREFIXES))
        problems += ["%s ships %d times" % (n, entries.count(n)) for n in twice]
        problems += ["%s is a placeholder" % n for n in sorted(names) if n.endswith(".PLACEHOLDER")]
        version = wheel_version(names, read)
        witness = read(COMMIT).decode().strip() if COMMIT in names else None
        if commit and witness and commit != witness:
            problems.append("the wheel's commit witness %s is not the release commit %s" % (witness[:12], commit[:12]))
        commit = commit or witness
        if not commit:
            problems.append("no release commit: pass --commit or ship %s" % COMMIT)
        # the card: exactly one, admitted
        cards = sorted(n for n in names if n.startswith(CARD_DIR))
        if cards != [CARD]:
            problems.append("the reference cards are %s, not exactly %s" % (cards, CARD))
        if CARD in names:
            text = read(CARD).decode("utf-8", "replace")
            if PLACEHOLDER_TOKEN in text:
                problems.append("%s is the placeholder (it carries %s): the release's card capture is owed "
                                "(tools/public_reference_capture.py, admitted by tools/admit_public_references.py)"
                                % (CARD, PLACEHOLDER_TOKEN))
            else:
                m = re.search(r"^# commit: (\S+)", text, re.M)
                if not m or m.group(1) != commit:
                    problems.append("%s was produced at %s, not at the release commit %s"
                                    % (CARD, m.group(1) if m else "no commit", str(commit)[:12]))
        # the training columns: one record directory, the three GPU classes, this commit
        cols = sorted(n for n in names if n.startswith(COLUMNS_DIR) and n != COMMIT)
        dirs = sorted({n[len(COLUMNS_DIR):].split("/", 1)[0] for n in cols})
        if len(dirs) != 1:
            problems.append("the training columns span %d record directories %s, not one" % (len(dirs), dirs))
        shipped_cols = {}
        for n in cols:
            cls = Path(n).stem
            try:
                doc = json.loads(read(n))
            except ValueError as exc:
                problems.append("%s is unreadable: %s" % (n, exc))
                continue
            shipped_cols[cls] = n
            if doc.get("commit") != commit:
                problems.append("%s names commit %s, not the release commit %s" % (n, str(doc.get("commit"))[:12],
                                                                                   str(commit)[:12]))
        if sorted(shipped_cols) != sorted(GPU_CLASSES):
            problems.append("the training columns are %s, not %s" % (sorted(shipped_cols), list(GPU_CLASSES)))
        # the ledger
        if LEDGER not in names:
            problems.append("%s is missing" % LEDGER)
        else:
            reader = _load("_audit_ledger", ROOT / "bindings" / "mojolearn" / "_verify_ledger.py")
            try:
                ledger = json.loads(read(LEDGER))
            except ValueError as exc:
                ledger = None
                problems.append("the ledger is unreadable: %s" % exc)
            if ledger is not None:
                if ledger.get("format") != reader.FORMAT:
                    problems.append("the ledger is not %s" % reader.FORMAT)
                if ledger.get("source_commit") != commit:
                    problems.append("the ledger was written for %s, not the release commit %s"
                                    % (str(ledger.get("source_commit"))[:12], str(commit)[:12]))
                if version and base_version(ledger.get("release")) != base_version(version):
                    problems.append("the ledger names release %s, the wheel is %s" % (ledger.get("release"), version))
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "table.json"
                    path.write_bytes(read(TABLE))
                    problems += ["ledger: " + e for e in reader.check(str(path), json.loads(read(TABLE)), ledger)]
                import hashlib
                named = ledger.get("training_columns") or {}
                for cls, n in shipped_cols.items():
                    if (named.get(cls) or {}).get("sha256") != hashlib.sha256(read(n)).hexdigest():
                        problems.append("the ledger does not name the shipped %s training column %s" % (cls, n))
        # the single-device references
        for n in sorted(x for x in names if x.startswith(EXTENDED) and x.endswith(".json")):
            doc = json.loads(read(n))
            if not doc.get("admitted"):
                problems.append("%s is a placeholder (admitted: false)" % n)
            elif doc.get("commit") != commit:
                problems.append("%s was admitted at %s, not the release commit %s" % (n, str(doc.get("commit"))[:12],
                                                                                     str(commit)[:12]))
        # the public tape and endpoint references
        repack = _load("_audit_repack", ROOT / "tools" / "wheel_table_repack.py")
        for n in (LIGHT, API):
            if n not in names:
                problems.append("%s is missing" % n)
                continue
            try:
                data = repack.reference_module_data(n, read(n))
            except repack.RepackError as exc:
                problems.append(str(exc))
                continue
            witnesses = list((data.get("witnesses") or {}).values()) if n == LIGHT else [data.get("witness") or {}]
            stale = sorted({str(w.get("version")) for w in witnesses if base_version(w.get("version")) != base_version(version)})
            if not witnesses or stale:
                problems.append("%s was captured from release %s, not %s" % (n, ", ".join(stale) or "nothing", version))
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("wheels", nargs="+")
    ap.add_argument("--commit", default=None, help="the release commit (default: each wheel's identity_columns/COMMIT)")
    a = ap.parse_args(argv)
    bad = 0
    for wheel in a.wheels:
        problems = audit(wheel, a.commit)
        for p in problems:
            print("REFERENCE-AUDIT %s: %s" % (Path(wheel).name, p))
        print("REFERENCE-AUDIT %s %s" % (Path(wheel).name, "PASS" if not problems else "REFUSED (%d)" % len(problems)))
        bad += bool(problems)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
