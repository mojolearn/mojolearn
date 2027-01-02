#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE'S ONE VERIFICATION, ADMITTED FROM THE CORE VERIFY'S COLUMNS (lane verify-in-core, 2026-12-08; Andrew:
"MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only code
is not used", "Identity and bits", "The CPU column is required").

    python3 tools/ops/core_verify_admit.py --version V --report cpu=PATH --report cuda=PATH ... --out admit.json

Each PATH is the core verify's evidence document of one column (format mojolearn.core-verify-evidence.v1: what
`python -m mojolearn verify --json-out PATH`, or tools/ops/core_verify_column.sh's core-verify.json, writes: provenance,
one cell per lane with its outcome, digest, reference and wall time ns). Columns: the CPU columns (cpu, the x86-64
Linux host library the references are recorded from, and cpu-arm64-macos, the macOS package's host library on Apple
Arm: tools/ops/release_targets.py CPU_COLUMNS) and ONE per vendor, metal, cuda and hip (the library
tools/ops/release_targets.py VERIFY names for each). The tool runs nothing; the core produced every digest and verdict.
It ADMITS when:

  - the CPU column is given (it is recorded first; every other column, the Arm CPU column included, is checked
    against it: a lane whose Arm digest is not the x86 one is a DISAGREE line naming the lane, never a reference)
  - every document is the core's evidence format, of an `identical` library, of version V, of one schema, untampered
  - (audit w525a) a CPU column's document says its own machine (`machine`, the column tool's: cpu-arm64-macos must
    say Darwin arm64; `cpu`, when it says one, Linux x86_64)
  - every lane that ran on two or more columns has ONE digest across them (a lane NOT_ON_COLUMN on a column did not
    run there; a lane REFUSED on a column could not run: a failure to fix, named)
  - (2026-12-14) no lane's ANSWER is WRONG on any column (its outputs against the expectations its conformance case
    states, judged in the same fit as its digest: one wrong answer that every column shares would agree across them
    and still be wrong); each column's answers are counted (CORRECT, NONE: digest only, listed in
    src/core/verify_expectations.tsv; UNJUDGED; ABSENT: a document of a library before the answer)
  - (lane w1473) every test that a GPU column left out ("inherited" in its document: a run with --inherit) follows from tests
    that ran and matched on that same column, and ran and matched itself on the CPU columns given (tools/ops/verify_inherited.py).
    admit.json lists them under "inherited" with that evidence, apart from "lanes": they are not runs. WITHOUT CORE_INHERIT=1 in this
    command's environment none of it is taken: a column that left any test out is NOT ADMITTED

Exit 0 admitted; 1 a lane disagrees across columns, was refused or answered WRONG; 2 usage or an unreadable / wrong document. The
lanes whose digest differs from the recorded reference on every column alike are listed (`moved`): this version's
bits changed on purpose, recorded with `tools/ops/gen_verify_table.py --record <cpu> --new-version`; that is never a
reason to admit a column that disagrees with another. admit.json holds the columns (path, sha256, provenance, counts,
verdict, summed lane time), every disagreeing lane with its digest per column, the refusals, the moved lanes, the
verdict and the exit code.

Serial by nature: a handful of JSON documents read once (no independent units worth a pool).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
ADMIT_FORMAT = "mojolearn.core-verify-admit.v1"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_targets  # noqa: E402  (THE ONE LIST of GPU targets: `cpu` and ONE column per vendor)
import verify_inherited  # noqa: E402  (lane w1473: the tests a GPU column left out, and what stands in their place)

#: ONE VERIFICATION PER VENDOR (AGENTS.md, Andrew 2026-12-20): the CPU columns (`cpu`, x86-64 Linux; `cpu-arm64-macos`,
#: Arm macOS: AGENTS.md "Two CPU architectures at the release") and each vendor's word, however many targets a vendor
#: has (tools/ops/release_targets.py release_columns; VERIFY names the one library a vendor's column runs)
COLUMNS = tuple(release_targets.release_columns())
RAN = {"MATCHED", "DIFFERS", "OWED", "UNSTABLE"}


class Refused(Exception):
    """A document that cannot be admitted at all (exit 2), in words."""


def read_column(column, path, version):
    """(document, sha256) of one column's evidence document, or SystemExit(2) in words."""
    try:
        raw = Path(path).read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError) as e:
        raise Refused("core_verify_admit: %s=%s is unreadable: %s" % (column, path, e))
    if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
        raise Refused("core_verify_admit: %s=%s is not the core verify's evidence document (%s)" % (
            column, path, EVIDENCE_FORMAT))
    prov = doc.get("provenance") or {}
    if prov.get("numeric_mode") != "identical":
        raise Refused("core_verify_admit: %s=%s is of a %r library: the verification admits identical columns only"
                         % (column, path, prov.get("numeric_mode")))
    if str(prov.get("version")) != version:
        raise Refused("core_verify_admit: %s=%s is of version %s, not %s" % (column, path, prov.get("version"),
                                                                                 version))
    if (doc.get("selection") or {}).get("tamper"):
        raise Refused("core_verify_admit: %s=%s is a tampered run" % (column, path))
    # (lane w525) the CPU columns of tools/ops/release_targets.py CPU_COLUMNS (cpu, cpu-arm64-macos) are each of the
    # host library; every other column is a GPU's
    cpu = release_targets.is_cpu_column(column)
    if cpu and prov.get("device_code") != 1:
        raise Refused("core_verify_admit: %s=%s is not of a CPU column (device_code %r)" % (
            column, path, prov.get("device_code")))
    if not cpu and prov.get("device_code") == 1:
        raise Refused("core_verify_admit: %s=%s is of a CPU column" % (column, path))
    # (audit w525a) A CPU COLUMN IS ITS MACHINE: the column tool's merged document says where it ran
    # (tools/ops/core_verify_merge.py "machine"). A CPU column other than the reference one (cpu-arm64-macos) must say
    # it and say its own machine (an x86 run under the Arm word would leave Arm unverified); the reference column, when
    # it says one, must say x86-64 Linux
    if cpu:
        problem = machine_problem(column, doc, required=column != release_targets.REFERENCE_COLUMN)
        if problem:
            raise Refused("core_verify_admit: %s=%s %s" % (column, path, problem))
    return doc, hashlib.sha256(raw).hexdigest()


#: `uname -s` of each platform word of tools/ops/release_targets.py CPU_COLUMNS
SYSTEMS = {"linux": "Linux", "macos": "Darwin"}


def machine_problem(column, doc, required=True):
    """"" when the evidence document DOC says the machine of CPU column COLUMN (release_targets.CPU_COLUMNS: system and
    architecture), else what is wrong in words. A document that says no machine is a problem only when REQUIRED."""
    row = release_targets.CPU_COLUMNS[column]
    machine = doc.get("machine") if isinstance(doc.get("machine"), dict) else None
    want = (SYSTEMS.get(row["platform"], row["platform"]), row["arch"])
    if machine is None:
        return ("says no machine (the column tool's document says where it ran): the %s column runs on %s" % (
            column, release_targets.column_machine(column))) if required else ""
    have = (machine.get("system"), machine.get("arch"))
    if have != want:
        return "ran on %s %s, not the %s column's %s (%s %s)" % (
            have[0], have[1], column, release_targets.column_machine(column), *want)
    return ""


def admit(version, reports):
    """The admission document of `reports` ({column: path})."""
    docs = {c: read_column(c, p, version) for c, p in reports.items()}
    schemas = {str((d.get("provenance") or {}).get("schema_hash")) for d, _s in docs.values()}
    if len(schemas) != 1:
        raise Refused("core_verify_admit: the columns are of different schemas %s: one source, one build" %
                         sorted(schemas))
    lanes = {}       # (kind, lane) -> {column: digest}
    refused = []     # [{lane, kind, column, text}]
    moved = {}       # (kind, lane) -> columns whose outcome is DIFFERS
    wrong = []       # [{lane, kind, column, text}]: a cell whose answer is WRONG
    answers = {}     # column -> {answer word: cells}
    columns = {}
    for column, (doc, sha) in docs.items():
        cells = doc.get("cells") or []
        columns[column] = {"path": str(reports[column]), "sha256": sha, "provenance": doc.get("provenance"),
                           "counts": doc.get("counts"), "verdict": doc.get("verdict"),
                           "lanes": len(cells), "ms": round(sum(int(c.get("ns") or 0) for c in cells) / 1e6, 3),
                           # lane changed-only: the units this column took from a prior record of the same bytes
                           # (tools/release_changed.py); their cells are compared below like every other cell
                           "reused_units": sorted(u for u, i in (doc.get("units") or {}).items()
                                                  if isinstance(i, dict) and i.get("status") == "reused")}
        for c in cells:
            key = (int(c.get("kind", 0)), str(c.get("lane")))
            outcome = str(c.get("outcome", "")).upper()
            if outcome == "REFUSED":
                refused.append({"lane": key[1], "kind": key[0], "column": column, "text": c.get("text", "")})
            elif outcome in RAN and c.get("digest"):
                lanes.setdefault(key, {})[column] = c["digest"]
                if outcome == "DIFFERS":
                    moved.setdefault(key, []).append(column)
            # 2026-12-14: THE ANSWER beside the digest (the lane's outputs against its case's stated expectations,
            # judged in the same fit): a WRONG answer on any column is never admitted, whatever the digests say
            answer = str(c.get("answer", "")).upper()
            answers.setdefault(column, {}).setdefault(answer or "ABSENT", 0)
            answers[column][answer or "ABSENT"] += 1
            # (2026-12-15: core/verify_documents.mojo `answer_counted`: a lane that ran to a digest with its stated
            # expectations UNJUDGED is no pass either; the documents admitted are untampered)
            if answer == "WRONG" or (answer == "UNJUDGED" and outcome in RAN):
                wrong.append({"lane": key[1], "kind": key[0], "column": column,
                              "text": c.get("answer_text", "") if answer == "WRONG" else
                              "its stated expectations were not judged in its run"})
        columns[column]["answers"] = answers.get(column, {})
    disagree = []
    for key, by_column in sorted(lanes.items()):
        if len(set(by_column.values())) > 1:
            disagree.append({"lane": key[1], "kind": key[0], "digests": by_column})
    moved_alike = [{"lane": k[1], "kind": k[0], "columns": cols} for k, cols in sorted(moved.items())
                   if len(set(lanes.get(k, {}).values())) == 1]
    # lane w1473: what a column left out because its bits follow from other tests' there (tools/ops/verify_inherited.py)
    try:
        inherited, unfounded = verify_inherited.judged({c: d for c, (d, _s) in docs.items()}, tuple(c for c in docs if release_targets.is_cpu_column(c)))
    except (OSError, verify_inherited.TableError) as e:
        raise Refused("core_verify_admit: a column left tests out, and what they follow from does not read: %s" % e)
    code = 1 if (disagree or refused or wrong or unfounded) else 0
    return {"format": ADMIT_FORMAT, "version": version, "schema_hash": schemas.pop(), "columns": columns,
            "lanes": len(lanes), "disagree": disagree, "refused": refused, "moved": moved_alike, "wrong": wrong,
            # never runs: no digest of these is in "lanes" for their column
            "inherited": inherited, "unfounded": unfounded,
            "verdict": "ADMITTED" if code == 0 else "NOT ADMITTED", "exit": code}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--version", required=True, help="the release's version (every column's provenance)")
    ap.add_argument("--report", action="append", default=[], metavar="COLUMN=PATH",
                    help="one column's evidence document; columns: " + ", ".join(COLUMNS))
    ap.add_argument("--out", required=True, help="the admission document (JSON)")
    args = ap.parse_args(argv)
    reports = {}
    for item in args.report:
        column, sep, path = item.partition("=")
        if not sep or column not in COLUMNS or not path:
            ap.error("--report takes COLUMN=PATH with COLUMN one of %s, not %r" % (", ".join(COLUMNS), item))
        if column in reports:
            ap.error("column %s given twice" % column)
        reports[column] = path
    if "cpu" not in reports:
        ap.error("the CPU column is required (--report cpu=PATH): every GPU column is checked against it")
    try:
        doc = admit(args.version, reports)
    except Refused as e:
        print(str(e), file=sys.stderr)
        return 2
    Path(args.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    for column, c in sorted(doc["columns"].items()):
        print("core_verify_admit: column %-5s lanes %5d verdict %-12s %10.3f ms  %s" % (
            column, c["lanes"], c["verdict"], c["ms"], c["sha256"][:16]))
    for d in doc["disagree"][:40]:
        print("DISAGREE %s %s" % (d["lane"], " ".join("%s=%s" % (k, v[:16]) for k, v in sorted(d["digests"].items()))))
    for r in doc["refused"][:40]:
        print("REFUSED %s on %s: %s" % (r["lane"], r["column"], str(r["text"])[:160]))
    for r in doc["wrong"][:40]:
        print("WRONG ANSWER %s on %s: %s" % (r["lane"], r["column"], str(r["text"])[:160]))
    for r in doc["inherited"][:40]:
        print("INHERITED %s on %s: not run there; its bits follow from %d tests that ran and matched there" % (r["lane"], r["column"], r["evidence"]))
    for r in doc["unfounded"][:40]:
        print("NOT INHERITED %s on %s: %s" % (r["lane"], r["column"], r["text"][:160]))
    print("core_verify_admit: %d lanes, %d disagree, %d refused, %d wrong answers, %d moved alike on every column; %s"
          % (doc["lanes"], len(doc["disagree"]), len(doc["refused"]), len(doc["wrong"]), len(doc["moved"]),
             doc["verdict"]))
    return doc["exit"]


if __name__ == "__main__":
    sys.exit(main())
