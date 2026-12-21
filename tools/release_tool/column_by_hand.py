# SPDX-License-Identifier: Apache-2.0
"""THE BY-HAND COLUMN: `tools/release_core_columns.py record [--record-all] <label> <outdir>` (lane w520-c1,
2026-12-20: C8 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md folded tools/record_identity_column.sh into the
release's column door).

Moved here from tools/release_core_columns.py (audit w520-c1a, 2026-12-20), as THE LEDGER was (tools/release_tool/
ledger.py, lane w506): that file is the GPU box's column job and one of the files every column's carry key hashes
(base.py COLUMN_RUNNER), so a later fix to this by-hand door would have moved every device column's key and run every
column again at the next release. Nothing of a release's column runs this code; the release's job keeps its own door
(release_core_columns.job). The command is unchanged: release_core_columns.py `record` hands its words here.
"""

import argparse
import os
import subprocess
from pathlib import Path

import column_records as CR   # tools/ is on sys.path (release_core_columns.py, every caller of this package, puts it there)
from release_core_columns import COLUMN_TOOL, COLUMNS, ROOT, target

#: the labels: the first matching rule names the column's admit word
#: (ONE VERIFICATION PER VENDOR, AGENTS.md, Andrew 2026-12-20: a vendor's label names its ONE column, whose library is
#: the one tools/ops/release_targets.py VERIFY names; the `*ptx*` label of NVIDIA's second column went with it)
#: (lane w525) the other CPU columns of tools/ops/release_targets.py CPU_COLUMNS first (cpu-arm64-macos*: the macOS
#: package's host library, on an Apple Arm machine, checked against the recorded references; it records none), then
#: cpu* (the reference column)
LABELS = tuple((w, w) for w in COLUMNS if w.startswith("cpu-")) + (
    ("cpu", "cpu"), ("apple", "metal"), ("metal", "metal"), ("nvidia", "cuda"), ("amd", "hip"))


def label_column(label, target_word=""):
    """The admit word of a by-hand LABEL (cpu* -> cpu, apple* / metal* -> metal, nvidia* -> cuda, amd* -> hip), or of
    TARGET_WORD (the capi_build.sh target of a column's ONE verified library: host, metal, sm_80, gfx942) when given;
    ValueError else."""
    if target_word:
        for w, row in COLUMNS.items():
            if row[1] == target_word:
                return w
        raise ValueError("TARGET %r is no column's target (%s)" % (target_word, ", ".join(r[1] for r in COLUMNS.values())))
    for prefix, w in LABELS:
        if (prefix.strip("*") in label) if prefix.startswith("*") else label.startswith(prefix):
            return w
    raise ValueError("label %r names no column (%s); or set TARGET" % (label, ", ".join(p + "*" for p, _w in LABELS)))


def record(argv, environ=None, run=subprocess.run):
    """`record [--record-all] <label> <outdir>`: ONE COLUMN BY HAND, through the same door as the release's columns
    (the column tool tools/ops/core_verify_column.sh, the priors and the record store of release_core_columns.job). The
    label names the column (TARGET overrides: LABELS); the library is LIB_DIR/lib<name>.<so|dylib> (default build/capi,
    tools/ops/capi_build.sh's output), built from the frozen source of this checkout.

      cpu label   THE CPU COLUMN, FIRST: the core verify runs every lane (lanes with no reference yet are allowed: they
                  are what it records), then `tools/ops/gen_verify_table.py --record` takes the references from that
                  run's evidence document (NEW_VERSION=1: a version whose bits changed on purpose, every column
                  together: --new-version, with EXPLAINED=<file> naming every differing lane whose change is explained).
                  Commit the references and the table; every GPU library is then built from that commit.
      cpu-arm64-macos label (lane w525) the macOS package's host library (LIB_DIR) on an Apple Arm machine, against the
                  recorded references like a GPU column: it records none, and a lane that DIFFERS is a bug to fix in
                  code (AGENTS.md "Two CPU architectures at the release")
      GPU label   the core verify runs every lane on that column against the recorded references: a lane that DIFFERS
                  is a bug to fix in code, never a reference to regenerate (AGENTS.md "Identity and bits").

    CHANGED ONLY (AGENTS.md part 4 "A release rebuilds and re-records only the families that changed": reuse is the
    default, a full record the flag): the column runs with the priors the release's job takes (tools/column_records.py
    priors: this machine's records of the column, the R2 records of this version with a map, the last recorded
    release's); its record is stored for the next run (a failure to store changes no verdict, as before).
    --record-all (or --rebuild-all, AGENTS.md's word) passes no prior. Output under <outdir>/<label>/
    (tools/ops/core_verify_column.sh's files); the last line `RECORDED <outdir>/<label>/core-verify.json rc=<n>
    admissible=<yes|NO>`. Environment: TARGET, LIB_DIR, PYTHON (the adapter's interpreter; default python3), SLOW_MS
    (default 2000), NEW_VERSION, EXPLAINED, COMMIT (the source commit the library was built from; default the tree's
    commit, tools/ops/tree_commit.sh). Parallel plan: tools/ops/core_verify_column.sh's (one process per unit, side by
    side)."""
    env = dict(os.environ if environ is None else environ)
    ap = argparse.ArgumentParser(prog="release_core_columns.py record")
    ap.add_argument("--record-all", "--rebuild-all", dest="record_all", action="store_true",
                    help="take no unit from a prior record: every unit runs")
    ap.add_argument("label")
    ap.add_argument("outdir")
    args = ap.parse_args(argv)
    if env.get("NEW_VERSION", "0") == "1" and not (env.get("EXPLAINED") and Path(env["EXPLAINED"]).is_file()
                                                    and Path(env["EXPLAINED"]).stat().st_size):
        ap.error("NEW_VERSION=1 needs EXPLAINED=<file>: the differing lanes whose change is explained, one name a line")
    try:
        column = label_column(args.label, env.get("TARGET", ""))
    except ValueError as e:
        ap.error(str(e))
    col = Path(args.outdir) / args.label
    col.mkdir(parents=True, exist_ok=True)
    py = env.get("PYTHON") or "python3"
    cmd = ["bash", str(ROOT / COLUMN_TOOL), "--target", target(column), "--mode", "identical",
           "--lib-dir", env.get("LIB_DIR") or str(ROOT / "build" / "capi"), "--slow", env.get("SLOW_MS") or "2000"]
    if column == "cpu":
        cmd.append("--allow-owed")
    priors = [] if args.record_all else CR.priors(column)
    cmd += [a for p in priors for a in ("--reuse-unchanged", str(p))]
    rc = run(cmd + [str(col)], cwd=str(ROOT), env=env).returncode
    try:
        CR.store(col, column, rc)
    except Exception as e:   # (the old script's `store ... || true`: a failed store changes no verdict)
        print("release_core_columns record: the %s record was not stored: %s" % (column, e), flush=True)
    if column == "cpu" and rc == 0:
        commit = env.get("COMMIT") or run(
            ["bash", "-c", '. "$1/tools/ops/tree_commit.sh" && tree_commit "$1"', "tree_commit", str(ROOT)],
            capture_output=True, text=True).stdout.strip()
        rec = ["--record", str(col / "core-verify.json"), "--commit", commit]
        if env.get("NEW_VERSION", "0") == "1":
            rec += ["--new-version", "--explained", env["EXPLAINED"]]
        with open(col / "record.log", "w") as log:
            rc = run([py, str(ROOT / "tools" / "ops" / "gen_verify_table.py"), *rec], cwd=str(ROOT),
                     env=dict(env, MOJOLEARN_COMMIT=commit), stdout=log, stderr=subprocess.STDOUT).returncode
        with open(col / "SUMMARY.txt", "a") as summary:
            summary.write("record rc=%d record.log\n" % rc)
        print("\n".join((col / "record.log").read_text(errors="replace").splitlines()[-3:]))
    print("RECORDED %s rc=%d admissible=%s" % (col / "core-verify.json", rc, "yes" if rc == 0 else "NO"), flush=True)
    return rc
