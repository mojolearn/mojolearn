# SPDX-License-Identifier: Apache-2.0
"""THE BY-HAND COLUMN: `tools/release_core_columns.py record [--record-all] <label> <outdir>` (lane w520-c1,
2026-12-20: C8 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md folded tools/record_identity_column.sh into the
release's column door).

Moved here from tools/release_core_columns.py (audit w520-c1a, 2026-12-20), as THE LEDGER was (tools/release_tool/
ledger.py, lane w506): that file is the GPU box's column job and one of the files every column's carry key hashes
(base.py COLUMN_RUNNER), so a later fix to this by-hand door would have moved every device column's key and run every
column again at the next release. Nothing of a release's column runs this code; the release's job keeps its own door
(release_core_columns.job). The command is unchanged: release_core_columns.py `record` hands its words here.

ONLY THE x86-64 LINUX CPU COLUMN RECORDS REFERENCES (audit w525a; AGENTS.md "Two CPU architectures at the release": "The
Arm run records no references of its own: a test that differs from the x86 reference on Arm is a bug to fix in code").
A CPU column is its machine (tools/ops/release_targets.py CPU_COLUMNS): `record` refuses, in words and before anything
runs, a CPU label on a machine that is not that column's. So a `cpu*` label (or TARGET=host) on the Arm laptop or an Arm
runner is refused, never recorded as references; there the label is cpu-arm64-macos*, which checks against the
recorded references and records none. The other way to record references is the GPU-only lanes' rule
(tools/ops/gen_verify_table.py --record-gpu-only: two GPU vendors that agree), never a by-hand column. And
gen_verify_table.py --record itself refuses a document whose `machine` is not the reference column's.
"""

import argparse
import os
import platform
import subprocess
from pathlib import Path

import column_records as CR   # tools/ is on sys.path (release_core_columns.py, every caller of this package, puts it there)
from release_core_columns import COLUMN_TOOL, RT, ROOT

#: every column a by-hand run can name, {admit word: (capi_build.sh target, library)}: the release's columns
#: (tools/ops/release_targets.py release_columns: the CPU columns, then one per vendor)
COLUMNS = RT.release_columns()
#: the labels: the first matching rule names the column's admit word
#: (ONE VERIFICATION PER VENDOR, AGENTS.md, Andrew 2026-12-20: a vendor's label names its ONE column, whose library is
#: the one tools/ops/release_targets.py VERIFY names; the `*ptx*` label of NVIDIA's second column went with it)
#: (lane w525) the other CPU columns of tools/ops/release_targets.py CPU_COLUMNS first (cpu-arm64-macos*: the macOS
#: package's host library, on an Apple Arm machine, checked against the recorded references; it records none), then
#: cpu* (the reference column)
LABELS = tuple((w, w) for w in RT.CPU_COLUMNS if w != RT.REFERENCE_COLUMN) + (
    (RT.REFERENCE_COLUMN, RT.REFERENCE_COLUMN), ("apple", "metal"), ("metal", "metal"), ("nvidia", "cuda"),
    ("amd", "hip"))
#: `uname -s` of each platform word of CPU_COLUMNS
SYSTEMS = {"linux": "Linux", "macos": "Darwin"}


def target(column):
    """The capi_build.sh target of COLUMN's library (host on every CPU column)."""
    return COLUMNS[column][0]


def this_machine():
    """(`uname -s`, `uname -m`) of the machine this runs on."""
    return platform.system(), platform.machine()


def machine_refusal(column, machine):
    """"" when MACHINE ((system, arch)) is CPU column COLUMN's (CPU_COLUMNS), or for a GPU column; else why not, in
    words: the reference column's references are recorded on x86-64 Linux only, and an Arm run is the Arm column."""
    row = RT.CPU_COLUMNS.get(column)
    if row is None:
        return ""
    want = (SYSTEMS.get(row["platform"], row["platform"]), row["arch"])
    if tuple(machine) == want:
        return ""
    other = next((w for w, r in RT.CPU_COLUMNS.items()
                  if (SYSTEMS.get(r["platform"], r["platform"]), r["arch"]) == tuple(machine)), "")
    if column == RT.REFERENCE_COLUMN:
        return ("the %s column records the references, and it is the CPU library on %s only (%s %s); this machine is "
                "%s %s. References are never recorded from another machine: a CPU whose digest differs from the "
                "x86 reference is a bug to fix in code (AGENTS.md \"Two CPU architectures at the release\"). %s The "
                "GPU-only lanes are recorded from two GPU vendors that agree "
                "(tools/ops/gen_verify_table.py --record-gpu-only)" % (
                    column, RT.column_machine(column), want[0], want[1], machine[0], machine[1],
                    ("Here run the label %s*: it checks against the recorded references and records none." % other)
                    if other else "No CPU column runs on this machine."))
    return "the %s column is the CPU library on %s (%s %s); this machine is %s %s%s" % (
        column, RT.column_machine(column), want[0], want[1], machine[0], machine[1],
        (": here the label is %s*" % other) if other else "")


def label_column(label, target_word=""):
    """The admit word of a by-hand LABEL (cpu-arm64-macos* -> cpu-arm64-macos, cpu* -> cpu, apple* / metal* -> metal,
    nvidia* -> cuda, amd* -> hip), or of TARGET_WORD (the capi_build.sh target of a column's ONE verified library: host,
    metal, sm_80, gfx942) when given (host names the reference CPU column; `record` then refuses it off x86-64 Linux);
    ValueError else."""
    if target_word:
        for w, row in COLUMNS.items():
            if row[0] == target_word:
                return w
        raise ValueError("TARGET %r is no column's target (%s)" % (
            target_word, ", ".join(sorted({r[0] for r in COLUMNS.values()}))))
    for prefix, w in LABELS:
        if (prefix.strip("*") in label) if prefix.startswith("*") else label.startswith(prefix):
            return w
    raise ValueError("label %r names no column (%s); or set TARGET" % (label, ", ".join(p + "*" for p, _w in LABELS)))


def record(argv, environ=None, run=subprocess.run, machine=None):
    """`record [--record-all] <label> <outdir>`: ONE COLUMN BY HAND, through the same door as the release's columns
    (the column tool tools/ops/core_verify_column.sh, the priors and the record store of release_core_columns.job). The
    label names the column (TARGET overrides: LABELS); the library is LIB_DIR/lib<name>.<so|dylib> (default build/capi,
    tools/ops/capi_build.sh's output), built from the frozen source of this checkout.

      cpu label   THE CPU COLUMN, FIRST, ON x86-64 LINUX ONLY (refused on any other machine: module note): the core
                  verify runs every lane (lanes with no reference yet are allowed: they are what it records), then
                  `tools/ops/gen_verify_table.py --record` takes the references from that run's evidence document
                  (NEW_VERSION=1: a version whose bits changed on purpose, every column together: --new-version, with
                  EXPLAINED=<file> naming every differing lane whose change is explained). Commit the references and
                  the table; every GPU library is then built from that commit.
      cpu-arm64-macos label (lane w525) the macOS package's host library (LIB_DIR) on an Apple Arm machine (refused on
                  any other), against the recorded references like a GPU column: it records none, and a lane that
                  DIFFERS is a bug to fix in code (AGENTS.md "Two CPU architectures at the release")
      GPU label   the core verify runs every lane on that column against the recorded references: a lane that DIFFERS
                  is a bug to fix in code, never a reference to regenerate (AGENTS.md "Identity and bits").

    CHANGED ONLY (AGENTS.md part 4 "A release rebuilds and re-records only the families that changed": reuse is the
    default, a full record the flag): the column runs with the priors the release's job takes (tools/column_records.py
    priors: this machine's records of the column, the R2 records of this version with a map, the last recorded
    release's); its record is stored for the next run (a failure to store changes no verdict, as before).
    --record-all (or --rebuild-all, AGENTS.md's word) passes no prior. Output under <outdir>/<label>/
    (tools/ops/core_verify_column.sh's files); the last line `RECORDED <outdir>/<label>/core-verify.json rc=<n>
    admissible=<yes|NO>`. Environment: TARGET, LIB_DIR, MODELS_DIR (the library's package's models directory, handed
    to the column tool as --models-dir; default the column tool's, this checkout's copy), PYTHON (the adapter's
    interpreter; default python3), SLOW_MS (default the one budget, core/verify_documents.mojo
    VERIFY_TEST_BUDGET_NS: audit w644a, was its own 2000), NEW_VERSION, EXPLAINED, COMMIT (the source commit the
    library was built from; default the tree's commit, tools/ops/tree_commit.sh). Parallel plan:
    tools/ops/core_verify_column.sh's (one process per unit, side by side)."""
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
    # ONLY THE x86-64 LINUX CPU COLUMN RECORDS REFERENCES (module note, audit w525a): a CPU label on another machine is
    # refused before anything runs
    refusal = machine_refusal(column, this_machine() if machine is None else machine)
    if refusal:
        ap.error("REFUSED: " + refusal)
    reference = column == RT.REFERENCE_COLUMN
    col = Path(args.outdir) / args.label
    col.mkdir(parents=True, exist_ok=True)
    py = env.get("PYTHON") or "python3"
    cmd = ["bash", str(ROOT / COLUMN_TOOL), "--target", target(column), "--mode", "identical",
           "--lib-dir", env.get("LIB_DIR") or str(ROOT / "build" / "capi")]
    if env.get("SLOW_MS"):
        cmd += ["--slow", env["SLOW_MS"]]   # (audit w644a) else the column tool's default, the one budget
    if env.get("MODELS_DIR"):
        # the packaged verify models of the library's own package (the column tool's default: this checkout's copy)
        cmd += ["--models-dir", env["MODELS_DIR"]]
    if reference:
        cmd.append("--allow-owed")
    priors = [] if args.record_all else CR.priors(column)
    cmd += [a for p in priors for a in ("--reuse-unchanged", str(p))]
    rc = run(cmd + [str(col)], cwd=str(ROOT), env=env).returncode
    try:
        CR.store(col, column, rc)
    except Exception as e:   # (the old script's `store ... || true`: a failed store changes no verdict)
        print("release_core_columns record: the %s record was not stored: %s" % (column, e), flush=True)
    if reference and rc == 0:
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
