#!/usr/bin/env python3
""":"
# bash reads this file too (tools/nvidia_central.sh submit runs `bash <script>` after `bash -n <script>`): bash runs
# the lines up to the exec with the tree's python; the Python body below is a here-document to bash (it ends at the
# module's last line, `pass`), so `bash -n` parses the file. Never put an unindented `pass` line above the last one.
p="$(cd "$(dirname "$0")/.." && pwd)/.pixi/envs/default/bin/python3"
[ -x "$p" ] || p=$(command -v python3)
exec "$p" "$0" "$@"
: <<'pass'
":"""
# SPDX-License-Identifier: Apache-2.0
# tools/release_core_columns.py -- THE RELEASE'S CORE VERIFY COLUMNS (lane verify-in-core, sub-lane R, 2026-12-08;
# Andrew: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old
# Python-only code is not used", "Verify once, before the release", "Every check runs once per content").
#
# One module for every column door: the release (tools/release_capi.py, the command) and the by-hand column (`record`):
#
#   THE COLUMNS   cpu (the Linux host library), metal (Apple), cuda (sm_89), ptx (sm_80), hip (gfx942): the word
#                 tools/ops/core_verify_admit.py takes, the release.py column name, the capi_build.sh target and the
#                 library each one verifies (COLUMNS).
#   THE LEDGER    the requirement rows of a release over the NEW records: one row per column (the core verify's
#                 evidence document, format mojolearn.core-verify-evidence.v1: complete, of this version, identical,
#                 untampered, of the right device and vendor, exit 0) and one row for the admission (format
#                 mojolearn.core-verify-admit.v1 from tools/ops/core_verify_admit.py: ADMITTED, exit 0, every
#                 required column in it, and every column's document still the bytes it admitted). Statuses are the
#                 old requirements ledger's words: passed, failed, missing-execution, blocked-provenance. The old
#                 ledger (tools/release_requirements.py) evaluated the old package's binding rows and is not used.
#   THE BOX JOB   `python3 tools/release_core_columns.py job` (or `bash tools/release_core_columns.py job`, as
#                 tools/nvidia_central.sh submit runs a script): on a GPU box, the candidate wheels of the release
#                 (the GitHub release CAPI_CANDIDATE_TAG, every file checked against its SHA256SUMS) are unpacked,
#                 never installed: their mojolearn/lib/ is the library directory, each library checked against
#                 columns.json's sha256; then tools/ops/core_verify_column.sh runs each GPU column (the core verify,
#                 its tamper test and the per-lane time budget) and, with --then-gate, tools/ops/capi_gpu_gate_job.sh
#                 smokes the installed wheels after it (CAPI_VERIFY=quick there: the full verify ran here, once).
#                 CHANGED ONLY (lane changed-only, 2026-12-10; AGENTS.md "A release ... re-records only the families that
#                 changed"): the candidate's keys bundle (KEYS_BUNDLE) goes beside the unpacked libraries, and each
#                 column runs with this box's records of it and the last recorded release's as priors
#                 (tools/release_changed.py decides each unit; --record-all / CORE_RECORD_ALL=1 runs every unit); the
#                 column's record is kept on the box for its next run and leaves with the results.
#   RECORD        `release_core_columns.py record [--record-all] <label> <outdir>`: ONE COLUMN BY HAND (record below;
#                 lane w520-c1 folded tools/record_identity_column.sh in): the same column tool, priors and store as
#                 the job, and for the CPU column the references recorded from its run.
#   UNPACK        `release_core_columns.py unpack --wheels DIR --out LIB --keys-from DIR`: the same unpacking for the
#                 CPU column of the release build (tools/ops/capi_release_build_job.sh).
#
# PARALLEL PLAN (AGENTS.md hard rules). The downloads run at once (one thread per file). The columns of one box run
# one after another: they share the box's one GPU, and the core verify spreads its own lanes over every core of the
# host (core/core_verify.mojo PARALLEL PLAN). The ledger reads a handful of JSON documents once (serial by nature:
# no independent units worth a pool).
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import release_changed as RC  # noqa: E402  (THE ONE DECISION of what changed: the priors and the column records)
import column_records as CR  # noqa: E402  (the priors with the records of this version in R2; the store and the put)
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import packed_sets as PS  # noqa: E402  (THE PACKED SETS: a fast set's archive is unpacked into its members)
EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
ADMIT_FORMAT = "mojolearn.core-verify-admit.v1"
ADMIT_TOOL = "tools/ops/core_verify_admit.py"
COLUMN_TOOL = "tools/ops/core_verify_column.sh"

#: admit word -> (release.py column, capi_build.sh target, library, the vendor word of its provenance)
COLUMNS = {
    "cpu": ("cpu", "host", "mojolearn_core", "cpu"),
    "metal": ("apple", "metal", "mojolearn_core_metal_identical", "metal"),
    "cuda": ("nvidia", "sm_89", "mojolearn_core_sm_89_identical", "cuda"),
    "ptx": ("ptx", "sm_80", "mojolearn_core_sm_80_identical", "cuda"),
    "hip": ("amd", "gfx942", "mojolearn_core_gfx942_identical", "hip"),
}
#: release.py's column name -> the admit word
FROM_RELEASE = {v[0]: k for k, v in COLUMNS.items()}


def word(column):
    """The admit word of COLUMN (an admit word or a release.py column name)."""
    if column in COLUMNS:
        return column
    if column in FROM_RELEASE:
        return FROM_RELEASE[column]
    raise ValueError("unknown column %r (one of %s or %s)" % (column, ", ".join(COLUMNS), ", ".join(FROM_RELEASE)))


def target(column):
    return COLUMNS[word(column)][1]


def library(column):
    return COLUMNS[word(column)][2]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------------------------------- the ledger
# THE LEDGER (the rows admit, publish and record require: ACTIONS, row, evidence_row, admission_row, ledger, ready) is
# tools/release_tool/ledger.py since lane w506 (2026-12-19). This file is the GPU box's column job, one of the files
# every column's carry key hashes: the ledger is read on the Mac after the columns ran, so its code is no input of a
# column and no longer moves a column's key. The names are still this module's, read from there when asked.
_LEDGER_NAMES = ("ACTIONS", "row", "evidence_row", "admission_row", "ledger", "ready")


def __getattr__(name):
    if name in _LEDGER_NAMES:
        from release_tool import ledger as _ledger   # tools/ is on sys.path (above)
        return getattr(_ledger, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def held_lanes(doc):
    """[lane] whose recorded reference this column does not carry (OWED: none yet; DIFFERS: another): on the CPU
    column these are the references the frozen source must be given (gen_verify_table.py --record, then refreeze)."""
    return sorted(str(c.get("lane")) for c in (doc or {}).get("cells") or []
                  if str(c.get("outcome", "")).upper() in ("OWED", "DIFFERS"))


# ---------------------------------------------------------------------------------------------------- the box job
def fetch(url, dest):
    with urllib.request.urlopen(url, timeout=600) as resp, open(dest, "wb") as fh:
        for block in iter(lambda: resp.read(1 << 20), b""):
            fh.write(block)
    return dest


def unpack_libs(wheels, lib, drop=False):
    """Unpack every mojolearn/lib/ member of WHEELS into LIB (DROP: delete each wheel after). Returns {library: sha256
    per columns.json}. A packed set's archive (tools/ops/packed_sets.py) is unpacked into its members, the libraries
    a column runs, and each member checked against its sha256 in columns.json "packs" (a damaged archive or member
    refuses the unpack, naming it); the archive itself is not kept."""
    lib.mkdir(parents=True, exist_ok=True)
    listed, archives, packs = {}, {}, {}
    for w in wheels:
        with zipfile.ZipFile(w) as z:
            for n in z.namelist():
                if n.startswith("mojolearn/lib/") and not n.endswith("/"):
                    if PS.ARCHIVE_RE.match(Path(n).name):
                        archives[Path(n).name] = z.read(n)
                        continue
                    (lib / Path(n).name).write_bytes(z.read(n))
                    if n.endswith("/columns.json"):
                        doc = json.loads(z.read(n))
                        for c in doc.get("columns", []):
                            listed[c["library"]] = c["sha256"]
                        packs.update({p["archive"]: p for p in doc.get("packs") or []})
        if drop:
            Path(w).unlink()
    for name, data in sorted(archives.items()):
        row = packs.get(name)
        if row is None or row.get("sha256") != PS.sha256_bytes(data):
            raise SystemExit("release_core_columns: %s is not the archive columns.json names" % name)
        want = {m["file"]: m["sha256"] for m in row.get("members") or []}
        try:
            members = PS.read_archive(data)
        except ValueError as e:
            raise SystemExit("release_core_columns: %s: %s" % (name, e))
        if sorted(m for m, _d in members) != sorted(want):
            raise SystemExit("release_core_columns: %s holds other members than columns.json lists" % name)
        for member, body in members:
            if PS.sha256_bytes(body) != want[member]:
                raise SystemExit("release_core_columns: %s in %s is not the bytes columns.json names" % (member, name))
            (lib / member).write_bytes(body)
    for n in lib.iterdir():
        if n.suffix in (".so", ".dylib"):
            os.chmod(n, 0o755)
    return listed


#: THE KEYS BUNDLE (lane changed-only, 2026-12-10): one asset of the candidate's GitHub release, {library file:
#: the lib<name>.unit-keys.json tools/ops/capi_build.sh wrote beside it} (tools/release_capi.py step candidate). It is
#: no wheel and no SHA256SUMS line: it ships nothing. A column writes each entry beside its library, where
#: tools/release_changed.py binds it to the unpacked bytes (invariant 3): a keys file that does not describe those bytes
#: takes no reuse, so the bundle cannot make a changed unit pass as unchanged.
KEYS_BUNDLE = "unit-keys.json"


def write_keys(bundle, lib):
    """Each entry of a keys bundle ({library file: keys document}) as LIB/<library stem>.unit-keys.json; the count."""
    n = 0
    for fname, doc in sorted((bundle or {}).items()):
        if not isinstance(doc, dict) or "/" in fname or not fname.startswith("lib"):
            continue
        stem = fname.rsplit(".", 1)[0]
        (lib / ("%s.unit-keys.json" % stem)).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        n += 1
    return n


def sums_refusal(path, want):
    """The sentence that refuses the downloaded SHA256SUMS at PATH when its sha256 is not WANT (CAPI_SUMS_SHA256, the
    staged one), "" when it is. No WANT (a job not submitted by tools/release_capi.py): "" (the job names what it ran in
    its summary's `inputs:` line, which the release's read compares)."""
    if not want:
        return ""
    have = sha256(path)
    if have != want:
        return ("the downloaded SHA256SUMS is %s, not the staged %s (CAPI_SUMS_SHA256): another set of wheels; nothing "
                "is unpacked and no column runs" % (have[:16], want[:16]))
    return ""


def candidate_libs(tag, repo, work):
    """Download the Linux candidate wheels of TAG (checked against SHA256SUMS, at once) and unpack every
    mojolearn/lib/ member into WORK/lib; then the candidate's keys bundle (KEYS_BUNDLE; a candidate without one only
    takes no reuse). Returns (lib dir, {library: sha256 per columns.json})."""
    work.mkdir(parents=True, exist_ok=True)
    base = "https://github.com/%s/releases/download/%s/" % (repo, tag)
    sums_path = fetch(base + "SHA256SUMS", work / "SHA256SUMS")
    # THE STAGED SUMS, PINNED BEFORE ANYTHING IS UNPACKED (lane w505, w501a's NEED): tools/release_capi.py gives the
    # sha256 of the SHA256SUMS stage-linux staged (CAPI_SUMS_SHA256). A downloaded SHA256SUMS of other bytes names other
    # wheels: refused here, before a wheel is fetched or a column runs (before, the gate job's pin and release_capi's read
    # of the job's `inputs:` line caught it only after the columns had run over those wheels)
    refused = sums_refusal(sums_path, os.environ.get("CAPI_SUMS_SHA256", ""))
    if refused:
        raise SystemExit("release_core_columns: " + refused)
    sums = sums_path.read_text().split("\n")
    want = [(s.split(None, 1)[0], s.split(None, 1)[1].strip()) for s in sums if s.strip()]
    want = [(h, n) for h, n in want if n.endswith(".whl") and "manylinux" in n]
    if not want:
        raise SystemExit("release_core_columns: %s lists no Linux wheel" % (base + "SHA256SUMS"))

    def one(item):
        h, n = item
        path = fetch(base + n, work / n)
        if sha256(path) != h:
            raise SystemExit("release_core_columns: %s does not match SHA256SUMS" % n)
        return path
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(want)) as pool:
        wheels = list(pool.map(one, want))
    lib = work / "lib"
    listed = unpack_libs(wheels, lib, drop=True)   # the wheels are the candidate's, held in its GitHub release
    # AUDIT changed-only (2026-12-10): THE BUNDLE'S INTEGRITY. It is no SHA256SUMS line, so it was taken as fetched; now
    # it is used only when its bytes are the ones tools/release_capi.py's candidate step wrote (CORE_KEYS_SHA256, kept
    # in the release state and committed with the evidence set). A missing, unreadable or other-bytes bundle writes no
    # keys: every unit of every column is recorded. Never an error that blocks the gate, never a silent reuse.
    try:
        got = fetch(base + KEYS_BUNDLE, work / KEYS_BUNDLE)
    except OSError as e:
        got = None
        print("release_core_columns: no keys bundle (%s): every unit is recorded" % e)
    print("release_core_columns: %s" % take_keys_bundle(got, lib, os.environ.get("CORE_KEYS_SHA256", "")))
    return lib, listed


def take_keys_bundle(path, lib, want):
    """The fetched keys bundle at PATH written beside the libraries in LIB only when its sha256 is WANT (the candidate
    step's, CORE_KEYS_SHA256); otherwise nothing is written and every unit is recorded. Returns the line to print.
    Never raises: a missing, unreadable or other-bytes bundle only turns reuse off (audit changed-only)."""
    if path is None or not Path(path).is_file():
        return "no keys bundle: every unit is recorded"
    have = sha256(path)
    if not want:
        return "no CORE_KEYS_SHA256 given: the keys bundle is not used, every unit is recorded"
    if have != want:
        return "the keys bundle is %s, not the candidate step's %s: not used, every unit is recorded" % (
            have[:16], want[:16])
    try:
        bundle = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return "the keys bundle is unreadable (%s): every unit is recorded" % e
    if not isinstance(bundle, dict):
        return "the keys bundle is not a table of keys files: every unit is recorded"
    return "%d keys files from the candidate's %s (sha256 %s)" % (write_keys(bundle, lib), KEYS_BUNDLE, have[:16])


def numpy_extra():
    """The requirement of the package's `numpy` extra (python_capi/pyproject.toml [project.optional-dependencies]
    numpy): the one dependency the column's catalog step needs (tools/ops/core_verify_catalog.py builds the catalog's
    check input with numpy's default_rng). The pin is read, never restated here; a file that cannot be read gives the
    bare name (pip then takes the newest)."""
    try:
        import tomllib
        with open(ROOT / "python_capi" / "pyproject.toml", "rb") as f:
            extra = tomllib.load(f)["project"]["optional-dependencies"]["numpy"]
        return [str(r) for r in extra] or ["numpy"]
    except (ImportError, OSError, KeyError, TypeError, ValueError):
        return ["numpy"]


def column_python(where):
    """THE COLUMN'S PYTHON (lane w492, 2026-12-18): the interpreter tools/ops/core_verify_column.sh runs its Python
    steps with (PYTHON), one that has the package's own dependencies, on every vendor. This job runs under the tree's
    pixi python when the box has one, else the system python3: the AMD droplet has no pixi environment and its
    python3 no numpy, so the catalog step read "No module named 'numpy'" and catalog_rc=1 under a VERIFIED verify
    (0.9.1 gate, ~/mojolearn-evidence/release/0.9.1/70f9a2d20f23/gate-amd/final/core-verify/hip/catalog.log). As
    tools/ops/wheel_verify_smoke.sh does for its column (a venv with the package's numpy extra, its PYTHON): this
    interpreter when it imports numpy, else a fresh venv at WHERE with the `numpy` extra installed. Returns (python,
    the line saying which). A venv that cannot be made returns this interpreter with the reason: the catalog step
    then fails red, visibly, never skipped."""
    probe = subprocess.run([sys.executable, "-c", "import numpy"], capture_output=True)
    if probe.returncode == 0:
        return sys.executable, "the column's python: %s (has numpy)" % sys.executable
    where = Path(where)
    py = where / "bin" / "python"
    # (audit w492a, 2026-12-18) made ONCE per machine and reused: a venv already at WHERE whose python imports numpy is
    # taken as it is (no pip, no network); only a missing or broken one is made afresh (--clear)
    if py.is_file() and subprocess.run([str(py), "-c", "import numpy"], capture_output=True).returncode == 0:
        return str(py), "the column's python: %s (the machine's venv with numpy, reused)" % py
    try:
        subprocess.run([sys.executable, "-m", "venv", "--clear", str(where)], check=True, capture_output=True)
        subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "-q",
                        "--no-cache-dir", *numpy_extra()], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as e:
        err = (getattr(e, "stderr", b"") or b"").decode(errors="replace").strip().splitlines()[-1:] or [str(e)]
        return sys.executable, ("the column's python: %s, which has no numpy, because the venv with the numpy extra "
                                "failed (%s): the catalog step will fail" % (sys.executable, err[0][:200]))
    return str(py), "the column's python: %s (a venv with %s)" % (py, " ".join(numpy_extra()))


def gate_result(rc, summary):
    """The GPU gate's verdict in this job's SUMMARY.md: "green", or "red (rc N): <the part that is red>" taken from the
    gate's own "result:" line (tools/ops/capi_gpu_gate_job.sh SUMMARY.md, kept as gate-SUMMARY.md), which names the part
    that failed: the downloads, the installed smoke, the linked languages or the fast checks. WRONG LABEL FIX (w496,
    2026-12-18): this was "red (rc N, smoke.log)" for every red gate, printed as "installed smoke red" although the
    0.9.1 gates' smoke passed and the fast checks were red."""
    if rc == 0:
        return "green"
    said = None
    if summary is not None and Path(summary).is_file():
        m = re.search(r"^result: (.*)$", Path(summary).read_text(errors="replace"), re.M)
        said = m.group(1).strip() if m else None
    if not said:
        return "red (rc %d): the GPU gate job wrote no result line (gate-SUMMARY.md; the job's log)" % rc
    if said == "green":
        return "red (rc %d): the GPU gate job failed after its summary said green (the job's log)" % rc
    return "red (rc %d): %s" % (rc, said[len("red: "):] if said.startswith("red: ") else said)


def job(argv):
    ap = argparse.ArgumentParser(prog="release_core_columns.py job")
    ap.add_argument("--candidate-tag", default=os.environ.get("CAPI_CANDIDATE_TAG", ""))
    ap.add_argument("--repo", default=os.environ.get("CAPI_REPO", "mojolearn/mojolearn"))
    ap.add_argument("--columns", default=os.environ.get("CORE_COLUMNS", ""),
                    help="comma list of GPU columns (cuda, ptx, hip; or release.py's nvidia, ptx, amd)")
    ap.add_argument("--out", default=os.environ.get("MOJOLEARN_RESULTS_DIR", ""))
    ap.add_argument("--then-gate", action="store_true", default=os.environ.get("CORE_THEN_GATE") == "1",
                    help="then tools/ops/capi_gpu_gate_job.sh (installed wheels; CAPI_VERIFY=quick)")
    ap.add_argument("--record-all", action="store_true", default=os.environ.get("CORE_RECORD_ALL") == "1",
                    help="take no unit from a prior record: every unit of every column runs (CORE_RECORD_ALL=1)")
    args = ap.parse_args(argv)
    if not (args.candidate_tag and args.columns and args.out):
        ap.error("needs --candidate-tag (CAPI_CANDIDATE_TAG), --columns (CORE_COLUMNS) and --out (MOJOLEARN_RESULTS_DIR)")
    res = Path(args.out).resolve()
    out = res / "core-verify"
    out.mkdir(parents=True, exist_ok=True)
    columns = [c for c in args.columns.split(",") if c]
    for c in columns:
        word(c)
    lines, rc_all = [], 0
    try:
        lib, listed = candidate_libs(args.candidate_tag, args.repo, out / "candidate")
    except (OSError, SystemExit, ValueError, zipfile.BadZipFile) as e:
        lib, listed = None, {}
        lines.append("candidate libraries of %s: %s" % (args.candidate_tag, e))
        rc_all = 2
    record = {}
    # once per job, before the columns (outside the results: the venv is not evidence; its line is). The venv lives in
    # the machine's cache, not beside this job's results (audit w492a: a per-job directory made and pip-installed it
    # again on every job), and is reused by every later job on the box
    colpy, colpy_line = column_python(Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                                      / "mojolearn" / "column-venv")
    print("release_core_columns: " + colpy_line, flush=True)
    # the column records leave the box with the results (tools/box_persist.py keeps only what persist-keep.txt pins
    # beyond its defaults): the record a later release reuses from, and the reuse decision
    with open(res / "persist-keep.txt", "a") as keep:
        keep.write("core-verify/*/column.record.json.gz\ncore-verify/*/reuse-plan.json\n")
    for c in columns:
        name = library(c)
        path = (lib / ("lib%s.so" % name)) if lib else None
        have = sha256(path) if path and path.is_file() else None
        if have is None or listed.get(name) != have:
            rc = 2
            lines.append("%s: lib%s.so %s" % (c, name, "missing" if have is None else "is not columns.json's bytes"))
        else:
            # THE CHANGED-ONLY COLUMN (lane changed-only, 2026-12-10): the priors are this box's own records of the
            # column, the records of this version earlier boxes put in R2 (lane w504: the Mac stages a 0600 map file
            # with the job and CORE_RECORDS_R2 names its path; a fresh box found "0 priors" on every gate of 0.9.1) and
            # the last recorded release's (tools/column_records.py priors); each unit UNCHANGED against one of them by
            # tools/release_changed.py decide is taken, the others run. --record-all (CORE_RECORD_ALL=1) passes none
            # and fetches nothing
            priors = [] if args.record_all else CR.priors(c)
            reuse = [a for p in priors for a in ("--reuse-unchanged", str(p))]
            with open(out / ("%s.log" % c), "w") as log:
                rc = subprocess.run(["bash", str(ROOT / COLUMN_TOOL), "--target", target(c), "--mode", "identical",
                                     "--lib-dir", str(lib), *reuse, str(out / c)], stdout=log,
                                    stderr=subprocess.STDOUT, cwd=str(ROOT),
                                    env=dict(os.environ, PYTHON=colpy)).returncode
            # this box's record of the column, for its next run, and (with the map, a green column only) put in R2 for
            # the next box of the version (tools/column_records.py store)
            stored = CR.store(out / c, c, rc)
            print("release_core_columns: %s %s; record %s" % (c, CR.priors_line(priors), stored or "not stored (no bound keys)"),
                  flush=True)
        record[c] = dict(library=name, library_sha256=have, rc=rc, evidence=str(out / c / "core-verify.json"))
        # the RECORDED marker line (tools/box_persist_run.sh keeps a long log's marker lines; the by-hand record prints it too)
        print("RECORDED %s rc=%d admissible=%s" % (out / c / "core-verify.json", rc, "yes" if rc == 0 else "NO"),
              flush=True)
        rc_all = rc_all or (1 if rc else 0)
    (out / "columns.json").write_text(json.dumps(dict(candidate=args.candidate_tag, columns=record), indent=1,
                                                 sort_keys=True) + "\n")
    if lib:
        for p in lib.iterdir():
            p.unlink()   # the libraries are the candidate's; the evidence persists
    gate = "not run"
    if args.then_gate:
        env = dict(os.environ, MOJOLEARN_RESULTS_DIR=str(res), CAPI_CANDIDATE_TAG=args.candidate_tag,
                   CAPI_REPO=args.repo, CAPI_VERIFY="quick")
        g = subprocess.run(["bash", str(ROOT / "tools" / "ops" / "capi_gpu_gate_job.sh")], cwd=str(ROOT), env=env)
        # the gate's own result line names the red part (downloads, installed smoke, linked languages, fast checks)
        gate = gate_result(g.returncode, res / "SUMMARY.md")
        if (res / "SUMMARY.md").is_file():
            (res / "SUMMARY.md").replace(res / "gate-SUMMARY.md")
        rc_all = rc_all or (1 if g.returncode else 0)
    result = "green" if rc_all == 0 else "red: " + "; ".join(
        lines + ["%s rc %d" % (c, r["rc"]) for c, r in record.items() if r["rc"]] +
        ([] if gate in ("green", "not run") else ["GPU gate " + gate]))[:600]
    (res / "SUMMARY.md").write_text("# core verify columns %s\n\nresult: %s\n\ncolumns: %s\nGPU gate: %s\n" % (
        args.candidate_tag, result, ", ".join(columns), gate))
    print("result: " + result)
    return rc_all


def unpack(argv):
    """`unpack --wheels DIR --out LIB [--keys-from DIR]`: the Linux wheels of DIR unpacked into LIB as a column runs
    them (the shipped bytes), with the keys files of DIR (lib*.unit-keys.json beside the built libraries) copied beside
    them; tools/release_changed.py binds them to the unpacked bytes or takes no reuse (tools/ops/capi_release_build_job.sh,
    the CPU column)."""
    ap = argparse.ArgumentParser(prog="release_core_columns.py unpack")
    ap.add_argument("--wheels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys-from", default="")
    ap.add_argument("--match", default="*.whl", help="the wheels to unpack (a glob; the CPU column: mojolearn_core-*)")
    args = ap.parse_args(argv)
    wheels = sorted(Path(args.wheels).glob(args.match))
    if not wheels:
        raise SystemExit("release_core_columns unpack: no wheel in %s" % args.wheels)
    lib = Path(args.out)
    listed = unpack_libs(wheels, lib)
    n = 0
    for k in sorted(Path(args.keys_from).glob("lib*.unit-keys.json")) if args.keys_from else []:
        (lib / k.name).write_bytes(k.read_bytes())
        n += 1
    print("release_core_columns unpack: %d libraries listed, %d keys files -> %s" % (len(listed), n, lib))
    return 0


#: THE BY-HAND COLUMN's labels (`record`): the first matching rule names the column's admit word
LABELS = (("cpu", "cpu"), ("apple", "metal"), ("metal", "metal"), ("*ptx*", "ptx"), ("nvidia", "cuda"), ("amd", "hip"))


def label_column(label, target_word=""):
    """The admit word of a by-hand LABEL (cpu* -> cpu, apple* / metal* -> metal, *ptx* -> ptx, nvidia* -> cuda, amd* ->
    hip), or of TARGET_WORD (a capi_build.sh target: host, metal, sm_80, sm_89, gfx942) when given; ValueError else."""
    if target_word:
        for w, row in COLUMNS.items():
            if row[1] == target_word:
                return w
        raise ValueError("TARGET %r is no column's target (%s)" % (target_word, ", ".join(r[1] for r in COLUMNS.values())))
    for prefix, w in LABELS:
        if (prefix.strip("*") in label) if prefix.startswith("*") else label.startswith(prefix):
            return w
    raise ValueError("label %r names no column (cpu*, apple*, metal*, *ptx*, nvidia*, amd*); or set TARGET" % label)


def record(argv, environ=None, run=subprocess.run):
    """`record [--record-all] <label> <outdir>`: ONE COLUMN BY HAND, through the same door as the release's columns
    (lane w520-c1, 2026-12-20: C8 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md; was tools/record_identity_column.sh,
    a second wrapper of tools/ops/core_verify_column.sh and gen_verify_table.py --record). The label names the column
    (TARGET overrides: LABELS); the library is LIB_DIR/lib<name>.<so|dylib> (default build/capi, tools/ops/capi_build.sh's
    output), built from the frozen source of this checkout.

      cpu label   THE CPU COLUMN, FIRST: the core verify runs every lane (lanes with no reference yet are allowed: they
                  are what it records), then `tools/ops/gen_verify_table.py --record` takes the references from that
                  run's evidence document (NEW_VERSION=1: a version whose bits changed on purpose, every column
                  together: --new-version, with EXPLAINED=<file> naming every differing lane whose change is explained).
                  Commit the references and the table; every GPU library is then built from that commit.
      GPU label   the core verify runs every lane on that column against the recorded references: a lane that DIFFERS
                  is a bug to fix in code, never a reference to regenerate (AGENTS.md "Identity and bits").

    CHANGED ONLY (AGENTS.md part 4: reuse is the default, a full record the flag): the column runs with the priors the
    release's job takes (tools/column_records.py priors: this machine's records of the column, the R2 records of this
    version with a map, the last recorded release's); its record is stored for the next run. --record-all (or
    --rebuild-all, AGENTS.md's word) passes no prior. Output under <outdir>/<label>/ (tools/ops/core_verify_column.sh's
    files); the last line `RECORDED <outdir>/<label>/core-verify.json rc=<n> admissible=<yes|NO>`.
    Environment: TARGET, LIB_DIR, PYTHON (the adapter's interpreter; default python3), SLOW_MS (default 2000),
    NEW_VERSION, EXPLAINED, COMMIT (the source commit the library was built from; default the tree's commit,
    tools/ops/tree_commit.sh). Parallel plan: tools/ops/core_verify_column.sh's (one process per unit, side by side)."""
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
    CR.store(col, column, rc)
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


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["job"]:
        return job(argv[1:])
    if argv[:1] == ["unpack"]:
        return unpack(argv[1:])
    if argv[:1] == ["record"]:
        return record(argv[1:])
    if not argv or argv[0] not in ("ledger",):
        # tools/nvidia_central.sh submit runs the script with no arguments: the job, from its environment
        return job(argv)
    ap = argparse.ArgumentParser(prog="release_core_columns.py ledger")
    ap.add_argument("--version", required=True)
    ap.add_argument("--report", action="append", default=[], metavar="COLUMN=PATH")
    ap.add_argument("--admit", required=True)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv[1:])
    reports = dict(r.split("=", 1) for r in args.report)
    from release_tool.ledger import ledger, ready   # (THE LEDGER lives there: the note above held_lanes)
    rows = ledger(args.version, reports, args.admit, required=tuple(reports))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")
    ok, reasons = ready(rows)
    for name, r in sorted(rows.items()):
        print("%-22s %-18s %s" % (name, r["status"], "; ".join(r["reasons"])[:200]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
pass
