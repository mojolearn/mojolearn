# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The reference hash table `python -m mojolearn verify --all` compares against.

WHAT IT IS. One small JSON shipped in the wheel at
`mojolearn/verify_reference/table.json`. For every identity_break cell
(`<lane>/<fixture>`) and every part (`train`, `infer`, `model`, `batch`,
`stepfull`) it holds the hash the committed records agree on, and which
record each device class (apple, nvidia, amd, cpu) got it from, with that
record's directory and commit. No hash in it is typed: `build_table` reads the
JSON columns under `verification/records/identity/`, produced by the identity
harness or retained from witnessed verifier reports by `identity_columns.py`.

WHICH RECORDS COUNT. A column is admitted only if it is identical mode, names
a commit, ran the default fixture size on one device, is not a sabotage run
(by its JSON flags and by its file name), is not a partial or an unfixed
before-picture, did not declare itself a PARTIAL COLUMN (`partial_column`,
written by a harness run that was told to leave parts out, 2026-09-20), and
its fixture hashes equal the ones this harness generates now. A column whose fixtures differ hashed different input bytes, so its
cells say nothing about the current lanes. The same holds per lane for the
harness's `LANE_REVISIONS` (a lane whose input changed, 2026-09-15): a column
whose revision of that lane is not the harness's contributes no cell there,
so the cell reads OWED until a record at the new revision is committed.

WHICH HASH WINS. Lanes change: a fix moves a hash and only some vendors are
re-recorded before the next release record. So per cell, part and device
class the NEWEST admitted column wins (commit time, then record directory,
then file name). Apple, NVIDIA and AMD use one shared GPU reference. Apple
has no separate acceptable IDENTICAL hash. The cpu (host) column is a
deciding witness too (Andrew 2026-10-24: "the cpu column should be REQUIRED
too"): it must carry the same hash, and its only N/As are the declared ones,
a lane the harness declares without a CPU side (`_one_sided(lane, missing="cpu")`, the
`RECORD_EXCLUDED_PREFIXES` cooperative drivers) and a model part that loads
the GPU column's saved file. A deciding class whose newest value differs from
the reference at an OLDER commit is kept as a distinct value (the record
moved on and that class was not re-recorded), so the disagreement stays
visible: the release admission (tools/identity_admission_guard.py) refuses a
selected cell whose cpu value differs, or whose cpu column is missing, as a
bug to fix. A class that differs at the SAME commit is a disagreement inside
the record itself, and the cell has no reference (`conflict`), so a user box
reads OWED there and is never blamed for it.

FORMAT (`mojolearn.verify-reference.v1`)

    records  [{dir, file, vendor, class, commit, commit_time}]
    absent_parts {part: {reason: count}} over the admitted columns
    fixtures {fixture: {X, y_clf, y_reg}}, heldout {fixture: {X}}
    cells    {"<lane>/<fixture>": {part: {"ref": value | null,
                                           "cols": {class: record index
                                                    | [record index, value]},
                                           "conflict": true (only when set)}}}

`ref` is a 16-hex hash or an `n/a:<reason>` string. A `cols` entry that is a
bare index agrees with `ref`; a pair carries a distinct value, including an
Apple value that is intentionally independent of the NVIDIA/AMD reference.

This module imports nothing from the package at module level, so the table
can be built and read on a machine with no binding built.
"""
import hashlib
import copy
import json
import os
import re
import subprocess
import sys

FORMAT = "mojolearn.verify-reference.v1"


def require_repository_records(paths, repo_root):
    """Generate from repository files; commit records and table together later.

    Release packaging separately pins its inputs to the selected Git commit.
    Requiring HEAD here would unnecessarily split one evidence update into two
    commits. Citations record the exact input bytes' SHA-256 in build_table.
    """
    from pathlib import Path
    root = Path(repo_root).resolve()
    base = root / "verification/records/identity"
    for filename in paths:
        path = Path(os.path.abspath(filename))
        resolved = path.resolve()
        bad = not resolved.is_relative_to(base) or not resolved.is_file()
        # Permit aliases above the checkout, e.g. macOS /var -> /private/var,
        # while rejecting symlink files/directories within the record tree.
        for ancestor in (path, *path.parents):
            if ancestor.resolve() == root:
                break
            if ancestor.is_symlink():
                bad = True
                break
        if bad:
            raise ValueError("reference input must be a regular repository file under verification/records/identity: " + str(path))


def repository_record_paths(records, repo_root):
    """The table's inputs: explicit record files, plus the RECORD INDEX rows
    under each directory named. A directory is never walked.

    THE RECORD INDEX (2026-11-21, lane tree-readers; Andrew: "what is reading
    all of this stuff and why? maybe the reader needs to be fixed"). This used
    to `os.walk` every `*.json` under the directory, so every file on disk was
    a possible input: a stray file changed the table and nothing could be
    moved. The inputs are now the rows of `verification/records/identity/
    INDEX.tsv` (path, sha256, class, vendor, commit), generated once from what
    the walk returned (every JSON with a `cells` dict; the others were refused
    as "not an identity_break column" and never reached a cell) and appended to
    by the tool that retains a record (tools/retain_run_summary.py
    `retain_identity`, tools/identity_admission_guard.py `inputs`). A listed
    file that is missing or whose bytes changed is refused; a file the index
    does not list is ignored (`python3 tools/record_index.py check` lists
    them). A check-only preview is never indexed: its owner passes the exact
    preview files."""
    paths = []
    for record in records:
        if os.path.isfile(record):
            paths.append(record)
            continue
        paths.extend(indexed_record_paths(record, repo_root))
    require_repository_records(paths, repo_root)
    return paths


# --------------------------------------------------------------------------
# the record indexes (what the readers of the record trees read, by name)
# --------------------------------------------------------------------------

#: The verify table's inputs (and the identity_break part of the matrix's).
RECORD_INDEX = "verification/records/identity/INDEX.tsv"
#: The column-shaped JSONs OUTSIDE identity_break that tools/verification_matrix.py
#: and tools/part_set_census.py read (they never feed the verify table).
CELLS_INDEX = "verification/records/CELLS_INDEX.tsv"
#: The trees whose column-shaped JSONs an index lists (2026-11-25, lane verify-home: the
#: verification records move from bench/results to verification/records; verification/README.md).
RECORD_ROOTS = ("verification/records/", "bench/results/")
INDEX_FIELDS = ("path", "sha256", "class", "vendor", "commit")


class RecordIndexError(ValueError):
    """A listed record is missing or changed, or the index is unreadable."""


def column_shaped(j):
    """The one test every reader applied to a file it found: a JSON object
    whose `cells` is a dict. Anything else was skipped by all of them."""
    return isinstance(j, dict) and isinstance(j.get("cells"), dict)


def index_for(rel):
    """The index a repository-relative record path belongs to, or None."""
    base = os.path.dirname(RECORD_INDEX) + "/"
    if rel.startswith(base):
        return RECORD_INDEX
    if rel.startswith(RECORD_ROOTS):
        return CELLS_INDEX
    return None


def read_index(repo_root, index=RECORD_INDEX, verify=True):
    """[(repository-relative path, row dict)] in file order. With `verify`,
    every listed file must exist with its listed sha256, or this refuses."""
    index_path = os.path.join(repo_root, index)
    if not os.path.isfile(index_path):
        raise RecordIndexError(f"no record index {index}: the readers of the record trees read only "
                          "the files an index lists (python3 tools/record_index.py)")
    rows, problems = [], []
    with open(index_path, "r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if tuple(fields) == INDEX_FIELDS:
                continue
            if len(fields) != len(INDEX_FIELDS) or not re.fullmatch(r"[0-9a-f]{64}", fields[1]):
                raise RecordIndexError(f"{index}:{n}: not a row of {'/'.join(INDEX_FIELDS)}: {line[:120]!r}")
            row = dict(zip(INDEX_FIELDS, fields))
            rows.append((row["path"], row))
            if not verify:
                continue
            path = os.path.join(repo_root, row["path"])
            if not os.path.isfile(path):
                problems.append(f"{row['path']} is listed but missing")
            elif sha256_file(path) != row["sha256"]:
                problems.append(f"{row['path']} is listed with sha256 {row['sha256'][:16]} but its bytes "
                                f"now hash {sha256_file(path)[:16]}")
    if problems:
        raise RecordIndexError(f"record index {index} refuses {len(problems)} listed file(s): "
                               + "; ".join(problems[:8]) + ". A committed record never changes or moves: "
                               "restore its bytes, or retire its row on purpose (tools/record_index.py)")
    return rows


def indexed_record_paths(directory, repo_root):
    """Rows of RECORD_INDEX under `directory` (the record root or one of its
    subdirectories), spelled `directory` + the rest, as the walk spelled them."""
    root = os.path.realpath(repo_root)
    base = os.path.join(root, os.path.dirname(RECORD_INDEX))
    real = os.path.realpath(directory)
    if real != base and not real.startswith(base + os.sep):
        raise ValueError("reference input must be a regular repository file under "
                         "verification/records/identity: " + str(directory))
    prefix = os.path.relpath(real, root).replace(os.sep, "/")
    if not os.path.isfile(os.path.join(root, RECORD_INDEX)):
        # A record tree with no record at all has no inputs. One that holds
        # records but no index is refused (read_index), never read as empty.
        for _, children, names in os.walk(base):
            children[:] = [n for n in children if not n.startswith(".admission-preview-")]
            if any(n.endswith(".json") for n in names):
                read_index(repo_root, RECORD_INDEX)
        return []
    out = []
    for rel, _ in read_index(repo_root, RECORD_INDEX):
        if rel == prefix or rel.startswith(prefix + "/"):
            out.append(os.path.join(directory, *rel[len(prefix) + 1:].split("/")))
    return out


def indexed_cells_paths(repo_root):
    """Every column-shaped JSON the matrix and the census read: RECORD_INDEX
    and CELLS_INDEX rows, as sorted absolute paths (the order their glob gave)."""
    rels = [rel for index in (RECORD_INDEX, CELLS_INDEX) for rel, _ in read_index(repo_root, index)]
    return sorted(os.path.join(repo_root, rel) for rel in rels)


def index_row(repo_root, path):
    """The row for a record file, or None when the file is not column-shaped
    (no reader takes it, so no index lists it)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        j = json.loads(raw)
    except ValueError:
        return None
    if not column_shaped(j):
        return None
    rel = os.path.relpath(os.path.realpath(path), os.path.realpath(repo_root)).replace(os.sep, "/")
    try:
        cls, _ = record_device_class(j, path)
    except Exception:  # a malformed signature; the role is informational
        cls = None
    def text(v):
        return re.sub(r"[\t\n\r]", " ", str(v)) if v not in (None, "") else "-"
    return dict(path=rel, sha256=hashlib.sha256(raw).hexdigest(), **{"class": text(cls)},
                vendor=text(j.get("vendor")), commit=text(j.get("commit")))


def write_index(repo_root, index, rows, header_note):
    """Write `rows` (row dicts) sorted by path, atomically."""
    index_path = os.path.join(repo_root, index)
    tmp = index_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for note in header_note:
            fh.write("# " + note + "\n")
        fh.write("\t".join(INDEX_FIELDS) + "\n")
        for row in sorted(rows, key=lambda r: r["path"]):
            if any("\t" in row[k] or "\n" in row[k] for k in INDEX_FIELDS):
                raise RecordIndexError(f"cannot index {row['path']!r}: a tab or newline in a field")
            fh.write("\t".join(row[k] for k in INDEX_FIELDS) + "\n")
    os.replace(tmp, index_path)


def index_header(repo_root, index):
    """The leading `#` lines of an existing index (kept on rewrite)."""
    index_path = os.path.join(repo_root, index)
    notes = []
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.startswith("#"):
                    break
                notes.append(line[2:].rstrip("\n") if line.startswith("# ") else line[1:].rstrip("\n"))
    return notes


#: The `#` lines a new index starts with.
INDEX_NOTES = {
    RECORD_INDEX: (
        "THE VERIFY TABLE'S INPUTS (python/mojolearn/_verify_reference.py repository_record_paths).",
        "One row per column-shaped record: path, sha256, device class, vendor, commit. Only these files",
        "are read; a listed file that is missing or changed is refused. New rows come from the tool that",
        "retains a record (tools/retain_run_summary.py retain_identity) or tools/record_index.py add.",
    ),
    CELLS_INDEX: (
        "COLUMN-SHAPED JSONS OUTSIDE identity_break read by tools/verification_matrix.py and",
        "tools/part_set_census.py (never by the verify table). Same rules as identity/INDEX.tsv.",
        "A byte-identical copy of an identity_break record is not listed (it was counted twice).",
    ),
}


def add_to_index(repo_root, paths, create=False):
    """Append the rows for newly recorded files (the recording tools call this).
    Idempotent for a listed file with the same bytes; refuses a listed path
    whose bytes differ, and a path outside the RECORD_ROOTS. A missing index is
    refused (it would silently become a table with only the new rows) unless
    `create`: the caller proved the tree holds no other record. Returns the
    rows added."""
    added, by_index = [], {}
    for path in paths:
        if any(part.startswith(".admission-preview-") for part in str(path).split(os.sep)):
            continue  # a check-only preview is never an input of the tree's readers
        row = index_row(repo_root, path)
        if row is None:
            continue
        index = index_for(row["path"])
        if index is None:
            raise RecordIndexError(f"{row['path']} is not under {' or '.join(RECORD_ROOTS)}; no index lists it")
        by_index.setdefault(index, []).append(row)
    for index, new in by_index.items():
        missing = not os.path.isfile(os.path.join(repo_root, index))
        if missing and not create:
            read_index(repo_root, index, verify=False)  # refuses in words
        rows = {} if missing else {rel: row for rel, row in read_index(repo_root, index, verify=False)}
        fresh = []
        for row in new:
            old = rows.get(row["path"])
            if old is not None:
                if old["sha256"] != row["sha256"]:
                    raise RecordIndexError(f"{index} lists {row['path']} with sha256 {old['sha256'][:16]}; "
                                           f"the file now hashes {row['sha256'][:16]}; a record never changes")
                continue
            rows[row["path"]] = row
            fresh.append(row)
        if fresh:
            notes = INDEX_NOTES.get(index, ()) if missing else index_header(repo_root, index)
            write_index(repo_root, index, rows.values(), notes)
            added.extend(fresh)
    return added


TABLE_DIR = "verify_reference"
TABLE_NAME = "table.json"
#: THE PARTS A USER CAN CHECK. `stepfull` joined the four on 2026-09-16
#: (lane/expose-stepfull). It asserts that a sequence decoded ONE TOKEN AT A
#: TIME with a carried state is, at every position, the bits the same model
#: answers when the whole sequence runs as ONE fresh-state forward pass. That
#: is the property incremental decoding rests on and the place bitwise
#: determinism usually breaks, and it was proved on four columns for all
#: eight decode lanes before it was exposed here. Adding a part to this tuple
#: is not free: no row of an EXISTING table carries a value for it, so the
#: change only lands together with a regenerated table.
PARTS = ("train", "infer", "model", "batch", "stepfull")
OPTIONAL_PARTS = ("batchgrad", "batchscale", "ragged", "rlpair")
CLASSES = ("apple", "nvidia", "amd", "cpu", "ptx")
#: THE PTX COLUMN (Andrew 2026-10-10: PTX is a normal target; no flag): the
#: NVIDIA PTX set (mojolearn-nvidia's cuda_ptx/sm_80) recorded on an NVIDIA box,
#: labelled `nvidia-ptx-<gpu>-sm80`. It is judged against the reference and
#: never decides one: the reference is Apple == NVIDIA == AMD, and a PTX value that
#: differs is listed (`ptx_divergent`) as a bug to fix, never a conflict that
#: would take the cell from the native GPU users.
PTX_CLASS = "ptx"

#: what `mojolearn.vendor()` reads back, as a device class of the table
VENDOR_CLASS = {"metal": "apple", "cuda": "nvidia", "hip": "amd", "cpu": "cpu"}

_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
#: Tokens of runs that are not evidence of the claim, matched against the
#: WHOLE PATH because each marks a whole DIRECTORY of such runs:
#: `2026-09-14_kmeans-sqrt-fix/unfixed/` holds columns taken with the bug still
#: present, and admitting those would feed known-wrong hashes into the table.
_EXCLUDED_PATH_TOKENS = ("partial", "probe", "unfixed", "post-merge-smoke")
#: `sabotage` is matched against the FILE NAME ALONE (2026-09-16,
#: lane/sabotage-evidence). A negative control is recorded BESIDE the clean
#: column it is a control for, in one record directory, and naming that
#: directory after what it records is the obvious thing to do. Matching the
#: whole path therefore refused clean columns for their neighbor's sin, and
#: refused them SILENTLY: two committed ones,
#: `2026-09-15_ties-sabotage/x86-runpod/cpu-x86.json` and
#: `2026-09-15_metrics-sabotage-coverage/cpu-prod.json`, were being discarded
#: with no error to read. A sabotage build also declares itself in its own
#: metadata, `host.families[*].sabotage` and the `*_sabotage` flags checked
#: below, which is the stronger test and still refuses it. Measured over the
#: 495 committed columns: 220 admitted before, 222 after, NOTHING newly
#: refused, and no column carrying a sabotage signal admitted
#: (`tests/test_verify_reference_admit.py`).
_EXCLUDED_BASENAME_TOKENS = ("sabotage",)
#: the whole vocabulary, for readers and for anything that wants to report it
_EXCLUDED_NAME_TOKENS = _EXCLUDED_PATH_TOKENS + _EXCLUDED_BASENAME_TOKENS
#: n/a values that describe the RUN, not the estimator. `n/a:gpu-install` (lane diverge-recipes-1, 2026-12-01) is the
#: CPU side of a lane in tools/identity_break.py GPU_INSTALL_CPU_NA (the seven SambaStack lanes) on a GPU
#: installation: that side is not part of the installation, and the lane's CPU column is the CPU-only installation's
#: record, where the lane runs both sides. As a value it could be the newest cpu column of a cell part (every part
#: but train) and the admission refused it as an undeclared cpu N/A (tools/identity_admission_guard.py
#: `_cpu_problem`), or it hid the CPU-only record's hash. It is no value: the CPU-only installation's record decides
#: the cpu column, and a release without that record reads "no cpu column" (the column is owed), never an N/A.
_SKIPPED_NA = ("n/a:skipped", "n/a:UNDECLARED", "n/a:gpu-install")
#: The value every part of a declared one-sided lane's missing side reads (tools/identity_break.py `one_sided_na`).
#: `build_table` takes it as no value of that class (a CPU-less lane has no cpu witness, a GPU-less lane no GPU
#: witness); `_part_value` still returns it, so the verifier's own comparison is unchanged.
_ONE_SIDED_NA = "n/a:one-sided:"


class TableError(Exception):
    """The table is missing, unreadable or not this format. Maps to exit 5."""


def table_path(pkg_dir=None):
    pkg_dir = pkg_dir or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(pkg_dir, TABLE_DIR, TABLE_NAME)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------

def load_table(path=None):
    """The parsed table. Raises TableError naming what is wrong."""
    path = path or table_path()
    if not os.path.isfile(path):
        raise TableError(f"no reference table at {path}; this install ships none")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            table = json.load(fh)
    except (OSError, ValueError) as exc:
        raise TableError(f"the reference table at {path} is unreadable: {exc}")
    if not isinstance(table, dict) or table.get("format") != FORMAT:
        raise TableError(f"the reference table at {path} is not {FORMAT} "
                         f"(format {table.get('format') if isinstance(table, dict) else type(table).__name__!r})")
    for key in ("records", "cells", "fixtures", "heldout"):
        if key not in table:
            raise TableError(f"the reference table at {path} has no {key!r}")
    return table


def entry(table, lane, fixture, part, device_class=None):
    """The table entry of one cell part, or None when no record has it."""
    cell = table["cells"].get(f"{lane}/{fixture}")
    ent = None if cell is None else cell.get(part)
    # IDENTICAL means one expected hash on Apple, NVIDIA and AMD. A retained
    # Apple observation is evidence, never an alternative passing answer.
    if not ent or part != "model" or device_class not in ("cpu", "apple", "nvidia", "amd", "ptx"):
        return ent
    # These CPU lanes load the GPU's saved file; they do not write a model.
    # A newer CPU N/A record must not erase a GPU's model-byte reference.
    # Keep the two roles separate, without treating disagreeing GPU hashes
    # as interchangeable or granting an unrecorded CPU exemption.
    from .host_surface import GBDT_CTR_MODEL_LANES
    if lane not in GBDT_CTR_MODEL_LANES:
        return ent
    values = {cls: (column, ent.get("ref")) if isinstance(column, int)
              else tuple(column) for cls, column in ent.get("cols", {}).items()}
    cpu = values.get("cpu")
    cpu_na = "n/a:gpu-saved-file (a CPU column loads the GPU column's model and writes none)"
    if not cpu or cpu[1] != cpu_na:
        return ent
    if device_class == "cpu":
        return dict(ref=cpu_na, cols={"cpu": cpu[0]})
    gpu = {cls: value for cls, value in values.items() if cls in ("apple", "nvidia", "amd", "ptx")}
    hashes = {value for _, value in gpu.values()}
    if not gpu or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{16}", value)
                      for value in hashes):
        return ent
    if len(hashes) != 1:
        return dict(ref=None, conflict=True, cols={cls: list(value) for cls, value in gpu.items()})
    return dict(ref=next(iter(hashes)), cols={cls: index for cls, (index, _) in gpu.items()})


def columns_of(table, ent):
    """{class: {record, commit, agrees, value}} for one entry, for the report."""
    out = {}
    if not ent:
        return out
    for cls, ref in sorted(ent.get("cols", {}).items()):
        idx, value = (ref, None) if isinstance(ref, int) else (ref[0], ref[1])
        rec = table["records"][idx]
        out[cls] = dict(record=f"{rec['dir']}/{rec['file']}", vendor=rec["vendor"],
                        commit=rec["commit"], agrees=value is None,
                        **({} if value is None else dict(value=value)))
    return out


# --------------------------------------------------------------------------
# judging one cell part
# --------------------------------------------------------------------------

IDENTICAL = "IDENTICAL"
DIVERGENT = "DIVERGENT"
OWED = "OWED"
REFUSED = "REFUSED"
NA = "N/A"
STATES = (IDENTICAL, DIVERGENT, OWED, REFUSED, NA)


def judge(value, ent, error=None):
    """(state, detail) for one part of one cell on this box.

    `value` is what this box produced after its repeats: a 16-hex hash, an
    `n/a:<reason>` string, `MOVED` (the box disagreed with itself), a
    `BATCH_MOVED:...` or `RELOAD-MOVED` verdict, or None where the lane or the
    probe raised (then `error` is the sentence it raised with)."""
    if value is None:
        return REFUSED, error or "raised"
    if not isinstance(value, str):
        return REFUSED, "invalid computed value: expected a digest or explicit verdict"
    if value == "MOVED":
        return DIVERGENT, "this box gave two different hashes for the same fit (MOVED)"
    if value.startswith("BATCH_MOVED"):
        return DIVERGENT, "batch invariance failed on this box: " + value[:300]
    if value.startswith("RLPAIR_MOVED"):
        return DIVERGENT, "sampler/replay or continuous batching failed on this box: " + value[:300]
    if value.startswith("RELOAD-MOVED"):
        return DIVERGENT, "the saved model predicts differently from the model in memory"
    if error:
        return REFUSED, error
    if not re.fullmatch(r"[0-9a-f]{16}", value) and not (value.startswith("n/a:") and len(value) > 4):
        return REFUSED, "invalid computed value: expected a 16-hex digest or n/a reason"
    if ent is None:
        if value.startswith("n/a"):
            return NA, value
        return OWED, "no committed record carries this cell part yet"
    if ent.get("conflict"):
        return OWED, "the committed columns disagree with each other at one commit; no reference"
    ref = ent.get("ref")
    if value.startswith("n/a") and isinstance(ref, str) and ref.startswith("n/a"):
        return NA, value
    if value.startswith("n/a") != (isinstance(ref, str) and ref.startswith("n/a")):
        # A hash against an n/a, either way round, is the probe changing
        # between the record and this harness (a lane that gained a batch
        # declaration or a held-out probe), not arithmetic; the harness's
        # own --diff reads the pair ONE-COLUMN, never DIVERGENT.
        return OWED, f"the record carries {ref} and this harness {value}; the part changed after the record"
    if value == ref:
        return IDENTICAL, ""
    return DIVERGENT, f"this box {value}, reference {ref}"


# --------------------------------------------------------------------------
# building (maintainer path)
# --------------------------------------------------------------------------

def device_class(vendor, filename):
    """apple, nvidia, amd or cpu for a column, from its vendor label and its
    file name (one 2026-09-14 Apple column recorded the vendor `arm64`)."""
    v = (vendor or "").lower()
    base = os.path.basename(filename).lower()
    if v.startswith("cpu") or base.startswith("cpu"):
        return "cpu"
    # `nvidia-ptx-<gpu>-sm80`: the PTX set on an NVIDIA box, its own column.
    if v.startswith("nvidia-ptx") or base.startswith("nvidia-ptx"):
        return PTX_CLASS
    for cls in ("apple", "nvidia", "amd"):
        # METAL IS APPLE'S GPU API AND NOTHING ELSE'S (2026-09-19). The
        # `arm64` escape below required "apple" in the FILE NAME, so a column
        # named `metal.new-base.json` recording `vendor: "arm64"` -- which is
        # what a Metal round writes when the GPU label does not reach the
        # recorder -- classified as None and counted for NOTHING. Two admitted
        # arima-exog cells sat unread in
        # verification/records/identity/2026-09-15_arima-exog/metal/ for four
        # days because of it. A file cannot be named `metal` and be any other
        # vendor.
        if (cls in v or cls in base
                or (cls == "apple" and v == "arm64"
                    and ("apple" in base or "metal" in base))):
            return cls
    return None



def record_device_class(record, filename):
    """(device class, rejection reason), preserving the raw record bytes.

    Modern harness records may label GPUs only with platform.machine().
    Before any fit, _run_reference enforces --require-backend against
    ml.vendor(). Its bound resume options can identify those columns, but
    only when the signature agrees with the complete record's provenance.
    This is provenance validation, not authentication of an untrusted file.
    """
    vendor = record.get("vendor")
    legacy = device_class(vendor, filename)
    signature = record.get("resume_signature")
    if not isinstance(signature, dict):
        return legacy, None
    options = signature.get("options")
    if not isinstance(options, dict) or not options.get("require_backend"):
        return legacy, None
    backend = options["require_backend"]
    cls = VENDOR_CLASS.get(backend) if isinstance(backend, str) else None
    if cls is None:
        return None, "backend witness names an unsupported backend"
    schema = signature.get("schema")
    if type(schema) is not int or schema not in (1, 2) or record.get("complete") is not True:
        return None, "backend witness requires a complete supported-schema record"
    if schema == 2:
        # identity_break schema 2 retains hashed execution settings while
        # excluding only the nonsemantic scheduler lease. Validate the actual
        # per-key witness and its aggregate; never rewrite historical records
        # or drop their backend provenance to make a newer producer admissible.
        environment = signature.get("environment_digests")
        if not isinstance(environment, dict) or any(
                not isinstance(key, str)
                or key == "MOJOLEARN_SLOT_TOKEN"
                or not key.startswith(("MOJO", "MODULAR", "OMP_", "MKL_", "OPENBLAS_",
                                       "VECLIB_", "NUMEXPR_", "BLIS_"))
                or not isinstance(value, str)
                or not re.fullmatch(r"[0-9a-f]{64}", value)
                for key, value in environment.items()):
            return None, "backend witness has invalid environment digests"
        aggregate = hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()
        if signature.get("environment_sha256") != aggregate:
            return None, "backend witness environment digests disagree with aggregate"
    for field in ("source_sha256", "environment_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(signature.get(field, ""))):
            return None, f"backend witness has invalid {field}"
    provenance = signature.get("provenance")
    if not isinstance(provenance, dict):
        return None, "backend witness lacks bound provenance"
    for field in ("commit", "mode", "vendor", "fixtures", "heldout"):
        if field not in record or provenance.get(field) != record[field]:
            return None, f"backend witness disagrees with record {field}"
    # THE SIDE (2026-11-24). A record taken with `--side cpu` is the CPU
    # column whatever backend the installation loaded: the side is the public
    # device="cpu", in the GPU installation's own process. Its options, its
    # record and its label must all say so.
    side = options.get("side")
    if side not in (None, "cpu", "gpu") or record.get("side", side) != side:
        return None, "backend witness disagrees with the record's side"
    if side == "cpu":
        if not str(vendor or "").startswith("cpu"):
            return None, "a CPU-side record's label must start with cpu"
        return "cpu", None
    if side == "gpu" and (backend == "cpu" or record.get("host")):
        return None, "a GPU-side record names a CPU backend or carries CPU host metadata"
    if options.get("require_cpu") and backend != "cpu":
        return None, "backend witness contradicts require_cpu"
    if record.get("host") and backend != "cpu":
        return None, "backend witness contradicts CPU host metadata"
    if options.get("vendor") is not None and options["vendor"] != vendor:
        return None, "backend witness contradicts the explicit vendor label"
    declared = legacy or VENDOR_CLASS.get(vendor)
    if declared == PTX_CLASS and backend == "cuda":
        cls = PTX_CLASS  # the PTX set runs on the CUDA backend; the label names the set
    if declared is not None and declared != cls:
        return None, "backend witness contradicts vendor or filename device class"
    if declared is None and vendor not in ("arm64", "aarch64", "x86_64", "amd64"):
        return None, "backend witness cannot resolve an unknown vendor label"
    return cls, None

def _commit_time(root, commit, cache):
    if commit in cache:
        return cache[commit]
    t = 0
    try:
        out = subprocess.run(["git", "-C", root, "log", "-1", "--format=%ct", commit],
                             capture_output=True, text=True, timeout=20)
        if out.returncode == 0 and out.stdout.strip().isdigit():
            t = int(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    cache[commit] = t
    return t


def _declared_part_gap(j):
    """Reject missing modern full-part fields without changing legacy records."""
    if "parts_collected" not in j:
        return None
    declared = j["parts_collected"]
    expected = {"batch", "stepfull", *OPTIONAL_PARTS}
    if (not isinstance(declared, list) or any(not isinstance(p, str) for p in declared)
            or len(set(declared)) != len(declared) or not expected.issubset(declared)):
        return "incomplete full-part declaration"
    # rlpair exists only on lanes declaring an actor/learner pair. Every
    # other collected part must have a value, even an explicit N/A/refusal.
    required = {"train", "infer", "model", *declared} - {"rlpair"}
    for key, cell in j["cells"].items():
        if not isinstance(cell, dict) or cell.get("verdict") != "STABLE":
            continue  # Failed training has no fitted model to probe.
        parts = required | ({"rlpair"} if "rlpair" in cell or "rlpair_verdict" in cell else set())
        for part in sorted(parts):
            values = cell.get("hashes" if part == "train" else part)
            verdict = cell.get("verdict" if part == "train" else f"{part}_verdict")
            if not isinstance(values, list) or not values or not isinstance(verdict, str):
                return f"incomplete declared part: {key} {part}"
            repeats = j.get("repeats")
            if type(repeats) is int and repeats > 0 and len(values) != repeats:
                return f"incomplete declared repeats: {key} {part}"
    return None


#: Lane prefixes whose verification is retired. The `par-*` multi-GPU driver
#: lanes left the harness when multi-GPU verification was retired (owner,
#: 2026-10-31). Records taken before that still carry their cells (the 0.8.63
#: columns hold every one of them REFUSED); admission ignores those cells
#: instead of refusing the record or selecting the lane.
# TOMBSTONE: MOJOLEARN_PAR_VERIFY (retired) deleted 2026-10-31 by 868702642c; code recoverable at 868702642c^.
# Restore: git apply experiments/removed/MOJOLEARN_PAR_VERIFY.patch
RETIRED_LANE_PREFIXES = ("par-",)


def retired_lane(name):
    """True for a lane whose verification is retired (RETIRED_LANE_PREFIXES)."""
    return str(name).startswith(RETIRED_LANE_PREFIXES)


def admit(j, path, par_axis=False, *, known_lanes=()):
    """None when the column is admissible, else the reason it is not.

    `par_axis=True` admits a column recorded on MORE THAN ONE DEVICE, and is
    only ever correct for a `par-*` multi-device driver lane.

    WHY THIS MODE HAD TO EXIST (2026-09-19). A `par-*` lane's whole claim is
    that a TWO-DEVICE column hashes equal to the one-device column cell for
    cell. The default rule below refuses `par_devices != "0"`, which is right
    for every ORDINARY lane -- a two-device answer must never be read as the
    one-device reference. But applied to the drivers it produced a rule that
    could not be satisfied from either side:

      * a two-device column, the only run that can STATE their claim, was
        refused here and so was invisible to `gpu_coverage`;
      * and on ONE device every one of them is DEGENERATE -- measured,
        `lane_applicability.degenerate('apple-metal')` holds all 13 -- because
        comparing a one-device run against a one-device run is comparing a run
        to itself, and it passes whatever the code does.

    Stateable only on two devices, admissible only on one. No run on any
    hardware could ever discharge them, while the verification matrix
    listed them as thirteen gaps to go close. The evidence existed the whole
    time: verification/records/identity/2026-09-19_par-lane-amd-class/ carries
    117 cells at par_devices='0' and 117 at par_devices='0,1', off one build
    on one box at one commit, with IDENTICAL hashes on all 117.

    THE DEFAULT IS UNCHANGED AND STAYS STRICT. A caller must ask for this
    mode, and must only credit `par-*` lanes from the column it admits.
    """
    low = path.lower()
    # This particular incident directory was explicitly quarantined by its
    # contemporaneous README. Stable repetitions inside a faulty-device run
    # do not make its cells admissible. Keep the raw records for diagnosis;
    # do not infer a general exception for Apple or disagreeing columns.
    normalized = "/" + low.replace("\\", "/").lstrip("/")
    if "/2026-09-15_gp-sample-y/metal-transient/" in normalized:
        return "quarantined Metal incident (2026-09-15_gp-sample-y/README.md)"
    base = os.path.basename(low)
    name_for_markers = base
    directory_for_markers = os.path.dirname(low)
    # A lane's API name can legitimately contain "partial" (partial_fit).
    # Exempt only the exact, registered one-lane filename emitted by the
    # lane runner, backed by its bound scope and enforced backend metadata.
    # Directory markers and record partial/sabotage flags still reject it.
    if isinstance(j, dict) and isinstance(j.get("cells"), dict):
        scope = {key.split("/", 1)[0] for key in j["cells"] if isinstance(key, str)}
        signature = j.get("resume_signature") or {}
        options = signature.get("options", {}) if isinstance(signature, dict) else {}
        if len(scope) == 1 and isinstance(options, dict):
            lane = next(iter(scope))
            suffix = base[len(lane) + 1:] if base.startswith(lane + ".") else ""
            backend = options.get("require_backend")
            runner_name = ((suffix == "gpu.json" and backend in ("metal", "cuda", "hip"))
                           or (re.fullmatch(r"cpu(?:default|[1-9][0-9]*)\.json", suffix)
                               and backend == "cpu"))
            bound_lane = (lane in known_lanes and options.get("lanes") == lane
                          and backend in ("metal", "cuda", "hip", "cpu")
                          and record_device_class(j, path)[1] is None)
            if bound_lane and runner_name:
                name_for_markers = suffix
            if bound_lane and os.path.basename(directory_for_markers) == lane:
                # Per-algorithm retention uses the exact registered lane as
                # its immediate directory. "partial_fit" in that API name
                # is not a partial-column request. Mask only this bound
                # segment; outer probe/unfixed/partial directories and the
                # record's own partial/sabotage metadata still refuse.
                directory_for_markers = os.path.join(
                    os.path.dirname(directory_for_markers), "registered-lane")
    path_for_markers = os.path.join(directory_for_markers, name_for_markers)
    if any(tok in path_for_markers for tok in _EXCLUDED_PATH_TOKENS) or any(
            tok in base for tok in _EXCLUDED_BASENAME_TOKENS):
        return "sabotage, partial, probe, unfixed or smoke run (by name)"
    if not isinstance(j, dict) or not isinstance(j.get("cells"), dict):
        return "not an identity_break column"
    if j.get("complete") is False:
        return "incomplete identity_break checkpoint"
    # COMPLETE AND WHOLE ARE DIFFERENT QUESTIONS (2026-09-20,
    # lane/full-part-set-by-default). `complete` is a RUN-LEVEL flag: it says
    # the process reached the end, and says NOTHING about which parts the
    # column carries. From 2026-09-15 to 2026-09-20 four of the nine parts
    # were opt-in, and a four-part column and a nine-part column were both
    # `complete: true` and both admitted here, identically. Measured over the
    # committed corpus: 245 of the 559 admissible columns carry four parts,
    # 151 five, and only 15 all nine; 310 of 559 carry no `stepfull` at all,
    # though `stepfull` is in the mandatory PARTS tuple above.
    #
    # THE HARNESS NOW SAYS SO ABOUT ITSELF and this REFUSES it, rather than
    # admitting it with a marker. A partial column is by construction a local
    # loop: the caller typed `--partial-column` and named what to leave out,
    # so there is no case where one should feed the shipped table. Admitting
    # it with a marker would leave every downstream reader to remember to
    # check the marker, which is the same shape of defect one layer up.
    #
    # THIS REFUSES NOTHING THAT EXISTS. `partial_column` is written only by
    # runs after 2026-09-20; every committed column lacks the key, reads
    # falsey, and is admitted exactly as before. The corpus is not
    # retroactively invalidated -- which is also why a partial column cannot
    # be recognised by counting parts: an honest pre-2026-09-20 record and a
    # deliberately narrowed one carry the same four.
    if j.get("partial_column"):
        left_out = j.get("parts_omitted") or []
        return ("partial column: the run left out "
                + (", ".join(str(p) for p in left_out) if left_out else "parts it did not name"))
    gap = _declared_part_gap(j)
    if gap:
        return gap
    if j.get("mode") != "identical":
        return f"mode {j.get('mode')!r}"
    if not _COMMIT.match(str(j.get("commit") or "")):
        return "no commit"
    if j.get("batch_sabotage") or j.get("rlpair_sabotage"):
        return "sabotage flag set"
    for key, val in j.items():
        if key.endswith("_sabotage") and val:
            return f"{key} set"
    pkg = j.get("package") or {}
    # New records must prove actual loaded native bytes. Preserve historical
    # records under their original protocol; independent retained build receipts
    # remain necessary when those old records omitted native artifact details.
    if pkg.get("binding_provenance_protocol") == "loaded-native-v2":
        bindings = pkg.get("bindings") or []
        if pkg.get("bindings_error") or not bindings:
            return "loaded native binding provenance incomplete"
        for binding in bindings:
            if (not binding.get("module") or not binding.get("file") or
                    not isinstance(binding.get("sha256"), str) or
                    not re.fullmatch(r"[0-9a-f]{64}", binding["sha256"]) or
                    not isinstance(binding.get("size"), int) or binding["size"] < 1):
                return "loaded native binding provenance incomplete"
    if pkg.get("fixture_n") or pkg.get("wide"):
        return "non-default fixture size or wide mode"
    if not par_axis and str(pkg.get("par_devices") or "0") != "0":
        return f"par_devices {pkg.get('par_devices')}"
    # A COLUMN PRODUCED DURING SOMEONE ELSE'S GPU RUN IS NOT EVIDENCE
    # (2026-09-19). Concurrent Metal on one M4 returns NaN, constant and zero
    # output that still hashes STABLY -- a wrong answer with no sabotage in
    # it, which is why four sharded processes produced 1049 phantom DIVERGENT
    # parts this morning and the same lanes run solo came back VERIFIED.
    # `identity_break` records `gpu_slot` and `mac_slot.py` marks its own
    # children, so the dangerous state names itself and is refused here.
    # ABSENCE IS FINE: every column recorded before today lacks the field,
    # and refusing those would discard the whole existing corpus over a
    # question they were never asked.
    if str(j.get("gpu_slot") or "").startswith("HELD BY ANOTHER RUN"):
        return "concurrent GPU work: " + str(j.get("gpu_slot"))
    host = j.get("host") or {}
    for fam in (host.get("families") or {}).values():
        if isinstance(fam, dict) and fam.get("sabotage"):
            return "a host binding reads back sabotage"
    if not par_axis and str(j.get("vendor", "")).endswith("-two"):
        return "two-device part"
    _, backend_error = record_device_class(j, path)
    if backend_error:
        return backend_error
    if j.get("heldout_seed") not in (None, 1):
        return f"heldout_seed {j.get('heldout_seed')}"
    return None


def _part_value(cell, part, min_repeats=1):
    """The one value a column carries for a part, or None when it carries no
    usable one (moved, refused, reload-moved, batch-moved, skipped).

    ONE FIT IS A VALUE (2026-09-20). Every cell is fitted once; what makes a
    value a REFERENCE is a second witness, and `build_table` asks for that
    across columns (`_corroborated`), not for a second fit on the same box.
    """
    if not isinstance(cell, dict):
        return None
    verdict = cell.get("verdict" if part == "train" else f"{part}_verdict")
    values = cell.get("hashes" if part == "train" else part)
    if not isinstance(values, list) or len(values) < min_repeats:
        return None
    value = values[0]
    if not isinstance(value, str) or any(v != value for v in values):
        return None
    if verdict == "STABLE" and re.fullmatch(r"[0-9a-f]{16}", value):
        return value
    if (part != "train" and verdict == "N/A" and value.startswith("n/a:")
            and len(value) > 4 and not value.startswith(_SKIPPED_NA)):
        return value
    return None


#: EVERY CELL IS FITTED ONCE (2026-09-19). A reference needs two
#: witnesses of the same hash, and a second device class is a better witness
#: than a second fit on the same box: it separates "this box moves run to run"
#: from "this box differs from the others" in one comparison. Two fits on one
#: box still count, so the records taken before this rule stay admissible.
ADMISSION_POLICY = dict(min_repeats=1, min_witnesses=2, input_witness_required=True,
                        property_protocol_required=True)


def _fits(cell, part):
    values = cell.get("hashes" if part == "train" else part)
    return len(values) if isinstance(values, list) else 0


def _corroborated(by_cls, ref):
    """Two witnesses of `ref`: two device classes, or one class fitted twice."""
    # Andrew 2026-10-10: identity runs ONCE; a mismatch is a bug to fix, never a
    # reason to rerun. Records are taken at --repeats 1, so the witness that
    # admits a reference is a second device class; Apple participates in the
    # same identity contract as NVIDIA and AMD. "One class
    # fitted twice" stays readable only for the older two-sample records.
    if ref.startswith("n/a:"):
        return True          # a declaration the harness makes, not a measurement
    agree = [won for won in by_cls.values() if won[2] == ref]
    return len(agree) >= 2 or any(won[3] >= 2 for won in agree)


def _host_only_source_lanes(repo_root):
    """Read the producer checkout's existing column applicability rules.

    The installed verifier never calls this helper. Isolating source analysis
    avoids importing a second checkout's harness into the producer process.
    Without source tooling retain the stricter historical admission rule.
    """
    guard = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..",
                                        "tools", "identity_admission_guard.py"))
    if not os.path.isfile(guard) or not os.path.isfile(os.path.join(repo_root, "tools", "lane_applicability.py")):
        return frozenset()
    result = subprocess.run([sys.executable, guard, "host-only", "--source-root", os.fspath(repo_root)],
                            capture_output=True, text=True, check=True)
    lanes = json.loads(result.stdout)
    if not isinstance(lanes, list) or any(not isinstance(lane, str) for lane in lanes):
        raise TableError("invalid source-derived host-only applicability")
    return frozenset(lanes)


def build_table(record_paths, harness, repo_root, lanes=None, log=None, parts=None):
    """The table dict from the column JSONs at `record_paths`. `harness` is
    the imported identity_break module: its fixtures decide which columns
    hashed the current input bytes, and its LANES decide which cells are
    kept. `repo_root` is the checkout whose git history dates the commits."""
    parts = tuple(PARTS if parts is None else parts)
    unknown = set(parts) - set(PARTS + OPTIONAL_PARTS)
    if unknown:
        raise ValueError(f"unknown reference parts: {sorted(unknown)}")
    log = log or (lambda s: None)
    lanes = {lane for lane in (lanes if lanes is not None else harness.LANES) if not retired_lane(lane)}
    host_only = _host_only_source_lanes(repo_root) & lanes
    want_fix = {f: dict(X=harness._h(X), y_clf=harness._h(yc), y_reg=harness._h(yr))
                for f, (X, yc, yr) in ((f, harness.fixture(f)) for f in harness.FIXTURES)}
    want_held = {f: dict(X=harness._h(harness.heldout(f))) for f in harness.FIXTURES}
    records, cache = [], {}
    best = {}                      # (cell, part, class) -> (key, record idx, value, fits)
    uncorroborated = {}            # part -> count of single-witness cell parts left out
    absent_total = {}              # part -> {reason: count}, over every admitted column
    for path in sorted(record_paths):
        try:
            with open(path, "rb") as fh:
                record_bytes = fh.read()
                j = json.loads(record_bytes)
        except (OSError, ValueError) as exc:
            log(f"skip {path}: unreadable ({exc})")
            continue
        why = admit(j, path, known_lanes=harness.LANES)
        if why:
            log(f"skip {path}: {why}")
            continue
        cls, _ = record_device_class(j, path)
        if cls is None:
            log(f"skip {path}: no device class for vendor {j.get('vendor')!r}")
            continue
        fx = j.get("fixtures") or {}
        bad = [f for f, h in fx.items() if want_fix.get(f) != h]
        held = j.get("heldout") or {}
        bad += [f"heldout {f}" for f, h in held.items() if want_held.get(f) != h]
        if bad:
            log(f"skip {path}: fixture bytes differ from this harness ({', '.join(bad[:4])})")
            continue
        rel_dir = os.path.relpath(os.path.dirname(path), os.path.join(repo_root, "verification", "records", "identity"))
        commit = j["commit"]
        rec = dict(dir=rel_dir, file=os.path.basename(path), vendor=j.get("vendor"), **{"class": cls},
                   commit=commit, commit_time=_commit_time(repo_root, commit, cache))
        rec["sha256"] = hashlib.sha256(record_bytes).hexdigest()
        idx = len(records)
        records.append(rec)
        key = (rec["commit_time"], rec["dir"], rec["file"])
        kept = 0
        # AN ABSENT PART WAS INVISIBLE HERE (2026-09-20). Every rejection
        # below used to be a bare `continue`: no log line, no flag, no count.
        # The ONLY signal a reader got was a smaller N in `use <path>: ... N
        # cell parts`, a number with no denominator to compare it against, so
        # a column missing four of its nine parts and a whole one produced
        # the same shape of line and nobody could tell which was which
        # without reopening the JSON. `asked` is the denominator and `absent`
        # says why each slot is not in `kept`.
        asked = 0
        absent = {}          # part -> {reason: count}

        def _absent(part, why):
            absent.setdefault(part, {})
            absent[part][why] = absent[part].get(why, 0) + 1

        revs = getattr(harness, "LANE_REVISIONS", {})
        have_revs = j.get("lane_revisions") or {}
        for cell_key, cell in j["cells"].items():
            lane, _, fixture = cell_key.partition("/")
            if lane not in lanes or fixture not in want_fix or not isinstance(cell, dict):
                continue
            # Absence is not agreement: a cell must carry its own input witness.
            if fx.get(fixture) != want_fix[fixture]:
                continue
            if lane in revs and have_revs.get(lane) != revs[lane]:
                continue
            for part in parts:
                asked += 1
                batch_revision = getattr(harness, "BATCH_REVISIONS", {}).get(lane)
                if (part == "batch" and batch_revision is not None
                        and (j.get("batch_revisions") or {}).get(lane) != batch_revision):
                    _absent(part, "batch revision differs or is missing")
                    continue
                if part != "train" and held.get(fixture) != want_held[fixture]:
                    _absent(part, "held-out bytes differ")
                    continue
                if part in OPTIONAL_PARTS:
                    expected = (harness._rlpair_protocol() if part == "rlpair" else
                                harness._part_protocol(part, harness.BATCH_ALONE))
                    # A different split/length protocol is a different claim.
                    if j.get(f"{part}_protocol") != expected:
                        _absent(part, "not run" if j.get(f"{part}_protocol") is None
                                else "protocol differs")
                        continue
                value = _part_value(cell, part)
                if value is not None and value.startswith(_ONE_SIDED_NA):
                    # THE MISSING SIDE OF A DECLARED ONE-SIDED LANE (lane columns-diverge-1, 2026-12-01): every part
                    # of that side reads tools/identity_break.py `one_sided_na`, a sentence about the lane, not a
                    # value of the device class. As a value it was a deciding class differing at the SAME commit from
                    # the side that runs, so every cell part of the 46 one-sided lanes of f2929bd12ddd's columns was
                    # `conflict` (no reference) and the admission refused them all. The class carries no value here:
                    # a lane with no CPU side is decided by the GPU classes (the guard's declared cpu gap,
                    # tools/identity_admission_guard.py `gpu_only_declarations`), a lane with no GPU side by the cpu
                    # class alone (the guard's `host_only_declarations` counts `_one_sided(missing="gpu")`).
                    _absent(part, "declared one-sided: no such side")
                    continue
                if value is None:
                    # NOT RUN and RAN BUT UNUSABLE are different facts. The
                    # first is a hole in the column; the second is a moved,
                    # refused or skipped cell that the column did collect. Reading both as "absent" is how a
                    # four-part column passed for a nine-part one.
                    ran = ("verdict" if part == "train" else f"{part}_verdict") in cell
                    _absent(part, "not usable (moved, refused or skipped)"
                            if ran else "not run")
                    continue
                if not value.startswith("n/a:") and part in ("batch", "stepfull"):
                    expected = (dict(alone=harness.BATCH_ALONE, split=list(harness.BATCH_SPLIT) + ["n"],
                                     prefix="1,7,full-1", enabled=True) if part == "batch" else
                                harness._part_protocol(part, harness.BATCH_ALONE))
                    if j.get(f"{part}_protocol") != expected:
                        _absent(part, "not run" if j.get(f"{part}_protocol") is None
                                else "protocol differs")
                        continue
                slot = (cell_key, part, cls)
                if slot not in best or key > best[slot][0]:
                    best[slot] = (key, idx, value, _fits(cell, part))
                kept += 1
        line = f"use  {path}: class {cls}, commit {commit[:9]}, {kept} of {asked} cell parts"
        if absent:
            line += "; absent " + ", ".join(
                f"{part} x{sum(why.values())} ({'; '.join(sorted(why))})"
                for part, why in sorted(absent.items()))
        log(line)
        for part, why in absent.items():
            for reason, n in why.items():
                absent_total.setdefault(part, {})
                absent_total[part][reason] = absent_total[part].get(reason, 0) + n
    # THE TOTAL, NOT JUST THE PER-COLUMN LINES. One column short of a part
    # reads as a detail; every column short of the same part is the defect.
    for part in sorted(absent_total):
        why = absent_total[part]
        log(f"absent {part}: {sum(why.values())} cell parts over {len(records)} admitted columns ("
            + ", ".join(f"{reason} x{n}" for reason, n in sorted(why.items())) + ")")
    # only records a winning value points at are kept, renumbered
    cells = {}
    grouped = {}
    for (cell_key, part, cls), won in best.items():
        grouped.setdefault((cell_key, part), {})[cls] = won
    def deciding(cell_key, g):
        if cell_key.partition("/")[0] in host_only:
            return {c: w for c, w in g.items() if c == "cpu"}
        # Apple is a full participant in IDENTICAL, including conflict and
        # corroboration checks. PTX keeps its separate codegen evidence role.
        return {c: w for c, w in g.items() if c != PTX_CLASS}

    def newest(g):
        return max(g, key=lambda c: g[c][0])

    def corroborated(cell_key, decide):
        return bool(decide) and (cell_key.partition("/")[0] in host_only or
                                _corroborated(decide, decide[newest(decide)][2]))

    used = sorted({won[1] for (cell_key, _), g in grouped.items() for won in g.values()
                   if corroborated(cell_key, deciding(cell_key, g))})
    renum = {old: new for new, old in enumerate(used)}
    ptx_divergent = []
    for (cell_key, part), by_cls in sorted(grouped.items()):
        decide = deciding(cell_key, by_cls)
        if not decide:
            uncorroborated[part] = uncorroborated.get(part, 0) + 1
            continue
        newest_cls = newest(decide)
        n_key, _, ref, _ = by_cls[newest_cls]
        if not corroborated(cell_key, decide):
            uncorroborated[part] = uncorroborated.get(part, 0) + 1
            continue
        ent = dict(ref=ref, cols={})
        if cell_key.partition("/")[0] in host_only:
            ent["scope"] = "cpu-host-route-only"
        for cls in sorted(by_cls):
            k, idx, value, _ = by_cls[cls]
            if value == ref:
                ent["cols"][cls] = renum[idx]
            elif cls == PTX_CLASS and cell_key.partition("/")[0] not in host_only:
                # A bug to fix in the PTX codegen (docs/NVIDIA_PTX_IDENTITY.md),
                # listed, never a conflict and never a reason to rerun.
                ent["cols"][cls] = [renum[idx], value]
                ptx_divergent.append(dict(cell=cell_key, part=part, ptx=value, reference=ref,
                                          record=f"{records[idx]['dir']}/{records[idx]['file']}"))
            elif (cls in decide and k[0] == n_key[0]
                  and records[idx]["commit"] == records[by_cls[newest_cls][1]]["commit"]):
                ent["conflict"] = True
                ent["cols"][cls] = [renum[idx], value]
            else:
                ent["cols"][cls] = [renum[idx], value]
        if ent.get("conflict"):
            # A conflict cell has no reference, so a bare record index (which
            # means "carries `ref`") would read as carrying None: every column
            # that agreed with the newest one spells its value too.
            ent["ref"] = None
            for cls, col in list(ent["cols"].items()):  # glue: one entry per device class
                if isinstance(col, int):
                    ent["cols"][cls] = [col, ref]
            ent["cols"][newest_cls] = [renum[by_cls[newest_cls][1]], ref]
        cells.setdefault(cell_key, {})[part] = ent
    for part in sorted(uncorroborated):
        log(f"uncorroborated {part}: {uncorroborated[part]} cell parts rest on one fit of one "
            "device class and were left out; a second class fitting the cell once admits them")
    for row in ptx_divergent:
        log(f"PTX-DIVERGENT {row['cell']} {row['part']}: ptx {row['ptx']} reference {row['reference']} ({row['record']})")
    return dict(
        format=FORMAT,
        generated_by="python -m mojolearn verify --all --emit-reference",
        harness_sha256=sha256_file(harness.__file__),
        #: THE LANE REVISIONS THIS TABLE WAS GENERATED AGAINST (2026-09-16,
        #: lane/identity-fixtures-light). A lane whose fixture moves gets a new
        #: LANE_REVISIONS entry in the harness; recording the revisions here is
        #: what lets `stale_reference_lanes` below detect, mechanically, that a
        #: reference predates the input it is supposed to describe. A table
        #: generated before this key existed carries none, which reads as
        #: "unknown" and therefore stale for any lane that has a revision.
        admission_policy=dict(ADMISSION_POLICY, cpu_host_only_witnesses=1),
        #: WHAT THE ADMITTED COLUMNS DID NOT CARRY (2026-09-20). The per-part
        #: counts `build_table` logged, kept in the table so a reader of the
        #: FILE, not only of the build log, can see that (say) every stepfull
        #: slot of this table came up "not run". A part missing here is a part
        #: no record collected, which is a different fact from a part that
        #: disagreed, and neither one is visible in the cell counts.
        absent_parts={p: dict(sorted(w.items())) for p, w in sorted(absent_total.items())},
        lane_revisions=dict(getattr(harness, "LANE_REVISIONS", {}) or {}),
        batch_revisions=dict(getattr(harness, "BATCH_REVISIONS", {}) or {}),
        fixtures=want_fix, heldout=want_held,
        records=[records[i] for i in used],
        cells=cells,
        #: Cell parts where the PTX column differs from the NVIDIA == AMD
        #: reference: each is a PTX codegen bug to fix; the release admission
        #: (tools/admit_identity_columns.sh) refuses a table with any.
        ptx_divergent=ptx_divergent,
    )


def stale_reference_lanes(table, harness):
    """Lanes whose FIXTURE has moved but whose REFERENCE has not, sorted.

    A reference hash describes one exact input. When a lane's fixture is
    shrunk or otherwise changed, the harness bumps its `LANE_REVISIONS`
    entry, and every hash recorded at the old input stops describing
    anything this harness can produce. Comparing against it would fail for a
    reason that has nothing to do with the user's machine, which is the worst
    failure this tool has: it looks exactly like the identity claim being
    false.

    A lane is stale when the table still carries cells for it and the table's
    recorded revision is not the harness's. A table generated before
    `lane_revisions` was recorded carries no revision at all, which is not
    evidence that it is current, so it counts as stale. A lane the table has
    no cells for is not stale; there is nothing to compare against.
    """
    want = dict(getattr(harness, "LANE_REVISIONS", {}) or {})
    if not want:
        return []
    have = table.get("lane_revisions") or {}
    with_cells = {k.partition("/")[0] for k in table.get("cells", {})}
    return sorted(lane for lane, rev in want.items()
                  if lane in with_cells and have.get(lane) != rev)


def merge_reference_lanes(base, candidate, lanes):
    """Admit selected complete lanes without rewriting unrelated evidence.

    The candidate must come from build_table's strict admission. Keep the
    base's global policy and harness witness: updating a few lanes does not
    qualify its legacy cells. Record the new policy per selected lane instead.
    """
    lanes = {lane for lane in lanes if not retired_lane(lane)}
    if not lanes:
        raise TableError("scoped admission requires at least one lane")
    policy = candidate.get("admission_policy", {})
    if ((policy.get("min_witnesses", 0) < 2 and policy.get("min_repeats", 0) < 2)
            or not policy.get("input_witness_required")
            or not policy.get("property_protocol_required")):
        raise TableError("scoped admission requires a strict generated candidate")
    for field in ("format", "fixtures", "heldout"):
        if base.get(field) != candidate.get(field):
            raise TableError(f"scoped admission cannot change {field}")
    selected = {}
    for lane in sorted(lanes):
        for fixture in base["fixtures"]:
            key = f"{lane}/{fixture}"
            cell = candidate["cells"].get(key, {})
            # Old N/A placeholders ("n/a:...") carry no reference bits; see
            # tools/identity_admission_guard.py.
            required = {"train", "infer", "model", "batch"} | {
                p for p, e in base["cells"].get(key, {}).items()
                if not str((e or {}).get("ref") or "").startswith("n/a:")}
            if required - set(cell):
                raise TableError(f"{key}: missing parts {sorted(required - set(cell))}")
            if any(e.get("ref") is None or e.get("conflict") for e in cell.values()):
                raise TableError(f"{key}: missing or conflicted reference")
            selected[key] = cell
    result = copy.deepcopy(base)
    indices = {}
    for key, cell in selected.items():
        cell = copy.deepcopy(cell)
        for entry in cell.values():
            for cls, value in entry["cols"].items():
                idx = value if isinstance(value, int) else value[0]
                if idx not in indices:
                    indices[idx] = len(result["records"])
                    result["records"].append(copy.deepcopy(candidate["records"][idx]))
                entry["cols"][cls] = indices[idx] if isinstance(value, int) else [indices[idx], value[1]]
        result["cells"][key] = cell
    for lane in lanes:
        revisions = result.setdefault("lane_revisions", {})
        if lane in candidate.get("lane_revisions", {}):
            revisions[lane] = candidate["lane_revisions"][lane]
        else:
            revisions.pop(lane, None)
        batch_revisions = result.setdefault("batch_revisions", {})
        if lane in candidate.get("batch_revisions", {}):
            batch_revisions[lane] = candidate["batch_revisions"][lane]
        else:
            batch_revisions.pop(lane, None)
        result.setdefault("lane_admission", {})[lane] = dict(
            policy=copy.deepcopy(policy), harness_sha256=candidate["harness_sha256"])
    return result


def write_table(table, path):
    """Compact JSON, sorted keys, one trailing newline, so a regenerated
    table diffs as a small change."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(table, fh, sort_keys=True, separators=(",", ":"))
        fh.write("\n")


def summary(table):
    """Counts for the maintainer's log and the docs: cell parts with a
    reference, by how many device classes back it, and conflicts."""
    by_n = {}
    conflicts = 0
    parts = 0
    for cell in table["cells"].values():
        for ent in cell.values():
            parts += 1
            if ent.get("conflict"):
                conflicts += 1
                continue
            n = sum(1 for v in ent["cols"].values() if isinstance(v, int))
            by_n[n] = by_n.get(n, 0) + 1
    return dict(cells=len(table["cells"]), parts=parts, conflicts=conflicts,
                classes_agreeing=dict(sorted(by_n.items())), records=len(table["records"]))
