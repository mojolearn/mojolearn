#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CONTENT KEY OF A COLUMN RECORD, AND THE STORE OF RECORDS MADE IN ADVANCE (AGENTS.md part 4, Andrew 2026-12-01:
"every check runs once per content"; "if we run things once and things don't change, and we enforce with code that
things haven't changed, WE DO NOT NEED TO RUN AGAIN").

A column record (tools/identity_wheel_record.py: the Apple, CPU, NVIDIA, PTX or AMD column of the verify lanes) is a
function of three things, and the key is exactly those three:

  members   every member of the wheels the column installs, as {member: sha256}, EXCEPT what the freeze and the
            admission write (FREEZE_ONLY: mojolearn/_version.py, mojolearn/identity_columns/COMMIT, the reference
            table, the admitted extended references, every *.dist-info/ file: version, metadata, RECORD, payload
            and plugin markers); a build manifest that names the source commit among its build facts
            (PROVENANCE_FIELDS: the PTX set's PTX_BASELINE.json) is keyed with that field dropped. Every record runs
            `identical` only, so the members of another numeric tier (other_tier: the fast set directly in a set
            directory) are not in it either, and a manifest listing both tiers (TIER_MANIFESTS) is keyed on its
            identical rows: adding or changing the fast tier owes no lane. So the compiled
            units the lanes load (every .so, .dylib, .metallib, PTX module), the Python package, its data and the
            runtime libraries are in; the frozen commit, the version string and the wheel's packaging are not.
  harness   {path: git blob} of the lane harness at the record's source commit: tools/identity_break.py (its
            fixtures and LANE_REVISIONS), every lane fragment under tools/identity_lanes/, and the recorder
            tools/record_identity_column.sh (which picks the tier and the side). It is compared PER LANE
            (harness_view, below), so a revision bump or one fragment's fix re-records only the lanes it reaches.
  column    the device class (nvidia, ptx, amd, apple, cpu). Where and when the record ran, the machine, the
            freeze commit and the version are not in the key.

THE HARNESS PER LANE (lane content-key-per-lane, 2026-12-02: one lane's revision bump re-recorded all 1107 lanes on
all five columns). When two keys' harness maps differ, each is read from its git blobs (`git cat-file`, so a stored
record's map of any age is read the same way) and split into what every lane runs and what one lane runs:
  CORE      tools/identity_break.py with the value of each per-lane table (LANE_TABLES: LANE_REVISIONS and
            NON_SIZE_REVISIONS, revision metadata read only by TABLE_READERS) replaced by a placeholder, byte for byte;
            every other harness path (the recorder, the non-fragment files) by blob; every fragment's IMPORT-TIME code
            (what runs when the harness loads it, in every lane's process: its statements, and the bodies of the
            functions any fragment's import-time code calls); and whole, by blob, every fragment the core names, a
            fragment whose lanes are not literal, that declares `global`, that reads a lane table, or that does not
            parse. A CORE difference owes every lane.
  PER LANE  its own entry in each lane table; the fragments that register it (`lane("x")`) and every fragment they
            reach (a name another fragment defines, a `LANES["y"]` of another fragment's lane; a fragment that can
            reach code by a computed name, `globals()`, `__file__`, a module loader, reaches every fragment), by blob.
A table that is not one literal dict assigned once, or is written or read anywhere but TABLE_READERS, is not split
(the whole file is core). Anything unreadable owes every lane. The wheels carry the harness too (the generated members
mojolearn/_identity_break.py and mojolearn/_identity_lane_<id>.py, byte copies: tools/generated_wheel_members.py);
when both keys' copies are byte for byte their own harness map, a changed copy is judged by the harness view above,
not as a `shared` member. Lanes are independent of which other lanes share their process (the recorder deals lanes
to processes differently on every column and run, and the columns must still agree), so a lane's record rests on
the core and its own view only.

PER FAMILY, SO A CHANGE RE-RECORDS ONLY ITS LANES. The members are grouped into buckets by the family map
(bindings/release_families.json): a native file by the bindings its directory's merged index (_mojolearn_merged.json)
lists (or, unmerged, the binding its file name is), a Python file by its `python.rules` family, everything else
(runtime libraries, data, non-glue Python, an unmapped binding) in `shared`. A stored record covers a lane when the
column is equal, the lane's harness view is equal, and every bucket of the lane's families, and `shared`, is equal; a
lane whose families the map does not know needs every bucket equal. A key also keeps each member's bucket
(`member_bucket`), so the buckets a change moved are those of its changed members; a key without it (older records)
is compared by bucket digest. `covered` returns the lanes a stored record still stands for and, for the rest, what
changed, so only those lanes record again. The family buckets stay per FAMILY: the map records each lane's families,
not the family bindings it loads (only its shared items, `lane_shared`), so a finer member rule has nothing to read.

THE STORE (<evidence root>/release/advance-records/<kind>/<key12>-<stamp>/): a record made in advance, or by a
release, is deposited there with advance.json (the key, the lanes it recorded, the wheels and where and when it ran)
and the files the release reads (the identity-wheels summary and the record JSONs; for a whole gate box job, its
results directory). tools/release.py takes every record whose key covers what it owes, wherever and whenever it was
made, and records only the rest. Kinds: apple, cpu (the CPU column; recorded from the Linux core wheel on a GitHub
runner or from the macOS wheel on the laptop: the release takes a cpu record keyed on either wheel it ships, since the
CPU bits agree across platforms and admission checks them against every column), gate-nvidia, gate-amd.

STAGES (record-stages-1, Andrew 2026-12-01): every column records one recorder run per release family (stage_of,
stages, smallest first), and each finished stage is an entry of its own (manifest `stage`, `stage_key` =
stage_digest: the device class, the harness and the buckets of its lanes' families), so a lost run loses only its
unfinished stage; the release takes the union per lane (cover), each lane from exactly one entry.

    python3 tools/release_content_key.py key --column apple --wheel W.whl [--wheel ...] --commit SHA
    python3 tools/release_content_key.py list [--kind apple]

Nothing here builds, rents, records or publishes. Tests: tools/test_release_content_key.py.
"""
import argparse
import ast
import copy
import datetime as dt
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import symtable
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

SCHEMA = "mojolearn.release-content-key.v1"
STORE_SCHEMA = "mojolearn.advance-record.v1"
MANIFEST = "advance.json"
SHARED = "shared"
COLUMNS = ("nvidia", "ptx", "amd", "apple", "cpu")
#: wheel members the freeze or the admission writes: never in the key
FREEZE_ONLY = ("mojolearn/_version.py", "mojolearn/identity_columns/COMMIT", "mojolearn/verify_reference/table.json")
FREEZE_ONLY_PREFIXES = ("mojolearn/verify_reference/extended/",)
#: build manifests that carry the source commit among their build facts: keyed with these fields dropped
PROVENANCE_FIELDS = {"PTX_BASELINE.json": ("source_commit",)}
#: build manifests that list the files of both tiers of their set directory: keyed with only the identical rows of
#: these list fields (other_tier, member_digest)
TIER_MANIFESTS = {"PTX_BASELINE.json": ("files", "indexes")}
#: the vendor roots of a Linux GPU set (mojolearn/_backend.py _vendor_directory, gpu_plugins.native_directory, the
#: PTX set's cuda_ptx; `cuda`/`hip` the unsplit legacy layout) and the architecture directory under one
#: (_backend._ARCH_RE)
TIER_ROOTS = ("cuda_native", "cuda_ptx", "hip_native", "cuda", "hip")
ARCH_RE = re.compile(r"^(sm_[0-9]+a?|gfx[0-9a-f]+)$")
#: bindings of the fast tier an identical process loads all the same (mojolearn/tokenizer.py
#: `_fast_binding(connect_all=True)` at import): their fast files stay in the key
IDENTICAL_LOADS_FAST = frozenset({"_mojolearn_tokenizer_fast"})
#: the lane harness (release_families.HARNESS_PATHS) and the recorder that runs it
HARNESS_PATHS = ("tools/identity_break.py", "tools/identity_lanes", "tools/record_identity_column.sh")
MERGED_INDEX = "_mojolearn_merged.json"
NATIVE = (".so", ".dylib", ".metallib", ".ptx", ".hsaco", ".cubin")
#: the harness file every lane runs, and the directory of its lane fragments (each `<id>.py` is exec'd into its
#: globals in name order: identity_break.lane_fragment_paths, _load_lane_fragments)
HARNESS_CORE = "tools/identity_break.py"
FRAGMENT_DIR = "tools/identity_lanes/"
#: the per-lane tables of the core: module-level dict literals keyed by lane, revision metadata only (what the
#: record stores beside the cells and what the admission compares per lane); compared per lane, not as core bytes
LANE_TABLES = ("LANE_REVISIONS", "NON_SIZE_REVISIONS")
#: the only core functions that may read a lane table (qualified names): the admission's stale-revision check
#: and the record's dump (`lane_revisions=dict(LANE_REVISIONS)`). A read anywhere else could make a lane's bits
#: depend on another lane's entry: the tables are then not split.
TABLE_READERS = frozenset({"stale_revision_lanes", "_run_reference.dump"})
#: decorators that only register the function they decorate (identity_break.lane stores it in LANES,
#: identity_break.floor sets an attribute): the body does not run at import
REGISTERING_DECORATORS = frozenset({"lane", "floor"})
#: the per-lane registries (identity_break._FRAGMENT_REGISTRIES, read from the core too) and LANE_FRAGMENTS: a
#: `LANES["x"]` names lane x's body; any other use of one reaches lanes by a computed name
REGISTRIES = frozenset({"LANES", "BATCH", "BATCH_REVISIONS", "BATCHGRAD", "BATCHSCALE", "RAGGED", "STEPFULL",
                        "RLPAIR", "ONE_SIDED", "LANE_FRAGMENTS"})
#: names through which a fragment can reach harness code by a computed name or a fresh load of the harness file
DYNAMIC_NAMES = frozenset({"globals", "vars", "locals", "eval", "exec", "compile", "__import__", "__file__",
                           "__builtins__", "__loader__", "__spec__"})
DYNAMIC_ATTRS = frozenset({"spec_from_file_location", "SourceFileLoader", "SourcelessFileLoader", "run_path",
                           "run_module", "exec_module", "load_module", "module_from_spec", "reload", "f_globals",
                           "__globals__", "currentframe", "_getframe", "getmodule", "__dict__"})


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def freeze_only(member):
    """True for a wheel member the freeze or the admission writes (never part of a content key)."""
    return (member in FREEZE_ONLY or member.startswith(FREEZE_ONLY_PREFIXES)
            or ".dist-info/" in member or member.endswith("/"))


def other_tier(member, merged=None):
    """True for a wheel member of a numeric tier other than `identical` (THE FAST TIER, lane content-key-fast-tier,
    2026-12-02: the 0.9.0 release built `identical fast` wheels and the 41 new fast members moved every family
    bucket, so the gate re-recorded all 2214 NVIDIA and 1107 AMD lanes against identical-only records whose every
    `identical/` member was byte-identical). Every column record runs `identical` only
    (tools/record_identity_column.sh exports MOJOLEARN_NUMERIC_MODE=identical; identity_break refuses `fast` without
    --allow-fast, which no recorder passes), and the loader (mojolearn/_backend.py tier_dir) reads the identical set
    from `<set dir>/identical/` and the fast set from the set directory itself. A set directory is
    `mojolearn/<vendor root>/<arch>/` (TIER_ROOTS, ARCH_RE), the arch-less legacy `mojolearn/<vendor root>/`, or the
    flat package directory `mojolearn/` (the macOS wheel's Metal set). A fast member is a native binary (NATIVE) or
    the merged index directly in a set directory whose name is a binding file (`_mojolearn*`); every other file there
    (PTX_BASELINE.json, the package's Python and data) stays in the key. A fast member holding a binding the
    identical process still loads (IDENTICAL_LOADS_FAST: the tokenizer connects its fast binary at import) stays in
    the key too. Nothing here judges a member it cannot place: it stays (fail closed)."""
    parts = member.split("/")
    base = parts[-1]
    if len(parts) < 2 or parts[0] != "mojolearn" or "identical" in parts or not base.startswith("_mojolearn"):
        return False
    if not (base.endswith(NATIVE) or base == MERGED_INDEX):
        return False
    middle = parts[1:-1]
    if not (middle == [] or (len(middle) <= 2 and middle[0] in TIER_ROOTS
                             and (len(middle) == 1 or ARCH_RE.match(middle[1])))):
        return False
    names = {base.split(".", 1)[0]} | set((merged or {}).get(member) or ())
    return not (names & IDENTICAL_LOADS_FAST)


def _identical_rows(rows):
    """The rows of a tier manifest list (each {file: <path in the set directory>, ...}) that belong to the identical
    tier, in order; None when the list is not that shape (the caller then keys the whole file)."""
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("file"), str) for r in rows):
        return None
    return [r for r in rows if r["file"].split("/", 1)[0] == "identical"]


def member_digest(member, data):
    """sha256 of one member's bytes; a PROVENANCE_FIELDS manifest without its source-commit fields; a TIER_MANIFESTS
    manifest with only its identical rows (other_tier: the records run `identical`), so an identical-only wheel's
    manifest keeps the digest it always had. Unparsable or of another shape: the whole file (fail closed)."""
    name = member.rsplit("/", 1)[-1]
    drop = PROVENANCE_FIELDS.get(name)
    tiered = TIER_MANIFESTS.get(name)
    if drop or tiered:
        try:
            doc = json.loads(data)
        except ValueError:
            return sha256_bytes(data)
        if not isinstance(doc, dict):
            return sha256_bytes(data)
        doc = {k: v for k, v in doc.items() if k not in (drop or ())}
        for field in tiered or ():
            if field in doc:
                rows = _identical_rows(doc[field])
                if rows is None:
                    return sha256_bytes(data)
                doc[field] = rows
        return digest(doc)
    return sha256_bytes(data)


def keyed_members(members, merged=None):
    """MEMBERS without the members of another tier (other_tier): what a key compares. A stored key made before the
    rule (its members include a fast set: the Apple wheel's) is read through it too, so the rule moves no bucket."""
    return {m: d for m, d in members.items() if not other_tier(m, merged)}


def wheel_content(wheels):
    """({member: sha256} without the freeze-only members and the members of another tier (keyed_members),
    {member: [bindings]} from every merged index)."""
    members, merged = {}, {}
    for w in wheels:
        with zipfile.ZipFile(w) as z:
            for info in z.infolist():
                name = info.filename
                if name.endswith("/"):
                    continue
                data = z.read(name)
                if name.rsplit("/", 1)[-1] == MERGED_INDEX:
                    try:
                        files = (json.loads(data) or {}).get("files") or {}
                    except (ValueError, AttributeError):
                        files = {}
                    here = name[:-len(MERGED_INDEX)]
                    for f, bindings in files.items():
                        merged[here + f] = list(bindings or [])
                if not freeze_only(name):
                    members[name] = member_digest(name, data)
    return keyed_members(members, merged), merged


def harness(commit, root=ROOT):
    """{path: git blob} of HARNESS_PATHS at COMMIT (one `git ls-tree`, nothing checked out)."""
    p = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", commit, "--", *HARNESS_PATHS],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError("git ls-tree %s: %s" % (commit, (p.stderr or "").strip()[-200:]))
    out = {}
    for ent in p.stdout.split("\0"):
        meta, _, path = ent.partition("\t")
        parts = meta.split()
        if len(parts) == 3 and parts[1] == "blob" and "__pycache__" not in path:
            out[path] = parts[2]
    if "tools/identity_break.py" not in out:
        raise ValueError("no tools/identity_break.py at %s" % commit)
    return out


def load_families(commit=None, root=ROOT):
    import release_families as RF
    return RF.load_at(commit, root) if commit else RF.load()


def member_family(fam, member, merged):
    """The bucket of one wheel member: the family of its bindings (merged index, else its file name), the
    `python.rules` family of a Python file, else SHARED (runtime libraries, data, non-glue Python, unknown)."""
    import release_families as RF
    base = member.rsplit("/", 1)[-1]
    if member.endswith(NATIVE) or base.endswith(".so"):
        names = merged.get(member) or [base.split(".", 1)[0]]
        owners = {fam.binding(n) for n in names}
        return owners.pop() if len(owners) == 1 and None not in owners else SHARED
    if member.startswith("mojolearn/") and member.endswith(".py"):
        own = RF.python_owner(fam, member[len("mojolearn/"):])
        return own if own not in (None, RF.PY_NOT_GLUE) else SHARED
    return SHARED


def member_buckets(members, merged, fam):
    """{member: family} of MEMBERS by member_family."""
    return {m: member_family(fam, m, merged) for m in sorted(members)}


def buckets(members, merged, fam, where=None):
    """{family: sha256} over MEMBERS grouped by member_family (every family of the map, empty ones included);
    WHERE: the member_buckets already computed."""
    where = where if where is not None else member_buckets(members, merged, fam)
    rows = {name: [] for name in fam.names()}
    for m in sorted(members):
        rows.setdefault(where[m], []).append("%s\0%s\n" % (m, members[m]))
    return {name: sha256_bytes("".join(r).encode()) for name, r in rows.items()}


def column_key(column, wheels, commit, root=ROOT, fam=None):
    """The content key of COLUMN recorded from WHEELS with the harness at COMMIT (the module docstring)."""
    if column not in COLUMNS:
        raise ValueError("column %r: expected one of %s" % (column, ", ".join(COLUMNS)))
    fam = fam or load_families(commit, root)
    members, merged = wheel_content(wheels)
    h = harness(commit, root)
    where = member_buckets(members, merged, fam)
    key = dict(schema=SCHEMA, column=column, members=members, harness=h,
               buckets=buckets(members, merged, fam, where), harness_digest=digest(h), member_bucket=where)
    key["digest"] = digest(dict(column=column, members=members, harness=h))
    return key


def changed_members(old, new, limit=8):
    """The member and harness paths that differ between two keys (added, removed or other bytes)."""
    out = []
    for part in ("harness", "members"):
        a, b = old.get(part) or {}, new.get(part) or {}
        if part == "members":
            a, b = keyed_members(a), keyed_members(b)
        out += sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return out[:limit] + (["... %d more" % (len(out) - limit)] if len(out) > limit else [])


def moved_buckets(old, new, root=ROOT):
    """The buckets whose members differ between OLD and NEW. A changed harness copy (harness_copy) is left out when
    both keys' copies are their own harness map byte for byte (copies_match): the harness view judges it. With a
    `member_bucket` in either key, the buckets of the changed members (a member neither key places: `shared`);
    with none (two older keys), the buckets whose digests differ (a changed harness copy then moves `shared`)."""
    # both keys read through keyed_members: a stored key made before the tier rule (fast members in it) moves
    # nothing for its fast members
    om, nm = keyed_members(old.get("members") or {}), keyed_members(new.get("members") or {})
    diff = {m for m in set(om) | set(nm) if om.get(m) != nm.get(m)}
    copies = {m for m in diff if harness_copy(m)}
    if copies and not (copies_match(old, root) and copies_match(new, root)):
        copies = set()
    rest = diff - copies
    if not rest:
        return set()
    ow, nw = old.get("member_bucket"), new.get("member_bucket")
    if not isinstance(ow, dict) and not isinstance(nw, dict):
        ob, nb = old.get("buckets") or {}, new.get("buckets") or {}
        return {f for f in set(ob) | set(nb) if ob.get(f) != nb.get(f)}
    # a member's bucket under the map of the NEW key (the map the lanes' families are read from, as for the bucket
    # digests); a member only the old wheels had, by the old key's map; unplaced: `shared`
    ow, nw = ow if isinstance(ow, dict) else {}, nw if isinstance(nw, dict) else {}
    return {(nw.get(m) if m in nm else ow.get(m)) or SHARED for m in rest}


def covered(old, new, lanes, fam, root=ROOT):
    """(lanes OLD's record still stands for, {lane: why not}) among LANES, for a record keyed OLD and owed under NEW.
    Equal digests cover everything; else a lane is covered when the column is equal, its harness view is equal
    (harness_owed: the core and its own entries and fragments) and every bucket of its families plus `shared` is
    unchanged (every bucket when the map does not know its families)."""
    if old.get("schema") != SCHEMA or new.get("schema") != SCHEMA:
        return [], {lane: "no content key" for lane in lanes}
    if old.get("column") != new.get("column"):
        return [], {lane: "another column (%s)" % old.get("column") for lane in lanes}
    if old.get("digest") == new.get("digest"):
        return list(lanes), {}
    what = ", ".join(changed_members(old, new))
    owed = {}
    if old.get("harness_digest") != new.get("harness_digest"):
        every, owed = harness_owed(old.get("harness") or {}, new.get("harness") or {}, lanes, root)
        if every:
            return [], {lane: "the harness changed: %s (%s)" % (what, every) for lane in lanes}
    moved = moved_buckets(old, new, root)
    ok, why = [], {}
    for lane in lanes:
        if lane in owed:
            why[lane] = owed[lane]
            continue
        fams = fam.lane_families(lane)
        # a lane of unknown loads needs every bucket
        hit = sorted(moved if fams is None or tuple(fams) == (SHARED,) else moved & (set(fams) | {SHARED}))
        if hit:
            why[lane] = "%s changed (%s)" % (", ".join(hit), what)
        else:
            ok.append(lane)
    return ok, why


# ---------------------------------------------------------------- the harness, per lane
_BLOBS = {}
_VIEWS = {}
_COPIES = {}


def read_blobs(blobs, root=ROOT):
    """{blob: bytes} of BLOBS from ROOT's object store (one `git cat-file --batch`), cached; a blob the store does
    not hold is absent from the result."""
    want = sorted({b for b in blobs if isinstance(b, str) and (str(root), b) not in _BLOBS})
    if want:
        p = subprocess.run(["git", "-C", str(root), "cat-file", "--batch"], input=("\n".join(want) + "\n").encode(),
                           capture_output=True)
        out, pos = p.stdout, 0
        for b in want:
            nl = out.find(b"\n", pos)
            if p.returncode != 0 or nl < 0:
                break
            head = out[pos:nl].split()
            pos = nl + 1
            if len(head) == 3 and head[1] == b"blob" and head[0].decode() == b:
                size = int(head[2])
                _BLOBS[(str(root), b)] = out[pos:pos + size]
                pos += size + 1
            elif len(head) == 3:
                pos += int(head[2]) + 1   # not a blob: skipped, not cached
    return {b: _BLOBS[(str(root), b)] for b in blobs if (str(root), b) in _BLOBS}


def harness_copy(member):
    """The harness path a wheel member is a byte copy of (tools/generated_wheel_members.py), when it is a harness
    Python file the lanes run (the core or a fragment), else None."""
    import generated_wheel_members as G
    src = G.source_path(member)
    return src if src is not None and is_harness_python(src) else None


def is_harness_python(path):
    return path == HARNESS_CORE or (path.startswith(FRAGMENT_DIR) and path.endswith(".py")
                                    and "/" not in path[len(FRAGMENT_DIR):])


def copies_match(key, root=ROOT):
    """True when KEY's wheels carry no harness copy, or carry exactly one copy of each harness Python file of its
    harness map, byte for byte the blob the map names."""
    members, h = key.get("members") or {}, key.get("harness") or {}
    copies = {m: harness_copy(m) for m in members}
    copies = {m: s for m, s in copies.items() if s}
    if not copies:
        return True
    stamp = (str(root), digest(dict(c=sorted((m, members[m]) for m in copies), h=h)))
    if stamp not in _COPIES:
        py = {p for p in h if is_harness_python(p)}
        ok = sorted(copies.values()) == sorted(py)
        if ok:
            data = read_blobs([h[p] for p in py], root)
            ok = all(h[s] in data and sha256_bytes(data[h[s]]) == members[m] for m, s in copies.items())
        _COPIES[stamp] = ok
    return _COPIES[stamp]


def _qualified_walk(tree):
    """(node, qualified name of the enclosing functions and classes) over TREE."""
    stack = [(tree, "")]
    while stack:
        node, q = stack.pop()
        for ch in ast.iter_child_nodes(node):
            cq = q
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                cq = (q + "." if q else "") + ch.name
            elif isinstance(ch, ast.Lambda):
                cq = (q + "." if q else "") + "<lambda>"
            yield ch, q
            stack.append((ch, cq))


def _loads(nodes):
    """The names loaded (or deleted) anywhere under NODES."""
    out = set()
    for n in nodes:
        for x in ast.walk(n):
            if isinstance(x, ast.Name) and not isinstance(x.ctx, ast.Store):
                out.add(x.id)
    return out


def _scopes(text, name):
    """The compiler's own scope analysis of TEXT (symtable): (module-level bindings, imported names, every global
    name referenced anywhere, {(function name, line): the global names its body references, nested scopes
    included}) for its top-level functions. A local variable is not a global reference."""
    top = symtable.symtable(text, name, "exec")

    def refs(t):
        kind = str(t.get_type()).lower()
        out = set()
        for s in t.get_symbols():
            if not s.is_referenced():
                continue
            if kind.endswith("module") or s.is_global() or (kind.endswith("class") and not s.is_free()):
                out.add(s.get_name())
        for ch in t.get_children():
            out |= refs(ch)
        return out
    binds = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported()}
    imported = {s.get_name() for s in top.get_symbols() if s.is_imported() and not s.is_assigned()}
    funcs = {(ch.get_name(), ch.get_lineno()): refs(ch) for ch in top.get_children()
             if str(ch.get_type()).lower().endswith("function")}
    return binds, imported, refs(top), funcs


def _module_bindings(body, imports=True):
    """The module-level names BODY binds (functions, classes, assignments and, with IMPORTS, imports), without
    entering a function or class body; (names, why not) when a star import makes them unknown."""
    names, why = set(), ""
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for a in stmt.names:
                if a.name == "*":
                    why = "a star import at line %d" % stmt.lineno
                if imports:
                    names.add(a.asname or a.name.split(".")[0])
            continue
        for x in ast.walk(stmt):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                names.add(x.id)
        for sub in ("body", "orelse", "finalbody"):
            inner = getattr(stmt, sub, None)
            if isinstance(inner, list):
                more, w = _module_bindings(inner, imports)
                names |= more
                why = why or w
        for h in getattr(stmt, "handlers", None) or ():
            more, w = _module_bindings(h.body, imports)
            names |= more
            why = why or w
    return names, why


def _keys_only(node, up):
    """True when the registry NODE is read for its lane NAMES only (iterated, tested with `in`, or given to
    sorted/len/list/set/tuple/frozenset), never for a lane's body."""
    if isinstance(up, ast.comprehension) and up.iter is node:
        return True
    if isinstance(up, (ast.For, ast.AsyncFor)) and up.iter is node:
        return True
    if isinstance(up, ast.Compare) and node in up.comparators and all(isinstance(o, (ast.In, ast.NotIn))
                                                                       for o in up.ops):
        return True
    return isinstance(up, ast.Call) and isinstance(up.func, ast.Name) and up.func.id in (
        "sorted", "len", "list", "set", "tuple", "frozenset") and node in up.args and len(up.args) == 1


def _dump(node):
    return sha256_bytes(ast.dump(node, include_attributes=False).encode())


def _string_prefixes(node):
    """The literal leading text of every string NODE can evaluate to, or None when one is not literal."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr) and node.values and isinstance(node.values[0], ast.Constant):
        return [str(node.values[0].value)]
    if isinstance(node, ast.IfExp):
        a, b = _string_prefixes(node.body), _string_prefixes(node.orelse)
        return None if a is None or b is None else a + b
    return None


#: the harness's batch declaration call (identity_break._batch_decl(spec, *lanes, revision=None))
BATCH_DECL = "_batch_decl"


def _string_constants(body):
    """{name: text} of the module-level names BODY binds exactly once, by a plain `name = "<str>"` assignment."""
    counts, texts = {}, {}
    for stmt in body:
        for x in ast.walk(stmt):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store):
                counts[x.id] = counts.get(x.id, 0) + 1
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) \
                and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            texts[stmt.targets[0].id] = stmt.value.value
    return {n: t for n, t in texts.items() if counts.get(n) == 1}


def batch_na_decl(stmt, consts):
    """{lane: n/a text} when STMT is a top-level `_batch_decl("n/a:<reason>", "lane", ...)` (the spec a string
    literal or a module-level string constant of CONSTS, every lane a string literal, no `revision=`), else None.

    THE BATCH N/A DECLARATION IS PER LANE (lane admit-batch-decl, 2026-12-02). Such a statement only stores a sentence
    in BATCH for the lanes it names: no train, infer or model hash can read it, and it computes nothing (recording
    again would write the same sentence, and the admission takes a lane's recorded `n/a:UNDECLARED` as its current
    string declaration: tools/admit_batch_decl.py). As import-time code it was CORE, so declaring fn-rankdata's
    missing batch owed every one of the 1107 lanes. It is now each named lane's own `batch_na` entry (lane_view)
    and is cut from the fragment's import code and its per-lane text (fragment_text_key). A callable spec, a
    computed name, a starred lane or a `revision=` is not one: it stays a statement (core), fail closed."""
    if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
        return None
    call = stmt.value
    if not (isinstance(call.func, ast.Name) and call.func.id == BATCH_DECL) or call.keywords or len(call.args) < 2:
        return None
    spec = call.args[0]
    if isinstance(spec, ast.Constant) and isinstance(spec.value, str):
        text = spec.value
    elif isinstance(spec, ast.Name):
        text = consts.get(spec.id)
    else:
        return None
    if not isinstance(text, str) or not text.startswith("n/a:") or len(text) <= 4:
        return None
    names = [a.value for a in call.args[1:] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    if len(names) != len(call.args) - 1 or len(set(names)) != len(names):
        return None
    return {n: text for n in names}


def fragment_text_key(text, tree, decls):
    """The fragment's text with each batch n/a declaration statement of DECLS (top-level statements) cut out, with
    the blank lines between it and its neighbouring statements (outside any statement, so never inside a string),
    as a digest: what a lane of the fragment rests on besides its `batch_na` entry. Everything else, comments
    included, is compared byte for byte, as the blob was."""
    lines = text.split("\n")
    drop = set()
    body = tree.body

    def start(s):
        return min([s.lineno] + [d.lineno for d in getattr(s, "decorator_list", None) or ()])

    for i, stmt in enumerate(body):
        if stmt not in decls:
            continue
        lo, hi = start(stmt) - 1, stmt.end_lineno          # 0-based [lo, hi)
        drop.update(range(lo, hi))
        floor = body[i - 1].end_lineno if i > 0 else 0
        j = lo - 1
        while j >= floor and not lines[j].strip():
            drop.add(j)
            j -= 1
        ceil = start(body[i + 1]) - 1 if i + 1 < len(body) else len(lines)
        j = hi
        while j < ceil and not lines[j].strip():
            drop.add(j)
            j += 1
    kept = "\n".join(line for k, line in enumerate(lines) if k not in drop)
    return "text:" + sha256_bytes(kept.rstrip("\n").encode("utf-8"))


def fragment_facts(text):
    """What a lane fragment's text says about the lanes, read without running it (one unit of harness_view):
    dict(lanes, defs, refs, lane_refs, dynamic (why or ""), whole (why or ""), table_refs, items), where `items` is
    its top-level statements as ("stmt", digest, loads) or ("func", name, head digest, body digest, body loads,
    runs at import), so the import-time code can be put together once every fragment's calls are known."""
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        return dict(whole="it does not parse (%s)" % exc.msg)
    lanes, whole, dynamic, lane_refs = set(), [], [], set()
    parent = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parent[ch] = node
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "lane":
            if len(node.args) == 1 and not node.keywords and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                lanes.add(node.args[0].value)
            else:
                whole.append("a lane(...) with a computed name at line %d" % node.lineno)
        elif isinstance(node, ast.Global):
            whole.append("`global` at line %d" % node.lineno)
        elif isinstance(node, ast.Name) and node.id in DYNAMIC_NAMES and not isinstance(node.ctx, ast.Store):
            call = parent.get(node)
            if not (node.id == "vars" and isinstance(call, ast.Call) and call.func is node and call.args):
                dynamic.append("%s at line %d" % (node.id, node.lineno))   # vars(obj) reads obj, not a scope
        elif isinstance(node, ast.Attribute) and node.attr in DYNAMIC_ATTRS:
            dynamic.append(".%s at line %d" % (node.attr, node.lineno))
        elif isinstance(node, ast.Attribute) and node.attr == "import_module":
            call = parent.get(node)
            pre = _string_prefixes(call.args[0]) if isinstance(call, ast.Call) and call.func is node \
                and call.args else None
            if pre is None or not all(p.startswith("mojolearn") and "_identity" not in p for p in pre):
                dynamic.append("import_module at line %d" % node.lineno)
        elif isinstance(node, ast.Attribute) and node.attr == "modules" and isinstance(node.value, ast.Name) \
                and node.value.id == "sys":
            # sys.modules: a store, a removal whose result is dropped, or a read by a constant name never reaches
            # the harness module; anything else might
            up = parent.get(node)
            fine = False
            if isinstance(up, ast.Subscript):
                fine = not isinstance(up.ctx, ast.Load) or (isinstance(up.slice, ast.Constant)
                                                             and "_identity" not in str(up.slice.value))
            elif isinstance(up, ast.Attribute) and up.attr in ("get", "pop", "setdefault"):
                call = parent.get(up)
                if isinstance(call, ast.Call) and call.args:
                    const = isinstance(call.args[0], ast.Constant) and "_identity" not in str(call.args[0].value)
                    fine = const or (up.attr == "pop" and isinstance(parent.get(call), ast.Expr))
            elif isinstance(up, ast.Compare):
                fine = True   # `name in sys.modules`
            if not fine:
                dynamic.append("sys.modules at line %d" % node.lineno)
        elif isinstance(node, ast.Name) and node.id in REGISTRIES and not isinstance(node.ctx, ast.Store):
            up = parent.get(node)
            if isinstance(up, ast.Subscript) and up.value is node and isinstance(up.slice, ast.Constant) \
                    and isinstance(up.slice.value, str):
                lane_refs.add(up.slice.value)
            elif not _keys_only(node, up):
                dynamic.append("%s at line %d" % (node.id, node.lineno))
    table_refs = sorted({n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in LANE_TABLES}
                        | {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value in LANE_TABLES})
    _defs, star = _module_bindings(tree.body, imports=False)
    if star:
        whole.append(star)
    try:
        binds, imported, refs, fscopes = _scopes(text, "fragment")
    except SyntaxError as exc:
        return dict(whole="its scopes are not read (%s)" % exc.msg)
    # an imported name is the imported module's code, not this fragment's (its import runs at load: `items`)
    defs = binds - imported
    defs.discard("_")   # every `@lane(...) def _` rebinds it; the harness allows that one name only
    refs = set(refs)
    refs.discard("_")
    items = []
    consts = _string_constants(tree.body)
    batch_na, decl_stmts = {}, set()
    for stmt in tree.body:
        decl = batch_na_decl(stmt, consts)
        if decl is not None and not set(decl) & set(batch_na):
            batch_na.update(decl)
            decl_stmts.add(stmt)
    for stmt in tree.body:
        if stmt in decl_stmts:
            continue   # a lane's batch n/a sentence: its `batch_na` entry, not import-time code (batch_na_decl)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue   # a docstring or a bare constant: does nothing
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            head = copy.copy(stmt)
            head.body = [ast.Pass()]
            runs = not all(isinstance(d, ast.Call) and isinstance(d.func, ast.Name)
                           and d.func.id in REGISTERING_DECORATORS for d in stmt.decorator_list)
            items.append(("func", stmt.name, _dump(head), sha256_bytes("".join(
                ast.dump(s, include_attributes=False) for s in stmt.body).encode()),
                sorted(fscopes.get((stmt.name, stmt.lineno), _loads(stmt.body))), runs,
                sorted(_loads(stmt.decorator_list + [stmt.args]
                                                              + ([stmt.returns] if stmt.returns else [])))))
        else:
            items.append(("stmt", _dump(stmt), sorted(_loads([stmt]))))
    return dict(lanes=sorted(lanes), defs=sorted(defs), refs=sorted(refs), lane_refs=sorted(lane_refs),
                dynamic="; ".join(dynamic[:3]), whole="; ".join(whole[:3]), table_refs=table_refs, items=items,
                batch_na=sorted(batch_na.items()), text_key=fragment_text_key(text, tree, decl_stmts))


def core_facts(data):
    """The core (tools/identity_break.py bytes) read without running it (one unit of harness_view): dict(core:
    sha256 of the bytes with each lane table's value replaced by a placeholder, or of the whole bytes when the
    tables cannot be split (split: why not), tables: {table: {lane: value}}, refs: the names it loads)."""
    try:
        text = data.decode("utf-8")
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError) as exc:
        return dict(core="bytes:" + sha256_bytes(data), split="it does not parse (%s)" % type(exc).__name__,
                    tables={}, refs=[])
    try:
        binds, _imported, refs, _f = _scopes(text, "core")
    except SyntaxError as exc:
        return dict(core="bytes:" + sha256_bytes(data), split="its scopes are not read (%s)" % exc.msg,
                    tables={}, refs=[])
    refs = sorted(refs)
    # the names the core binds: a fragment may not rebind one to another object (_load_lane_fragments refuses it),
    # so a fragment's binding of one (the same import) is the core's
    defs = sorted(binds | _module_bindings(tree.body)[0])
    whole = dict(core="bytes:" + sha256_bytes(data), tables={}, refs=refs, defs=defs)
    assigned = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for x in ast.walk(t):
                    if isinstance(x, ast.Name) and x.id in LANE_TABLES:
                        assigned.setdefault(x.id, []).append(node)
    problems = []
    for name in LANE_TABLES:
        nodes = assigned.get(name) or []
        if len(nodes) != 1:
            problems.append("%s is assigned %d times at module level" % (name, len(nodes)))
            continue
        node = nodes[0]
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Dict)):
            problems.append("%s is not one name assigned one dict literal" % name)
    for node, q in _qualified_walk(tree):
        if isinstance(node, ast.Constant) and node.value in LANE_TABLES:
            problems.append("%s is named by a string at line %d" % (node.value, node.lineno))
        if isinstance(node, ast.Name) and node.id in LANE_TABLES:
            if isinstance(node.ctx, ast.Store):
                if not any(t is node for n in assigned.get(node.id) or () for t in getattr(n, "targets", ())):
                    problems.append("%s is bound again at line %d" % (node.id, node.lineno))
            elif isinstance(node.ctx, ast.Del) or q not in TABLE_READERS:
                problems.append("%s is used at line %d (in %s)" % (node.id, node.lineno, q or "the module"))
    tables, spans = {}, []
    if not problems:
        starts, pos = [], 0
        for line in data.split(b"\n"):
            starts.append(pos)
            pos += len(line) + 1
        for name in LANE_TABLES:
            value = assigned[name][0].value
            entries = {}
            for k, v in zip(value.keys, value.values):
                if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
                    problems.append("%s has a key that is not a string literal" % name)
                    break
                try:
                    entries[k.value] = ast.literal_eval(v)
                except ValueError:
                    problems.append("%s[%r] is not a literal" % (name, k.value))
                    break
            a = starts[value.lineno - 1] + value.col_offset
            b = starts[value.end_lineno - 1] + value.end_col_offset
            span = data[a:b]
            try:
                same = span[:1] == b"{" and span[-1:] == b"}" and ast.literal_eval(span.decode("utf-8")) == entries
            except (ValueError, SyntaxError, UnicodeDecodeError):
                same = False
            if not same:
                problems.append("%s's source span is not its dict literal" % name)
            tables[name] = entries
            spans.append((a, b, name))
    if problems:
        return dict(whole, split="; ".join(problems[:3]))
    out, last = [], 0
    for a, b, name in sorted(spans):
        out += [data[last:a], ("{%s}" % name).encode()]
        last = b
    out.append(data[last:])
    return dict(core="split:" + sha256_bytes(b"".join(out)), split="", tables=tables, refs=refs, defs=defs)


def _facts_unit(job):
    kind, data = job
    if kind == "core":
        return core_facts(data)
    try:
        return fragment_facts(data.decode("utf-8"))
    except UnicodeDecodeError:
        return dict(whole="it is not UTF-8")


def _facts(jobs, workers=None):
    """[facts] of JOBS ([(kind, bytes)]), across the cores (workers = cpu count, capped by the units): each unit
    is one file's syntax tree, independent of the others."""
    n = max(1, min(len(jobs), int(workers or os.cpu_count() or 1)))
    if n > 1:
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=n) as pool:
                return list(pool.map(_facts_unit, jobs, chunksize=max(1, len(jobs) // (4 * n))))
        except (OSError, RuntimeError, ImportError):
            pass   # no process pool here (a sandbox): the same units, in this process
    return [_facts_unit(j) for j in jobs]


def harness_view(hmap, root=ROOT, workers=None):
    """The harness map HMAP ({path: blob}) split per lane (the module docstring, THE HARNESS PER LANE): dict(core:
    digest every lane rests on, why: "" or why it is not read (then nothing is per lane), tables, lane_fragments
    {lane: [fragment paths]}, reach {fragment: [fragments it reaches, itself included]}, blobs, split, parts).
    Cached per map."""
    stamp = (str(root), digest(hmap))
    if stamp in _VIEWS:
        return _VIEWS[stamp]
    frags = sorted(p for p in hmap if p != HARNESS_CORE and is_harness_python(p))
    other = {p: b for p, b in hmap.items() if p != HARNESS_CORE and p not in frags}
    view = dict(core="", why="", tables={}, lane_fragments={}, reach={}, blobs=dict(hmap), split="", parts={})
    if HARNESS_CORE not in hmap:
        view["why"] = "no %s in the harness map" % HARNESS_CORE
        _VIEWS[stamp] = view
        return view
    data = read_blobs([hmap[HARNESS_CORE]] + [hmap[f] for f in frags], root)
    missing = [p for p in [HARNESS_CORE] + frags if hmap[p] not in data]
    if missing:
        view["why"] = "blob of %s not in this clone" % ", ".join(missing[:3])
        _VIEWS[stamp] = view
        return view
    facts = _facts([("core", data[hmap[HARNESS_CORE]])] + [("fragment", data[hmap[f]]) for f in frags], workers)
    core, ff = facts[0], dict(zip(frags, facts[1:]))
    split = core.get("split") or ""
    readers = [f for f in frags if ff[f].get("table_refs")]
    if readers and not split:
        split = "a fragment names a lane table (%s)" % ", ".join(readers[:3])
    tables = {} if split else core.get("tables") or {}
    # every fragment's code that runs when the harness loads it: its statements, the heads of its functions, and
    # the bodies of the functions any import-time code (of any fragment) calls, to a fixed point
    core_defs = set(core.get("defs") or ())
    defs_of = {f: set(ff[f].get("defs") or ()) - core_defs for f in frags}
    funcs = {}
    for f in frags:
        for it in ff[f].get("items") or ():
            if it[0] == "func":
                funcs.setdefault(it[1], []).append((f, it))
    runs, names = set(), set()
    for f in frags:
        for it in ff[f].get("items") or ():
            if it[0] == "stmt":
                names |= set(it[2])
            else:
                names |= set(it[6])
                if it[5]:
                    runs.add((f, it[1]))
    grew = True
    while grew:
        grew = False
        for name in list(names):
            for f, it in funcs.get(name, ()):
                if (f, name) not in runs:
                    runs.add((f, name))
                    grew = True
        for f, name in list(runs):
            for _f, it in funcs.get(name, ()):
                if _f == f and not set(it[4]) <= names:
                    names |= set(it[4])
                    grew = True
    imports = {}
    for f in frags:
        items = ff[f].get("items")
        if items is None:
            imports[f] = "whole"
            continue
        imports[f] = digest([[it[0], it[1]] if it[0] == "stmt" else
                             [it[0], it[1], it[2], it[3] if (f, it[1]) in runs else None] for it in items])
    core_refs = set(core.get("refs") or ())
    whole = {f: ff[f]["whole"] for f in frags if ff[f].get("whole")}
    whole.update({f: "the core names %s" % ", ".join(sorted(core_refs & defs_of[f])[:3])
                  for f in frags if f not in whole and core_refs & defs_of[f]})
    parts = dict(core=core.get("core"), split=split or "", other=other, imports=imports,
                 whole={f: hmap[f] for f in sorted(whole)})
    if split:
        parts["core"] = "bytes:" + sha256_bytes(data[hmap[HARNESS_CORE]])
    view.update(core=digest(parts), parts=parts, split=split, tables=tables, whole_why=whole)
    registers = {}
    for f in frags:
        for lane in ff[f].get("lanes") or ():
            registers.setdefault(lane, []).append(f)
    edges = {}
    for g in frags:
        if ff[g].get("dynamic") or ff[g].get("whole"):
            edges[g] = set(frags)
            continue
        refs = set(ff[g].get("refs") or ())
        e = {f for f in frags if f != g and refs & defs_of[f]}
        for lane in ff[g].get("lane_refs") or ():
            e |= set(registers.get(lane, ()))
        edges[g] = e
    reach = {}
    for g in frags:
        seen, todo = {g}, [g]
        while todo:
            for f in edges[todo.pop()]:
                if f not in seen:
                    seen.add(f)
                    todo.append(f)
        reach[g] = sorted(seen)
    # a lane's batch n/a sentence and each fragment's text without those statements (batch_na_decl): a fragment the
    # facts could not read keeps its blob; a lane declared twice is not split (its entry reads every declaration)
    batch_na = {}
    for f in frags:
        for lane, text in ff[f].get("batch_na") or ():
            batch_na.setdefault(lane, []).append(text)
    view.update(lane_fragments={lane: sorted(fs) for lane, fs in registers.items()}, reach=reach,
                dynamic={f: ff[f]["dynamic"] for f in frags if ff[f].get("dynamic")},
                batch_na={lane: (texts[0] if len(texts) == 1 else sorted(texts)) for lane, texts in batch_na.items()},
                text_keys={f: ff[f].get("text_key") or "blob:" + hmap[f] for f in frags})
    _VIEWS[stamp] = view
    return view


def lane_view(view, lane):
    """What LANE alone rests on in VIEW: its entry in each lane table and {fragment: blob} of the fragments that
    register it and every fragment they reach."""
    reach = set()
    for f in view["lane_fragments"].get(lane, ()):
        reach |= set(view["reach"].get(f, (f,)))
    keys = view.get("text_keys") or {}
    return dict(tables={t: (view["tables"].get(t) or {}).get(lane) for t in sorted(view["tables"])},
                fragments={f: keys.get(f) or view["blobs"].get(f) for f in sorted(reach)},
                batch_na=(view.get("batch_na") or {}).get(lane))


def harness_owed(old, new, lanes, root=ROOT):
    """(why every lane is owed, or "", {lane: why}) for LANES between the harness maps OLD and NEW ({path: blob})."""
    if old == new:
        return "", {}
    vo, vn = harness_view(old, root), harness_view(new, root)
    for v in (vo, vn):
        if v["why"]:
            return "not read per lane: " + v["why"], {}
    if vo["core"] != vn["core"]:
        po, pn = vo["parts"], vn["parts"]
        what = []
        if po.get("core") != pn.get("core"):
            what.append(HARNESS_CORE + (" (outside the lane tables)" if not (vo["split"] or vn["split"])
                                        else " (lane tables not split: %s)" % (vo["split"] or vn["split"])))
        for part, label in (("other", "%s"), ("imports", "%s, the code that runs when it loads"),
                            ("whole", "%s, read whole by every lane")):
            a, b = po.get(part) or {}, pn.get(part) or {}
            what += [label % p for p in sorted(set(a) | set(b)) if a.get(p) != b.get(p)]
        return "shared harness code changed: " + ", ".join(what[:4] or ["the harness layout"]), {}
    owed = {}
    for lane in lanes:
        a, b = lane_view(vo, lane), lane_view(vn, lane)
        # A lane the old harness did not declare (its records read batch `n/a:UNDECLARED`) and the new one declares
        # with an n/a SENTENCE owes nothing: the admission takes the recorded n/a:UNDECLARED as that declaration
        # (tools/admit_batch_decl.py). Any other change of the declaration (a sentence changed or removed) owes it.
        if a.get("batch_na") is None and isinstance(b.get("batch_na"), str):
            a = dict(a, batch_na=b["batch_na"])
        if a == b:
            continue
        what = ["%s[%r]" % (t, lane) for t in sorted(set(a["tables"]) | set(b["tables"]))
                if a["tables"].get(t) != b["tables"].get(t)]
        if a.get("batch_na") != b.get("batch_na"):
            what.append("its batch declaration")
        fa, fb = a["fragments"], b["fragments"]
        what += [f for f in sorted(set(fa) | set(fb)) if fa.get(f) != fb.get(f)]
        owed[lane] = "the harness changed for this lane: " + ", ".join(what[:4])
    return "", owed


# ---------------------------------------------------------------- stages (one recorder run per family)
def stage_of(fam, lane):
    """THE ONE STAGE A LANE RECORDS IN (Andrew 2026-12-01: "why can't the apple be done in stages?"): its family. A
    lane that loads several families (`Families.lane_families` a tuple of two or more; 879 of the 1107 lanes at
    f2929bd12ddd, since a merged binary loads several) records in the LAST of them in the map's family order
    (bindings/release_families.json `families` lists the foundations first: linear, linalg, prep, metrics; the
    specific families after), so a lane of linalg, metrics, tokenizer and neural records with neural. At
    f2929bd12ddd that cuts 1107 lanes into neural 355, decomp 315, stats 159, trees 115, cluster 107, prep 23,
    kernel 11, nlme 8, tokenizer 6, metrics 6, shared 1, series 1 (the first-family rule put 647 in linear). Every
    lane is in exactly one stage; a
    lane of unknown loads (`shared`) or one the map does not have records in the `shared` stage. Where a lane records
    decides nothing about when its record is still valid: that stays `covered` (every bucket of its families)."""
    fams = fam.lane_families(lane)
    if fams is None or tuple(fams) == (SHARED,):
        return SHARED
    order = fam.names()
    return max(fams, key=lambda f: order.index(f) if f in order else -1)


def stages(fam, lanes):
    """[(stage, [lanes in the given order])] of LANES by stage_of, SMALLEST FIRST (lane count, then name): a stage
    that finishes is kept at once, so the short ones are banked before the long ones start."""
    out = {}
    for lane in lanes:
        out.setdefault(stage_of(fam, lane), []).append(lane)
    return sorted(out.items(), key=lambda kv: (len(kv[1]), kv[0]))


def stage_families(fam, lanes):
    """The families a stage's record rests on: every family of every lane in it, plus `shared`."""
    out = {SHARED}
    for lane in lanes:
        fams = fam.lane_families(lane)
        out |= set(fam.names()) if fams is None else set(fams)
    return sorted(out)


def stage_digest(key, families):
    """THE KEY OF ONE STAGE: the device class, the harness and the buckets of the families its lanes load (plus
    `shared`); another family's bytes are not in it. Kept in the stage's manifest (`stage_key`) to name the stage;
    what the release takes is still decided per lane by `covered`, which reads the same buckets."""
    b = key.get("buckets") or {}
    return digest(dict(column=key.get("column"), harness=key.get("harness_digest"),
                       buckets={f: b.get(f) for f in sorted(families)}))


# ---------------------------------------------------------------- the store
def store_root(evidence=None):
    """<evidence root>/release/advance-records (MOJOLEARN_EVIDENCE_ROOT moves it, as it moves the release state)."""
    ev = Path(evidence or os.environ.get("MOJOLEARN_EVIDENCE_ROOT") or os.path.expanduser("~/mojolearn-evidence"))
    return ev / "release" / "advance-records"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def entries(store, kind):
    """[{path, manifest}] of KIND in STORE, newest first."""
    root = Path(store) / kind
    out = []
    for d in sorted(root.glob("*")) if root.is_dir() else []:
        if d.name.startswith("."):
            continue
        try:
            m = json.loads((d / MANIFEST).read_text())
        except (OSError, ValueError):
            continue
        if m.get("schema") == STORE_SCHEMA and m.get("kind") == kind and isinstance(m.get("key"), dict):
            out.append(dict(path=d, manifest=m))
    return sorted(out, key=lambda e: (e["manifest"].get("made", ""), e["path"].name), reverse=True)


def deposit(store, kind, key, src, lanes, wheels=(), origin="", only=None, extra=None):
    """Copy the directory SRC (ONLY: just these subdirectories of it) into STORE under KIND with its advance.json;
    the entry's path. An entry of the same key that already holds these lanes is kept as it is (nothing twice)."""
    for entry in entries(store, kind):
        m = entry["manifest"]
        if (m["key"].get("digest") == key.get("digest") and set(m.get("lanes") or []) >= set(lanes)
                and m.get("gate_ok") == (extra or {}).get("gate_ok")):
            return entry["path"]
    root = Path(store) / kind
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    dest = root / ("%s-%s" % (key["digest"][:12], stamp))
    tmp = root / (".tmp-" + dest.name)
    if tmp.exists():
        shutil.rmtree(tmp)
    ignore = shutil.ignore_patterns("venv", ".venv", "*.whl", "__pycache__")
    if only is None:
        shutil.copytree(src, tmp, ignore=ignore)
    else:
        tmp.mkdir(parents=True)
        for sub in only:
            if (Path(src) / sub).is_dir():
                shutil.copytree(Path(src) / sub, tmp / sub, ignore=ignore)
    doc = dict(schema=STORE_SCHEMA, kind=kind, key=key, lanes=sorted(lanes), made=stamp, origin=str(origin or src),
               wheels=[dict(file=Path(w).name, sha256=sha256_file(w)) for w in wheels], **(extra or {}))
    (tmp / MANIFEST).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    tmp.rename(dest)
    return dest


#: the cell verdicts a stored record stands for: a hash every repeat agreed on, or a declared not-applicable
USABLE_VERDICTS = ("STABLE", "N/A")
_UNUSABLE = {}


def _unusable_cells(path):
    """{lane: first unusable cell} of one record JSON (one unit of unusable_lanes); {"*": why} when unreadable."""
    try:
        with open(path, encoding="utf-8") as fh:
            cells = (json.load(fh) or {}).get("cells")
    except (OSError, ValueError) as exc:
        return {"*": "%s is not read (%s)" % (path, type(exc).__name__)}
    out = {}
    for name, cell in sorted((cells if isinstance(cells, dict) else {}).items()):
        if not isinstance(cell, dict):
            continue   # not a column record's cell (a summary or a test's stand-in): nothing to judge
        lane = name.split("/", 1)[0]
        verdict, hashes = cell.get("verdict"), cell.get("hashes")
        if verdict not in USABLE_VERDICTS or not hashes:
            out.setdefault(lane, "%s %s" % (name, verdict or "without a verdict"))
    return out


def unusable_lanes(path, workers=None):
    """{lane: why} of the lanes a stored entry's records hold a cell of that is not usable (REFUSED, DIVERGENT, any
    verdict but USABLE_VERDICTS, or no hash): THE RECORD DOES NOT STAND FOR THEM (coordinator, 2026-12-02: the Apple
    record d07139133ab6-20261202T062236 had psd-byte-lm-corpus REFUSED by a long-process Metal corruption; recorded
    alone it matches NVIDIA 9/9). The simplest sound form: any such cell owes its lane again on that column, whether
    or not another column refused it too. Every `*.identical.json` and `*.fast.json` under the entry, one file per
    unit across the cores; cached per entry."""
    key = str(path)
    if key not in _UNUSABLE:
        files = sorted(str(p) for pat in ("*.identical.json", "*.fast.json") for p in Path(path).rglob(pat))
        n = max(1, min(len(files), int(workers or os.cpu_count() or 1)))
        found = None
        if n > 1:
            try:
                from concurrent.futures import ProcessPoolExecutor
                with ProcessPoolExecutor(max_workers=n) as pool:
                    found = list(pool.map(_unusable_cells, files))
            except (OSError, RuntimeError, ImportError):
                found = None
        if found is None:
            found = [_unusable_cells(f) for f in files]
        out = {}
        for f, got in zip(files, found):
            for lane, why in got.items():
                out.setdefault(lane, "%s (%s)" % (why, os.path.relpath(f, str(path))))
        _UNUSABLE[key] = out
    return _UNUSABLE[key]


def cover(store, kind, keys, lanes, fam, accept=None, root=ROOT):
    """([(entry, [lanes it stands for])], {lane: why not}) for LANES owed under any of KEYS: the stored entries of
    KIND (newest first, ACCEPT(manifest) when given) each stand for the lanes it recorded whose content is unchanged
    (`covered`) and whose cells in it are all usable (unusable_lanes: a REFUSED cell is not a record; an unreadable
    record file stands for no lane); an entry is taken only for lanes no newer entry already stands for."""
    left = list(lanes)
    taken, why = [], {}
    for entry in entries(store, kind):
        if accept is not None and not accept(entry["manifest"]):
            continue
        bad = unusable_lanes(entry["path"])
        recorded = set(entry["manifest"].get("lanes") or [])
        for lane in [l for l in left if l in recorded and (l in bad or "*" in bad)]:
            why.setdefault(lane, "%s: refused in the stored record: %s" % (entry["path"].name,
                                                                           bad.get(lane) or bad["*"]))
        recorded = {l for l in recorded if l not in bad and "*" not in bad}
        best_ok = []
        for key in keys:
            ok, no = covered(entry["manifest"]["key"], key, [l for l in left if l in recorded], fam, root)
            if len(ok) > len(best_ok):
                best_ok = ok
            for lane, w in no.items():
                why.setdefault(lane, "%s: %s" % (entry["path"].name, w))
        if best_ok:
            taken.append((entry, best_ok))
            got = set(best_ok)
            left = [l for l in left if l not in got]
        if not left:
            break
    for lane in left:
        why.setdefault(lane, "no stored %s record holds it" % kind)
    return taken, {l: why[l] for l in left}


def presumed(store, kind, commit, root=ROOT, accept=None):
    """The newest entry of KIND whose harness equals the harness at COMMIT, or None: before the wheels exist
    (box-stock) the harness is all of the key that can be computed; the members are checked once they are packed."""
    try:
        h = digest(harness(commit, root))
    except ValueError:
        return None
    return next((e for e in entries(store, kind) if e["manifest"]["key"].get("harness_digest") == h
                 and (accept is None or accept(e["manifest"]))), None)


# ---------------------------------------------------------------- the admission of taken records (reuse-check)
#: the file tools/release_identity_wheels.py writes before the admission (REUSE_CONTENT_KEYS of
#: tools/admit_identity_columns.sh, `identity_columns.py reuse-check --content-keys`)
REUSE_KEYS_SCHEMA = "mojolearn.reuse-content-keys.v1"
#: a record's device class -> the column its content key is computed for (the PTX column is the NVIDIA box job's)
CLASS_COLUMN = {"nvidia": "nvidia", "ptx": "nvidia", "amd": "amd", "apple": "apple", "cpu": "cpu"}


def write_reuse_keys(path, commit, taken, wheel_sets):
    """Write the reuse-check's content-key input: the release COMMIT (its harness and family map), the TAKEN
    directory (taken/<kind>/<entry>/ with each entry's advance.json and record files) and {class: [[wheel, ...]]},
    the wheel sets each column's release key is computed from (release_identity_wheels.advance_wheels). The keys
    themselves are not written: the reuse-check computes them from these wheels, so the file names inputs only."""
    doc = dict(schema=REUSE_KEYS_SCHEMA, commit=commit, taken=str(taken),
               wheels={c: [[str(w) for w in ws] for ws in sets] for c, sets in sorted(wheel_sets.items()) if sets})
    Path(path).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return path


def _taken_index(taken):
    """{record sha256: (entry dir, manifest)} over every *.identical.json of every taken/<kind>/<entry>/ whose
    advance.json is a store manifest with a content key (the files hashed across threads: hashlib frees the GIL)."""
    from concurrent.futures import ThreadPoolExecutor
    rows = []
    for d in sorted(Path(taken).glob("*/*")):
        if not d.is_dir() or d.name.startswith("."):
            continue
        try:
            m = json.loads((d / MANIFEST).read_text())
        except (OSError, ValueError):
            continue
        if m.get("schema") != STORE_SCHEMA or not isinstance(m.get("key"), dict):
            continue
        rows += [(p, d, m) for p in sorted(d.rglob("*.identical.json"))]
    with ThreadPoolExecutor(max_workers=max(1, min(len(rows), os.cpu_count() or 1))) as pool:
        shas = list(pool.map(lambda r: sha256_file(r[0]), rows))
    out = {}
    for sha, (_p, d, m) in zip(shas, rows):
        out.setdefault(sha, (d, m))
    return out


def admit_by_content(doc_path, records, root=ROOT, fam=None):
    """THE CONTENT KEY ADMITS A TAKEN RECORD'S LANES (lane admit-content-key, 2026-12-02: the 0.9.0 release took
    Apple and CPU records of the same content from the advance store and its admission then refused them, because
    their lane closure had changed since the commit they were made at: same wheel bytes, same harness, same result,
    AGENTS.md part 4 "a verdict is reused automatically for the same bytes").

    RECORDS: [dict(path, cls, lanes)], the older incoming rows still owed. A row's lanes are admitted when its file is
    byte for byte a record file of an entry under the doc's `taken` directory, and the entry's stored key `covered`s
    the lane under the key of the release's wheels for the row's class (computed here from the doc's wheel sets with
    the harness and family map at the doc's commit), the lane is in the entry's manifest lanes, and none of the
    entry's cells of the lane is unusable (unusable_lanes). Everything else fails closed: no file, an unreadable or
    foreign file, no wheels for the class, a key not computed, a record no entry holds: nothing admitted.

    Returns ({path: sorted admitted lanes}, {path: key12 of the entry that admitted them}, [notes])."""
    notes = []
    try:
        doc = json.loads(Path(doc_path).read_text())
        if not isinstance(doc, dict) or doc.get("schema") != REUSE_KEYS_SCHEMA:
            raise ValueError("schema %r" % (doc.get("schema") if isinstance(doc, dict) else type(doc).__name__))
        commit, taken, wheels = doc.get("commit"), doc.get("taken"), doc.get("wheels")
        if not (isinstance(commit, str) and commit) or not (isinstance(taken, str) and taken) \
                or not isinstance(wheels, dict):
            raise ValueError("commit, taken and wheels are required")
    except (OSError, ValueError) as exc:
        return {}, {}, ["content keys %s not read (%s): nothing admitted by content key" % (doc_path, exc)]
    try:
        fam = fam or load_families(commit, root)
    except Exception as exc:   # fail closed: no family map, no buckets, nothing covered
        return {}, {}, ["family map at %s not read (%s): nothing admitted by content key" % (commit[:12], exc)]
    index = _taken_index(taken)
    by_entry = {}
    for r in records:
        try:
            sha = sha256_file(r["path"])
        except OSError as exc:
            notes.append("%s not read (%s)" % (r["path"], exc))
            continue
        hit = index.get(sha)
        if hit is None:
            notes.append("%s: no taken record holds these bytes" % Path(r["path"]).name)
            continue
        by_entry.setdefault(str(hit[0]), (hit, []))[1].append(r)
    # the release's keys: each wheel set of each class the rows need keyed once, the sets across threads
    classes = sorted({r["cls"] for _hit, rs in by_entry.values() for r in rs})
    sets_of = {}
    for cls in classes:
        sets = wheels.get(cls)
        ok_sets = [tuple(ws) for ws in sets if isinstance(ws, list) and ws and all(isinstance(w, str) for w in ws)] \
            if isinstance(sets, list) else []
        if not ok_sets:
            notes.append("%s: no release wheels named: nothing admitted by content key" % cls)
        sets_of[cls] = [(CLASS_COLUMN.get(cls, cls), ws) for ws in ok_sets]
    items = sorted({item for v in sets_of.values() for item in v})

    def one(item):
        column, ws = item
        try:
            return column_key(column, list(ws), commit, root, fam)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            notes.append("the %s key of %s not computed (%s)" % (column, ", ".join(Path(w).name for w in ws), exc))
            return None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, min(len(items), os.cpu_count() or 1))) as pool:
        computed = dict(zip(items, pool.map(one, items)))
    class_keys = {cls: [computed[i] for i in v if computed.get(i)] for cls, v in sets_of.items()}
    # each row's candidate lanes: in its entry's manifest, no unusable cell there
    groups = {}   # (stored key digest, class) -> (stored key, [(row, candidate lanes)])
    for _d, ((entry, manifest), rows) in sorted(by_entry.items()):
        recorded = set(manifest.get("lanes") or [])
        bad = unusable_lanes(entry)
        for r in rows:
            lanes = sorted(l for l in r["lanes"] if l in recorded and l not in bad and "*" not in bad)
            if lanes and class_keys.get(r["cls"]):
                g = groups.setdefault((str(manifest["key"].get("digest")), r["cls"]), (manifest["key"], []))
                g[1].append((r, lanes))
    admitted, via = {}, {}
    # one `covered` per stored key and class over the union of its rows' lanes (a lane's verdict depends only on
    # the two keys and the lane), the best of the release's keys for the class
    for (sdig, cls), (skey, rows) in sorted(groups.items()):
        union = sorted({l for _r, lanes in rows for l in lanes})
        best = set()
        for k in class_keys[cls]:
            ok, _why = covered(skey, k, union, fam, root)
            if len(ok) > len(best):
                best = set(ok)
        for r, lanes in rows:
            got = sorted(best.intersection(lanes))
            if got:
                admitted[r["path"]] = got
                via[r["path"]] = sdig[:12]
    return admitted, via, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("key", help="print a column's content key digest and its buckets")
    k.add_argument("--column", required=True, choices=COLUMNS)
    k.add_argument("--wheel", action="append", required=True)
    k.add_argument("--commit", default="HEAD", help="the source commit whose harness the record ran")
    k.add_argument("--json", default="", help="write the whole key here")
    ls = sub.add_parser("list", help="the store's entries")
    ls.add_argument("--kind", default="")
    a = ap.parse_args(argv)
    if a.cmd == "key":
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", a.commit], capture_output=True, text=True,
                                check=True).stdout.strip()
        key = column_key(a.column, a.wheel, commit)
        if a.json:
            Path(a.json).write_text(json.dumps(key, indent=1, sort_keys=True) + "\n")
        print("KEY %s %s (%d members, %d harness files)" % (a.column, key["digest"], len(key["members"]),
                                                            len(key["harness"])))
        return 0
    store = store_root()
    kinds = [a.kind] if a.kind else sorted(p.name for p in store.glob("*") if p.is_dir())
    for kind in kinds:
        for e in entries(store, kind):
            m = e["manifest"]
            print("%s %s %s%s lanes=%d made=%s origin=%s" % (
                kind, m["key"].get("column"), m["key"]["digest"][:12],
                " stage=%s/%s" % (m["stage"], (m.get("stage_key") or "")[:12]) if m.get("stage") else "",
                len(m.get("lanes") or []), m.get("made"), m.get("origin")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
