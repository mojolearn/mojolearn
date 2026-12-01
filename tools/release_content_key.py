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
            (PROVENANCE_FIELDS: the PTX set's PTX_BASELINE.json) is keyed with that field dropped. So the compiled
            units the lanes load (every .so, .dylib, .metallib, PTX module), the Python package, its data and the
            runtime libraries are in; the frozen commit, the version string and the wheel's packaging are not.
  harness   {path: git blob} of the lane harness at the record's source commit: tools/identity_break.py (its
            fixtures and LANE_REVISIONS), every lane fragment under tools/identity_lanes/, and the recorder
            tools/record_identity_column.sh (which picks the tier and the side). A changed harness file changes
            every lane's key (the harness is shared code; release_families.harness_owed is the same rule).
  column    the device class (nvidia, ptx, amd, apple, cpu). Where and when the record ran, the machine, the
            freeze commit and the version are not in the key.

PER FAMILY, SO A CHANGE RE-RECORDS ONLY ITS LANES. The members are grouped into buckets by the family map
(bindings/release_families.json): a native file by the bindings its directory's merged index (_mojolearn_merged.json)
lists (or, unmerged, the binding its file name is), a Python file by its `python.rules` family, everything else
(runtime libraries, data, non-glue Python, an unmapped binding) in `shared`. A stored record covers a lane when the
harness and the column are equal and every bucket of the lane's families, and `shared`, is equal; a lane whose
families the map does not know needs every bucket equal. `covered` returns the lanes a stored record still stands
for and, for the rest, what changed (the member names), so only those lanes record again.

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
import datetime as dt
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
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
#: the lane harness (release_families.HARNESS_PATHS) and the recorder that runs it
HARNESS_PATHS = ("tools/identity_break.py", "tools/identity_lanes", "tools/record_identity_column.sh")
MERGED_INDEX = "_mojolearn_merged.json"
NATIVE = (".so", ".dylib", ".metallib", ".ptx", ".hsaco", ".cubin")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def freeze_only(member):
    """True for a wheel member the freeze or the admission writes (never part of a content key)."""
    return (member in FREEZE_ONLY or member.startswith(FREEZE_ONLY_PREFIXES)
            or ".dist-info/" in member or member.endswith("/"))


def member_digest(member, data):
    """sha256 of one member's bytes; a PROVENANCE_FIELDS manifest without its source-commit fields."""
    drop = PROVENANCE_FIELDS.get(member.rsplit("/", 1)[-1])
    if drop:
        try:
            doc = json.loads(data)
        except ValueError:
            return sha256_bytes(data)
        if isinstance(doc, dict):
            return digest({k: v for k, v in doc.items() if k not in drop})
    return sha256_bytes(data)


def wheel_content(wheels):
    """({member: sha256} without the freeze-only members, {member: [bindings]} from every merged index)."""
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
    return members, merged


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


def buckets(members, merged, fam):
    """{family: sha256} over MEMBERS grouped by member_family (every family of the map, empty ones included)."""
    rows = {name: [] for name in fam.names()}
    for m in sorted(members):
        rows.setdefault(member_family(fam, m, merged), []).append("%s\0%s\n" % (m, members[m]))
    return {name: sha256_bytes("".join(r).encode()) for name, r in rows.items()}


def column_key(column, wheels, commit, root=ROOT, fam=None):
    """The content key of COLUMN recorded from WHEELS with the harness at COMMIT (the module docstring)."""
    if column not in COLUMNS:
        raise ValueError("column %r: expected one of %s" % (column, ", ".join(COLUMNS)))
    fam = fam or load_families(commit, root)
    members, merged = wheel_content(wheels)
    h = harness(commit, root)
    key = dict(schema=SCHEMA, column=column, members=members, harness=h,
               buckets=buckets(members, merged, fam), harness_digest=digest(h))
    key["digest"] = digest(dict(column=column, members=members, harness=h))
    return key


def changed_members(old, new, limit=8):
    """The member and harness paths that differ between two keys (added, removed or other bytes)."""
    out = []
    for part in ("harness", "members"):
        a, b = old.get(part) or {}, new.get(part) or {}
        out += sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    return out[:limit] + (["... %d more" % (len(out) - limit)] if len(out) > limit else [])


def covered(old, new, lanes, fam):
    """(lanes OLD's record still stands for, {lane: why not}) among LANES, for a record keyed OLD and owed under NEW.
    Equal digests cover everything; else a lane is covered when the column, the harness and every bucket of its
    families plus `shared` are equal (every bucket when the map does not know its families)."""
    if old.get("schema") != SCHEMA or new.get("schema") != SCHEMA:
        return [], {lane: "no content key" for lane in lanes}
    if old.get("column") != new.get("column"):
        return [], {lane: "another column (%s)" % old.get("column") for lane in lanes}
    if old.get("digest") == new.get("digest"):
        return list(lanes), {}
    what = ", ".join(changed_members(old, new))
    if old.get("harness_digest") != new.get("harness_digest"):
        return [], {lane: "the harness changed: " + what for lane in lanes}
    ob, nb = old.get("buckets") or {}, new.get("buckets") or {}
    moved = {f for f in set(ob) | set(nb) if ob.get(f) != nb.get(f)}
    ok, why = [], {}
    for lane in lanes:
        fams = fam.lane_families(lane)
        need = set(nb) | set(ob) if fams is None or tuple(fams) == (SHARED,) else set(fams) | {SHARED}
        hit = sorted(moved & need)
        if hit:
            why[lane] = "%s changed (%s)" % (", ".join(hit), what)
        else:
            ok.append(lane)
    return ok, why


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


def cover(store, kind, keys, lanes, fam, accept=None):
    """([(entry, [lanes it stands for])], {lane: why not}) for LANES owed under any of KEYS: the stored entries of
    KIND (newest first, ACCEPT(manifest) when given) each stand for the lanes it recorded whose content is unchanged
    (`covered`); an entry is taken only for lanes no newer entry already stands for."""
    left = list(lanes)
    taken, why = [], {}
    for entry in entries(store, kind):
        if accept is not None and not accept(entry["manifest"]):
            continue
        recorded = set(entry["manifest"].get("lanes") or [])
        best_ok = []
        for key in keys:
            ok, no = covered(entry["manifest"]["key"], key, [l for l in left if l in recorded], fam)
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
