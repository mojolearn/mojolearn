#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RUNTIME LIBRARIES AS SUPPLIED: the switch of an experiment build, its manifest and its audit (2026-12-30).

    python3 tools/ops/runtime_supplied.py check RUNTIME_DIR [NAME...]    # each runtime file against its package's record
    python3 tools/ops/runtime_supplied.py switch                         # the switch's name, for a shell script

THE QUESTION (docs/plans/MODULAR_RUNTIME_PACKAGING_2026-12-30.md, "Test whether the redirects are necessary"): does any
operation need the math imports of a bundled runtime library redirected to libMojolearnMath (tools/ops/host_math.py
`patch`) for `identical` mode to give the same bits? An experiment build ships those libraries unchanged and is verified
against the same references.

THE SWITCH: MOJOLEARN_RUNTIME_AS_SUPPLIED, named here only. Unset or 0 (the default): nothing in this file acts and every
build, wheel and audit is as before. 1:
  - tools/ops/capi_wheel.py pack (Linux and macOS: the one step of any build that changes a runtime library) copies every
    bundled runtime library, the archive codecs included, byte for byte: no strip, patchelf, install_name_tool,
    codesign or host_math.py pin. The staged bytes must be the supplier's: the sha256 the package's own record gives
    (`supplier_table`), or the pack fails, naming the file;
  - lib/runtime_supplied.json (MANIFEST) in the package's wheel lists each one: file, sha256, supplier_sha256, package;
  - tools/ops/capi_wheel.py audit does not require of those files what the changes gave them (no platform math import,
    no libm dependency, no absolute search path). It says so in one line per file and still checks their bytes against
    the manifest, their other dependencies and that no library of ours is listed.
libMojolearnMath, the core libraries, their family units and the library choice are built, renamed, relocated and audited
exactly as without the switch.

AN EXPERIMENT BUILD CANNOT BE RELEASED: a wheel with the manifest fails the audit where the switch is not set (the
publishing workflow never sets it), and tools/release_capi.py refuses to run a release with the switch set.

A FILE OF ITS OWN: tools/ops/host_math.py is an input of every library's build key, so the switch there would compile
every library again to change none of them.

PARALLEL: the files are staged on a thread pool, workers = min(files, cores). `supplier_table` parses the environment's
package records in one thread: small JSON files, whose parser holds the interpreter lock.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import struct
import sys
from pathlib import Path

#: THE SWITCH (module note)
SWITCH = "MOJOLEARN_RUNTIME_AS_SUPPLIED"
#: the manifest's name, in mojolearn/lib/ of the package's wheel
MANIFEST = "runtime_supplied.json"
SCHEMA = "mojolearn.runtime-supplied.v1"


def enabled(environ=None):
    """True when the switch is 1; False when it is unset, empty or 0; any other value is refused."""
    value = (os.environ if environ is None else environ).get(SWITCH, "")
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise SystemExit("runtime_supplied: %s=%r: 1 (the runtime libraries as supplied) or 0" % (SWITCH, value))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def supplier_table(runtime_dir):
    """{file name: [{"package", "sha256", "sha256_in_prefix"}]} of the files directly in `runtime_dir` (<environment>/lib),
    from the records the package installer keeps in <environment>/conda-meta: "sha256" is the file's in the supplier's
    package, "sha256_in_prefix" the installed one's where the installer rewrote it."""
    runtime_dir = Path(runtime_dir)
    head = runtime_dir.name + "/"
    table = {}
    for path in sorted((runtime_dir.parent / "conda-meta").glob("*.json")):
        doc = json.loads(path.read_text())
        for row in (doc.get("paths_data") or {}).get("paths") or []:
            rel = row.get("_path") or ""
            name = rel[len(head):]
            if rel.startswith(head) and name and "/" not in name and row.get("sha256"):
                table.setdefault(name, []).append({"package": path.name[:-len(".json")], "sha256": row["sha256"],
                                                   "sha256_in_prefix": row.get("sha256_in_prefix")})
    return table


def row_of(name, data, table):
    """(manifest row, problem) of one runtime file's bytes: the row when they are the supplier's, else the refusal."""
    digest = sha256(data)
    records = table.get(name, [])
    for r in records:
        if r["sha256"] == digest:
            return {"file": name, "sha256": digest, "supplier_sha256": r["sha256"], "package": r["package"]}, None
    if not records:
        return None, "%s: no package record of its environment names it, so nothing says what its supplier shipped" % name
    said = ", ".join("%s: %s" % (r["package"], r["sha256"]) for r in records)
    if any(r["sha256_in_prefix"] == digest for r in records):
        return None, ("%s: the package installer rewrote it for this environment (sha256 %s, the supplier's %s): give "
                      "--runtime-dir an environment that holds the package's own file" % (name, digest, said))
    return None, "%s: sha256 %s is not the supplier's (%s)" % (name, digest, said)


def refuse(problems):
    raise SystemExit("capi_wheel: REFUSING: %s=1 and a staged runtime library is not the supplier's file:\n  %s"
                     % (SWITCH, "\n  ".join(problems)))


def stage(runtime, stage_dir, table, rows):
    """{file name: bytes} of the bundled runtime libraries ({file name: source path}), copied into `stage_dir` and read
    back from there. Each staged file's manifest row is added to `rows`; one that is not the supplier's file refuses the
    pack, every such file named."""
    items = sorted(runtime.items())
    if not items:
        return {}

    def one(item):
        name, src = item
        dst = Path(stage_dir) / name
        shutil.copyfile(src, dst)
        data = dst.read_bytes()
        return (name, data) + row_of(name, data, table)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(items), os.cpu_count() or 1)) as pool:
        staged = list(pool.map(one, items))
    problems = [problem for _name, _data, _row, problem in staged if problem]
    if problems:
        refuse(problems)
    rows.extend(row for _name, _data, row, _problem in staged)
    return {name: data for name, data, _row, _problem in staged}


def manifest_text(rows):
    """The manifest: one file per line."""
    lines = ",\n".join(" " + json.dumps(r, sort_keys=True) for r in sorted(rows, key=lambda r: r["file"]))
    return '{"schema": %s, "switch": %s, "files": [\n%s\n]}\n' % (json.dumps(SCHEMA), json.dumps(SWITCH + "=1"), lines)


def note_of(name, data, row):
    """The audit's line of one file that ships as supplied: what the audit would have refused, and that it does not."""
    import host_math  # tools/ops: the symbol reader and the list of math names, one source
    try:
        fmt, undefined, _defined = host_math.symbols(data)
        found = sorted(undefined & host_math.MATH_SYMBOLS)
        found += [d for d in host_math.needed(fmt, data) if host_math.LIBM.match(d.rsplit("/", 1)[-1])] if fmt else []
        reads = "platform math: " + (", ".join(found) or "none")
    except (ValueError, struct.error, IndexError) as exc:
        reads = "its symbol table could not be read: %r" % exc
    return "host math: %s: as supplied: not required (%s; sha256 %s is that of %s)" % (name, reads, row["sha256"],
                                                                                      row["package"])


def audit(shipped, ours, on=None):
    """The files of one platform's wheels ({file name: bytes}) that ship as supplied: (their names, problems, one line
    per file). `ours(name)` is True for a library this project builds. Without the switch and without a manifest:
    nothing. One without the other is a problem, and so is a manifest row that is not the shipped bytes or not the
    supplier's, a library of ours listed, and a bundled library the manifest does not list; a row with a problem
    excuses its file from nothing."""
    import host_math
    on = enabled() if on is None else on
    text = shipped.get(MANIFEST)
    if text is None:
        return set(), (["%s=1, but the wheels have no %s: they were packed without the switch" % (SWITCH, MANIFEST)]
                       if on else []), []
    if not on:
        return set(), ["%s: an experiment build (%s=1), which is never released; set the switch to audit it as one"
                       % (MANIFEST, SWITCH)], []
    names, problems, lines = set(), [], []
    try:
        doc = json.loads(text)
        listed = {r["file"]: r for r in doc["files"]}
        if doc["schema"] != SCHEMA or len(listed) != len(doc["files"]):
            raise ValueError("schema %r, %d files listed, %d different" % (doc["schema"], len(doc["files"]), len(listed)))
    except (ValueError, KeyError, TypeError) as exc:
        return set(), ["%s cannot be read: %r" % (MANIFEST, exc)], []
    for name, row in sorted(listed.items()):
        if ours(name):
            problems.append("%s lists %s, which this project builds" % (MANIFEST, name))
        elif name not in shipped:
            problems.append("%s lists %s, which no audited wheel ships" % (MANIFEST, name))
        elif not row.get("sha256") == row.get("supplier_sha256") == sha256(shipped[name]):
            problems.append("%s: %s is not the supplier's file (shipped sha256 %s, listed %s, supplier's %s)" % (
                MANIFEST, name, sha256(shipped[name]), row.get("sha256"), row.get("supplier_sha256")))
        else:
            names.add(name)
            lines.append(note_of(name, shipped[name], {"sha256": row["sha256"], "package": row.get("package")}))
    for name in sorted(shipped):
        if name not in listed and not ours(name) and host_math.binary_format(shipped[name]) is not None:
            problems.append("%s does not list the bundled library %s" % (MANIFEST, name))
    return names, problems, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="each runtime file of RUNTIME_DIR against its package's record (exit 1: one is not "
                                     "the supplier's); needs no switch and writes nothing")
    c.add_argument("runtime_dir", type=Path)
    c.add_argument("names", nargs="*", help="default: the libraries the core opens and what they need")
    sub.add_parser("switch", help="print the switch's name (tools/ops/capi_release_build_job.sh sets it by this)")
    a = ap.parse_args(argv)
    if a.cmd == "switch":
        print(SWITCH)
        return 0
    runtime_dir = a.runtime_dir.resolve()
    names = a.names
    if not names:
        import capi_wheel
        platform = "macos" if sys.platform == "darwin" else "linux"
        roots = [runtime_dir / (r + capi_wheel.EXT[platform]) for r in capi_wheel.RUNTIME_ROOTS]
        names = sorted({r.name for r in roots} | set(capi_wheel.closure(platform, roots, runtime_dir)))
    table = supplier_table(runtime_dir)
    bad = 0
    for name in names:
        row, problem = row_of(name, (runtime_dir / name).read_bytes(), table)
        bad += problem is not None
        print("runtime_supplied: " + (problem or "%s: the supplier's file (%s, sha256 %s)" % (name, row["package"],
                                                                                             row["sha256"])))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
