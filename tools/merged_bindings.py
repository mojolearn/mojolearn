#!/usr/bin/env python3
"""Merged bindings: one native file per installed directory set.

Every binding `bindings/<name>.mojo` defines its module body as
`def build_<name>() -> PythonObject` (no @export). Two kinds of root file export
the CPython module init that calls it:

  build/entry/entry_<name>.mojo      one PyInit_<name>; what the per-binding
                                     build script compiles (development, A/Bs,
                                     bisecting). Written by `entry` at build
                                     time, never committed.
  a merged root                      one PyInit per member of a group in
                                     bindings/merged_groups.json; compiled ONCE
                                     by bindings/merged_build.sh into
                                     <dir>/<stem>.so, so code the members share
                                     (sequence ops, linalg, common kernels, the
                                     stdlib) is compiled and embedded once.
                                     Written by `root`, at build time.

The merged file also exports PyInit_<stem>, a module whose `merged_members()`
names its members, so a tool that loads every .so by its stem still loads it.
`index` writes <dir>/_mojolearn_merged.json (stem.so -> members), which
bindings/mojolearn/_merged.py reads to load a member from the merged file when
the member's own .so is absent.

This is build tooling: it never runs in the library.

  python3 tools/merged_bindings.py entry --name N [--outdir DIR]
        write DIR/entry_N.mojo (default build/entry) when it differs; print its path
  python3 tools/merged_bindings.py members --dir fast|identical|host [--platform P] [--byte-lm 0|1]
  python3 tools/merged_bindings.py plan --dir D [--platform P] [--byte-lm 0|1]
        one line per merged file: <stem> <flags-class> <member,member,...>
  python3 tools/merged_bindings.py root --stem S --members a,b,c --out FILE
  python3 tools/merged_bindings.py index --outdir DIR --stem S --members a,b,c
  python3 tools/merged_bindings.py check --dir D --expect "a b c" [--platform P] [--byte-lm 0|1]
        exit 1 unless the manifest's members for D equal the packer's list
  python3 tools/merged_bindings.py owner --outdir DIR --name N
        print the merged file in DIR that holds N (from its index), or nothing
  python3 tools/merged_bindings.py check-index --outdir DIR --dir D [--platform P] [--byte-lm 0|1]
        exit 1 unless DIR's index names exactly the plan's files and members
        and each of those files exists (the packers' gate before staging)

`index` is a read-modify-write of one JSON file, and the release packers run
several merged builds of one directory at once, so it holds an exclusive
flock for the whole update (index_lock below).
"""
import argparse
from collections import Counter
import contextlib
import fcntl
import hashlib
import json
import os
import pathlib
import platform as _platform
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = REPO / "bindings" / "merged_groups.json"
DEVELOPMENT_MANIFEST = REPO / "bindings" / "development_groups.json"
ENTRY_DIR = REPO / "build" / "entry"
INDEX_FORMAT = 1


def manifest(repo=None):
    """The merged manifest of REPO (default: this checkout). tools/bincache.py
    keys a merged build of another tree (a `git archive` of a commit) from
    that tree's own manifest."""
    path = MANIFEST if repo is None else pathlib.Path(repo) / "bindings" / "merged_groups.json"
    return json.loads(path.read_text())


def default_platform():
    return "darwin" if _platform.system() == "Darwin" else "linux"


def members(dir_name, plat, byte_lm, repo=None):
    """{stem: [members]} for one directory set on one platform."""
    m = manifest(repo)
    d = m["dirs"][dir_name]
    out = {stem: list(names) for stem, names in d["groups"].items()}
    if byte_lm:
        for opt, rule in d.get("optional", {}).items():
            stem, plats = optional_rule(dir_name, d, opt, rule)
            if plat in plats and opt not in out[stem]:
                out[stem].append(opt)
    return out


def optional_rule(dir_name, d, name, rule):
    """(group stem, platforms) of one optional member. The manifest form is
    {"group": stem, "platforms": [...]}; a bare platform list is accepted only
    while the directory has ONE group (a member lives in exactly one file)."""
    if isinstance(rule, dict):
        stem, plats = rule.get("group"), rule.get("platforms")
    elif len(d["groups"]) == 1:
        stem, plats = next(iter(d["groups"])), rule
    else:
        raise ValueError(f"merged_groups.json dirs.{dir_name}.optional.{name}: name its group "
                         f"({{\"group\": stem, \"platforms\": [...]}}); the directory has several")
    if stem not in d["groups"] or not isinstance(plats, list):
        raise ValueError(f"merged_groups.json dirs.{dir_name}.optional.{name}: unknown group {stem!r}")
    return stem, plats


def development_members(dir_name, plat, byte_lm, repo=None):
    """Partition the release surface without changing the release manifest.

    Optional members have one explicit owner in this partition and are filtered
    by the release manifest's platform policy before planning physical files.
    A newly shipped binding must be assigned deliberately, never omitted.
    """
    if dir_name not in ("identical", "host"):
        raise ValueError("development builds support identical and host only")
    dev = DEVELOPMENT_MANIFEST if repo is None else pathlib.Path(repo) / "bindings" / "development_groups.json"
    groups = json.loads(dev.read_text())["groups"][dir_name]
    configured = [n for names in groups.values() for n in names]
    duplicates = sorted(n for n, count in Counter(configured).items() if count != 1)
    d = manifest(repo)["dirs"][dir_name]
    possible = {n for names in d["groups"].values() for n in names} | set(d.get("optional", {}))
    if duplicates or set(configured) != possible:
        raise ValueError(f"development partition differs: duplicate={duplicates}, "
                         f"missing={sorted(possible - set(configured))}, "
                         f"unknown={sorted(set(configured) - possible)}")
    wanted = {n for names in members(dir_name, plat, byte_lm, repo).values() for n in names}
    suffix = "_host" if dir_name == "host" else ""
    return {f"_mojolearn_dev_{group}{suffix}": [n for n in names if n in wanted]
            for group, names in groups.items() if any(n in wanted for n in names)}


def plan(dir_name, plat, byte_lm, layout="release", repo=None):
    """[(stem, flags_class, [members])]: the files one build of `dir_name`
    writes. On macOS a group splits by flags class so each member keeps the
    exact compile flags its own build script passes."""
    m = manifest(repo)
    metal1 = set(m.get("darwin_metal1", []))
    suffix = m.get("darwin_metal1_suffix", "_m1")
    rows = []
    if layout not in ("release", "development"):
        raise ValueError(f"unknown merged layout: {layout}")
    groups = (development_members(dir_name, plat, byte_lm, repo) if layout == "development"
              else members(dir_name, plat, byte_lm, repo))
    for stem, names in groups.items():
        if dir_name == "host":
            rows.append((stem, "host", names))
            continue
        if plat == "darwin":
            base = [n for n in names if n not in metal1]
            one = [n for n in names if n in metal1]
            if base:
                rows.append((stem, "default", base))
            if one:
                rows.append((stem + suffix, "metal1", one))
        else:
            rows.append((stem, "default", names))
    return rows


def member_file(dir_name, member, repo=None, index=None):
    """The merged file (`<stem>.so`) that holds MEMBER in directory set DIR_NAME: from INDEX (a directory's
    `_mojolearn_merged.json`, what a build actually wrote) when given, else from the manifest. Tools that
    need one member's native file name it through this, never by a hard-coded group stem."""
    if index is not None:
        hits = [f for f, names in index.get("files", {}).items() if member in names]
    else:
        d = manifest(repo)["dirs"][dir_name]
        hits = [stem + ".so" for stem, names in d["groups"].items() if member in names]
        hits += [optional_rule(dir_name, d, name, rule)[0] + ".so"
                 for name, rule in d.get("optional", {}).items() if name == member]
    if len(hits) != 1:
        raise ValueError(f"{member}: in {len(hits)} merged files of {dir_name} ({hits}); exactly one expected")
    return hits[0]


def binding_names(repo=None):
    """Every binding source with a module body builder, sorted."""
    out = []
    for f in sorted((pathlib.Path(repo or REPO) / "bindings").glob("_mojolearn*.mojo")):
        if f"def build_{f.stem}() -> PythonObject:" in f.read_text(errors="replace"):
            out.append(f.stem)
    return out


ENTRY = '''\
# Written at build time by tools/merged_bindings.py entry; not committed.
# The per-binding entry for {name}: the CPython module init the per-binding
# build script compiles. The module body is build_{name}() in
# bindings/{name}.mojo; bindings/merged_build.sh exports the same init from one
# shared file per directory set (bindings/merged_groups.json).
from std.python import PythonObject
from {name} import build_{name}


@export
def PyInit_{name}() abi("C") -> PythonObject:
    return build_{name}()
'''


# THE WAY IN WITHOUT PYTHON (lane typed-core-L8, 2026-12-04; core/native_resolve.mojo,
# docs/plans/PYTHON_OUT_OF_CORE.md). A binding listed here also exports a plain C resolver,
# `mojolearn_resolve<binding>`, beside its PyInit: the family entry's NativeDescriptorCall for a
# family / tier / vendor, found with no CPython module init. Each row: the image's vendor word
# (0 CPU, 1 Metal, 2 CUDA, 3 HIP) and its families' resolver rows, (module, function), each a
# Python-free `def f(abi, family, mode, vendor, operations, image_vendor) -> Int` in a module the
# binding already imports (so every cache's source closure of the binding holds it). The rows are
# keyed with this script. One CPU image is wired today.
NATIVE_RESOLVERS = {
    "_mojolearn_runtime_metrics_host": (0, (("metrics.metrics_reg_entry", "metrics_reg_resolve"),
                                            ("metrics.metrics_cls_entry", "metrics_cls_resolve"),
                                            ("metrics.metrics_cluster_entry", "metrics_cluster_resolve"),
                                            ("metrics.metrics_rank_entry", "metrics_rank_resolve"),
                                            ("metrics.metrics_curve_entry", "metrics_curve_resolve"))),
}

RESOLVER = '''

@export
def mojolearn_resolve{name}(abi: Int, family: Int, mode: Int, vendor: Int, operations: Int) abi("C") -> Int:
    var word = 0
{rows}    return word
'''

RESOLVER_ROW = '''    word = {function}(abi, family, mode, vendor, operations, {vendor})
    if word != 0:
        return word
'''


def resolver_imports(name):
    """The import lines of NAME's resolver rows (empty when it has none)."""
    row = NATIVE_RESOLVERS.get(name)
    if row is None:
        return ""
    return "".join(f"from {module} import {function}\n" for module, function in row[1])


def resolver_text(name):
    """NAME's exported C resolver (empty when it has none)."""
    row = NATIVE_RESOLVERS.get(name)
    if row is None:
        return ""
    rows = "".join(RESOLVER_ROW.format(function=function, vendor=row[0]) for _, function in row[1])
    return RESOLVER.format(name=name, rows=rows)


def entry_text(name):
    text = ENTRY.format(name=name)
    if name not in NATIVE_RESOLVERS:
        return text
    head, sep, tail = text.partition("\n\n\n@export")
    return head + "\n" + resolver_imports(name).rstrip("\n") + sep + tail + resolver_text(name)


def cmd_entry(args):
    """Write the per-binding entry of one binding into the build directory
    (Andrew, 2026-12-03: no generated Mojo is committed). The text depends on
    the name only. Rewritten only when it differs, by an atomic rename, so the
    release packers' concurrent per-binding builds never read a partial file."""
    name = args.name
    if not (REPO / "bindings" / f"{name}.mojo").is_file():
        print(f"merged_bindings: no binding bindings/{name}.mojo", file=sys.stderr)
        return 2
    outdir = pathlib.Path(args.outdir) if args.outdir else ENTRY_DIR
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"entry_{name}.mojo"
    text = entry_text(name)
    if not path.is_file() or path.read_text() != text:
        fd, tmp = tempfile.mkstemp(dir=outdir, prefix=f".entry_{name}.", suffix=".tmp")
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    print(path)
    return 0


ROOT_HEAD = '''\
# GENERATED by tools/merged_bindings.py root for {stem}.so; do not edit.
# One CPython module init per member; each calls the module body its binding
# file defines (build_<name>), so every member keeps its module name and the
# code they share is compiled once. PyInit_{stem} names the members.
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
'''

ROOT_MEMBER = '''

@export
def PyInit_{name}() abi("C") -> PythonObject:
    return build_{name}()
'''

ROOT_TAIL = '''

def merged_members_binding() raises -> PythonObject:
    return PythonObject(String("{names}"))


@export
def PyInit_{stem}() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("{stem}")
        m.def_function[merged_members_binding]("merged_members")
        return m.finalize()
    except e:
        abort(String(e))
'''


def root_text(stem, names, repo=None):
    known = set(binding_names(repo))
    missing = [n for n in names if n not in known]
    if missing:
        raise SystemExit(f"merged_bindings: no module body builder for {', '.join(missing)}")
    if len(set(names)) != len(names) or stem in names:
        raise SystemExit("merged_bindings: duplicate member or member named like the merged file")
    s = [ROOT_HEAD.format(stem=stem)]
    s += [f"from {n} import build_{n}\n" for n in names]
    s += [resolver_imports(n) for n in names]
    s += [ROOT_MEMBER.format(name=n) + resolver_text(n) for n in names]
    s.append(ROOT_TAIL.format(stem=stem, names=",".join(names)))
    return "".join(s)


def cmd_root(args):
    names = [n for n in args.members.split(",") if n]
    out = pathlib.Path(args.out)
    text = root_text(args.stem, names)
    if not out.is_file() or out.read_text() != text:
        out.write_text(text)
    return 0


def index_path(outdir):
    return pathlib.Path(outdir) / manifest()["index_file"]


def read_index(outdir):
    p = index_path(outdir)
    if not p.is_file():
        return {"format": INDEX_FORMAT, "files": {}}
    return json.loads(p.read_text())


@contextlib.contextmanager
def index_lock(outdir):
    """An exclusive flock serializing every index update of `outdir`. The lock
    file lives in the temp directory, keyed by the directory's real path, so
    nothing but the index itself is ever written into a package directory
    (package-data would ship a lock file left there)."""
    real = os.path.realpath(outdir)
    key = hashlib.sha256(real.encode()).hexdigest()[:16]
    path = os.path.join(tempfile.gettempdir(), f"mojolearn-merged-index-{key}.lock")
    with open(path, "a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def cmd_index(args):
    with index_lock(args.outdir):
        return _index_locked(args)


def _index_locked(args):
    names = [n for n in args.members.split(",") if n]
    idx = read_index(args.outdir)
    files = idx.setdefault("files", {})
    fname = args.stem + ".so"
    # a member lives in exactly one merged file per directory
    for other, mem in list(files.items()):
        if other != fname:
            files[other] = [n for n in mem if n not in names]
            if not files[other]:
                del files[other]
    files[fname] = names
    idx["format"] = INDEX_FORMAT
    # A release rebuild can replace a previously activated development index.
    # Only the development controller writes a complete development receipt;
    # do not retain that old label/provenance after a direct merged rebuild.
    idx.pop("layout", None)
    idx.pop("provenance", None)
    p = index_path(args.outdir)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(idx, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, p)
    print(f"indexed {p}: {fname} holds {len(names)} member(s)")
    return 0


def cmd_owner(args):
    for fname, mem in read_index(args.outdir).get("files", {}).items():
        if args.name in mem:
            print(os.path.join(args.outdir, fname))
            return 0
    return 0


def cmd_check_index(args):
    want = {stem + ".so": sorted(mem) for stem, _cls, mem in plan(args.dir, args.platform, args.byte_lm, args.layout)}
    p = index_path(args.outdir)
    if not p.is_file():
        print(f"merged_bindings: {p} is absent; the merged build did not index {args.outdir}", file=sys.stderr)
        return 1
    got = {f: sorted(m) for f, m in read_index(args.outdir).get("files", {}).items()}
    bad = []
    for f in sorted(set(want) | set(got)):
        if f not in got:
            bad.append(f"{f}: planned, not in the index")
        elif f not in want:
            bad.append(f"{f}: in the index, not in the plan (stale)")
        elif got[f] != want[f]:
            bad.append(f"{f}: members differ (only indexed: {sorted(set(got[f]) - set(want[f])) or '-'}, "
                       f"only planned: {sorted(set(want[f]) - set(got[f])) or '-'})")
        elif not (pathlib.Path(args.outdir) / f).is_file():
            bad.append(f"{f}: indexed and planned, but the file is absent")
    for line in bad:
        print(f"merged_bindings: {p}: {line}", file=sys.stderr)
    return 1 if bad else 0


def cmd_members(args):
    names = []
    for _stem, _cls, mem in plan(args.dir, args.platform, args.byte_lm, args.layout):
        names += mem
    print(" ".join(names))
    return 0


def cmd_plan(args):
    for stem, cls, mem in plan(args.dir, args.platform, args.byte_lm, args.layout):
        print(stem, cls, ",".join(mem))
    return 0


def cmd_check(args):
    got = []
    for _stem, _cls, mem in plan(args.dir, args.platform, args.byte_lm, args.layout):
        got += mem
    want = args.expect.split()
    if sorted(got) != sorted(want):
        print(f"merged_bindings: bindings/merged_groups.json dir {args.dir} ({args.platform}, "
              f"byte LM {int(args.byte_lm)}) does not match the packer's list", file=sys.stderr)
        print(f"  only in the manifest: {' '.join(sorted(set(got) - set(want))) or '-'}", file=sys.stderr)
        print(f"  only in the packer:   {' '.join(sorted(set(want) - set(got))) or '-'}", file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--dir", required=True, choices=("fast", "identical", "host"))
        p.add_argument("--layout", choices=("release", "development"), default="release")
        p.add_argument("--platform", default=default_platform(), choices=("darwin", "linux"))
        p.add_argument("--byte-lm", type=lambda s: s == "1",
                       default=os.environ.get("MOJOLEARN_PACKAGE_BYTE_LM", "0") == "1")

    p = sub.add_parser("entry"); p.add_argument("--name", required=True); p.add_argument("--outdir")
    p.set_defaults(fn=cmd_entry)
    p = sub.add_parser("members"); common(p); p.set_defaults(fn=cmd_members)
    p = sub.add_parser("plan"); common(p); p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("check"); common(p); p.add_argument("--expect", required=True); p.set_defaults(fn=cmd_check)
    p = sub.add_parser("root")
    p.add_argument("--stem", required=True); p.add_argument("--members", required=True)
    p.add_argument("--out", required=True); p.set_defaults(fn=cmd_root)
    p = sub.add_parser("index")
    p.add_argument("--outdir", required=True); p.add_argument("--stem", required=True)
    p.add_argument("--members", required=True); p.set_defaults(fn=cmd_index)
    p = sub.add_parser("check-index"); common(p)
    p.add_argument("--outdir", required=True); p.set_defaults(fn=cmd_check_index)
    p = sub.add_parser("owner")
    p.add_argument("--outdir", required=True); p.add_argument("--name", required=True); p.set_defaults(fn=cmd_owner)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
