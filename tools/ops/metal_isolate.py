#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE DIAGNOSTIC METAL COMPILE, to find the kernel on which Apple's Metal tools fail (lane w945, 2026-12-26).

    python3 tools/ops/metal_isolate.py --unit decomposition --list
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR            # the unit's own root, whole
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR --parts tridiag,f3b
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR --without interpolate
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR --parts tridiag --sdk-minimum

A split unit is one compile of hundreds of kernels. When Apple's `metal` or `air-lld` crashes, the compiler names the
unit's first line and no kernel. This tool compiles the unit, or a chosen part of it, with the product's own command
(capi_split.py `stage`, `target_flags` and `compile_one`), and keeps what names the kernel:
  metal-commands.txt   every command Apple's `metal` driver ran, in order; after a crash the last one is the kernel's
  stage/               the staged sources and, beside them, the driver's intermediate files (the input text, the AIR).
                       The kept commands name them relative to this directory: run them again from here
  logs/diag.log        the compiler's log; result.json: the exit code, the Metal libraries and the macOS they are for,
                       and the crash reports (minidumps) the compile added

HOW THE FILES ARE KEPT. Mojo's documentation has no option for it (https://mojolang.org/docs/cli/build/ and
https://max.modular.com/gpu/debugging, read 2026-12-26: no option to keep intermediate files, none for Metal). Apple's
`metal` is a clang driver, and clang's driver reads CC_PRINT_OPTIONS, CC_PRINT_OPTIONS_FILE and CCC_OVERRIDE_OPTIONS;
Apple's binary holds those names and METAL_CCC_OVERRIDE_OPTIONS. They reach it through the environment. That it obeys
them is read from the names, not proved: an empty metal-commands.txt means it does not, and this tool then says so.

A PART is one of the functions the unit's root calls: `--list` prints them. A part's root is a small generated file,
written into this run's stage only, that calls the chosen functions, so everything they reach is compiled. A failure
that no part shows is in what `--list` does not name; `--call module:function` takes any function of the tree whose
parameters are all Int or String (`module:function[True]` with its compile-time parameters).

--sdk-minimum compiles the kernels for the installed SDK's newest macOS, as 0.9.1 was, and not for
macos_floor.METAL_MINIMUM_MACOS. It answers one question: is a failure new with that minimum.

NOTHING HERE IS A PRODUCT BUILD. The options live in this file so that capi_split.py and capi_build.sh, whose code is in
every library's key, are not edited. It writes under --out-dir only, keeps no key, stores nothing, runs none of the
library's audits, names its library diag_*.dylib, and refuses a directory that holds a build or belongs to the store,
and a hosted runner. One compile by nature; the machine's compile slot is held through tools/compile_slot.sh.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capi_split  # noqa: E402  (the stage, the flags and the compile command of a product unit)
import macos_floor  # noqa: E402

REPO = capi_split.REPO
SRC = capi_split.SRC
MARKER = "DIAGNOSTIC.txt"
MARKER_TEXT = "tools/ops/metal_isolate.py: diagnostic output; nothing here ships\n"
DIAG_ROOT = "capi/split/diag_unit.mojo"
#: where Mojo's crash handler leaves a minidump of any process of the compile that crashes, air-lld included
CRASH_DB = REPO / ".pixi" / "envs" / "default" / "share" / "max" / "crashdb"
_CALL = re.compile(r"^([a-z_][\w.]*):([A-Za-z_]\w*)((?:\[[\w, ]+\])?)$")


def signature(src, module, function):
    """[(name, type), ...] of FUNCTION in MODULE's file, and whether it returns a value; ValueError in words."""
    path = Path(src) / capi_split.dotted_file(module)
    if not path.is_file():
        raise ValueError("no file %s" % path)
    found = re.search(r"^def %s(?:\[[^\n]*?\])?\(([^)]*)\)([^:]*):" % re.escape(function), path.read_text(), re.M)
    if not found:
        raise ValueError("%s has no plain `def %s`" % (path, function))
    params = []
    for word in filter(None, (w.strip() for w in found[1].split(","))):
        name, _colon, kind = (part.strip() for part in word.partition(":"))
        if kind not in ("Int", "String") or not name.isidentifier():  # (`mut a: Int` is not a word to pass)
            raise ValueError("%s.%s: parameter `%s` is neither Int nor String" % (module, function, word))
        params.append((name, kind))
    return params, "->" in found[2]


def parts_of(m, unit, src=None):
    """{part name: "module:function"} of a unit: its function tables' routes, its members' routes, and the seam
    answers its root imports (a name taken twice keeps the later one's function name)."""
    src = Path(src or SRC)
    rows = [u for u in m["units"] if u["unit"] == unit]
    if not rows:
        raise ValueError("no unit %s (units: %s)" % (unit, " ".join(sorted(u["unit"] for u in m["units"]))))
    out = {}

    def put(name, module, function):
        out[function if name in out else name] = "%s:%s" % (module, function)

    for rel in rows[0]["function_rows"]:
        text = (src / rel).read_text()
        for fn in re.findall(r"^def (\w+_route)\(table: String\) raises -> FunctionRoute:", text, re.M):
            put(re.sub(r"^function_rows_", "", Path(rel).stem), rel[:-5].replace("/", "."), fn)
    for rel in rows[0]["member_rows"]:
        text = (src / rel).read_text()
        for fn in re.findall(r"^def (\w+)\([^)]*\)[^:\n]*-> MemberPlan:", text, re.M):
            put(re.sub(r"^member_route_rows_", "", Path(rel).stem), rel[:-5].replace("/", "."), fn)
    root = (src / rows[0]["root"]).read_text()
    for module, names in re.findall(r"^from ([\w.]+) import ([^(#\n]+)", root, re.M):
        for fn in (n.strip() for n in names.split(",")):
            # core.split_hooks_<unit> is written into the stage only, and calls no kernel
            if fn.endswith("_answer") and (src / capi_split.dotted_file(module)).is_file():
                put(fn[:-len("_answer")], module, fn)
    return out


def chosen(parts, only, without, calls):
    """The "module:function" list of a run, or None for the unit's own root unchanged."""
    if only and without:
        raise ValueError("--parts and --without: give one of them")
    unknown = sorted((set(only) | set(without)) - set(parts))
    if unknown:
        raise ValueError("no such part: %s (parts: %s)" % (" ".join(unknown), " ".join(parts)))
    if not (only or without or calls):
        return None
    names = [p for p in parts if p in only] if only else [p for p in parts if p not in without] if without else []
    return [parts[p] for p in names] + list(calls)


def root_text(src, calls):
    """The diagnostic unit's root: one export that calls every function of CALLS on words its caller would give."""
    imports, body, at = {}, [], 0
    for call in calls:
        m = _CALL.match(call)
        if not m:
            raise ValueError("--call takes module:function or module:function[compile-time values], got %r" % call)
        module, function, given = m.groups()
        params, returns = signature(src, module, function)
        imports.setdefault(module, set()).add(function)
        words = []
        for _name, kind in params:
            word = "w[unsafe_offset=%d]" % at
            words.append("String(%s)" % word if kind == "String" else word)
            at += 1
        body.append("        %s%s%s(%s)" % ("_ = " if returns else "", function, given, ", ".join(words)))
    if not body:
        raise ValueError("no function chosen")
    lines = ["# SPDX-License-Identifier: Apache-2.0", "# GENERATED by tools/ops/metal_isolate.py into its own stage.",
             "# Compiled to find a failing kernel; never loaded."]
    lines += ["from %s import %s" % (module, ", ".join(sorted(names))) for module, names in sorted(imports.items())]
    lines += ["", "", "@export", 'def mjdiag_unit(words: Int) abi("C") -> Int:', "    try:",
              "        var w = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=words)"]
    return "\n".join(lines + body + ["        return 0", "    except:", "        return 1", ""])


def refusal(out_dir, environ, platform, repo=None):
    """Why this run may not start, in words, or ""."""
    repo = Path(repo or REPO).resolve()
    out_dir = Path(out_dir).resolve()
    if platform != "darwin":
        return "Metal kernels compile on macOS only"
    if environ.get("GITHUB_ACTIONS") or environ.get("CI"):
        return "a hosted runner builds what ships; this is a diagnostic compile"
    if any(part.startswith("unit-store") for part in out_dir.parts):
        return "%s is in the unit store" % out_dir
    if out_dir == repo or repo in out_dir.parents:
        return "%s is inside the checkout: name a directory outside it" % out_dir
    if out_dir.is_dir() and any(out_dir.iterdir()) and not (out_dir / MARKER).is_file():
        return "%s is not empty and not a directory of this tool" % out_dir
    return ""


def compile_environment(environ, commands, sdk_minimum):
    """ENVIRON with what makes Apple's driver record its commands and keep its files, and with the kernels' macOS."""
    out = dict(environ)
    out["CC_PRINT_OPTIONS"] = "1"
    out["CC_PRINT_OPTIONS_FILE"] = str(commands)
    # `#`: do not report the edit; `+X`: append X to the driver's arguments (clang's CCC_OVERRIDE_OPTIONS)
    out["CCC_OVERRIDE_OPTIONS"] = out["METAL_CCC_OVERRIDE_OPTIONS"] = "# +-save-temps"
    if sdk_minimum:
        out.pop("MACOSX_DEPLOYMENT_TARGET", None)
    else:
        out["MACOSX_DEPLOYMENT_TARGET"] = macos_floor.METAL_MINIMUM_MACOS
    return out


def payload_macos(path):
    """(the number of Metal libraries in a built file, {the macOS each names: count})."""
    count, found = 0, {}
    for _offset, blob in macos_floor.metallibs(Path(path).read_bytes()):
        count += 1
        for version in {t.decode() for t in macos_floor._AIR_TARGET.findall(blob)} or {"none named"}:
            found[version] = found.get(version, 0) + 1
    return count, found


def crash_files(db):
    return {p for p in Path(db).glob("*/*.dmp")}


def run(args, src=None):
    m = capi_split.load_map()
    out_dir = Path(args.out_dir).resolve()
    calls = chosen(parts_of(m, args.unit, src), args.parts, args.without, args.call)
    text = root_text(src or SRC, calls) if calls is not None else ""
    if out_dir.is_dir():
        shutil.rmtree(out_dir)  # `refusal` passed: empty, or an earlier run of this tool
    tree, commands, log = out_dir / "stage", out_dir / "metal-commands.txt", out_dir / "logs" / "diag.log"
    log.parent.mkdir(parents=True)
    tree.mkdir()
    (out_dir / MARKER).write_text(MARKER_TEXT)
    subprocess.run(["bash", str(REPO / "tools" / "ops" / "write_build_sources.sh"), "metal_isolate"], check=True)
    root = dict(capi_split.stage(m, tree))[args.unit]
    if calls is not None:
        root = DIAG_ROOT
        (tree / root).write_text(text)
    flags = capi_split.target_flags("metal", args.mode)
    staged = set(tree.iterdir())
    before = crash_files(CRASH_DB)
    os.environ.update(compile_environment(os.environ, commands, args.sdk_minimum))
    if args.sdk_minimum:
        os.environ.pop("MACOSX_DEPLOYMENT_TARGET", None)
    library = out_dir / ("diag_%s_metal_%s.dylib" % (args.unit, args.mode))
    kernels_for = "the SDK's newest macOS" if args.sdk_minimum else "macOS " + macos_floor.METAL_MINIMUM_MACOS
    print("metal_isolate: %s: %s, kernels for %s -> %s" % (
        args.unit, "the unit's own root" if calls is None else "%d functions: %s" % (len(calls), " ".join(calls)),
        kernels_for, out_dir), flush=True)
    # (the slot is held by the process that started this one, `main`: compile_slot.sh would set the kernels' macOS)
    rc, seconds, peak, _used = capi_split.compile_one(tree, "diag", root, library, flags,
                                                      int(os.environ.get("MOJOLEARN_COMPILE_JOBS", "1")), log, False,
                                                      shutil.which("mojo") is None)
    ran = [line for line in commands.read_text(errors="replace").splitlines() if line.strip()] \
        if commands.is_file() else []
    payloads, macos = payload_macos(library) if rc == 0 else (0, {})
    result = dict(unit=args.unit, mode=args.mode, calls=calls, sdk_minimum=args.sdk_minimum, rc=rc, seconds=seconds,
                  peak_gib=peak, metal_commands=len(ran), metal_libraries=payloads, macos=macos,
                  kept_files=len(set(tree.iterdir()) - staged),
                  crash_reports=sorted(str(p) for p in crash_files(CRASH_DB) - before),
                  errors=[] if rc == 0 else capi_split.compile_error_lines(log))
    (out_dir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print("metal_isolate: rc=%d %ds peak=%.1f GiB; %d Metal libraries %s; %d Metal commands; %d files kept" % (
        rc, seconds, peak, payloads, json.dumps(macos, sort_keys=True), len(ran), result["kept_files"]))
    for line in result["errors"]:
        print("metal_isolate:   " + line)
    for path in result["crash_reports"]:
        print("metal_isolate: crash report " + path)
    if not ran:
        print("metal_isolate: Apple's `metal` recorded no command: it does not read CC_PRINT_OPTIONS_FILE here; find the "
              "kernel with --parts")
    elif rc:
        print("metal_isolate: the last command (the failing kernel's; run it again in %s): %s" % (tree, ran[-1][:1500]))
    return 0 if rc == 0 else 1


def _names(text):
    return [w for w in text.split(",") if w]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--unit", required=True)
    ap.add_argument("--mode", default="identical", choices=("identical", "fast"))
    ap.add_argument("--out-dir", default="", help="a directory of its own, outside the checkout; emptied first")
    ap.add_argument("--list", action="store_true", help="print the unit's parts and stop; compiles nothing")
    ap.add_argument("--parts", type=_names, default=[], help="comma list: compile only these parts")
    ap.add_argument("--without", type=_names, default=[], help="comma list: compile every part but these")
    ap.add_argument("--call", action="append", default=[], metavar="module:function", help="compile this one too")
    ap.add_argument("--sdk-minimum", action="store_true", help="kernels for the SDK's newest macOS (diagnosis only)")
    ap.add_argument("--slot-held", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        if args.list:
            for name, call in parts_of(capi_split.load_map(), args.unit).items():
                print("%-28s %s" % (name, call))
            return 0
        if not args.out_dir:
            ap.error("--out-dir names where the diagnostic compile writes")
        why = refusal(args.out_dir, os.environ, sys.platform)
        if why:
            raise ValueError(why)
        if not args.slot_held:
            return subprocess.run(["bash", str(REPO / "tools" / "compile_slot.sh"), sys.executable,
                                   str(Path(__file__).resolve())] + argv + ["--slot-held"]).returncode
        return run(args)
    except ValueError as problem:
        print("metal_isolate: REFUSING: %s" % problem)
        return 2


if __name__ == "__main__":
    sys.exit(main())
