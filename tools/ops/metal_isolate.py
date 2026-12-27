#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE DIAGNOSTIC METAL COMPILE, to find the kernel on which Apple's Metal tools fail (lane w945, 2026-12-26).

    python3 tools/ops/metal_isolate.py --unit decomposition --list
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR            # the unit's own root, whole
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR --parts tridiag,f3b
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR --without interpolate
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR --cells 0-69,72
    python3 tools/ops/metal_isolate.py --unit decomposition --out-dir DIR --parts tridiag --sdk-minimum

A split unit is one compile of hundreds of kernels. When Apple's `metal` or `air-lld` crashes, the compiler names the
unit's first line and no kernel. This tool compiles the unit, or a chosen part of it, with the product's own command
(capi_split.py `stage`, `target_flags` and `compile_one`), and keeps what names the kernel:
  metal-commands.txt   every command Apple's `metal` driver ran, in order; after a crash the last one is the kernel's
  kernels/             the AIR file of every kernel handed to Apple's tools
  replay.sh            after a failure: the last command again, on the kept AIR file, with no Mojo in it
  stage/               the staged sources
  logs/diag.log        the compiler's log; result.json: the exit code, the kernels linked, the Metal libraries left in
                       the built file and the macOS they are for, and the crash reports (minidumps) the compile added

EXIT CODES. 0: every kernel handed to Apple's tools linked. 1: the compile failed. 2: refused, nothing compiled. 3: the
compile passed but handed Apple's tools no kernel, so it proves nothing.

HOW THE FILES ARE KEPT. Mojo's documentation has no option for it (https://mojolang.org/docs/cli/build/ and
https://max.modular.com/gpu/debugging, read 2026-12-26: no option to keep intermediate files, none for Metal). The
commands: Apple's `metal` is a clang driver and writes them where CC_PRINT_OPTIONS_FILE says (seen 2026-12-26). The AIR
files: Mojo writes kernel-*.air into the temporary directory, hands it to `metal` and deletes it, so -save-temps, which
keeps the driver's own files, keeps nothing. This run gets a TMPDIR of its own, and a thread gives each such file a
second name (a hard link) in kernels/ while the kernel is linked; deleting the first name then leaves the file.

A PART is one of the functions the unit's root calls: `--list` prints them. A part's root is a small generated file,
written into this run's stage only, that calls the chosen functions, so everything they reach is compiled. It hands
each result to its caller, as the product's root does: a route that is dropped leaves its kernels compiled and linked
but out of the built file. A failure that no part shows is in what `--list` does not name; `--call module:function` takes
any function of the tree whose parameters are all Int, Bool, Float64 or String (`module:function[True]` with its
compile-time parameters).

--cells takes kernels of src/interpolate/run.mojo `ipk_kernel[CELL]` by their numbers (interpolate/words.mojo IC_*): that
file launches every one of them from one line, so no choice of functions separates them. It stands alone: beside a part
that reaches the same file, every kernel would be compiled whatever the numbers say, so the two together are refused.
The compiler reuses kernels that linked in an earlier run and hands Apple's tools the others only.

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
import threading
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
#: how a word of the caller's becomes an argument of each type a chosen function may take
_WORD = {"Int": "%s", "Bool": "%s != 0", "Float64": "Float64(%s)", "String": "String(%s)"}
#: how a result reaches the caller, by its type: (the statement, given the address word and the call; its import)
_RESULT = {"FunctionRoute": ("split_put_function_route(%s, %s)", ("core.split_unit_fn", "split_put_function_route")),
           "MemberPlan": ("split_put_plan(%s, %s)", ("core.split_unit", "split_put_plan")),
           "Int": ("%s = Int(%s)", None), "Bool": ("%s = Int(%s)", None)}


def signature(src, module, function):
    """[(name, type), ...] of FUNCTION in MODULE's file, and the type it returns ("" for none); ValueError in words."""
    path = Path(src) / capi_split.dotted_file(module)
    if not path.is_file():
        raise ValueError("no file %s" % path)
    found = re.search(r"^def %s(?:\[[^\n]*?\])?\(([^)]*)\)([^:]*):" % re.escape(function), path.read_text(), re.M)
    if not found:
        raise ValueError("%s has no plain `def %s`" % (path, function))
    params = []
    for word in filter(None, (w.strip() for w in found[1].split(","))):
        name, _colon, kind = (part.strip() for part in word.partition(":"))
        if kind not in _WORD or not name.isidentifier():  # (`mut a: Int` is not a word to pass)
            raise ValueError("%s.%s: parameter `%s` is not one of %s" % (module, function, word, ", ".join(_WORD)))
        params.append((name, kind))
    return params, found[2].partition("->")[2].strip()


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


def cells_of(text, src=None):
    """The kernel numbers of --cells ("0-69,72"), ascending; each must be one that interpolate/words.mojo names."""
    if not text:
        return []
    words = (Path(src or SRC) / "interpolate" / "words.mojo").read_text()
    known = {int(n) for n in re.findall(r"^comptime IC_\w+ *= *(\d+)", words, re.M)}
    known |= {int(n) + k for n in re.findall(r"^comptime IC_\w+ *= *(\d+) *# \+ the kernel's class \(3\)", words, re.M)
              for k in range(3)}
    out = set()
    for word in filter(None, text.split(",")):
        found = re.fullmatch(r"(\d+)(?:-(\d+))?", word)
        if not found or int(found[2] or found[1]) < int(found[1]):
            raise ValueError("--cells takes numbers and ranges (0-69,72), got %r" % word)
        out |= set(range(int(found[1]), int(found[2] or found[1]) + 1))
    if out - known:
        raise ValueError("no such cell in interpolate/words.mojo: %s" % " ".join(map(str, sorted(out - known))))
    return sorted(out)


def root_text(src, calls, cells=()):
    """The diagnostic unit's root: one export that calls every function of CALLS on words its caller would give, hands on
    what each returns, and launches the interpolation kernels CELLS."""
    imports, body, at = {}, [], 0

    def word():
        nonlocal at
        at += 1
        return "w[unsafe_offset=%d]" % (at - 1)

    for call in calls:
        m = _CALL.match(call)
        if not m:
            raise ValueError("--call takes module:function or module:function[compile-time values], got %r" % call)
        module, function, given = m.groups()
        params, returns = signature(src, module, function)
        imports.setdefault(module, set()).add(function)
        made = "%s%s(%s)" % (function, given, ", ".join(_WORD[kind] % word() for _name, kind in params))
        if returns in _RESULT:
            form, needs = _RESULT[returns]
            made = form % (word(), made)
            if needs:
                imports.setdefault(needs[0], set()).add(needs[1])
        elif returns:
            made = "_ = " + made
        body.append("        " + made)
    if cells:
        imports.setdefault("interpolate.run", set()).add("InterpRun")
        imports.setdefault("interpolate.words", set()).add("InterpArgs")
        body.append("        var launches = InterpRun[True](1)")
        body += ["        launches.run[%d](w[unsafe_offset=0], 1, InterpArgs(w[unsafe_offset=0]))" % c for c in cells]
        body.append("        launches.finish()")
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


def compile_environment(environ, commands, temporary, sdk_minimum):
    """ENVIRON with what makes Apple's driver record its commands, a temporary directory of the run's own, and the
    kernels' macOS."""
    out = dict(environ)
    out["CC_PRINT_OPTIONS"] = "1"
    out["CC_PRINT_OPTIONS_FILE"] = str(commands)
    out["TMPDIR"] = str(temporary)
    if sdk_minimum:
        out.pop("MACOSX_DEPLOYMENT_TARGET", None)
    else:
        out["MACOSX_DEPLOYMENT_TARGET"] = macos_floor.METAL_MINIMUM_MACOS
    return out


def keep_kernels(temporary, kept):
    """Give every kernel's AIR file now in TEMPORARY a second name in KEPT (module note, HOW THE FILES ARE KEPT). A file
    that is replaced under its name is linked again; one deleted meanwhile is passed over."""
    for path in Path(temporary).glob("kernel-*.air"):
        there = Path(kept) / path.name
        try:
            if there.exists():
                if there.samefile(path):
                    continue
                there.unlink()
            os.link(path, there)
        except OSError:
            continue


class KernelKeeper(threading.Thread):
    """`keep_kernels` until `stop`. A link of one kernel takes tenths of a second; the directory is read every 5 ms."""

    def __init__(self, temporary, kept):
        super().__init__(daemon=True)
        self.where, self.ended = (temporary, kept), threading.Event()

    def run(self):
        while not self.ended.wait(0.005):
            keep_kernels(*self.where)

    def stop(self):
        self.ended.set()
        self.join()


def linked_commands(text):
    """The commands of a CC_PRINT_OPTIONS_FILE that link a kernel: the driver writes a heading line above each."""
    return [line.strip() for line in text.splitlines() if re.match(r'\s*"?\S*/air-lld"?\s', line)]


def replay_text(command, kept, out_dir):
    """replay.sh for COMMAND on its kept AIR file, or "" when the file was not kept."""
    names = re.findall(r'"([^"]*/(kernel-[^"/]*\.air))"', command)
    if not names or not (Path(kept) / names[0][1]).is_file():
        return ""
    command = command.replace(names[0][0], str(Path(kept) / names[0][1]))
    command = re.sub(r'("-o" )"[^"]*"', lambda m: '%s"%s"' % (m[1], Path(out_dir) / "replay.metallib"), command)
    return "#!/bin/bash\n# written by tools/ops/metal_isolate.py: the failing kernel's link alone\n%s\n" % command


def kernel_names(path):
    """The kernels an AIR file names: the function's name with the hash of its compile-time parameters."""
    # (the names stand one after another with nothing between; each ends in its hash, 16 hexadecimal digits)
    found = re.findall(rb"[A-Za-z_][A-Za-z0-9_]*?_[0-9a-f]{16}", Path(path).read_bytes())
    return sorted({n.decode() for n in found if b"_kernel" in n})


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
    cells = cells_of(args.cells, src)
    if cells and calls is not None:
        raise ValueError("--cells compiles those kernels and nothing else: not with --parts, --without or --call")
    own_root = calls is None and not cells
    text = "" if own_root else root_text(src or SRC, calls or [], cells)
    if out_dir.is_dir():
        shutil.rmtree(out_dir)  # `refusal` passed: empty, or an earlier run of this tool
    tree, commands, log = out_dir / "stage", out_dir / "metal-commands.txt", out_dir / "logs" / "diag.log"
    temporary, kept = out_dir / "tmp", out_dir / "kernels"
    for directory in (log.parent, tree, temporary, kept):
        directory.mkdir(parents=True)
    (out_dir / MARKER).write_text(MARKER_TEXT)
    subprocess.run(["bash", str(REPO / "tools" / "ops" / "write_build_sources.sh"), "metal_isolate"], check=True)
    root = dict(capi_split.stage(m, tree))[args.unit]
    if not own_root:
        root = DIAG_ROOT
        (tree / root).write_text(text)
    flags = capi_split.target_flags("metal", args.mode)
    before = crash_files(CRASH_DB)
    os.environ.update(compile_environment(os.environ, commands, temporary, args.sdk_minimum))
    if args.sdk_minimum:
        os.environ.pop("MACOSX_DEPLOYMENT_TARGET", None)
    library = out_dir / ("diag_%s_metal_%s.dylib" % (args.unit, args.mode))
    what = "the unit's own root" if own_root else " ".join(
        (["%d functions:" % len(calls)] + calls if calls else []) + (["cells %s" % args.cells] if cells else []))
    print("metal_isolate: %s: %s, kernels for %s -> %s" % (
        args.unit, what, "the SDK's newest macOS" if args.sdk_minimum else "macOS " + macos_floor.METAL_MINIMUM_MACOS,
        out_dir), flush=True)
    keeper = KernelKeeper(temporary, kept)
    keeper.start()
    try:
        # (the slot is held by the process that started this one, `main`: compile_slot.sh would set the kernels' macOS)
        rc, seconds, peak, _used = capi_split.compile_one(tree, "diag", root, library, flags,
                                                          int(os.environ.get("MOJOLEARN_COMPILE_JOBS", "1")), log, False,
                                                          shutil.which("mojo") is None)
    finally:
        keeper.stop()
    linked = linked_commands(commands.read_text(errors="replace")) if commands.is_file() else []
    payloads, macos = payload_macos(library) if rc == 0 else (0, {})
    replay = replay_text(linked[-1], kept, out_dir) if rc and linked else ""
    failing = []
    if replay:
        (out_dir / "replay.sh").write_text(replay)
        failing = kernel_names(Path(kept) / re.search(r"/(kernel-[^\"/]*\.air)\"", linked[-1])[1])
    result = dict(unit=args.unit, mode=args.mode, calls=calls, cells=cells, sdk_minimum=args.sdk_minimum, rc=rc,
                  seconds=seconds, peak_gib=peak, kernels_linked=len(linked), metal_libraries=payloads, macos=macos,
                  kept_files=len(list(kept.iterdir())), failing_kernel=failing,
                  crash_reports=sorted(str(p) for p in crash_files(CRASH_DB) - before),
                  errors=[] if rc == 0 else capi_split.compile_error_lines(log))
    (out_dir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print("metal_isolate: rc=%d %ds peak=%.1f GiB; %d kernels handed to air-lld, %d AIR files kept; %d Metal libraries in "
          "the built file %s" % (rc, seconds, peak, len(linked), result["kept_files"], payloads,
                                 json.dumps(macos, sort_keys=True)))
    for line in result["errors"]:
        print("metal_isolate:   " + line)
    for path in result["crash_reports"]:
        print("metal_isolate: crash report " + path)
    if rc:
        if not linked:
            print("metal_isolate: no kernel reached air-lld: the failure is before Apple's linker")
        elif replay:
            print("metal_isolate: the failing kernel: %s; again without Mojo: bash %s" % (
                " ".join(failing) or "(no name in its AIR)", out_dir / "replay.sh"))
        else:
            print("metal_isolate: the failing kernel's AIR file was not kept; its command: %s" % linked[-1][:1500])
        return 1
    if not linked and not payloads:
        print("metal_isolate: NO KERNEL COMPILED: this run proves nothing")
        return 3
    return 0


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
    ap.add_argument("--cells", default="", help="numbers and ranges (0-69,72): these kernels of interpolate/run.mojo")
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
