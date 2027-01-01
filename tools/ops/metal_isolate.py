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
    python3 tools/ops/metal_isolate.py --unit prep --out-dir DIR --prep-op "SK_DIST + ST_MORE + CONT_SKEWNORM"
    python3 tools/ops/metal_isolate.py --unit prep --out-dir DIR --prep-unit-fn "x_prep.stats_rows:_ppf_value[AllLaws, ST_MORE + CONT_SKEWNORM]"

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

--prep-op takes ONE stage kernel of the prep programs by its op word, a compile-time expression (lane w952): the generic launch
of x_prep/launch.mojo `_launch_kind[word]`, so the kernel is the product's (`laws_kernel[word]`, `prep_kernel[word]`, ..) on the
product's grid. (Since lane w956 the stage kernels are compiled by the units launchbase .. launchcensoredlast, by range of op
words, core/device_launch_ranges.mojo: `--unit launchrows --out-dir DIR` builds one of them whole; --prep-op and
--prep-unit-fn still take --unit prep, whose stage holds the same files; x_prep/launch.mojo itself, which no unit of a split
library imports, is copied into it as below. A continuous law's one-sample row is six kernels,
which `_launch_kind` does not launch: take one with --prep-unit-fn "x_prep.stats_rows:sk_dist_form_unit[AllLaws, law, formula]",
AllLaws the table of core/law_all.mojo that the law is read through.) A unit kernel that chooses among formulas by a run-time word is taken apart with --prep-unit-fn
module:function[values]: a kernel written into the stage that calls that one unit function (t, f, q) and nothing else. The names
of an expression are imported from the first of NAME_MODULES that defines them (--names-from adds a module). Both stand alone,
as --cells does, and take --unit prep.

A DIAGNOSTIC-ONLY SOURCE FILE AND A CANDIDATE AS A PATCH (lane w953). The stage holds what the units import and nothing else, so
a module named by --prep-unit-fn or --call that no unit imports (a file of bisect functions, which nothing ships) is copied into
this run's stage beside them (`stage_named`); what it imports must be staged already. --stage-patch FILE applies a unified patch
(-p1, paths as under src/) to this run's STAGE after staging and to nothing else (`patch_stage`): a candidate repair is compiled
on the product's own kernel while the checkout keeps the product code unchanged. A patch that does not apply is refused.

THE INLINED SIZE (lane w953, 2026-12-27). The Mojo compiler's Metal path marks EVERY function of a kernel's AIR `alwaysinline`
(`@no_inline` ones too: read from the kept files), so Apple's linker must copy every function into every site that calls
it, and what it has to hold is the kernel's size once every call is inlined: 76,000 instructions link in seconds, 2.3
million take 24 s and 1.8 GiB, 29 million do not end. Every run prints that size for each kernel file it kept (`inlined=`,
with the instructions as written, the functions and the call sites; result.json `kernel_sizes` with the five functions that
weigh most) and marks one over INLINED_BUDGET, one million. It is read with llvm-dis ($MOJOLEARN_LLVM_DIS, else Homebrew's);
without that tool the line says "size unknown" and nothing else changes. NO --size-only: the compiler hands each kernel to
Apple's tools itself, right after it writes the AIR file, and has no option that stops it there (HOW THE FILES ARE KEPT);
the size is read from the kept file, so a run the watcher ended still reports the size of the kernel it was ended on.

A COMPILE THE MEMORY WATCHER ENDED (tools/ops/compile_memory_guard.sh, started by tools/compile_slot.sh: Apple's linker can
grow without bound on one kernel and took the laptop down twice on 2026-12-26). The watcher ends every process of the
compile, this tool's run among them, so the process that started the run (it stands outside the slot) writes the result:
result.json with "grew": true and the watcher's record, the kernel file that was in the linker's hands (kept in kernels/ as
every one is), failing-functions.txt (the functions in it that no linked kernel of the run holds: they name its op), and
replay.sh. The result line says grew=1 beside seg, the number of crash reports. replay.sh starts its command through
tools/compile_slot.sh, so a replay is watched too: never run a kept command any other way.

--sdk-minimum compiles the kernels for the installed SDK's newest macOS, as 0.9.1 was, and not for
macos_floor.METAL_MINIMUM_MACOS. It answers one question: is a failure new with that minimum.

NOTHING HERE IS A PRODUCT BUILD. The options live in this file so that capi_split.py and capi_build.sh, whose code is in
every library's key, are not edited. It writes under --out-dir only, keeps no key, stores nothing, runs none of the
library's audits, names its library diag_*.dylib, and refuses a directory that holds a build or belongs to the store,
and a hosted runner. One compile by nature. EVERY `mojo build` IT STARTS IS INSIDE tools/compile_slot.sh AND ITS WATCHER: `main`
starts this file again through that script, and the second process, which compiles, refuses to run unless that script is
above it (`--slot-held` typed by hand is refused) and refuses MOJOLEARN_COMPILE_GUARD=0.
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
#: where tools/compile_slot.sh has tools/ops/compile_memory_guard.sh record a compile it ended
GUARD_DIR = Path.home() / "mojolearn-evidence" / "compile-guard"
#: the modules a --prep-op / --prep-unit-fn expression's names are looked up in, in this order
NAME_MODULES = ("x_prep.stats_tests", "x_prep.stats_ktests", "x_prep.stats_shared", "x_prep.stage_split", "core.special_tails_eval",
                "core.tails_ops", "core.law_codes", "core.law_kinds", "core.law_all", "core.contin_d64", "core.discrete_d64", "x_prep.units", "core.prep_stage_words")
_UNIT_FN = re.compile(r"^([a-z_][\w.]*):([A-Za-z_]\w*)((?:\[[\w\s+\-*(),]+\])?)$")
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
    known |= {int(n) + k for n in re.findall(r"^comptime IC_\w+ *= *(\d+) *# \+ the (?:kernel's )?class \(3\)", words, re.M)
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


def expression_imports(src, expression, modules=NAME_MODULES):
    """{module: {name}} of the names in a compile-time EXPRESSION (names, numbers, + - * and brackets; commas between the
    values of a function's compile-time parameters), each from the first of MODULES whose file defines it at module scope.
    ValueError in words for another text and for a name none of them defines."""
    if not expression.strip() or not re.fullmatch(r"[\w\s+\-*(),]+", expression):
        raise ValueError("%r is no expression of names, numbers, + - * and brackets" % expression)
    out = {}
    for name in dict.fromkeys(re.findall(r"(?<![\w.])[A-Za-z_]\w*", expression)):
        if name in ("True", "False"):
            continue
        for module in modules:
            path = Path(src) / capi_split.dotted_file(module)
            if path.is_file() and re.search(r"^(?:comptime|def|struct) %s\b" % re.escape(name), path.read_text(), re.M):
                out.setdefault(module, set()).add(name)
                break
        else:
            raise ValueError("`%s` is defined in none of %s (--names-from adds a module)" % (name, ", ".join(modules)))
    return out


def root_text(src, calls, cells=(), ops=(), unit_fns=(), modules=NAME_MODULES):
    """The diagnostic unit's root: one export that calls every function of CALLS on words its caller would give, hands on
    what each returns, launches the interpolation kernels CELLS, the prep stage kernels of the op words OPS, and one kernel
    written here for each of UNIT_FNS ("module:function[values]", a prep unit function (t, f, q))."""
    imports, body, kernels, at = {}, [], [], 0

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
    if ops or unit_fns:
        imports.setdefault("x_prep.common", set()).update(("FP", "IP"))
        imports.setdefault("x_prep.store_slot", set()).add("x_prep_ctx")
        body += ["        var ctx = x_prep_ctx()", "        var f = FP(unsafe_from_address=w[unsafe_offset=0])",
                 "        var q = IP(unsafe_from_address=w[unsafe_offset=0])"]
    for op in ops:
        for module, names in expression_imports(src, op, modules).items():
            imports.setdefault(module, set()).update(names)
        imports.setdefault("x_prep.launch", set()).add("_launch_kind")  # (lane w956: out of x_prep/device.mojo)
        body.append("        _launch_kind[%s](ctx, f, q, 1)" % op.strip())
    for number, unit_fn in enumerate(unit_fns):
        m = _UNIT_FN.match(unit_fn)
        if not m:
            raise ValueError("--prep-unit-fn takes module:function or module:function[compile-time values], got %r" % unit_fn)
        module, function, given = m.groups()
        path = Path(src) / capi_split.dotted_file(module)
        if not path.is_file():
            raise ValueError("no file %s" % path)
        if not re.search(r"^def %s(?:\[[^\n]*?\])?\(" % re.escape(function), path.read_text(), re.M):
            raise ValueError("%s has no plain `def %s`" % (path, function))
        imports.setdefault(module, set()).add(function)
        if given:
            for other, names in expression_imports(src, given[1:-1], modules).items():
                imports.setdefault(other, set()).update(names)
        imports.setdefault("max.gpu", set()).update(("block_dim", "block_idx", "thread_idx"))
        kernels += ["", "", "def diag_kernel_%d(f: FP, q: IP, total: Int32):" % number,
                    "    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)", "    if t < Int(total):",
                    "        %s%s(t, f, q)" % (function, given)]
        body.append("        ctx.enqueue_function[diag_kernel_%d](f, q, Int32(1), grid_dim=1, block_dim=128)" % number)
    if not body:
        raise ValueError("no function chosen")
    lines = ["# SPDX-License-Identifier: Apache-2.0", "# GENERATED by tools/ops/metal_isolate.py into its own stage.",
             "# Compiled to find a failing kernel; never loaded."]
    lines += ["from %s import %s" % (module, ", ".join(sorted(names))) for module, names in sorted(imports.items())]
    lines += kernels
    lines += ["", "", "@export", 'def mjdiag_unit(words: Int) abi("C") -> Int:', "    try:",
              "        var w = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=words)"]
    return "\n".join(lines + body + ["        return 0", "    except:", "        return 1", ""])


def stage_named(src, tree, named):
    """Copy into the stage TREE the file of each module of NAMED ("module:function[values]") that staging did not bring: a
    diagnostic-only file no unit imports (module note). Returns the relative paths copied. A module with no file under SRC is
    passed over (the root's own check names it); a file the stage already holds is left as staged."""
    copied = []
    for item in named:
        rel = capi_split.dotted_file(item.partition(":")[0])
        source, staged = Path(src) / rel, Path(tree) / rel
        if source.is_file() and not staged.is_file() and rel not in copied:
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, staged)
            copied.append(rel)
    return copied


def patch_stage(tree, patches):
    """Apply each of PATCHES (unified, -p1, paths as under src/) to the stage TREE, in order; ValueError in words for a file that
    is not there and for a patch that does not apply whole. The stage is this run's own copy: the checkout is never patched."""
    for patch in patches:
        path = Path(patch).resolve()
        if not path.is_file():
            raise ValueError("--stage-patch: no file %s" % path)
        # git apply, not patch(1): the candidates are hunks without context lines, which BSD patch refuses
        done = subprocess.run(["git", "apply", "--unidiff-zero", "-p1", str(path)], cwd=str(tree), capture_output=True,
                              text=True)
        if done.returncode:
            said = ((done.stdout or "") + (done.stderr or "")).strip()
            raise ValueError("--stage-patch %s does not apply to the stage: %s" % (path, said[:600]))


def refusal(out_dir, environ, platform, repo=None):
    """Why this run may not start, in words, or ""."""
    repo = Path(repo or REPO).resolve()
    out_dir = Path(out_dir).resolve()
    if platform != "darwin":
        return "Metal kernels compile on macOS only"
    if environ.get("GITHUB_ACTIONS") or environ.get("CI"):
        return "a hosted runner builds what ships; this is a diagnostic compile"
    if environ.get("MOJOLEARN_COMPILE_GUARD") == "0":
        return "the memory watcher is off (MOJOLEARN_COMPILE_GUARD=0): a Metal compile never runs without it"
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


REPLAY_HEAD = ("#!/bin/bash\n# written by tools/ops/metal_isolate.py: the failing kernel's link alone, with no Mojo in it.\n"
               "# It is started through tools/compile_slot.sh, whose watcher ends it before the machine runs out of\n"
               "# memory: never run the command below any other way.\n")


def replay_text(command, kept, out_dir):
    """replay.sh for COMMAND (as Apple's driver logs it: every word quoted) on its kept AIR file, or "" when the file was
    not kept. The command is started through tools/compile_slot.sh."""
    names = re.findall(r'"([^"]*/(kernel-[^"/]*\.air))"', command)
    if not names or not (Path(kept) / names[0][1]).is_file():
        return ""
    command = command.replace(names[0][0], str(Path(kept) / names[0][1]))
    command = re.sub(r'("-o" )"[^"]*"', lambda m: '%s"%s"' % (m[1], Path(out_dir) / "replay.metallib"), command)
    return '%sbash "%s" %s\n' % (REPLAY_HEAD, REPO / "tools" / "compile_slot.sh", command)


def replay_of_process(command, kernel, out_dir):
    """replay.sh for a linker's COMMAND as `ps` prints it (words apart by spaces, none quoted) on the kept file KERNEL, or ""
    when it is no air-lld command that names a kernel. An empty word of the command is lost in `ps`: what is replayed is
    what `ps` shows."""
    words = command.split()
    if not words or not words[0].endswith("/air-lld") or not any(re.search(r"kernel-[^/]*\.air$", w) for w in words):
        return ""
    out = []
    for at, word in enumerate(words):
        if at and words[at - 1] == "-o":
            word = str(Path(out_dir) / "replay.metallib")
        elif re.search(r"kernel-[^/]*\.air$", word):
            word = str(kernel)
        out.append('"%s"' % word)
    return '%sbash "%s" %s\n' % (REPLAY_HEAD, REPO / "tools" / "compile_slot.sh", " ".join(out))


def kernel_names(path):
    """The kernels an AIR file names: the function's name with the hash of its compile-time parameters."""
    # (the names stand one after another with nothing between; each ends in its hash, 16 hexadecimal digits)
    found = re.findall(rb"[A-Za-z_][A-Za-z0-9_]*?_[0-9a-f]{16}", Path(path).read_bytes())
    return sorted({n.decode() for n in found if b"_kernel" in n})


def function_stems(path):
    """The functions an AIR file names, each without the hash of its compile-time parameters (so one function reads the
    same in two kernels)."""
    found = re.findall(rb"[A-Za-z_][A-Za-z0-9_]*?_[0-9a-f]{16}", Path(path).read_bytes())
    return {n.decode()[:-17] for n in found}


def functions_only_in(kernel, others):
    """The functions of the AIR file KERNEL that none of OTHERS holds, sorted: what a failing kernel has that the linked
    ones of the same run do not."""
    seen = set()
    for other in others:
        seen |= function_stems(other)
    return sorted(function_stems(kernel) - seen)


#: THE BUDGET of one kernel: instructions once every call is inlined (module note, THE INLINED SIZE)
INLINED_BUDGET = 1000000
#: llvm-dis, which reads a kernel's AIR (LLVM bitcode); $MOJOLEARN_LLVM_DIS names another
LLVM_DIS = "/opt/homebrew/opt/llvm/bin/llvm-dis"
_DEFINED = re.compile(r'define .*?@"?([^"(]+)"?\(')
_CALLED = re.compile(r'\bcall .*?@"?([^"(]+)"?\(')


def inlined_size_of_text(text):
    """The size of a kernel's module (LLVM assembly TEXT) once every call is inlined: {functions, call_sites, written (the
    instructions as written), inlined (each root's own instructions plus, per call site, the inlined size of the function
    called; one for a function the module does not define), top (the five functions that weigh most: [own instructions x
    copies, copies, name])}. A call of an `llvm.` or `air.` intrinsic is one instruction and no call site. A function that
    reaches itself (a kernel has none) counts one at the call that closes the cycle."""
    funcs, current = {}, None
    for line in text.splitlines():
        found = _DEFINED.match(line)
        if found:
            current = found[1]
            funcs[current] = [0, []]
            continue
        if current is None:
            continue
        if line == "}":
            current = None
            continue
        word = line.strip()
        if not word or word.endswith(":") or word.startswith(";"):
            continue
        funcs[current][0] += 1
        call = _CALLED.search(word)
        if call and not call[1].startswith(("llvm.", "air.")):
            funcs[current][1].append(call[1])
    size, order, state = {}, [], {}
    for start in funcs:  # callees before callers, without recursion (a call tree is thousands deep in sites, not in levels)
        if start in state:
            continue
        stack = [(start, iter(funcs[start][1]))]
        state[start] = 1
        while stack:
            name, rest = stack[-1]
            for callee in rest:
                if callee in funcs and callee not in state:
                    state[callee] = 1
                    stack.append((callee, iter(funcs[callee][1])))
                    break
            else:
                stack.pop()
                state[name] = 2
                order.append(name)
                size[name] = funcs[name][0] + sum(size.get(c, 1) for c in funcs[name][1])
    called = {c for own, calls in funcs.values() for c in calls}
    roots = [f for f in funcs if f not in called]
    copies = {f: (1 if f in roots else 0) for f in funcs}
    for name in reversed(order):
        for callee in funcs[name][1]:
            if callee in copies:
                copies[callee] += copies[name]
    top = sorted(([funcs[f][0] * copies[f], copies[f], f] for f in funcs), reverse=True)[:5]
    return dict(functions=len(funcs), call_sites=sum(len(calls) for own, calls in funcs.values()),
                written=sum(own for own, calls in funcs.values()), inlined=sum(size[r] for r in roots), top=top)


def inlined_size(path, environ=None):
    """`inlined_size_of_text` of the AIR file PATH, or None where llvm-dis is absent or does not read the file ("size
    unknown": nothing is linked or changed either way)."""
    tool = (os.environ if environ is None else environ).get("MOJOLEARN_LLVM_DIS") or LLVM_DIS
    if not Path(tool).is_file():
        return None
    try:
        done = subprocess.run([tool, "-o", "-", str(path)], capture_output=True, text=True)
    except OSError:
        return None
    if getattr(done, "returncode", 1) or not done.stdout:
        return None
    return inlined_size_of_text(done.stdout)


def kernel_sizes(kept):
    """{kernel file name: its `inlined_size` or None} of every AIR file in KEPT, and the lines that say it."""
    sizes, lines = {}, []
    for path in sorted(Path(kept).glob("kernel-*.air")):
        got = sizes[path.name] = inlined_size(path)
        names = " ".join(kernel_names(path)) or path.name
        if got is None:
            lines.append("metal_isolate: size unknown (no llvm-dis: $MOJOLEARN_LLVM_DIS or %s): %s" % (LLVM_DIS, names))
            continue
        lines.append("metal_isolate: inlined=%d written=%d functions=%d call_sites=%d%s: %s (%s)" % (
            got["inlined"], got["written"], got["functions"], got["call_sites"],
            " OVER THE BUDGET of %d" % INLINED_BUDGET if got["inlined"] > INLINED_BUDGET else "", names, path.name))
    return sizes, lines


def guard_records(directory):
    return {p for p in Path(directory).glob("guard-*.txt")}


def file_stamp(path):
    """What tells one writing of a file from the next, or None for no file."""
    try:
        found = Path(path).stat()
    except OSError:
        return None
    return found.st_ino, found.st_mtime_ns, found.st_size


def slot_above(pid, command_of=None, limit=16):
    """Whether tools/compile_slot.sh is among the processes above PID (so its watcher sees this one)."""
    def asked(p):
        got = subprocess.run(["/bin/ps", "-o", "ppid=,command=", "-p", str(p)], capture_output=True, text=True).stdout
        parent, _space, command = got.strip().partition(" ")
        return (int(parent) if parent.isdigit() else 0), command

    command_of = command_of or asked
    for _level in range(limit):
        pid, command = command_of(pid)
        if "compile_slot.sh" in command:
            return True
        if pid <= 1:
            return False
    return False


def ended_by_watcher(out_dir, record, rc, what, crash_reports=()):
    """What a run that the memory watcher ended leaves in OUT_DIR, written by the process that started it (module note): the
    result with "grew", the functions only the kernel in the linker's hands holds, replay.sh. Prints the result line.
    Returns 1."""
    out_dir = Path(out_dir).resolve()  # (replay.sh is started from anywhere)
    kept, temporary, commands = out_dir / "kernels", out_dir / "tmp", out_dir / "metal-commands.txt"
    text = Path(record).read_text(errors="replace")
    why = (text.splitlines() or [""])[0].replace("compile_memory_guard: ENDED the compile: ", "")
    largest = next((line.partition(":")[2].strip() for line in text.splitlines() if line.startswith("largest process:")), "")
    process = largest.partition(" ")[2] if largest.partition(" ")[0].isdigit() else largest  # (after the resident size)
    named = re.search(r"(kernel-[^\s\"/]*\.air)", process)
    linked = linked_commands(commands.read_text(errors="replace")) if commands.is_file() else []
    # the kernel in the linker's hands: the one the largest process names; else what Mojo had not deleted yet, the one the
    # driver's last command names at the end (the driver writes a command before it runs it)
    names = [named[1]] if named else sorted((p.name for p in temporary.glob("kernel-*.air")),
                                            key=lambda n: (bool(linked) and n in linked[-1], n))
    held = [n for n in names if (kept / n).is_file()]
    failing, only, replay = [], [], ""
    if held:
        kernel = kept / held[-1]
        failing = kernel_names(kernel)
        only = functions_only_in(kernel, [p for p in kept.glob("kernel-*.air") if p.name not in held])
        (out_dir / "failing-functions.txt").write_text("".join(n + "\n" for n in only))
        replay = replay_of_process(process, kernel, out_dir)
        if not replay:  # (the watcher ended it for the whole compile's size or the machine's level: no linker's line)
            last = [c for c in linked if held[-1] in c]
            replay = replay_text(last[-1], kept, out_dir) if last else ""
        if replay:
            (out_dir / "replay.sh").write_text(replay)
    result = dict(what=what, rc=rc, grew=True, watcher_record=str(record), watcher_reason=why, kernel_files=held,
                  failing_kernel=failing, functions_only_in_it=only, kernels_linked=len(linked),
                  kept_files=len(list(kept.iterdir())) if kept.is_dir() else 0, crash_reports=sorted(crash_reports))
    result["kernel_sizes"], size_lines = kernel_sizes(kept) if kept.is_dir() else ({}, [])
    result["inlined_budget"] = INLINED_BUDGET
    (out_dir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    for line in size_lines:
        print(line)
    print("metal_isolate: rc=%d grew=1 seg=%d; THE MEMORY WATCHER ENDED THE COMPILE (%s); of %s; %d kernels were handed to "
          "air-lld before it" % (rc, len(result["crash_reports"]), why, what, len(linked)))
    if held:
        print("metal_isolate: the kernel in the linker's hands: %s (%s), kept as %s" % (
            " ".join(failing) or "(no name in its AIR)", held[-1], kept / held[-1]))
        print("metal_isolate: functions in it and in no other kernel of this run (%d, %s): %s" % (
            len(only), out_dir / "failing-functions.txt", " ".join(only[:12]) or "none"))
        if replay:
            print("metal_isolate: again, alone and watched: bash %s" % (out_dir / "replay.sh"))
    else:
        print("metal_isolate: no kernel file of the linker's was kept; the watcher's record: %s" % record)
    return 1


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
    ops = [op.strip() for op in getattr(args, "prep_op", [])]
    unit_fns = list(getattr(args, "prep_unit_fn", []))
    modules = tuple(getattr(args, "names_from", [])) + NAME_MODULES
    if (cells or ops or unit_fns) and calls is not None:
        raise ValueError("--cells, --prep-op and --prep-unit-fn compile those kernels and nothing else: not with --parts, "
                         "--without or --call")
    if (ops or unit_fns) and args.unit != "prep":
        raise ValueError("--prep-op and --prep-unit-fn launch kernels of unit prep: give --unit prep")
    own_root = calls is None and not (cells or ops or unit_fns)
    text = "" if own_root else root_text(src or SRC, calls or [], cells, ops, unit_fns, modules)
    if out_dir.is_dir():
        shutil.rmtree(out_dir)  # `refusal` passed: empty, or an earlier run of this tool
    tree, commands, log = out_dir / "stage", out_dir / "metal-commands.txt", out_dir / "logs" / "diag.log"
    temporary, kept = out_dir / "tmp", out_dir / "kernels"
    for directory in (log.parent, tree, temporary, kept):
        directory.mkdir(parents=True)
    (out_dir / MARKER).write_text(MARKER_TEXT)
    subprocess.run(["bash", str(REPO / "tools" / "ops" / "write_build_sources.sh"), "metal_isolate"], check=True)
    root = dict(capi_split.stage(m, tree))[args.unit]
    # (audit w956a: x_prep/launch.mojo names every family's launcher, so no unit of a split library imports it)
    extra = stage_named(src or SRC, tree, (["x_prep.launch:_launch_kind"] if ops else []) + unit_fns + list(calls or []))
    patches = list(getattr(args, "stage_patch", []))
    patch_stage(tree, patches)
    if not own_root:
        root = DIAG_ROOT
        (tree / root).write_text(text)
    flags = capi_split.target_flags("metal", args.mode)
    before = crash_files(CRASH_DB)
    os.environ.update(compile_environment(os.environ, commands, temporary, args.sdk_minimum))
    if args.sdk_minimum:
        os.environ.pop("MACOSX_DEPLOYMENT_TARGET", None)
    library = out_dir / ("diag_%s_metal_%s.dylib" % (args.unit, args.mode))
    what = describe(args, calls)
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
    result = dict(unit=args.unit, mode=args.mode, calls=calls, cells=cells, prep_ops=ops, prep_unit_fns=unit_fns,
                  staged_beside=extra, stage_patches=patches, sdk_minimum=args.sdk_minimum, rc=rc, grew=False,
                  seconds=seconds, peak_gib=peak, kernels_linked=len(linked), metal_libraries=payloads, macos=macos,
                  kept_files=len(list(kept.iterdir())), failing_kernel=failing,
                  crash_reports=sorted(str(p) for p in crash_files(CRASH_DB) - before),
                  errors=[] if rc == 0 else capi_split.compile_error_lines(log))
    result["kernel_sizes"], size_lines = kernel_sizes(kept)
    result["inlined_budget"] = INLINED_BUDGET
    (out_dir / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    for line in size_lines:
        print(line)
    print("metal_isolate: rc=%d grew=0 seg=%d %ds peak=%.1f GiB; %d kernels handed to air-lld, %d AIR files kept; %d Metal "
          "libraries in the built file %s" % (rc, len(result["crash_reports"]), seconds, peak, len(linked),
                                              result["kept_files"], payloads, json.dumps(macos, sort_keys=True)))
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


def describe(args, calls):
    """What a run compiles, in words: for the first line and for the result of a run that was ended."""
    ops, unit_fns = list(getattr(args, "prep_op", [])), list(getattr(args, "prep_unit_fn", []))
    patched = ["with the stage patch %s" % Path(p).name for p in getattr(args, "stage_patch", [])]
    if calls is None and not (args.cells or ops or unit_fns):
        return " ".join(["the unit's own root"] + patched)
    return " ".join((["%d functions:" % len(calls)] + calls if calls else [])
                    + (["cells %s" % args.cells] if args.cells else [])
                    + ["prep op %s" % op.strip() for op in ops] + ["prep unit function %s" % fn for fn in unit_fns] + patched)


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
    ap.add_argument("--prep-op", action="append", default=[], metavar="EXPRESSION",
                    help="one stage kernel of unit prep by its op word (SK_DIST + ST_MORE + CONT_SKEWNORM); may repeat")
    ap.add_argument("--prep-unit-fn", action="append", default=[], metavar="module:function[values]",
                    help="a kernel of one prep unit function (t, f, q) and nothing else; may repeat")
    ap.add_argument("--names-from", action="append", default=[], metavar="module",
                    help="a module the names of those expressions are looked up in, before NAME_MODULES")
    ap.add_argument("--stage-patch", action="append", default=[], metavar="FILE",
                    help="a unified patch (-p1, paths as under src/) applied to this run's stage only; may repeat")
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
            # this process stays outside the slot: the watcher ends everything inside it, the run that compiles too
            ended, crashed = guard_records(GUARD_DIR), crash_files(CRASH_DB)
            earlier = file_stamp(Path(args.out_dir) / "result.json")
            rc = subprocess.run(["bash", str(REPO / "tools" / "compile_slot.sh"), sys.executable,
                                 str(Path(__file__).resolve())] + argv + ["--slot-held"]).returncode
            new = sorted(guard_records(GUARD_DIR) - ended)
            # (a run that ends by itself writes result.json last; the watcher's record of another session's compile is not ours)
            result = file_stamp(Path(args.out_dir) / "result.json")
            if rc not in (0, 2) and new and result and result == earlier:
                print("metal_isolate: rc=%d; THE MEMORY WATCHER ENDED THE RUN before it compiled anything (its record: %s); what "
                      "%s holds is an earlier run's" % (rc, new[-1], args.out_dir))
                return 1
            if rc and new and not result:
                calls = chosen(parts_of(capi_split.load_map(), args.unit), args.parts, args.without, args.call)
                return ended_by_watcher(args.out_dir, new[-1], rc, "%s: %s" % (args.unit, describe(args, calls)),
                                        [str(p) for p in crash_files(CRASH_DB) - crashed])
            return rc
        if not slot_above(os.getpid()):
            raise ValueError("--slot-held is this tool's own word: start it without it, so that tools/compile_slot.sh and "
                             "its memory watcher stand above the compile")
        return run(args)
    except ValueError as problem:
        print("metal_isolate: REFUSING: %s" % problem)
        return 2


if __name__ == "__main__":
    sys.exit(main())
