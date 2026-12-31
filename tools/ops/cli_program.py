#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NATIVE COMMAND LINE'S BUILD: the executable `mojolearn` from src/cli/, made in the PACKAGE step.

    cli_program.py build --out DIR [--mojo MOJO]    DIR/mojolearn
    cli_program.py closure                          the files it is compiled from, one per line

WHY MOJO, NOT C: AGENTS.md "No logic is written in C, and C is generated" (hand-written C is what
tools/ops/c_files_authorized.txt lists; nothing is added without Andrew's word), and the build already has the pinned
Mojo. WHAT IT LINKS: the Mojo runtime libraries the packages ship beside the core, and no Mojolearn library: it opens
the one the machine takes at run time (src/cli/cli_library.mojo), so one program serves every column.

UNTANGLED: it compiles src/cli/ and the leaf modules of src/core/ named in LEAVES (the JSON reader and writer, the text
and number leaves), nothing else: `closure` refuses another. No library unit reads src/cli/ and this file is in no build
or verify key (tools/ops/capi_split.py KEY_BUILD): a change here rebuilds this one program and verifies nothing again.

The compile: the host column's own flags (tools/ops/capi_build.sh --print-flags: the CPU pin, the macOS floor and header
room), one compiler thread, through the laptop's compile slot on macOS. The compiler gives it the environment's library
directory as its run path; tools/ops/capi_wheel.py pack relocates it as it does the libraries, so that in every package
it finds the runtime in its own directory (lib/, beside the libraries). That runtime is what the package already ships for
the libraries: a program that needs another library refuses the pack (tools/ops/package_parts.py CommandLine).
Serial by nature: one small program, one compile, a minute or two; the release job runs it on the box it already has.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
#: the program's file name in every package's lib/
PROGRAM = "mojolearn"
ENTRY = "cli/mojolearn.mojo"
#: the modules of src/core/ it may compile: leaves, each importing the standard library or another of them only
LEAVES = ("core/__init__.mojo", "core/float_text.mojo", "core/host_file_read.mojo", "core/native_json_value.mojo",
          "core/native_string.mojo", "core/text_utf8.mojo")


def closure():
    """The import-root-relative files the program is compiled from (tools/ops/stage.py, the walk every build stages
    with); refused by name when one is neither src/cli/'s nor a leaf of LEAVES."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stage
    rels = sorted(str(p.relative_to(SRC.resolve())) for p in
                  stage.sources(SRC.resolve(), [ENTRY], adapter_tops=("capi", "mojo_api")))
    other = [r for r in rels if not r.startswith("cli/") and r not in LEAVES]
    if other:
        raise SystemExit("cli_program: REFUSING: the native command line compiles %s: it is an adapter over the C "
                         "interface and takes only the leaves of cli_program.py LEAVES from the core" % ", ".join(other))
    return rels


def flags():
    """The host column's compile flags, as capi_build.sh prints them."""
    r = subprocess.run(["bash", str(ROOT / "tools/ops/capi_build.sh"), "--target", "host", "--mode", "identical",
                        "--print-flags"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit("cli_program: capi_build.sh --print-flags failed: %s" % (r.stderr.strip()[-400:] or r.returncode))
    return r.stdout.split()


def command(compiler, stage_dir, dest, compile_flags, system):
    """The one compile's words."""
    # (macOS: also lib/ beside the directory of a link to it, <prefix>/bin/mojolearn -> <prefix>/lib/mojolearn; the pack
    # keeps it. Linux: none here, the pack writes $ORIGIN, which the loader reads from the file the link names; a `$` word
    # would pass through `pixi run`'s own shell on the way to the linker)
    origins = ["@loader_path/../lib"] if system == "darwin" else []
    slot = ["bash", str(ROOT / "tools/compile_slot.sh")] if system == "darwin" else []
    paths = [w for origin in origins for w in ("-Xlinker", "-rpath", "-Xlinker", origin)]
    return slot + list(compiler) + ["build", "-j", "1"] + list(compile_flags) + paths + [
        "-I", str(stage_dir), "-o", str(dest), str(Path(stage_dir) / ENTRY)]


def build(args):
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dest = out / PROGRAM
    if dest.is_dir():
        raise SystemExit("cli_program: %s is a directory: the program has that name" % dest)
    if not (SRC / "cli" / "commands_generated.mojo").is_file():
        raise SystemExit("cli_program: no src/cli/commands_generated.mojo (python3 tools/ops/gen_adapters.py --lang cli)")
    rels = closure()
    compiler = [args.mojo] if args.mojo else ["pixi", "run", "--frozen", "--manifest-path", str(ROOT / "pixi.toml"), "mojo"]
    # (made beside the output, never a program of an earlier build left in its place when the compile fails)
    dest.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="cli-stage-", dir=str(out)) as stage_dir:
        for rel in rels:
            to = Path(stage_dir) / rel
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SRC / rel, to)
        words = command(compiler, stage_dir, dest, flags(), sys.platform)
        print("cli_program: " + " ".join(words), flush=True)
        env = dict(os.environ)
        env.pop("MACOSX_DEPLOYMENT_TARGET", None)  # (the minimum macOS is in the flags)
        rc = subprocess.run(words, cwd=ROOT, env=env).returncode
    if rc != 0 or not dest.is_file():
        raise SystemExit("cli_program: the native command line did not build (rc %d; its output is above)" % rc)
    dest.chmod(0o755)
    print("cli_program: %s (%d bytes, %d files)" % (dest, dest.stat().st_size, len(rels)))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True, help="the directory of the built libraries (build/capi; the job's libs/)")
    b.add_argument("--mojo", default="", help="the compiler (default: this checkout's, through pixi)")
    sub.add_parser("closure")
    args = ap.parse_args(argv)
    if args.cmd == "closure":
        print("\n".join(closure()))
        return 0
    return build(args)


if __name__ == "__main__":
    sys.exit(main())
