# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A PACKAGE CARRIES BESIDE ITS LIBRARIES, the one list: the source files of the package's tree (SOURCES: its modules
and type stubs) and its data files (DATA), the programs of lib/ (PROGRAMS), and the PARTS the package step makes or is
given (the native command line, the catalog of the operations). Read by tools/ops/capi_wheel.py (pack and audit), tools/ops/native_archive.py and
tools/release_tool/carry.py.

WHY A FILE OF ITS OWN: tools/ops/capi_wheel.py is an input of every verify key (tools/ops/capi_split.py KEY_BUILD: its
`relocate` rewrites every shipped library). What is listed here changes no byte of a library, so this file is in no
key: a new data file, program or part is a row or a class here, and no library is built or verified again for it.
capi_wheel.py holds a part to that: one that gives a file the package already has, or a file of lib/ that is no program
of PROGRAMS, refuses the pack. A shipped file a verification loads is still in its column's key by its bytes
(tools/release_tool/carry.py library_set_key), whichever list it is on.

A PART is a class with
  NAME                      its word in `pack --part NAME=PATH` and `audit --require NAME`
  REQUIRED                  True: every package's wheel must hold it; False: only where the audit is told the package step
                            made it (`--require NAME`): a package without it is whole, and its verify is the same
  owns(member)              whether a wheel's member is this part's
  files(pack)               {member: bytes} for the package's wheel; {} when this pack was given none
  problems(files, version)  what is wrong with its members ({} when the wheel holds none)
  native(files)             optional: {member: bytes} for the native archive, from the wheel's, where the two differ
`pack` (tools/ops/capi_wheel.py pack): platform; stage, a directory to write in; options {NAME: PATH}; place(name, path),
{member: bytes} of a program of lib/ relocated as a library is; not_carried(bytes), the libraries an image needs that are
neither the system's nor in this package's lib/.

Serial by nature: a few files; a part that makes many splits its own work.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli_program  # noqa: E402  (the native command line's program name; its build is that file's)
import verify_data as VD  # noqa: E402  (lane w591: the verify's data files the package carries)

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "python_capi" / "mojolearn_capi"
IMPORT = "mojolearn"
LIBDIR = IMPORT + "/lib"

#: the package's own source files, by name or pattern below its directory: the modules, and what type checkers read (the
#: stubs of the public modules and the marker that says the package has them)
SOURCES = ("*.py", "*.pyi", "py.typed")

# the package's data files (mojolearn/models/: the three pretrained networks the public verify runs, each with its
# notice; lane w526, 2026-12-21: MobileNet V3 Small, about 10.4 MB, and BERT-Tiny, about 18 MB, beside MNIST-12,
# 26 KB). ONE COPY of each: in the wheel that carries the package's files only (mojolearn-core on Linux, which every
# vendor wheel requires, so a vendor install has them; mojolearn on macOS; a vendor wheel carrying one is refused),
# read by the core at run time from the directory the Python adapter hands it (MOJOLEARN_MODELS_DIR, set to
# mojolearn/models at load: python_capi/mojolearn_capi/_runtime.py `_load`; a GPU set unpacked into a cache directory
# has no models beside it), else <lib>/../models (core/verify_scratch.mojo `verify_models_path`), never compiled into a
# library; the native archive repackages the same bytes from the core wheel (tools/ops/native_archive.py
# `model_files`). Every other non-Python file of the tree is refused by the audit
# THE VERIFY'S TABLES (lane w591, 2026-12-21; AGENTS.md part 5 "Compilation and verification are untangled"): the
# index and every unit's table are data files beside the models (tools/ops/verify_data.py `packaged_names`: the index
# and the tables it lists), read by the core at run time from the same directory (core/verify_data.mojo), never
# compiled into a library; they ride every place the models ride (this wheel, the native archive, the MATLAB toolbox)
DATA = ("models/mnist-12-opset13.onnx", "models/MNIST-NOTICE.txt",
        "models/mobilenet_v3_small.onnx", "models/MOBILENET-NOTICE.txt",
        "models/bert_tiny.onnx", "models/BERT-NOTICE.txt",
        # (lane w788) stats.qmc.Sobol's numbers past dimension 37 (tools/ops/gen_sobol_table.py), read by the core
        # from the same directory (randstreams/sobol_numbers.mojo)
        "models/sobol_directions.bin", "models/SOBOL-NOTICE.txt") + VD.packaged_names(ADAPTER / "models")

# THE PROGRAM FORM of the library choice (2026-12-15; adapters/select/mojolearn_select.c), shipped beside the library: the
# adapters that link the core when they are built (Rust's build.rs, Go's mojolearn_env.sh, C++'s CMake package) run
# `<lib>/mojolearn_select <lib>` to choose the library to link, so the core archive with a vendor archive unpacked beside
# it links the present GPU's library with no variable set. It is in the wheel so that the native archive
# (tools/ops/native_archive.py, which repackages the wheels' lib/ byte for byte) carries the same bytes: one build, by
# tools/ops/capi_build.sh or the release job
SELECT_PROGRAM = "mojolearn_select"
#: the programs of lib/ (no suffix marks them): shipped 0755, with a macOS minimum of their own
PROGRAMS = (SELECT_PROGRAM, cli_program.PROGRAM)
#: the files of lib/ no verification loads or runs, so no library set's key names them (tools/release_tool/carry.py): the
#: verify's lanes, its smoke and `python -m mojolearn verify` open the libraries and never start the native command line
NOT_VERIFIED = (cli_program.PROGRAM,)


class CommandLine:
    """THE NATIVE COMMAND LINE (src/cli/, built by tools/ops/cli_program.py in the package step): the executable `mojolearn`
    beside the libraries of the package's wheel, and so of the native archive every other language's package installs.

    IT ADDS NO RUNTIME LIBRARY: the Mojo runtime libraries it needs are the ones the package's lib/ already has for the
    core, found in its own directory as the core finds them. One that needs any other refuses the pack: what a package
    ships of Modular's is decided by the release checks (docs/RELEASE_CHECKLIST.md "Modular release checks"), never by
    this step."""
    NAME = "command-line"
    REQUIRED = False
    MEMBER = LIBDIR + "/" + cli_program.PROGRAM

    def owns(self, member):
        return member == self.MEMBER

    def files(self, pack):
        given = pack.options.get(self.NAME)
        if not given:
            print("package_parts: no native command line in this package (pack --part %s=FILE; tools/ops/cli_program.py "
                  "build makes it)" % self.NAME)
            return {}
        program = Path(given).resolve()
        if not program.is_file():
            raise SystemExit("package_parts: %s is missing (the native command line: python3 tools/ops/cli_program.py build "
                             "--out DIR)" % program)
        new = pack.not_carried(program.read_bytes())
        if new:
            raise SystemExit("package_parts: REFUSING: the native command line needs %s, which this package does not carry for "
                             "its libraries: it may add no runtime library (docs/RELEASE_CHECKLIST.md \"Modular release "
                             "checks\")" % ", ".join(new))
        return pack.place(cli_program.PROGRAM, program)

    def problems(self, files, version):
        return [] if files else ["no %s (the native command line, tools/ops/cli_program.py)" % self.MEMBER]


class Catalog:
    """THE CATALOG of the public operations, as data a program reads (tools/ops/gen_catalog.py), beside the package's models:
    the core looks for it there (src/catalog/place.mojo: <lib>/../catalog, or beside MOJOLEARN_MODELS_DIR for a GPU set
    unpacked into a cache). Written here from the schemas of the tree that is packed, unless the pack is given one already
    written (`--part catalog=DIR`). No library is compiled from it, and it lies outside lib/, so no key reads it."""
    NAME = "catalog"
    REQUIRED = True
    PLACE = IMPORT + "/catalog/"
    #: what writes the languages' views of it and what can be moved between them
    VIEWS = "tools/ops/gen_catalog_languages.py"
    #: what writes the wheel's, in this order, each called with `--out <the catalog's directory>` and the words beside it: a later
    #: one reads what an earlier one wrote, and each splits its own work over the cores. A language's own package carries its own
    #: views alone (about 1 MB; `native` for the archive)
    TOOLS = (("tools/ops/gen_catalog.py", ()), (VIEWS, ("--language", "python")))
    #: the files without which it is none
    NEEDS = ("index.tsv", "facets.tsv", "installed.json", "languages.tsv", "portability.tsv", "languages/python/language.json")

    def owns(self, member):
        return member.startswith(self.PLACE)

    @staticmethod
    def write(tool, made, *words):
        if subprocess.run([sys.executable, str(ROOT / tool), "--out", str(made), *words]).returncode:
            raise SystemExit("package_parts: the catalog was not written (%s --out %s)" % (tool, " ".join((str(made), *words))))

    def held(self, made):
        return {self.PLACE + p.relative_to(made).as_posix(): p.read_bytes() for p in sorted(made.rglob("*")) if p.is_file()}

    def files(self, pack):
        given = pack.options.get(self.NAME)
        made = Path(given) if given else Path(pack.stage) / "catalog"
        for tool, words in () if given else self.TOOLS:
            self.write(tool, made, *words)
        return self.held(made)

    def native(self, files):
        """The wheel's catalog with EVERY language's views: the native archive is what the other languages' packages install."""
        with tempfile.TemporaryDirectory(prefix="catalog-") as stage:
            made = Path(stage)
            for member, data in files.items():
                path = made / member[len(self.PLACE):]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            self.write(self.VIEWS, made)
            return self.held(made)

    def problems(self, files, version):
        absent = [n for n in self.NEEDS if self.PLACE + n not in files]
        if absent:
            return ["the catalog has no %s (%s)" % (", ".join(absent), ", ".join(tool for tool, _words in self.TOOLS))]
        says = json.loads(files[self.PLACE + "installed.json"]).get("package_version")
        return [] if says == version else ["the catalog is of version %s" % says]


PARTS = (CommandLine(), Catalog())
NAMES = tuple(part.NAME for part in PARTS)


def source_files(adapter):
    """Every source file (SOURCES) of the package at `adapter` (a Path), sorted, its subpackages included."""
    found = {p for pattern in SOURCES for p in adapter.rglob(pattern)}
    return sorted(p for p in found if p.is_file() and "__pycache__" not in p.parts)


def options(words):
    """{NAME: PATH} of the `--part NAME=PATH` words; an unknown name or a word with no path is refused."""
    found = {}
    for word in words or ():
        name, _equals, path = word.partition("=")
        if name not in NAMES or not path:
            raise SystemExit("package_parts: --part %s: NAME=PATH with NAME one of %s" % (word, ", ".join(NAMES)))
        found[name] = path
    return found


def files(pack):
    """{member: bytes} of every part, for the package's wheel."""
    made = {}
    for part in PARTS:
        made.update(part.files(pack))
    return made


def beside_lib(member):
    """Whether a wheel's member is a part's file outside lib/: the native archive carries it at the same place."""
    return not member.endswith("/") and not member.startswith(LIBDIR + "/") and any(p.owns(member) for p in PARTS)


def native_files(payload):
    """{member: bytes} of the parts' files outside lib/ as the native archive carries them, from the wheel's `payload` {member:
    bytes} of them: a part with a `native(files)` answers its own there, any other's are the wheel's."""
    made = {}
    for part in PARTS:
        mine = {n: data for n, data in payload.items() if part.owns(n)}
        made.update(part.native(mine) if mine and hasattr(part, "native") else mine)
    return made


def problems(package, payload, version, require=()):
    """What is wrong with the parts of one wheel. `package`: it is the wheel that carries the package's files; `payload`
    {member: bytes}; `require`: the parts the package step made, which must be there."""
    found = []
    for part in PARTS:
        mine = {n: data for n, data in payload.items() if part.owns(n)}
        if mine and not package:
            found.append("a vendor wheel carries the %s (%s)" % (part.NAME, sorted(mine)[0]))
        elif package and (mine or part.REQUIRED or part.NAME in require):
            found += part.problems(mine, version)
    return found
