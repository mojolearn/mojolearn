# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Self-tests of tools/ops/package_parts.py, what a package carries beside its libraries, and of the pack's side of it
(tools/ops/capi_wheel.py package_part_files). No library is built or read.

    python3 -m pytest -q tools/tests/test_package_parts.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import argparse
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(ROOT / "tools" / "tests"))

import capi_split  # noqa: E402
import capi_wheel as W  # noqa: E402
import package_parts as PP  # noqa: E402

RUNTIME = "mojolearn/lib/libKGENCompilerRTShared.so"


def test_the_lists_are_in_no_key():
    """A new data file, program or part moves no library's key and no verify key."""
    keyed = set(capi_split.KEY_BUILD) | set(capi_split.KEY_TOOLCHAIN)
    assert not keyed & {"tools/ops/package_parts.py", "tools/ops/cli_program.py"}
    assert W.PACKAGE_DATA is PP.DATA and W.PROGRAMS is PP.PROGRAMS


def packed(tmp_path, monkeypatch, needs, parts=True):
    """package_part_files over a package that carries one runtime library, given a program that needs `needs`."""
    from test_host_math import elf  # the byte-written ELF images of tools/tests/test_host_math.py
    program = tmp_path / "mojolearn"
    program.write_bytes(elf(["memcpy"], [], needs))
    monkeypatch.setattr(PP, "PARTS", (PP.CommandLine(),))  # (the catalog's own cases are below)
    # (the relocation and the owned host math are other files' tests: the bytes stand as they are here)
    monkeypatch.setattr(W, "runtime_files", lambda platform, runtime, *rest: {
        "mojolearn/lib/" + n: p.read_bytes() for n, p in runtime.items()})
    args = argparse.Namespace(part=["command-line=%s" % program] if parts else [])
    return W.package_part_files("linux", args, {RUNTIME: b"runtime", "mojolearn/__init__.py": b""}, tmp_path, {}, "python3",
                                [], None)


def test_the_command_line_ships_over_the_runtime_the_package_has(tmp_path, monkeypatch):
    made = packed(tmp_path, monkeypatch, ["libKGENCompilerRTShared.so", "libc.so.6", "libm.so.6"])
    assert list(made) == ["mojolearn/lib/mojolearn"]


def test_planted_a_command_line_that_needs_another_runtime_library_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="needs libMGPRT.so, which this package does not carry"):
        packed(tmp_path, monkeypatch, ["libKGENCompilerRTShared.so", "libMGPRT.so"])


def test_a_pack_given_no_command_line_ships_none(tmp_path, monkeypatch, capsys):
    assert packed(tmp_path, monkeypatch, [], parts=False) == {}
    assert "no native command line in this package" in capsys.readouterr().out


def test_a_part_word_is_a_known_name_and_a_path(tmp_path):
    assert PP.options(["command-line=/x"]) == {"command-line": "/x"} and PP.options(None) == {}
    for word in ("command-line", "command-line=", "commandline=/x"):
        with pytest.raises(SystemExit, match="NAME=PATH"):
            PP.options([word])
    with pytest.raises(SystemExit, match="is missing"):
        W.package_part_files("linux", argparse.Namespace(part=["command-line=%s" % (tmp_path / "none")]), {}, tmp_path, {},
                             "python3", [], None)


def test_what_writes_the_catalog_is_there_and_in_no_key():
    keyed = set(capi_split.KEY_BUILD) | set(capi_split.KEY_TOOLCHAIN)
    tools = {tool for tool, _words in PP.Catalog.TOOLS}
    assert not keyed & tools and all((ROOT / tool).is_file() for tool in tools) and PP.Catalog.VIEWS in tools
    assert any(isinstance(part, PP.Catalog) for part in PP.PARTS) and PP.beside_lib("mojolearn/catalog/index.tsv")


def test_the_catalog_is_written_for_the_pack_or_given_to_it(tmp_path, monkeypatch):
    tool = tmp_path / "tool.py"
    tool.write_text("import pathlib, sys\nout = pathlib.Path(sys.argv[2]) / 'shards'\nout.mkdir(parents=True)\n"
                    "(out / 'fft.jsonl').write_text('{}')\n")
    monkeypatch.setattr(PP, "ROOT", tmp_path)
    monkeypatch.setattr(PP.Catalog, "TOOLS", (("tool.py", ()),))
    monkeypatch.setattr(PP, "PARTS", (PP.Catalog(),))

    def pack(words, stage):
        return W.package_part_files("linux", argparse.Namespace(part=words), {RUNTIME: b"runtime"}, stage, {}, "python3", [], None)
    assert pack([], tmp_path / "stage") == {"mojolearn/catalog/shards/fft.jsonl": b"{}"}
    # one that does not write stops the pack; one already written is taken as it is
    tool.write_text("raise SystemExit(1)\n")
    with pytest.raises(SystemExit, match="the catalog was not written"):
        pack([], tmp_path / "other")
    assert pack(["catalog=%s" % (tmp_path / "stage" / "catalog")], tmp_path / "third") == {
        "mojolearn/catalog/shards/fft.jsonl": b"{}"}


def test_the_archive_s_catalog_is_the_wheel_s_with_every_language_s_views(tmp_path, monkeypatch):
    tool = tmp_path / "views.py"
    tool.write_text("import pathlib, sys\nassert len(sys.argv) == 3\nout = pathlib.Path(sys.argv[2])\n"
                    "(out / 'languages/go').mkdir(parents=True)\n"
                    "(out / 'languages/go/index.tsv').write_text((out / 'index.tsv').read_text())\n")
    monkeypatch.setattr(PP, "ROOT", tmp_path)
    monkeypatch.setattr(PP.Catalog, "VIEWS", "views.py")
    held = {"mojolearn/catalog/index.tsv": b"i", "mojolearn/catalog/languages/python/index.tsv": b"p"}
    assert PP.native_files(held) == dict(held, **{"mojolearn/catalog/languages/go/index.tsv": b"i"})
    assert PP.native_files({}) == {}  # (a vendor's wheel has none, and nothing is run for it)


class Notes:
    """A part with files outside lib/, as a catalog is."""
    NAME, REQUIRED = "notes", True

    def __init__(self, gives):
        self.gives = gives

    def owns(self, member):
        return member.startswith("mojolearn/notes/")

    def files(self, pack):
        return self.gives

    def problems(self, files, version):
        return [] if "mojolearn/notes/a" in files else ["the notes have no a"]


def test_a_part_adds_files_and_changes_none(tmp_path, monkeypatch):
    args = argparse.Namespace(part=[])
    has = {RUNTIME: b"runtime"}
    monkeypatch.setattr(PP, "PARTS", (Notes({"mojolearn/notes/a": b"1"}),))
    assert W.package_part_files("linux", args, has, tmp_path, {}, "python3", [], None) == {"mojolearn/notes/a": b"1"}
    for wrong in (RUNTIME, "mojolearn/lib/libmojolearn_core.so", "mojolearn/lib/libnew.so"):
        monkeypatch.setattr(PP, "PARTS", (Notes({wrong: b"2"}),))
        with pytest.raises(SystemExit, match="REFUSING"):
            W.package_part_files("linux", args, has, tmp_path, {}, "python3", [], None)


def test_a_required_part_is_asked_of_the_packages_wheel_only(monkeypatch):
    monkeypatch.setattr(PP, "PARTS", (Notes({}),))
    assert PP.beside_lib("mojolearn/notes/a") and not PP.beside_lib("mojolearn/lib/mojolearn")
    assert PP.problems(True, {}, "1") == ["the notes have no a"] and PP.problems(False, {}, "1") == []
    assert PP.problems(True, {"mojolearn/notes/a": b""}, "1") == []
    assert PP.problems(False, {"mojolearn/notes/a": b""}, "1") == ["a vendor wheel carries the notes (mojolearn/notes/a)"]
