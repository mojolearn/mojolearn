# SPDX-License-Identifier: Apache-2.0
"""Tool tests for tools/ops/instantiation_report.py (lane w57-board, 2026-12-13): the symbol table of a built library
read from nm's output (ELF sizes, Mach-O address distances), the key that joins the copies of one generic, and the
tables. nm is a small script that prints a stored listing: no library is built or read."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import instantiation_report as ir  # noqa: E402

ELF_ALPHA = """\
0000000000001000 0000000000000010 T mjunit_alpha_v1
0000000000001010 0000000000000100 t core::list::List[::Int]::append(::List[::Int]&, ::Int)
0000000000001110 0000000000000080 t core::list::List[::Float32]::append(::List[::Float32]&, ::Float32)
0000000000001190 0000000000000040 t core::sum::fold(::Int),T=[typevalue<x>]
00000000000011d0 0000000000000040 t core::sum::fold(::Int),T=[typevalue<y>].cold.1
0000000000001210 0000000000000020 t core::plain
0000000000002000 0000000000000008 D some_data
                 U malloc
"""
ELF_BETA = """\
0000000000001000 0000000000000010 T mjunit_beta_v1
0000000000001010 0000000000000030 t core::list::List[::Bool]::append(::List[::Bool]&, ::Bool)
"""
MACHO = """\
                 U _malloc
0000000000001000 T _a
0000000000001000 t _a_alias
0000000000001040 t _b
0000000000001100 S _data
"""


def test_nm_output_is_read_in_both_forms():
    elf = ir.parse_nm(ELF_ALPHA)
    assert len(elf) == 7 and elf[0] == (0x1000, 0x10, "T", "mjunit_alpha_v1")
    assert elf[1][3] == "core::list::List[::Int]::append(::List[::Int]&, ::Int)"   # a name with spaces is whole
    macho = ir.parse_nm(MACHO)
    assert macho == [(0x1000, -1, "T", "_a"), (0x1000, -1, "t", "_a_alias"), (0x1040, -1, "t", "_b"), (0x1100, -1, "S", "_data")]


def test_code_sizes_are_recorded_or_the_distance_to_the_next_address():
    assert sum(size for _name, size in ir.code_symbols(ir.parse_nm(ELF_ALPHA))) == 560   # the data symbol is not code
    # Mach-O: no sizes. a runs to b; its alias at the same address counts nothing; b runs to the data symbol
    assert ir.code_symbols(ir.parse_nm(MACHO)) == [("_a", 0x40), ("_a_alias", 0), ("_b", 0xC0)]
    assert ir.code_symbols([(0x10, -1, "t", "last")]) == [("last", 0)]


def test_the_key_takes_the_parameters_away():
    key = ir.generic_key
    assert key("core::list::List[::Int]::append(::List[::Int]&, ::Int)") == "core::list::List::append"
    assert key("core::sum::fold(::Int),T=[typevalue<y>].cold.1") == "core::sum::fold"
    assert key("core::map::Map[::String, List[::Int]]::get") == "core::map::Map::get"      # nested groups
    assert key("plain_function.123") == "plain_function" and key("mjunit_alpha_v1") == "mjunit_alpha_v1"
    assert key("_main", macho=True) == "main" and key("_main") == "_main"
    import re
    assert key("fn$Int$append", cut=re.compile(r"^([a-z]+)\$")) == "fn"
    assert key("other", cut=re.compile(r"^([a-z]+)\$")) == "other"                           # no match: the name


def test_the_copies_of_one_generic_are_joined():
    groups = ir.group(ir.code_symbols(ir.parse_nm(ELF_ALPHA)))
    assert sorted(groups) == ["core::list::List::append", "core::plain", "core::sum::fold", "mjunit_alpha_v1"]
    append = groups["core::list::List::append"]
    assert (append["copies"], append["bytes"], append["largest"]) == (2, 384, 256)
    assert append["names"][0].startswith("core::list::List[::Int]")                     # the largest copy first
    assert (groups["core::sum::fold"]["copies"], groups["core::sum::fold"]["bytes"]) == (2, 128)


def test_units_are_named_from_their_files_and_only_the_split_libraries_are_taken(tmp_path):
    assert ir.unit_name("x/libmojolearn_unit_nnrt_metal_identical.dylib") == "nnrt"
    assert ir.unit_name("libmojolearn_core.so") == "front" and ir.unit_name("one.o") == "one.o"
    for name in ("libmojolearn_core.so", "libmojolearn_unit_alpha.so", "libmojolearn_select.so", "libMojolearnMath.so",
                 "units.json"):
        (tmp_path / name).write_text("")
    assert [p.name for p in ir.libraries_of([str(tmp_path)])] == ["libmojolearn_core.so", "libmojolearn_unit_alpha.so"]
    assert ir.libraries_of([str(tmp_path / "units.json"), str(tmp_path / "absent")]) == [tmp_path / "units.json"]
    assert ir.nm_command("nm", "lib.so", "linux") == ["nm", "-n", "-S", "--defined-only", "lib.so"]
    assert ir.nm_command("nm", "lib.dylib", "darwin") == ["nm", "-n", "lib.dylib"]


def test_the_report_over_two_libraries(tmp_path, capsys):
    libs = tmp_path / "libs"
    libs.mkdir()
    for name, listing in (("libmojolearn_unit_alpha.so", ELF_ALPHA), ("libmojolearn_unit_beta.so", ELF_BETA),
                          ("libmojolearn_unit_gamma.so", "")):
        (libs / name).write_text("")
        (tmp_path / (name + ".txt")).write_text(listing)
    nm = tmp_path / "nm"
    nm.write_text('#!/bin/sh\nfor a; do last=$a; done\ncat "$(dirname "$0")/$(basename "$last").txt"\n')
    os.chmod(nm, 0o755)
    out = tmp_path / "out"
    assert ir.main(["report", "--libs", str(libs), "--out", str(out), "--nm", str(nm), "--workers", "2", "--top", "5"]) == 0
    said = capsys.readouterr().out
    assert "2 of 3 libraries read across 2 workers; 8 code symbols, 624 code bytes; 2 keys with more than one copy" in said
    assert "NOT READ libmojolearn_unit_gamma.so: no code symbol" in said
    units = (out / "units.tsv").read_text().splitlines()
    assert units[1] == "alpha\tlibmojolearn_unit_alpha.so\t6\t560\t4\t2\t512\t0.914\t"
    assert units[3].startswith("gamma\tlibmojolearn_unit_gamma.so\t0\t0\t0\t0\t0\t0.000\tno code symbol")
    inst = (out / "instantiations.tsv").read_text().splitlines()
    assert inst[1].split("\t")[:6] == ["alpha", "core::list::List::append", "2", "384", "256", "0.6857"]
    assert inst[2].split("\t")[:4] == ["alpha", "core::sum::fold", "2", "128"] and len(inst) == 3
    across = (out / "across.tsv").read_text().splitlines()
    assert across[1] == "core::list::List::append\t2\t3\t432\talpha,beta" and len(across) == 2
    md = (out / "summary.md").read_text()
    assert "| `core::list::List::append` | 2 | 3 | 432 |" in md and "## alpha: keys with more than one copy" in md
    assert "- NOT READ: gamma (libmojolearn_unit_gamma.so): no code symbol" in md
    assert ir.main(["report", "--libs", str(tmp_path / "none"), "--out", str(out), "--nm", str(nm)]) == 2


def test_the_help_lines_that_matter_are_picked():
    text = ("Usage: mojo build [options] <path>\n  --emit <type>   The output: exe, shared-lib, object, llvm, asm\n"
            "  -j <n>          Compiler threads\n  --print-timing  Print the time of each phase\n"
            "This text mentions time but is no option line\n")
    assert ir.interesting_help(text) == ["  --emit <type>   The output: exe, shared-lib, object, llvm, asm",
                                         "  --print-timing  Print the time of each phase"]
