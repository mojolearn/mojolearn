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


# ---- real names (lane w58-sched): read with grep from the string table of the macOS library
# ~/mojolearn-evidence/apple-684438c419/libs/libmojolearn_unit_nnscvi.dylib (Mojo 1.2.0), each whole as it stands there
REALLOC = ("_std::collections::list::List::_realloc(::List[$0],::SIMD[DType.int, 1]){conforms_to($0, ::AnyType & "
           "::Movable)},T=[typevalue<#kgen.instref<%s>>, struct<(%s) memoryOnly>]")
REALLOC_BLOCK = REALLOC % ("core::archive_member_common::ArchiveBlock",
                           "scalar<index>, scalar<index>, scalar<index>, scalar<index>, scalar<index>, "
                           "struct<(struct<(pointer<none>, scalar<index>)>, scalar<index>) memoryOnly>")
REALLOC_NESTED = REALLOC % ("core::member_schema_types::SchemaNested",
                            "scalar<si64>, scalar<index>, scalar<index>, scalar<index>, scalar<index>, scalar<index>, "
                            "scalar<bool>, struct<(pointer<none>, scalar<index>, scalar<index>) memoryOnly>, "
                            "struct<(struct<(pointer<none>, scalar<index>)>, scalar<index>) memoryOnly>, scalar<index>")
WRITE_TO = ("_std::simd::SIMD::write_to[::Writer & ::AnyType](::SIMD[$0, $1],$2),dtype=index,length=1,writer.T`2x="
            "[typevalue<#kgen.instref<std::collections::string::string::String>>, struct<(pointer<none>, "
            "scalar<index>, scalar<index>) memoryOnly>]")
ALLOC = ("_std::memory::alloc::alloc[::AnyType,::Alignment](::Layout[$0, $1]),T=[typevalue<#kgen.instref<"
         "core::native_archive_npy::ArchiveLiteralWarning>>, struct<(scalar<index>, scalar<index>, scalar<index>) "
         "memoryOnly>],alignment=8")
REMOVED_ARG = ("_scvi::scvi_member::_array(::Pointer[True, MutUntrackedOrigin, core::member_abi::MemberCall, "
               "::Origin[True, MutUntrackedOrigin](), AddressSpace.GENERIC],::SIMD[DType.int, 1])_REMOVED_ARG")
BOUND_TEXT = "_core::sparse_admit::_bound_text(::String)"
SEAM = "_unit_nnscvi::_seam(::SIMD[DType.int, 1],::SIMD[DType.int, 1],::SIMD[DType.int, 1],::SIMD[DType.int, 1])"
CLOSURE_KIND = ("##__mojo_closure__##[, #kgen.quote<!lit.struct<_std::_simd::_SIMD<:!lit.struct<_std::_builtin::_dtype::"
                "_DType> {:dtype index}, :!lit.struct<_std::_builtin::_simd_length::_SIMDLength> {1}>>>, #kgen.quote<none>, "
                "#kgen.fn_metadata<[imm_mem, imm], ~Qcapturing~Q, #lit.fn_meta_origin_data<1>>, #kgen.quote<:non_struct_type "
                "#kgen.pog_list<[<~Q_Self~Q, inferred, not_vararg>]>>, #kgen.quote<:non_struct_type #kgen.pog_list<[<~Q~Q, "
                "pos, not_vararg>, <~Q~Q, pos, not_vararg>]>>] & ::AnyType & ::Deinitable & ::Movable")
INDEX32_TASK = ("core::sparse_admit::closure$_index32_of[::DType](::SIMD[DType.int, 1],::SIMD[DType.int, 1],"
                "::SIMD[DType.int, 1],::SIMD[DType.int, 1])::task::__storage,chunk`1={  },S=si32,sp`6={  },dp`7={  },"
                "bp`5={  }")
HOST_PARALLELIZE = ("_core::host_parallel::host_parallelize[" + CLOSURE_KIND + ",!kgen.scalar<bool>,LITOrigin[$1]]($0%,"
                    "::SIMD[DType.int, 1],::SIMD[DType.int, 1]),FuncType=[typevalue<#kgen.instref<" + INDEX32_TASK +
                    ">>, struct<(pointer<pointer<none>>, pointer<pointer<none>>, pointer<pointer<none>>, "
                    "pointer<scalar<index>>, scalar<index>, scalar<index>)>],func_is_mut`=true")
MACHO_REAL = "\n".join([
    "                 U _malloc",
    "0000000000001000 T _mjunit_nnscvi_v1",
    "0000000000001040 t " + REALLOC_BLOCK,
    "0000000000001140 t " + REALLOC_NESTED,
    "00000000000011c0 t " + WRITE_TO,
    "0000000000001200 t " + ALLOC,
    "0000000000001280 t " + REMOVED_ARG,
    "0000000000001300 t " + BOUND_TEXT,
    "0000000000001320 t " + HOST_PARALLELIZE,
    "0000000000001420 t " + HOST_PARALLELIZE + "_closure_0",
    "0000000000001500 s _some_constant"]) + "\n"


def test_the_key_of_a_real_mojo_symbol_is_its_path_with_its_variant_and_part_words():
    def key(name):
        return ir.generic_key(name, macho=True)

    assert key(REALLOC_BLOCK) == key(REALLOC_NESTED) == "std::collections::list::List::_realloc"   # two bindings of T
    assert key(WRITE_TO) == "std::simd::SIMD::write_to" and key(ALLOC) == "std::memory::alloc::alloc"
    assert key(BOUND_TEXT) == "core::sparse_admit::_bound_text" and key(SEAM) == "unit_nnscvi::_seam"
    assert key("_mjunit_nnscvi_v1") == "mjunit_nnscvi_v1"
    # a variant word after the signature and a part word after the last binding stay in the key: they are other code
    assert key(REMOVED_ARG) == "scvi::scvi_member::_array_REMOVED_ARG"
    assert len(HOST_PARALLELIZE) > 1000 and key(HOST_PARALLELIZE) == "core::host_parallel::host_parallelize"
    assert key(HOST_PARALLELIZE + "_closure_0") == "core::host_parallel::host_parallelize_closure_0"
    assert key(HOST_PARALLELIZE + "_closure_12.cold.1") == "core::host_parallel::host_parallelize_closure_12"
    assert key(HOST_PARALLELIZE.replace("]($0%", "]($0%)_REMOVED_ARG_wrapper(::SIMD[DType.int, 1]", 1) + "_resume") == (
        "core::host_parallel::host_parallelize_REMOVED_ARG_wrapper_resume")
    # a closure's nested path (the form inside the binding above) is part of the path
    assert key("_" + INDEX32_TASK) == "core::sparse_admit::closure$_index32_of::task::__storage"
    assert key("_std::collections::check_bounds::closure$check_slice_bounds[::Bool](::ContiguousSlice)") == (
        "std::collections::check_bounds::closure$check_slice_bounds")
    # a name that never closes its group, and an empty one, do not loop or vanish
    assert key("_broken::name[never closed(") == "broken::name" and key("") == ""


def test_real_names_group_into_instantiations_on_mach_o():
    symbols = ir.code_symbols(ir.parse_nm(MACHO_REAL))
    assert len(symbols) == 9 and sum(size for _name, size in symbols) == 0x500      # the constant is not code
    assert symbols[1] == (REALLOC_BLOCK, 0x100) and symbols[-1] == (HOST_PARALLELIZE + "_closure_0", 0xE0)
    groups = ir.group(symbols, macho=True)
    assert sorted(groups) == [
        "core::host_parallel::host_parallelize", "core::host_parallel::host_parallelize_closure_0",
        "core::sparse_admit::_bound_text", "mjunit_nnscvi_v1", "scvi::scvi_member::_array_REMOVED_ARG",
        "std::collections::list::List::_realloc", "std::memory::alloc::alloc", "std::simd::SIMD::write_to"]
    realloc = groups["std::collections::list::List::_realloc"]
    assert (realloc["copies"], realloc["bytes"], realloc["largest"], realloc["names"]) == (
        2, 0x180, 0x100, [REALLOC_BLOCK, REALLOC_NESTED])
    assert [g["copies"] for k, g in groups.items() if k != "std::collections::list::List::_realloc"] == [1] * 7
    # the same generic bound to another closure is its second copy
    other = HOST_PARALLELIZE.replace("closure$_index32_of[::DType]", "closure$admitted_cast_f32_words[::Bool]")
    assert ir.group([(HOST_PARALLELIZE, 8), (other, 4)], macho=True)["core::host_parallel::host_parallelize"]["copies"] == 2
    # summary.md shows a name cut, with nothing that breaks a table cell
    cut = ir.shown(HOST_PARALLELIZE + "|x")
    assert cut.startswith("_core::host_parallel::host_parallelize[##__mojo_closure__##[, #kgen.quote<!lit.struct<")
    assert cut.endswith(" ... (%d characters)" % (len(HOST_PARALLELIZE) + 2)) and "`" not in cut and "|" not in cut
    assert len(cut) < ir.NAME_SHOWN + 40 and ir.shown("a|b`c") == "a/b'c"


def test_one_column_of_a_directory_is_read_and_a_unit_never_meets_its_own_twin(tmp_path, capsys):
    # the Apple build's libs/: the host libraries and their _metal_identical twins side by side
    libs = tmp_path / "libs"
    libs.mkdir()
    for name in ("libmojolearn_core.dylib", "libmojolearn_core_metal_identical.dylib", "libmojolearn_unit_nnrt.dylib",
                 "libmojolearn_unit_nnrt_metal_identical.dylib", "libmojolearn_unit_nnscvi.dylib",
                 "libmojolearn_select.dylib", "libMojolearnMath.dylib", "units.json"):
        (libs / name).write_text("")
    assert [p.name for p in ir.libraries_of([str(libs)])] == [
        "libmojolearn_core.dylib", "libmojolearn_unit_nnrt.dylib", "libmojolearn_unit_nnscvi.dylib"]
    assert [p.name for p in ir.libraries_of([str(libs)], "metal_identical")] == [
        "libmojolearn_core_metal_identical.dylib", "libmojolearn_unit_nnrt_metal_identical.dylib"]
    assert ir.columns_in([str(libs), str(libs / "units.json")]) == ["host", "metal_identical"]
    assert ir.column_of("libmojolearn_unit_nnrt_sm_89_identical.so") == "sm_89_identical"
    assert ir.column_of("x/libmojolearn_core_gfx942_identical.so") == "gfx942_identical"
    assert ir.column_of("libmojolearn_core.so") == "host" and ir.column_of("libmojolearn_select.dylib") == ""
    assert ir.unit_name("libmojolearn_core_metal_identical.dylib") == "front"
    (tmp_path / "listing.txt").write_text(MACHO_REAL)
    nm = tmp_path / "nm"
    nm.write_text('#!/bin/sh\ncat "$(dirname "$0")/listing.txt"\n')
    os.chmod(nm, 0o755)
    out = tmp_path / "out"
    assert ir.main(["report", "--libs", str(libs), "--out", str(out), "--nm", str(nm), "--workers", "3"]) == 0
    said = capsys.readouterr().out
    assert "instantiation_report: column host; not read, the other columns there: metal_identical" in said
    assert "3 of 3 libraries read across 3 workers; 27 code symbols, 3840 code bytes; 3 keys with more than one copy" in said
    units = (out / "units.tsv").read_text().splitlines()
    assert [line.split("\t")[0] for line in units[1:]] == ["front", "nnrt", "nnscvi"]
    assert units[2] == "nnrt\tlibmojolearn_unit_nnrt.dylib\t9\t1280\t8\t1\t384\t0.300\t"
    across = [line.split("\t") for line in (out / "across.tsv").read_text().splitlines()[1:]]
    assert len(across) == 8 and all(row[1] == "3" and row[4] == "front,nnrt,nnscvi" for row in across)
    assert across[0] == ["std::collections::list::List::_realloc", "3", "6", "1152", "front,nnrt,nnscvi"]
    inst = (out / "instantiations.tsv").read_text().splitlines()
    assert inst[1].split("\t") == ["front", "std::collections::list::List::_realloc", "2", "384", "256", "0.3000",
                                   REALLOC_BLOCK, REALLOC_NESTED]
    md = (out / "summary.md").read_text()
    assert "| `std::collections::list::List::_realloc` | 2 | 384 | 256 | _std::collections::list::List::_realloc(" in md
    assert "(%d characters) <br> _std::collections" % len(REALLOC_BLOCK) in md
    capsys.readouterr()
    assert ir.main(["report", "--libs", str(libs), "--out", str(out), "--nm", str(nm), "--column", "sm_80_identical"]) == 2
    assert "no library of column sm_80_identical" in capsys.readouterr().out


def test_the_help_lines_that_matter_are_picked():
    text = ("Usage: mojo build [options] <path>\n  --emit <type>   The output: exe, shared-lib, object, llvm, asm\n"
            "  -j <n>          Compiler threads\n  --print-timing  Print the time of each phase\n"
            "This text mentions time but is no option line\n")
    assert ir.interesting_help(text) == ["  --emit <type>   The output: exe, shared-lib, object, llvm, asm",
                                         "  --print-timing  Print the time of each phase"]
