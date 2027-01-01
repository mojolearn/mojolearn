# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Self-tests of tools/ops/wheel_sizes.py, the size table of packed wheels, over tiny zip files written here. No library
is built and no real wheel is read.

    python3 -m pytest -q tools/tests/test_wheel_sizes.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import capi_wheel as W  # noqa: E402
import package_parts as PP  # noqa: E402
import wheel_sizes as S  # noqa: E402

CORE = "mojolearn_core-%s-py3-none-manylinux_2_35_x86_64.whl"
NVIDIA = "mojolearn_nvidia-%s-py3-none-manylinux_2_35_x86_64.whl"
ARCHIVE = b"archive" * 30   # 210 bytes
PACKS = {"packs": [{"archive": "libmojolearn_sets_cuda.tar.xz", "size": len(ARCHIVE), "members": [
    {"file": "libmojolearn_core_sm_80_identical.so", "size": 4000},
    {"file": "libmojolearn_unit_linear_sm_80_identical.so", "size": 5000}]}]}
#: member -> (its bytes, its class, its name in the table)
CORE_MEMBERS = {
    "mojolearn/lib/libmojolearn_core.so": (b"f" * 900, "libraries", "front cpu"),
    "mojolearn/lib/libmojolearn_unit_linear.so": (b"u" * 700, "libraries", "unit linear cpu"),
    "mojolearn/lib/libMojolearnMath.so": (b"m" * 20, "libraries", "libMojolearnMath.so"),
    "mojolearn/lib/mojolearn": (b"p" * 30, "libraries", "mojolearn"),
    "mojolearn/lib/libKGENCompilerRTShared.so": (b"k" * 400, "runtime-modular", "libKGENCompilerRTShared.so"),
    "mojolearn/lib/libz.so.1": (b"z" * 60, "runtime-codecs", "libz.so.1"),
    "mojolearn/lib/libsomething.so.2": (b"s" * 50, "runtime-unnamed", "libsomething.so.2"),
    "mojolearn/lib/columns.json": (json.dumps(PACKS).encode(), "metadata", "columns.json"),
    "mojolearn/models/verify_table_linear.rows": (b"v" * 800, "verification", "mojolearn/models/verify_table_linear.rows"),
    "mojolearn/models/bert_tiny.onnx": (b"n" * 500, "models-and-data", "mojolearn/models/bert_tiny.onnx"),
    "mojolearn/catalog/index.tsv": (b"c" * 40, "models-and-data", "mojolearn/catalog/index.tsv"),
    "mojolearn/adapters/torch.py": (b"t" * 80, "python", "mojolearn/adapters/torch.py"),
    "mojolearn/__init__.py": (b"i" * 10, "python", "mojolearn/__init__.py"),
    "mojolearn/stray.bin": (b"o" * 15, "other", "mojolearn/stray.bin"),
    "mojolearn_core-1.0.dist-info/RECORD": (b"r" * 25, "metadata", "dist-info/RECORD"),
}


def wheel(directory, name, members, method=zipfile.ZIP_STORED):
    """A zip named as a wheel. Stored, so that a member's compressed size is its length; deflated where a case asks."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    with zipfile.ZipFile(path, "w", method) as z:
        for member, data in members.items():
            z.writestr(member, data)
    return path


def core(directory, version="1.0", **changed):
    members = {m: data for m, (data, _c, _n) in CORE_MEMBERS.items()}
    members.update(changed.get("members", {}))
    return wheel(directory, CORE % version, {m: d for m, d in members.items() if d is not None})


def nvidia(directory, version="1.0"):
    return wheel(directory, NVIDIA % version, {"mojolearn/lib/libmojolearn_sets_cuda.tar.xz": ARCHIVE})


def table(out):
    with open(out / S.TABLE, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def run(*words):
    return S.main([str(w) for w in words])


def test_every_member_is_a_row_of_its_class_and_the_rows_make_up_the_file(tmp_path, capsys):
    a, b = core(tmp_path), nvidia(tmp_path)
    assert run(a, b, "--out", tmp_path / "out") == 0
    rows = [r for r in table(tmp_path / "out") if r["wheel"] == a.name]
    members = {r["name"]: r for r in rows if r["class"] != S.WHEEL}
    assert {n: (r["class"], int(r["uncompressed"])) for n, r in members.items()} == {
        name: (cls, len(data)) for data, cls, name in CORE_MEMBERS.values()}
    file_row = next(r for r in rows if r["class"] == S.WHEEL)
    summed = sum(int(r["compressed"]) for r in members.values())
    assert int(file_row["compressed"]) == a.stat().st_size > summed == int(file_row["uncompressed"])
    assert {r["change"] for r in rows} == {"-"}
    said = capsys.readouterr().out
    assert said == (tmp_path / "out" / S.SUMMARY).read_text()
    assert "WHEELSIZE %s: " % a.name in said and said.count("  largest: ") == S.LARGEST + 1   # (ten of one, one of the other)


def test_the_compressed_size_is_the_zip_s(tmp_path):
    path = wheel(tmp_path, CORE % "1.0", {"mojolearn/__init__.py": b"a" * 5000}, zipfile.ZIP_DEFLATED)
    assert run(path, "--out", tmp_path / "out") == 0
    row = next(r for r in table(tmp_path / "out") if r["class"] == "python")
    assert int(row["compressed"]) < 100 and int(row["uncompressed"]) == 5000


def test_the_libraries_inside_an_archive_are_listed_from_the_core_wheel_and_never_summed(tmp_path, capsys):
    a, b = core(tmp_path), nvidia(tmp_path)
    assert run(a, b, "--out", tmp_path / "out") == 0
    rows = [r for r in table(tmp_path / "out") if r["wheel"] == b.name]
    assert [(r["class"], r["name"], r["compressed"], r["uncompressed"]) for r in rows] == [
        (S.WHEEL, "file", str(b.stat().st_size), "210"), ("libraries", "sets cuda", "210", "210"),
        (S.PACKED, "front sm_80_identical", "-", "4000"), (S.PACKED, "unit linear sm_80_identical", "-", "5000")]
    assert "inside an archive: sm_80_identical: 2 libraries" in capsys.readouterr().out
    # alone, the vendor's wheel has no list of its archive: said, and the archive's own row stands
    assert run(b, "--out", tmp_path / "alone") == 0
    assert S.PACKED not in {r["class"] for r in table(tmp_path / "alone")}
    assert "note: libmojolearn_sets_cuda.tar.xz: no wheel given lists its libraries" in capsys.readouterr().out


def test_other_is_always_said(tmp_path, capsys):
    path = wheel(tmp_path, CORE % "1.0", {"mojolearn/__init__.py": b"a", "elsewhere/file": b"123"})
    assert run(path, "--out", tmp_path / "out") == 0
    assert ("other", "elsewhere/file") in {(r["class"], r["name"]) for r in table(tmp_path / "out")}
    capsys.readouterr()
    path = wheel(tmp_path / "clean", CORE % "1.0", {"mojolearn/__init__.py": b"a"})
    assert run(path, "--out", tmp_path / "out") == 0
    assert any(line.split()[0] == "other" and " 0 members" in line for line in capsys.readouterr().out.splitlines())


def test_the_change_is_against_the_last_table_of_the_same_project_and_platform(tmp_path, capsys):
    out = tmp_path / "out"
    first = [core(tmp_path / "a"), nvidia(tmp_path / "a")]
    assert run(*first, "--out", out, "--previous", out) == 0   # (no table yet: said, and nothing is compared)
    assert "does not exist yet" in capsys.readouterr().out
    # the next version: one library grew by 300, one member is gone, one is new; its tag names another glibc
    second = core(tmp_path / "b", "1.1", members={"mojolearn/lib/libmojolearn_unit_linear.so": b"u" * 1000,
                                                  "mojolearn/stray.bin": None, "mojolearn/new.py": b"n" * 7})
    second = second.rename(second.with_name(second.name.replace("2_35", "2_39")))
    assert run(second, "--out", out, "--previous", out) == 0
    rows = {(r["class"], r["name"]): int(r["change"]) for r in table(out)}
    assert rows["libraries", "unit linear cpu"] == 300 and rows["python", "mojolearn/new.py"] == 7
    assert rows["libraries", "front cpu"] == 0 and rows["metadata", "dist-info/RECORD"] == 0
    assert rows[S.WHEEL, "file"] == second.stat().st_size - first[0].stat().st_size
    said = capsys.readouterr().out
    assert "libraries: unit linear cpu\n" in said and "python: mojolearn/new.py (new)" in said
    assert "other: mojolearn/stray.bin (gone)" in said


def test_a_wheel_the_last_table_lacks_and_a_file_that_is_no_table_compare_nothing(tmp_path, capsys):
    a, b = core(tmp_path), nvidia(tmp_path)
    assert run(a, "--out", tmp_path / "one") == 0
    assert run(a, b, "--out", tmp_path / "two", "--previous", tmp_path / "one") == 0
    assert {r["change"] for r in table(tmp_path / "two") if r["wheel"] == b.name} == {"-"}
    assert "the earlier table has no wheel of mojolearn_nvidia for linux_x86_64" in capsys.readouterr().out
    (tmp_path / "one" / S.TABLE).write_text("something\telse\n")
    assert run(a, "--out", tmp_path / "three", "--previous", tmp_path / "one") == 0
    assert "is no table of this tool" in capsys.readouterr().out


def test_the_limit_is_the_caller_s_and_names_the_wheel(tmp_path, capsys):
    path = core(tmp_path)
    size = path.stat().st_size / S.MIB
    assert run(path, "--out", tmp_path / "out") == 0
    assert run(path, "--out", tmp_path / "out", "--limit-mib", repr(size)) == 0   # (at the limit is not over it)
    assert "WHEELSIZE OVER" not in capsys.readouterr().out
    assert run(path, "--out", tmp_path / "over", "--limit-mib", "0.001") == 1
    assert "WHEELSIZE OVER %s %.2f of 0.001" % (path.name, size) in capsys.readouterr().out
    assert table(tmp_path / "over")   # (the table is written all the same)


def test_what_is_no_readable_wheel_is_refused_and_writes_nothing(tmp_path, capsys):
    bad = tmp_path / (CORE % "1.0")
    bad.write_bytes(b"no zip")
    for wheels in ([bad], [tmp_path / (NVIDIA % "1.0")], [tmp_path / "x.zip"],
                   [core(tmp_path / "a"), core(tmp_path / "b", "1.1")]):
        assert run(*wheels, "--out", tmp_path / "out") == 2
        assert "WHEELSIZE ERROR" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("name, key", [
    (CORE % "0.9.2", ("mojolearn_core", "linux_x86_64")),
    ("mojolearn-0.9.2-py3-none-macosx_15_0_arm64.whl", ("mojolearn", "macos_arm64")),
    ("mojolearn-0.9.2-py3-none-manylinux2014_aarch64.whl", ("mojolearn", "linux_aarch64")),
    ("mojolearn-0.9.2.tar.gz", None)])
def test_a_wheel_s_key_leaves_out_what_moves_between_releases(name, key):
    assert S.wheel_key(name) == key


def test_what_the_packer_ships_has_a_class_of_its_own():
    """The packer's own lists against CLASSES: nothing a wheel is known to carry is `other` or an unnamed library."""
    data = {n: S.class_of("mojolearn/" + n) for n in PP.DATA}
    assert set(data.values()) == {"verification", "models-and-data"}
    assert all((c == "verification") == n.startswith("models/verify_") for n, c in data.items())
    for name in PP.PROGRAMS + tuple(W.HOST_MATH_HELPER.values()) + (
            W.SELECT_LIB + ".so", "libmojolearn_core.dylib", "libmojolearn_unit_linear.so", W.macos_floor.PROBE_FILE,
            W.PS.archive_name("cuda")):
        assert S.class_of("mojolearn/lib/" + name) == "libraries", name
    for root in W.RUNTIME_ROOTS:
        assert {S.class_of("mojolearn/lib/" + root + e) for e in W.EXT.values()} == {"runtime-modular"}, root
    assert {S.class_of("mojolearn/lib/" + c) for c in W.LINUX_CODECS} == {"runtime-codecs"}
    for name in (W.COLUMNS_FILE, W.UNITS_FILE, W.RS.MANIFEST):
        assert S.class_of("mojolearn/lib/" + name) == "metadata", name
    assert S.class_of(W.DIAGNOSTICS.name) == "python"
    assert {S.class_of("mojolearn/" + p.relative_to(W.ADAPTER).as_posix()) for p in W.adapter_files()} <= {
        "python", "verification", "models-and-data"}   # (the adapter also carries the catalog's data files: a class of their own, never `other`)


def test_every_build_that_packs_wheels_lists_their_sizes_and_sets_no_limit():
    callers = {"tools/ops/capi_release_build_job.sh": "capi_wheel.py pack --platform linux --libs",
               ".github/workflows/apple-release-build.yml": "capi_wheel.py pack --platform macos --libs",
               "tools/release_tool/build_macos.py": '"tools/ops/capi_wheel.py", "pack", "--platform", "macos"'}
    for path, pack in callers.items():
        text = (ROOT / path).read_text()
        call = text.rindex("tools/ops/wheel_sizes.py")   # (the comment above the call names the tool too)
        assert call > text.index(pack) and "--out" in text[call:call + 120] and "--limit-mib" not in text, path
