# SPDX-License-Identifier: Apache-2.0
"""THE PACKED SETS (tools/ops/packed_sets.py; Andrew 2026-12-17: "lets pack fast better", 2026-12-20: every GPU set,
so that more architectures do not make the wheels explode): every GPU library set of a vendor travels in ONE xz archive,
packed by tools/ops/capi_wheel.py, audited from its members, unpacked by tools/release_core_columns.py and the native
archives, and unpacked SET BY SET by the Python adapter at the first use of a packed library
(python_capi/mojolearn_capi/_packed.py): the chosen library's set and what it needs beside it, never the others.

Small stand-in libraries (bytes, never loaded), no GPU, no compiler: they run on the laptop. Each case works in its own
temporary directory, so the cases run in parallel under pytest -n; the two cases with real processes (two unpacks at
once, a killed unpack) start their own children.

The planted faults: two processes at once, a truncated archive, a changed member, a read-only directory (and a
read-only cache, and no home directory at all), a temporary directory another user could write, a killed unpack
(mid-member and before the marker), an older version's leftovers, no lzma, no room, a set shipped unpacked, an archive
in a wheel that does not carry its vendor, columns.json that does not name the archive's bytes, sets, needs or content
identities.
"""
import errno
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = _load("capi_wheel_for_packed", ROOT / "tools/ops/capi_wheel.py")
PS = W.PS
PACKED_PY = ROOT / "python_capi/mojolearn_capi/_packed.py"
NA = _load("native_archive_for_packed", ROOT / "tools/ops/native_archive.py")
RCC = _load("release_core_columns_for_packed", ROOT / "tools/release_core_columns.py")

ARCHIVE = "libmojolearn_sets_cuda.tar.xz"
#: three NVIDIA sets of one archive: the PTX target in both modes and the native target in identical
SETS = ("sm_80_fast", "sm_80_identical", "sm_89_identical")


def files_of(set_name):
    return ("libmojolearn_core_%s.so" % set_name, "libmojolearn_unit_linear_%s.so" % set_name)


FRONT, UNIT = files_of("sm_80_fast")
IFRONT, IUNIT = files_of("sm_80_identical")
NFRONT, NUNIT = files_of("sm_89_identical")
FAST, IDENTICAL, NATIVE = set(files_of(SETS[0])), set(files_of(SETS[1])), set(files_of(SETS[2]))
OTHERS = ("libmojolearn_core.so", "libKGENCompilerRTShared.so")
META = {"description": "Machine learning in Mojo.", "requires-python": ">=3.10", "authors": [{"name": "A"}],
        "license": {"text": "Apache-2.0"}, "urls": {}, "classifiers": []}
TAG = W.PLATFORM_TAG["linux"]


@pytest.fixture
def P(tmp_path, monkeypatch):
    """The adapter's _packed module, loaded by its path (as `mojolearn unpack` loads it), its per-user cache and its
    temporary directory in this case's directory."""
    module = _load("packed_tested_%d" % id(tmp_path), PACKED_PY)
    monkeypatch.setattr(module, "user_cache", lambda: str(tmp_path / "cache"))
    monkeypatch.setattr(module, "temp_cache", lambda: str(tmp_path / "tmp-of-user"))
    return module


def members_of(version=b"9.9.9"):
    """Stand-in sets: every library shares most of its bytes with the same unit of the other sets (as the real host
    code does), and differs in a little (its device code)."""
    shared = bytes(range(256)) * 2048
    out = {}
    for s in SETS:
        front, unit = files_of(s)
        out[front] = b"\x7fELF front " + version + shared + s.encode()
        out[unit] = b"\x7fELF unit " + version + shared[::-1] + shared + s.encode()
    return out


def _row(library, target, mode, packed=None):
    row = {"library": library, "file": "lib%s.so" % library, "project": "", "target": target,
           "vendor": "cpu" if target == "host" else "cuda", "numeric_mode": mode, "sha256": "-"}
    if target != "host":
        row["code"] = W.RT.device_code(target)
    if packed:
        row["packed"] = packed
    return row


def column_rows(packed=ARCHIVE):
    return [_row("mojolearn_core", "host", "identical")] + [
        _row("mojolearn_core_" + s, s.rsplit("_", 1)[0], s.rsplit("_", 1)[1], packed) for s in SETS]


def install(tmp_path, members=None, record=True, name="site"):
    """A site-packages with mojolearn/lib/ as the wheels install it: the CPU and runtime stand-ins, the NVIDIA archive
    of every set, columns.json with its "packs" row, and (record) the RECORD of the wheel that carries the archive.
    Returns (lib, members, archive bytes)."""
    members = members or members_of()
    site = tmp_path / name
    lib = site / "mojolearn" / "lib"
    lib.mkdir(parents=True)
    for other in OTHERS:
        (lib / other).write_bytes(b"\x7fELF " + other.encode())
    data = PS.write_archive(members)
    (lib / ARCHIVE).write_bytes(data)
    (lib / "columns.json").write_text(W.columns_text("9.9.9", "linux", column_rows(),
                                                     [PS.manifest(ARCHIVE, data, members)]))
    if record:
        dist = site / "mojolearn_nvidia-9.9.9.dist-info"
        dist.mkdir()
        (dist / "RECORD").write_text("mojolearn/lib/%s,%s,%d\nmojolearn_nvidia-9.9.9.dist-info/RECORD,,\n"
                                     % (ARCHIVE, W.record_hash(data), len(data)))
    return lib, members, data


def leftovers(directory):
    return sorted(n for n in os.listdir(directory) if ".part-" in n or ".tmp-" in n)


def markers(directory):
    return sorted(n for n in os.listdir(directory) if n.endswith(".unpacked"))


def present(directory, members):
    return {n for n in members if (Path(directory) / n).exists()}


# ---------------------------------------------------------------- the archive (tools/ops/packed_sets.py)

def test_the_archive_is_deterministic_and_reads_back_its_members():
    members = members_of()
    a, b = PS.write_archive(members), PS.write_archive(dict(reversed(list(members.items()))))
    assert a == b and a[:6] == b"\xfd7zXZ\x00"
    assert PS.read_archive(a) == sorted(members.items())
    # the shared bytes are what the one stream finds: six libraries in less than one of them
    assert len(a) < min(len(v) for v in members.values())
    row = PS.manifest(ARCHIVE, a, members)
    assert row["vendor"] == "cuda" and row["size"] == len(a) and row["sha256"] == PS.sha256_bytes(a)
    assert row["unpacked_size"] == sum(len(v) for v in members.values())
    # the sets, and what each needs beside it: a fast library opens its target's identical library from its directory
    assert [(s["set"], s["target"], s["numeric_mode"], s["needs"]) for s in row["sets"]] == [
        ("sm_80_fast", "sm_80", "fast", ["sm_80_identical"]), ("sm_80_identical", "sm_80", "identical", []),
        ("sm_89_identical", "sm_89", "identical", [])]
    assert [s["size"] for s in row["sets"]] == [sum(len(members[f]) for f in files_of(s)) for s in SETS]
    assert row["members"] == [{"file": f, "set": PS.set_of(f), "sha256": PS.sha256_bytes(members[f]),
                               "size": len(members[f]), "identity": PS.CI.identity(members[f])}
                              for f in sorted(members)]
    # the libraries of one unit lie next to each other in the stream (what makes a second set cost its device code)
    assert [f for f, _b in PS.read_archive(a)][:3] == [FRONT, IFRONT, NFRONT]
    assert PS.expand({ARCHIVE: a, "columns.json": b"{}"}) == dict(members, **{"columns.json": b"{}"})
    # a fast set alone in an archive needs nothing that is not there
    alone = {f: members[f] for f in FAST}
    assert PS.manifest(ARCHIVE, PS.write_archive(alone), alone)["sets"][0]["needs"] == []


def test_planted_an_archive_the_writer_never_makes_is_refused():
    import io
    import lzma
    import tarfile
    # PLANTED: a truncated archive
    data = PS.write_archive(members_of())
    with pytest.raises(ValueError, match="not a complete xz stream"):
        PS.read_archive(data[:-8])
    with pytest.raises(ValueError):
        PS.read_archive(data[: len(data) // 2])
    # PLANTED: a member with another time (an archive made by another tool), and a path with a directory
    for name, mtime in ((FRONT, 0), ("lib/" + FRONT, PS.MEMBER_TIME)):
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w", format=tarfile.GNU_FORMAT) as tar:
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = 3, PS.MEMBER_MODE, mtime
            tar.addfile(info, io.BytesIO(b"abc"))
        with pytest.raises(ValueError):
            PS.read_archive(lzma.compress(raw.getvalue()))
    with pytest.raises(ValueError):
        PS.write_archive({"../x.so": b""})
    # PLANTED: a file that is no front or unit of a GPU set has no place in a manifest
    with pytest.raises(ValueError, match="no front or unit of a GPU set"):
        PS.manifest(ARCHIVE, b"", {"libmojolearn_core.so": b"cpu"})


def test_every_gpu_set_is_packed_one_archive_a_vendor_and_the_cpu_library_never():
    linux = PS.groups("linux")
    assert [v for v, _s in linux] == ["cuda", "hip"]
    assert dict(linux)["cuda"] == [(t, m) for t, m in W.release_libraries("linux") if t.startswith("sm_")]
    assert dict(linux)["hip"] == [("gfx942", "identical"), ("gfx942", "fast")]
    assert PS.groups("macos") == [("metal", [("metal", "identical"), ("metal", "fast")])]
    assert PS.archive_name("cuda") == ARCHIVE == PS.archive_of("sm_75") == PS.archive_of("sm_89")
    assert PS.ARCHIVE_RE.match(ARCHIVE) and PS.ARCHIVE_RE.match("libmojolearn_sets_metal.tar.xz")
    assert not PS.ARCHIVE_RE.match("libmojolearn_sets_cpu.tar.xz")
    assert not (W.LIB_RE.match(ARCHIVE) or W.UNIT_RE.match(ARCHIVE)) and not W.executable("mojolearn/lib/" + ARCHIVE)
    assert PS.set_of("libmojolearn_core.so") is None and PS.set_of("libmojolearn_unit_linear.so") is None
    assert PS.set_of("libmojolearn_unit_linear_gfx90a_fast.so") == "gfx90a_fast" and PS.set_of(IFRONT) == SETS[1]


def test_measure_prices_each_set_in_its_vendors_archive_and_a_ptx_target_that_is_not_built(tmp_path):
    import io
    members = members_of()
    members[IUNIT] = members[IUNIT] + b"\n.target sm_80\n"       # a PTX module's directive, as the real units carry
    _core, nvidia, _d = _wheels(tmp_path, members)
    said = io.StringIO()
    rows = PS.measure([nvidia], out=said)
    assert [(v, what, n) for v, what, n, _raw, _packed in rows] == [("cuda", "every set", 3)] + [
        ("cuda", "only " + s, 1) for s in SETS] + [("cuda", "without " + s, 2) for s in SETS]
    full = rows[0]
    assert full[3] == sum(len(b) for b in members.values()) and full[4] == len(PS.write_archive(members))
    # a second and third set cost little beside the first (their host code is shared): the whole point
    alone = {what: packed for _v, what, _n, _raw, packed in rows if what.startswith("only ")}
    assert full[4] < sum(alone.values()) and "adds" in said.getvalue()
    # a PTX target that is not built yet, priced as the source's sets with the directive rewritten
    more = PS.measure([nvidia], clone=["sm_80=sm_75"], out=io.StringIO())
    assert more[0][2] == 5 and more[0][3] == full[3] + sum(len(members[f]) for f in FAST | IDENTICAL)
    cloned = PS._clone_ptx(members, "sm_80", "sm_75")
    assert sorted(cloned) == sorted(f.replace("sm_80", "sm_75") for f in FAST | IDENTICAL)
    assert cloned[IUNIT.replace("sm_80", "sm_75")].endswith(b"\n.target sm_75\n")
    with pytest.raises(SystemExit):
        PS._clone_ptx(members, "sm_80", "sm_100")


# ---------------------------------------------------------------- pack and audit (tools/ops/capi_wheel.py)

AMD = {"libmojolearn_core_gfx942_identical.so": b"\x7fELF amd i", "libmojolearn_core_gfx942_fast.so": b"\x7fELF amd f"}


def _per_project(members):
    lib = W.LIBDIR + "/"
    return {"mojolearn-core": ("core", {lib + "libmojolearn_core.so": b"\x7fELF cpu",
                                        lib + "libmojolearn_unit_linear.so": b"\x7fELF cpu unit"}),
            "mojolearn-nvidia": ("nvidia", {lib + n: b for n, b in members.items()}),
            "mojolearn-amd": ("amd", {lib + n: b for n, b in AMD.items()})}


def test_pack_puts_every_set_of_a_vendor_in_one_archive_of_its_final_bytes():
    members = members_of()
    made = W.pack_sets("linux", _per_project(members))
    assert [(p, n, sorted(m)) for p, n, _d, m, _r in made] == [
        ("mojolearn-nvidia", ARCHIVE, sorted(members)), ("mojolearn-amd", "libmojolearn_sets_hip.tar.xz", sorted(AMD))]
    assert made[0][2] == W.pack_sets("linux", _per_project(members))[0][2]   # the same input, the same bytes
    assert PS.read_archive(made[0][2]) == sorted(members.items())
    assert [s["set"] for s in made[0][4]["sets"]] == list(SETS)
    # the CPU column's front and unit are in no archive; the macOS list does not take the Linux sets
    assert not any("libmojolearn_core.so" in m or "libmojolearn_unit_linear.so" in m for _p, _n, _d, m, _r in made)
    assert W.pack_sets("macos", _per_project(members)) == []
    # PLANTED: a vendor's sets split over two projects is refused (one project carries a vendor's sets)
    split = _per_project(members)
    split["mojolearn-amd"][1][W.LIBDIR + "/" + NFRONT] = members[NFRONT]
    with pytest.raises(SystemExit, match="one project carries a vendor's sets"):
        W.pack_sets("linux", split)


def test_the_columns_file_lists_the_archive_and_keeps_one_column_per_line():
    members = members_of()
    data = PS.write_archive(members)
    rows = column_rows()
    text = W.columns_text("9.9.9", "linux", rows, [PS.manifest(ARCHIVE, data, members)])
    doc = json.loads(text)
    assert doc["packs"][0]["archive"] == ARCHIVE and len(doc["packs"][0]["members"]) == 6
    # the selector reads a column from a line holding library, file, target, vendor and numeric_mode: only the columns
    columnar = [ln for ln in text.splitlines() if all('"%s": "' % k in ln
                                                       for k in ("library", "file", "target", "vendor", "numeric_mode"))]
    assert len(columnar) == 4 and all('"packed": "%s"' % ARCHIVE in ln for ln in columnar[1:])
    # each GPU column's line names the form of its device code (the selector's PTX rule), the CPU's none
    assert '"code": "ptx"' in columnar[1] and '"code": "cubin"' in columnar[3] and '"code"' not in columnar[0]
    # no line is longer than the selector's read buffer (adapters/select/mojolearn_select.c: fgets of 4096)
    assert max(len(ln) for ln in text.splitlines()) < 4096
    assert W.columns_text("9.9.9", "linux", rows) == W.columns_text("9.9.9", "linux", rows, [])


def _wheels(tmp_path, members, nvidia_extra=None, columns_rows=None, packs=None, project="mojolearn-nvidia"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = PS.write_archive(members)
    rows = columns_rows or column_rows()
    columns = W.columns_text("9.9.9", "linux", rows, packs if packs is not None else [PS.manifest(ARCHIVE, data, members)])
    core = W.write_wheel(tmp_path, "mojolearn-core", "9.9.9", TAG, {
        "mojolearn/lib/libmojolearn_core.so": b"\x7fELF cpu", "mojolearn/lib/columns.json": columns.encode()},
        W.metadata("mojolearn-core", "9.9.9", "core", META, [], {}), "")
    files = {"mojolearn/lib/" + ARCHIVE: data}
    files.update(nvidia_extra or {})
    role = {"mojolearn-nvidia": "nvidia", "mojolearn-amd": "amd"}[project]
    vendor = W.write_wheel(tmp_path, project, "9.9.9", TAG, files,
                           W.metadata(project, "9.9.9", role, META, ["mojolearn-core==9.9.9"], {}), "")
    return core, vendor, data


def _pack_audit(core, nvidia):
    (_p1, ci), (p2, ni) = W.audit_one(core, "9.9.9"), W.audit_one(nvidia, "9.9.9")
    doc = json.loads(ci["columns"])
    shipped = dict(ci["libs"], **ni["libs"])
    return p2, ni, W.pack_problems("linux", doc, dict(ci["packs"], **ni["packs"]), shipped)


def test_the_audit_reads_the_members_as_the_libraries_they_are(tmp_path):
    members = members_of()
    core, nvidia, data = _wheels(tmp_path, members)
    problems, info, packs = _pack_audit(core, nvidia)
    assert packs == [] and not [p for p in problems if ARCHIVE in p]
    # every other check of the audit sees the members, never the archive
    assert info["libs"] == members and set(info["packs"]) == {ARCHIVE}
    assert info["packs"][ARCHIVE]["size"] == len(data)
    assert info["packs"][ARCHIVE]["identities"] == {f: PS.CI.identity(b) for f, b in members.items()}


def test_planted_the_audit_refuses_what_columns_json_does_not_name(tmp_path):
    members = members_of()
    good = PS.manifest(ARCHIVE, PS.write_archive(members), members)
    # PLANTED: columns.json names another member's bytes (its sha256 and size, and its content identity)
    wrong = PS.manifest(ARCHIVE, PS.write_archive(members), dict(members, **{UNIT: b"other"}))
    core, nvidia, _d = _wheels(tmp_path / "a", members, packs=[wrong])
    _p, _i, packs = _pack_audit(core, nvidia)
    assert any("sha256 or size of %s in %s is not its bytes" % (UNIT, ARCHIVE) in p for p in packs)
    assert any("content identity of %s in %s is not that of its bytes" % (UNIT, ARCHIVE) in p for p in packs)
    # PLANTED: no "packs" row for a shipped archive, and the fronts' rows say nothing of their archive
    core, nvidia, _d = _wheels(tmp_path / "b", members, packs=[], columns_rows=column_rows(packed=None))
    _p, _i, packs = _pack_audit(core, nvidia)
    assert any("has no row for it under packs" in p for p in packs)
    assert any("the column %s says packed in nothing, it ships in %s" % (FRONT, ARCHIVE) in p for p in packs)
    # PLANTED: a packed front also shipped unpacked beside its archive
    core, nvidia, _d = _wheels(tmp_path / "c", members, nvidia_extra={"mojolearn/lib/" + FRONT: members[FRONT]})
    problems, _i, _packs = _pack_audit(core, nvidia)
    assert any("also carries unpacked" in p for p in problems)
    # PLANTED: the fast set's row forgets the identical set it must be unpacked with; a set named that is not held;
    # a member said to be of another set
    for change, said in (
            (lambda r: r["sets"][0].update(needs=[]), "does not name sm_80_identical under needs"),
            (lambda r: r["sets"][1].update(needs=["sm_75_identical"]), "needs sm_75_identical, which that archive"),
            (lambda r: r["sets"].pop(), "lists the sets ['sm_80_fast', 'sm_80_identical']"),
            (lambda r: r["members"][0].update(set="sm_89_identical"), "is of the set sm_89_identical")):
        row = json.loads(json.dumps(good))
        change(row)
        core, nvidia, _d = _wheels(tmp_path / ("d%d" % len(said)), members, packs=[row])
        _p, _i, packs = _pack_audit(core, nvidia)
        assert any(said in p for p in packs), (said, packs)


def test_planted_a_set_shipped_unpacked_and_an_archive_in_the_wrong_wheel_are_refused(tmp_path):
    members = members_of()
    # PLANTED: an identical set as plain members (every GPU set is packed)
    doc = {"columns": [_row("mojolearn_core_sm_80_identical", "sm_80", "identical")], "packs": []}
    said = W.pack_problems("linux", doc, {}, {f: members[f] for f in IDENTICAL})
    assert any("%s ships unpacked; every GPU set is packed" % IFRONT in p for p in said)
    # PLANTED: NVIDIA's archive in the AMD wheel (the project does not carry that vendor's targets)
    _core, amd, _d = _wheels(tmp_path / "amd", members, project="mojolearn-amd")
    problems, _info = W.audit_one(amd, "9.9.9")
    assert any("%s holds the cuda sets, which mojolearn-amd does not carry" % ARCHIVE in p for p in problems)
    # PLANTED: an AMD library inside NVIDIA's archive
    mixed = dict(members, **{"libmojolearn_core_gfx942_fast.so": b"\x7fELF amd"})
    (tmp_path / "m").mkdir()
    bad = W.write_wheel(tmp_path / "m", "mojolearn-nvidia", "9.9.9", TAG,
                        {"mojolearn/lib/" + ARCHIVE: PS.write_archive(mixed)},
                        W.metadata("mojolearn-nvidia", "9.9.9", "nvidia", META, ["mojolearn-core==9.9.9"], {}), "")
    problems, _info = W.audit_one(bad, "9.9.9")
    assert any("holds libmojolearn_core_gfx942_fast.so, which is no library of its sets" in p for p in problems)
    # PLANTED: a truncated archive in the wheel
    (tmp_path / "t").mkdir()
    cut = W.write_wheel(tmp_path / "t", "mojolearn-nvidia", "9.9.9", TAG,
                        {"mojolearn/lib/" + ARCHIVE: PS.write_archive(members)[:-8]},
                        W.metadata("mojolearn-nvidia", "9.9.9", "nvidia", META, ["mojolearn-core==9.9.9"], {}), "")
    problems, _info = W.audit_one(cut, "9.9.9")
    assert any("%s: not a complete xz stream" % ARCHIVE in p for p in problems)


# ---------------------------------------------------------------- the other readers of the wheels

def test_the_column_unpack_and_the_native_archive_carry_the_members_as_plain_libraries(tmp_path):
    members = members_of()
    core, nvidia, _d = _wheels(tmp_path / "dist", members)
    lib = tmp_path / "lib"
    RCC.unpack_libs([core, nvidia], lib)
    assert {n: (lib / n).read_bytes() for n in members} == members and not (lib / ARCHIVE).exists()
    # PLANTED: an archive whose member is not the bytes columns.json names refuses the unpack
    # (the archive's own digest is right: its member's is the one that differs)
    wrong = PS.manifest(ARCHIVE, PS.write_archive(members), dict(members, **{UNIT: b"other"}))
    core2, nvidia2, _d = _wheels(tmp_path / "dist2", members, packs=[wrong])
    with pytest.raises(SystemExit, match="is not the bytes columns.json names"):
        RCC.unpack_libs([core2, nvidia2], tmp_path / "lib2")
    # the native archive of the vendor wheel: the members, never the archive (the other languages get plain libraries)
    out = tmp_path / "native"
    out.mkdir()
    made = NA.archive_one(nvidia, out)
    import tarfile
    with tarfile.open(made) as t:
        names = {m.name.split("/", 1)[1]: (m, t.extractfile(m).read() if m.isfile() else None) for m in t.getmembers()
                 if "/" in m.name}
    assert {n[4:]: b for n, (_m, b) in names.items() if n.startswith("lib/lib")} == members
    assert all(names["lib/" + n][0].mode == 0o755 for n in members) and ("lib/" + ARCHIVE) not in names
    sums = dict(reversed(ln.split("  ", 1)) for ln in names["SHA256SUMS-nvidia"][1].decode().splitlines())
    assert all(sums["lib/" + n] == PS.sha256_bytes(b) for n, b in members.items())


# ---------------------------------------------------------------- the first use (python_capi/mojolearn_capi/_packed.py)

def test_the_cpu_library_and_a_directory_with_no_archive_never_unpack(tmp_path, P, monkeypatch):
    lib, members, _d = install(tmp_path)
    monkeypatch.setattr(P, "ensure", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("an unpack was asked")))
    assert P.place_of(str(lib), "mojolearn_core", environ={}) == str(lib)
    assert not [n for n in os.listdir(lib) if n.startswith(".")]
    # a directory with plain libraries and the same columns.json (a native archive's, a build's): opened as it is
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "columns.json").write_text((lib / "columns.json").read_text())
    for f, b in members.items():
        (plain / f).write_bytes(b)
    assert P.place_of(str(plain), "mojolearn_core_sm_80_identical", environ={}) == str(plain)
    # a directory made by hand, with no columns.json at all
    bare = tmp_path / "bare"
    bare.mkdir()
    assert P.place_of(str(bare), "mojolearn_core_sm_80_identical", environ={}) == str(bare)


def test_the_first_use_unpacks_only_the_chosen_set_beside_the_libraries_and_the_second_only_checks(tmp_path, P, monkeypatch):
    lib, members, _d = install(tmp_path)
    assert P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={}) == str(lib)
    # ONLY the chosen set: the native set and the fast set stay packed (five architectures, one set on disk)
    assert present(lib, members) == IDENTICAL
    assert {n: (lib / n).read_bytes() for n in IDENTICAL} == {n: members[n] for n in IDENTICAL}
    assert all(os.stat(lib / n).st_mode & 0o777 == 0o755 for n in IDENTICAL) and leftovers(lib) == []
    assert len(markers(lib)) == 1 and markers(lib)[0].endswith("-sm_80_identical.unpacked")
    # pip uninstall removes what was written: the members, the marker and the lock are in the wheel's RECORD
    record = (tmp_path / "site/mojolearn_nvidia-9.9.9.dist-info/RECORD").read_text().splitlines()
    names = {ln.split(",")[0] for ln in record}
    assert {"mojolearn/lib/" + n for n in IDENTICAL} <= names and not {"mojolearn/lib/" + n for n in NATIVE} & names
    assert "mojolearn/lib/" + markers(lib)[0] in names and "mojolearn/lib/.%s.lock" % ARCHIVE in names
    digests = {ln.split(",")[0]: ln.split(",")[1] for ln in record}
    assert all(digests["mojolearn/lib/" + n] == W.record_hash(members[n]) for n in IDENTICAL)
    # the second use reads no archive and writes nothing
    monkeypatch.setattr(P, "_extract", lambda *_a: (_ for _ in ()).throw(AssertionError("unpacked again")))
    assert P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={}) == str(lib)
    assert (tmp_path / "site/mojolearn_nvidia-9.9.9.dist-info/RECORD").read_text().splitlines() == record
    monkeypatch.undo()
    monkeypatch.setattr(P, "user_cache", lambda: str(tmp_path / "cache"))
    monkeypatch.setattr(P, "temp_cache", lambda: str(tmp_path / "tmp-of-user"))
    # another library of the same archive later: its set joins the first, which is not written again
    stamp = os.stat(lib / IFRONT).st_mtime_ns
    assert P.place_of(str(lib), "mojolearn_core_sm_89_identical", environ={}) == str(lib)
    assert present(lib, members) == IDENTICAL | NATIVE and os.stat(lib / IFRONT).st_mtime_ns == stamp
    assert len(markers(lib)) == 2


def test_a_fast_library_is_unpacked_with_the_identical_set_it_opens_beside_it(tmp_path, P):
    lib, members, _d = install(tmp_path)
    assert P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={}) == str(lib)
    assert present(lib, members) == FAST | IDENTICAL      # (src/core/column_forward.mojo: _fast -> _identical beside it)
    assert len(markers(lib)) == 2
    row = P.pack_rows(str(lib))[ARCHIVE]
    assert P.sets_with_needs(row, ["sm_80_fast"]) == ["sm_80_fast", "sm_80_identical"]
    assert P.sets_with_needs(row, ["sm_89_identical"]) == ["sm_89_identical"] and P.sets_with_needs(row) == list(SETS)
    with pytest.raises(P.PackedLibraryError, match="holds no set sm_75_fast"):
        P.sets_with_needs(row, ["sm_75_fast"])


def test_the_place_named_by_the_variable_holds_the_set_and_links_to_its_neighbours(tmp_path, P):
    lib, members, data = install(tmp_path)
    given = tmp_path / "unpacked"
    place = P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={P.ENV_DIR: str(given)})
    assert Path(place).parent == given and Path(place).name.startswith(ARCHIVE + "-" + PS.sha256_bytes(data)[:20])
    assert present(place, members) == FAST | IDENTICAL
    assert {n: (Path(place) / n).read_bytes() for n in FAST | IDENTICAL} == {n: members[n] for n in FAST | IDENTICAL}
    for other in OTHERS + ("columns.json",):
        assert os.path.islink(Path(place) / other) and (Path(place) / other).read_bytes() == (lib / other).read_bytes()
    assert not (Path(place) / ARCHIVE).exists() and present(lib, members) == set()
    assert leftovers(place) == [] and leftovers(given) == []
    # the second use: the markers, nothing written; another set later joins the same directory
    assert P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={P.ENV_DIR: str(given)}) == place
    assert P.place_of(str(lib), "mojolearn_core_sm_89_identical", environ={P.ENV_DIR: str(given)}) == place
    assert present(place, members) == set(members)


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only directory")
def test_planted_a_read_only_lib_goes_to_the_per_user_cache_then_to_this_users_temporary_directory(tmp_path, P, monkeypatch):
    lib, members, _d = install(tmp_path)
    os.chmod(lib, 0o555)
    try:
        place = P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
        assert Path(place).parent == tmp_path / "cache"
        assert present(place, members) == IDENTICAL and os.path.islink(Path(place) / "libmojolearn_core.so")
        # the second use: the cache's marker, nothing written
        assert P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={}) == place
        # PLANTED: NO HOME DIRECTORY (a container run as an arbitrary user): this user's directory under the
        # temporary directory, made 0700
        other = tmp_path / "other"
        lib2, members2, _d = install(other)
        os.chmod(lib2, 0o555)
        monkeypatch.setattr(P, "user_cache", lambda: None)
        place2 = P.place_of(str(lib2), "mojolearn_core_sm_89_identical", environ={})
        assert Path(place2).parent == tmp_path / "tmp-of-user" and present(place2, members2) == NATIVE
        assert os.stat(tmp_path / "tmp-of-user").st_mode & 0o777 == 0o700
        assert P.place_of(str(lib2), "mojolearn_core_sm_89_identical", environ={}) == place2
        # PLANTED: a cache that cannot be written gives way to the temporary directory too
        (tmp_path / "ro").mkdir()
        os.chmod(tmp_path / "ro", 0o555)
        monkeypatch.setattr(P, "user_cache", lambda: str(tmp_path / "ro" / "cache"))
        place3 = P.place_of(str(lib2), "mojolearn_core_sm_80_identical", environ={})
        assert Path(place3) == Path(place2) and present(place3, members2) == NATIVE | IDENTICAL
        # PLANTED: a temporary directory others can write is never loaded from: refused naming the remedy
        third = tmp_path / "third"
        lib3, _m, _d = install(third)
        os.chmod(lib3, 0o555)
        (tmp_path / "shared-tmp").mkdir()
        os.chmod(tmp_path / "shared-tmp", 0o777)
        monkeypatch.setattr(P, "temp_cache", lambda: str(tmp_path / "shared-tmp"))
        with pytest.raises(P.PackedLibraryError) as e:
            P.place_of(str(lib3), "mojolearn_core_sm_80_identical", environ={})
        assert P.ENV_DIR in str(e.value) and "mojolearn unpack" in str(e.value) and str(lib3) in str(e.value)
        # PLANTED: the place the variable names cannot be written: refused naming it (the only place tried)
        with pytest.raises(P.PackedLibraryError) as e:
            P.place_of(str(lib3), "mojolearn_core_sm_80_identical", environ={P.ENV_DIR: str(tmp_path / "ro" / "x")})
        assert str(tmp_path / "ro") in str(e.value) and P.ENV_DIR in str(e.value)
    finally:
        for d in (lib, tmp_path / "other/site/mojolearn/lib", tmp_path / "third/site/mojolearn/lib", tmp_path / "ro"):
            if d.exists():
                os.chmod(d, 0o755)


def test_the_user_cache_is_none_without_a_home_directory(P, monkeypatch):
    real = _load("packed_real_places", PACKED_PY)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setattr(real.os.path, "expanduser", lambda p: p)       # `~` does not resolve: no home directory
    assert real.user_cache() is None
    assert os.path.isabs(real.temp_cache()) and os.path.basename(real.temp_cache()).startswith("mojolearn-")


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only directory")
def test_planted_a_home_that_is_no_directory_gives_way_to_the_temporary_directory(tmp_path, P, monkeypatch):
    """(audit w521a) A service user's HOME of /dev/null: making the cache directory fails with ENOTDIR, which is a place
    that cannot be written like any other, never a refusal of the import."""
    lib, members, _d = install(tmp_path)
    os.chmod(lib, 0o555)
    try:
        (tmp_path / "nohome").write_text("a file where a home directory would be")
        monkeypatch.setattr(P, "user_cache", lambda: str(tmp_path / "nohome" / ".cache" / "mojolearn"))
        place = P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
        assert Path(place).parent == tmp_path / "tmp-of-user" and present(place, members) == IDENTICAL
    finally:
        os.chmod(lib, 0o755)


def test_planted_a_truncated_archive_is_refused_and_leaves_nothing_trusted(tmp_path, P):
    lib, members, data = install(tmp_path)
    (lib / ARCHIVE).write_bytes(data[:-200])
    with pytest.raises(P.PackedLibraryError, match="not the archive this package was released with") as e:
        P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
    assert "pip install --force-reinstall --no-deps mojolearn-nvidia" in str(e.value)
    assert present(lib, members) == set() and leftovers(lib) == [] and markers(lib) == []


def test_planted_a_changed_member_is_refused_and_never_visible(tmp_path, P):
    lib, members, _d = install(tmp_path)
    # an archive whose IUNIT differs from what columns.json names, with the archive's own digest made to match (so the
    # member's own check is the one that catches it)
    changed = dict(members, **{IUNIT: members[IUNIT][:-1] + b"X"})
    bad = PS.write_archive(changed)
    (lib / ARCHIVE).write_bytes(bad)
    doc = json.loads((lib / "columns.json").read_text())
    doc["packs"][0].update(sha256=PS.sha256_bytes(bad), size=len(bad))
    (lib / "columns.json").write_text(json.dumps(doc))
    with pytest.raises(P.PackedLibraryError, match="its member %s is not the bytes" % IUNIT):
        P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
    assert not (lib / IUNIT).exists() and leftovers(lib) == [] and markers(lib) == []
    # the set whose members are what columns.json names still unpacks from the same archive
    assert P.place_of(str(lib), "mojolearn_core_sm_89_identical", environ={}) == str(lib)


def test_planted_an_older_versions_leftovers_are_never_loaded_and_its_cache_directory_is_removed(tmp_path, P):
    lib, members, _d = install(tmp_path, members=members_of(b"9.9.8"), record=False)
    old = P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
    assert (lib / IFRONT).read_bytes() == members[IFRONT]
    given = {P.ENV_DIR: str(tmp_path / "unpacked")}
    old_dir = P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ=given)
    # an upgrade that left the older files (no RECORD: pip did not remove them): the new archive and columns.json
    new = members_of(b"9.9.9")
    data = PS.write_archive(new)
    (lib / ARCHIVE).write_bytes(data)
    doc = json.loads((lib / "columns.json").read_text())
    doc["packs"] = [PS.manifest(ARCHIVE, data, new)]
    (lib / "columns.json").write_text(json.dumps(doc))
    assert P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={}) == old == str(lib)
    assert {n: (lib / n).read_bytes() for n in IDENTICAL} == {n: new[n] for n in IDENTICAL}
    # the cache: each digest its own directory, and the older version's is removed when the new one is written
    first = P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ=given)
    assert first != old_dir and (Path(first) / IFRONT).read_bytes() == new[IFRONT]
    assert P.archive_directory(str(lib), ARCHIVE, doc["packs"][0]) == Path(first).name
    assert not Path(old_dir).exists() and [n for n in os.listdir(tmp_path / "unpacked") if not n.startswith(".")] == [
        Path(first).name]


def test_planted_no_lzma_no_room_and_a_full_disk_are_refused_in_words(tmp_path, P, monkeypatch):
    lib, members, _d = install(tmp_path)

    def again():
        monkeypatch.undo()
        monkeypatch.setattr(P, "user_cache", lambda: str(tmp_path / "cache"))
        monkeypatch.setattr(P, "temp_cache", lambda: str(tmp_path / "tmp-of-user"))
    monkeypatch.setattr(P, "lzma", None)
    with pytest.raises(P.PackedLibraryError, match="no lzma module") as e:
        P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
    assert "mojolearn unpack" in str(e.value) and "MOJOLEARN_VENDOR=cpu" in str(e.value)
    # a refused unpack leaves nothing pip keeps: its lock file is already in the wheel's RECORD
    record = (tmp_path / "site/mojolearn_nvidia-9.9.9.dist-info/RECORD").read_text()
    assert "mojolearn/lib/.%s.lock,," % ARCHIVE in record and ".unpacked" not in record
    again()

    class Usage:
        free = 1024
    monkeypatch.setattr(P.shutil, "disk_usage", lambda _p: Usage())
    with pytest.raises(P.PackedLibraryError, match="no room to unpack") as e:
        P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
    assert str(lib) in str(e.value) and P.ENV_DIR in str(e.value)
    again()

    def full(_fd):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(P.os, "fsync", full)
    with pytest.raises(P.PackedLibraryError, match="no room to unpack"):
        P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={})
    again()
    assert leftovers(lib) == [] and present(lib, members) == set()


CHILD = r"""
import importlib.util, os, signal, sys
spec = importlib.util.spec_from_file_location("packed_child", sys.argv[1])
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.user_cache = lambda: sys.argv[3]
P.temp_cache = lambda: sys.argv[3] + "-tmp"
how = sys.argv[4]
if how == "kill-mid-member":
    os.fsync = lambda fd: os.kill(os.getpid(), signal.SIGKILL)
elif how == "kill-before-marker":
    P._write_marker = lambda *a: os.kill(os.getpid(), signal.SIGKILL)
print(P.place_of(sys.argv[2], "mojolearn_core_sm_80_identical", environ={}))
"""


def _child(lib, cache, how):
    return subprocess.Popen([sys.executable, "-I", "-c", CHILD, str(PACKED_PY), str(lib), str(cache), how],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_two_processes_at_once_unpack_one_set(tmp_path):
    big = members_of()
    big.update({IFRONT: os.urandom(1 << 20) * 6, IUNIT: os.urandom(1 << 20) * 6})
    lib, members, _d = install(tmp_path, members=big)
    kids = [_child(lib, tmp_path / "cache", "plain") for _ in range(2)]
    outs = [k.communicate(timeout=300) for k in kids]
    assert [k.returncode for k in kids] == [0, 0], [o[1][-400:] for o in outs]
    assert {o[0].strip() for o in outs} == {str(lib)}
    assert {n: (lib / n).read_bytes() for n in IDENTICAL} == {n: members[n] for n in IDENTICAL}
    assert leftovers(lib) == [] and len(markers(lib)) == 1


@pytest.mark.parametrize("how", ["kill-mid-member", "kill-before-marker"])
def test_planted_a_killed_unpack_leaves_nothing_that_is_trusted(tmp_path, P, how):
    lib, members, _d = install(tmp_path)
    kid = _child(lib, tmp_path / "cache", how)
    kid.communicate(timeout=300)
    assert kid.returncode == -signal.SIGKILL
    assert markers(lib) == []   # never trusted: no marker
    # the next use (holding the lock) removes what the killed one left and unpacks again
    assert P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={}) == str(lib)
    assert {n: (lib / n).read_bytes() for n in IDENTICAL} == {n: members[n] for n in IDENTICAL}
    assert leftovers(lib) == []


def test_unpack_ahead_of_time_every_set_or_the_libraries_named_and_check(tmp_path, P, monkeypatch):
    monkeypatch.delenv("MOJOLEARN_UNPACK_DIR", raising=False)
    lib, members, _d = install(tmp_path)
    # only the libraries named, with what they need
    assert P.unpack_all(str(lib), check=True, libraries=["mojolearn_core_sm_89_identical"]) == [
        (ARCHIVE, str(lib), ["sm_89_identical"], [])]
    assert present(lib, members) == NATIVE
    with pytest.raises(P.PackedLibraryError, match="mojolearn_core_sm_61_identical is no packed library installed"):
        P.unpack_all(str(lib), libraries=["mojolearn_core_sm_61_identical"])
    # every set
    assert P.unpack_all(str(lib), check=True) == [(ARCHIVE, str(lib), list(SETS), [])]
    assert present(lib, members) == set(members)
    # PLANTED: an unpacked file changed after its marker: the check names it
    (lib / UNIT).write_bytes(b"changed")
    assert P.unpack_all(str(lib), check=True)[0][3] == ["%s is not the bytes columns.json names" % (lib / UNIT)]
    # the console script's command, loading this file by its path
    D = _load("diagnostics_for_packed", ROOT / "python_capi/mojolearn_diagnostics.py")
    args = D.build_parser().parse_args(["unpack", "--dir", str(tmp_path / "d"), "--check", "--library",
                                        "mojolearn_core_sm_80_fast"])
    assert args.handler is D.command_unpack and args.check and args.dir == str(tmp_path / "d")
    assert args.library == ["mojolearn_core_sm_80_fast"]
    with pytest.raises(SystemExit):
        D.build_parser().parse_args(["unpack-fast"])   # the old name is gone: one command
