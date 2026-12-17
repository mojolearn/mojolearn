# SPDX-License-Identifier: Apache-2.0
"""THE PACKED SETS (tools/ops/packed_sets.py, Andrew 2026-12-17: "lets pack fast better"): the `fast` sets of the NVIDIA
and macOS wheels travel as one xz archive, packed by tools/ops/capi_wheel.py, audited from its members, unpacked by
tools/release_core_columns.py and the native archives, and unpacked by the Python adapter at the first use of a packed
library (python_capi/mojolearn_capi/_packed.py).

Small stand-in libraries (bytes, never loaded), no GPU, no compiler: they run on the laptop. Each case works in its own
temporary directory, so the cases run in parallel under pytest -n; the two cases with real processes (two unpacks at
once, a killed unpack) start their own children.

The planted faults: two processes at once, a truncated archive, a changed member, a read-only directory (and a
read-only cache), a killed unpack (mid-member and before the marker), an older version's leftovers, no lzma, no room,
a set shipped unpacked, an archive of a set that is not packed, columns.json that does not name the archive's bytes.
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

ARCHIVE = "libmojolearn_core_sm_80_fast.tar.xz"
FRONT = "libmojolearn_core_sm_80_fast.so"
UNIT = "libmojolearn_unit_linear_sm_80_fast.so"
OTHERS = ("libmojolearn_core.so", "libmojolearn_core_sm_80_identical.so", "libKGENCompilerRTShared.so")
META = {"description": "Machine learning in Mojo.", "requires-python": ">=3.10", "authors": [{"name": "A"}],
        "license": {"text": "Apache-2.0"}, "urls": {}, "classifiers": []}
TAG = W.PLATFORM_TAG["linux"]


@pytest.fixture
def P(tmp_path, monkeypatch):
    """The adapter's _packed module, loaded by its path (as `mojolearn unpack-fast` loads it), its per-user cache in
    this case's directory."""
    module = _load("packed_tested_%d" % id(tmp_path), PACKED_PY)
    monkeypatch.setattr(module, "user_cache", lambda: str(tmp_path / "cache"))
    return module


def members_of(version=b"9.9.9"):
    """A stand-in set: a front and a unit that share most of their bytes (as the real units do)."""
    shared = bytes(range(256)) * 2048
    return {FRONT: b"\x7fELF front " + version + shared, UNIT: b"\x7fELF unit " + version + shared[::-1] + shared}


def _row(library, target, mode, packed=None):
    row = {"library": library, "file": "lib%s.so" % library, "project": "", "target": target,
           "vendor": "cpu" if target == "host" else "cuda", "numeric_mode": mode, "sha256": "-"}
    if packed:
        row["packed"] = packed
    return row


def install(tmp_path, members=None, record=True, name="site"):
    """A site-packages with mojolearn/lib/ as the wheels install it: the CPU, identical and runtime stand-ins, the
    fast set's archive, columns.json with its "packs" row, and (record) the RECORD of the wheel that carries the
    archive. Returns (lib, members, archive bytes)."""
    members = members or members_of()
    site = tmp_path / name
    lib = site / "mojolearn" / "lib"
    lib.mkdir(parents=True)
    for other in OTHERS:
        (lib / other).write_bytes(b"\x7fELF " + other.encode())
    data = PS.write_archive(members)
    (lib / ARCHIVE).write_bytes(data)
    rows = [_row("mojolearn_core", "host", "identical"), _row("mojolearn_core_sm_80_identical", "sm_80", "identical"),
            _row("mojolearn_core_sm_80_fast", "sm_80", "fast", ARCHIVE)]
    (lib / "columns.json").write_text(W.columns_text("9.9.9", "linux", rows, [PS.manifest(ARCHIVE, data, members)]))
    if record:
        dist = site / "mojolearn_nvidia-9.9.9.dist-info"
        dist.mkdir()
        (dist / "RECORD").write_text("mojolearn/lib/%s,%s,%d\nmojolearn_nvidia-9.9.9.dist-info/RECORD,,\n"
                                     % (ARCHIVE, W.record_hash(data), len(data)))
    return lib, members, data


def leftovers(directory):
    return sorted(n for n in os.listdir(directory) if ".part-" in n or ".tmp-" in n)


# ---------------------------------------------------------------- the archive (tools/ops/packed_sets.py)

def test_the_archive_is_deterministic_and_reads_back_its_members():
    members = members_of()
    a, b = PS.write_archive(members), PS.write_archive(dict(reversed(list(members.items()))))
    assert a == b and a[:6] == b"\xfd7zXZ\x00"
    assert PS.read_archive(a) == sorted(members.items())
    # the shared bytes are what the one stream finds: smaller than the members alone
    assert len(a) < min(len(v) for v in members.values())
    row = PS.manifest(ARCHIVE, a, members)
    assert row["target"] == "sm_80" and row["numeric_mode"] == "fast" and row["size"] == len(a)
    assert row["members"] == [{"file": f, "sha256": PS.sha256_bytes(members[f]), "size": len(members[f])}
                              for f in sorted(members)]
    assert PS.expand({ARCHIVE: a, "columns.json": b"{}"}) == dict(members, **{"columns.json": b"{}"})


def test_planted_an_archive_the_writer_never_makes_is_refused():
    import io
    import lzma
    import tarfile
    # PLANTED: a truncated archive
    data = PS.write_archive(members_of())
    with pytest.raises(ValueError, match="not a complete xz stream"):
        PS.read_archive(data[:-64])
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


def test_the_list_packs_nvidias_and_apples_fast_sets_only():
    assert PS.packed("linux") == [("sm_80", "fast")] and PS.packed("macos") == [("metal", "fast")]
    assert not PS.is_packed("linux", "gfx942", "fast") and not PS.is_packed("linux", "sm_80", "identical")
    assert PS.archive_name("sm_80", "fast") == ARCHIVE and PS.ARCHIVE_RE.match(ARCHIVE)
    assert not (W.LIB_RE.match(ARCHIVE) or W.UNIT_RE.match(ARCHIVE)) and not W.executable("mojolearn/lib/" + ARCHIVE)


# ---------------------------------------------------------------- pack and audit (tools/ops/capi_wheel.py)

def _per_project(members):
    lib = W.LIBDIR + "/"
    return {"mojolearn-core": ("core", {lib + "libmojolearn_core.so": b"\x7fELF cpu"}),
            "mojolearn-nvidia": ("nvidia", dict({lib + n: b for n, b in members.items()},
                                                **{lib + "libmojolearn_core_sm_89_identical.so": b"\x7fELF 89"}))}


def test_pack_puts_the_fast_set_in_one_archive_of_its_final_bytes():
    members = members_of()
    made = W.pack_sets("linux", _per_project(members))
    assert [(p, n, sorted(m)) for p, n, _d, m, _r in made] == [("mojolearn-nvidia", ARCHIVE, sorted(members))]
    assert made[0][2] == W.pack_sets("linux", _per_project(members))[0][2]   # the same input, the same bytes
    assert PS.read_archive(made[0][2]) == sorted(members.items())
    # the identical libraries and the macOS list do not take the Linux set
    assert W.pack_sets("macos", _per_project(members)) == []


def test_the_columns_file_lists_the_archive_and_keeps_one_column_per_line():
    members = members_of()
    data = PS.write_archive(members)
    rows = [_row("mojolearn_core", "host", "identical"), _row("mojolearn_core_sm_80_fast", "sm_80", "fast", ARCHIVE)]
    text = W.columns_text("9.9.9", "linux", rows, [PS.manifest(ARCHIVE, data, members)])
    doc = json.loads(text)
    assert doc["packs"][0]["archive"] == ARCHIVE and len(doc["packs"][0]["members"]) == 2
    # the selector reads a column from a line holding library, file, target, vendor and numeric_mode: only the columns
    columnar = [ln for ln in text.splitlines() if all('"%s": "' % k in ln
                                                       for k in ("library", "file", "target", "vendor", "numeric_mode"))]
    assert len(columnar) == 2 and '"packed": "%s"' % ARCHIVE in columnar[1]
    assert W.columns_text("9.9.9", "linux", rows) == W.columns_text("9.9.9", "linux", rows, [])


def _wheels(tmp_path, members, nvidia_extra=None, columns_rows=None, packs=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    data = PS.write_archive(members)
    rows = columns_rows or [_row("mojolearn_core", "host", "identical"),
                            _row("mojolearn_core_sm_80_fast", "sm_80", "fast", ARCHIVE)]
    columns = W.columns_text("9.9.9", "linux", rows, packs if packs is not None else [PS.manifest(ARCHIVE, data, members)])
    core = W.write_wheel(tmp_path, "mojolearn-core", "9.9.9", TAG, {
        "mojolearn/lib/libmojolearn_core.so": b"\x7fELF cpu", "mojolearn/lib/columns.json": columns.encode()},
        W.metadata("mojolearn-core", "9.9.9", "core", META, [], {}), "")
    files = {"mojolearn/lib/" + ARCHIVE: data}
    files.update(nvidia_extra or {})
    nvidia = W.write_wheel(tmp_path, "mojolearn-nvidia", "9.9.9", TAG, files,
                           W.metadata("mojolearn-nvidia", "9.9.9", "nvidia", META, ["mojolearn-core==9.9.9"], {}), "")
    return core, nvidia, data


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


def test_planted_the_audit_refuses_what_columns_json_does_not_name(tmp_path):
    members = members_of()
    # PLANTED: columns.json names another member's bytes
    wrong = PS.manifest(ARCHIVE, PS.write_archive(members), dict(members, **{UNIT: b"other"}))
    core, nvidia, _d = _wheels(tmp_path / "a", members, packs=[wrong])
    _p, _i, packs = _pack_audit(core, nvidia)
    assert any("sha256 or size of %s in %s is not its bytes" % (UNIT, ARCHIVE) in p for p in packs)
    # PLANTED: no "packs" row for a shipped archive, and the front's row says nothing of its archive
    core, nvidia, _d = _wheels(tmp_path / "b", members, packs=[],
                               columns_rows=[_row("mojolearn_core", "host", "identical"),
                                             _row("mojolearn_core_sm_80_fast", "sm_80", "fast")])
    _p, _i, packs = _pack_audit(core, nvidia)
    assert any("has no row for it under packs" in p for p in packs)
    assert any("the column %s says packed in nothing, it ships in %s" % (FRONT, ARCHIVE) in p for p in packs)
    # PLANTED: the packed set's front also shipped unpacked beside its archive
    core, nvidia, _d = _wheels(tmp_path / "c", members, nvidia_extra={"mojolearn/lib/" + FRONT: members[FRONT]})
    problems, _i, _packs = _pack_audit(core, nvidia)
    assert any("also carries unpacked" in p for p in problems)


def test_planted_a_packed_set_shipped_unpacked_and_an_archive_of_another_set_are_refused(tmp_path):
    members = members_of()
    # PLANTED: the sm_80 fast set as plain members (the list packs it)
    shipped = dict(members)
    doc = {"columns": [_row("mojolearn_core_sm_80_fast", "sm_80", "fast")], "packs": []}
    assert any("%s ships unpacked; its set is packed" % FRONT in p for p in W.pack_problems("linux", doc, {}, shipped))
    # PLANTED: an AMD fast archive (the list does not pack it), in the AMD wheel
    amd_members = {"libmojolearn_core_gfx942_fast.so": b"\x7fELF amd"}
    tmp_path.mkdir(exist_ok=True)
    amd = W.write_wheel(tmp_path, "mojolearn-amd", "9.9.9", TAG,
                        {"mojolearn/lib/libmojolearn_core_gfx942_fast.tar.xz": PS.write_archive(amd_members)},
                        W.metadata("mojolearn-amd", "9.9.9", "amd", META, ["mojolearn-core==9.9.9"], {}), "")
    problems, _info = W.audit_one(amd, "9.9.9")
    assert any("is the archive of a set that is not packed" in p for p in problems)
    # PLANTED: a truncated archive in the wheel
    (tmp_path / "t").mkdir()
    cut = W.write_wheel(tmp_path / "t", "mojolearn-nvidia", "9.9.9", TAG,
                        {"mojolearn/lib/" + ARCHIVE: PS.write_archive(members)[:-100]},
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
    # the native archive of the vendor wheel: the members, never the archive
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

def test_an_identical_library_never_touches_the_packed_sets(tmp_path, P, monkeypatch):
    lib, _m, _d = install(tmp_path)
    monkeypatch.setattr(P, "pack_rows", lambda *_a: (_ for _ in ()).throw(AssertionError("columns.json was read")))
    assert P.place_of(str(lib), "mojolearn_core_sm_80_identical", environ={}) == str(lib)
    assert P.place_of(str(lib), "mojolearn_core", environ={}) == str(lib)
    assert not [n for n in os.listdir(lib) if n.startswith(".")]


def test_the_first_use_unpacks_beside_the_libraries_and_the_second_only_checks(tmp_path, P, monkeypatch):
    lib, members, _d = install(tmp_path)
    assert P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={}) == str(lib)
    assert {n: (lib / n).read_bytes() for n in members} == members
    assert all(os.stat(lib / n).st_mode & 0o777 == 0o755 for n in members) and leftovers(lib) == []
    # pip uninstall removes what was written: the members, the marker and the lock are in the wheel's RECORD
    record = (tmp_path / "site/mojolearn_nvidia-9.9.9.dist-info/RECORD").read_text().splitlines()
    names = {ln.split(",")[0] for ln in record}
    assert {"mojolearn/lib/" + n for n in members} <= names
    assert any(n.endswith(".unpacked") for n in names) and "mojolearn/lib/.%s.lock" % ARCHIVE in names
    digests = {ln.split(",")[0]: ln.split(",")[1] for ln in record}
    assert all(digests["mojolearn/lib/" + n] == W.record_hash(b) for n, b in members.items())
    # the second use reads no archive and writes nothing
    monkeypatch.setattr(P, "_extract", lambda *_a: (_ for _ in ()).throw(AssertionError("unpacked again")))
    assert P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={}) == str(lib)
    assert (tmp_path / "site/mojolearn_nvidia-9.9.9.dist-info/RECORD").read_text().splitlines() == record


def test_the_place_named_by_the_variable_holds_the_set_and_links_to_its_neighbours(tmp_path, P):
    lib, members, data = install(tmp_path)
    given = tmp_path / "fast"
    place = P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={P.ENV_DIR: str(given)})
    assert Path(place).parent == given and Path(place).name.startswith(ARCHIVE + "-" + PS.sha256_bytes(data)[:20])
    assert {n: (Path(place) / n).read_bytes() for n in members} == members
    for other in OTHERS + ("columns.json",):
        assert os.path.islink(Path(place) / other) and (Path(place) / other).read_bytes() == (lib / other).read_bytes()
    assert not (Path(place) / ARCHIVE).exists() and not [n for n in members if (lib / n).exists()]
    assert leftovers(given) == []


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only directory")
def test_planted_a_read_only_lib_goes_to_the_per_user_cache_and_a_read_only_cache_is_refused(tmp_path, P):
    lib, members, _d = install(tmp_path)
    os.chmod(lib, 0o555)
    try:
        place = P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={})
        assert Path(place).parent == tmp_path / "cache"
        assert {n: (Path(place) / n).read_bytes() for n in members} == members
        assert os.path.islink(Path(place) / "libmojolearn_core.so")
        # the second use: the cache's marker, nothing written
        assert P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={}) == place
        # PLANTED: the cache cannot be written either: refused naming the place and the remedy
        other = tmp_path / "other"
        lib2, _m, _d = install(other)
        os.chmod(lib2, 0o555)
        (tmp_path / "ro").mkdir()
        os.chmod(tmp_path / "ro", 0o555)
        with pytest.raises(P.PackedLibraryError) as e:
            P.place_of(str(lib2), "mojolearn_core_sm_80_fast", environ={P.ENV_DIR: str(tmp_path / "ro" / "x")})
        assert str(tmp_path / "ro") in str(e.value) and P.ENV_DIR in str(e.value)
    finally:
        for d in (lib, tmp_path / "other/site/mojolearn/lib", tmp_path / "ro"):
            if d.exists():
                os.chmod(d, 0o755)


def test_planted_a_truncated_archive_is_refused_and_leaves_nothing_trusted(tmp_path, P):
    lib, members, data = install(tmp_path)
    (lib / ARCHIVE).write_bytes(data[:-200])
    with pytest.raises(P.PackedLibraryError, match="not the archive this package was released with") as e:
        P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={})
    assert "pip install --force-reinstall" in str(e.value)
    assert not [n for n in members if (lib / n).exists()] and leftovers(lib) == []
    assert not [n for n in os.listdir(lib) if n.endswith(".unpacked")]


def test_planted_a_changed_member_is_refused_and_never_visible(tmp_path, P):
    lib, members, _d = install(tmp_path)
    # an archive whose UNIT differs from what columns.json names, with the archive's own digest made to match (so the
    # member's own check is the one that catches it)
    changed = dict(members, **{UNIT: members[UNIT][:-1] + b"X"})
    bad = PS.write_archive(changed)
    (lib / ARCHIVE).write_bytes(bad)
    doc = json.loads((lib / "columns.json").read_text())
    doc["packs"][0].update(sha256=PS.sha256_bytes(bad), size=len(bad))
    (lib / "columns.json").write_text(json.dumps(doc))
    with pytest.raises(P.PackedLibraryError, match="its member %s is not the bytes" % UNIT):
        P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={})
    assert not (lib / UNIT).exists() and leftovers(lib) == []
    assert not [n for n in os.listdir(lib) if n.endswith(".unpacked")]


def test_planted_an_older_versions_leftovers_are_never_loaded(tmp_path, P):
    lib, members, _d = install(tmp_path, members=members_of(b"9.9.8"), record=False)
    old = P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={})
    assert (lib / FRONT).read_bytes() == members[FRONT]
    # an upgrade that left the older files (no RECORD: pip did not remove them): the new archive and columns.json
    new = members_of(b"9.9.9")
    data = PS.write_archive(new)
    (lib / ARCHIVE).write_bytes(data)
    doc = json.loads((lib / "columns.json").read_text())
    doc["packs"] = [PS.manifest(ARCHIVE, data, new)]
    (lib / "columns.json").write_text(json.dumps(doc))
    assert P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={}) == old == str(lib)
    assert {n: (lib / n).read_bytes() for n in new} == new
    # the cache: each digest its own directory
    given = {P.ENV_DIR: str(tmp_path / "fast")}
    first = P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ=given)
    assert (Path(first) / FRONT).read_bytes() == new[FRONT]
    assert P.set_directory(str(lib), ARCHIVE, doc["packs"][0]) == Path(first).name


def test_planted_no_lzma_no_room_and_a_full_disk_are_refused_in_words(tmp_path, P, monkeypatch):
    lib, members, _d = install(tmp_path)
    monkeypatch.setattr(P, "lzma", None)
    with pytest.raises(P.PackedLibraryError, match="no lzma module") as e:
        P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={})
    assert "unpack-fast" in str(e.value)
    # a refused unpack leaves nothing pip keeps: its lock file is already in the wheel's RECORD
    record = (tmp_path / "site/mojolearn_nvidia-9.9.9.dist-info/RECORD").read_text()
    assert "mojolearn/lib/.%s.lock,," % ARCHIVE in record and ".unpacked" not in record
    monkeypatch.undo()
    monkeypatch.setattr(P, "user_cache", lambda: str(tmp_path / "cache"))

    class Usage:
        free = 1024
    monkeypatch.setattr(P.shutil, "disk_usage", lambda _p: Usage())
    with pytest.raises(P.PackedLibraryError, match="no room to unpack") as e:
        P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={})
    assert str(lib) in str(e.value) and P.ENV_DIR in str(e.value)
    monkeypatch.undo()
    monkeypatch.setattr(P, "user_cache", lambda: str(tmp_path / "cache"))

    def full(_fd):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(P.os, "fsync", full)
    with pytest.raises(P.PackedLibraryError, match="no room to unpack"):
        P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={})
    monkeypatch.undo()
    assert leftovers(lib) == [] and not [n for n in members if (lib / n).exists()]


CHILD = r"""
import importlib.util, os, signal, sys
spec = importlib.util.spec_from_file_location("packed_child", sys.argv[1])
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.user_cache = lambda: sys.argv[3]
how = sys.argv[4]
if how == "kill-mid-member":
    os.fsync = lambda fd: os.kill(os.getpid(), signal.SIGKILL)
elif how == "kill-before-marker":
    P._write_marker = lambda *a: os.kill(os.getpid(), signal.SIGKILL)
print(P.place_of(sys.argv[2], "mojolearn_core_sm_80_fast", environ={}))
"""


def _child(lib, cache, how):
    return subprocess.Popen([sys.executable, "-I", "-c", CHILD, str(PACKED_PY), str(lib), str(cache), how],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def test_two_processes_at_once_unpack_one_set(tmp_path):
    big = {FRONT: os.urandom(1 << 20) * 6, UNIT: os.urandom(1 << 20) * 6}
    lib, members, _d = install(tmp_path, members=big)
    kids = [_child(lib, tmp_path / "cache", "plain") for _ in range(2)]
    outs = [k.communicate(timeout=300) for k in kids]
    assert [k.returncode for k in kids] == [0, 0], [o[1][-400:] for o in outs]
    assert {o[0].strip() for o in outs} == {str(lib)}
    assert {n: (lib / n).read_bytes() for n in members} == members and leftovers(lib) == []
    assert len([n for n in os.listdir(lib) if n.endswith(".unpacked")]) == 1


@pytest.mark.parametrize("how", ["kill-mid-member", "kill-before-marker"])
def test_planted_a_killed_unpack_leaves_nothing_that_is_trusted(tmp_path, P, how):
    lib, members, _d = install(tmp_path)
    kid = _child(lib, tmp_path / "cache", how)
    kid.communicate(timeout=300)
    assert kid.returncode == -signal.SIGKILL
    assert not [n for n in os.listdir(lib) if n.endswith(".unpacked")]   # never trusted: no marker
    # the next use (holding the lock) removes what the killed one left and unpacks again
    assert P.place_of(str(lib), "mojolearn_core_sm_80_fast", environ={}) == str(lib)
    assert {n: (lib / n).read_bytes() for n in members} == members and leftovers(lib) == []


def test_unpack_ahead_of_time_and_check(tmp_path, P, monkeypatch):
    monkeypatch.delenv("MOJOLEARN_FAST_DIR", raising=False)
    lib, members, _d = install(tmp_path)
    rows = P.unpack_all(str(lib), check=True)
    assert rows == [(ARCHIVE, str(lib), [])]
    # PLANTED: an unpacked file changed after its marker: the check names it
    (lib / UNIT).write_bytes(b"changed")
    assert P.unpack_all(str(lib), check=True)[0][2] == ["%s is not the bytes columns.json names" % (lib / UNIT)]
    # the console script's command, loading this file by its path
    D = _load("diagnostics_for_packed", ROOT / "python_capi/mojolearn_diagnostics.py")
    args = D.build_parser().parse_args(["unpack-fast", "--dir", str(tmp_path / "d"), "--check"])
    assert args.handler is D.command_unpack_fast and args.check and args.dir == str(tmp_path / "d")
