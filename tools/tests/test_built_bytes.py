# SPDX-License-Identifier: Apache-2.0
"""THE BUILT BYTES AS A KEY (2026-12-16): tools/ops/built_bytes.py (the digest of a built library, the record of a
library directory, the merge of several units.json) and every key decision that reads it: the evidence table's
built-bytes cells, plan and update (tools/ops/verdict_table.py CARRIED BY BUILT BYTES), the release's column decision
(tools/release_changed.py), the keys file and the shipped keys (tools/ops/capi_split.py keys_document,
tools/ops/capi_wheel.py write_shipped_keys), the unit store's front record, and the count of running compiles the
libraries built side by side share (capi_split.py BoxLedger). Pure functions over bytes and small files made here: no
compiler, no build, no box."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "ops")]

import built_bytes as BB  # noqa: E402
import capi_split as cs  # noqa: E402
import release_changed as R  # noqa: E402
import unit_store as us  # noqa: E402
import verdict_table as VT  # noqa: E402

SHA, OLD = "a" * 40, "b" * 40
K1, K2, B1, B2 = "1" * 64, "2" * 64, "3" * 64, "4" * 64
WT1, WT2 = "/root/cpu-checks/wt/cpc1-0019", "/root/cpu-checks/wt/cpc1-0020"


def elf(text=b"CODE", build_id=b"\x11" * 20, worktree=WT1, stage="/tmp/capi_split_abcdefgh", tail=b""):
    """A small ELF64 little-endian image: a GNU build id note, then one section of `text`, the staging directory's path
    and the runtime search path under `worktree` (as a library the Mojo compiler links names them)."""
    note = struct.pack("<III", 4, len(build_id), 3) + b"GNU\0" + build_id + b"\0" * (-len(build_id) % 4) + tail
    body = text + b"\0" + stage.encode() + b"/core/x.mojo\0" + worktree.encode() + b"/.pixi/envs/default/lib\0"
    header = bytearray(64)
    header[:4], header[4], header[5] = b"\x7fELF", 2, 1
    struct.pack_into("<Q", header, 0x28, 64 + len(note) + len(body))
    struct.pack_into("<HH", header, 0x3A, 64, 2)

    def section(kind, off, size):
        return struct.pack("<IIQQQQIIQQ", 0, kind, 0, 0, off, size, 0, 0, 1, 0)
    return bytes(header) + note + body + section(7, 64, len(note)) + section(1, 64 + len(note), len(body))


def paths(worktree=WT1, stage="/tmp/capi_split_abcdefgh"):
    return {"stage": stage, "checkout": worktree, "toolchain": worktree + "/.pixi/envs/default"}


# ---------------------------------------------------------------------------------------- the digest
def test_two_builds_of_one_code_in_two_job_worktrees_have_one_digest_and_two_raw_hashes():
    a = elf(build_id=b"\x11" * 20, worktree=WT1, stage="/tmp/capi_split_abcdefgh")
    b = elf(build_id=b"\x22" * 20, worktree=WT2, stage="/tmp/capi_split_zyxwvuts")
    assert hashlib.sha256(a).hexdigest() != hashlib.sha256(b).hexdigest()
    da = BB.code_digest(a, paths(WT1, "/tmp/capi_split_abcdefgh"))
    db = BB.code_digest(b, paths(WT2, "/tmp/capi_split_zyxwvuts"))
    assert da == db and BB.usable(da) and da.startswith(BB.DIGEST_FORM + ":") and BB.same(da, db)


def test_one_byte_of_code_moves_the_digest():
    a = BB.code_digest(elf(text=b"CODE"), paths())
    assert BB.code_digest(elf(text=b"CODF"), paths()) != a
    # the build id is zeroed only: a library that differs in the id AND in a byte of code still differs
    assert BB.code_digest(elf(text=b"CODF", build_id=b"\x33" * 20), paths()) != a


def test_a_path_that_is_not_this_builds_own_is_never_read_as_a_fixed_word():
    a = elf(worktree=WT1)
    b = elf(worktree=WT2)
    # each build's digest is read with ITS OWN paths; with the other build's (or none) the worktree bytes stay
    assert BB.code_digest(a, paths(WT1)) != BB.code_digest(b, paths(WT1))
    assert BB.code_digest(a) != BB.code_digest(b)
    # a path too short to be a build's, or not absolute, replaces nothing
    assert BB.clean_paths({"x": "/tmp", "y": "relative/path/long", "z": ""}) == []
    assert BB.clean_paths({"b": "/a/long/path/", "a": "/a/long/path", "c": "/a/long/path/deeper"}) == [
        ("c", b"/a/long/path/deeper"), ("a", b"/a/long/path")]


def test_paths_of_another_length_move_the_digest_and_the_rows_run():
    # (as a real link does: the string table and every offset after it move, here the section header table's offset)
    short = elf(worktree="/root/cpu-checks/wt/c-1")
    assert BB.code_digest(short, paths("/root/cpu-checks/wt/c-1")) != BB.code_digest(elf(worktree=WT1), paths(WT1))


def test_the_build_id_is_zeroed_only_in_a_note_section_that_parses_to_its_end():
    assert len(BB.build_id_spans(elf())) == 1
    a, b = elf(build_id=b"\x11" * 20, tail=b"\x01\x02"), elf(build_id=b"\x22" * 20, tail=b"\x01\x02")
    assert BB.build_id_spans(a) == [] and BB.code_digest(a, paths()) != BB.code_digest(b, paths())
    assert BB.build_id_spans(b"not an ELF file at all, long enough to be read as one" * 2) == []
    # a file that is no ELF is still hashed, with its build's paths read as words
    assert BB.code_digest(b"MACHO " + WT1.encode(), paths(WT1)) == BB.code_digest(b"MACHO " + WT2.encode(), paths(WT2))


def test_a_path_is_never_confused_with_data_that_reads_like_its_label():
    # (the first form wrote the text <checkout> over the path in the bytes: these two libraries had one digest)
    own = {"checkout": WT1}
    with_path = b"\x7fXYZ code " + WT1.encode() + b" tail"
    with_text = b"\x7fXYZ code <checkout> tail"
    assert BB.code_digest(with_path, own) != BB.code_digest(with_text, own)
    # nor with data that holds the very bytes the hash is fed for a path occurrence
    forged = b"x" + b"P" + struct.pack("<Q", 8) + b"checkout" + b"B" + struct.pack("<Q", 1) + b"y"
    assert BB.code_digest(forged, own) != BB.code_digest(b"x" + WT1.encode() + b"y", own)
    # where the path stands matters: the same bytes around it, one byte moved across it
    assert BB.code_digest(b"ab" + WT1.encode(), own) != BB.code_digest(b"a" + WT1.encode() + b"b", own)
    # a digest of the first form is never equal to one of this form
    assert BB.DIGEST_FORM == "v2" and not BB.usable("v1:" + "a" * 64)


def test_path_strings_in_the_data_that_are_not_the_builds_own_stay_in_the_digest():
    # two libraries of ONE build (the same paths) whose data name two other directories of one length
    a = elf(text=b"open /root/cpu-checks/wt/cpc1-0031/x")
    b = elf(text=b"open /root/cpu-checks/wt/cpc1-0032/x")
    assert len(a) == len(b) and BB.code_digest(a, paths()) != BB.code_digest(b, paths())
    # a library built in job 0019 whose DATA names job 0020's worktree is not the library built in job 0020, where
    # that same string is the build's own path (the two files differ only in their runtime search path)
    a = elf(text=b"data " + WT2.encode(), worktree=WT1)
    b = elf(text=b"data " + WT2.encode(), worktree=WT2)
    assert len(a) == len(b) and BB.code_digest(a, paths(WT1)) != BB.code_digest(b, paths(WT2))
    # each one's own worktree in its data is the one case read alike: the path the build itself wrote
    a = elf(text=b"data " + WT1.encode(), worktree=WT1)
    b = elf(text=b"data " + WT2.encode(), worktree=WT2)
    assert BB.code_digest(a, paths(WT1)) == BB.code_digest(b, paths(WT2))
    # the device code and the constant data are bytes of the file like any other: one byte of either moves the digest
    ptx = b"//\n// Generated by NVIDIA NVVM Compiler\n.version 8.4\n.target sm_89\nfma.rn.f32 %f1, %f2, %f3, %f4;\n"
    assert BB.code_digest(elf(text=ptx), paths()) != BB.code_digest(elf(text=ptx.replace(b"fma.rn", b"fma.rz")), paths())


def test_the_paths_are_read_once_left_to_right_the_longest_first():
    table = BB.clean_paths({"checkout": "/a/long/path", "toolchain": "/a/long/path/.pixi/envs/default"})
    data = b"1 /a/long/path/.pixi/envs/default/lib 2 /a/long/path/src 3 /a/long/pat"
    assert [(data[s:e], label) for s, e, label in BB.path_spans(data, table)] == [
        (b"/a/long/path/.pixi/envs/default", "toolchain"), (b"/a/long/path", "checkout")]
    assert BB.path_spans(b"nothing of the build here", table) == [] and BB.path_spans(data, []) == []
    # occurrences one after another, none skipped and none read twice
    twice = b"/a/long/path/a/long/path"
    assert [(s, e) for s, e, _ in BB.path_spans(twice, table)] == [(0, 12), (12, 24)]


def _patched(image: bytes, at: int, fmt: str, value: int) -> bytes:
    buf = bytearray(image)
    struct.pack_into(fmt, buf, at, value)
    return bytes(buf)


def test_a_note_that_is_not_certainly_a_build_id_stays_in_the_digest():
    one, two = elf(build_id=b"\x11" * 20), elf(build_id=b"\x22" * 20)
    shoff = struct.unpack_from("<Q", one, 0x28)[0]           # the section headers; the note's is the first
    assert BB.code_digest(one, paths()) == BB.code_digest(two, paths())
    # an executable or a writable note section (its flags at +8), and a note section another section overlaps in the
    # file (the second header's offset, at +24, moved into the note)
    for at, fmt, value in ((shoff + 8, "<Q", BB.SHF_EXECINSTR), (shoff + 8, "<Q", BB.SHF_WRITE),
                           (shoff + 64 + 24, "<Q", 64 + 4)):
        a, b = _patched(one, at, fmt, value), _patched(two, at, fmt, value)
        assert BB.build_id_spans(a) == [] and BB.code_digest(a, paths()) != BB.code_digest(b, paths()), (at, value)
    # a descriptor longer than any build id
    a, b = elf(build_id=b"\x11" * 68), elf(build_id=b"\x22" * 68)
    assert BB.build_id_spans(a) == [] and BB.code_digest(a, paths()) != BB.code_digest(b, paths())


def test_an_absent_digest_equals_nothing():
    d = BB.code_digest(b"x")
    assert not BB.same(BB.NO_DIGEST, BB.NO_DIGEST) and not BB.same(None, None) and not BB.same("", "")
    assert not BB.same(d, "v0:" + d.split(":")[1]) and not BB.usable("v2:") and BB.same(d, d)
    assert BB.file_code_digest("/nonexistent/library.so") == BB.NO_DIGEST


def test_build_paths_name_the_stage_the_checkout_and_the_toolchain(tmp_path):
    got = BB.build_paths(tmp_path / "stage", tmp_path / "wt", mojo=str(tmp_path / "wt/.pixi/envs/default/bin/mojo"))
    assert got["stage"] == str(tmp_path / "stage") and got["checkout"] == str(tmp_path / "wt")
    assert got["toolchain"] == str(tmp_path / "wt/.pixi/envs/default")
    assert BB.build_paths(None, tmp_path / "wt", mojo="")["toolchain"] == str(tmp_path / "wt/.pixi/envs/default")


# ---------------------------------------------------------------------------------------- the directory's record
FRONT = "libmojolearn_core.so"


def library_dir(d: Path, code=None, drop=()):
    """A split library directory: the front, units alpha and beta, the helpers, units.json with each one's raw sha256
    and its build's digest."""
    d.mkdir(parents=True, exist_ok=True)
    code = code or {"front": "v2:" + "f" * 64, "alpha": "v2:" + "a" * 64, "beta": "v2:" + "b" * 64}
    files = {"front": FRONT, "alpha": "libmojolearn_unit_alpha.so", "beta": "libmojolearn_unit_beta.so"}
    for name, f in files.items():
        (d / f).write_bytes(("bytes of %s" % name).encode())
    (d / "libMojolearnMath.so").write_bytes(b"owned math")
    (d / "libmojolearn_select.so").write_bytes(b"library choice")
    (d / "libmojolearn_select.hostmath.json").write_text("{}")
    sha = {n: hashlib.sha256((d / f).read_bytes()).hexdigest() for n, f in files.items()}
    rows = [{"unit": u, "file": files[u], "front": FRONT, "sha256": sha[u], "code_sha256": code[u]}
            for u in ("alpha", "beta") if u not in drop]
    fronts = {FRONT: {"seams": {}, "sha256": sha["front"], "code_sha256": code["front"]}}
    (d / "units.json").write_text(json.dumps({"schema": BB.UNITS_SCHEMA, "fronts": fronts, "units": rows}))
    return d


def test_the_record_takes_a_digest_only_for_a_file_that_still_has_its_rows_bytes(tmp_path):
    d = library_dir(tmp_path / "lib")
    rec = BB.directory_record(d, FRONT, ["front", "alpha", "beta"], "host", "identical")
    assert rec["libraries"] == {"front": "v2:" + "f" * 64, "alpha": "v2:" + "a" * 64, "beta": "v2:" + "b" * 64}
    assert sorted(rec["helpers"]) == ["libMojolearnMath.so", "libmojolearn_select.so"]
    assert BB.read_record(BB.write_record(d, rec)) == rec and BB.read_record(d) == rec
    # a copy whose runtime directory was repointed (other bytes than its row's): no digest, the rows run
    (d / "libmojolearn_unit_alpha.so").write_bytes(b"repointed copy")
    again = BB.directory_record(d, FRONT, ["front", "alpha", "beta"])
    assert again["libraries"]["alpha"] == BB.NO_DIGEST and again["libraries"]["beta"] == rec["libraries"]["beta"]
    # a library the column must hold and the directory does not: no digest, never a smaller set
    assert BB.directory_record(library_dir(tmp_path / "lib2", drop=("beta",)), FRONT,
                               ["front", "alpha", "beta"])["libraries"]["beta"] == BB.NO_DIGEST
    # a build that recorded no digest (before this tooling)
    old = library_dir(tmp_path / "lib3", code={"front": "", "alpha": "v2:" + "a" * 64, "beta": "v2:" + "b" * 64})
    assert BB.directory_record(old, FRONT, ["front", "alpha", "beta"])["libraries"]["front"] == BB.NO_DIGEST
    assert BB.read_record(tmp_path / "nothing") is None


def test_a_rows_libraries_are_all_usable_or_the_row_has_no_bytes_key(tmp_path):
    rec = BB.directory_record(library_dir(tmp_path / "lib"), FRONT, ["front", "alpha", "beta"], "host", "identical")
    assert sorted(BB.digests_of(rec, "*")["libraries"]) == ["alpha", "beta", "front"]
    assert sorted(BB.digests_of(rec, "*units")["libraries"]) == ["alpha", "beta"]
    assert sorted(BB.digests_of(rec, ["front", "alpha"])["libraries"]) == ["alpha", "front"]
    broken = copy.deepcopy(rec)
    broken["libraries"]["beta"] = BB.NO_DIGEST
    assert BB.digests_of(broken, "*") is None and BB.digests_of(broken, "*units") is None
    assert BB.digests_of(broken, ["front", "alpha"]) is not None and BB.digests_of(broken, ["beta"]) is None
    assert BB.digests_of(rec, ["gamma"]) is None and BB.digests_of(None, "*") is None
    no_helper = copy.deepcopy(rec)
    no_helper["helpers"]["libMojolearnMath.so"] = BB.NO_DIGEST
    assert BB.digests_of(no_helper, ["front"]) is None


def test_the_units_json_of_libraries_built_side_by_side_merge_into_one():
    host = {"schema": BB.UNITS_SCHEMA, "fronts": {FRONT: {"seams": {"a": "s"}, "sha256": "h"}},
            "units": [{"unit": "a", "front": FRONT, "file": "libmojolearn_unit_a.so", "sha256": "1"}]}
    gpu_front = "libmojolearn_core_sm_89_identical.so"
    gpu = {"schema": BB.UNITS_SCHEMA, "fronts": {gpu_front: {"seams": {"a": "s"}, "sha256": "g"}},
           "units": [{"unit": "a", "front": gpu_front, "file": "libmojolearn_unit_a_sm_89_identical.so", "sha256": "2"}]}
    doc = BB.merge_units([host, gpu, {"schema": "something else", "units": [{"unit": "z"}]}, None])
    assert sorted(doc["fronts"]) == sorted([FRONT, gpu_front]) and len(doc["units"]) == 2
    assert json.loads(BB.units_text(doc)) == doc
    # a later document's row of the same front and unit replaces the earlier one
    again = BB.merge_units([host, {"schema": BB.UNITS_SCHEMA, "fronts": {}, "units": [dict(host["units"][0], sha256="9")]}])
    assert [r["sha256"] for r in again["units"]] == ["9"]
    assert json.loads(BB.units_text(BB.merge_units([]))) == {"schema": BB.UNITS_SCHEMA, "fronts": {}, "units": []}


# ---------------------------------------------------------------------------------------- the evidence table
def _row(kind, name, key, built="", verdict="passed"):
    row = dict(kind=kind, name=name, verdict=verdict, key=key, ran_sha=OLD, ran_date="2026-12-01", job="cpuchk-old",
               seconds="5", log="", detail="")
    if built:
        row[VT.BYTES_FIELD] = built
    return row


def _table(directory: Path, rows):
    VT.write_table(directory, {(r["kind"], r["name"]): r for r in rows}, sha=OLD, job="cpuchk-old")
    return directory


RECORD = {"schema": BB.RECORD_SCHEMA, "target": "host", "mode": "identical", "front": FRONT,
          "libraries": {"front": "v2:" + "f" * 64, "alpha": "v2:" + "a" * 64, "beta": "v2:" + "b" * 64},
          "helpers": {"libMojolearnMath.so": "m" * 64}}


def test_the_bytes_key_sits_in_the_tables_key_cell_and_the_columns_stay(tmp_path):
    table = _table(tmp_path / "t", [_row("adapter", "c", K1, B1), _row("native", "plain", K2)])
    text = (table / VT.TABLE).read_text()
    assert f"\t{K1}+{B1}\t" in text and f"\t{K2}\t" in text and text.splitlines()[1].split("\t") == list(VT.COLUMNS)
    _, rows = VT.read_table(table)
    assert rows[("adapter", "c")]["key"] == K1 and rows[("adapter", "c")][VT.BYTES_FIELD] == B1
    assert rows[("native", "plain")]["key"] == K2 and VT.BYTES_FIELD not in rows[("native", "plain")]
    # a cell whose tail is no bytes key is a key as it stands
    assert VT._key_cell({"key": K1, "bytes": "not a key"}) == K1 and VT._key_cell({"key": VT.NO_KEY, "bytes": B1}) == VT.NO_KEY


def test_the_keys_file_carries_each_rows_libraries_and_the_rest_of_its_key(tmp_path):
    rows = [("native", "tl", K1, ""), ("native", "tp", K2, "tree-hash fallback: x"), ("adapter", "c", VT.NO_KEY, "")]
    specs = {("native", "tl"): VT.bytes_spec("*", B1), ("adapter", "c"): VT.bytes_spec("*", B2),
             ("verify", "cpu/alpha"): VT.bytes_spec(["front", "beta", "alpha"], B2)}
    path = tmp_path / "keys.tsv"
    VT.write_keys(path, SHA, "main", rows, specs=specs)
    head, keys, notes = VT.read_keys(path)
    assert head["sha"] == SHA and keys == {(k, n): key for k, n, key, _ in rows}
    assert notes[("native", "tp")] == "tree-hash fallback: x"
    # a row without a key has no cell; a row without a spec has none
    assert VT.read_specs(path) == {("native", "tl"): "*|" + B1}
    assert VT.bytes_spec(["front", "beta", "alpha"], B2) == "alpha,beta,front|" + B2
    VT.write_keys(path, SHA, "main", rows)
    assert VT.read_specs(path) == {} and VT.read_keys(path)[1] == keys


def test_a_rows_bytes_key_moves_only_with_the_libraries_it_runs_in():
    specs = {("adapter", "c"): VT.bytes_spec("*", B1), ("native", "front_check"): VT.bytes_spec("*units", B1),
             ("verify", "cpu/alpha"): VT.bytes_spec(["front", "alpha"], B2), ("native", "odd"): "nonsense"}
    now = VT.bytes_keys(specs, RECORD)
    assert sorted(now) == [("adapter", "c"), ("native", "front_check"), ("verify", "cpu/alpha")]
    assert now[("adapter", "c")] != now[("native", "front_check")]          # other libraries, the same rest
    moved = copy.deepcopy(RECORD)
    moved["libraries"]["beta"] = "v2:" + "c" * 64                             # unit beta compiled to other code
    after = VT.bytes_keys(specs, moved)
    assert after[("adapter", "c")] != now[("adapter", "c")]
    assert after[("native", "front_check")] != now[("native", "front_check")]
    assert after[("verify", "cpu/alpha")] == now[("verify", "cpu/alpha")]    # alpha's lanes do not run in beta
    front = copy.deepcopy(RECORD)
    front["libraries"]["front"] = "v2:" + "e" * 64
    assert VT.bytes_keys(specs, front)[("native", "front_check")] == now[("native", "front_check")]
    assert VT.bytes_keys(specs, front)[("verify", "cpu/alpha")] != now[("verify", "cpu/alpha")]
    helper = copy.deepcopy(RECORD)
    helper["helpers"]["libMojolearnMath.so"] = "n" * 64
    assert all(VT.bytes_keys(specs, helper)[k] != now[k] for k in now)
    # the rest of the key (the row's own sources, the runner, a reference) moves it too
    assert VT.bytes_keys({("adapter", "c"): VT.bytes_spec("*", B2)}, RECORD)[("adapter", "c")] != now[("adapter", "c")]
    # a library without a digest: no bytes key for the rows that run in it
    gone = copy.deepcopy(RECORD)
    gone["libraries"]["beta"] = BB.NO_DIGEST
    assert sorted(VT.bytes_keys(specs, gone)) == [("verify", "cpu/alpha")] and VT.bytes_keys(specs, None) == {}


def test_the_plan_carries_a_passed_row_whose_key_moved_and_whose_bytes_did_not(tmp_path):
    table = _table(tmp_path / "t", [_row("adapter", "c", K1, B1)])
    _, rows = VT.read_table(table)
    keys = {("adapter", "c"): K2}
    # the first plan, before any build: by the key alone
    run, carried, counts = VT.plan(keys, rows, table)
    assert run["adapter"] == ["c"] and carried == [] and counts["stale"] == 1 and counts["by_bytes"] == 0
    # the second, with the built library's bytes
    run, carried, counts = VT.plan(keys, rows, table, bytes_now={("adapter", "c"): B1})
    assert run["adapter"] == [] and [r.get("by") for r in carried] == ["bytes"] and counts["by_bytes"] == 1
    assert counts["stale"] == 0
    # other bytes now; no bytes now; carry nothing (release --all)
    assert VT.plan(keys, rows, table, bytes_now={("adapter", "c"): B2})[0]["adapter"] == ["c"]
    assert VT.plan(keys, rows, table, bytes_now={})[0]["adapter"] == ["c"]
    assert VT.plan(keys, rows, table, everything=True, bytes_now={("adapter", "c"): B1})[0]["adapter"] == ["c"]


def test_a_row_with_no_recorded_bytes_or_a_failed_row_runs(tmp_path):
    table = _table(tmp_path / "t", [_row("adapter", "c", K1), _row("verify", "cpu/alpha", K1, B1, verdict="failed"),
                                    _row("verify", "cpu/beta", K1, B1, verdict="owed")])
    _, rows = VT.read_table(table)
    keys = {("adapter", "c"): K2, ("verify", "cpu/alpha"): K2, ("verify", "cpu/beta"): K2}
    now = {k: B1 for k in keys}
    run, carried, counts = VT.plan(keys, rows, table, units=True, bytes_now=now)
    assert run["adapter"] == ["c"] and run["verify"] == ["alpha", "beta"] and carried == [] and counts["by_bytes"] == 0


def test_a_verify_unit_that_runs_takes_the_c_runner_with_it_whatever_its_bytes(tmp_path):
    table = _table(tmp_path / "t", [_row("adapter", "c", K1, B1), _row("verify", "cpu/alpha", K1, B1),
                                    _row("verify", "cpu/beta", K1, B1)])
    _, rows = VT.read_table(table)
    keys = {("adapter", "c"): K2, ("verify", "cpu/alpha"): K2, ("verify", "cpu/beta"): K2}
    run, carried, counts = VT.plan(keys, rows, table, units=True,
                                   bytes_now={("adapter", "c"): B1, ("verify", "cpu/alpha"): B1, ("verify", "cpu/beta"): B2})
    assert run["verify"] == ["beta"] and run["adapter"] == ["c"] and counts["for_verify"] == 1
    assert [(r["kind"], r["name"]) for r in carried] == [("verify", "cpu/alpha")] and counts["by_bytes"] == 1


def test_a_native_check_is_carried_by_bytes_only_with_its_stored_result(tmp_path):
    table = _table(tmp_path / "t", [_row("native", "linked", K1, B1)])
    _, rows = VT.read_table(table)
    keys, now = {("native", "linked"): K2}, {("native", "linked"): B1}
    assert VT.plan(keys, rows, table, bytes_now=now)[0]["native"] == ["linked"]      # no result text beside the table
    (table / "logs" / "native").mkdir(parents=True)
    (table / "logs" / "native" / "linked.txt").write_text("check: linked\nrc: 0\n")
    run, carried, counts = VT.plan(keys, rows, table, bytes_now=now)
    assert run["native"] == [] and counts["by_bytes"] == 1 and carried[0]["ran_sha"] == OLD


def _run(directory: Path, adapters: dict):
    (directory / "adapters").mkdir(parents=True)
    lines = ["# adapters", "", "adapters: %d" % len(adapters), ""] + ["- %s: %s" % kv for kv in adapters.items()]
    (directory / "adapters" / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    return directory


# ---------------------------------------------------------------------------- CARRIED BY WHAT IT OPENED (lane w976a)
LIBS = {"front": "f" * 64, "alpha": "a" * 64, "beta": "b" * 64}


def test_the_key_by_what_a_check_opened_holds_those_libraries_and_no_other():
    front, linked = VT.bytes_spec("*units", B1), VT.bytes_spec("*", B1)
    one = VT.opened_key(front, "front,alpha", LIBS)
    assert one and one == VT.opened_key(front, "alpha", dict(LIBS, beta="0" * 64, front="0" * 64))
    assert one != VT.opened_key(front, "alpha", dict(LIBS, alpha="0" * 64))          # the library it opened moved
    assert one != VT.opened_key(VT.bytes_spec("*units", B2), "alpha", LIBS)            # its program, data or flags moved
    assert one != VT.opened_key(linked, "front,alpha", LIBS)
    assert VT.opened_key(linked, "front,alpha", dict(LIBS, front="0" * 64)) != VT.opened_key(linked, "front,alpha", LIBS)
    # nothing opened is a known answer for a unit-front check only; what is not known has no key
    assert VT.opened_key(front, "none", LIBS) and not VT.opened_key(linked, "none", LIBS)
    for cell, opened, libs in ((front, "", LIBS), (front, "alpha,gone", LIBS), (front, "alpha", {}), ("", "alpha", LIBS),
                               (VT.bytes_spec(["front", "alpha"], B1), "alpha", LIBS)):
        assert VT.opened_key(cell, opened, libs) == ""


def _opened_run(directory, results):
    for name, (rc, opened) in results.items():
        (directory / "native/results").mkdir(parents=True, exist_ok=True)
        (directory / "native/results" / (name + ".txt")).write_text(
            "check: %s\nrc: %d\nseconds: 3\n%s--- first error ---\nopened: beta\n" % (
                name, rc, "opened: %s\n" % opened if opened else ""))
    return directory


def test_an_isolated_edit_runs_only_the_checks_that_opened_the_library_it_rebuilt(tmp_path):
    table = tmp_path / "t"
    names = ("in_alpha", "in_beta", "unknown", "red")
    specs = {("native", n): VT.bytes_spec("*units", B1) for n in names}
    keys = {("native", n): K1 for n in names}
    run = _opened_run(tmp_path / "run", {"in_alpha": (0, "alpha"), "in_beta": (0, "front,alpha,beta"), "unknown": (0, ""),
                                         "red": (1, "alpha")})
    VT.update(table, keys, run, OLD, "cpuchk-old", specs=specs, libraries=LIBS)
    # the next commit: unit beta's code moved, so every check's key did (it holds every unit's key)
    now, after = {k: K2 for k in keys}, dict(LIBS, beta="0" * 64)
    opened = VT.opened_same(table, specs, after)
    # (a failed row's result says what it opened, and it is no pass: it always runs)
    assert ("native", "in_alpha") in opened and not opened & {("native", "in_beta"), ("native", "unknown")}
    _, rows = VT.read_table(table)
    plan, carried, counts = VT.plan(now, rows, table, opened=opened)
    assert plan["native"] == ["in_beta", "red", "unknown"] and counts["by_opened"] == 1
    assert [(r["name"], r["by"], r["ran_sha"]) for r in carried] == [("in_alpha", "opened", OLD)]
    assert VT.plan(now, rows, table)[0]["native"] == sorted(names)                       # without the record: all of them
    assert VT.plan(now, rows, table, everything=True, opened=opened)[0]["native"] == sorted(names)
    # the update brings the carried row to the commit's key, its last real run unchanged; the one that ran is new
    counts = {}
    ran = _opened_run(tmp_path / "run2", {"in_beta": (0, "alpha,beta")})
    VT.update(table, now, ran, SHA, "cpuchk-new", specs=specs, libraries=after, counts=counts)
    _, rows = VT.read_table(table)
    assert counts["kept_by_opened"] == 1
    assert (rows[("native", "in_alpha")]["key"], rows[("native", "in_alpha")]["ran_sha"]) == (K2, OLD)
    assert (rows[("native", "in_beta")]["key"], rows[("native", "in_beta")]["ran_sha"]) == (K2, SHA)
    assert rows[("native", "unknown")]["key"] == K1
    # alpha moves: both run; the check's own program moves (another rest): it runs whatever it opened
    assert VT.opened_same(table, specs, dict(after, alpha="0" * 64)) == set()
    moved = dict(specs, **{("native", "in_alpha"): VT.bytes_spec("*units", B2)})
    assert ("native", "in_alpha") not in VT.opened_same(table, moved, after)


def test_the_libraries_keys_lie_beside_the_keys_file(tmp_path):
    keys = tmp_path / "keys.tsv"
    assert VT.read_libraries(keys) == {}
    VT.libraries_file(keys).write_text(json.dumps(LIBS))
    assert VT.read_libraries(keys) == LIBS
    VT.libraries_file(keys).write_text("{ torn")
    assert VT.read_libraries(keys) == {}
    source = (ROOT / "tools/ops/verdict_table.py").read_text()
    assert "libraries_file(a.out).write_text(json.dumps(build" in source and "libraries=read_libraries(a.keys))" in source


def test_the_update_keeps_a_row_by_its_bytes_and_stores_the_bytes_of_what_ran(tmp_path):
    table = _table(tmp_path / "t", [_row("adapter", "c", K1, B1), _row("verify", "cpu/alpha", K1, B1),
                                    _row("verify", "cpu/beta", K1, B2), _row("verify", "cpu/gamma", K1)])
    keys = {("adapter", "c"): K2, ("verify", "cpu/alpha"): K2, ("verify", "cpu/beta"): K2, ("verify", "cpu/gamma"): K2}
    now = {k: B1 for k in keys}
    counts = {}
    n, total = VT.update(table, keys, tmp_path / "empty-run", SHA, "cpuchk-new", bytes_now=now, counts=counts)
    assert (n, total) == (0, 4) and counts == {"kept_by_bytes": 2}
    _, rows = VT.read_table(table)
    for name in ("c",):
        row = rows[("adapter", name)]
        # its key is the commit's; its last real run is unchanged
        assert row["key"] == K2 and row[VT.BYTES_FIELD] == B1 and row["ran_sha"] == OLD and row["job"] == "cpuchk-old"
    assert rows[("verify", "cpu/alpha")]["key"] == K2
    assert rows[("verify", "cpu/beta")]["key"] == K1 and rows[("verify", "cpu/gamma")]["key"] == K1   # other bytes; none
    # the next plan carries the kept rows by their key, with no library built
    run, carried, _ = VT.plan(keys, rows, table, units=True)
    assert sorted(run["verify"]) == ["beta", "gamma"] and ("verify", "cpu/alpha") in {(r["kind"], r["name"]) for r in carried}
    # a row that really ran takes the bytes it ran against
    ran = _run(tmp_path / "run", {"c": "green (40s; cases all)"})
    moved = {("adapter", "c"): B2}
    n, _ = VT.update(table, {("adapter", "c"): K1}, ran, SHA, "cpuchk-ran", bytes_now=moved)
    row = VT.read_table(table)[1][("adapter", "c")]
    assert n == 1 and row["ran_sha"] == SHA and row["key"] == K1 and row[VT.BYTES_FIELD] == B2
    # with no record of the built bytes the update is the one of before: nothing kept, a ran row has no bytes key
    VT.update(table, {("adapter", "c"): K2}, ran, SHA, "cpuchk-plain")
    assert VT.BYTES_FIELD not in VT.read_table(table)[1][("adapter", "c")]


def test_the_keys_say_which_rows_run_in_the_built_library_and_the_rest_ignores_the_library(tmp_path, monkeypatch):
    import native_testsuite_cache as ntc

    def fields(own):
        def check_fields(repo, column, names, flags, timeout, environ, library=None, units=None, check_tree=None):
            return [("linked", {"kind": "linked-check", "library": library, "source": {"t.mojo": own}}),
                    ("beside", {"kind": "check", "form": "unit-front", "units": units, "source": {"u.mojo": own}}),
                    ("plain", {"kind": "check", "source": {"p.mojo": own}})]
        return check_fields
    blobs = {"src/capi/tests/capi_smoke.c": "r1", "src/core/verify_references/alpha.json": "ref1",
             "pixi.lock": "lock1", "pixi.toml": "toml1"}
    monkeypatch.setattr(VT, "tree_blobs", lambda repo, sha: dict(blobs))
    names = ["linked", "beside", "plain"]

    def keyed(own, units, build, change=None):
        monkeypatch.setattr(ntc, "check_fields", fields(own))
        if change:
            monkeypatch.setattr(VT, "tree_blobs", lambda repo, sha: dict(blobs, **change))
        specs = {}
        rows = VT.compute_keys(tmp_path, SHA, names, [], units=units, build=build,
                               reach={"alpha": ["beta"], "beta": []}, tier="release", specs=specs)
        monkeypatch.setattr(VT, "tree_blobs", lambda repo, sha: dict(blobs))
        return {(k, n): key for k, n, key, _ in rows}, specs
    keys1, specs1 = keyed("s1", {"alpha": "ka", "beta": "kb"}, {"front": "bf", "alpha": "ba", "beta": "bb"})
    assert specs1[("native", "linked")].startswith("*|") and specs1[("native", "beside")].startswith("*units|")
    assert ("native", "plain") not in specs1 and specs1[("adapter", "c")].startswith("*|")
    assert specs1[("verify", "cpu/alpha")].startswith("alpha,beta,front|")     # its own library, its reach, the front
    assert specs1[("verify", "cpu/beta")].startswith("beta,front|")
    assert all(VT._BYTES_SPEC.match(cell) for cell in specs1.values())
    # the libraries' SOURCES moved (every library key): every such row's key moves, no row's rest does
    keys2, specs2 = keyed("s1", {"alpha": "ka2", "beta": "kb2"}, {"front": "bf2", "alpha": "ba2", "beta": "bb2"})
    for k in specs1:
        assert keys1[k] != keys2[k], k
    assert specs1 == specs2 and keys1[("native", "plain")] == keys2[("native", "plain")]
    # a check's own source moved: its rest moves (it runs whatever the library's bytes are)
    _, specs3 = keyed("s2", {"alpha": "ka", "beta": "kb"}, {"front": "bf", "alpha": "ba", "beta": "bb"})
    assert specs3[("native", "linked")] != specs1[("native", "linked")]
    assert specs3[("native", "beside")] != specs1[("native", "beside")]
    assert specs3[("verify", "cpu/alpha")] == specs1[("verify", "cpu/alpha")]
    # a unit's recorded reference, the C runner or the toolchain pin moved: that unit's verify rest moves
    for change in ({"src/core/verify_references/alpha.json": "ref2"}, {"src/capi/tests/capi_smoke.c": "r2"},
                   {"pixi.lock": "lock2"}):
        _, moved = keyed("s1", {"alpha": "ka", "beta": "kb"}, {"front": "bf", "alpha": "ba", "beta": "bb"}, change)
        assert moved[("verify", "cpu/alpha")] != specs1[("verify", "cpu/alpha")], change
    # lane w591: the unit's own verify DATA moved (its table file, its index slice or the fixtures: in no library's
    # bytes): its verify rest moves, the other unit's does not
    monkeypatch.setattr(VT, "verify_part", lambda repo, unit, sha=None: {"index": "-", "fixtures": "-",
                                                                "table": "t2" if unit == "alpha" else "-"})
    _, moved = keyed("s1", {"alpha": "ka", "beta": "kb"}, {"front": "bf", "alpha": "ba", "beta": "bb"})
    assert moved[("verify", "cpu/alpha")] != specs1[("verify", "cpu/alpha")]
    assert moved[("verify", "cpu/beta")] == specs1[("verify", "cpu/beta")]
    monkeypatch.undo()
    monkeypatch.setattr(VT, "tree_blobs", lambda repo, sha: dict(blobs))
    # without a known reach a unit's lanes may run in any unit: the whole library
    monkeypatch.setattr(ntc, "check_fields", fields("s1"))
    loose = {}
    VT.compute_keys(tmp_path, SHA, [], [], units={"alpha": "ka"}, build={"front": "bf", "alpha": "ba"}, tier="release",
                    specs=loose)
    assert loose[("verify", "cpu/alpha")].startswith("*|")


def test_a_unit_reached_through_another_unit_is_in_the_rows_bytes_key(tmp_path, monkeypatch):
    import check_tiers as CT
    import native_testsuite_cache as ntc
    # alpha's code calls beta's through a seam, and beta's calls gamma's: alpha's lanes run in all three libraries
    m = {"units": [{"unit": u, "families": [i + 1]} for i, u in enumerate(("alpha", "beta", "gamma", "delta"))]}
    closures = {"front": {"f.mojo"}, "alpha": {"a/seam.mojo"}, "beta": {"b/seam.mojo"}, "gamma": {"g.mojo"},
                "delta": {"d.mojo"}}
    callees = {"a/seam.mojo": {"beta"}, "b/seam.mojo": {"gamma"}}
    reach = CT.unit_reach(m, ["alpha", "beta", "gamma", "delta"], closures, {}, callees)
    assert reach == {"alpha": ["beta", "gamma"], "beta": ["gamma"], "gamma": [], "delta": []}
    monkeypatch.setattr(ntc, "check_fields", lambda *a, **k: [])
    monkeypatch.setattr(VT, "tree_blobs", lambda repo, sha: {})
    specs = {}
    VT.compute_keys(tmp_path, SHA, [], [], adapters=(), units={u["unit"]: "k" + u["unit"] for u in m["units"]},
                    build={"front": "bf"}, reach=reach, tier="release", specs=specs)
    assert specs[("verify", "cpu/alpha")].startswith("alpha,beta,front,gamma|")
    assert specs[("verify", "cpu/beta")].startswith("beta,front,gamma|")
    assert specs[("verify", "cpu/delta")].startswith("delta,front|")
    record = copy.deepcopy(RECORD)
    record["libraries"].update(gamma="v2:" + "9" * 64, delta="v2:" + "d" * 64)
    now = VT.bytes_keys(specs, record)
    assert len(now) == 4
    moved = copy.deepcopy(record)
    moved["libraries"]["gamma"] = "v2:" + "8" * 64       # gamma compiled to other code: the unit two seams away
    after = VT.bytes_keys(specs, moved)
    for unit in ("alpha", "beta", "gamma"):
        assert after[("verify", "cpu/" + unit)] != now[("verify", "cpu/" + unit)], unit
    assert after[("verify", "cpu/delta")] == now[("verify", "cpu/delta")]
    # and a passed row of alpha, its key moved, is carried only on gamma's old bytes
    table = _table(tmp_path / "t", [_row("verify", "cpu/alpha", K1, now[("verify", "cpu/alpha")])])
    _, rows = VT.read_table(table)
    keys = {("verify", "cpu/alpha"): K2}
    assert VT.plan(keys, rows, table, units=True, bytes_now=now)[0]["verify"] == []
    assert VT.plan(keys, rows, table, units=True, bytes_now=after)[0]["verify"] == ["alpha"]
    # a library of the reach with no digest (gamma rebuilt, its record gone): no bytes key at all, the row runs
    gone = copy.deepcopy(record)
    gone["libraries"]["gamma"] = BB.NO_DIGEST
    assert ("verify", "cpu/alpha") not in VT.bytes_keys(specs, gone)
    assert VT.plan(keys, rows, table, units=True, bytes_now=VT.bytes_keys(specs, gone))[0]["verify"] == ["alpha"]


# ---------------------------------------------------------------------------------------- the release's columns
def test_the_same_bytes_are_an_equal_raw_hash_or_an_equal_digest():
    code = "v2:" + "c" * 64
    nk = {"library": FRONT, "libraries": {FRONT: "raw-now"}, "front_code_sha256": code,
          "units": {"a": {"library_sha256": "ra", "code_sha256": "-"}, "b": {"library_sha256": "rb-now", "code_sha256": code},
                    "c": {"library_sha256": "rc-now", "code_sha256": "-"}, "d": {"library_sha256": "-", "code_sha256": "-"}}}
    pk = {"library": FRONT, "libraries": {FRONT: "raw-prior"}, "front_code_sha256": code,
          "units": {"a": {"library_sha256": "ra"}, "b": {"library_sha256": "rb-prior", "code_sha256": code},
                    "c": {"library_sha256": "rc-prior", "code_sha256": "-"}, "d": {"library_sha256": "-", "code_sha256": "-"}}}
    assert R.same_unit_bytes(nk, pk, "a")            # the raw bytes
    assert R.same_unit_bytes(nk, pk, "b")            # two builds of one code: other raw bytes, one digest
    assert not R.same_unit_bytes(nk, pk, "c")        # other raw bytes and no digest
    assert not R.same_unit_bytes(nk, pk, "d")        # nothing recorded on either side
    assert not R.same_unit_bytes(nk, pk, "e")        # a unit neither side names
    assert R.same_front_bytes(nk, pk)
    assert not R.same_front_bytes(nk, dict(pk, front_code_sha256="v2:" + "d" * 64))
    assert not R.same_front_bytes(nk, dict(pk, library="libmojolearn_core_sm_89_identical.so"))


def test_the_release_takes_a_moved_key_only_when_every_reached_library_and_the_front_are_the_priors_bytes():
    g1, g2, f1, f2 = "v2:" + "1" * 64, "v2:" + "2" * 64, "v2:" + "e" * 64, "v2:" + "f" * 64

    def keys(key, gamma, front):
        # (every raw sha256 differs between the two builds, as in two job worktrees: only the digests can agree)
        units = {u: {"key": key if u == "alpha" else "key-" + u, "reaches": ["beta"] if u == "alpha" else [],
                     "seam_reach": ["beta", "gamma"] if u == "alpha" else [],
                     "library_sha256": "raw-%s-%s" % (u, key),
                     # lane w591: the unit's own verify data digest, the same in both builds of this test (the
                     # verify data did not move; test_verify_data covers a moved one)
                     "verify_part": "vp-" + u,
                     "code_sha256": gamma if u == "gamma" else "v2:" + {"alpha": "a", "beta": "b"}[u] * 64}
                 for u in ("alpha", "beta", "gamma")}
        return {"schema": R.KEYS_FORMAT, "target": "host", "mode": "identical", "library": FRONT, "version": "0.9.2",
                "form": "split", "libraries": {FRONT: "raw-front-" + key}, "front_code_sha256": front, "runtime": {},
                "units": units}

    def why(now_keys, prior_keys):
        # alpha reaches beta by a class (the keys' "reaches") and gamma through beta's seam (the keys' "seam_reach")
        now = {"keys": now_keys, "form": "split form"}
        prior = {"keys": prior_keys, "library_form": "split form", "units": {}, "label": "prior"}
        return R._unit_against("alpha", now, prior, {}, False)
    none_of_the_bytes = ["the prior holds no record of unit alpha"]     # (the next check: nothing before it objected)
    assert why(keys(K2, g1, f1), keys(K1, g1, f1)) == none_of_the_bytes
    moved_gamma = why(keys(K2, g2, f1), keys(K1, g1, f1))
    assert "the library of unit gamma is not the prior's bytes" in moved_gamma
    assert any(w.startswith("its key moved") for w in moved_gamma)
    moved_front = why(keys(K2, g1, f2), keys(K1, g1, f1))
    assert any(w.startswith("its key moved") and w.endswith("the front is not the prior's bytes") for w in moved_front)
    # a digest of the first reading on one side is no digest: the unit runs
    assert why(keys(K2, g1, f1), keys(K1, "v1:" + "1" * 64, f1)) != none_of_the_bytes
    assert why(keys(K2, g1, f1), keys(K1, g1, "-")) != none_of_the_bytes
    # with an equal key the front is held by the key (its bytes move with any unit's recorded references)
    assert why(keys(K1, g1, f2), keys(K1, g1, f1)) == none_of_the_bytes


def test_the_keys_file_takes_each_librarys_digest_only_with_the_bytes_of_its_record(tmp_path):
    d = library_dir(tmp_path / "lib")
    units = {"alpha": {"key": "ka"}, "beta": {"key": "kb"}}
    doc = cs.keys_document(copy.deepcopy(units), "host", "identical", [d / FRONT, d / "units.json", d / "libMojolearnMath.so"])
    assert doc["front_code_sha256"] == "v2:" + "f" * 64
    assert doc["units"]["alpha"]["code_sha256"] == "v2:" + "a" * 64 and doc["units"]["beta"]["code_sha256"] == "v2:" + "b" * 64
    (d / "libmojolearn_unit_beta.so").write_bytes(b"rebuilt after its row")
    (d / FRONT).write_bytes(b"rebuilt after its record")
    doc = cs.keys_document(copy.deepcopy(units), "host", "identical", [d / FRONT, d / "units.json"])
    assert doc["front_code_sha256"] == "-" and doc["units"]["beta"]["code_sha256"] == "-"
    assert doc["units"]["beta"]["library_sha256"] == "-" and doc["units"]["alpha"]["code_sha256"] == "v2:" + "a" * 64


def test_the_shipped_keys_carry_the_digest_of_the_shipped_bytes(tmp_path):
    import capi_wheel as cw
    libs = tmp_path / "libs"
    libs.mkdir()
    front, unit, helper = "libmojolearn_core.so", "libmojolearn_unit_a.so", "libMojolearnMath.so"
    built = {front: b"built front", unit: b"built unit", helper: b"built math"}
    for f, data in built.items():
        (libs / f).write_bytes(data)
    sha = {f: hashlib.sha256(d).hexdigest() for f, d in built.items()}
    keys = {"schema": cw.KEYS_FORMAT, "library": front, "version": "0.9.2", "form": "split",
            "libraries": {front: sha[front], helper: sha[helper]}, "front_code_sha256": "v2:" + "1" * 64,
            "units": {"a": {"key": "k", "file": unit, "library_sha256": sha[unit], "code_sha256": "v2:" + "2" * 64}}}
    (libs / "libmojolearn_core.unit-keys.json").write_text(json.dumps(keys))
    shipped = {front: b"relocated front", unit: b"relocated unit", helper: b"relocated math"}
    per_project = {"mojolearn-core": ("core", {cw.LIBDIR + "/" + f: d for f, d in shipped.items()})}
    assert cw.write_shipped_keys(libs, tmp_path / "dist", per_project, (("mojolearn-core", "core", ("host",)),)) == 1
    doc = json.loads((tmp_path / "dist" / cw.SHIPPED_KEYS_DIR / "libmojolearn_core.unit-keys.json").read_text())
    # (lane w506, 2026-12-19) a shipped file's code digest is its CONTENT IDENTITY, one rule on every platform
    # (tools/ops/content_identity.py): these stand-ins are no library image, so each keeps every byte (`file:`)
    import content_identity as CI
    assert doc["front_code_sha256"] == CI.identity(b"relocated front")
    assert doc["front_code_sha256"] == "file:" + hashlib.sha256(b"relocated front").hexdigest()
    assert doc["built_front_code_sha256"] == "v2:" + "1" * 64
    assert doc["units"]["a"]["code_sha256"] == CI.identity(b"relocated unit")
    assert doc["units"]["a"]["built_code_sha256"] == "v2:" + "2" * 64
    # a file the reader did not understand is never taken as unchanged: its word is not a usable digest
    assert not BB.usable(doc["front_code_sha256"]) and BB.usable("c1:" + "a" * 64)


# ---------------------------------------------------------------------------------------- the store, the ledger, the audits
def test_a_stored_front_keeps_its_builds_digest_in_its_record(tmp_path):
    (tmp_path / us.RECORD).write_text(us.record_text("front", None, "v2:" + "f" * 64))
    assert us.record_code(tmp_path) == "v2:" + "f" * 64
    assert json.loads(us.record_text("front", None)) == {"schema": us.RECORD_SCHEMA, "library": "front", "row": None}
    (tmp_path / us.RECORD).write_text(us.record_text("front", None))
    assert us.record_code(tmp_path) == "" and us.record_code(tmp_path / "nothing") == ""


def test_the_compiles_of_libraries_built_side_by_side_stay_under_the_cores(tmp_path):
    gib = 1048576
    home = tmp_path / "box"
    (home / "ledger").mkdir(parents=True)
    me = home / "ledger" / "J-capi-host-identical"
    me.write_text("%d %d\n" % (os.getpid(), 12 * gib))
    ledger = cs.BoxLedger(me, 200 * gib, cores=4)
    assert ledger.core_free(0) and ledger.core_free(3) and not ledger.core_free(4)      # alone on the box
    (home / "compiles").mkdir()
    other = home / "compiles" / "J-capi-sm_89-identical"
    other.write_text("%d 3\n" % os.getpid())                                           # another library: 3 compiles
    (home / "ledger" / other.name).write_text("%d %d\n" % (os.getpid(), 12 * gib))      # its ledger entry: it runs
    (home / "compiles" / "Z-dead").write_text("999999999 30\n")                         # a dead build counts nothing
    # a build that was killed with compiles running: the scheduler removed its ledger entry, its count file stays, and
    # its process number now belongs to a live process (here: this one). It holds no core
    (home / "compiles" / "K-killed").write_text("%d 30\n" % os.getpid())
    (home / "compiles" / "L-other-pid").write_text("%d 30\n" % os.getpid())
    (home / "ledger" / "L-other-pid").write_text("%d %d\n" % (os.getppid(), 12 * gib))  # an entry of another process
    assert ledger.others_compiles() == 3
    assert ledger.core_free(0)                    # a build that runs nothing always starts one compile
    assert not ledger.core_free(1)                # 1 of ours + 3 of theirs is the 4 cores
    other.write_text("%d 2\n" % os.getpid())
    assert ledger.core_free(1) and not ledger.core_free(2)
    # the gate publishes its own count beside the ledger and asks the cores at every admission
    gate = cs.MemoryGate(0.0, read=lambda: 500.0, ledger=ledger)
    assert gate.admit(1.0) and (home / "compiles" / me.name).read_text().split() == [str(os.getpid()), "1"]
    assert gate.admit(1.0) and not gate.admit(1.0)                                      # 2 of ours + 2 of theirs
    gate.finish(1.0)
    assert (home / "compiles" / me.name).read_text().split()[1] == "1" and gate.admit(1.0)


def test_a_library_named_for_the_audits_and_not_there_is_a_refusal(tmp_path):
    n, problems = cs.audit_directory(tmp_path, "host", "identical", [], files=["libmojolearn_unit_gone.so"])
    assert n == 0 and len(problems) == 1 and "libmojolearn_unit_gone.so: not in" in problems[0]


def test_the_jobs_run_the_second_plan_and_build_the_libraries_side_by_side():
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert '--built-bytes "$BUILT_BYTES" > "$RES/logs/evidence-plan-bytes.log"' in job
    assert job.index("bytes_replan\n") < job.index('CASE_UNITS=$( { tr -d')       # before the verify scope and the adapters
    assert '[ -f "$RES/plan/lib-planned" ]; return; fi' in job
    assert '${BUILT_BYTES:+--built-bytes "$EV/built-bytes.json"}' in job
    tiers = (ROOT / "tools/ops/check_tiers.py").read_text()
    assert tiers.index("built_bytes.directory_record(out,") < tiers.index("    if copied:\n        repoint_runtime(out, repo)")
    build = (ROOT / "tools/ops/capi_release_build_job.sh").read_text()
    assert "SPLIT_LINES" not in build and "sched_pending_note" not in build    # the serial queue is gone
    assert 'echo "build/capi-$1-$2"' in build and "built_bytes.py merge-units" in build
    assert 'AT_LIB_DIR="$PWD/$(lib_dir host identical)"' in build
    # a library that failed on a compiler crash beside the others is built once more alone, and the crash is reported
    assert "grep -a -E '^capi_split: +[a-z]+ +rc=(139|-11) '" in build and 'CRASH_RETRY+=("$name")' in build
    assert '[ ${#CRASH_RETRY[@]} -gt 0 ] && [ ${#SCHED_PID[@]} -eq 0 ] && [ ${#QUEUE[@]} -eq 0 ] || return 0' in build
    assert '$(crash_note "$u")' in build and "- COMPILER CRASHES: " in build
    # the unit store is a cache: its size is reported, nothing prunes it
    pruned = job[job.index("disk_prune() {"):job.index("# THE UNIT STORE IN THE DISK REPORT")]
    assert "unit-store" not in pruned and "UNIT_STORE" not in pruned
    assert 'echo "- disk: $(disk_free_gib) GiB free at the end; $(unit_store_note)"' in job


def test_a_library_placed_from_the_store_is_checked_for_python_and_its_exports():
    suffix = cs.library_suffix("host", "identical")
    front, unit = "libmojolearn_core" + suffix, "libmojolearn_unit_alpha" + suffix
    head = "int64_t mojolearn_abi_version(void);\nint64_t  mojolearn_verify_run(int64_t which);\nvoid other(void);\n"
    both = {"mojolearn_abi_version", "mojolearn_verify_run"}
    assert cs.export_problems(front, "host", "identical", head, both, "libc.so.6 => /lib/libc.so.6") == []
    lost = cs.export_problems(front, "host", "identical", head, {"mojolearn_abi_version"}, "")
    assert len(lost) == 1 and "mojolearn_verify_run" in lost[0]
    assert cs.export_problems(unit, "host", "identical", head, {"mjunit_alpha_v1", "helper"}, "") == []
    assert "does not export mjunit_alpha_v1" in cs.export_problems(unit, "host", "identical", head, {"helper"}, "")[0]
    leaked = cs.export_problems(unit, "host", "identical", head, {"mjunit_alpha_v1", "mojolearn_fit"}, "")
    assert len(leaked) == 1 and "exports mojolearn_* symbols: mojolearn_fit" in leaked[0]
    linked = cs.export_problems(unit, "host", "identical", head, {"mjunit_alpha_v1"}, "libpython3.12.so.1.0 => /usr/lib")
    assert linked == [unit + " links Python"]
    # a file that is neither the column's front nor one of its units is never passed by default
    other = cs.export_problems("libsomething" + suffix, "host", "identical", head, set(), "")
    assert len(other) == 1 and "neither the front nor a unit" in other[0]
