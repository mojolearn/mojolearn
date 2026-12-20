# SPDX-License-Identifier: Apache-2.0
"""tools/column_records.py, THE COLUMN RECORDS IN R2 (lane w504; audit w504a, 2026-12-18). A fresh box has no record of
its own: the Mac stages a 0600 map file of presigned links with the job and CORE_RECORDS_R2 names its path; the
version's records are fetched as priors and decided by tools/release_changed.py decide, never loosened. No network
and no R2: the GETs and PUTs are fakes, every file is under tmp_path. The libraries, keys and column runs are
tools/tests/test_release_changed.py's (the real capi_split keys and the real `bind`)."""
import datetime
import gzip
import json
import os
import re
import stat
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
import column_records as CR  # noqa: E402
import release_changed as R  # noqa: E402
from test_release_changed import BYTES, LANES, UNITS, VERSION, build, decide, keys_of, recorded  # noqa: E402
from test_release_changed import tree  # noqa: E402,F401  (the fixture)

NAME_R2 = "20261218T101500Z-a1b2c3-0123456789abcdef.record.json.gz"


def url_of(version, column, name, method="GET"):
    return "https://acct.r2.example/bucket/%s%s?X-Amz-Date=20261218&X-Amz-Signature=%s~sig" % (
        CR.r2_prefix(version, column), name, method.lower())


def map_file(tmp_path, lines, version=VERSION, mode=0o600, name="records-urls.tsv"):
    """A staged map file (as the submit tools leave it on a box) and the job environment naming its path."""
    path = tmp_path / "job" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(["#format\t%s" % CR.MAP_FORMAT, "version\t%s" % version] + lines) + "\n")
    path.chmod(mode)
    return {CR.R2_VAR: str(path)}


def r2_world(tmp_path, entries, version=VERSION):
    """ENTRIES [(column, bytes listed, bytes served, object name)]: the map's environment and the fake GET."""
    served, lines = {}, []
    for column, listed, data, name in entries:
        url = url_of(version, column, name)
        lines.append("get\t%s\t%d\t%s" % (column, len(listed), url))
        served[url] = data

    def getter(url):
        return (200, served[url]) if url in served else (404, None)
    return map_file(tmp_path, lines, version), getter


def packed(tmp_path, lib, name="run", rewrite=None):
    rec = R.pack(recorded(tmp_path / name, lib), tmp_path / ("%s-packed" % name) / "cpu.record.json.gz")
    data = rec.read_bytes()
    if rewrite:
        doc = json.loads(gzip.decompress(data))
        rewrite(doc)
        data = gzip.compress(json.dumps(doc, sort_keys=True).encode(), mtime=0)
    return data


# ---------------------------------------------------------------------------------------- the brief's tests
def test_a_fresh_box_with_an_r2_record_of_equal_keys_takes_every_unit_and_runs_none(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    data = packed(tmp_path, lib)
    env, getter = r2_world(tmp_path, [("cpu", data, data, NAME_R2)])
    store, root = tmp_path / "fresh-box-store", tmp_path / "no-tree"
    found = CR.priors("cpu", store=store, root=root, environ=env, getter=getter)
    assert found == [store / "cpu" / CR.R2_CACHE / NAME_R2]
    assert CR.priors_line(found, store=store, root=root) == "priors 1 (box 0, R2 1, tree 0)"
    # the one decision, release_changed's: every unit taken, none run
    plan = decide(lib, found)
    assert plan["changed"] == [] and plan["unchanged"] == UNITS
    # fetched once: a second lookup on the same box reads the cache, not the network
    assert CR.priors("cpu", store=store, root=root, environ=env, getter=lambda u: (500, None)) == found
    # the box's own record of the same bytes is not offered twice
    (store / "cpu" / "mine.record.json.gz").write_bytes(data)
    again = CR.priors("cpu", store=store, root=root, environ=env, getter=getter)
    assert again == [store / "cpu" / "mine.record.json.gz"]
    assert CR.priors_line(again, store=store, root=root) == "priors 1 (box 1, R2 0, tree 0)"


def test_one_changed_unit_on_a_fresh_box_runs_exactly_its_lanes(tree, tmp_path):
    data = packed(tmp_path, build(tmp_path / "lib0", keys_of(), BYTES))
    env, getter = r2_world(tmp_path, [("cpu", data, data, NAME_R2)])
    found = CR.priors("cpu", store=tmp_path / "s", root=tmp_path / "t", environ=env, getter=getter)
    plan = decide(build(tmp_path / "lib1", keys_of(), dict(BYTES, c=b"another compile of c")), found)
    assert plan["changed"] == ["c"] and plan["unchanged"] == ["a", "b"]
    assert plan["lanes_changed"] == len(LANES["c"]) and plan["units"]["a"]["from"] == R.label(found[0])


def test_an_r2_record_claims_nothing_without_this_boxs_bytes(tree, tmp_path):
    # the record's own keys are not enough: the library under test on THIS box is bound by `bind` and compared
    data = packed(tmp_path, build(tmp_path / "lib0", keys_of(), BYTES))
    env, getter = r2_world(tmp_path, [("cpu", data, data, NAME_R2)])
    found = CR.priors("cpu", store=tmp_path / "s", root=tmp_path / "t", environ=env, getter=getter)
    lib = build(tmp_path / "lib1", keys_of(), BYTES)
    (lib / ("libmojolearn_unit_a.%s" % ("dylib" if sys.platform == "darwin" else "so"))).write_bytes(b"other bytes")
    plan = decide(lib, found)
    why = plan["units"]["a"]["why"][0]
    assert plan["changed"] == UNITS and "the bytes under test are not bound to keys from their build" in why
    assert "not the bytes the keys were written for" in why


def test_an_r2_record_of_another_version_or_column_is_refused(tree, tmp_path, capsys):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    old = packed(tmp_path, lib, rewrite=lambda d: d["keys"].update(version="0.9.1"))
    good = packed(tmp_path, lib, name="run2")
    env, getter = r2_world(tmp_path, [("cpu", old, old, NAME_R2),
                                      ("cuda", good, good, "20261218T101600Z-d4e5f6-unbuilt.record.json.gz")])
    store = tmp_path / "s"
    assert CR.priors("cpu", store=store, root=tmp_path / "t", environ=env, getter=getter) == []
    assert CR.priors("cuda", store=store, root=tmp_path / "t", environ=env, getter=getter) == []
    err = capsys.readouterr().err
    assert "is refused: it is a record of version 0.9.1, not %s (the map's); it takes no part" % VERSION in err
    # (NVIDIA's one column runs the library release_targets.py VERIFY names: sm_80's)
    assert "is refused: it is a record of host identical, not the cuda column's sm_80 identical" in err
    assert not list((store / "cpu" / CR.R2_CACHE).iterdir())     # a refused record is not kept
    plan = decide(lib, [])
    assert plan["changed"] == UNITS and "record all" in plan["units"]["a"]["why"][0]


def test_a_corrupt_or_truncated_r2_record_is_refused_and_the_column_runs_in_full(tree, tmp_path, capsys):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    data = packed(tmp_path, lib)
    env, getter = r2_world(tmp_path, [("cpu", data, data[:-7], NAME_R2),
                                      ("cpu", data, bytes(len(data)), "20261218T101400Z-000000-unbuilt.record.json.gz")])
    # and a listed object the GET cannot serve, and one whose name is no record's
    with open(env[CR.R2_VAR], "a") as fh:
        fh.write("get\tcpu\t%d\t%s\n" % (len(data), url_of(VERSION, "cpu", "20261218T101300Z-111111-unbuilt.record.json.gz")))
        fh.write("get\tcpu\t%d\t%s\n" % (len(data), url_of(VERSION, "cpu", "notes.txt")))
    found = CR.priors("cpu", store=tmp_path / "s", root=tmp_path / "t", environ=env, getter=getter)
    assert found == []
    err = capsys.readouterr().err
    assert "is refused: it is truncated or damaged: %d bytes fetched, %d listed" % (len(data) - 7, len(data)) in err
    assert "is refused: it is not a readable gzip of a JSON record" in err
    assert "could not be fetched (http 404): it takes no part" in err
    assert "an R2 object of the map is not a record file name: it takes no part" in err
    assert "X-Amz-Signature" not in err and "https://" not in err     # a link is never printed
    assert decide(lib, found)["changed"] == UNITS


# ---------------------------------------------------------------------------------------- the map and its links
def test_the_map_names_the_exact_bytes_first_then_the_newest_and_is_a_0600_file(tmp_path):
    when = datetime.datetime(2026, 12, 18, tzinfo=datetime.timezone.utc)

    class Signer:
        def url(self, method, key, secs, query=None):
            return url_of("0.9.2", "cuda", key.rsplit("/", 1)[-1], method)
    prefix = CR.r2_prefix("0.9.2", "cuda")
    sha = "ab" * 32
    objs = [(prefix + "20261218T10%02d00Z-00000%d-unbuilt.record.json.gz" % (i, i), when + datetime.timedelta(minutes=i),
             100 + i) for i in range(6)]
    objs.append((prefix + "20261201T000000Z-aaaaaa-%s.record.json.gz" % sha[:16], when - datetime.timedelta(days=9), 99))
    objs.append((prefix + "notes.txt", when + datetime.timedelta(hours=1), 5))
    text = CR.map_text("0.9.2", ["cuda", "hip"], {"cuda": sha}, newest=4, signer=Signer(),
                       lister=lambda p: objs if p == prefix else [], now=when)
    path = CR.write_map(tmp_path / "secret" / "map.tsv", text)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        CR.write_map(path, text)                            # never over an existing file
    got, problems = CR.read_map({CR.R2_VAR: str(path)})
    assert problems == [] and got["version"] == "0.9.2" and "hip" not in got["get"]
    assert [(size, name[:16]) for size, _u, name in got["get"]["cuda"]] == [
        (99, "20261201T000000Z"), (105, "20261218T100500Z"), (104, "20261218T100400Z"), (103, "20261218T100300Z")]
    assert sorted(got["put"]) == sorted(got["chk"]) == ["cuda", "hip"]
    assert ("-%s.record.json.gz?" % sha[:16]) in got["put"]["cuda"] and "-unbuilt.record.json.gz?" in got["put"]["hip"]
    assert got["put"]["cuda"].split("?")[0] == got["chk"]["cuda"].split("?")[0]   # the check reads the put's own name
    with pytest.raises(ValueError):
        CR.map_text("0.9.2 x", ["cuda"], signer=Signer(), lister=lambda p: [])
    with pytest.raises(ValueError):
        CR.map_text("0.9.2", ["vulkan"], signer=Signer(), lister=lambda p: [])


def test_a_link_in_the_environment_or_a_readable_map_is_refused(tmp_path):
    url = url_of(VERSION, "cpu", NAME_R2)
    for value in ("get\tcpu\t1\t%s" % url, url, "records-urls.tsv"):
        got, problems = CR.read_map({CR.R2_VAR: value})
        assert got == {} and "is not the path of a map file (a map or a link is never handed in the environment)" \
            in problems[0]
        assert "X-Amz" not in problems[0]
    env = map_file(tmp_path, ["get\tcpu\t1\t%s" % url], mode=0o644)
    got, problems = CR.read_map(env)
    assert got == {} and "is readable by others (mode 644, not 0600): no R2 record is used" in problems[0]
    got, problems = CR.read_map({CR.R2_VAR: str(tmp_path / "absent.tsv")})
    assert got == {} and "cannot be read (FileNotFoundError)" in problems[0]
    assert CR.read_map({}) == ({}, [])
    # a line that cannot be read takes no part, the others do; a map with no version uses nothing
    env = map_file(tmp_path, ["get\tcpu\t1\t%s" % url, "bogus\t%s" % url], name="two.tsv")
    got, problems = CR.read_map(env)
    assert len(got["get"]["cpu"]) == 1 and len(problems) == 1 and "X-Amz" not in problems[0]
    got, problems = CR.parse_map("#format\t%s\nget\tcpu\t1\t%s\n" % (CR.MAP_FORMAT, url))
    assert got["get"] == {} and "names no version" in problems[-1]


# ---------------------------------------------------------------------------------------- the put
def put_world(tmp_path, name, version=VERSION, there=(404, None)):
    calls = []
    env = map_file(tmp_path, ["put\tcpu\t%s" % url_of(version, "cpu", name, "PUT"),
                              "chk\tcpu\t%s" % url_of(version, "cpu", name)], version, name=name + ".map")
    return env, calls, (lambda u, p: calls.append((u, Path(p))) or 200), (lambda u: there)


def test_store_puts_a_green_columns_record_of_its_version_only_never_over_other_bytes(tree, tmp_path, capsys):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    run = recorded(tmp_path / "run", lib)
    name = "20261218T101500Z-a1b2c3-unbuilt.record.json.gz"
    env, calls, putter, getter = put_world(tmp_path, name)
    dest = CR.store(run, "cpu", 0, tmp_path / "store", environ=env, putter=putter, getter=getter)
    assert dest is not None and calls == [(url_of(VERSION, "cpu", name, "PUT"), dest)]
    assert "the cpu record put in R2 as %s%s" % (CR.r2_prefix(VERSION, "cpu"), name) in capsys.readouterr().err
    # a red column: stored on this machine as before, never put
    calls.clear()
    assert CR.store(run, "cpu", 1, tmp_path / "store", environ=env, putter=putter, getter=getter)
    assert calls == [] and "not put in R2: the column is not green (rc 1)" in capsys.readouterr().err
    # the name already holds other bytes: never overwritten; the same bytes: left
    env, calls, putter, _g = put_world(tmp_path, name.replace("a1b2c3", "c3c3c3"))
    CR.store(run, "cpu", 0, tmp_path / "store", environ=env, putter=putter, getter=lambda u: (200, b"other"))
    assert calls == [] and "already holds other bytes (never overwritten)" in capsys.readouterr().err
    rec = CR.store(run, "cpu", 0, tmp_path / "store", environ=env, putter=putter,
                   getter=lambda u: (200, (tmp_path / "store" / "cpu").glob("*.record.json.gz").__next__().read_bytes()))
    assert rec and calls == [] and "is already in R2" in capsys.readouterr().err
    # absence not proven: not put
    env, calls, putter, _g = put_world(tmp_path, name.replace("a1b2c3", "d4d4d4"))
    CR.store(run, "cpu", 0, tmp_path / "store", environ=env, putter=putter, getter=lambda u: (403, None))
    assert calls == [] and "answered http 403 (absence not proven)" in capsys.readouterr().err
    # a map of another version: not put
    env, calls, putter, getter = put_world(tmp_path, name.replace("a1b2c3", "e5e5e5"), version="0.9.9")
    CR.store(run, "cpu", 0, tmp_path / "store", environ=env, putter=putter, getter=getter)
    assert calls == [] and "it is a record of version %s, not 0.9.9" % VERSION in capsys.readouterr().err
    # an object name naming other library bytes than the record's keys: not put
    env, calls, putter, getter = put_world(tmp_path, "20261218T101500Z-f6f6f6-%s.record.json.gz" % ("0" * 16))
    CR.store(run, "cpu", 0, tmp_path / "store", environ=env, putter=putter, getter=getter)
    assert calls == [] and "its object name names library 0000000000000000" in capsys.readouterr().err
    # no map: this machine's store only, as before
    assert CR.store(run, "cpu", 0, tmp_path / "store", environ={}, putter=putter, getter=getter) and calls == []
    assert "https://" not in capsys.readouterr().err


def test_the_r2_columns_are_the_release_columns():
    import release_core_columns as RCC
    assert CR.COLUMN_TARGETS == {w: (row[1], "identical") for w, row in RCC.COLUMNS.items()}


def test_the_records_in_r2_touch_no_verify_harness_file():
    # (audit w504a) the harness digest is in every record (invariant 6): this module is not part of it, so merging it
    # keeps the evidence of the release it is merged after
    assert "tools/column_records.py" not in R.HARNESS_FILES
    assert not any("column_records" in t for t in R.HARNESS_TREES)


def test_the_map_file_is_kept_out_of_the_results():
    runner = (HERE.parents[1] / "tools" / "box_persist_run.sh").read_text()
    assert re.search(r"\|records-urls\.tsv\|[^\n]*echo secret", runner)
    assert CR.MAP_NAME == "records-urls.tsv"
    for tool in ("nvidia_central.sh", "do_amd_steward.sh"):
        text = (HERE.parents[1] / "tools" / tool).read_text()
        assert "records-urls.tsv" in text and "umask 077" in text
    assert os.sep not in CR.MAP_NAME
