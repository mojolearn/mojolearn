# SPDX-License-Identifier: Apache-2.0
"""tools/release_changed.py, THE ONE DECISION of which verify units can have changed (lane changed-only, 2026-12-10),
with the keys of tools/ops/capi_split.py it decides from. No build and no box: a synthetic staged tree is keyed by the
real `verify_keys` (stage, closure walk, class table and inputs faked), a synthetic split library directory is written
with the real `keys_document` and bound by the real `bind`, and the priors are core_verify_column.sh OUT directories
or record files. The three tests the brief names come first: one byte in one unit's code makes exactly that unit (and
the units whose lanes reach it) CHANGED; one byte of the shared core makes every unit CHANGED; a removed recorded key
makes its unit CHANGED. When in doubt the decider says CHANGED; these tests hold it to that."""
import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "ops"))
import capi_split as cs  # noqa: E402
import release_changed as R  # noqa: E402

EXT = "dylib" if sys.platform == "darwin" else "so"
NAME = "mojolearn_core"
FRONT = "lib%s.%s" % (NAME, EXT)
HELPER = "libMojolearnMath.%s" % EXT
VERSION = "0.9.2"
UNITS = ["a", "b", "c"]
LANES = {"a": ["KMeans", "MiniBatchKMeans"], "b": ["Pipeline"], "c": ["svd"]}
#: what each staged root reaches (the fake closure walk): the front and units a, b share core/shared.mojo
REACH = {
    "capi/mojolearn_core_capi.mojo": ["capi/mojolearn_core_capi.mojo", "core/shared.mojo", "core/front_only.mojo"],
    "capi/split/unit_a.mojo": ["capi/split/unit_a.mojo", "core/shared.mojo", "x/a_kernel.mojo"],
    "capi/split/unit_b.mojo": ["capi/split/unit_b.mojo", "core/shared.mojo", "x/b_only.mojo"],
    "capi/split/unit_c.mojo": ["capi/split/unit_c.mojo", "x/c_only.mojo"],
}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """The sources the fake stage writes (mutable between keyings), and the checkout's inputs the key reads."""
    files = {p: "source of %s\n" % p for paths in REACH.values() for p in paths}
    src = tmp_path / "src"
    (src / "capi").mkdir(parents=True)
    (src / "capi" / "VERSION.txt").write_text(VERSION + "\n")
    (src / "core" / "verify_references").mkdir(parents=True)
    for u in UNITS:
        (src / "core" / "verify_references" / ("%s.json" % u)).write_text('{"lanes": {}}\n')
        # unit b's lanes build a nested KMeans: its verdict reaches unit a (capi_split._reached_units)
        (src / "core" / ("verify_table_%s.mojo" % u)).write_text(
            'var x = String("KMeans")\n' if u == "b" else "# no class\n")

    def stage(m, dest):
        for rel, text in files.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(text)
        return [("front", "capi/mojolearn_core_capi.mojo")] + [(u, "capi/split/unit_%s.mojo" % u) for u in UNITS]
    monkeypatch.setattr(cs, "stage", stage)
    monkeypatch.setattr(cs, "closure", lambda t, root, parsed=None: ([t / p for p in REACH[root]], []))
    monkeypatch.setattr(cs, "SRC", src)
    monkeypatch.setattr(cs, "REPO", tmp_path / "checkout")   # toolchain pin and build scripts: absent, "-"
    monkeypatch.setattr(cs, "_cc_identity", lambda: "cc 1.0")
    monkeypatch.setattr(cs, "_class_units", lambda m: {"KMeans": "a", "Pipeline": "b"})
    monkeypatch.setattr(cs, "target_flags", lambda target, mode: ["-O3", "--target", target, mode])
    return files


MAP = {"units": [{"unit": u, "member_rows": [], "function_rows": [], "families": []} for u in UNITS]}


def keys_of(mode="identical"):
    return cs.verify_keys(MAP, "host", mode)


def build(lib_dir, keys, unit_bytes, front=b"front library", helper=b"owned math", mode="identical"):
    """A split library directory as capi_build.sh leaves it: the front, one library per unit, units.json, the helper,
    and the keys file written by the real keys_document. Returns the directory."""
    lib_dir.mkdir(parents=True, exist_ok=True)
    (lib_dir / FRONT).write_bytes(front)
    (lib_dir / HELPER).write_bytes(helper)
    rows = []
    for u in UNITS:
        f = "libmojolearn_unit_%s.%s" % (u, EXT)
        (lib_dir / f).write_bytes(unit_bytes[u])
        rows.append({"unit": u, "file": f, "front": FRONT, "sha256": hashlib.sha256(unit_bytes[u]).hexdigest()})
    (lib_dir / "units.json").write_text(json.dumps({"fronts": {}, "units": rows}))
    doc = cs.keys_document(copy.deepcopy(keys), "host", mode, [lib_dir / FRONT, lib_dir / "units.json", lib_dir / HELPER])
    (lib_dir / ("lib%s.unit-keys.json" % NAME)).write_text(json.dumps(doc))
    return lib_dir


def unit_doc(u, rc=0, version=VERSION, mode="identical"):
    return {"format": R.EVIDENCE_FORMAT, "exit": rc, "provenance": {"version": version, "numeric_mode": mode},
            "selection": {}, "cells": [{"lane": lane, "digest": "%064x" % i} for i, lane in enumerate(LANES[u])],
            "counts": {"matched": len(LANES[u])}}


def recorded(out, lib_dir, rcs=None, docs=None):
    """A core_verify_column.sh OUT of LIB_DIR: library-form, unit-keys.json (bound), units/<u>/ rc and document."""
    out.mkdir(parents=True)
    (out / "library-form").write_text(R.form_line(lib_dir, NAME) + "\n")
    (out / "unit-keys.json").write_bytes((lib_dir / ("lib%s.unit-keys.json" % NAME)).read_bytes())
    for u in UNITS:
        d = out / "units" / u
        d.mkdir(parents=True)
        rc = (rcs or {}).get(u, 0)
        (d / "rc").write_text("%d\n" % rc)
        (d / "core-verify.json").write_text(json.dumps((docs or {}).get(u) or unit_doc(u, rc)))
        (d / "core-verify.log").write_text("unit %s\n" % u)
    return out


def decide(lib_dir, priors, allow_owed=False):
    now = R.bind(lib_dir, NAME)
    now["form"] = R.form_line(lib_dir, NAME)
    return R.decide(UNITS, now, R.load_priors(priors), allow_owed=allow_owed, lanes=LANES)


BYTES = {u: ("unit %s library" % u).encode() for u in UNITS}


# ---------------------------------------------------------------------------------------- the three named tests
def test_one_byte_in_one_kernels_unit_changes_exactly_its_lanes_and_those_that_reach_it(tree, tmp_path):
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib0)
    tree["x/a_kernel.mojo"] += "#"          # one byte in unit a's kernel
    moved = dict(BYTES, a=BYTES["a"] + b"!")  # its compile moves unit a's library
    plan = decide(build(tmp_path / "lib1", keys_of(), moved), [prior])
    # a moved; b's lanes build a nested KMeans of unit a, so b's verdict can have changed too; c cannot
    assert plan["changed"] == ["a", "b"] and plan["unchanged"] == ["c"]
    assert plan["lanes_changed"] == len(LANES["a"]) + len(LANES["b"])
    assert plan["units"]["c"]["from"] == R.label(prior)


def test_one_byte_of_the_shared_core_changes_every_lane(tree, tmp_path):
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    tree["core/front_only.mojo"] += "#"     # the front's own code: every unit's lanes run through it
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES, front=b"front library, another compile"), [prior])
    assert plan["changed"] == UNITS and plan["unchanged"] == []
    assert plan["lanes_changed"] == sum(len(v) for v in LANES.values())
    assert "the front is not the prior's bytes" in " ".join(plan["units"]["c"]["why"])


def test_a_source_edit_that_compiles_to_the_same_bytes_changes_no_lane(tree, tmp_path):
    """THE BUILT BYTES DECIDE WHEN THE KEY MOVED (2026-12-16): every unit's key moved with the front's source, and the
    front, every unit and the helper are the prior's bytes (the edit compiled to the same code: a `fast`-only edit of a
    file the identical libraries import): every unit is taken. One library of other bytes and its unit runs again."""
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    before = keys_of()
    tree["core/front_only.mojo"] += "#"
    assert all(keys_of()[u]["key"] != before[u]["key"] for u in UNITS)
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES), [prior])
    assert plan["changed"] == [] and plan["unchanged"] == UNITS
    plan = decide(build(tmp_path / "lib2", keys_of(), dict(BYTES, c=BYTES["c"] + b"!")), [prior])
    assert plan["changed"] == ["c"] and "its key moved" in " ".join(plan["units"]["c"]["why"])
    plan = decide(build(tmp_path / "lib3", keys_of(), BYTES, helper=b"other owned math"), [prior])
    assert plan["changed"] == UNITS


def test_a_removed_recorded_key_is_changed(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib)
    keys = json.loads((prior / "unit-keys.json").read_text())
    del keys["units"]["a"]["key"]
    (prior / "unit-keys.json").write_text(json.dumps(keys))
    plan = decide(lib, [prior])
    assert plan["changed"] == ["a"] and plan["unchanged"] == ["b", "c"]
    assert "recorded no key for unit a" in " ".join(plan["units"]["a"]["why"])
    (prior / "unit-keys.json").unlink()      # no recorded keys at all: nothing is taken
    assert decide(lib, [prior])["changed"] == UNITS


def test_a_unit_reached_through_a_seam_makes_its_callers_changed(tree, tmp_path, monkeypatch):
    """Audit w80a-tools: unit c's code calls unit a through a seam (a stack unit's role: no class of a is named by c's
    table, and c's library compiles a's split form, never a's code). One byte of a's kernel moves a's key and bytes
    only; c is CHANGED by THE SEAM REACH, which the build's own keys record (capi_split.verify_keys)."""
    import check_tiers
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    assert {u: row["seam_reach"] for u, row in keys_of().items()} == {"a": [], "b": ["a"], "c": []}
    tree["x/a_kernel.mojo"] += "#"
    moved = dict(BYTES, a=BYTES["a"] + b"!")
    # no seam between c and a: c is taken
    assert decide(build(tmp_path / "lib1", keys_of(), moved), [prior])["unchanged"] == ["c"]
    # c's staged file is a split form that calls unit a
    monkeypatch.setattr(check_tiers, "seam_callees", lambda m, **k: {"x/c_only.mojo": {"a"}})
    assert keys_of()["c"]["seam_reach"] == ["a"]
    lib2 = build(tmp_path / "lib2", keys_of(), moved)
    # the reach is the BUILD's: the checkout this tool runs in has no such seam now, and c is still CHANGED
    monkeypatch.setattr(check_tiers, "seam_callees", lambda m, **k: {})
    plan = decide(lib2, [prior])
    assert plan["changed"] == UNITS and plan["unchanged"] == []
    assert "the library of unit a is not the prior's bytes" in plan["units"]["c"]["why"][0]
    # the reached unit's bytes unmoved: the caller is taken (the reach adds a bytes check, nothing else)
    assert decide(build(tmp_path / "lib3", keys_of(), moved), [recorded(tmp_path / "prior1", lib2)])["changed"] == []


def test_keys_without_a_recorded_seam_reach_take_nothing_and_say_so(tree, tmp_path):
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    old = keys_of()
    for row in old.values():
        del row["seam_reach"]
    plan = decide(build(tmp_path / "lib1", old, BYTES), [prior])
    assert plan["changed"] == UNITS
    assert "record no seam reach for unit a" in " ".join(plan["units"]["a"]["why"])
    # a PRIOR written before the record is still read: what runs now is the build's reach
    prior_old = recorded(tmp_path / "prior_old", tmp_path / "lib1")
    assert decide(build(tmp_path / "lib2", keys_of(), BYTES), [prior_old])["changed"] == []


# ---------------------------------------------------------------------------------------- the invariants
def test_nothing_changed_takes_every_unit_and_materializes_it(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib)
    plan = decide(lib, [prior])
    assert plan["changed"] == [] and plan["unchanged"] == UNITS
    out = tmp_path / "out"
    R.materialize(plan, R.load_priors([prior]), out)
    for u in UNITS:
        assert (out / "units" / u / "reused").is_file() and (out / "units" / u / "rc").read_text().strip() == "0"
        assert json.loads((out / "units" / u / "core-verify.json").read_text())["cells"] == unit_doc(u)["cells"]


def test_no_prior_records_everything(tree, tmp_path):          # invariant 7
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    plan = decide(lib, [])
    assert plan["changed"] == UNITS and "record all" in plan["units"]["a"]["why"][0]


def test_keys_not_bound_to_the_bytes_under_test_take_nothing(tree, tmp_path):   # invariants 1 and 3
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib)
    (lib / ("libmojolearn_unit_c.%s" % EXT)).write_bytes(b"rebuilt after the keys")
    plan = decide(lib, [prior])
    assert plan["changed"] == UNITS and not plan["bound"]
    (lib / ("libmojolearn_unit_c.%s" % EXT)).write_bytes(BYTES["c"])
    (lib / ("lib%s.unit-keys.json" % NAME)).unlink()   # a build of chosen units writes no keys
    assert decide(lib, [prior])["changed"] == UNITS


def test_an_equal_key_over_other_bytes_is_changed(tree, tmp_path):          # invariant 3, the same bytes
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    plan = decide(build(tmp_path / "lib1", keys_of(), dict(BYTES, c=b"another compile")), [prior])
    assert plan["changed"] == ["c"]
    plan = decide(build(tmp_path / "lib2", keys_of(), BYTES, helper=b"other owned math"), [prior])
    assert plan["changed"] == UNITS


def test_a_single_library_moves_every_unit_with_any_byte(tree, tmp_path):
    def single(d, front):
        d.mkdir(parents=True)
        (d / FRONT).write_bytes(front)
        (d / HELPER).write_bytes(b"owned math")
        doc = cs.keys_document(keys_of(), "host", "identical", [d / FRONT, d / HELPER])
        assert doc["form"] == "single"
        (d / ("lib%s.unit-keys.json" % NAME)).write_text(json.dumps(doc))
        return d
    prior = recorded(tmp_path / "prior", single(tmp_path / "s0", b"one compile"))
    assert decide(single(tmp_path / "s1", b"one compile"), [prior])["unchanged"] == UNITS
    assert decide(single(tmp_path / "s2", b"one compile, another family moved"), [prior])["changed"] == UNITS


def test_only_a_passed_whole_record_of_this_version_is_taken(tree, tmp_path):   # invariant 4
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "p1", lib, rcs={"a": 1, "b": 5})
    assert decide(lib, [prior])["changed"] == ["a", "b"]
    assert decide(lib, [prior], allow_owed=True)["changed"] == ["a"]
    docs = {"a": unit_doc("a", version="0.9.1"), "b": dict(unit_doc("b"), cells=[]), "c": dict(unit_doc("c"), exit=4)}
    assert decide(lib, [recorded(tmp_path / "p2", lib, docs=docs)])["changed"] == UNITS


def test_a_fast_record_never_stands_for_identical(tree, tmp_path):          # invariant 5
    fast = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of("fast"), BYTES, mode="fast"))
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES), [fast])
    assert plan["changed"] == UNITS


def test_another_harness_or_form_is_changed(tree, tmp_path):                # invariant 6
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib)
    (prior / "library-form").write_text("split %s harness=%s\n" % (NAME, "0" * 64))
    assert decide(lib, [prior])["changed"] == UNITS


def test_a_record_file_decides_as_its_run(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib, rcs={"b": 1})
    rec = R.pack(prior, tmp_path / "rec" / "cpu.record.json.gz")
    doc = json.loads(gzip.decompress(rec.read_bytes()))
    assert doc["format"] == R.RECORD_FORMAT and sorted(doc["units"]) == ["a", "c"]   # a failed unit is not packed
    assert decide(lib, [rec])["changed"] == decide(lib, [prior])["changed"] == ["b"]


def test_the_first_qualifying_prior_is_taken(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    stale = recorded(tmp_path / "stale", build(tmp_path / "old", keys_of(), dict(BYTES, a=b"old a")))
    good = recorded(tmp_path / "good", lib)
    plan = decide(lib, [stale, good])
    assert plan["unchanged"] == UNITS
    assert plan["units"]["a"]["from"] == R.label(good) and plan["units"]["c"]["from"] == R.label(stale)


# ---------------------------------------------------------------------------------------- audit changed-only (2026-12-10)
# Each test below fails when the check it names is removed from tools/release_changed.py (or the producer it names from
# tools/ops/capi_split.py / capi_wheel.py / tools/release_core_columns.py): the input is built so that every OTHER check
# passes.
def edit_keys(path, change):
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc))


def test_the_mode_check_itself_refuses_a_fast_prior_with_equal_keys(tree, tmp_path):       # invariant 5, its branch
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib)
    # equal unit keys, equal bytes, identical documents: only the prior keys' mode word says fast
    edit_keys(prior / "unit-keys.json", lambda d: d.update(mode="fast"))
    plan = decide(lib, [prior])
    assert plan["changed"] == UNITS and "host fast" in plan["units"]["a"]["why"][0]


def test_a_record_of_another_library_is_refused_by_name(tree, tmp_path):       # another vendor's / target's column
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib)
    other = "libmojolearn_core_sm_89_identical.%s" % EXT
    edit_keys(prior / "unit-keys.json", lambda d: (d.update(library=other),
                                                    d["libraries"].update({other: d["libraries"][FRONT]})))
    plan = decide(lib, [prior])
    assert plan["changed"] == UNITS and "record of %s" % other in plan["units"]["a"]["why"][0]


# ---------------------------------------------------------------------------------------- THE VERSION PROBE (reuse-probe)
# Each test below fails when the decider ignores the probe's fact (a version-free unit would stay CHANGED) or reads a
# fact it must not (a missing, bearing, unknown, other-bytes, other-lanes or non-transferable fact would take a unit).
OLD = "0.9.1"


def front_less(path):
    """Both sides' fronts keyed without the version (capi_split KEY_VERSION_MODULE's proof held)."""
    edit_keys(path, lambda d: [d["units"][u].update(front_less_version=True) for u in UNITS])


def old_prior(tmp_path, lib, name="prior", docs=None):
    """A recorded column of LIB's bytes at the previous version OLD (its documents and keys say OLD)."""
    prior = recorded(tmp_path / name, lib, docs=docs or {u: unit_doc(u, version=OLD) for u in UNITS})
    edit_keys(prior / "unit-keys.json", lambda d: d.update(version=OLD))
    front_less(prior / "unit-keys.json")
    front_less(lib / ("lib%s.unit-keys.json" % NAME))
    return prior


def fact(keys, lanes_by_unit, library=None, target="host", mode="identical", by_source=False):
    """A version-probe fact over KEYS' units (their key, or only their source key with by_source), each lane as given."""
    units = {}
    for u, lanes in lanes_by_unit.items():
        row = {"source_key": keys["units"][u].get("source_key"), "lanes": dict(lanes)}
        row["key"] = "not this column's key" if by_source else keys["units"][u]["key"]
        units[u] = row
    return {"format": R.FACT_FORMAT, "base_version": OLD, "probe_word": OLD + R.PROBE_SUFFIX,
            "library": library or keys.get("library"), "target": target, "mode": mode, "units": units}


def free(u):
    return {lane: R.FREE for lane in LANES[u]}


def test_a_prior_of_another_version_is_taken_only_on_the_version_probes_fact(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = old_prior(tmp_path, lib)
    plan = decide(lib, [prior])
    assert plan["changed"] == UNITS and "no version-probe fact of unit a" in plan["units"]["a"]["why"][0]
    # the probe found every lane of c free on these bytes (the prior's own fact): c alone is taken across the version
    keys = json.loads((prior / "unit-keys.json").read_text())
    (prior / "version-probe.json").write_text(json.dumps(fact(keys, {"c": free("c")})))
    plan = decide(lib, [prior])
    assert plan["unchanged"] == ["c"] and plan["changed"] == ["a", "b"]
    # the same fact read from the packed record (the record is where the release keeps it)
    rec = R.pack(prior, tmp_path / "rec" / "cpu.record.json.gz")
    assert json.loads(gzip.decompress(rec.read_bytes()))["version_probe"]["units"]["c"]["lanes"] == free("c")
    assert decide(lib, [rec])["unchanged"] == ["c"]
    # a front keyed WITH the version on one side: nothing is taken across it, whatever the fact says
    edit_keys(prior / "unit-keys.json", lambda d: d["units"]["c"].update(front_less_version=False))
    assert decide(lib, [prior])["changed"] == UNITS
    # (audit reuse-probe: kept from the replaced version_free test) a prior whose own document is not of its keys'
    # version is never taken, even with a free fact
    docs = {u: unit_doc(u, version=OLD) for u in UNITS}
    docs["c"] = unit_doc("c", version="0.9.0")
    prior3 = old_prior(tmp_path, lib, name="prior3", docs=docs)
    keys3 = json.loads((prior3 / "unit-keys.json").read_text())
    (prior3 / "version-probe.json").write_text(json.dumps(fact(keys3, {"c": free("c")})))
    assert "c" in decide(lib, [prior3])["changed"]


def test_a_version_bearing_or_unknown_lane_keeps_its_unit_changed(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = old_prior(tmp_path, lib)
    keys = json.loads((prior / "unit-keys.json").read_text())
    lanes = {"a": {"KMeans": R.FREE, "MiniBatchKMeans": R.BEARING}, "c": {"svd": R.UNKNOWN}, "b": free("b")}
    (prior / "version-probe.json").write_text(json.dumps(fact(keys, lanes)))
    plan = decide(lib, [prior])
    assert plan["unchanged"] == ["b"] and plan["changed"] == ["a", "c"]
    assert "MiniBatchKMeans bearing" in plan["units"]["a"]["why"][0]
    assert "svd unknown" in plan["units"]["c"]["why"][0]


def test_a_fact_of_other_bytes_or_other_lanes_is_not_read(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = old_prior(tmp_path, lib)
    keys = json.loads((prior / "unit-keys.json").read_text())
    doc = fact(keys, {"a": free("a"), "c": {"svd": R.FREE, "svd_extra": R.FREE}, "b": free("b")})
    doc["units"]["a"]["key"] = "0" * 64                       # a fact taken on other bytes of a
    (prior / "version-probe.json").write_text(json.dumps(doc))
    plan = decide(lib, [prior])
    assert plan["unchanged"] == ["b"] and plan["changed"] == ["a", "c"]
    assert "other bytes of unit a" in plan["units"]["a"]["why"][0]
    assert "other lanes than unit c's table" in plan["units"]["c"]["why"][0]
    # a probe that changed no word proves nothing: the whole fact is not read
    doc = fact(keys, {u: free(u) for u in UNITS})
    doc["probe_word"] = doc["base_version"]
    (prior / "version-probe.json").write_text(json.dumps(doc))
    assert decide(lib, [prior])["changed"] == UNITS


def test_another_columns_fact_transfers_in_identical_by_the_source_key_only(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = old_prior(tmp_path, lib)                         # this column's prior: no fact of its own
    keys = json.loads((prior / "unit-keys.json").read_text())
    now = R.bind(lib, NAME)
    now["form"] = R.form_line(lib, NAME)
    priors = R.load_priors([prior])
    cpu = "libmojolearn_core_cpu_column.so"                  # another column's library: the CPU column's fact
    taken = R.decide(UNITS, now, priors, lanes=LANES, facts=[fact(keys, {"c": free("c")}, library=cpu,
                                                                  by_source=True)])
    assert taken["unchanged"] == ["c"]
    # not outside identical: nothing is compared across vendors in fast, so nothing transfers
    fast = fact(keys, {"c": free("c")}, library=cpu, mode="fast", by_source=True)
    assert R.decide(UNITS, now, priors, lanes=LANES, facts=[fast])["changed"] == UNITS
    # other sources of c (the fact's source key is not the build's): not read
    other = fact(keys, {"c": free("c")}, library=cpu, by_source=True)
    other["units"]["c"]["source_key"] = "1" * 64
    plan = R.decide(UNITS, now, priors, lanes=LANES, facts=[other])
    assert plan["changed"] == UNITS and "other sources of unit c" in plan["units"]["c"]["why"][0]


def test_a_fast_columns_own_fact_takes_nothing_across_a_version(tree, tmp_path):     # audit reuse-probe
    # `identical` only on every path: a fast column's own fact (same library, same key) is not read either
    lib = build(tmp_path / "lib0", keys_of("fast"), BYTES, mode="fast")
    prior = old_prior(tmp_path, lib, docs={u: unit_doc(u, version=OLD, mode="fast") for u in UNITS})
    keys = json.loads((prior / "unit-keys.json").read_text())
    (prior / "version-probe.json").write_text(json.dumps(fact(keys, {"c": free("c")}, mode="fast")))
    plan = decide(lib, [prior])
    assert "c" in plan["changed"]
    assert any("identical columns only" in w for w in plan["units"]["c"]["why"])


def test_the_probe_word_moves_every_part_of_the_version():     # audit reuse-probe
    # a lane reading only major.minor (or a fixed-width cut) must move under the probe, not only under a real bump
    assert R.probe_word("0.9.1") == "1.10.2" + R.PROBE_SUFFIX
    assert R.probe_word("0.9.1") != "0.9.1" and not R.probe_word("0.9.1").startswith("0.9")
    assert R.probe_word("dev") == "probe-dev" + R.PROBE_SUFFIX


def test_one_source_byte_moves_the_source_key_and_the_column_does_not(tree, tmp_path):     # capi_split source_key
    k0 = keys_of()
    tree["x/c_only.mojo"] += "#"
    k1 = keys_of()
    assert k0["c"]["source_key"] != k1["c"]["source_key"] and k0["a"]["source_key"] == k1["a"]["source_key"]
    fast = keys_of("fast")
    assert fast["a"]["source_key"] == k1["a"]["source_key"] and fast["a"]["key"] != k1["a"]["key"]


def probe_out(tmp_path, lib, docs, probe_docs, word=None):
    """A column run (OUT) of LIB with documents DOCS and the probe's runs PROBE_DOCS ({unit: doc or None})."""
    out = recorded(tmp_path / "out", lib, docs=docs)
    w = R.probe_word(VERSION) if word is None else word
    (out / "probe").mkdir()
    (out / "probe" / "word").write_text(w + "\n")
    for u, doc in probe_docs.items():
        d = out / "probe" / "units" / u
        d.mkdir(parents=True)
        (d / "rc").write_text("0\n")
        if doc is not None:
            (d / "core-verify.json").write_text(json.dumps(doc))
    return out


def test_probe_fact_compares_each_lane_with_the_run(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    word = R.probe_word(VERSION)
    moved = unit_doc("a", version=word)
    moved["cells"][1]["digest"] = "f" * 64                    # MiniBatchKMeans digests the version
    probes = {"a": moved, "b": unit_doc("b", version=word), "c": None}
    out = probe_out(tmp_path, lib, None, probes)
    doc = R.probe_fact(out)
    assert doc["units"]["a"]["lanes"] == {"KMeans": R.FREE, "MiniBatchKMeans": R.BEARING}
    assert doc["units"]["b"]["lanes"] == free("b")
    assert doc["units"]["c"]["lanes"] == {"svd": R.UNKNOWN}   # the probe left no document
    keys = json.loads((out / "unit-keys.json").read_text())
    assert doc["units"]["b"]["key"] == keys["units"]["b"]["key"]
    assert doc["units"]["b"]["source_key"] == keys["units"]["b"]["source_key"]
    assert json.loads((out / "version-probe.json").read_text()) == doc
    # a probe whose documents do not carry the probe word (the word never reached the lanes) proves nothing
    (out / "probe" / "units" / "b" / "core-verify.json").write_text(json.dumps(unit_doc("b")))
    assert R.probe_fact(out)["units"]["b"]["lanes"] == {"Pipeline": R.UNKNOWN}
    # no bound keys: no fact
    (out / "unit-keys.json").unlink()
    assert R.probe_fact(out) is None


def test_plan_carries_the_priors_fact_and_the_probe_skips_that_unit(tree, tmp_path, monkeypatch):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    prior = recorded(tmp_path / "prior", lib)                # this version: every unit is taken
    keys = json.loads((prior / "unit-keys.json").read_text())
    doc = fact(keys, {"c": free("c")})
    doc["base_version"], doc["probe_word"] = VERSION, R.probe_word(VERSION)
    (prior / "version-probe.json").write_text(json.dumps(doc))
    monkeypatch.setattr(R, "index_lanes", lambda src=None: LANES)
    out = tmp_path / "run"
    assert R.main(["plan", "--lib-dir", str(lib), "--name", NAME, "--out", str(out), "--units", "a b c",
                   "--prior", str(prior), "--facts-column", ""]) == 0
    assert json.loads((out / "reuse-plan.json").read_text())["unchanged"] == UNITS
    assert json.loads((out / "units" / "c" / "version-fact.json").read_text())["lanes"] == free("c")
    assert not (out / "units" / "a" / "version-fact.json").exists()
    word, units, _why = R.probe_plan(out)
    assert word == R.probe_word(VERSION) and units == ["a", "b"]   # content probed once is never probed again
    # the carried row is in the run's fact without a probe of c
    assert R.probe_fact(out)["units"]["c"]["carried_from"] == R.label(prior)


def test_the_runtime_beside_the_library_is_bound_and_compared(tree, tmp_path):
    def with_runtime(d, data):
        lib = build(d, keys_of(), BYTES)
        (lib / ("libKGENCompilerRTShared.%s" % EXT)).write_bytes(data)
        edit_keys(lib / ("lib%s.unit-keys.json" % NAME),
                  lambda k: k.update(runtime={"libKGENCompilerRTShared.%s" % EXT: hashlib.sha256(data).hexdigest()}))
        return lib
    prior = recorded(tmp_path / "prior", with_runtime(tmp_path / "lib0", b"runtime 1"))
    assert decide(with_runtime(tmp_path / "lib1", b"runtime 1"), [prior])["unchanged"] == UNITS
    plan = decide(with_runtime(tmp_path / "lib2", b"runtime 2"), [prior])
    assert plan["changed"] == UNITS and "runtime" in plan["units"]["a"]["why"][0]
    lib3 = with_runtime(tmp_path / "lib3", b"runtime 1")
    (lib3 / ("libKGENCompilerRTShared.%s" % EXT)).write_bytes(b"swapped after the keys")
    plan = decide(lib3, [prior])
    assert not plan["bound"] and plan["changed"] == UNITS


def test_a_lane_calling_another_units_function_reaches_that_unit(tree, tmp_path, monkeypatch):
    src = cs.SRC
    (src / "core" / "function_schema_table.mojo").write_text(
        '    var lay = FunctionLayout(String("go"), String("fx.go"), String("t.c.v1"), 1, 0, 5, 30, 1)\n')
    (src / "x").mkdir(exist_ok=True)
    (src / "x" / "c_rows.mojo").write_text('comptime FN_C_ROUTE_TABLES = "t.c.v1"\n')
    (src / "core" / "verify_table_a.mojo").write_text('var call_function = String("fx.go")\n')
    m = {"units": [dict(u, function_rows=["x/c_rows.mojo"] if u["unit"] == "c" else []) for u in MAP["units"]]}
    keys = cs.verify_keys(m, "host", "identical")
    assert keys["a"]["reaches"] == ["c"]
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys, BYTES))
    tree["x/c_only.mojo"] += "#"                       # the function's code, in unit c
    moved = dict(BYTES, c=BYTES["c"] + b"!")
    plan = decide(build(tmp_path / "lib1", cs.verify_keys(m, "host", "identical"), moved), [prior])
    assert plan["changed"] == ["a", "c"] and plan["unchanged"] == ["b"]


def test_the_front_is_keyed_without_the_version_only_under_its_proof(tmp_path):     # D1, capi_split
    (tmp_path / "core").mkdir()
    (tmp_path / "capi").mkdir()
    module = tmp_path / "core" / "package_version.mojo"
    module.write_text('# GENERATED\n"""The version.\nOne literal."""\n\n# The package version.\n'
                      'comptime PACKAGE_VERSION: StaticString = "0.9.2"\n')
    (tmp_path / "capi" / "mojolearn_core_capi.mojo").write_text("from core.package_version import PACKAGE_VERSION\n")
    assert cs._version_skip_holds(tmp_path)
    (tmp_path / "core" / "other.mojo").write_text("from core.package_version import PACKAGE_VERSION\n")
    assert not cs._version_skip_holds(tmp_path)          # a second importer: a unit could compile it
    (tmp_path / "core" / "other.mojo").unlink()
    module.write_text(module.read_text() + "comptime OTHER = 1\n")
    assert not cs._version_skip_holds(tmp_path)          # more than the one word


def test_shipped_keys_name_the_relocated_bytes_only_when_the_chain_holds(tmp_path):    # D3, capi_wheel
    import capi_wheel as cw
    libs = tmp_path / "libs"
    libs.mkdir()
    front, unit, helper = "libmojolearn_core.so", "libmojolearn_unit_a.so", "libMojolearnMath.so"
    built = {front: b"built front", unit: b"built unit", helper: b"built math"}
    for f, data in built.items():
        (libs / f).write_bytes(data)
    sha = {f: hashlib.sha256(d).hexdigest() for f, d in built.items()}
    keys = {"schema": cw.KEYS_FORMAT, "library": front, "version": VERSION, "form": "split",
            "libraries": {front: sha[front], helper: sha[helper]},
            "units": {"a": {"key": "k", "file": unit, "library_sha256": sha[unit]}}}
    (libs / "libmojolearn_core.unit-keys.json").write_text(json.dumps(keys))
    shipped = {front: b"relocated front", unit: b"relocated unit", helper: b"relocated math",
               "libKGENCompilerRTShared.so": b"runtime", "units.json": b"{}"}
    per_project = {"mojolearn-core": ("core", {cw.LIBDIR + "/" + f: d for f, d in shipped.items()})}
    projects = (("mojolearn-core", "core", ("host",)),)
    out = tmp_path / "dist"
    assert cw.write_shipped_keys(libs, out, per_project, projects) == 1
    doc = json.loads((out / cw.SHIPPED_KEYS_DIR / "libmojolearn_core.unit-keys.json").read_text())
    assert doc["libraries"][front] == hashlib.sha256(b"relocated front").hexdigest()
    assert doc["built_libraries"][front] == sha[front]
    assert doc["units"]["a"]["library_sha256"] == hashlib.sha256(b"relocated unit").hexdigest()
    assert doc["runtime"] == {"libKGENCompilerRTShared.so": hashlib.sha256(b"runtime").hexdigest()}
    (libs / unit).write_bytes(b"rebuilt after the keys")       # the chain is broken: no shipped keys
    out2 = tmp_path / "dist2"
    assert cw.write_shipped_keys(libs, out2, per_project, projects) == 0
    assert not (out2 / cw.SHIPPED_KEYS_DIR / "libmojolearn_core.unit-keys.json").exists()


def test_the_keys_bundle_is_used_only_with_the_candidates_bytes(tmp_path):       # item 4, release_core_columns
    import release_core_columns as RCC
    lib = tmp_path / "lib"
    lib.mkdir()
    bundle = tmp_path / RCC.KEYS_BUNDLE
    bundle.write_text(json.dumps({FRONT: {"schema": R.KEYS_FORMAT, "library": FRONT}}))
    good = hashlib.sha256(bundle.read_bytes()).hexdigest()
    assert "every unit is recorded" in RCC.take_keys_bundle(bundle, lib, "0" * 64)
    assert "every unit is recorded" in RCC.take_keys_bundle(bundle, lib, "")
    assert "every unit is recorded" in RCC.take_keys_bundle(None, lib, good)
    assert not list(lib.glob("*.unit-keys.json"))
    assert "1 keys files" in RCC.take_keys_bundle(bundle, lib, good)
    assert (lib / ("lib%s.unit-keys.json" % NAME)).is_file()


def test_the_merge_takes_the_column_version_from_the_library(tmp_path, monkeypatch):     # D1, core_verify_merge
    import core_verify_merge as M
    monkeypatch.setattr(M, "index_counts", lambda: (2, {"a": 1, "c": 1}))
    out = tmp_path / "out"
    for u, version, reused in (("a", "0.9.2", False), ("c", "0.9.1", True)):
        d = out / "units" / u
        d.mkdir(parents=True)
        doc = {"format": M.EVIDENCE_FORMAT, "exit": 0, "provenance": {"version": version, "numeric_mode": "identical"},
               "cells": [{"lane": "L" + u}], "counts": {"matched": 1}}
        (d / "core-verify.json").write_text(json.dumps(doc))
        (d / "rc").write_text("0\n")
        if reused:
            (d / "reused").write_text("prior key k\n")
    (out / "unit-keys.json").write_text(json.dumps({"version": "0.9.2"}))
    assert M.merge(out, ["a", "c"]) == 0
    assert json.loads((out / "core-verify.json").read_text())["provenance"]["version"] == "0.9.2"
    # a unit that RAN with another version than the bound keys' is a coverage fault
    (out / "unit-keys.json").write_text(json.dumps({"version": "0.9.3"}))
    assert M.merge(out, ["a", "c"]) == M.EXIT_CANNOT_RUN


def test_index_lanes_reads_the_generated_index(tmp_path):
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "verify_table.mojo").write_text(
        'comptime VERIFY_LANE_NAMES: StaticString = "KMeans\\nPipeline\\nsvd"\n'
        'comptime VERIFY_LANE_PLACES: StaticString = "000000001000000200000"\n'
        'comptime VERIFY_TABLE_UNITS: StaticString = "a\\nb\\nc"\n')
    assert R.index_lanes(tmp_path) == {"a": ["KMeans"], "b": ["Pipeline"], "c": ["svd"]}
    (tmp_path / "core" / "verify_table.mojo").write_text("no index\n")
    assert R.index_lanes(tmp_path) == {}


# ---------------------------------------------------------------------------------------- THE RECORDS IN R2 (lane w504)
# A fresh box has no record of its own: the Mac hands the job a CORE_RECORDS_R2 map of the version's records in R2,
# fetched as priors and decided by the one decision, never loosened. No network: the GETs and PUTs are fakes.
ENV_SAFE = r"^[A-Z_][A-Z0-9_]*=[A-Za-z0-9_.,:/@+=%-]*$"   # tools/nvidia_central.sh env_kv_ok


def r2_env(entries, version=VERSION):
    """A CORE_RECORDS_R2 map of ENTRIES [(column, bytes listed, bytes served, object name)] and the fake GET."""
    served, parts = {}, ["v:%s" % version]
    for column, listed, data, name in entries:
        url = "https://r2.example/bucket/%s%s?X-Amz-Date=20261218&X-Amz-Signature=ab~cd" % (
            R.r2_prefix(version, column), name)
        parts.append("get:%s:%d:%s" % (column, len(listed), R._enc(url)))
        served[url] = data

    def getter(url):
        if url not in served:
            raise OSError("http 404")
        return served[url]
    return {R.R2_VAR: ",".join(parts)}, getter


def packed(tree, tmp_path, lib, name="run", rewrite=None):
    rec = R.pack(recorded(tmp_path / name, lib), tmp_path / ("%s-packed" % name) / "cpu.record.json.gz")
    data = rec.read_bytes()
    if rewrite:
        doc = json.loads(gzip.decompress(data))
        rewrite(doc)
        data = gzip.compress(json.dumps(doc, sort_keys=True).encode(), mtime=0)
    return data


NAME_R2 = "20261218T101500Z-a1b2c3-0123456789abcdef.record.json.gz"


def test_a_fresh_box_with_an_r2_record_of_equal_keys_takes_every_unit_and_runs_none(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    data = packed(tree, tmp_path, lib)
    assert json.loads(gzip.decompress(data))["keys"]["version"] == VERSION
    env, getter = r2_env([("cpu", data, data, NAME_R2)])
    store, root = tmp_path / "fresh-box-store", tmp_path / "no-tree"
    found = R.prior_records("cpu", store=store, root=root, environ=env, getter=getter)
    assert found == [store / "cpu" / R.R2_CACHE / NAME_R2]
    assert R.priors_line(found, store=store, root=root) == "priors 1 (box 0, R2 1, tree 0)"
    plan = decide(lib, found)
    assert plan["changed"] == [] and plan["unchanged"] == UNITS
    # fetched once: a second lookup on the same box reads the cache, not the network
    assert R.prior_records("cpu", store=store, root=root, environ=env, getter=lambda u: b"") == found
    # the box's own record of the same bytes is not offered twice
    (store / "cpu" / "mine.record.json.gz").write_bytes(data)
    again = R.prior_records("cpu", store=store, root=root, environ=env, getter=getter)
    assert again == [store / "cpu" / "mine.record.json.gz"]
    assert R.priors_line(again, store=store, root=root) == "priors 1 (box 1, R2 0, tree 0)"


def test_one_changed_unit_on_a_fresh_box_runs_exactly_its_lanes(tree, tmp_path):
    data = packed(tree, tmp_path, build(tmp_path / "lib0", keys_of(), BYTES))
    env, getter = r2_env([("cpu", data, data, NAME_R2)])
    found = R.prior_records("cpu", store=tmp_path / "s", root=tmp_path / "t", environ=env, getter=getter)
    plan = decide(build(tmp_path / "lib1", keys_of(), dict(BYTES, c=b"another compile of c")), found)
    assert plan["changed"] == ["c"] and plan["unchanged"] == ["a", "b"]
    assert plan["lanes_changed"] == len(LANES["c"]) and plan["units"]["a"]["from"] == R.label(found[0])


def test_an_r2_record_of_another_version_or_column_is_refused(tree, tmp_path, capsys):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    old = packed(tree, tmp_path, lib, rewrite=lambda d: d["keys"].update(version="0.9.1"))
    good = packed(tree, tmp_path, lib, name="run2")
    env, getter = r2_env([("cpu", old, old, NAME_R2), ("ptx", good, good, "20261218T101600Z-d4e5f6-x.record.json.gz")])
    store = tmp_path / "s"
    assert R.prior_records("cpu", store=store, root=tmp_path / "t", environ=env, getter=getter) == []
    assert R.prior_records("ptx", store=store, root=tmp_path / "t", environ=env, getter=getter) == []
    err = capsys.readouterr().err
    assert "is refused: it is a record of version 0.9.1, not %s (the map's); it takes no part" % VERSION in err
    assert "is refused: it is a record of host identical, not the ptx column's sm_80 identical" in err
    assert not list((store / "cpu" / R.R2_CACHE).iterdir())     # a refused record is not kept
    plan = decide(lib, [])
    assert plan["changed"] == UNITS and "record all" in plan["units"]["a"]["why"][0]


def test_a_corrupt_or_truncated_r2_record_is_refused_and_the_column_runs_in_full(tree, tmp_path, capsys):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    data = packed(tree, tmp_path, lib)
    garbage = bytes(len(data))
    env, getter = r2_env([("cpu", data, data[:-7], NAME_R2),
                          ("cpu", data, garbage, "20261218T101400Z-000000-y.record.json.gz"),
                          ("cpu", data, data, "20261218T101300Z-111111-gone.record.json.gz")])
    env[R.R2_VAR] = env[R.R2_VAR].replace("gone.record", "missing.record")   # a listed object the GET cannot serve
    found = R.prior_records("cpu", store=tmp_path / "s", root=tmp_path / "t", environ=env, getter=getter)
    assert found == []
    err = capsys.readouterr().err
    assert "is refused: it is truncated or damaged: %d bytes fetched, %d listed" % (len(data) - 7, len(data)) in err
    assert "is refused: it is not a readable gzip of a JSON record" in err
    assert "could not be fetched (http 404): it takes no part" in err
    assert decide(lib, found)["changed"] == UNITS


def test_a_map_is_plain_characters_newest_first_and_reads_back(tmp_path):
    import datetime
    import re as _re
    when = datetime.datetime(2026, 12, 18, tzinfo=datetime.timezone.utc)

    class Signer:
        def url(self, method, key, secs, query=None):
            return "https://acct.r2.cloudflarestorage.com/bucket/%s?X-Amz-Credential=k%%2F2026&X-Amz-Signature=%s~" % (
                key, method.lower())
    prefix = R.r2_prefix("0.9.2", "cuda")
    objs = [(prefix + "%02d-r.record.json.gz" % i, when + datetime.timedelta(minutes=i), 100 + i) for i in range(6)]
    objs.append((prefix + "notes.txt", when + datetime.timedelta(hours=1), 5))
    value = R.r2_map("0.9.2", ["cuda", "ptx"], {"cuda": "f" * 64}, newest=4, signer=Signer(),
                     lister=lambda p: objs if p == prefix else [], now=when)
    assert _re.match(ENV_SAFE, "%s=%s" % (R.R2_VAR, value))
    got, problems = R.parse_r2_map(value)
    assert problems == [] and got["version"] == "0.9.2" and "ptx" not in got["get"]
    assert [(size, name) for size, _u, name in got["get"]["cuda"]] == [
        (105, "05-r.record.json.gz"), (104, "04-r.record.json.gz"), (103, "03-r.record.json.gz"),
        (102, "02-r.record.json.gz")]
    assert got["get"]["cuda"][0][1].endswith("X-Amz-Signature=get~")
    assert sorted(got["put"]) == ["cuda", "ptx"]
    assert got["put"]["cuda"].startswith("https://acct.r2.cloudflarestorage.com/bucket/" + prefix + "20261218T000000Z-")
    assert "-ffffffffffffffff.record.json.gz?" in got["put"]["cuda"] and "-unbuilt.record.json.gz?" in got["put"]["ptx"]
    with pytest.raises(ValueError):
        R.r2_map("0.9.2 x", ["cuda"], signer=Signer(), lister=lambda p: [])
    with pytest.raises(ValueError):
        R.r2_map("0.9.2", ["vulkan"], signer=Signer(), lister=lambda p: [])
    # an entry that cannot be read takes no part, the others do; a map with no version uses nothing
    got, problems = R.parse_r2_map(value + ",bogus:1")
    assert len(problems) == 1 and len(got["get"]["cuda"]) == 4
    got, problems = R.parse_r2_map(value.split(",", 1)[1])
    assert got["get"] == {} and got["put"] == {} and "names no version" in problems[-1]


def test_store_puts_the_record_of_its_version_only(tree, tmp_path, capsys):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    run = recorded(tmp_path / "run", lib)
    put = []
    url = "https://r2.example/bucket/%sx.record.json.gz?X-Amz-Signature=1" % R.r2_prefix(VERSION, "cpu")
    env = {R.R2_VAR: "v:%s,put:cpu:%s" % (VERSION, R._enc(url))}
    dest = R.store(run, "cpu", tmp_path / "store", environ=env, putter=lambda u, p: put.append((u, Path(p))) or 200)
    assert dest is not None and put == [(url, dest)]
    assert "the cpu record put in R2 under %s" % R.r2_prefix(VERSION, "cpu") in capsys.readouterr().err
    put.clear()
    env = {R.R2_VAR: "v:0.9.9,put:cpu:%s" % R._enc(url)}
    R.store(run, "cpu", tmp_path / "store", environ=env, putter=lambda u, p: put.append(u) or 200)
    assert put == [] and "not put in R2: it is a record of version %s, not 0.9.9" % VERSION in capsys.readouterr().err
    # no map: the store is local only, as before
    assert R.store(run, "cpu", tmp_path / "store", environ={}, putter=lambda u, p: put.append(u) or 200)
    assert put == []


def test_the_r2_columns_are_the_release_columns():
    import release_core_columns as RCC
    assert R.COLUMN_TARGETS == {w: (row[1], "identical") for w, row in RCC.COLUMNS.items()}
