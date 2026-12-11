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
    monkeypatch.setattr(cs, "closure", lambda t, root: ([t / p for p in REACH[root]], []))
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
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES), [prior])
    assert plan["changed"] == UNITS and plan["unchanged"] == []
    assert plan["lanes_changed"] == sum(len(v) for v in LANES.values())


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


def test_a_prior_of_another_version_is_changed_unless_version_free(tree, tmp_path):    # D1
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    docs = {u: unit_doc(u, version="0.9.1") for u in UNITS}
    prior = recorded(tmp_path / "prior", lib, docs=docs)
    edit_keys(prior / "unit-keys.json", lambda d: d.update(version="0.9.1"))
    plan = decide(lib, [prior])
    assert plan["changed"] == UNITS and "not known to be version-free" in plan["units"]["a"]["why"][0]
    # the generated fact on both sides: only the marked unit is taken across the version (its bytes, key and record
    # are the prior's); the others stay CHANGED
    keys_file = lib / ("lib%s.unit-keys.json" % NAME)
    edit_keys(keys_file, lambda d: (d["units"]["c"].update(version_free=True, front_less_version=True),
                                    [d["units"][u].update(front_less_version=True) for u in UNITS]))
    edit_keys(prior / "unit-keys.json", lambda d: [d["units"][u].update(front_less_version=True) for u in UNITS])
    plan = decide(lib, [prior])
    assert plan["unchanged"] == ["c"] and plan["changed"] == ["a", "b"]
    # a prior whose own document is not of its keys' version is never taken
    docs["c"] = unit_doc("c", version="0.9.0")
    prior2 = recorded(tmp_path / "prior2", lib, docs=docs)
    edit_keys(prior2 / "unit-keys.json", lambda d: (d.update(version="0.9.1"),
                                                     [d["units"][u].update(front_less_version=True) for u in UNITS]))
    assert "c" in decide(lib, [prior2])["changed"]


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
