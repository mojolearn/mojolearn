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


import verify_data as VD  # noqa: E402  (lane w591: the verify's data files)


def _write_table(models, unit, reach, lanes=0):
    """A unit's verify table data file (tools/ops/verify_data.py) naming REACH in its reach entry."""
    (models / VD.table_name(unit)).write_bytes(VD.encode("table", unit, [
        ("unit", unit), ("layout", "1"), ("lanes", str(lanes)), ("reach", "\n".join(reach))]))


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """The sources the fake stage writes (mutable between keyings), and the checkout's inputs the key reads."""
    files = {p: "source of %s\n" % p for paths in REACH.values() for p in paths}
    src = tmp_path / "src"
    (src / "capi").mkdir(parents=True)
    (src / "capi" / "VERSION.txt").write_text(VERSION + "\n")
    (src / "core" / "verify_references").mkdir(parents=True)
    models = tmp_path / "python_capi" / "mojolearn_capi" / "models"   # lane w591: the verify's data files
    models.mkdir(parents=True)
    for u in UNITS:
        (src / "core" / "verify_references" / ("%s.json" % u)).write_text('{"lanes": {}}\n')
        # unit b's lanes build a nested KMeans: its verdict reaches unit a (capi_split._reached_units)
        _write_table(models, u, ["KMeans"] if u == "b" else [])

    def stage(m, dest):
        for rel, text in files.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(text)
        return [("front", "capi/mojolearn_core_capi.mojo")] + [(u, "capi/split/unit_%s.mojo" % u) for u in UNITS]
    monkeypatch.setattr(cs, "stage", stage)
    # (skip: the fast-only files whose imports the walk does not follow, capi_split.closure; none in this tree)
    monkeypatch.setattr(cs, "closure", lambda t, root, parsed=None, skip=(): ([t / p for p in REACH[root]], []))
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
    tree["x/a_kernel.mojo"] += "x"          # one byte in unit a's kernel
    moved = dict(BYTES, a=BYTES["a"] + b"!")  # its compile moves unit a's library
    plan = decide(build(tmp_path / "lib1", keys_of(), moved), [prior])
    # a moved; b's lanes build a nested KMeans of unit a, so b's verdict can have changed too; c cannot
    assert plan["changed"] == ["a", "b"] and plan["unchanged"] == ["c"]
    assert plan["lanes_changed"] == len(LANES["a"]) + len(LANES["b"])
    assert plan["units"]["c"]["from"] == R.label(prior)


def test_one_byte_of_the_shared_core_changes_every_lane(tree, tmp_path):
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    tree["core/front_only.mojo"] += "x"     # the front's own code: every unit's lanes run through it
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES, front=b"front library, another compile"), [prior])
    assert plan["changed"] == UNITS and plan["unchanged"] == []
    assert plan["lanes_changed"] == sum(len(v) for v in LANES.values())
    assert "the front is not the prior's bytes" in " ".join(plan["units"]["c"]["why"])


def test_a_comment_moves_no_verify_key_and_the_verifys_own_data_does(tree, monkeypatch):
    """lane w984: the verify row key reads a module by its code (tools/ops/core_reach.py BY THEIR CODE), so a comment in
    the front, in a unit or in a unit its lanes reach re-runs nothing; the unit's references are data, read by their
    bytes; under a flag that asks for assertions a module is read by its bytes again."""
    def keys(field="key"):
        return {u: row[field] for u, row in keys_of().items()}
    before, source = keys(), keys("source_key")
    for rel in ("core/front_only.mojo", "x/a_kernel.mojo", "core/shared.mojo"):
        tree[rel] = "# why\n" + tree[rel] + "\n# more\n"
    assert keys() == before and keys("source_key") == source
    (cs.SRC / "core" / "verify_references" / "c.json").write_text('{"lanes": {} }\n')
    now = keys()
    assert [u for u in UNITS if now[u] != before[u]] == ["c"]
    monkeypatch.setattr(cs, "target_flags", lambda target, mode: ["-D", "ASSERT=all"])
    raw = keys()
    tree["x/a_kernel.mojo"] += "# again\n"
    assert [u for u in UNITS if keys()[u] != raw[u]] == ["a", "b"]


def test_a_source_edit_that_compiles_to_the_same_bytes_changes_no_lane(tree, tmp_path):
    """THE BUILT BYTES DECIDE WHEN THE KEY MOVED (2026-12-16): every unit's key moved with the front's source, and the
    front, every unit and the helper are the prior's bytes (the edit compiled to the same code: a `fast`-only edit of a
    file the identical libraries import): every unit is taken. One library of other bytes and its unit runs again."""
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    before = keys_of()
    tree["core/front_only.mojo"] += "x"
    assert all(keys_of()[u]["key"] != before[u]["key"] for u in UNITS)
    plan = decide(build(tmp_path / "lib1", keys_of(), BYTES), [prior])
    assert plan["changed"] == [] and plan["unchanged"] == UNITS
    plan = decide(build(tmp_path / "lib2", keys_of(), dict(BYTES, c=BYTES["c"] + b"!")), [prior])
    assert plan["changed"] == ["c"] and "its key moved" in " ".join(plan["units"]["c"]["why"])
    plan = decide(build(tmp_path / "lib3", keys_of(), BYTES, helper=b"other owned math"), [prior])
    assert plan["changed"] == UNITS


def test_a_verify_test_edit_runs_its_unit_only_and_moves_no_library(tree, tmp_path):
    """lane w591 (AGENTS.md part 5 "Compilation and verification are untangled"): one test edited in unit a's table
    (its data file; nothing compiled) moves a's key and its verify_part only, never a product key; every library is
    the prior's bytes, yet a runs again (its data is in no library's bytes) and b and c are taken. A reference
    recorded for c alone runs c alone."""
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys_of(), BYTES))
    before = keys_of()
    models = cs.verify_models()
    _write_table(models, "a", ["Edited"])   # a name of no class: the reach is unchanged
    after = keys_of()
    assert [u for u in UNITS if after[u]["key"] != before[u]["key"]] == ["a"]
    assert all(after[u]["product_key"] == before[u]["product_key"] for u in UNITS)
    assert [u for u in UNITS if after[u]["verify_part"] != before[u]["verify_part"]] == ["a"]
    plan = decide(build(tmp_path / "lib1", after, BYTES), [prior])
    assert plan["changed"] == ["a"] and plan["unchanged"] == ["b", "c"]
    assert "its verify data" in " ".join(plan["units"]["a"]["why"])
    (cs.SRC / "core" / "verify_references" / "c.json").write_text('{"lanes": {"function:svd": "%s"}}\n' % ("ab" * 32))
    plan = decide(build(tmp_path / "lib2", keys_of(), BYTES), [prior])
    assert plan["changed"] == ["a", "c"] and plan["unchanged"] == ["b"]


#: the verify's data of the synthetic tree: which fixture each test's row names, and the fixtures (audit w1111a)
DATA_TESTS = {"a": [("KMeans", 0), ("MiniBatchKMeans", 1)], "b": [("Pipeline", 0)], "c": [("svd", 2)]}
DATA_FIXTURES = [("shared", 1.0), ("counts", 2.0), ("fields", 3.0), ("spare", 4.0)]


def _write_data(models, tests=DATA_TESTS, fixtures=DATA_FIXTURES, **more):
    from test_verify_data import _models  # (this directory: pytest puts it on the path) its index and tables writer
    _models(models, tests, fixtures, **more)


def test_every_way_a_test_reads_data_moves_the_real_key_of_every_unit_that_reads_it(tree, tmp_path):
    """audit w1111a: capi_split.verify_keys over an index with tables: each way a test's run reads data, changed alone, moves
    the key, the verify part and the source key of exactly the units that read it, and no product key; and release_changed
    then runs those units though every library is the prior's bytes."""
    models = cs.verify_models()
    twins = {"Pipeline": "svd"}   # b's test is compared with c's
    owners = {"MiniBatchKMeans": "KMeans"}

    def write(**more):
        _write_data(models, **{"twins": twins, "owners": owners, **more})
    write()
    before = keys_of()
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", before, BYTES))

    def with_fixture(which, value):
        return [(name, value if k == which else x) for k, (name, x) in enumerate(DATA_FIXTURES)]

    def packaged(rel):
        (models / rel).parent.mkdir(parents=True, exist_ok=True)
        (models / rel).write_bytes(b"a packaged file")
    ways = {
        "a fixture two units' rows name": (lambda: write(fixtures=with_fixture(0, 9.0)), ["a", "b"]),
        "a fixture one row names": (lambda: write(fixtures=with_fixture(1, 9.0)), ["a"]),
        "a fixture the row of a test compared with names": (lambda: write(fixtures=with_fixture(2, 9.0)), ["b", "c"]),
        "a fixture no row names": (lambda: write(fixtures=with_fixture(3, 9.0)), UNITS),
        "a file a test carries": (lambda: write(carried={"KMeans": "a file's bytes"}), ["a"]),
        "a file the test compared with carries": (lambda: write(carried={"svd": "a file's bytes"}), ["b", "c"]),
        "the reference in the index": (lambda: write(references={"KMeans": "a" * 64}), ["a"]),
        "a packaged model": (lambda: packaged("net.onnx"), UNITS),
        "a packaged file in a directory of its own": (lambda: packaged("tokenizer/vocab.json"), UNITS),
        "a row that does not read": (lambda: write(broken=("svd",)), UNITS),   # (what it names is not known)
    }
    for n, (way, (change, moved)) in enumerate(ways.items()):
        change()
        after = keys_of()
        for field in ("key", "verify_part", "source_key"):
            assert [u for u in UNITS if after[u][field] != before[u][field]] == moved, (way, field)
        assert all(after[u]["product_key"] == before[u]["product_key"] for u in UNITS), way
        plan = decide(build(tmp_path / ("lib%d" % (n + 1)), after, BYTES), [prior])
        assert plan["changed"] == moved, way
        for rel in ("net.onnx", "tokenizer/vocab.json"):
            (models / rel).unlink(missing_ok=True)
        write()
    assert keys_of() == before
    # what makes a call's array at run time is the front's code: every unit's
    tree["core/front_only.mojo"] += "x"
    assert all(keys_of()[u]["key"] != before[u]["key"] for u in UNITS)


def test_a_word_moves_the_keys_of_the_units_that_read_it_and_the_fronts_word_every_key(tree, monkeypatch):
    """lane w1427 (tools/ops/mojo_words.py; capi_split.verify_keys): the front reads one word of a module of words, unit a
    another. A word added to the module moves no key. Unit a's word moves a's key and b's, whose tests name a class of a,
    and not c's. The front's word moves every key: the front runs every test, so what it reads is in every group's key.
    And a unit whose file takes the module itself holds every word of it."""
    root, unit_a, unit_c = "capi/mojolearn_core_capi.mojo", "capi/split/unit_a.mojo", "capi/split/unit_c.mojo"
    monkeypatch.setitem(REACH, root, REACH[root] + ["core/words.mojo"])
    monkeypatch.setitem(REACH, unit_a, REACH[unit_a] + ["core/words.mojo"])
    words = "comptime FRONT_WORD = 1\ncomptime A_WORD = 2\n"
    tree["core/words.mojo"] = words
    tree["core/front_only.mojo"] = "from core.words import FRONT_WORD\n\ndef front() -> Int:\n    return FRONT_WORD\n"
    tree["x/a_kernel.mojo"] = "from core.words import A_WORD\n\ndef a() -> Int:\n    return A_WORD\n"
    before = keys_of()
    tree["core/words.mojo"] = words + "comptime MORE = 3\n"
    after = keys_of()
    for field in ("key", "source_key", "product_key"):
        assert _moved(before, after, field) == [], field
    tree["core/words.mojo"] = words.replace("A_WORD = 2", "A_WORD = 20")
    after = keys_of()
    assert _moved(before, after) == ["a", "b"] and _moved(before, after, "product_key") == ["a"]
    tree["core/words.mojo"] = words.replace("FRONT_WORD = 1", "FRONT_WORD = 10")
    after = keys_of()
    assert _moved(before, after) == UNITS and _moved(before, after, "product_key") == UNITS
    tree["core/words.mojo"] = words
    tree["x/c_only.mojo"] = "import core.words\n\ndef c() -> Int:\n    return core.words.A_WORD\n"
    monkeypatch.setitem(REACH, unit_c, REACH[unit_c] + ["core/words.mojo"])
    before = keys_of()
    tree["core/words.mojo"] = words + "comptime MORE = 3\n"
    assert _moved(before, keys_of()) == ["c"]


SCHEMA_WORD, SCHEMA_READ = "core/member_schema_hash.mojo", "core/package_version_read.mojo"


@pytest.fixture
def schema_tree(tree, monkeypatch):
    """The synthetic tree with the whole schema's word where the library holds it (lane w1113): its one-line module, which
    the C root and the verify import, the run-time reader and one of its callers, all in the front; and unit a's schema rows."""
    root, unit_a = "capi/mojolearn_core_capi.mojo", "capi/split/unit_a.mojo"
    monkeypatch.setitem(REACH, root, REACH[root] + [SCHEMA_WORD, SCHEMA_READ, "core/core_verify.mojo"])
    monkeypatch.setitem(REACH, unit_a, REACH[unit_a] + ["core/member_schema_rows_a.mojo"])
    tree[root] = "from core.member_schema_hash import SCHEMA_HASH\n"
    tree[SCHEMA_WORD] = '# GENERATED\n"""The hash of the whole schema."""\n\ncomptime SCHEMA_HASH = 11\n'
    tree[SCHEMA_READ] = 'def schema_hash() -> Int:\n    var found = library.get_symbol[UInt8]("mojolearn_core_schema_hash")\n'
    tree["core/core_verify.mojo"] = ("from core.member_schema_hash import SCHEMA_HASH\n"
                                     "from core.package_version_read import schema_hash, SCHEMA_HASH_UNKNOWN\n"
                                     "var word_now = schema_hash()\n")
    tree["core/member_schema_rows_a.mojo"] = 'comptime _R0: StaticString = "a class of unit a"\n'
    write_manifest()
    return tree


def write_manifest(clusters=8, held=None, solver="auto"):
    """capi/mojolearn_api.json of the synthetic tree: unit a's class, unit b's (its None standing for the class HELD), and
    a function."""
    default = {"default_estimator": {"name": held, "params": {}}} if held else {}
    (cs.SRC / "capi" / "mojolearn_api.json").write_text(json.dumps({
        "estimators": [{"name": "KMeans", "params": [{"name": "n_clusters", "default": clusters}]},
                       {"name": "Pipeline", "params": [dict({"name": "final", "default": None}, **default)]}],
        "functions": [{"path": "linalg.svd", "signature": [{"name": "solver", "default": solver}]}]}))


def _moved(before, after, field="key"):
    return [u for u in UNITS if after[u][field] != before[u][field]]


def test_one_familys_schema_edit_runs_the_groups_that_read_it_only(schema_tree, tmp_path):
    """lane w1113 (tools/ops/capi_split.py KEY_SCHEMA_MODULE): an edit of one family's schema moves the word of the whole
    schema and that family's rows. The word alone moves no key though the front's bytes move; the rows move unit a's key
    and b's, whose tests name a class of a, and not c's; the front's code moves every one."""
    tree = schema_tree
    before = keys_of()
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", before, BYTES))
    tree[SCHEMA_WORD] = tree[SCHEMA_WORD].replace("= 11", "= 12")
    after = keys_of()
    for field in ("key", "source_key", "product_key", "verify_part"):
        assert _moved(before, after, field) == [], field
    plan = decide(build(tmp_path / "lib1", after, BYTES, front=b"front library with another word"), [prior])
    assert plan["changed"] == [] and plan["unchanged"] == UNITS
    tree["core/member_schema_rows_a.mojo"] = tree["core/member_schema_rows_a.mojo"].replace("of unit a", "of unit a, moved")
    after = keys_of()
    assert _moved(before, after) == _moved(before, after, "source_key") == ["a", "b"]
    assert _moved(before, after, "product_key") == ["a"]
    plan = decide(build(tmp_path / "lib2", after, dict(BYTES, a=b"unit a with other rows"),
                        front=b"front library with another word"), [prior])
    assert plan["changed"] == ["a", "b"] and plan["unchanged"] == ["c"]
    now = keys_of()
    tree["core/core_verify.mojo"] += "var more = 1\n"   # the front's code, in a module that holds the word
    assert _moved(now, keys_of()) == UNITS


@pytest.mark.parametrize("rel, text", [
    ("x/c_only.mojo", "from core.member_schema_hash import SCHEMA_HASH\n"),              # an importer that is no reader of it
    ("x/c_only.mojo", "import core.member_schema_hash\n"),
    ("x/c_only.mojo", "from core import member_schema_hash\n"),
    ("x/c_only.mojo", "from core.core_verify import SCHEMA_HASH\n"),                      # the word by another module's name
    (SCHEMA_WORD, "comptime OTHER = 1\n"),                                               # more than the one line
    ("x/c_only.mojo", "from core.package_version_read import schema_hash\nvar w = schema_hash()\n"),   # a fourth caller
    ("x/c_only.mojo", "from core.package_version_read import schema_hash as w\n"),
    ("x/c_only.mojo", 'var w = _symbol(library, "mojolearn_core_schema_hash")\n'),        # the C entry by its name
    # audit w1113a: a module that may hold the word hands it on under another name, or by its address
    ("core/core_verify.mojo", "comptime WORD = SCHEMA_HASH\n"),
    ("core/core_verify.mojo", "def library_word() -> Int:\n    return schema_hash()\n"),
    ("core/core_verify.mojo", "var at = Int(Pointer(to=word_now))\n"),
    ("core/core_verify.mojo", "from core.member_schema_hash import SCHEMA_HASH as WORD\n"),
    (SCHEMA_READ, "comptime ANY = SCHEMA_HASH\n"),
    ("x/c_only.mojo", "from core.member_schema_hash import *\n"),
    ("x/c_only.mojo", 'var w = _symbol(library, "mojolearn_core_" + "schema_hash")\n'),    # the entry's name in two parts
    ("x/c_only.mojo", "from core.package_version_read import _HASH_SLOT\n"),               # where the answers are kept
    ("x/a_kernel.mojo", "from core.package_version_read import schema_hash\n"),            # a reader in a unit
    ("core/member_schema_rows_a.mojo", "comptime SCHEMA_HASH = 7\n"),                      # the name in a generated file
    ("core/member_schema_rows_a.mojo", "comptime _BUILT_OF = 11\n"),                       # the number, under any name
])
def test_a_reader_of_the_schemas_word_the_proof_does_not_know_keys_it_again(schema_tree, rel, text):
    """The proof is asked of the staged tree each time: with any other way to the word, an edit of the word alone moves
    every key again."""
    tree = schema_tree
    assert cs_holds(tree)
    tree[rel] += text
    assert not cs_holds(tree)
    before = keys_of()
    tree[SCHEMA_WORD] = tree[SCHEMA_WORD].replace("= 11", "= 12")
    assert _moved(before, keys_of()) == UNITS


def cs_holds(files):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for rel, text in files.items():
            (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
            (Path(d) / rel).write_text(text)
        return cs._schema_skip_holds(Path(d))


def test_the_harness_reads_what_the_verify_command_runs(tmp_path):
    """lane w1113: the generated Python modules are written again by an edit of any family's schema, and the harness digest
    (invariant 6) held them whole: no unit was taken after one. It reads the verify's functions and its section of them, the
    constants less the whole schema's word, and no estimator; every hand-written file whole, and a form it does not know
    whole."""
    package = tmp_path / "python_capi" / "mojolearn_capi"
    package.mkdir(parents=True)
    generated = "# GENERATED by tools/ops/gen_adapters.py --lang python from capi/mojolearn_api.json; do not edit.\n"
    block = "_F_%s = _Function('%s', {})\n_FD_F_%s = (None,)\n\n\ndef %s(x):\n    return _function_call(_F_%s, x)\n\n"

    def functions(*names):
        return "".join(block % (n, n, n, n.rpartition("_")[2], n) for n in names)
    files = {"_runtime.py": "def _function_call(f, x):\n    return x\n",
             "__main__.py": generated + "SPECS = {'verification.lanes': []}\n",
             "_generated_constants.py": generated + "SCHEMA_HASH = 11\nABI_VERSION = 17\n",
             "_generated_estimators.py": generated + "class Ridge:\n    pass\n",
             "_generated_functions.py": generated + "from ._runtime import _Function\n\n"
             + functions("metrics_r2", "verification_lanes", "verification_env", "stats_zoo")
             + "from ._runtime import _verify_columns\n\n\ndef verify():\n    pass\n\n\nFUNCTIONS = {\n 'metrics': 1}\n"
             "_FUNCTIONS = (_F_metrics_r2,)\n\n\nclass stats_zoo_frozen:\n    pass\n"}

    def digest(name=None, old="", new=""):
        for f, text in files.items():
            assert f != name or text.count(old) == 1, (f, old)
            (package / f).write_text(text.replace(old, new) if f == name else text)
        return R.harness_digest(tmp_path)
    whole = digest()
    for name, old, new in (("_generated_constants.py", "SCHEMA_HASH = 11", "SCHEMA_HASH = 12"),
                           ("_generated_estimators.py", "class Ridge:\n", "class Ridge:\n    demo = True\n"),
                           ("_generated_functions.py", "('metrics_r2', {})", "('metrics_r2', {'more': 1})"),
                           ("_generated_functions.py", "def zoo(x):", "def zoo(x, y=None):"),
                           ("_generated_functions.py", " 'metrics': 1}", " 'metrics': 1, 'added': 2}"),
                           ("_generated_functions.py", "class stats_zoo_frozen:", "class stats_zoo_kept:")):
        assert digest(name, old, new) == whole, (name, new)
    # audit w1113a: the import runs the module-level statements of both modules. A value changed there is a schema's edit;
    # a new kind of statement is the generator's, and it could change the runtime every verify call goes through
    for name in ("_generated_estimators.py", "_generated_functions.py"):
        end = files[name][-20:]
        for more in ("_runtime._function_call = zoo\n", "_patch(1)\n", "from . import _other\n", "X = _made(1)\n",
                     "class More(_Base):\n    pass\n", "@_kept\n", "if True:\n    pass\n"):
            assert digest(name, end, end + more) != whole, (name, more)
        assert digest(name, end, end + "class More:\n    pass\n") == whole, name
    for name, old, new in (("_runtime.py", "return x", "return [x]"),
                           ("__main__.py", "'verification.lanes': []", "'verification.lanes': [1]"),
                           ("_generated_constants.py", "ABI_VERSION = 17", "ABI_VERSION = 18"),
                           ("_generated_functions.py", "import _Function\n", "import _Function, _more\n"),
                           ("_generated_functions.py", "('verification_lanes', {})", "('verification_lanes', {'q': 1})"),
                           ("_generated_functions.py", "def env(x):", "def env(x, y=None):"),
                           ("_generated_functions.py", "def verify():\n    pass", "def verify():\n    return 1")):
        assert digest(name, old, new) != whole, (name, new)
    # the docstrings are rows of one table at the module's head and names of rows above each def: another family's doc moves
    # both and no digest; what the table is handed to, and a decorator of another name, are the generator's
    table = "_DOC_LINES = (\n    'aaaaaaaaA score.',\n)\n_doc = _doc_reader(_DOC_LINES)\n"
    files["_generated_functions.py"] = files["_generated_functions.py"].replace(
        "import _Function\n\n", "import _Function\n\n" + table + "\n", 1).replace(
        "\ndef zoo(x):", "\n@_documented('aaaaaaaa')\ndef zoo(x):", 1)
    documented = digest()
    end = files["_generated_functions.py"][-20:]
    assert digest("_generated_functions.py", end, end + "importers_x__read.__name__ = 'read'\n") == digest(
        "_generated_functions.py", end, end + "stats_zoo.__name__ = 'zoo'\n")   # (a name that begins as an import does)
    for old, new, moves in (("    'aaaaaaaaA score.',\n", "    'aaaaaaaaA score.',\n    'bbbbbbbbA zoo.',\n", False),
                            ("@_documented('aaaaaaaa')", "@_documented('aaaaaaaa bbbbbbbb')", False),
                            ("_doc = _doc_reader(", "_doc = _doc_patcher(", True),
                            ("@_documented('aaaaaaaa')", "@_patched('aaaaaaaa')", True),
                            ("from ._runtime import _Function\n", "from ._runtime import _Function  # another\n", True)):
        assert (digest("_generated_functions.py", old, new) != documented) == moves, new
    # without the verify's section, or its function, the module is read whole: another function's edit is seen again
    for old, new in (("from ._runtime import _verify_columns", "from ._runtime import _other"),
                     ("_F_verification_lanes = ", "_F_verify_lanes = ")):
        files["_generated_functions.py"] = files["_generated_functions.py"].replace(old, new)
        assert digest() != digest("_generated_functions.py", "def zoo(x):", "def zoo(x, y=None):")
        files["_generated_functions.py"] = files["_generated_functions.py"].replace(new, old)
    # and the module as it is committed has the form this reads
    real = REPO / "python_capi" / "mojolearn_capi"
    kept = R.harness_bytes(real / "_generated_functions.py")
    assert b"_F_verification_lanes = _Function(" in kept and b"def verify(" in kept and b"_F_refine = " not in kept
    assert len(kept) * 50 < (real / "_generated_functions.py").stat().st_size
    assert b"SCHEMA_HASH = " not in R.harness_bytes(real / "_generated_constants.py")
    assert R.harness_bytes(real / "_runtime.py") == (real / "_runtime.py").read_bytes()
    assert R.harness_bytes(real / "__main__.py") == (real / "__main__.py").read_bytes()


def test_what_names_the_schemas_word_without_reading_it_keeps_the_proof(schema_tree):
    """A comment, a docstring, a longer name and, in a module that holds the word, a document's key are no readers."""
    tree = schema_tree
    tree["x/c_only.mojo"] = ('"""SCHEMA_HASH is the front\'s."""\n# SCHEMA_HASH and schema_hash() are the front\'s\n'
                             "var t = verify_table_schema_hash()\ncomptime SCHEMA_HASH_UNKNOWN: Int = 0\nvar n = 1112\n")
    tree["core/core_verify.mojo"] += 'var key = String("schema_hash")\n'
    assert cs_holds(tree)


@pytest.mark.parametrize("rel, text, edit, moved", [
    ("x/c_only.mojo", "", {"clusters": 9}, []),
    ("x/c_only.mojo", 'var at = schema_find(String("KMeans"))\n', {"clusters": 9}, ["c"]),
    ("x/c_only.mojo", 'var made = _default(String("KMeans"), keys)\n', {"clusters": 9}, ["c"]),   # through another function
    ("x/c_only.mojo", 'var name = "KMeans"\nvar at = schema_find(name)\n', {"clusters": 9}, ["c"]),   # and a variable
    ("x/c_only.mojo", "var at = SCHEMA_INDEX_KMEANS\n", {"clusters": 9}, ["c"]),
    ("x/c_only.mojo", 'if name == "KMeans" or String("KMeans") == name:\n    pass\n', {"clusters": 9}, []),   # reads no row
    ("x/c_only.mojo", '# schema_find("KMeans")\n', {"clusters": 9}, []),
    ("core/front_only.mojo", 'var at = schema_find_cached("KMeans")\n', {"clusters": 9}, ["a", "b", "c"]),
    ("core/front_only.mojo", 'var said = String("KMeans")\n', {"clusters": 9}, []),
    ("core/front_only.mojo", 'var name = String("KMeans")\nvar at = schema_find(name)\n', {"clusters": 9}, ["a", "b", "c"]),
    ("core/front_only.mojo", 'var est = "KMeans"\nvar load = ArchiveLoad(est)\n', {"clusters": 9}, ["a", "b", "c"]),
    ("x/c_only.mojo", 'var f = verify_c_function_find(String("linalg.svd"))\n', {"solver": "full"}, ["c"]),
    ("x/c_only.mojo", 'var f = function_find(path)\nvar path = "linalg.svd"\n', {"solver": "full"}, ["c"]),
    ("x/c_only.mojo", 'var said = "linalg.svd"\n', {"solver": "full"}, []),
])
def test_a_description_the_code_asks_for_by_name_is_in_its_librarys_key(schema_tree, rel, text, edit, moved):
    """audit w1113a (capi_split.py THE NAMES THE CODE CHOOSES): a run reads the row of a class or a function its test does
    not name where the product's code names it. The word of the whole schema covered that while it was in every key; the
    description of each such name stands in its place, in the key of the library whose code names it."""
    schema_tree[rel] += text
    before = keys_of()
    write_manifest(**edit)
    assert _moved(before, keys_of()) == moved


def test_the_class_a_description_stands_for_is_in_the_key_of_the_class_that_names_it(schema_tree):
    """audit w1113a: Pipeline (unit b) given none makes the class its row names: with KMeans there an edit of KMeans's
    description moves b's key, and without it none; a manifest that does not read keys the word again."""
    write_manifest(held="KMeans")
    before = keys_of()
    write_manifest(held="KMeans", clusters=9)
    assert _moved(before, keys_of(), "product_key") == _moved(before, keys_of()) == ["b"]
    (cs.SRC / "capi" / "mojolearn_api.json").write_text("{")
    before = keys_of()
    schema_tree[SCHEMA_WORD] = schema_tree[SCHEMA_WORD].replace("= 11", "= 12")
    assert _moved(before, keys_of()) == UNITS


def _old_form(monkeypatch):
    """verify_data's two parts of a key as they were before lane w1111 (no form word; every fixture in every key; the slice
    without references, twins or fixtures)."""
    def unit_slice(ix, unit):
        if unit not in ix["tables"]:
            return b"-"
        t = ix["tables"].index(unit)
        return "\n".join(sorted("%d\t%s\t%d\t%d\t%s\t%d" % (
            at, ix["names"][k], 0 if k < ix["estimators"] else 1, ix["families"][k],
            ix["names"][ix["owners"][k]] if ix["owners"][k] >= 0 else "-", 1 if ix["quick"][k] else 0)
            for k, (tk, at) in enumerate(ix["places"]) if tk == t)).encode()

    def fixtures_sha(ix):
        h = hashlib.sha256()
        for raw in ix["fixtures"]:
            h.update(b"%d\n" % len(raw) + raw)
        return h.hexdigest()
    monkeypatch.setattr(cs.VD, "unit_slice", unit_slice)
    monkeypatch.setattr(cs.VD, "fixtures_sha", fixtures_sha)


def test_a_record_keyed_in_the_old_form_is_never_taken(tree, tmp_path, monkeypatch):
    """audit w1111a: the form of the key's data parts changed, nothing else: every library is the prior's bytes, every test,
    fixture and reference too, and the record of the old form is CHANGED for every unit, one without a table included
    (c); a version-probe fact keyed in the old form is no fact of these bytes; a record of the new form is taken."""
    tests = {u: DATA_TESTS[u] for u in ("a", "b")}   # c has no test here, as a unit that only others call
    _write_data(cs.verify_models(), tests=tests, twins={})
    (cs.verify_models() / VD.table_name("c")).unlink()
    with monkeypatch.context() as patched:
        _old_form(patched)
        old = keys_of()
        prior = recorded(tmp_path / "old", build(tmp_path / "lib0", old, BYTES))
    now = keys_of()
    for field in ("key", "verify_part", "source_key"):
        assert not {old[u][field] for u in UNITS} & {now[u][field] for u in UNITS}, field
    assert all(old[u]["product_key"] == now[u]["product_key"] for u in UNITS)
    lib = build(tmp_path / "lib1", now, BYTES)
    plan = decide(lib, [prior])
    assert plan["changed"] == UNITS and all("its verify data" in " ".join(plan["units"][u]["why"]) for u in UNITS)
    nk, pk = R.bind(lib, NAME)["keys"], json.loads((prior / "unit-keys.json").read_text())
    said = {"version_probe": fact(pk, {u: free(u) for u in UNITS})}
    assert R._version_fact("a", nk, nk["units"]["a"], pk, dict(pk["units"]["a"], key=now["a"]["key"]), said, [], LANES["a"])
    assert decide(lib, [prior, recorded(tmp_path / "new", lib)])["unchanged"] == UNITS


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
    tree["x/a_kernel.mojo"] += "x"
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


def traced(out, lib_dir, opened):
    """The run OUT of LIB_DIR with the loader's trace of each unit of OPENED ({unit: the files its process opened}),
    read as the column script reads them. The units recorded."""
    for u, files in opened.items():
        (out / "units" / u / "trace.41").write_text("  41:\tfile=libc.so.6 [0];  needed by /usr/bin/python3 [0]\n")
        (out / "units" / u / "trace.42").write_text("".join(
            "  42:\tfile=%s/%s [0];  dynamically loaded by /x/python3 [0]\n" % (lib_dir, f) for f in files))
    got = R.note_opened(out, lib_dir)
    assert not list(out.glob("units/*/trace.*"))             # read once and deleted
    return got


def test_the_trace_of_each_process_of_a_unit_is_read_beside_it(tree, tmp_path):
    """lane w1114: a unit runs as a few processes (tools/ops/verify_parts.py), each with a trace of its own."""
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    out = recorded(tmp_path / "out", lib)
    for k, files in enumerate(([FRONT, unit_file("a")], [FRONT])):
        d = out / "units" / "b" / "parts" / str(k)
        d.mkdir(parents=True)
        (d / "trace.7").write_text("".join("  7:\tfile=%s/%s [0];  needed by x\n" % (lib, f) for f in files))
    assert R.note_opened(out, lib) == ["b"] and not list(out.glob("units/*/parts/*/trace.*"))
    assert [sorted(json.loads((out / "units/b/parts" / k / "opened.json").read_text())) for k in "01"] == [
        [FRONT, unit_file("a")], [FRONT]]


def unit_file(u):
    return "libmojolearn_unit_%s.%s" % (u, EXT)


def test_a_unit_is_compared_over_the_libraries_its_lanes_opened(tree, tmp_path, monkeypatch):
    """audit w984a (WHAT THE LANES OPENED): every unit can reach every other through the front's seams, so one byte of a
    ran the whole column; with the run's record only the units whose lanes opened a's library run."""
    import check_tiers
    monkeypatch.setattr(check_tiers, "unit_reach", lambda m, units, *a, **k: {u: [v for v in units if v != u] for u in units})
    lib0 = build(tmp_path / "lib0", keys_of(), BYTES)
    wide = recorded(tmp_path / "wide", lib0)
    prior = recorded(tmp_path / "prior", lib0)
    assert traced(prior, lib0, {"a": [FRONT, unit_file("a")], "b": [FRONT, unit_file("b")],
                                "c": [FRONT, unit_file("c")]}) == UNITS
    tree["x/a_kernel.mojo"] += "x"
    moved = build(tmp_path / "lib1", keys_of(), dict(BYTES, a=BYTES["a"] + b"!"))
    assert decide(moved, [wide])["changed"] == UNITS         # no record: the whole reach
    # b's key moved too (its table names a class of a), and none of the libraries its lanes opened did
    plan = decide(moved, [prior])
    assert plan["changed"] == ["a"] and plan["unchanged"] == ["b", "c"]
    # the record is kept: packed, and with a unit taken from it
    assert decide(moved, [R.pack(prior, tmp_path / "rec" / "cpu.record.json.gz")])["changed"] == ["a"]
    R.materialize(plan, R.load_priors([prior]), tmp_path / "out")
    assert FRONT in json.loads((tmp_path / "out" / "units" / "c" / "opened.json").read_text())
    # c opened b's library: b's bytes move b and c; the front's own bytes with a moved key move every unit
    prior2 = recorded(tmp_path / "prior2", lib0)
    traced(prior2, lib0, {"a": [FRONT, unit_file("a")], "b": [FRONT, unit_file("b")],
                          "c": [FRONT, unit_file("b"), unit_file("c")]})
    tree["x/a_kernel.mojo"] = tree["x/a_kernel.mojo"][:-1]
    plan = decide(build(tmp_path / "lib2", keys_of(), dict(BYTES, b=b"another compile")), [prior2])
    assert plan["changed"] == ["b", "c"] and "which its lanes opened" in " ".join(plan["units"]["c"]["why"])
    tree["core/front_only.mojo"] += "x"
    assert decide(build(tmp_path / "lib3", keys_of(), BYTES, front=b"another front"), [prior])["changed"] == UNITS
    # the verify's own data is compared whatever was opened
    tree["core/front_only.mojo"] = tree["core/front_only.mojo"][:-1]
    (cs.SRC / "core" / "verify_references" / "c.json").write_text('{"lanes": {"x": "y"}}\n')
    assert decide(build(tmp_path / "lib4", keys_of(), BYTES), [prior])["changed"] == ["c"]


def test_what_is_no_record_of_the_opened_libraries_leaves_the_whole_reach(tree, tmp_path):
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    out = recorded(tmp_path / "out", lib)
    # the front is not named; one of ours from another directory; one no key names; no trace at all
    assert traced(out, lib, {"a": [unit_file("a")]}) == []
    assert traced(out, tmp_path / "elsewhere", {"a": [FRONT, unit_file("a")]}) == ["a"]  # (nothing moved: same names)
    (out / "units" / "a" / "opened.json").unlink()
    (out / "units" / "a" / "trace.1").write_text("  1:\tfile=/other/%s [0];  needed by x\n" % FRONT)
    assert R.note_opened(out, lib) == []
    (lib / unit_file("stray")).write_bytes(b"of no build")
    assert traced(out, lib, {"b": [FRONT, unit_file("stray")]}) == [] and traced(out, lib, {}) == []
    # looked for and absent: it must still be absent
    assert traced(out, lib, {"c": [FRONT, unit_file("c"), unit_file("gone")]}) == ["c"]
    was = json.loads((out / "units" / "c" / "opened.json").read_text())[unit_file("gone")]
    assert was == R.ABSENT and R._same_file(was, None) and not R._same_file(was, {"sha256": "1" * 64})
    assert not R._same_file({"sha256": "-", "code_sha256": "-"}, {"sha256": "-", "code_sha256": "-"})
    # a run whose keys were not bound says nothing
    (out / "unit-keys.json").unlink()
    assert traced(out, lib, {"a": [FRONT, unit_file("a")]}) == []
    # macOS: dyld's own lines
    line = "dyld[7]: <9C2B8B6E-0F5E-3A0C-8F0B-1D2E3F405162> %s/%s\n"
    assert R.traced_libraries([line % (lib, FRONT) + line % (lib, unit_file("b"))], FRONT, lib) == sorted(
        [FRONT, unit_file("b")])


def test_a_gpu_columns_record_is_of_its_device_and_of_the_cpu_library_beside_it(tree, tmp_path, monkeypatch):
    """audit w984a (invariant 8): the GPU model, the driver and the CPU column's library a GPU library opens beside itself
    were in no key of a verify column: an edit of the CPU library alone, or another driver, took every record."""
    assert R.beside_suffixes(NAME) == [] and R.beside_suffixes("mojolearn_core_sm_80_identical") == [""]
    assert R.beside_suffixes("mojolearn_core_sm_80_fast") == ["", "_sm_80_identical"]
    assert R.library_stem("libmojolearn_core_metal_identical.dylib") == "mojolearn_core_metal_identical"
    for word in ("", "unknown|1.2", "L40S|unknown", "L40S"):
        assert not R.known_device(word)
    # only the CPU column's files are beside a GPU column's own
    lib = build(tmp_path / "lib0", keys_of(), BYTES)
    (lib / ("libmojolearn_unit_a_sm_80_identical.%s" % EXT)).write_bytes(b"the column's own")
    beside = R.beside_files(lib, "mojolearn_core_sm_80_identical")
    assert sorted(beside) == sorted([FRONT] + [unit_file(u) for u in UNITS])
    assert beside[FRONT]["sha256"] == hashlib.sha256(b"front library").hexdigest()
    monkeypatch.setattr(R, "beside_suffixes", lambda name: [""])       # the host library stands for a GPU column's here
    cpu = "libmojolearn_unit_z.%s" % EXT
    here = {cpu: {"sha256": "1" * 64, "code_sha256": "-"}}

    def run(prior, device="L40S|595.1", beside=here):
        now = R.bind(lib, NAME)
        now.update(form=R.form_line(lib, NAME), device=device, beside=beside)
        return R.decide(UNITS, now, R.load_priors([prior]), lanes=LANES)["changed"]
    prior = recorded(tmp_path / "prior", lib)
    assert run(prior) == UNITS                               # a record that names no device
    (prior / "device").write_text("L40S|595.1\n")
    assert run(prior) == UNITS                               # nor the libraries beside
    (prior / "beside.json").write_text(json.dumps(here))
    assert run(prior) == [] and run(R.pack(prior, tmp_path / "r.record.json.gz")) == []
    assert run(prior, device="L40S|600.2") == run(prior, device="RTX 4090|595.1") == run(prior, device="unknown|unknown") == UNITS
    moved = {cpu: {"sha256": "2" * 64, "code_sha256": "-"}}
    assert run(prior, beside=moved) == run(prior, beside={}) == run(prior, beside=dict(here, more=here[cpu])) == UNITS
    # with the opened record only the units that opened the CPU library go stale with it
    traced(prior, lib, {"a": [FRONT, unit_file("a")], "b": [FRONT, unit_file("b"), cpu], "c": [FRONT, unit_file("c")]})
    assert run(prior) == [] and run(prior, beside=moved) == ["b"]


def test_the_column_script_traces_each_unit_and_reads_the_traces_after_the_units():
    text = (REPO / "tools" / "ops" / "core_verify_column.sh").read_text()
    assert 'LD_DEBUG=files "LD_DEBUG_OUTPUT=$1"' in text and 'DYLD_PRINT_LIBRARIES=1 "DYLD_PRINT_TO_FILE=$1.0"' in text
    unit = text[text.index("\nrun_part() {"):text.index("\nbusy_file=")]
    assert '"${VERIFY_ENV[@]}" ${trace[@]+"${trace[@]}"} MOJOLEARN_CPU_THREADS=' in unit and 'trace_words "$d/trace"' in unit
    after = text.index('release_changed.py" opened "$out" --lib-dir "$libdir"')
    assert text.index('    run_part "$r"\ndone\nwait\n') < after < text.index('release_changed.py" pack "$out"')


def test_an_opt_in_units_edit_changes_that_unit_and_no_caller_of_its_seam(tree, tmp_path, monkeypatch):
    """lane w955 (tools/ops/opt_in_units.py): c's staged file is the split form through which unit b is entered, only by
    a state built with one parameter value, whose tests lie in b's table. One byte of b's code re-records b alone; c,
    whose tests never give that value, is taken; an edit of c's own code (or of the seam) changes c and b."""
    import check_tiers
    m = {"front": {"overlay": {"x/c_only.mojo": "split/x/c_only.mojo"}},
         "units": [dict(u, **({"opt_in": {"seam": "x/c_only.mojo", "param": "fmt", "value": "small"}}
                              if u["unit"] == "b" else {})) for u in MAP["units"]]}
    monkeypatch.setattr(check_tiers, "seam_callees", lambda m, **k: {"x/c_only.mojo": {"b"}})
    assert keys_of()["c"]["seam_reach"] == ["b"]             # without the entry

    def keys():
        return cs.verify_keys(m, "host", "identical")
    # b's tests enter it through c, which holds the seam, whether or not b's table names a class of c
    assert {u: row["seam_reach"] for u, row in keys().items()} == {"a": [], "b": ["a", "c"], "c": []}
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys(), BYTES))
    tree["x/b_only.mojo"] += "x"
    plan = decide(build(tmp_path / "lib1", keys(), dict(BYTES, b=BYTES["b"] + b"!")), [prior])
    assert plan["changed"] == ["b"] and plan["unchanged"] == ["a", "c"]
    tree["x/b_only.mojo"] = tree["x/b_only.mojo"][:-1]
    tree["x/c_only.mojo"] += "x"
    plan = decide(build(tmp_path / "lib2", keys(), dict(BYTES, c=BYTES["c"] + b"!")), [prior])
    assert plan["changed"] == ["b", "c"] and plan["unchanged"] == ["a"]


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
    tree["x/c_only.mojo"] += "x"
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
                   "--prior", str(prior), "--facts-column", "", "--models-dir", str(cs.verify_models())]) == 0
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
    _write_table(cs.verify_models(), "a", ["fx.go"])   # lane w591: the reach entry of a's table data
    m = {"units": [dict(u, function_rows=["x/c_rows.mojo"] if u["unit"] == "c" else []) for u in MAP["units"]]}
    keys = cs.verify_keys(m, "host", "identical")
    assert keys["a"]["reaches"] == ["c"]
    prior = recorded(tmp_path / "prior", build(tmp_path / "lib0", keys, BYTES))
    tree["x/c_only.mojo"] += "x"                       # the function's code, in unit c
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


def test_the_merge_takes_a_reused_unit_across_another_units_test_edit_only(tmp_path, monkeypatch):
    """audit w1111a: "verify_data" is the sha256 of the whole index, so it moves with any unit's test: a reused unit's
    document (its own data are the prior's by its key) is merged beside it, in either order; two units that RAN on two
    indexes are a coverage fault still. Lane w1113: so is a reused unit of another whole schema (its class's rows are held
    by its key), and the column's word is that of a unit that ran, else the bound keys'; two units that RAN on two schemas,
    or on another than the keys', are a fault."""
    import core_verify_merge as M
    monkeypatch.setattr(M, "index_counts", lambda: (3, {"a": 1, "b": 1, "c": 1}))

    def merged(name, keys=None, word="verify_data", **units):
        out = tmp_path / name
        if keys:
            out.mkdir()
            (out / "unit-keys.json").write_text(json.dumps({"version": "0.9.2", "schema_hash": keys}))
        for u, (data, schema, reused) in units.items():
            d = out / "units" / u
            d.mkdir(parents=True)
            prov = {"version": "0.9.2", "numeric_mode": "identical", "schema_hash": schema, "table_schema_hash": schema,
                    "verify_data": data, "verify_seal": "unsealed development tables"}
            (d / "core-verify.json").write_text(json.dumps({"format": M.EVIDENCE_FORMAT, "exit": 0, "provenance": prov,
                                                            "cells": [{"lane": "L" + u}], "counts": {"matched": 1}}))
            (d / "rc").write_text("0\n")
            if reused:
                (d / "reused").write_text("prior key k\n")
        return M.merge(out, list(units)), json.loads((out / "core-verify.json").read_text())["provenance"][word]
    assert merged("one", a=("new", "1", False), b=("old", "1", True), c=("older", "1", True)) == (0, "new")
    assert merged("two", a=("old", "1", True), b=("new", "1", False), c=("new", "1", False)) == (0, "new")
    assert merged("three", a=("old", "1", True), b=("new", "1", False), c=("other", "1", False))[0] == M.EXIT_CANNOT_RUN
    for k, word in enumerate(M.SCHEMA_WORDS):
        assert merged("four%d" % k, keys="7", word=word, a=("old", "2", True), b=("new", "7", False),
                      c=("older", "1", True)) == (0, "7")
        assert merged("five%d" % k, keys="7", word=word, a=("old", "2", True), b=("old", "2", True),
                      c=("older", "1", True)) == (0, "7")
    assert merged("six", a=("new", "1", False), b=("new", "2", False), c=("old", "1", True))[0] == M.EXIT_CANNOT_RUN
    assert merged("seven", keys="7", a=("new", "1", False), b=("new", "1", False), c=("old", "1", True)
                  )[0] == M.EXIT_CANNOT_RUN


def test_index_lanes_reads_the_generated_index(tmp_path):
    # lane w591: the index is a data file beside the packaged models of the tree whose src/ is given
    src = tmp_path / "src"
    src.mkdir()
    models = tmp_path / "python_capi" / "mojolearn_capi" / "models"
    models.mkdir(parents=True)
    index = models / VD.INDEX_NAME
    index.write_bytes(VD.encode("index", "index", [
        ("schema", "1"), ("layout", "1"), ("lanes", "3"), ("estimators", "2"), ("names", "KMeans\nPipeline\nsvd"),
        ("tables", "a\nb\nc"), ("library", "a\nb\nc"), ("places", "".join(VD.place_word(t, 0) for t in range(3))),
        ("references", "-" * 192), ("families", "-" * 9), ("owners", "-" * 15), ("quick", "000"),
        ("table_sha", "a %s\nb %s\nc %s" % ("0" * 64, "0" * 64, "0" * 64)), ("fixture_count", "0")]))
    assert R.index_lanes(src) == {"a": ["KMeans"], "b": ["Pipeline"], "c": ["svd"]}
    index.write_bytes(b"no index\n")
    assert R.index_lanes(src) == {}
