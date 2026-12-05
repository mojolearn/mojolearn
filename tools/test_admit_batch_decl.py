# SPDX-License-Identifier: Apache-2.0
"""tools/admit_batch_decl.py: a recorded batch `n/a:UNDECLARED` is admitted as the lane's n/a sentence only when the
tooling's harness declares that sentence (no callable) and every column carries n/a:UNDECLARED; otherwise the cell
is refused as before. The verifier's table module is loaded by path (no import of the package); the table build is a
small stand-in that admits each record through the module's `admit` and reads values with its real `_part_value`,
and the real `merge_reference_lanes` decides "missing parts". No lane, no record, no box."""
import importlib.util
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import admit_batch_decl as B  # noqa: E402


def _load_vref():
    spec = importlib.util.spec_from_file_location("vref_under_test", ROOT / "bindings/mojolearn/_verify_reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VREF = _load_vref()
SENTENCE = "n/a:function (a public function over the whole input it is given)"
PARTS = ("train", "infer", "model", "batch")


def cell(batch=B.UNDECLARED, h="0123456789abcdef"):
    c = dict(verdict="STABLE", hashes=[h], infer_verdict="STABLE", infer=[h], model_verdict="STABLE", model=[h])
    if batch.startswith("n/a:"):
        c.update(batch_verdict="N/A", batch=[batch])
    else:
        c.update(batch_verdict="STABLE", batch=[batch])
    return c


def stand_in(records):
    """A module namespace whose build_table admits each (class, record) through `ns.admit` and keeps the real
    `_part_value` of each part per class; a part whose classes disagree is a conflict, as in build_table."""
    ns = types.SimpleNamespace(admit=lambda j, path, **kw: None)

    def build_table(*_a, **_k):
        by = {}
        for idx, (cls, j) in enumerate(records):
            if ns.admit(j, "%s.json" % cls):
                continue
            for key, c in j["cells"].items():
                for part in PARTS:
                    v = VREF._part_value(c, part)
                    if v is not None:
                        by.setdefault((key, part), {})[cls] = (idx, v)
        cells = {}
        for (key, part), g in sorted(by.items()):
            ref = g[sorted(g)[0]][1]
            ent = dict(ref=ref, cols={c: (i if v == ref else [i, v]) for c, (i, v) in g.items()})
            if any(v != ref for _, v in g.values()):
                ent.update(conflict=True, ref=None)
            cells.setdefault(key, {})[part] = ent
        return dict(format=1, fixtures={"base": {}}, heldout={}, harness_sha256="h",
                    admission_policy=dict(VREF.ADMISSION_POLICY), lane_revisions={}, batch_revisions={},
                    records=[{"class": c, "file": "%s.json" % c} for c, _ in records], cells=cells)

    ns.build_table = build_table
    return ns


BASE = dict(format=1, fixtures={"base": {}}, heldout={}, records=[], cells={})


def admit(records, decl, lane="fn-x"):
    """(merged table or TableError text, messages) for RECORDS with the tooling declaring DECL for LANE."""
    ns = stand_in(records)
    said = []
    decls = dict(schema=B.SCHEMA, commit="c" * 40, lanes={} if decl is None else {lane: decl})
    B.install(ns, B.Overlay(B.declared_na(decls)), say=said.append)
    table = ns.build_table()
    try:
        return VREF.merge_reference_lanes(BASE, table, [lane]), said
    except VREF.TableError as exc:
        return str(exc), said


def columns(*batches):
    return [(cls, dict(cells={"fn-x/base": cell(b)})) for cls, b in zip(("amd", "apple", "cpu", "nvidia"), batches)]


def test_undeclared_with_a_string_declaration_on_every_column_is_admitted_as_the_sentence():
    merged, said = admit(columns(*[B.UNDECLARED] * 4), SENTENCE)
    batch = merged["cells"]["fn-x/base"]["batch"]
    assert batch["ref"] == SENTENCE and not batch.get("conflict")
    assert all(type(v) is int for v in batch["cols"].values()) and len(batch["cols"]) == 4
    assert said == ["BATCH-DECL fn-x: n/a:UNDECLARED admitted as " + SENTENCE]


def test_without_the_overlay_or_without_a_declaration_the_part_is_missing():
    assert admit(columns(*[B.UNDECLARED] * 4), None)[0] == "fn-x/base: missing parts ['batch']"


def test_a_callable_declaration_is_refused():
    merged, said = admit(columns(*[B.UNDECLARED] * 4), {"callable": True})
    assert merged == "fn-x/base: missing parts ['batch']" and said == []


@pytest.mark.parametrize("other", ["fedcba9876543210", "n/a:another sentence"])
def test_one_column_that_differs_is_refused(other):
    said = []
    ns = stand_in(columns(B.UNDECLARED, B.UNDECLARED, other, B.UNDECLARED))
    B.install(ns, B.Overlay({"fn-x": SENTENCE}), say=said.append)
    with pytest.raises(SystemExit) as exc:
        ns.build_table()
    assert exc.value.code == 2
    assert said and said[0].startswith("REFUSED: BATCH-DECL fn-x/base: n/a:UNDECLARED not admitted")


def test_a_column_already_carrying_the_sentence_agrees():
    merged, _ = admit(columns(B.UNDECLARED, SENTENCE, B.UNDECLARED, B.UNDECLARED), SENTENCE)
    assert merged["cells"]["fn-x/base"]["batch"]["ref"] == SENTENCE


def test_a_record_the_admission_refuses_is_not_touched_and_the_bytes_on_disk_never_are():
    recs = columns(*[B.UNDECLARED] * 4)
    ns = stand_in(recs)
    ns.admit = lambda j, path, **kw: "refused" if path == "cpu.json" else None
    B.install(ns, B.Overlay({"fn-x": SENTENCE}), say=lambda m: None)
    ns.build_table()
    assert recs[2][1]["cells"]["fn-x/base"]["batch"] == [B.UNDECLARED]
    assert recs[0][1]["cells"]["fn-x/base"]["batch"] == [SENTENCE]


def test_the_dump_keeps_only_plain_sentences():
    decls = dict(schema=B.SCHEMA, lanes={"a": SENTENCE, "b": {"callable": True}, "c": B.UNDECLARED, "d": "n/a:"})
    assert B.declared_na(decls) == {"a": SENTENCE}
    with pytest.raises(ValueError):
        B.declared_na({"lanes": {}})


def test_every_lane_of_this_harness_declares_its_batch():
    # 0.9.0: 15 lanes had none (fn-rankdata, the ops/training parameter-group lanes, ...) and the admission refused
    out = B.declarations(ROOT)
    h = B.load_harness(ROOT)
    assert sorted(out["lanes"]) == sorted(h.LANES)
    for lane in ("fn-rankdata", "ops-param-groups", "ops-select-reduce", "nn-cbw-custom-vjp",
                 "ops-public-control-graph", "ops-public-tensor-math", "x-neighbors-radius-estimators"):
        assert isinstance(out["lanes"][lane], str) and out["lanes"][lane].startswith("n/a:"), lane
