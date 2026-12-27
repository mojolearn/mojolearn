# SPDX-License-Identifier: Apache-2.0
"""Tool tests for the table order of the classes made from the Sequential rows (lane w968;
tools/ops/gen_member_schema.py `table_order` GENERATED, src/core/schema/table_order.txt): the layer declaration and
loss classes are named in the order file, so an estimator appended moves none of their indexes.

The expected orders are written out by hand. No generator output is read or written.

    python3 -m pytest -q tools/tests/test_table_order_generated.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
for _p in (str(OPS), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


GEN = _load("gen_member_schema")


def _order(monkeypatch, listed, base=3, problems=None, names=("A", "New", "B", "C")):
    est = [{"name": n} for n in names]
    made = [{"name": n} for n in ("Layer1", "Layer2", "Loss1")]
    monkeypatch.setattr(GEN, "problem", lambda where, text: (problems if problems is not None else []).append(text))
    monkeypatch.setattr(GEN, "read_table_order", lambda path=None: (base, listed))
    return [e["name"] for e in GEN.table_order(est, generated=made)]


def test_unnamed_generated_classes_come_last_as_before(monkeypatch):
    problems = []
    assert _order(monkeypatch, ["New"], problems=problems) == ["A", "B", "C", "New", "Layer1", "Layer2", "Loss1"]
    assert not problems
    # no order file (a test's schema directory): file order, the generated classes after
    assert _order(monkeypatch, None, base=None) == ["A", "New", "B", "C", "Layer1", "Layer2", "Loss1"]


def test_named_generated_classes_keep_their_index_when_an_estimator_is_appended(monkeypatch):
    problems = []
    made = ["Layer1", "Layer2", "Loss1"]
    before = _order(monkeypatch, made, problems=problems, names=("A", "B", "C"))
    assert before == ["A", "B", "C", "Layer1", "Layer2", "Loss1"] and not problems
    # the estimator New added (written in the middle of its family's file, appended to the order file)
    after = _order(monkeypatch, made + ["New"], problems=problems)
    assert after == ["A", "B", "C", "Layer1", "Layer2", "Loss1", "New"] and not problems
    assert [after.index(n) for n in made] == [before.index(n) for n in made] == [3, 4, 5]
    # unnamed, the same addition moves every generated class by one (what the order file's lines end)
    unnamed_before = _order(monkeypatch, [], names=("A", "B", "C"))
    unnamed_after = _order(monkeypatch, ["New"])
    assert [unnamed_before.index(n) for n in made] == [3, 4, 5]
    assert [unnamed_after.index(n) for n in made] == [4, 5, 6]


def test_a_generated_class_left_out_while_others_are_named_is_refused(monkeypatch):
    problems = []
    got = _order(monkeypatch, ["New", "Layer1", "Loss1"], problems=problems)
    assert got == ["A", "New", "B", "C", "Layer1", "Layer2", "Loss1"]  # the list unchanged
    assert len(problems) == 1 and "Layer2" in problems[0] and "append the name" in problems[0]


def test_a_name_that_is_neither_an_estimator_nor_generated_is_refused(monkeypatch):
    problems = []
    _order(monkeypatch, ["New", "Layer1", "Layer2", "Loss1", "Gone"], problems=problems)
    assert len(problems) == 1 and "Gone" in problems[0]


def test_the_checked_in_order_names_every_class_of_the_sequential_rows():
    # every class the Sequential rows declare is a line of the order file, once (an estimator or a class appended after
    # them does not concern this test: the file is append-only, so only its own lines say the order)
    import json
    doc = json.loads((GEN.SCHEMA_DIR / GEN.DECLARATION_FILE).read_text())
    seq = next(e for e in doc["estimators"] if e.get("name") == "Sequential")
    declared = [d["class"] for m in seq["methods"] for d in m.get("declaration", [])]
    losses = [d["class"] for m in seq["methods"] if m.get("name") == "configure" for d in m.get("losses", [])]
    _base, appended = GEN.read_table_order()
    assert declared and losses
    assert [n for n in declared + losses if appended.count(n) != 1] == []
    # the two ends of the block as the table held them when the lines were written: Linear right after the last
    # estimator of that day, the last loss 82 places on (83 classes)
    first = appended.index("Linear")
    assert appended[first - 1] == "BootstrapMethod" and appended[first + 82] == "MultiMarginLoss"
