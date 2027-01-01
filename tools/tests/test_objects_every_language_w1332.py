# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OBJECTS OF THE MANIFEST IN EVERY LANGUAGE (lane w1332; audit w1312 asked it for manifoldopt's classes, and the record is one
for all families): each language makes every object, with every method of its class, and the three whose runtimes read the
objects as data (R, Julia, MATLAB) call the very function the record names, with the record's arguments. The records are read
here from src/capi/mojolearn_api.json itself, not through the plan that the templates read them by.

    python3 -m pytest -q tools/tests/test_objects_every_language_w1332.py -n auto

A case a language: pytest-xdist splits them. No build and no core: what an object answers is the verify tests'."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gen_catalog_languages as gcl  # noqa: E402
import manifest_facts  # noqa: E402
from adapter_templates import julia_template, matlab_template, plan, r_template  # noqa: E402

#: (C has functions alone: a method is the call of its function with what the caller holds)
LANGUAGES = [row for row in gcl.LANGUAGES if row[0] != "c"]


def _records(functions):
    return [r for f in functions for r in f.get("objects") or []]


@pytest.fixture(scope="module")
def manifest():
    """The manifest with the functions the objects call, and no estimator."""
    held = manifest_facts.with_facts(gcl.read_manifest())
    needed = {f["path"] for f in held["functions"] if f.get("objects")}
    for r in _records(held["functions"]):
        needed |= {r.get("fit")} | {m["function"] for m in r.get("methods") or []} | {s["function"] for s in r.get("statics") or []}
    held["functions"] = [f for f in held["functions"] if f["path"] in needed]
    held["estimators"] = []
    return held


@pytest.fixture(scope="module")
def records(manifest):
    """{"module.Name": its record}"""
    return {"%s.%s" % (r["module"], r["name"]): r for r in _records(manifest["functions"])}


def _class_of(records, r):
    """The record whose methods an object has."""
    return records["%s.%s" % (r["module"], r["makes"])]


@pytest.mark.parametrize("row", LANGUAGES, ids=[row[0] for row in LANGUAGES])
def test_every_object_and_every_method_is_written(row, manifest, records):
    made = gcl.writer(row)
    # (a method that the language's text does not declare is refused by describe_view itself: views.NoDeclaration)
    shown = {e["path"]: made.describe_view(e) for e in made.view_entries(plan.language_plans(row[0], manifest))
             if e["kind"] == "object"}
    # a row with its fit's own name is the function of that name (make_interp_spline)
    wanted = {path for path, r in records.items() if r.get("fit") != path}
    assert {path for path, view in shown.items() if view is not None} == wanted
    for path in wanted:
        assert set(shown[path]["calls"]) == {m["name"] for m in _class_of(records, records[path])["methods"]}, path
    assert {p for p in wanted if p.startswith("manifoldopt.")}, "manifoldopt's classes are among them"


def _r_rows(functions):
    text = "\n".join(r_template.objects_text(functions))
    text = text[text.index(".ml_object_kinds <- list("):text.index(".ml_object_operators <- list(")]
    for block in re.split(r'\n  (?="[\w.]+" = list\(\n)', text)[1:]:
        path = re.match(r'"([\w.]+)"', block).group(1)
        for m in re.finditer(r'\n?    [`"]?([\w.]+)[`"]? = list\(path = "([^"]+)", own = c\(([^)]*)\), required', block):
            yield path, m.group(1), m.group(2), re.findall(r'= "(\w+)"', m.group(3))


def _julia_rows(functions):
    text = "\n".join(julia_template.object_tables(plan.objects(functions)))
    text = text[text.index("const _OBJECT_KINDS"):text.index("const _OBJECT_OPERATORS")]
    for block in re.split(r'\n    (?="[\w.]+" => Dict\{String,_ObjectMethod\}\()', text)[1:]:
        path = re.match(r'"([\w.]+)"', block).group(1)
        for m in re.finditer(r'"(\w+)" => _ObjectMethod\((\w+), Pair\{String,String\}\[([^\]]*)\]', block):
            yield path, m.group(1), m.group(2), re.findall(r'=> "(\w+)"', m.group(3))


def _matlab_rows(functions):
    text = matlab_template.object_data_file([(o, None) for o in plan.objects(functions)])
    for block in text.split("\n    case ")[1:]:
        path = re.match(r"'([\w.]+)'", block).group(1)
        for m in re.finditer(r"struct\('name', '(\w+)', 'path', '([^']+)', 'own', \{.*?\}, 'targets', \{\{?([^}]*)\}", block, re.S):
            yield path, m.group(1), m.group(2), re.findall(r"'(\w+)'", m.group(3))


@pytest.mark.parametrize("language, rows, method, function", [
    ("r", _r_rows, lambda name: name, lambda path: path),
    ("julia", _julia_rows, lambda name: name, lambda path: julia_template.slot_of("_F_", path)),
    ("matlab", _matlab_rows, lambda name: matlab_template.object_method({"name": name}), lambda path: path)])
def test_the_data_name_the_functions_and_arguments_of_the_records(language, rows, method, function, manifest, records):
    functions = plan.language_plans(language, manifest)["functions"]
    found = {}
    for path, name, called, targets in rows(functions):
        assert (path, name) not in found, (path, name)
        found[path, name] = (called, targets)
    wanted = {(path, method(m["name"])): (function(m["function"]), [a["argument"] for a in m["own"]])
              for path, r in records.items() if r["makes"] == r["name"] for m in r["methods"]}
    assert found == wanted


def test_the_base_classes_and_the_class_tests(manifest, records):
    """The sparse types': each language whose objects are of one type asks the record's classes (plan.object_asks)."""
    functions = plan.build_plans(manifest)["functions"]
    asks = {(a["module"], a["name"]): a for a in plan.object_asks(functions)}
    for path, r in records.items():
        for base, names in ((True, [r["family"]] if r.get("family") else []), (False, r.get("family_tests") or [])):
            for name in names:
                ask = asks[r["module"], name]
                assert ask["base"] is base and "%s.%s" % (r["module"], r["makes"]) in ask["kinds"], (path, name)
    assert json.dumps(sorted(n for m, n in asks if m == "sparse" and asks[m, n]["base"])) == '["sparray", "spmatrix"]'
