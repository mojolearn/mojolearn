#!/usr/bin/env python3
"""ONE-SHOT: move the two things tools/ops/gen_member_schema.py still took from the old Python package into the schema
(lane old-python-core r3 G, 2026-12-08). Run it ONCE, at a head whose capi/mojolearn_api.json was regenerated while
bindings/mojolearn still existed (the lane's merge heads are: "every generator and check clean"), then delete it:

    python3 tools/ops/bake_moved_layout_docs.py        writes the two files below
    python3 tools/ops/gen_member_schema.py --check     must then report 0 files differ (the outputs are unchanged)

Until this round the generator read, at every run, from bindings/mojolearn (with ast, never imported):
  * `old_layout`: the public submodules each name is also importable from (`__init__.py` `_LAZY_NAMES`, the module
    files' static `__all__`, `_sklearn_modules.py` LAYOUT): the manifest's estimator "modules" (when the schema
    estimator gives none) and a top-level function's "also_modules";
  * `docstring_param_doc`: an admit method's keyword doc the schema leaves empty, from the old method's docstring.
Both values are in the committed manifest. This script copies them from it, exactly as the generator wrote them, into

    core/schema/layout/public_modules.json   {"modules": {<public name>: [<submodule>, ...]}}: only the names whose
                                             estimator schema gives no "modules", and the top-level functions
    core/schema/layout/admit_param_docs.json {"docs": {"<Estimator>.<method's Python name>": {<keyword>: <doc>}}}:
                                             only the admit keywords with no schema doc and a nonempty manifest doc

which the generator reads instead (`public_layout`, `admit_param_doc`). Reads the schema (through the generator's
`load_all`, imports nothing of the package) and the manifest; writes nothing else. Serial by nature: one pass over
~900 manifest entries, well under a second; nothing to split.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MANIFEST = REPO / "src" / "capi" / "mojolearn_api.json"
LAYOUT_DIR = REPO / "src" / "core" / "schema" / "layout"
MODULES_OUT = LAYOUT_DIR / "public_modules.json"
DOCS_OUT = LAYOUT_DIR / "admit_param_docs.json"

MODULES_SOURCE = ("lane old-python-core r3 G (2026-12-08): the public submodules each name is also importable from "
                  "(besides the top level), moved from the old Python package's layout (bindings/mojolearn: "
                  "__init__.py _LAZY_NAMES, the module files' __all__, _sklearn_modules.py LAYOUT), which "
                  "tools/ops/gen_member_schema.py read until then. An estimator's own \"modules\" wins; a top-level "
                  "function is laid out in each listed submodule that has no function of that dotted path.")
DOCS_SOURCE = ("lane old-python-core r3 G (2026-12-08): the doc of an admit method's keyword the estimator schema "
               "leaves empty, moved from the old Python package's method docstrings (the sentence naming the keyword, "
               "else the docstring's first sentence), which tools/ops/gen_member_schema.py read until then. Key: "
               "\"<Estimator>.<method's Python name>\"; a schema doc on the keyword wins.")


def generator():
    spec = importlib.util.spec_from_file_location("gen_member_schema", HERE / "gen_member_schema.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["gen_member_schema"] = module
    spec.loader.exec_module(module)
    return module


def main():
    gen = generator()
    estimators, _functions, _constants, _digest = gen.load_all()
    manifest = json.loads(MANIFEST.read_text())
    entries = {x["name"]: x for x in manifest["estimators"]}
    modules, docs, problems = {}, {}, []
    for e in estimators:
        entry = entries.get(e["name"])
        if entry is None:
            problems.append("%s: not in the manifest (regenerate it first)" % e["name"])
            continue
        if "modules" not in e and entry.get("modules"):
            modules[e["name"]] = list(entry["modules"])
        if len(entry["methods"]) != len(e["methods"]):
            problems.append("%s: the manifest has %d methods, the schema %d (regenerate it first)" % (
                e["name"], len(entry["methods"]), len(e["methods"])))
            continue
        for m, mm in zip(e["methods"], entry["methods"]):
            fresh = gen.manifest_method(m)
            if fresh.get("call") != "admit":
                continue
            given = {q["name"]: q.get("doc") for q in mm.get("params") or []}
            for q in fresh.get("params") or []:
                if q.get("doc") or not given.get(q["name"]):
                    continue
                key = "%s.%s" % (e["name"], m.get("python_name", m.get("name")))
                held = docs.setdefault(key, {})
                if q["name"] in held and held[q["name"]] != given[q["name"]]:
                    problems.append("%s(%s): two docs" % (key, q["name"]))
                held[q["name"]] = given[q["name"]]
    for f in manifest["functions"]:
        if not f.get("also_modules"):
            continue
        if f["name"] in modules and modules[f["name"]] != f["also_modules"]:
            problems.append("%s: an estimator and a function of one name with two layouts" % f["name"])
        modules[f["name"]] = list(f["also_modules"])
    if problems:
        for text in problems:
            print("BAKE %s" % text)
        return 1
    LAYOUT_DIR.mkdir(parents=True, exist_ok=True)
    MODULES_OUT.write_text(json.dumps({"source": MODULES_SOURCE, "modules": dict(sorted(modules.items()))},
                                      indent=2, ensure_ascii=False) + "\n")
    DOCS_OUT.write_text(json.dumps({"source": DOCS_SOURCE, "docs": dict(sorted(docs.items()))},
                                   indent=2, ensure_ascii=False) + "\n")
    print("bake_moved_layout_docs: %d names laid out, %d admit methods' keyword docs; wrote %s and %s" % (
        len(modules), len(docs), MODULES_OUT.relative_to(REPO), DOCS_OUT.relative_to(REPO)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
