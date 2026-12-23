# SPDX-License-Identifier: Apache-2.0
"""tools/ops/function_schema_file.py -- a function schema file's "shared" words (lane w705b, 2026-12-23).

A file of src/core/schema/functions/*.json may state once what its functions have in common (the methods of one
distribution: the same loc, scale, device and entry in every one):

    "shared": {"function": {<key>: <value>}, "arrays": {<name>: <spec less its name>}, "params": {<name>: <spec>}}

  function  every function of the file has these keys unless it states its own; its "entry" is the shared one with the
            function's own entry keys over it ({"operation": 3})
  arrays,   an entry of a function's "arrays" / "params" that is a string is the shared spec of that name, its "name"
  params    added

`expand(doc)` writes them out, so every reader sees whole functions: tools/ops/gen_function_schema.py (which applies
rule zero to the result), gen_verify_table.py, verify_fixture_cost.py and api_coverage_audit.py read a file through it. A
file without "shared" is returned as it is.
"""
import copy

SHARED_KEYS = {"function", "arrays", "params"}


def expand(doc, problems=None):
    """`doc` with its functions written out and "shared" left out. What is wrong is appended to `problems` (a list),
    or raised as a ValueError when none is given."""
    if not isinstance(doc, dict) or "shared" not in doc:
        return doc
    found = [] if problems is None else problems
    shared = doc["shared"]
    if not isinstance(shared, dict) or not set(shared) <= SHARED_KEYS or not all(
            isinstance(v, dict) for v in shared.values()):
        found.append("shared is an object of objects: %s" % ", ".join(sorted(SHARED_KEYS)))
        shared = {}
    used = set()
    functions = []
    for f in doc.get("functions") or []:
        if not isinstance(f, dict):
            functions.append(f)
            continue
        common = copy.deepcopy(shared.get("function") or {})
        whole = dict(common, **f)
        if isinstance(common.get("entry"), dict) and isinstance(f.get("entry"), dict):
            whole["entry"] = dict(common["entry"], **f["entry"])
        for kind in ("arrays", "params"):
            specs = []
            for item in whole.get(kind) or []:
                if isinstance(item, str):
                    spec = (shared.get(kind) or {}).get(item)
                    if not isinstance(spec, dict) or "name" in spec:
                        found.append("function %s: %s names %r, which shared.%s does not state (a spec without its "
                                     "name)" % (f.get("name"), kind, item, kind))
                        continue
                    used.add((kind, item))
                    item = dict({"name": item}, **copy.deepcopy(spec))
                specs.append(item)
            if kind in whole:
                whole[kind] = specs
        functions.append(whole)
    for kind in ("arrays", "params"):
        for name in shared.get(kind) or {}:
            if (kind, name) not in used:
                found.append("shared.%s %s is used by no function" % (kind, name))
    if problems is None and found:
        raise ValueError("; ".join(found))
    out = {k: v for k, v in doc.items() if k != "shared"}
    out["functions"] = functions
    return out
