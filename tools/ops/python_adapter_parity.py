#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CAPABILITY COMPARISON of the existing `mojolearn` package and the generated `mojolearn_capi` adapter (lane
A-PYTHON, 2026-12-06; Andrew: "we should be cautious when deprecating the existing python because we don't want to
lose capability").

    python3 tools/ops/python_adapter_parity.py           write docs/plans/PYTHON_ADAPTER_PARITY.md
    python3 tools/ops/python_adapter_parity.py --check   rc 1 when the file differs from what the sources give

PURE READING: no import of either package. Reads the inventory of public names (docs/plans/C_LIBRARY_PASS3_SPEC.md
sections 1.4-1.6, and the static `__all__` of bindings/mojolearn/__init__.py), the manifest capi/mojolearn_api.json
with the generated adapter's offer rule (tools/ops/adapter_templates/python_template.py `python_offered`), the spec's
lane tables (section 7) for the lane that brings a name, and the old package's SOURCE (Python's ast: each class's
constructor parameters, public methods, properties and the "Attributes" section of its docstring, through the bases the
package defines). One row per public name: name | kind | family | served by the generated adapter | everything the old
public surface has that the manifest (as the adapter offers it) lacks.

Serial by nature: it reads a few hundred small text files once and writes one (well under a second); there is no
independent unit worth a process.

Limits (stated in the generated file too): an attribute the old class sets without documenting it in its docstring's
"Attributes" section is not seen; a base class defined outside bindings/mojolearn is not read (named in the row); a
name whose definition line is not a `class` or `def` statement (a door name made at import) gets its served status
only.
"""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapter_templates import python_template  # noqa: E402

SPEC = REPO / "docs" / "plans" / "C_LIBRARY_PASS3_SPEC.md"
INIT = REPO / "bindings" / "mojolearn" / "__init__.py"
PKG = REPO / "bindings" / "mojolearn"
MANIFEST = REPO / "capi" / "mojolearn_api.json"
OUT = REPO / "docs" / "plans" / "PYTHON_ADAPTER_PARITY.md"

KINDS = ("MS", "MP", "META", "FN", "NM", "CU", "CONST", "AO", "MOD")
CLASS_KINDS = ("MS", "MP", "META", "NM", "CU")
# what the generated adapter's runtime gives every estimator (python_capi/mojolearn_capi/_runtime.py `_Estimator`):
# the old class's method of that name is not a lack
RUNTIME_METHODS = {"get_params", "set_params", "close", "fitted_digest", "digest_", "fitted_training_digest",
                   "training_digest_"}
# lane M-DIGEST: training_digest_ is the core's training digest (mojolearn_member_training_digest)
RUNTIME_ATTRIBUTES = {"digest_", "training_digest_"}


# ---- the inventory (spec 1.4 - 1.6)


def inventory(spec_text):
    """[(name, kind, group, file or None, line or None)] in the spec's order, from the rows of sections 1.4 to 1.6 (a
    row may hold several (name, kind, definition) triples; a definition that is only a line number takes the file of
    the row before it in the same group, or the file named in the group's heading)."""
    lines = spec_text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("### 1.4"))
    end = next(i for i, l in enumerate(lines) if l.startswith("### 1.7"))
    rows, seen = [], set()
    group, group_file, last_file = "MEMBER", None, None
    for line in lines[start:end]:
        if line.startswith("### 1.4"):
            group, group_file, last_file = "MEMBER", None, None
            continue
        heading = re.match(r"^\*\*([A-Za-z0-9_-]+)\*\*(.*)$", line)
        if heading:
            group = heading.group(1)
            found = re.search(r"([A-Za-z0-9_/]+\.py)", heading.group(2))
            group_file = found.group(1) if found else None
            last_file = group_file
            continue
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        i = 0
        while i + 1 < len(cells):
            name, kind = cells[i].strip("` "), cells[i + 1]
            if kind in KINDS and name and name not in ("public name", "name"):
                definition = cells[i + 2] if i + 2 < len(cells) else ""
                found = re.match(r"^([A-Za-z0-9_/]+\.py)?:?(\d+)", definition)
                path = line_no = None
                if found:
                    path = found.group(1) or last_file
                    line_no = int(found.group(2))
                    if found.group(1):
                        last_file = found.group(1)
                if name not in seen:
                    seen.add(name)
                    rows.append((name, kind, group, path, line_no))
                i += 3
            else:
                i += 1
    return rows


def static_all(init_text):
    """The names of the static `__all__` list of bindings/mojolearn/__init__.py (ast; no import)."""
    tree = ast.parse(init_text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            if isinstance(node.value, (ast.List, ast.Tuple)):
                return [e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


# ---- the lanes (spec section 7)


def lane_table(spec_text):
    """[(lane, text of its row)] of the lane tables of spec 7.1, 7.2 and 7.4."""
    out = []
    lines = spec_text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("### 7.1"))
    end = next(i for i, l in enumerate(lines) if l.startswith("### 7.5"))
    for line in lines[start:end]:
        if not line.startswith("| ") or line.startswith("| lane") or line.startswith("| # ") or \
                line.startswith("|---"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        # the Python surface defects' table of 7.4 (P1-P27, P28 ...) names no lane: its rows are skipped
        if len(cells) >= 2 and not re.match(r"^P\d+(-P\d+)?$", cells[0]):
            out.append((cells[0], " ".join(cells[1:3])))
    return out


def lane_of(name, group, lanes):
    """The lane whose scope names this public name (its dotted name, its bare name, then its module), else None."""
    bare = name.rsplit(".", 1)[-1]
    module = name.split(".", 1)[0] if "." in name else None
    for probe in (name, bare if len(bare) >= 4 else None, module, group):
        if not probe:
            continue
        pattern = re.compile(r"(?<![\w.])%s(?![\w])" % re.escape(probe))
        for lane, text in lanes:
            if pattern.search(text):
                return lane
    return None


# ---- the old package's source


class Source:
    """The old package's modules, parsed once each (ast), and the classes and functions they define or import."""

    def __init__(self):
        self.trees = {}

    def tree(self, rel):
        if rel not in self.trees:
            path = PKG / rel
            try:
                self.trees[rel] = ast.parse(path.read_text())
            except (OSError, SyntaxError):
                self.trees[rel] = None
        return self.trees[rel]

    def node_at(self, rel, line, name):
        """The class or def statement of `name` at `line` of `rel` (or the one of that name in the module)."""
        tree = self.tree(rel)
        if tree is None:
            return None
        bare = name.rsplit(".", 1)[-1]
        best = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                if node.lineno == line or (node.name == bare and best is None):
                    best = node
                    if node.lineno == line:
                        break
        return best

    def resolve(self, rel, name, depth=0):
        """(module rel path, ClassDef) of a class name used in module `rel`: defined there, or imported from a module
        of the package (`from .x import Y [as Z]`); None when it is defined outside the package (or the imports go
        round in a circle)."""
        tree = self.tree(rel)
        if tree is None or depth > 8:
            return None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == name:
                return rel, node
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1 and node.module:
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        base_dir = Path(rel).parent
                        for _ in range(node.level - 1):
                            base_dir = base_dir.parent
                        target = (base_dir / (node.module.replace(".", "/") + ".py")).as_posix()
                        if target != rel:
                            return self.resolve(target, alias.name, depth + 1)
        return None


def decorated_property(fn):
    return any((isinstance(d, ast.Name) and d.id in ("property", "cached_property")) or
               (isinstance(d, ast.Attribute) and d.attr in ("setter", "getter", "cached_property"))
               for d in fn.decorator_list)


def docstring_attributes(node):
    """The names of the numpy-style "Attributes" section of a class docstring."""
    doc = ast.get_docstring(node) or ""
    lines = doc.splitlines()
    out = []
    for i, line in enumerate(lines):
        if line.strip() == "Attributes" and i + 1 < len(lines) and set(lines[i + 1].strip()) == {"-"}:
            indent = len(line) - len(line.lstrip())
            for entry in lines[i + 2:]:
                if not entry.strip():
                    continue
                here = len(entry) - len(entry.lstrip())
                if here < indent:
                    break
                if here == indent:
                    nxt = entry.strip()
                    if re.match(r"^[A-Za-z]+$", nxt) and nxt[0].isupper():
                        break  # the next section's title
                    head = re.match(r"^([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*(?::|$)", nxt)
                    if head:
                        out += [n.strip() for n in head.group(1).split(",")]
            break
    return out


def class_surface(source, rel, node, depth=0, seen=None):
    """(params, methods, attributes, bases not read) of an old class, through the bases the package defines."""
    seen = seen if seen is not None else set()
    params, methods, attrs, unread = [], set(), set(docstring_attributes(node)), set()
    init = None
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            if item.name == "__init__":
                init = item
            elif not item.name.startswith("_"):
                if decorated_property(item):
                    attrs.add(item.name)
                else:
                    methods.add(item.name)
        elif isinstance(item, ast.Assign):
            for t in item.targets:
                if isinstance(t, ast.Name) and not t.id.startswith("_") and not isinstance(item.value, ast.Constant):
                    (attrs if t.id.endswith("_") else methods).add(t.id)
    if init is not None:
        a = init.args
        params = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs if x.arg != "self"]
    for base in node.bases:
        bname = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
        if bname in (None, "object") or depth > 6:
            continue
        found = source.resolve(rel, bname)
        if found is None:
            unread.add(bname)
            continue
        key = (found[0], found[1].name)
        if key in seen:
            continue
        seen.add(key)
        bp, bm, ba, bu = class_surface(source, found[0], found[1], depth + 1, seen)
        if init is None and not params:
            params = bp
        methods |= bm
        attrs |= ba
        unread |= bu
    return params, methods, attrs, unread


def function_params(node):
    a = node.args
    return [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]


# ---- the rows


RULE = ("RETIRING A FAMILY'S HAND-WRITTEN DOOR (bindings/member_<family>_*_door.mojo and its *_unpack / *_pack files) "
        "IS ALLOWED ONLY WHEN EVERY ROW OF THAT FAMILY BELOW IS \"yes\" AND ITS LAST COLUMN IS EMPTY (Andrew, "
        "2026-12-06: no capability is lost when the old package is retired). A row with anything in its last column "
        "is a capability of the old package the generated adapter does not have yet.")


def served_rows(manifest):
    offered, left = python_template.python_offered(manifest)
    est_names = {e["name"] for e in offered}
    functions, fleft = python_template.python_functions(manifest, est_names)
    constants, cleft = python_template.python_constants(manifest, functions, est_names)
    return offered, left + fleft + cleft, functions, constants


def describe(rows, manifest, source, lanes):
    offered, left, functions, constants = served_rows(manifest)
    by_offered = {e["name"]: e for e in offered}
    by_manifest = {e["name"]: e for e in manifest["estimators"]}
    fn_paths = {f["path"]: f for f in functions}
    fn_manifest = {f["path"]: f for f in manifest.get("functions", [])}
    const_paths = {("%s.%s" % (c["module"], c["name"]) if c["module"] else c["name"]) for c in constants}
    modules = {f["module"].split(".")[0] for f in functions if f["module"]} | {
        c["module"].split(".")[0] for c in constants if c["module"]}
    reasons = {}
    for est, member, why in left:
        reasons.setdefault(est, []).append((member, why))
    out = []
    for name, kind, group, path, line in rows:
        family = group
        lacks = []
        # an estimator is named by its class name in the manifest (`model_selection.GridSearchCV` is GridSearchCV)
        est = name.rsplit(".", 1)[-1] if kind in CLASS_KINDS else name
        if est in by_manifest:
            family = by_manifest[est]["family"]
        # served?
        if est in by_offered:
            served = "yes"
        elif est in by_manifest:
            whole = [w for m, w in reasons.get(est, []) if m is None]
            served = "no: %s" % (whole[0] if whole else "not offered")
        elif name in fn_paths:
            served = "yes"
        elif name in fn_manifest:
            whole = [w for m, w in reasons.get(name, []) if m is None]
            served = "no: %s" % (whole[0] if whole else "not offered")
        elif name in const_paths:
            served = "yes"
        elif kind == "MOD":
            served = "yes (module)" if name in modules else "namespace: each adapter lays out its own; nothing in it " \
                                                            "is served yet"
        elif kind == "AO":
            served = "adapter-only: a Python idiom kept in the Python adapter (spec 1.2 AO)"
        else:
            lane = lane_of(name, group, lanes)
            served = "not in C yet: %s" % ("spec lane %s" % lane if lane else "spec 1.6 group %s, no lane names it"
                                           % group)
        # what the old surface has that the manifest lacks
        node = source.node_at(path, line, name) if path else None
        if kind in CLASS_KINDS and isinstance(node, ast.ClassDef):
            params, methods, attrs, unread = class_surface(source, path, node)
            e = by_offered.get(est) or by_manifest.get(est)
            if e is not None:
                offered_e = by_offered.get(est)
                new_params = {p["name"] for p in e["params"]}
                new_methods = {m["name"] for m in (offered_e["offered_methods"] if offered_e else [])}
                new_attrs = {a["name"] for a in (offered_e["offered_attributes"] if offered_e else [])}
                # a member the manifest has and the adapter does not offer carries the offer rule's reason
                why_of = {m: w for m, w in reasons.get(est, []) if m is not None}

                def named(m):
                    return "%s (%s)" % (m, why_of[m]) if m in why_of else m

                p_lack = [p for p in params if p not in new_params]
                m_lack = [named(m) for m in sorted(methods) if m not in new_methods and m not in RUNTIME_METHODS]
                a_lack = [named(a) for a in sorted(attrs) if a not in new_attrs and a not in RUNTIME_ATTRIBUTES]
                if p_lack:
                    lacks.append("parameters: %s" % ", ".join(p_lack))
                if m_lack:
                    lacks.append("methods: %s" % ", ".join(m_lack))
                if a_lack:
                    lacks.append("attributes: %s" % ", ".join(a_lack))
            elif served.startswith("not in C") or served.startswith("adapter"):
                if params or methods or attrs:
                    lacks.append("the whole class: %d parameters, methods %s, attributes %s" % (
                        len(params), ", ".join(sorted(methods)) or "none", ", ".join(sorted(attrs)) or "none"))
            if unread:
                lacks.append("bases not read (outside the package): %s" % ", ".join(sorted(unread)))
        elif kind == "FN" and isinstance(node, ast.FunctionDef):
            f = fn_manifest.get(name)
            if f is not None:
                new = {s["name"] for s in f["signature"]}
                missing = [p for p in function_params(node) if p not in new and p not in ("self",)]
                if missing:
                    lacks.append("arguments: %s" % ", ".join(missing))
        elif kind in CLASS_KINDS + ("FN",) and path and node is None:
            lacks.append("definition not read (%s:%s is not a class or def of this name)" % (path, line))
        if not served.startswith("yes") and not served.startswith("adapter") and not lacks and kind != "MOD":
            lacks.append("all of it (not served)")
        out.append((name, kind, family, served, "; ".join(lacks)))
    return out


def cell(text):
    return text.replace("|", "\\|").replace("\n", " ")


def render(rows):
    total = len(rows)
    yes = sum(1 for r in rows if r[3].startswith("yes") and not r[4])
    yes_lacking = sum(1 for r in rows if r[3].startswith("yes") and r[4])
    by_kind = {}
    for r in rows:
        by_kind.setdefault(r[1], [0, 0])
        by_kind[r[1]][0] += 1
        if r[3].startswith("yes") and not r[4]:
            by_kind[r[1]][1] += 1
    out = ["# THE PYTHON ADAPTER PARITY (generated)", "",
           "GENERATED by tools/ops/python_adapter_parity.py from docs/plans/C_LIBRARY_PASS3_SPEC.md (1.4-1.6, 7), "
           "bindings/mojolearn (its source, read; nothing imported) and capi/mojolearn_api.json; do not edit. "
           "Regenerate with `python3 tools/ops/python_adapter_parity.py`.", "",
           "**%s**" % RULE, "",
           "The generated adapter is `mojolearn_capi` (python_capi/, tools/ops/adapter_templates/python_template.py); "
           "the existing package is `mojolearn` (bindings/). `python_capi/tests/test_against_existing.py` compares their "
           "bytes at run time; this file compares their public surfaces by reading.", "",
           "Limits: an attribute the old class sets without listing it in its docstring's \"Attributes\" section is not "
           "seen; a base class defined outside bindings/mojolearn is not read (named in the row); a name whose "
           "definition line is not a class or def statement gets its served status only.", "",
           "## Counts", "",
           "%d public names; %d served with nothing lacking; %d served with something lacking." % (total, yes,
                                                                                                    yes_lacking), "",
           "| kind | names | served, nothing lacking |", "|---|---|---|"]
    for kind in KINDS + tuple(k for k in by_kind if k not in KINDS):
        if kind in by_kind:
            out.append("| %s | %d | %d |" % (kind, by_kind[kind][0], by_kind[kind][1]))
    out += ["", "## Rows", "",
            "| name | kind | family / group | served by mojolearn_capi | what the old public surface has that the "
            "generated adapter lacks |", "|---|---|---|---|---|"]
    for name, kind, family, served, lacks in rows:
        out.append("| %s | %s | %s | %s | %s |" % (cell(name), kind, cell(family), cell(served), cell(lacks)))
    return "\n".join(out) + "\n"


def build():
    spec_text = SPEC.read_text()
    manifest = json.loads(MANIFEST.read_text())
    rows = inventory(spec_text)
    known = {r[0] for r in rows}
    for name in static_all(INIT.read_text()):
        if name not in known:
            rows.append((name, "?", "not in the spec's inventory", None, None))
            known.add(name)
    return render(describe(rows, manifest, Source(), lane_table(spec_text)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = build()
    old = OUT.read_text() if OUT.exists() else None
    if args.check:
        if old != text:
            print("PARITY docs/plans/PYTHON_ADAPTER_PARITY.md differs from its sources: run python3 "
                  "tools/ops/python_adapter_parity.py")
            return 1
        print("python_adapter_parity: up to date")
        return 0
    if old != text:
        OUT.write_text(text)
        print("python_adapter_parity: wrote docs/plans/PYTHON_ADAPTER_PARITY.md")
    else:
        print("python_adapter_parity: up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
