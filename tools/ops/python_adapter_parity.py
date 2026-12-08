#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CAPABILITY COMPARISON of the existing `mojolearn` package and the generated `mojolearn_capi` adapter (lane
A-PYTHON, 2026-12-06; Andrew: "we should be cautious when deprecating the existing python because we don't want to
lose capability").

    python3 tools/ops/python_adapter_parity.py           write docs/plans/PYTHON_ADAPTER_PARITY.md
    python3 tools/ops/python_adapter_parity.py --check   rc 1 when the file differs from what the sources give

PURE READING: no import of either package. Reads the inventory of public names (docs/plans/C_LIBRARY_PASS3_SPEC.md
sections 1.4-1.6, and the static `__all__` of bindings/mojolearn/__init__.py), the manifest capi/mojolearn_api.json
through the plan layer (tools/ops/adapter_templates/plan.py `build_plans`, once) with the generated adapter's offer
rule (tools/ops/adapter_templates/python_template.py `python_offered`, which reads plans), the spec's
lane tables (section 7) for the lane that brings a name, and the old package's SOURCE (Python's ast: each class's
constructor parameters, public methods, properties and the "Attributes" section of its docstring, through the bases the
package defines). One row per public name: name | kind | family | served by the generated adapter | everything the old
public surface has that the manifest (as the adapter offers it) lacks.

Serial by nature: it reads a few hundred small text files once and writes one (well under a second); there is no
independent unit worth a process.

Compared per class (lane AUDIT-A-PYTHON added the last four, so that a "yes" with an empty last column is never
optimistic): parameters, methods, attributes (docstring "Attributes", properties, and every `self.<name>_` its methods
set), defaults, positional / keyword-only form, each offered method's arguments; a served name whose definition is
not located says so in its last column.

Limits (stated in the generated file too): an attribute set only by native code or a helper outside the class and not
documented in its docstring's "Attributes" section is not seen; a base class defined outside bindings/mojolearn is not read (named in the row); a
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

from adapter_templates import plan, python_template  # noqa: E402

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
                   # lane A3-PYTHON (ABI 10): mojolearn_member_used, mojolearn_model_save / _load, scikit-learn's clone
                   "numeric_mode_used", "vendor_used", "save", "load", "save_bytes", "load_bytes", "__sklearn_clone__",
                   "training_digest_"}
# lane AUDIT-A3-PYTHON: the model-file methods are the runtime's on every class, but the CORE writes and reads only
# the formats it serves (core/archive_member_entry.mojo; another is refused in words naming the lane that owes it).
# They count as served only for an estimator whose manifest entry names its model file ("model_file": its format tag;
# SHARED NEED: the schema has no such key yet), never optimistically: until then an old save / load is a lack.
MODEL_FILE_METHODS = {"save", "load", "save_bytes", "load_bytes"}
# lane M-DIGEST: training_digest_ is the core's training digest (mojolearn_member_training_digest)
RUNTIME_ATTRIBUTES = {"digest_", "training_digest_"}
RUNTIME = REPO / "python_capi" / "mojolearn_capi" / "_runtime.py"


def runtime_estimator_methods():
    """The public methods the generated runtime's `_Estimator` defines (python_capi/mojolearn_capi/_runtime.py, read
    with ast once, never imported; lane misc-b): a method the runtime gives every estimator (`check` once the runtime
    drives the core's check, core/schema/functions/runtime.json) is not a lack of any class. Never optimistic: a name
    counts only when the runtime file defines it."""
    return runtime_class_methods("_Estimator")


def runtime_class_methods(class_name):
    """The public methods a class of the generated runtime defines (read with ast, never imported). Lane parity29:
    also `_Record`, the class every result object of the generated package is made from (`_record_class`): a method it
    defines (`check`, the old package's inherited CheckMixin.check on OptimizeResult, QPResult, QPInfo,
    OverlapResult) is a method of every result class. Never optimistic: a name counts only when the file defines it."""
    try:
        tree = ast.parse(RUNTIME.read_text())
    except (OSError, SyntaxError):
        return set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {f.name for f in node.body if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")}
    return set()


def runtime_class_bases(class_name):
    """The bases (plain names) of a class of the generated runtime (read with ast, never imported). Lane parity29:
    `_Record(dict)`, so a result class whose old form also subclasses dict (scipy's OptimizeResult) has that base
    in the generated package. Never optimistic: only the names the file writes."""
    try:
        tree = ast.parse(RUNTIME.read_text())
    except (OSError, SyntaxError):
        return set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {b.id for b in node.bases if isinstance(b, ast.Name)}
    return set()


def runtime_exception_modules():
    """{exception class: the public modules the generated package lays it out in} (python_capi/mojolearn_capi/
    _runtime.py `EXCEPTION_MODULES`, read with ast, never imported; lane parity). Never optimistic: a class counts only
    where that table places it."""
    try:
        tree = ast.parse(RUNTIME.read_text())
    except (OSError, SyntaxError):
        return {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EXCEPTION_MODULES"
                                                for t in node.targets):
            found = _literal_or_none(node.value)
            if isinstance(found, dict):
                return {k: tuple(v) for k, v in found.items()}
    return {}


# ---- the public module layout of the existing package (read, never imported). Lane W2-GEN moved it here from the
# template, which reads the manifest's "modules" ONLY: this tool compares the generated layout against the old one.

_LAYOUT_CACHE = []


def _literal_or_none(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError):
        return None


def _static_all(path, sklearn_layout):
    """The names a module's `__all__` lists statically: its list literals, `+=` of list literals and of
    `_SKLEARN_LAYOUT["<module>"]` (bindings/mojolearn/_sklearn_modules.py LAYOUT)."""
    try:
        tree = ast.parse(path.read_text())
    except (OSError, SyntaxError):
        return set()
    names = set()
    for node in tree.body:
        value = None
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            value = node.value
        if value is None:
            continue
        found = _literal_or_none(value)
        if isinstance(found, (list, tuple)):
            names |= {n for n in found if isinstance(n, str)}
        elif isinstance(value, ast.Subscript):
            key = _literal_or_none(value.slice)
            names |= set(sklearn_layout.get(key, ()))
    return names


def _is_self_module(value):
    """True for `sys.modules[__name__]` (any alias of sys): the module binding its own name to itself
    (bindings/mojolearn/_signal_api.py:1087 `signal = _sys.modules[__name__]`, so `from ._signal_api import signal`
    is the module). Lane parity29: that assignment counted as the module DEFINING the name `signal`, so the routed
    file was not taken for the module mojolearn.signal and its row stayed "not in C yet ... all of it (not served)"."""
    return (isinstance(value, ast.Subscript) and isinstance(value.value, ast.Attribute)
            and value.value.attr == "modules" and isinstance(value.slice, ast.Name) and value.slice.id == "__name__")


def lazy_module_aliases(lazy):
    """{public name: rel path of the module file it IS} for `_LAZY_NAMES` entries routing a name to a module file that
    does not define that name (`"signal": "._signal_api"`: mojolearn.signal is the module _signal_api.py itself);
    a name the routed module defines (`"UMAP": ".umap"`) is a name living there, not a module (lane parity)."""
    out = {}
    for name, where in lazy.items():
        if not isinstance(where, str) or not where.startswith(".") or not name.isidentifier() or name != name.lower():
            continue  # (a module name is lower case; a class or a constant routed to a door is a name living there)
        rel = where[1:].replace(".", "/") + ".py"
        path = PKG / rel
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError):
            continue
        defined = any(isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name for n in tree.body) or any(
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
            and not _is_self_module(n.value) for n in tree.body) or name in _exports_table(tree) or any(
            isinstance(n, ast.ImportFrom) and any((a.asname or a.name) == name for a in n.names) for n in tree.body)
        # (a door answering names in a module `__getattr__` without an _EXPORTS table may define any name: never
        # taken for a module)
        lazy_door = any(isinstance(n, ast.FunctionDef) and n.name == "__getattr__" for n in tree.body)
        if not defined and not lazy_door:
            out[name] = rel
    return out


def old_layout():
    """{public submodule of the existing package: the public names it holds} (bindings/mojolearn/__init__.py
    `_LAZY_NAMES`: a key whose value is None is a submodule, a name whose value is '.<submodule>' lives there; each
    public module file's static `__all__`; _sklearn_modules.py LAYOUT). Read ONCE per run, never imported."""
    if _LAYOUT_CACHE:
        return _LAYOUT_CACHE[0]
    layout = {}
    try:
        tree = ast.parse(INIT.read_text())
    except (OSError, SyntaxError):
        _LAYOUT_CACHE.append(layout)
        return layout
    lazy = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_LAZY_NAMES"
                                                for t in node.targets):
            found = _literal_or_none(node.value)
            if isinstance(found, dict):
                lazy = found
    sk = {}
    try:
        sk_tree = ast.parse((PKG / "_sklearn_modules.py").read_text())
        for node in sk_tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "LAYOUT" for t in node.targets):
                found = _literal_or_none(node.value)
                if isinstance(found, dict):
                    sk = found
    except (OSError, SyntaxError):
        pass
    modules = [m for m, where in lazy.items() if where is None]
    # lane parity: a public module the package serves from a file of another name (`"signal": "._signal_api"`: the
    # file is _signal_api.py so that no signal.py shadows the standard library), `lazy_module_aliases`
    aliases = lazy_module_aliases(lazy)
    modules += [m for m in aliases if m not in modules]
    # lane AUDIT-A3-PYTHON: the public module FILES too (naive_bayes.py, gaussian_process.py, tree/...)
    for path in sorted(PKG.iterdir()) if PKG.is_dir() else ():
        stem = path.stem if path.suffix == ".py" else (path.name if (path / "__init__.py").is_file() else None)
        if stem and stem not in modules and stem != "__init__":
            modules.append(stem)
    for module in modules:
        if module.startswith("_") or not module.isidentifier():
            continue
        names = {n for n, w in lazy.items() if w == "." + module}
        names |= set(sk.get(module, ()))
        for path in (PKG / (module + ".py"), PKG / module / "__init__.py") + (
                (PKG / aliases[module],) if module in aliases else ()):
            if path.is_file():
                names |= _static_all(path, sk)
        layout[module] = names
    _LAYOUT_CACHE.append(layout)
    return layout


# ---- the inventory (spec 1.4 - 1.6)


def inventory(spec_text):
    """[(name, kind, group, file or None, line or None)] in the spec's order, from the rows of sections 1.4 to 1.6 (a
    row may hold several (name, kind, definition) triples; a definition that is only a line number takes the file of
    the row before it in the same group, or the file named in the group's heading)."""
    lines = spec_text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("### 1.4"))
    end = next(i for i, l in enumerate(lines) if l.startswith("### 1.7"))
    rows, seen = [], set()
    # (parity-par W-PAR1, lane parity: a ditto ":<line>" takes the file of the SAME column of the rows before it: spec
    # 1.6's PAR table holds two triples per row, and the single `last_file` gave a left ditto the RIGHT column's file)
    group, group_file, last_file, last_files = "MEMBER", None, None, {}
    for line in lines[start:end]:
        if line.startswith("### 1.4"):
            group, group_file, last_file, last_files = "MEMBER", None, None, {}
            continue
        heading = re.match(r"^\*\*([A-Za-z0-9_-]+)\*\*(.*)$", line)
        if heading:
            group = heading.group(1)
            found = re.search(r"([A-Za-z0-9_/]+\.py)", heading.group(2))
            group_file = found.group(1) if found else None
            last_file, last_files = group_file, {}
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
                    path = found.group(1) or last_files.get(i) or last_file
                    line_no = int(found.group(2))
                    if found.group(1):
                        last_file = found.group(1)
                        last_files[i] = found.group(1)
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


def lazy_expansion_names(init_text):
    """The names bindings/mojolearn/__init__.py adds to `__all__` from `_LAZY_NAMES` (those routed to an
    `._expansion_*` door), read statically (ast; no import)."""
    tree = ast.parse(init_text)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_LAZY_NAMES"
                                                for t in node.targets) and isinstance(node.value, ast.Dict):
            out = []
            for k, v in zip(node.value.keys, node.value.values):
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant) and isinstance(v.value, str) \
                        and v.value.startswith("._expansion_"):
                    out.append(k.value)
            return out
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
    """The lane whose scope names this public name (its dotted name, its bare name, then its module), else None.

    A probe never matches inside a repository PATH (lane wire-gen, 2026-12-07, FOLLOWUPS "17 training.* names"): the
    module probe `training` matched M-MLPSEQ's file column `training/mlp_member.mojo`, so the 17 training.* names of
    lane NN2 were assigned to M-MLPSEQ. A word followed or preceded by "/" is a directory of a path, never a public
    name, so it is not a lane's scope."""
    bare = name.rsplit(".", 1)[-1]
    module = name.split(".", 1)[0] if "." in name else None
    for probe in (name, bare if len(bare) >= 4 else None, module, group):
        if not probe:
            continue
        pattern = re.compile(r"(?<![\w./])%s(?![\w/])" % re.escape(probe))
        for lane, text in lanes:
            if pattern.search(text):
                return lane
    return None


# ---- the old package's source

#: (lane lack-a3) Public names whose old definition is a NATIVE door the AST cannot read (the module's `__getattr__`
#: hands out a binding): {row name: (the door that defines it, its Python signature as the door parses its arguments)}.
#: Read by hand from the door, kept beside it here so the row is compared like any def (never assumed equal).
NATIVE_SURFACES = {
    "linalg_fast.has_bf16": ("bindings/apple_fast_bf16_public_door.mojo:62 fast_bf16_available_binding", ""),
    "linalg_fast.to_bf16": ("bindings/apple_fast_bf16_public_door.mojo:232 public_fast_to_bf16_binding "
                            "(_single_operand 'x')", "x"),
    "linalg_fast.from_bf16": ("bindings/apple_fast_bf16_public_door.mojo:239 public_fast_from_bf16_binding "
                              "(_single_operand 'bits')", "bits"),
    "linalg_fast.matmul_bf16": ("bindings/apple_fast_bf16_public_door.mojo:246 fast_matmul_bf16_binding (a, b "
                                "positional-or-keyword; transpose_a, transpose_b, out keywords)",
                                "a, b, *, transpose_a=False, transpose_b=False, out=None"),
}


def _exports_table(tree):
    """{name: module} of a lazy door module's `_EXPORTS` table (lane parity): `_EXPORTS = {**dict.fromkeys((names),
    "<module>"), ...}`, `_EXPORTS = dict.fromkeys((names), "<module>")` or a dict literal of str to str. Read from the
    AST (the `**` splats are not a literal); {} for a module without one."""
    out = {}

    def fromkeys(call):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "fromkeys"
                and len(call.args) == 2):
            return
        names = _literal_or_none(call.args[0])
        module = _literal_or_none(call.args[1])
        if isinstance(names, (tuple, list)) and isinstance(module, str):
            out.update({n: module for n in names if isinstance(n, str)})

    for node in tree.body:
        if not (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_EXPORTS"
                                                     for t in node.targets)):
            continue
        value = node.value
        if isinstance(value, ast.Dict):
            for k, v in zip(value.keys, value.values):
                if k is None:
                    fromkeys(v)
                elif isinstance(k, ast.Constant) and isinstance(k.value, str):
                    module = _literal_or_none(v)
                    if isinstance(module, str):
                        out[k.value] = module
        else:
            fromkeys(value)
    return out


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
        """The class or def statement of `name` at `line` of `rel` (or the one of that name in the module). (lane
        lack-a3) A module-level alias `name = other` (lowbit.materialize = unpack) is the def of `other`; a name whose
        old definition is a native door the AST cannot read is the signature recorded in NATIVE_SURFACES."""
        bare = name.rsplit(".", 1)[-1]
        if name in NATIVE_SURFACES:
            return ast.parse("def %s(%s): pass" % (bare, NATIVE_SURFACES[name][1])).body[0]
        tree = self.tree(rel)
        if tree is None:
            return None
        # lane parity (2026-12-07): the def NAMED `bare` wins over another def at the spec's line (the spec gives
        # models.Checkpoint as safetensors.py:128, its __init__, and SafetensorsFile as :86, its __init__: the old rule
        # took the __init__ at that line and the class was "definition not compared"); among several of that name the
        # one at the line, else the first; another def at the line only when no def has the name (shown as not
        # compared, never as the row's class)
        best = None
        at_line = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                if node.name == bare and (best is None or node.lineno == line):
                    best = node
                    if node.lineno == line:
                        break
                elif node.lineno == line and at_line is None:
                    at_line = node
        if best is None:
            best = at_line
        if best is None or best.name != bare:
            for node in tree.body:
                if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Name)
                        and any(isinstance(t, ast.Name) and t.id == bare for t in node.targets)):
                    for target in tree.body:
                        if isinstance(target, (ast.ClassDef, ast.FunctionDef)) and target.name == node.value.id:
                            return target
        return best

    def resolve(self, rel, name, depth=0):
        """(module rel path, ClassDef) of a class name used in module `rel`: defined there, or imported from a module
        of the package (`from .x import Y [as Z]`); None when it is defined outside the package (or the imports go
        round in a circle)."""
        tree = self.tree(rel)
        if tree is None or depth > 8:
            return None
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
                return rel, node
        # lane wire-gen (lack-b W7c): a name bound by assignment (`numeric_profile = _numeric_profile.default_profile`,
        # `alias = other`) is compared through what it is bound to: the module attribute's def, or the other name
        for node in tree.body:
            if not (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name
                                                         for t in node.targets)):
                continue
            value = node.value
            if isinstance(value, ast.Name) and value.id != name:
                return self.resolve(rel, value.id, depth + 1)
            if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
                module = self.module_of(rel, value.value.id)
                if module is not None:
                    return self.resolve(module, value.attr, depth + 1)
        # lane parity (2026-12-07): a lazy door module (`_expansion_decomp.py`, `_expansion_prep.py`, ...) names the
        # module defining each of its names in a module-level `_EXPORTS` table (`**dict.fromkeys((names), "<module>")`)
        # and imports it in `__getattr__` at the first read: the name's def is THAT module's (the 25 "?" rows chi2,
        # lu_factor, woe_binning, ... were "old definition not located" because this table was not read)
        where = _exports_table(tree).get(name)
        if where is not None:
            target = (Path(rel).parent / (where.replace(".", "/") + ".py")).as_posix()
            if target != rel:
                found = self.resolve(target, name, depth + 1)
                if found is not None:
                    return found
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 1 and node.module:
                for alias in node.names:
                    if (alias.asname or alias.name) == name:
                        base_dir = Path(rel).parent
                        for _ in range(node.level - 1):
                            base_dir = base_dir.parent
                        target = (base_dir / (node.module.replace(".", "/") + ".py")).as_posix()
                        if target != rel:
                            found = self.resolve(target, alias.name, depth + 1)
                            if found is None and (PKG / base_dir / node.module.replace(".", "/") /
                                                  "__init__.py").is_file():
                                # `from .sub import Y` where sub is a package
                                found = self.resolve((base_dir / node.module.replace(".", "/") /
                                                      "__init__.py").as_posix(), alias.name, depth + 1)
                            return found
        return None

    def module_of(self, rel, local):
        """The rel path of the package module bound to the local name `local` in module `rel` (`from . import x [as
        local]`, `from .pkg import x`), or None."""
        tree = self.tree(rel)
        if tree is None:
            return None
        base_dir = Path(rel).parent
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level < 1:
                continue
            here = base_dir
            for _ in range(node.level - 1):
                here = here.parent
            for alias in node.names:
                if (alias.asname or alias.name) != local:
                    continue
                parts = ([node.module.replace(".", "/")] if node.module else []) + [alias.name]
                stem = here.joinpath(*parts)
                for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
                    if (PKG / candidate).is_file():
                        return candidate.as_posix()
        return None

    def deprecated_alias(self, name):
        """(rel path, node) of the class a DEPRECATED alias stands for: a module of the package whose module-level
        `_DEPRECATED_ALIASES = {"Name": "Target"}` table its `__getattr__` serves (bindings/mojolearn/tokenizer.py:
        GPT2Tokenizer -> BpeTokenizer, which bindings/mojolearn/__init__.py:632 forwards), compared as the target's
        def. Lane parity29: the generator reads that table already (gen_member_schema, the pure alias's check); this
        tool did not, so the row was "definition not read". Only modules whose text names the table are parsed."""
        for path in sorted(PKG.glob("*.py")):
            try:
                if "_DEPRECATED_ALIASES" not in path.read_text():
                    continue
            except OSError:
                continue
            rel = path.name
            tree = self.tree(rel)
            for node in (tree.body if tree is not None else ()):
                if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                        and node.targets[0].id == "_DEPRECATED_ALIASES"):
                    found = _literal_or_none(node.value)
                    target = found.get(name) if isinstance(found, dict) else None
                    if isinstance(target, str) and target != name:
                        return self.resolve(rel, target)
        return None

    def lazy(self, name):
        """(rel path, node) of a public name bindings/mojolearn/__init__.py lists in `_LAZY_NAMES` as living in
        '.<module>' (an `._expansion_*` door module or a public submodule): lane wire-gen (lack-b W7e), so a "?" row
        whose definition the spec does not give is compared against the def the package actually imports."""
        tree = self.tree("__init__.py")
        if tree is None:
            return None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_LAZY_NAMES"
                                                    for t in node.targets):
                found = _literal_or_none(node.value)
                where = found.get(name) if isinstance(found, dict) else None
                if not isinstance(where, str) or not where.startswith("."):
                    return None
                stem = Path(where[1:].replace(".", "/"))
                for candidate in (stem.with_suffix(".py"), stem / "__init__.py"):
                    if (PKG / candidate).is_file():
                        return self.resolve(candidate.as_posix(), name)
        return None


def decorated_property(fn):
    return any((isinstance(d, ast.Name) and d.id in ("property", "cached_property")) or
               (isinstance(d, ast.Attribute) and d.attr in ("setter", "getter", "deleter", "cached_property"))
               for d in fn.decorator_list)


def _makes_property(source, rel, value):
    """True when `value` is a call of a def of the package whose body returns `property(...)` (the optimizers'
    `t = _word(0)`, bindings/mojolearn/_x_sequence_optim.py:15-28): a class attribute so made is a property (parity-nn
    W-NN2)."""
    if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name):
        return False
    found = source.resolve(rel, value.func.id)
    if found is None or not isinstance(found[1], ast.FunctionDef):
        return False
    return any(isinstance(r, ast.Return) and isinstance(r.value, ast.Call) and isinstance(r.value.func, ast.Name)
               and r.value.func.id == "property" for r in ast.walk(found[1]))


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


def self_attributes(fn):
    """The public fitted-attribute names (ending in "_") a method sets on `self` (`self.x_ = ...`, augmented and
    annotated assignments, tuple targets, `setattr(self, "x_", ...)`): an attribute the docstring does not list is still
    seen, so a row is never "nothing lacking" because a docstring was short (lane AUDIT-A-PYTHON)."""
    out = set()

    def target(t):
        if isinstance(t, (ast.Tuple, ast.List)):
            for e in t.elts:
                target(e)
        elif (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"
              and t.attr.endswith("_") and not t.attr.startswith("_")):
            out.add(t.attr)

    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                target(t)
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            target(node.target)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr"
              and len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == "self"
              and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            name = node.args[1].value
            if name.endswith("_") and not name.startswith("_"):
                out.add(name)
    return out


class _Arguments(list):
    """A def's named arguments, with `positional`: those a caller may pass by position (lane AUDIT-A3-PYTHON)."""
    positional = ()


def call_arguments(fn):
    """The named arguments of a def (no self / cls, no *args / **kwargs); `.positional` the ones taken by position."""
    a = fn.args
    out = _Arguments(x.arg for x in a.posonlyargs + a.args + a.kwonlyargs if x.arg not in ("self", "cls"))
    out.positional = tuple(x.arg for x in a.posonlyargs + a.args if x.arg not in ("self", "cls"))
    return out


def init_defaults(fn):
    """{parameter: (literal default or _NO_LITERAL, positional?)} of an __init__."""
    a = fn.args
    positional = [x for x in a.posonlyargs + a.args if x.arg != "self"]
    out = {}
    pos_defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    for x, d in zip(positional, pos_defaults):
        out[x.arg] = (_literal(d), True)
    for x, d in zip(a.kwonlyargs, a.kw_defaults):
        out[x.arg] = (_literal(d), False)
    return out


_NO_LITERAL = object()


def _literal(node):
    if node is None:
        return _NO_LITERAL
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return _NO_LITERAL


def only_refuses(fn):
    """True for a def whose whole body (its docstring aside) is one `raise AttributeError(...)`: a method the class
    does not have, as Python answers it (lane lack-a: the classifiers' `available_if` fit_transform,
    bindings/mojolearn/_prep_classify.py:142-144, raises "object has no attribute 'fit_transform'" on every class
    without `transform`, so QuadraticDiscriminantAnalysis has no fit_transform to serve)."""
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                       and isinstance(s.value.value, str))]
    if len(body) != 1 or not isinstance(body[0], ast.Raise) or body[0].exc is None:
        return False
    exc = body[0].exc
    callee = exc.func if isinstance(exc, ast.Call) else exc
    # lane wire-gen (lack-b NOT SERVED: KernelPCA.inverse_transform, _decomp_kernel_pca.py:193-196, only raises
    # NotImplementedError on every call): a def that always refuses offers nothing to serve, whichever of the two
    # "this method does not exist" exceptions it raises. Any other body (even one that raises on some inputs) counts.
    return isinstance(callee, ast.Name) and callee.id in ("AttributeError", "NotImplementedError")


def class_surface(source, rel, node, depth=0, seen=None):
    """(params, methods, attributes, bases not read, {method: its arguments}, {param: (default, positional?)}) of an
    old class, through the bases the package defines."""
    seen = seen if seen is not None else set()
    params, methods, attrs, unread = [], set(), set(docstring_attributes(node)), set()
    method_args, defaults = {}, {}
    init = None
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            attrs |= self_attributes(item)
            if item.name == "__init__":
                init = item
            elif not item.name.startswith("_") and not only_refuses(item):
                if decorated_property(item):
                    attrs.add(item.name)
                else:
                    methods.add(item.name)
                    method_args.setdefault(item.name, call_arguments(item))
        elif isinstance(item, ast.Assign):
            for t in item.targets:
                if isinstance(t, ast.Name) and not t.id.startswith("_") and not isinstance(item.value, ast.Constant):
                    # (parity-nn W-NN2: `t = _word(0)`, a call of a module def returning property(...), is an
                    # attribute, as a decorated property is)
                    # (parity-nn W-NN2 addendum c: a value read from a module OUTSIDE the package,
                    # `unicode_version = _unicodedata.unidata_version`, is a class constant: an attribute)
                    outside = (isinstance(item.value, ast.Attribute) and isinstance(item.value.value, ast.Name)
                               and source.module_of(rel, item.value.value.id) is None
                               and source.resolve(rel, item.value.value.id) is None)
                    (attrs if t.id.endswith("_") or outside or _makes_property(source, rel, item.value)
                     else methods).add(t.id)
    if init is not None:
        a = init.args
        params = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs if x.arg != "self"]
        defaults = init_defaults(init)
    for base in node.bases:
        bname = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
        if bname in (None, "object") or depth > 6:
            continue
        found = source.resolve(rel, bname)
        if found is None or not isinstance(found[1], ast.ClassDef):
            unread.add(bname)
            continue
        key = (found[0], found[1].name)
        if key in seen:
            continue
        seen.add(key)
        bp, bm, ba, bu, bargs, bdefaults = class_surface(source, found[0], found[1], depth + 1, seen)
        if init is None and not params:
            params = bp
            defaults = bdefaults
        methods |= bm
        attrs |= ba
        unread |= bu
        for m, args in bargs.items():
            method_args.setdefault(m, args)  # the class's own definition wins over a base's
    return params, methods, attrs, unread, method_args, defaults


def offer_public(m):
    """A manifest method's public Python name (python_template.def_name without the hidden-method underscore)."""
    return m.get("python_name", m["name"])


def _plain(v):
    """A default as plain data for the comparison (tuples as lists)."""
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


def same_default(old, p):
    """Whether the old class's literal default equals the manifest parameter's default."""
    if isinstance(p.get("default_python"), str):
        # parity-nn W-NN6 (not leniency: python_template.default_literal writes exactly this default in the signature)
        new = ast.literal_eval(p["default_python"])
    elif p["has_default_number"]:  # (parity-fix: a plan parameter, plan.param_plan; the raw `"default_number" in p`)
        new = float(str(p["default_number"]))
    else:
        new = p.get("default")
    old, new = _plain(old), _plain(new)
    if isinstance(old, bool) != isinstance(new, bool):
        return False
    if isinstance(old, float) and isinstance(new, float) and old != old and new != new:
        return True  # nan
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return float(old) == float(new)
    return old == new


def function_params(node):
    a = node.args
    return [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]


# ---- the rows


RULE = ("RETIRING A FAMILY'S HAND-WRITTEN DOOR (bindings/member_<family>_*_door.mojo and its *_unpack / *_pack files) "
        "IS ALLOWED ONLY WHEN EVERY ROW OF THAT FAMILY BELOW IS \"yes\" AND ITS LAST COLUMN IS EMPTY (Andrew, "
        "2026-12-06: no capability is lost when the old package is retired). A row with anything in its last column "
        "is a capability of the old package the generated adapter does not have yet.")


def served_rows(plans):
    """(offered estimators, left, offered functions, offered constants) of the PLANS (plan.build_plans, built once by
    `describe`), as the Python template offers them (python_template.render reads plans the same way)."""
    offered, left = python_template.python_offered(plans)
    # lane W2-GEN: a class's maker function ("python_def": make_scorer) is a top-level name of the package too
    est_names = python_template.package_names(offered)
    functions, fleft = python_template.python_functions(plans, est_names)
    constants, cleft = python_template.python_constants(plans, functions, est_names)
    return offered, left + fleft + cleft, functions, constants


def describe(rows, manifest, source, lanes):
    # parity-fix (2026-12-08): the manifest is read through the plan layer ONCE (plan.build_plans), as every template
    # reads it; every entry below (offered or not) is a plan entry: the manifest entry's keys as stated with the plan's
    # normalized keys over them (plan._over). A plan key the manifest may lack is never tested by presence here: each
    # such read takes the plan's stated flag or `is not None` exactly as the raw manifest's presence test was.
    plans = plan.build_plans(manifest)
    offered, left, functions, constants = served_rows(plans)
    by_offered = {e["name"]: e for e in offered}
    by_manifest = {e["name"]: e for e in plans["estimators"]}
    fn_paths = {f["path"]: f for f in functions}
    fn_manifest = {f["path"]: f for f in plans["functions"]}
    const_paths = {("%s.%s" % (c["module"], c["name"]) if c["module"] else c["name"]) for c in constants}
    modules = {m.split(".")[0] for f in functions for m in (f.get("also_modules") or ())} | {
        f["module"].split(".")[0] for f in functions if f["module"]} | {
        c["module"].split(".")[0] for c in constants if c["module"]}
    # lane AUDIT-A3-PYTHON: a public submodule holding an offered estimator is laid out too (generated MODULES, from
    # the manifest's "modules" only: lane W2-GEN)
    layout = python_template.public_layout(plans)
    modules |= {m for m, names in layout.items() if set(names) & set(by_offered)}
    # lane W2-GEN: the maker functions (the manifest's "python_def"), by their bare name, served with their class
    defs = {e["py_def"]: e["name"] for e in offered if e.get("py_def")}
    # lane misc-b (spec Q13: "Results are the fitted state's attributes; function results are RESULT handles read by
    # name"): a Python result class is served by what stands for it in the manifest, and compared against THAT:
    #   - an estimator's "result_class" (GEEResults, UnobservedComponentsResults): the offered estimator itself (its
    #     fit returns it), its methods and attributes;
    #   - a function's "result_class" (BootstrapResult, PortfolioResult): the function's visible outputs;
    #   - an attribute's "compose" class (hmmlearn's ConvergenceMonitor): the composed object's fields and parameters.
    # A result class is made by its estimator's fit or its function, never by the caller: its constructor is not
    # compared (stated in the generated file's limits).
    # lane wire-gen (WIRE_WAVE1_CONTRACT.md G0): "result_class" is ONE key, an object {"name", "fields"?, "parts"?}, on
    # an estimator (its fitted state is the Python results class; misc-b's "results_class" is gone) and on a function
    # (the class of its RESULT). A function's result class is compared against its "fields" when the schema lists them
    # (misc-a W-OPT-1: OptimizeResult, QPResult), else its visible outputs; each of its "parts" (QPResult.info: QPInfo)
    # is a class of its own compared against the part's fields; causal W8: OverlapResult is overlap_diagnostics'.
    # Only a SERVED estimator / function stands for a class (an unserved one stands for nothing).
    def class_name(rc):
        return rc.get("name") if isinstance(rc, dict) else None

    def field_names(fields):
        return set(fields) if isinstance(fields, (list, dict)) else set()
    results_of = {class_name(by_manifest[e["name"]].get("result_class")): e["name"] for e in offered
                  if class_name(by_manifest[e["name"]].get("result_class"))}
    fn_result_of = {}
    for path, f in fn_manifest.items():
        rc = f.get("result_class")
        if path not in fn_paths or not class_name(rc):
            continue
        have = field_names(rc.get("fields")) | {p.get("attribute") for p in rc.get("parts") or () if p.get("attribute")}
        if not rc.get("fields"):
            have |= {o["name"] for o in f["outputs"] if not o.get("hidden")}
        fn_result_of.setdefault(rc["name"], {"path": path, "have": set()})["have"] |= have
        for part in rc.get("parts") or ():
            if part.get("class"):
                fn_result_of.setdefault(part["class"], {"path": path, "have": set()})["have"] |= field_names(
                    part.get("fields"))
    # lane wire-gen (C56, G2 "constructs" / "constructor"): a named constructor ("BpeTokenizer.from_ranks_file") is the
    # class's classmethod of that name, served when the constructor's own entry is offered
    # (parity-nn W-NN1, lane parity: python_template.python_offered never puts a "constructs" entry in `offered`; it
    # attaches each offered one to its class as `named_ctors` (rendered a classmethod by named_ctor_lines), so the old
    # reading of `offered` found none)
    constructors_of = {}
    for e in offered:
        for c in e.get("named_ctors") or ():
            constructors_of.setdefault(e["name"], set()).add(c["ctor_name"])
    # (parity-nn W-NN14, lane parity: a "<Class>.<name>" function is that class's static method, python_template
    # functions_py CLASS_METHODS, attached by python_capi/mojolearn_capi/__init__.py: BatchSource.seal)
    for f in functions:
        if f.get("class_method_of"):
            constructors_of.setdefault(f["class_method_of"], set()).add(f["class_method"])
    # lane wire-gen (lack-b W7f): the module-level forms of offered methods ("python_function": hdbscan's
    # approximate_predict) the template lays out in the estimator's modules, unless it refuses one (its LEFT line)
    module_defs = {}
    for e in offered:
        for m in e["offered_methods"]:
            if not m.get("python_function"):
                continue
            try:
                python_template.module_function_lines(e, m)
            except python_template.Refused:
                continue
            for module in e.get("modules") or ():
                module_defs.setdefault(module, set()).add(m["python_function"])
    # lane wire-gen (lack-b W7d): a class row whose definition is a module-level DEF (make_scorer) is compared as a
    # function against the offered estimator whose manifest "python_def" it is
    def_estimator = {e["py_def"]: by_manifest[e["name"]] for e in offered if e.get("py_def")}
    # lane parity: the module-level makers of another class the template lays out as defs (python_template
    # python_offered `maker_defs`: UNet and LanguageModel make a Sequential), served when their class is offered
    maker_entries = {c["name"]: by_manifest[c["name"]] for e in offered for c in e.get("maker_defs", ())}
    compose_of = {}
    for e in offered:
        for a in e["offered_attributes"]:
            comp = a.get("compose")
            if comp and comp.get("class"):
                compose_of.setdefault(comp["class"], set()).update(
                    # (the plan layer hands a compose's fields and params as (name, source) pairs)
                    {k for k, _ in (comp.get("fields") or ())} | {k for k, _ in (comp.get("params") or ())})
    # a nested public module of the generated layout (mixedmodels.families: the manifest's dotted "modules"), and the
    # names the generated runtime itself defines over the C library (python_template.RUNTIME_NAMES: __version__ from
    # mojolearn_core_version, NotFittedError from the core's refusal class word, Array over the core's buffers)
    nested = {m: names for m, names in layout.items() if "." in m}
    runtime_names = set(python_template.RUNTIME_NAMES)
    exception_modules = runtime_exception_modules()
    runtime_methods_all = RUNTIME_METHODS | ({"check"} & runtime_estimator_methods())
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
        elif est in maker_entries:
            # lane parity: python_template lays the maker out as a def returning its class (UNet -> Sequential)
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
        elif name.rsplit(".", 1)[-1] in defs:
            served = "yes"  # a maker function (make_scorer): the generated def returns its class's estimator
        elif kind in CLASS_KINDS and est in results_of:
            served = "yes (the fitted %s: spec Q13)" % results_of[est]
        elif kind in CLASS_KINDS and est in fn_result_of:
            served = "yes (the result of %s: spec Q13)" % fn_result_of[est]["path"]  # its fields compared below
        elif kind in CLASS_KINDS and est in compose_of:
            served = "yes (a composed attribute's object)"
        elif kind in CLASS_KINDS and name in nested:
            served = "yes (module %s)" % name
        elif kind in ("AO", "CONST") and (name in runtime_names or name.rsplit(".", 1)[-1] in runtime_names):
            served = "yes (the generated runtime's, over the C library)"
        elif kind == "MOD":
            served = "yes (module)" if name in modules else "namespace: each adapter lays out its own; nothing in it " \
                                                            "is served yet"
            if name in modules:
                # lane AUDIT-A3-PYTHON: a module counts as whole only when every name the old module holds is laid out
                # in the generated one (never "yes" with nothing lacking because ONE of its names is served)
                held = set(layout.get(name, ())) & set(by_offered)
                # (lane parity: a top-level function's "also_modules", python_template functions_py lays it there too)
                laid = {f["name"] for f in functions if f["module"] == name
                        or name in (f.get("also_modules") or ())} | {
                    c["name"] for c in constants if c["module"] == name} | held | {
                    d for d, cls in defs.items() if cls in held} | module_defs.get(name, set())
                # lane parity (not leniency: python_template lays exactly these out): the result classes of the
                # module's functions (functions_py FUNCTIONS: `_record_class` per result_class_names: optimize's
                # OptimizeResult, resample's BootstrapResult), and beside each held estimator its result class
                # (GEEResults = MixedGLM), its composed attributes' classes (seqmc.ConvergenceMonitor) and its makers
                # (estimators_py MODULES via functions_of)
                laid |= {cls for cls, where in exception_modules.items() if name in where}
                # (lane parity: a nested public module the generated package makes, python_capi/mojolearn_capi/
                # __init__.py setattr on its parent: mixedmodels.families / mixedmodels.cov_struct, from the
                # manifest's dotted "modules" with an offered estimator or a function's dotted module)
                nested_here = [m for m, ns in layout.items() if m.startswith(name + ".") and set(ns) & set(by_offered)]
                nested_here += [f["module"] for f in functions if f["module"].startswith(name + ".")]
                laid |= {m[len(name) + 1:].split(".")[0] for m in nested_here}
                fnames_here = {f["name"] for f in functions if f["module"] == name}
                for f in functions:
                    if f["module"] == name:
                        laid |= {c for c in python_template.result_class_names(f)
                                 if c not in fnames_here and c.isidentifier()}
                for held_name in held:
                    e_held = by_offered[held_name]
                    rc = class_name(by_manifest[held_name].get("result_class"))
                    if rc and (rc == held_name or rc not in by_offered):
                        laid.add(rc)  # (the template leaves a result class whose name another estimator takes)
                    laid |= {(a.get("compose") or {}).get("class") for a in e_held["offered_attributes"]
                             if (a.get("compose") or {}).get("class")}
                    laid |= {c["ctor_name"] for c in e_held.get("maker_defs", ())}
                missing = sorted(set(old_layout().get(name, ())) - laid)
                if missing:
                    lacks.append("names not laid out in it: %s" % ", ".join(missing))
        elif kind == "AO":
            served = "adapter-only: a Python idiom kept in the Python adapter (spec 1.2 AO)"
        else:
            lane = lane_of(name, group, lanes)
            served = "not in C yet: %s" % ("spec lane %s" % lane if lane else "spec 1.6 group %s, no lane names it"
                                           % group)
        # what the old surface has that the manifest lacks
        node = source.node_at(path, line, name) if path else None
        if node is None and kind in CLASS_KINDS + ("FN", "?", "AO"):
            # (lane parity: an AO row served by a manifest function, set_numeric_mode = _backend.set_default_mode, is
            # located and compared like a FN; it was "old definition not located")
            # a row with no definition line (a name of the static __all__ only), or whose line is not a class or def:
            # found through the package's own imports (bindings/mojolearn/__init__.py), never left uncompared
            located = None
            if "." in name:
                # lane parity: a dotted name's own public module first (parallel_classical.fit_arima is
                # parallel_classical.py:154; the spec row inherits the file of the row before it, parallel_ensemble.py,
                # so 21 parallel_classical rows were "definition not read")
                module, bare = name.rsplit(".", 1)
                for candidate in (module.replace(".", "/") + ".py", module.replace(".", "/") + "/__init__.py"):
                    if (PKG / candidate).is_file():
                        located = source.resolve(candidate, bare)
                        if located is not None:
                            break
            if located is None:
                located = source.resolve("__init__.py", name.rsplit(".", 1)[-1])
            if located is None:
                # lane wire-gen (lack-b W7e): a name the package imports lazily (`_LAZY_NAMES`, '.<module>')
                located = source.lazy(name.rsplit(".", 1)[-1])
            if located is None and kind in CLASS_KINDS:
                # lane parity29: a deprecated alias a module's `_DEPRECATED_ALIASES` table serves (GPT2Tokenizer)
                located = source.deprecated_alias(name.rsplit(".", 1)[-1])
            if located is not None:
                path, node = located
        is_class = isinstance(node, ast.ClassDef) and kind in CLASS_KINDS + ("?",)
        # (lane parity: an AO row served by a manifest function, set_numeric_mode, is compared as that function: its
        # arguments against the manifest's signature)
        is_function = isinstance(node, ast.FunctionDef) and kind in ("FN", "?", "AO")
        if is_class:
            params, methods, attrs, unread, method_args, defaults = class_surface(source, path, node)
            # lane misc-b: a result class is compared against what stands for it (results_of: the estimator; see above)
            stand_in = results_of.get(est) if est not in by_offered and est not in by_manifest else None
            if stand_in is not None:
                params, defaults = [], {}  # made by the estimator's fit, never by the caller
                # (parity-classic W7, lane parity: the schema's result_class "absent", names the old class's docstring
                # lists as absent (MixedGLMResults: "scale, method and reml are absent"), are no attributes of it)
                rc_absent = (by_manifest[stand_in].get("result_class") or {}).get("absent") or ()
                attrs = set(attrs) - set(rc_absent)
            e = by_offered.get(est) or by_manifest.get(est) or (by_offered.get(stand_in) if stand_in else None)
            if e is None and kind in CLASS_KINDS and (est in fn_result_of or est in compose_of or name in nested):
                # a function's result object, a composed attribute's object, a nested module: their old attributes (and
                # a namespace's members, which class_surface reads as its methods) against what the manifest gives
                if est in fn_result_of:
                    # (lane parity29: a function's result object is a `_Record` of the runtime: its methods too)
                    have = fn_result_of[est]["have"] | runtime_class_methods("_Record")
                elif est in compose_of:
                    have = compose_of[est]
                else:
                    have = set(nested[name]) & set(by_offered)
                a_lack = sorted(a for a in attrs if a not in have and a not in RUNTIME_ATTRIBUTES)
                m_lack = sorted(m for m in methods if m not in have)
                if m_lack:
                    lacks.append("methods: %s" % ", ".join(m_lack))
                if a_lack:
                    lacks.append("attributes: %s" % ", ".join(a_lack))
            elif e is not None:
                offered_e = by_offered.get(est) or (by_offered.get(stand_in) if stand_in else None)
                new_params = {p["name"] for p in e["params"]}
                # lane wire-gen (lack-b W7b): the constructor's data argument ("construct_input": WaveletPacket's data,
                # BatchFeed's batches) is a parameter of the generated constructor too
                if e.get("construct_input"):
                    new_params.add(e["construct_input"])
                # lane W2-GEN: each offered method by its PUBLIC name (python_name: MCMC's run; a protocol's dunder);
                # RESULT and NAMES methods are offered (ABI 11) and so counted; a class whose constructor fits
                # (construct_input) offers no fit
                new_methods = {python_template.def_name(m) for m in (offered_e["offered_methods"] if offered_e else [])
                               if not (m["name"] == "fit" and e.get("construct_input"))}
                new_attrs = {a["name"] for a in (offered_e["offered_attributes"] if offered_e else [])}
                # (lane parity29, not leniency: python_template python_offered skips an attribute the manifest marks
                # "param" whose name is a constructor parameter, because the generated object holds every parameter
                # as an instance attribute already (its get_params value, set by the constructor and set_params):
                # HostForest's estimator / device / inference_engine, which from_file passes to the constructor)
                if offered_e:
                    new_attrs |= {a["name"] for a in e.get("attributes") or () if a.get("param")
                                  and a["name"] in new_params}
                # lane lack-a (WIRING W5): an attribute the manifest marks "python_method" (CNNClassifier.weights) is a
                # zero-argument method in Python, served by the attribute read
                new_methods |= {a["name"] for a in (offered_e["offered_attributes"] if offered_e else [])
                                if a.get("python_method")}
                # lane wire-gen (C56): the class's named constructors whose own entries are offered (classmethods)
                if offered_e:
                    new_methods |= constructors_of.get(e["name"], set())
                    # lane wire-gen2 (nn-graph W5; not leniency: the generated class defines these names): a property
                    # whose assignment is an offered method (GCNConv.cached) and the attributes an offered method's
                    # assignment sets (MoEBlock.router)
                    for m in offered_e["offered_methods"]:
                        if m.get("python_property_setter"):
                            new_attrs.add(m["python_property_setter"])
                        new_attrs |= set(m.get("python_attribute_setters") or ())
                        # lane adapt2 (not leniency: python_template.class_lines defines each of these names): the
                        # properties built from a hidden method's JSON document (ImportedProgram.inputs / outputs,
                        # "python_attributes_from") and a method's tuple property (CausalLM.blocks,
                        # "python_tuple_property": the def itself is then the private `_<name>_at`)
                        new_attrs |= set(m.get("python_attributes_from") or ())
                        # genfix3 (not leniency: counted only once python_template renders it, its flag
                        # RENDERS_PYTHON_PROPERTY; parity-WIRING "genfix3"): a zero-argument method Python reads as a
                        # property of its name ("python_property": Sequential.layers)
                        if m.get("python_property") and getattr(python_template, "RENDERS_PYTHON_PROPERTY", False):
                            new_attrs.add(python_template.def_name(m))
                        if isinstance(m.get("python_tuple_property"), dict) and m["python_tuple_property"].get("count"):
                            new_attrs.add(python_template.def_name(m))
                            new_methods.discard(python_template.def_name(m))
                            new_methods.add("_%s_at" % python_template.def_name(m))
                # a member the manifest has and the adapter does not offer carries the offer rule's reason
                why_of = {m: w for m, w in reasons.get(stand_in or est, []) if m is not None}

                def named(m):
                    return "%s (%s)" % (m, why_of[m]) if m in why_of else m

                if e.get("made_by"):
                    # parity-nn W-NN11 (lane parity): a class only its makers make (ops.Program by Session.capture /
                    # load_program / load_training): its Python __init__ took the door's internal record, no caller's
                    # constructor; the same rule as a result class (stated in the generated file's limits)
                    params, defaults = [], {}
                p_lack = [p for p in params if p not in new_params]
                runtime_methods = (runtime_methods_all if e.get("model_file")
                                   else runtime_methods_all - MODEL_FILE_METHODS)
                if not offered_e:
                    runtime_methods = set()  # an estimator not offered has none of the runtime's methods either
                # parity-nn W-NN7 (lane parity): a method the schema states, in one sentence, to be an idiom of the old
                # Python image and no operation ("python_idiom") is no lack; the sentence goes to the served column
                idioms = {offer_public(mm): mm["python_idiom"] for mm in e["methods"] if mm.get("python_idiom")}
                if idioms and offered_e:
                    served = "%s (idioms: %s)" % (served, "; ".join("%s: %s" % kv for kv in sorted(idioms.items())))
                m_lack = [named(m) if m not in MODEL_FILE_METHODS or e.get("model_file") else
                          "%s (the manifest does not name this estimator's model file: the core may refuse it)" % m
                          for m in sorted(methods) if m not in new_methods and m not in runtime_methods
                          and not (offered_e and m in idioms)]
                a_lack = [named(a) for a in sorted(attrs)
                          if a not in new_attrs and (a not in RUNTIME_ATTRIBUTES or not offered_e)]
                if p_lack:
                    lacks.append("parameters: %s" % ", ".join(p_lack))
                # a parameter both have: a different default, or keyword-only here where the old class takes it by
                # position (a caller of the old class would break)
                by_param = {p["name"]: p for p in e["params"]}
                d_lack, k_lack = [], []
                for p, (old_default, positional) in defaults.items():
                    q = by_param.get(p)
                    if q is None:
                        continue
                    if old_default is not _NO_LITERAL and not q.get("required") and not same_default(old_default, q):
                        d_lack.append("%s (old %r, here %s)" % (p, old_default, python_template.default_literal(q)))
                    if positional and q.get("keyword_only"):
                        k_lack.append(p)
                if d_lack:
                    lacks.append("defaults differ: %s" % ", ".join(d_lack))
                if k_lack:
                    lacks.append("keyword-only here, positional in the old class: %s" % ", ".join(k_lack))
                if m_lack:
                    lacks.append("methods: %s" % ", ".join(m_lack))
                # an offered method whose old form takes an argument the manifest's method does not (KMeans.score's
                # sample_weight): the method is there, that capability is not
                arg_lack, kw_lack = [], []
                for m in (offered_e["offered_methods"] if offered_e else []):
                    public = python_template.def_name(m)
                    old_args = method_args.get(public)
                    if old_args is None:
                        continue
                    # what the generated method's signature takes (python_template.method_lines: the positional
                    # order with python_positional, the keywords, the array-valued inputs)
                    # lane AUDIT-W2-GEN: an input with Python names ("input_names": NonlinearMixedEffects.fit's X is
                    # ID, TIME) takes those names by position
                    # (lane parity29, not leniency: python_template.method_lines drops a ragged method's lengths
                    # input, "ragged" {"X": "y"}, from its order: it is laid out from X's items, never Python's
                    # argument (lm1 G4). Counting it put BpeTokenizer.encode_batch(documents, y, allow_endoftext) here
                    # where the generated def is encode_batch(documents, allow_endoftext=False))
                    # (parity-fix: the plan's "ragged" is a flag; its {input: form} is "ragged_items", [] unless the
                    # manifest states a dict, as the raw `m.get("ragged") or {}` was; the plan always carries
                    # "positional" ([] when absent), so the raw `"positional" in m` is `stated_positional is not None`)
                    ragged_lengths = set(dict(m["ragged_items"]).values())
                    stated = m["stated_positional"] is not None
                    new_positional = [pn for n in python_template.positional_order(m) if n not in ragged_lengths
                                      for pn in python_template.input_python_names(m, n)] if stated else []
                    # lane parity (not leniency: python_template.method_lines writes exactly this order): a
                    # "python_ragged" argument (MultiLabelBinarizer.fit(y)) takes the place of the counts and values
                    # inputs it is laid out as
                    ragged_of = {spec[k]: arg for arg, spec in python_template.python_ragged(m).items()
                                 for k in ("counts", "values")}
                    if ragged_of:
                        regrouped = []
                        for n in new_positional:
                            n = ragged_of.get(n, n)
                            if n not in regrouped:
                                regrouped.append(n)
                        new_positional = regrouped
                    new_args = set(new_positional) | {p["name"] for p in m.get("params", ())} | set(
                        python_template.keyword_inputs(m))
                    # lane lack-a (WIRING W2): a method's Python flags (GaussianProcessRegressor.predict's return_std /
                    # return_cov over predict_std / predict_cov, the manifest's "python_flags") are its arguments too
                    new_args |= {fl["name"] for fl in (m.get("python_flags") or {}).get("flags", ())}
                    # lane parity (not leniency: python_template.method_lines appends exactly these, positional-or-
                    # keyword `name=False`, right after the positional order and before any `*`): the flags that are
                    # not already a keyword of the method take the next positions (GaussianProcessRegressor.predict(X,
                    # return_std=False, return_cov=False), BayesianRidge.predict(X, return_std=False))
                    if stated and python_template.method_form(m) not in ("admit", "arrays", "fit_arrays"):
                        keyword_names = {p["name"] for p in m.get("params", ())}
                        # (parity-fix: plan.method_plan's "flags" is offer.flag_methods(m) as it was)
                        new_positional += [fl for fl, _method, _returns in m["flags"] if fl not in keyword_names]
                    # lane wire-gen (lack-a W1): the manifest's "unused" names (arguments Python takes and never reads:
                    # Croston's fit X) are rendered `name=None` by the Python template and accepted as Python accepts
                    # them; the C form leaves them out because nothing reads them (no capability lost)
                    # (lane parity: through offer.unused_names, which also lists an input's Python alias,
                    # "python_input_alias": the template renders it `Y=None` in its positional place, as an unused name)
                    # (parity-fix: plan.method_plan's "unused_names" is offer.unused_names(m) of the manifest entry)
                    new_args |= set(m["unused_names"])
                    # lane adapt2 (sparse W.5; not leniency: python_template.method_lines renders them keyword-only,
                    # None not given): a fit's declared keyword arrays (UMAP.fit's graph, Agglomerative's connectivity)
                    new_args |= set(python_template.fit_keyword_arrays(m))
                    # (parity-classic W5; not leniency: python_template.method_lines renders a data input the
                    # positional order leaves out as a keyword-only argument, `late_inputs`: DRLearner.fit(Y, T, *, X))
                    order_now = set(python_template.positional_order(m))
                    new_args |= {pn for i in m["inputs"] if i["name"] in ("X", "y", "sample_weight")
                                 and i["name"] not in order_now for pn in python_template.input_python_names(m, i["name"])}
                    if python_template.method_form(m) in ("admit", "arrays", "fit_arrays"):
                        # lane parity (not leniency: python_template.block_method_lines writes exactly this def): a
                        # method with an array block or a typed core admission takes python_template.block_signature's
                        # arguments: its declared arrays first (required ones positional), an admission's params that
                        # are not keyword-only by position, a variadic list as `*name`, then the keyword-only ones.
                        # The rule above read only `positional` / params / inputs, so every such method lacked its
                        # arrays (Mamba1Block.forward(x), load_state_dict(state_dict)) and its positional values
                        # (forward(state), allocate_state(batch_size)) although the generated def takes them
                        try:
                            signature = python_template.block_signature(offered_e, m)[0]
                            # (lane parity29, not leniency: block_method_lines rewrites a W-NN16 state-dict method's
                            # signature to Python's one positional T: python_template.state_dict_in_args)
                            if python_template.state_dict_in(m):
                                signature = python_template.state_dict_in_args(m, signature)
                        except python_template.Refused:
                            signature = None
                        if signature is not None:
                            new_positional, keyword_part = [], False
                            for arg in signature[1:]:
                                if arg == "*":
                                    keyword_part = True
                                    continue
                                if arg.startswith("*"):
                                    # a variadic list: taken by name only as its items, never as one positional list
                                    new_args.add(arg[1:])
                                    keyword_part = True
                                    continue
                                arg_name = arg.split("=", 1)[0]
                                new_args.add(arg_name)
                                if not keyword_part:
                                    new_positional.append(arg_name)
                    missing = [x for x in old_args if x not in new_args]
                    if missing:
                        arg_lack.append("%s(%s)" % (public, ", ".join(missing)))
                    # lane AUDIT-A3-PYTHON: an argument the old method takes BY POSITION that is keyword-only here
                    # (split(X, y, groups), transform(X, copy)): a caller passing it by position breaks
                    old_positional = list(getattr(old_args, "positional", ()))
                    moved = [x for i, x in enumerate(old_positional) if x in new_args and (
                        x not in new_positional or new_positional.index(x) != i)]
                    if moved:
                        kw_lack.append("%s(%s)" % (public, ", ".join(moved)))
                if arg_lack:
                    lacks.append("method arguments: %s" % "; ".join(arg_lack))
                if kw_lack:
                    lacks.append("method arguments keyword-only or moved here, positional in the old method: %s"
                                 % "; ".join(kw_lack))
                if a_lack:
                    lacks.append("attributes: %s" % ", ".join(a_lack))
            elif served.startswith("not in C") or served.startswith("adapter"):
                if params or methods or attrs:
                    lacks.append("the whole class: %d parameters, methods %s, attributes %s" % (
                        len(params), ", ".join(sorted(methods)) or "none", ", ".join(sorted(attrs)) or "none"))
            if unread and e is None and kind in CLASS_KINDS and est in fn_result_of:
                # (lane parity29, not leniency: a function's result object is made from the runtime's `_Record`, whose
                # bases it has: OptimizeResult's dict)
                unread = set(unread) - runtime_class_bases("_Record")
            if unread:
                lacks.append("bases not read (outside the package): %s" % ", ".join(sorted(unread)))
        elif is_function:
            f = fn_manifest.get(name)
            if f is not None:
                new = {s["name"] for s in f["signature"]}
                # (lane wire-gen2, not leniency: a Python argument the manifest takes as the items of two or more C
                # arrays, "python_pair" (lack-b2 W7) / an array's "python_tuple" (p1b2 W-TUPLE), is offered: the
                # generated def takes it by that name and hands each item to its array)
                new |= set(f.get("python_pair") or {})
                new |= {a["python_tuple"]["param"] for a in list(f.get("arrays") or []) + list(f.get("params") or [])
                        if isinstance(a.get("python_tuple"), dict)}  # (parity-classic W8: a param's too)
                missing = [p for p in function_params(node) if p not in new and p not in ("self",)]
                if missing:
                    lacks.append("arguments: %s" % ", ".join(missing))
                # lane AUDIT-A3-PYTHON: a U8 output the manifest gives no decoding for ("text": "json") comes back as
                # an array of byte values, not the str / dict the old function returns: never "yes" with nothing
                undecoded = [o["name"] for o in f["outputs"] if o.get("dtype") == "U8" and o.get("kind") == "data"
                             and not o.get("text")]
                if undecoded:
                    lacks.append("return form: %s comes back as byte values (the manifest's output has no \"text\" "
                                 "decoding)" % ", ".join(undecoded))
        elif isinstance(node, ast.FunctionDef) and kind in CLASS_KINDS and (
                node.name in def_estimator or node.name in maker_entries or (
                    node.name == est and est in by_offered)):
            # lane wire-gen (lack-b W7d): a class row whose definition is the module-level def that makes an offered
            # estimator (make_scorer): its arguments against that estimator's parameters. lane parity: also when the
            # manifest names the estimator itself by the def's name (the estimator `make_scorer`, whose python_def is
            # refused as its own name, so the generated package's `make_scorer` IS the class taking those parameters),
            # and a module-level maker entry of another class (UNet / LanguageModel make a Sequential: python_template
            # `maker_defs`, a def of that name taking the entry's parameters)
            maker = def_estimator.get(node.name) or maker_entries.get(node.name) or by_manifest[est]
            new = {p["name"] for p in maker["params"]}
            if maker.get("construct_input"):
                new.add(maker["construct_input"])
            missing = [p for p in function_params(node) if p not in new]
            if missing:
                lacks.append("arguments: %s" % ", ".join(missing))
        elif kind in CLASS_KINDS + ("FN", "?") and node is not None:
            lacks.append("definition not compared (%s:%s is a %s, not the %s this row names)" % (
                path, line, type(node).__name__, "class" if kind in CLASS_KINDS else "function"))
        elif kind in CLASS_KINDS + ("FN",) and path:
            lacks.append("definition not read (%s:%s is not a class or def of this name)" % (path, line))
        if served.startswith("yes") and node is None and kind not in ("CONST", "MOD") and not lacks:
            # NEVER OPTIMISTIC: a served name whose old definition was not read has not been compared
            lacks.append("old definition not located in bindings/mojolearn: its surface was not compared")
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
           "Compared per class: parameters, their defaults and positional / keyword-only form, methods, each offered "
           "method's arguments, and attributes (the docstring's \"Attributes\" section, properties, and every "
           "`self.<name>_` a method of the class or its package bases sets). A served name whose old definition is not "
           "located is never shown with an empty last column.", "",
           "Limits: an attribute set only by native code or by a helper outside the class (not a `self.<name>_` "
           "assignment in its methods) and not listed in its docstring is not seen; a base class defined outside bindings/mojolearn is not read (named in the row); a name whose "
           "definition line is not a class or def statement gets its served status only. A result class (spec Q13: an "
           "estimator's fitted state, a function's RESULT, a composed attribute's object) is made by its fit or its "
           "function, never by the caller: its constructor is not compared; nor is the constructor of a class the "
           "manifest says its makers alone make (\"made_by\": ops.Program). A method the schema states, in one "
           "sentence, to be an idiom of the old Python image and no operation (\"python_idiom\") is shown in the "
           "served column, not as a lack.", "",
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
    init_text = INIT.read_text()
    # lane AUDIT-A3-PYTHON: the whole public __all__, its static list AND what it extends with (the doors' names,
    # `__all__.extend(name for name, where in _LAZY_NAMES.items() if where.startswith("._expansion_"))`): 65 public
    # functions of spec groups with no kind column (chi2, the medimg / neuralops / scorecard names) had no row
    for name in static_all(init_text) + lazy_expansion_names(init_text):
        if name not in known:
            rows.append((name, "?", "not in the spec's inventory", None, None))
            known.add(name)
    # a "?" row naming a public module of the old package (parallel_classical, metrics, ...) is a module row: served
    # when the generated package lays out a module of that name, never "not in C" for ever
    # (lane parity: and one the package serves from a file of another name, `"signal": "._signal_api"`)
    try:
        lazy = _literal_or_none(next(n.value for n in ast.parse(init_text).body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_LAZY_NAMES" for t in n.targets)))
    except StopIteration:
        lazy = None
    aliased = lazy_module_aliases(lazy if isinstance(lazy, dict) else {})
    rows = [(n, "MOD" if k == "?" and ((PKG / (n + ".py")).is_file() or (PKG / n / "__init__.py").is_file()
                                       or n in aliased) else k,
             g, p, l) for n, k, g, p, l in rows]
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
