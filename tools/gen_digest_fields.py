#!/usr/bin/env python3
"""Write docs/api/DIGEST_FIELDS.md: what `model.digest_` (and `training_digest_`) hashes, per public class.

Read from SOURCE with `ast` (no built package, nothing imported, nothing run),
from the same declarations the compiled walk reads
(bindings/fitted_digest_door.mojo):

- `bindings/mojolearn/_digest_fields.py`: REFUSED_BY_NAME (no digest yet, with
  the reason), EXTRA_BY_NAME (private fitted fields added), PARAMS_BY_NAME
  (constructor parameters added), NOT_STATE (public names no digest hashes),
  TRAINING and TRAINING_EXTRA_BY_NAME (the training record, hashed by
  `training_digest_` only), SCHEMA_NOT_ANSWERS (what `answer_steps` leaves
  out of a save schema);
- the save schemas the classes register
  (`_native_archive_bridge.register(Class, formats, schema)`): the members
  `save` writes, less the members `answer_steps` leaves out;
- the rule for every other class: its public fitted attributes.

A class's row is found the way the walk finds it: the class or its nearest
ancestor (ancestry resolved from the `class` statements and their imports).

Parallel plan: one source file is one independent unit; the files are parsed
across the machine's cores (`os.cpu_count()` workers, a few megabytes each).
The table build over the parsed classes is a few hundred dictionary reads.

    python tools/gen_digest_fields.py            # writes docs/api/DIGEST_FIELDS.md
    python tools/gen_digest_fields.py --check    # exit 1 when the file is stale
"""
import argparse
import ast
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "bindings" / "mojolearn"

#: step kind -> the positions of the member names it writes
MEMBER_AT = {
    "format": (1,), "estimator": (1,), "mode": (1,), "str": (1,), "lower": (1,), "init_name": (1,),
    "array": (1,), "flat": (1,), "head": (1,), "reshape": (1,), "i8": (1,), "i4": (1,), "f8": (1,), "f4": (1,),
    "classes": (1,), "utf8": (1,), "class_table": (1,), "stack": (1,), "rows": (1,), "device_array": (1,),
    "concat": (1,), "kernel": (4, 5, 6, 7),
}
#: step kinds that only check or derive, and write no member
NO_MEMBER = {"need", "need_set", "need_true", "need_str", "refuse_set", "refuse_in", "need_eq", "need_in",
             "choice", "check_array", "need_either"}
#: step kinds whose last item is a nested step list (written under a condition)
NESTED = {"when", "when_set", "unless", "when_in", "when_none"}
#: the estimator base every class with the shared `digest_` property descends from
BASE = "CheckMixin"


class Unknown:
    """A schema item that is not a literal in the source (a format constant, a table)."""

    def __repr__(self):
        return "?"


def literal(node, constants):
    """`node` as a Python value where the source spells one; `Unknown()` elsewhere.
    Tuples and lists keep their shape; `*_native_archive_bridge.head(fmt)` and
    `_native_archive_bridge.fitted(field)` become the steps they return."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        items = []
        for element in node.elts:
            if isinstance(element, ast.Starred):
                inner = literal(element.value, constants)
                items.extend(inner if isinstance(inner, tuple) else (Unknown(),))
            else:
                items.append(literal(element, constants))
        return tuple(items)
    if isinstance(node, ast.Name) and node.id in constants:
        value = constants[node.id]
        if isinstance(value, tuple):
            # A name imported from a sibling module: (module, name there).
            return literal(ast.Name(id=value[1]), module_constants(value[0]))
        return literal(value, constants)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        owner = node.func.value
        if isinstance(owner, ast.Name) and owner.id == "_native_archive_bridge":
            if node.func.attr == "head":
                return (("format", "format"), ("estimator", "estimator"), ("mode", "numeric_mode"))
            if node.func.attr == "fitted" and node.args:
                return ("need", literal(node.args[0], constants))
    return Unknown()


def module_constants(module):
    """The module-level assignments (name -> value node) and sibling imports
    (name -> (module, name there)) of one source file of the package."""
    path = PACKAGE / (module + ".py")
    constants = {}
    if not path.is_file():
        return constants
    for node in ast.parse(path.read_text(), filename=str(path)).body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for name in node.names:
                constants[name.asname or name.name] = (node.module, name.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = node.value
    return constants


def parse(path_text):
    """One source file: its classes (name, bases, has a `digest_` of its own, has `fit`)
    and the save schemas it registers. Returns plain data (it crosses a process)."""
    path = Path(path_text)
    tree = ast.parse(path.read_text(), filename=path_text)
    alias = {}
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for name in node.names:
                if name.asname:
                    alias[name.asname] = name.name
                if node.level == 1 and node.module:
                    constants[name.asname or name.name] = (node.module, name.name)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            constants[node.targets[0].id] = node.value
    classes = []
    schemas = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = []
            for base in node.bases:
                name = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else "")
                bases.append(alias.get(name, name))
            methods = {item.name for item in node.body if isinstance(item, ast.FunctionDef)}
            classes.append((node.name, tuple(bases), "digest_" in methods, "fit" in methods))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "register"
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "_native_archive_bridge"
              and len(node.args) >= 3 and isinstance(node.args[0], ast.Name)):
            steps = literal(node.args[2], constants)
            if isinstance(steps, tuple):
                schemas.append((node.args[0].id, schema_members(answer_steps(steps, schema_not_answers())), False))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "schema"
              and isinstance(node.func.value, ast.Name) and node.func.value.id == "_digest_fields"
              and len(node.args) >= 2 and isinstance(node.args[0], ast.Name)):
            # a digest schema: run in place of the class's save schema
            steps = literal(node.args[1], constants)
            if isinstance(steps, tuple):
                schemas.append((node.args[0].id, schema_members(steps), True))
    return path.name, classes, schemas


#: The answer filter of bindings/mojolearn/_digest_fields.py `answer_steps`, on literal steps.
MEMBER_STEPS = ("str", "lower", "array", "flat", "utf8", "init_name", "classes", "head", "reshape", "device_array")
PACKED_STEPS = ("i8", "i4", "f8", "f4")
NESTED_AT = {"when": 3, "unless": 3, "when_in": 3, "when_set": 2, "when_none": 2}


def answer_steps(steps, drop):
    """`steps` without the members and packed entries read from a field in `drop` (`_digest_fields.answer_steps`)."""
    kept = []
    for step in steps:
        kind = step[0] if isinstance(step, tuple) and step and isinstance(step[0], str) else None
        if kind in MEMBER_STEPS and len(step) > 2 and isinstance(step[2], str) and step[2] in drop:
            continue
        if kind in PACKED_STEPS and isinstance(step[2], tuple):
            entries = tuple(e for e in step[2] if not (isinstance(e, tuple) and len(e) > 1
                                                      and isinstance(e[1], str) and e[1] in drop))
            if not entries:
                continue
            step = (step[0], step[1], entries) + tuple(step[3:])
        elif kind in NESTED_AT and len(step) > NESTED_AT[kind] and isinstance(step[NESTED_AT[kind]], tuple):
            at = NESTED_AT[kind]
            step = step[:at] + (answer_steps(step[at], drop),) + tuple(step[at + 1:])
        kept.append(step)
    return tuple(kept)


def _names(node, assigned):
    """A module-level tuple expression of `_digest_fields.py` (literals, names of other tuples, `+`)."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _names(node.left, assigned) + _names(node.right, assigned)
    if isinstance(node, ast.Name):
        return _names(assigned[node.id], assigned)
    return tuple(ast.literal_eval(node))


def _assigned():
    tree = ast.parse((PACKAGE / "_digest_fields.py").read_text())
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)}


def schema_not_answers():
    """SCHEMA_NOT_ANSWERS of `_digest_fields.py`, as written there."""
    assigned = _assigned()
    return frozenset(_names(assigned["SCHEMA_NOT_ANSWERS"], assigned))


def schema_members(steps, conditional=False):
    """(member name, conditional) for every member a schema writes, in schema order."""
    found = []
    for step in steps:
        if not isinstance(step, tuple) or not step or not isinstance(step[0], str):
            found.append(("(a step built at import)", conditional))
            continue
        kind = step[0]
        if kind in NESTED:
            inner = step[-1] if isinstance(step[-1], tuple) else ()
            found.extend(schema_members(inner, True))
        elif kind in MEMBER_AT:
            found.extend((str(step[i]), conditional) for i in MEMBER_AT[kind]
                         if i < len(step) and isinstance(step[i], str))
        elif kind not in NO_MEMBER:
            found.append((f"(step {kind})", conditional))
    return found


#: The name-keyed tables a family's rows module (`_digest_rows_<family>.py`, entered by
#: `_digest_fields.rows`) may hold beside `_digest_fields.py`'s own rows (lane py-tables-1).
_ROW_TABLES = ("EXTRA_BY_NAME", "PARAMS_BY_NAME", "TRAINING_EXTRA_BY_NAME", "REFUSED_BY_NAME", "OWN_WALK_BY_NAME")


def _merged(name, value):
    """`_digest_fields.py`'s table `name` (its literal `value`) with every family rows module's rows of it."""
    table = ast.literal_eval(value)
    if name not in _ROW_TABLES:
        return table
    for path in sorted(PACKAGE.glob("_digest_rows_*.py")):  # glue: the fixed rows modules, in name order
        env = {}
        for node in ast.parse(path.read_text()).body:
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
                continue
            try:
                env[node.targets[0].id] = _rows_literal(node.value, env)
            except ValueError:
                if node.targets[0].id == name:
                    raise
                continue
            if node.targets[0].id == name:
                table.update(env[name])
    return table


def _rows_literal(node, env):
    """A rows module's literal, also reading the module's own earlier literal constants by name and `+` between
    two tuples (lane post090-consolidate, 2026-12-02: `_digest_rows_mixedmodels.py` builds its rows from `_COEFS` and
    `_RE`, which `ast.literal_eval` refuses). Still nothing imported and nothing run."""
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError("unknown name %r in a digest rows module" % node.id)
        return env[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _rows_literal(node.left, env), _rows_literal(node.right, env)
        if not (isinstance(left, tuple) and isinstance(right, tuple)):
            raise ValueError("only tuple + tuple is read in a digest rows module")
        return left + right
    if isinstance(node, ast.Dict):
        return {_rows_literal(k, env): _rows_literal(v, env) for k, v in zip(node.keys, node.values)}
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items = [_rows_literal(x, env) for x in node.elts]
        return tuple(items) if isinstance(node, ast.Tuple) else (items if isinstance(node, ast.List) else set(items))
    return ast.literal_eval(node)


def tables():
    """EXTRA_BY_NAME, REFUSED_BY_NAME, NOT_STATE and OWN_WALK_BY_NAME of `_digest_fields.py` and the family rows
    modules, as written there."""
    found = {name: _merged(name, value) for name, value in _assigned().items()
             if name in ("EXTRA_BY_NAME", "REFUSED_BY_NAME", "NOT_STATE", "OWN_WALK_BY_NAME")}
    return found["EXTRA_BY_NAME"], found["REFUSED_BY_NAME"], found["NOT_STATE"], found["OWN_WALK_BY_NAME"]


def training_tables():
    """PARAMS_BY_NAME, TRAINING, TRAINING_EXTRA_BY_NAME and the settings part of SCHEMA_NOT_ANSWERS."""
    assigned = _assigned()
    found = {name: _merged(name, assigned[name]) for name in ("PARAMS_BY_NAME", "TRAINING", "TRAINING_EXTRA_BY_NAME")}
    settings = sorted(schema_not_answers() - set(found["TRAINING"]) - set(ast.literal_eval(assigned["NOT_STATE"])))
    return found["PARAMS_BY_NAME"], found["TRAINING"], found["TRAINING_EXTRA_BY_NAME"], settings


def public_names():
    """The public names of the package: `__all__` and the lazy door names of `__init__.py`."""
    tree = ast.parse((PACKAGE / "__init__.py").read_text())
    names = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target = node.targets[0].id
            if target == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                names.extend(e.value for e in node.value.elts if isinstance(e, ast.Constant))
            elif target == "_LAZY_NAMES" and isinstance(node.value, ast.Dict):
                names.extend(k.value for k in node.value.keys if isinstance(k, ast.Constant))
    return sorted({name for name in names if isinstance(name, str) and name[:1].isupper()})


def exported(path):
    """The capitalised names a module lists in `__all__` (`__all__ = [...]` and `__all__ += [...]`)."""
    names = []
    for node in ast.parse(path.read_text()).body:
        value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "__all__":
                value = node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            value = node.value
        if isinstance(value, (ast.List, ast.Tuple)):
            names.extend(e.value for e in value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
    return sorted({name for name in names if name[:1].isupper()})


def submodule_names(top):
    """(shown name, class name) of the classes that are public only under a submodule
    (`mojolearn.model_selection.GridSearchCV`, `mojolearn.models.CausalLM`): the `__all__` of every public
    module file and of the `models` package, without the names the package itself exports."""
    modules = [(p.stem, p) for p in sorted(PACKAGE.glob("*.py")) if not p.name.startswith("_")]
    modules.append(("models", PACKAGE / "models" / "__init__.py"))
    found = {}
    for module, path in modules:
        for name in exported(path):
            if name not in top:
                found.setdefault(name, f"{module}.{name}")     # the first module in name order shows it
    return sorted((shown, name) for name, shown in found.items())


def sources():
    """The package's source files, without its tests."""
    files = [p for p in sorted(PACKAGE.glob("*.py"))] + [p for p in sorted((PACKAGE / "models").glob("*.py"))]
    return [str(p) for p in files]


def rows(jobs):
    extra, refused, _, own = tables()
    params, _, training_extra, _ = training_tables()
    files = sources()
    if jobs == 1:
        parsed = [parse(path) for path in files]
    else:
        with ProcessPoolExecutor(max_workers=min(len(files), jobs)) as pool:
            parsed = list(pool.map(parse, files, chunksize=8))
    classes = {}
    schemas = {}
    digest_schemas = {}
    for _, found, registered in parsed:
        for name, bases, own_digest, has_fit in found:
            classes.setdefault(name, (bases, own_digest, has_fit))
        for name, listed, for_digest in registered:
            if for_digest:
                digest_schemas[name] = listed
            else:
                schemas[name] = listed

    def ancestry(name, seen):
        """The class and its ancestors, nearest first (the order the walk looks tables up in)."""
        if name in seen or name not in classes:
            return
        seen.append(name)
        for base in classes[name][0]:
            ancestry(base, seen)

    out = []
    top = public_names()
    for shown, name in [(name, name) for name in top] + submodule_names(set(top)):
        if name not in classes:
            continue
        line = []
        ancestry(name, line)
        walk = next((own[c] for c in line if c in own), None)
        if walk is not None:
            out.append((shown, "own walk", walk))
            continue
        if not any(classes[c][2] for c in line):
            continue                                    # not an estimator (no `fit` anywhere in its ancestry)
        if BASE not in line and not any(classes[c][1] for c in line):
            out.append((shown, "no `digest_`", "the class is not on the shared estimator base"))
            continue
        reason = next((refused[c] for c in line if c in refused), None)
        if reason is not None:
            out.append((shown, "not yet", reason))
            continue
        name = shown
        source = "digest schema"
        listed = next((digest_schemas[c] for c in line if c in digest_schemas), None)
        if listed is None:
            source = "save schema (answer members)"
            listed = next((schemas[c] for c in line if c in schemas), None)
        if listed is not None:
            text = ", ".join(f"`{m}`" + (" (when present)" if cond else "") for m, cond in listed)
            out.append((name, source, text))
            continue
        added = next((extra[c] for c in line if c in extra), ())
        given = next((params[c] for c in line if c in params), ())
        kept = next((training_extra[c] for c in line if c in training_extra), ())
        text = "every public fitted attribute"
        if added:
            text += "; plus " + ", ".join(f"`{n}`" for n in added)
        if given:
            text += "; parameters " + ", ".join(f"`{n}`" for n in given)
        if kept:
            text += "; `training_digest_` also " + ", ".join(f"`{n}`" for n in kept)
        out.append((name, "public fitted attributes", text))
    return out


def render(table):
    _, _, not_state, _ = tables()
    _, training, _, settings = training_tables()
    lines = [
        "# What `digest_` hashes",
        "",
        "Generated by `tools/gen_digest_fields.py` from the source declarations the compiled digest walk reads",
        "(`bindings/mojolearn/_digest_fields.py` and the registered save schemas). Do not edit.",
        "",
        "Every digest starts with the format word `mojolearn.digest.v1` and the class name. Then each field below, in",
        "name order, as its name, dtype, shape and bytes in C order. A list, tuple or dictionary field is entered item by",
        "item; a member estimator contributes its own digest; a layer object contributes its class name and its learned",
        "arrays. Nothing is kept between reads: the digest is hashed from the model as it is at each read.",
        "",
        "`digest_` means \"this model gives these answers\": exactly the state the answer methods read, never the",
        "training record. `training_digest_` is the separate hash of that record (the public names below and the",
        "private fields a row names), under the class name followed by `#training`.",
        "",
        "- **save schema (answer members)**: the members `save` writes for the class, without the training record and",
        "  the fit-only settings; a fitted model `save` refuses (a format the file does not carry) is hashed by its",
        "  public fitted attributes.",
        "- **digest schema**: the members `save` writes, built without the refusals of `save` (a model the file format",
        "  does not carry still has a digest).",
        "- **public fitted attributes**: every stored attribute whose name ends in `_` and does not start with `_`,",
        "  value not None, plus the private fitted fields listed (a listed name the model does not hold is passed over).",
        "- **own walk**: the class is hashed by its own compiled walk, described in the row.",
        "- A class shown as `module.Class` is public under that submodule only (`mojolearn.module.Class`).",
        "- A CPU twin of a class (a `Host*` class, what `host_model` loads) is hashed as that class: same name, same",
        "  fields, same digest.",
        "- Public names no class hashes (they record how a call ran, not what was fitted): "
        + ", ".join(f"`{n}`" for n in not_state) + ".",
        "- The training record (`training_digest_` only): " + ", ".join(f"`{n}`" for n in training) + ".",
        "- Fit-only settings a save schema's digest leaves out: " + ", ".join(f"`{n}`" for n in settings) + ".",
        "",
        "| Class | Source | Fields |",
        "|---|---|---|",
    ]
    lines.extend(f"| `{name}` | {source} | {text} |" for name, source, text in table)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/api/DIGEST_FIELDS.md")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="parse workers (default: every core; 1 on a shared laptop)")
    args = parser.parse_args()
    text = render(rows(max(1, args.jobs)))
    if args.check:
        current = args.out.read_text() if args.out.is_file() else ""
        if current != text:
            print(f"STALE: {args.out}; run tools/gen_digest_fields.py", file=sys.stderr)
            return 1
        return 0
    args.out.write_text(text)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
