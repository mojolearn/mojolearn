#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebind tools/native_full_reset_constructor_schemas.json to the current source.

The proof pins, by AST digest (docstring and positions excluded), the
NumericModeMixin class hook and its helpers in python/mojolearn/_mode.py, and
each schema class's constructor functions. This tool recomputes the hook and
helper digests from the source and writes them, and records the one write the
installer adds to every class of the door (`device`, last, default None:
python/mojolearn/_native_full_reset_params.py `_install`). It REFUSES to
rebind a class constructor: a changed constructor body changes the audited
write events, which a person reads and re-derives.

    python3 tools/native_full_reset_schema_rebind.py --note "why the helpers changed"
    python3 tools/native_full_reset_schema_rebind.py --check    # exit 1 when the proof is stale
    python3 tools/native_full_reset_schema_rebind.py --rederive IsolationForest
        # one row from a one-function, field-only constructor; prints its _EVENTS tuple

One process, static analysis only; nothing is imported from the package.
"""
import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / "tools" / "native_full_reset_constructor_schemas.json"


def ast_sha(node):
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        node = copy.copy(node)
        node.body = body[1:] or [ast.Pass()]
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def rederive(proof, name):
    """Re-derive one row whose constructor is ONE function whose body is a
    docstring plus `self.<field> = <parameter or literal>` assignments (the
    only shape this tool reads; anything else is refused). The
    NumericModeMixin writes after the body are kept from the old row."""
    row = next(r for r in proof["classes"] if r["declared_class"] == name)
    if len(row["source_functions"]) != 1 or len(row["trace"]) != 1:
        raise SystemExit("REFUSED: " + name + " has a constructor chain; re-derive it by reading it")
    path = row["source_functions"][0]["path"]
    tree = ast.parse((ROOT / path).read_text())
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    arguments = init.args
    if arguments.vararg or arguments.kwarg or arguments.posonlyargs:
        raise SystemExit("REFUSED: " + name + " takes variadic or positional-only arguments")
    parameters = [a.arg for a in arguments.args[1:] + arguments.kwonlyargs]
    where = path + ":" + str(init.lineno)
    writes = []
    for statement in init.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        ok = (isinstance(statement, ast.Assign) and len(statement.targets) == 1
              and isinstance(statement.targets[0], ast.Attribute)
              and isinstance(statement.targets[0].value, ast.Name) and statement.targets[0].value.id == "self")
        if not ok:
            raise SystemExit("REFUSED: " + name + ".__init__ is not field-only: " + ast.unparse(statement))
        value = statement.value
        if isinstance(value, ast.Name) and value.id in parameters:
            source = {"parameter": value.id}
        elif isinstance(value, ast.Constant):
            source = {"literal": value.value}
        else:
            raise SystemExit("REFUSED: " + name + " writes a computed value: " + ast.unparse(statement))
        writes.append({"field": statement.targets[0].attr, "value": source, "source": where})
    for write in row["writes"]:
        if write["source"].startswith("NumericModeMixin"):
            writes.append({"field": write["field"], "value": write["value"], "source": "NumericModeMixin after " + where})
    defaults = dict(zip([a.arg for a in arguments.args][len(arguments.args) - len(arguments.defaults):],
                        [ast.unparse(d) for d in arguments.defaults]))
    defaults.update({a.arg: ast.unparse(d) for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults) if d is not None})
    final = {}
    for write in writes:
        if write["field"] == "numeric_mode" and write["source"].startswith("NumericModeMixin") and write["field"] in final:
            continue
        final[write["field"]] = write["value"]
    signature = copy.copy(init)
    row.update(writes=writes, trace=[where], constructor=where, parameters=parameters,
               signature_source="def __init__(" + ast.unparse(arguments) + ")",
               constructor_ast_sha256=ast_sha(init), field_order=list(dict.fromkeys(w["field"] for w in writes)),
               final_fields=final, signature_defaults={k: defaults[k] for k in parameters if k in defaults},
               source_functions=[{"path": path, "name": "__init__", "line": init.lineno, "ast_sha256": ast_sha(init)}])
    events = tuple((w["field"], "parameter" if "parameter" in w["value"] else "constant",
                    next(iter(w["value"].values())), w["source"].startswith("NumericModeMixin")) for w in writes)
    print("_EVENTS[" + repr(name) + "] = " + repr(events))
    return events


def _chain_value(value, bindings, name, statement):
    """The write source of one argument or assigned value: a bound parameter
    of the running function, or a literal; anything else is refused."""
    if isinstance(value, ast.Name) and value.id in bindings:
        return bindings[value.id]
    if isinstance(value, ast.Constant):
        return {"literal": value.value}
    raise SystemExit("REFUSED: " + name + " passes or writes a computed value: " + ast.unparse(statement))


def _chain_base_init(classes, cls, name):
    """The `__init__` that `super().__init__` reaches from `cls`: the first
    base (in the class statement's order, then its bases) defined in the same
    file that defines `__init__`. A base from another file is refused."""
    pending = [b.id for b in cls.bases if isinstance(b, ast.Name)]
    while pending:  # glue: static walk over the file's class statements
        base = classes.get(pending.pop(0))
        if base is None:
            continue
        init = next((n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
        if init is not None:
            return base, init
        pending[:0] = [b.id for b in base.bases if isinstance(b, ast.Name)]
    raise SystemExit("REFUSED: " + name + ": super().__init__ reaches no __init__ in the same file")


def _chain_run(classes, cls, init, bindings, path, name, executed):
    """The field writes of one constructor function, in order, with the
    functions it runs through `super().__init__(...)` expanded in place.
    `executed` collects (function node, where) in completion order."""
    where = path + ":" + str(init.lineno)
    writes = []
    for statement in init.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue
        call = statement.value if isinstance(statement, ast.Expr) else None
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "__init__"
                and isinstance(call.func.value, ast.Call) and isinstance(call.func.value.func, ast.Name)
                and call.func.value.func.id == "super" and not call.func.value.args):
            base, base_init = _chain_base_init(classes, cls, name)
            arguments = base_init.args
            if arguments.vararg or arguments.kwarg or arguments.posonlyargs:
                raise SystemExit("REFUSED: " + name + ": " + base.name + ".__init__ takes variadic arguments")
            positional = [a.arg for a in arguments.args[1:]]
            inner = {}
            if len(call.args) > len(positional) or any(isinstance(a, ast.Starred) for a in call.args):
                raise SystemExit("REFUSED: " + name + ": unsupported super().__init__ call: " + ast.unparse(statement))
            for arg, value in zip(positional, call.args):
                inner[arg] = _chain_value(value, bindings, name, statement)
            for keyword in call.keywords:
                if keyword.arg is None:
                    raise SystemExit("REFUSED: " + name + ": ** in super().__init__: " + ast.unparse(statement))
                inner[keyword.arg] = _chain_value(keyword.value, bindings, name, statement)
            defaults = dict(zip([a.arg for a in arguments.args][len(arguments.args) - len(arguments.defaults):],
                                arguments.defaults))
            defaults.update({a.arg: d for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults) if d is not None})
            for arg in positional + [a.arg for a in arguments.kwonlyargs]:  # glue: the base's parameters not passed
                if arg in inner:
                    continue
                if not isinstance(defaults.get(arg), ast.Constant):
                    raise SystemExit("REFUSED: " + name + ": " + base.name + " parameter " + arg
                                     + " takes a computed default")
                inner[arg] = {"literal": defaults[arg].value}
            writes += _chain_run(classes, base, base_init, inner, path, name, executed)
            continue
        ok = (isinstance(statement, ast.Assign) and len(statement.targets) == 1
              and isinstance(statement.targets[0], ast.Attribute)
              and isinstance(statement.targets[0].value, ast.Name) and statement.targets[0].value.id == "self")
        if not ok:
            raise SystemExit("REFUSED: " + name + ": " + where + " is not field-only: " + ast.unparse(statement))
        writes.append({"field": statement.targets[0].attr,
                       "value": _chain_value(statement.value, bindings, name, statement), "source": where})
    executed.append((init, where))
    return writes


def rederive_chain(proof, name):
    """Re-derive one row whose constructor is a CHAIN in one file: the
    class's `__init__` is field writes plus `super().__init__(...)` calls
    whose arguments are its parameters or literals, down to a field-only
    base (a base parameter not passed takes its literal default). The
    NumericModeMixin writes are kept from the old row: each one follows the
    function whose field writes carry the label it names, matched by the
    order in which the functions first write (refused when the old and new
    chains differ in that count). Digests, lines, trace and source functions
    are recomputed as `rederive` computes them for one function."""
    row = next(r for r in proof["classes"] if r["declared_class"] == name)
    path = row["source_functions"][0]["path"]
    tree = ast.parse((ROOT / path).read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    cls = classes[name]
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    arguments = init.args
    if arguments.vararg or arguments.kwarg or arguments.posonlyargs:
        raise SystemExit("REFUSED: " + name + " takes variadic or positional-only arguments")
    parameters = [a.arg for a in arguments.args[1:] + arguments.kwonlyargs]
    executed = []
    body = _chain_run(classes, cls, init, {p: {"parameter": p} for p in parameters}, path, name, executed)
    # The old row's mixin writes, by the rank (first-write order) of the function they follow.
    old_ranks, mixins = [], {}
    for write in row["writes"]:
        if write["source"].startswith("NumericModeMixin after "):
            label = write["source"][len("NumericModeMixin after "):]
            if label not in old_ranks:
                raise SystemExit("REFUSED: " + name + ": old mixin write follows no labelled function: " + label)
            mixins.setdefault(old_ranks.index(label), []).append(write)
        elif write["source"] not in old_ranks:
            old_ranks.append(write["source"])
    new_ranks = list(dict.fromkeys(w["source"] for w in body))
    if len(new_ranks) != len(old_ranks):
        raise SystemExit("REFUSED: " + name + ": the chain's writing functions changed in number; read it")
    writes = []
    for index, write in enumerate(body):
        writes.append(write)
        last = index + 1 == len(body) or body[index + 1]["source"] != write["source"]
        rank = new_ranks.index(write["source"])
        if last and rank in mixins:
            writes += [{"field": m["field"], "value": m["value"], "source": "NumericModeMixin after " + write["source"]}
                       for m in mixins.pop(rank)]
    if mixins:
        raise SystemExit("REFUSED: " + name + ": a mixin write lost its function; read the chain")
    where = path + ":" + str(init.lineno)
    defaults = dict(zip([a.arg for a in arguments.args][len(arguments.args) - len(arguments.defaults):],
                        [ast.unparse(d) for d in arguments.defaults]))
    defaults.update({a.arg: ast.unparse(d) for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults) if d is not None})
    final = {}
    for write in writes:
        # The wrapper's rule (_mode._install_numeric_mode): a mixin write of
        # the literal None lands only when the field is absent.
        if (write["source"].startswith("NumericModeMixin") and write["value"] == {"literal": None}
                and write["field"] in final):
            continue
        final[write["field"]] = write["value"]
    functions = [init] + [f for f, _ in executed if f is not init]
    row.update(writes=writes, trace=[path + ":" + str(f.lineno) for f in functions], constructor=where,
               parameters=parameters, signature_source="def __init__(" + ast.unparse(arguments) + ")",
               constructor_ast_sha256=ast_sha(init), field_order=list(dict.fromkeys(w["field"] for w in writes)),
               final_fields=final, signature_defaults={k: defaults[k] for k in parameters if k in defaults},
               source_functions=[{"path": path, "name": "__init__", "line": f.lineno, "ast_sha256": ast_sha(f)}
                                 for f in functions])
    events = tuple((w["field"], "parameter" if "parameter" in w["value"] else "constant",
                    next(iter(w["value"].values())), w["source"].startswith("NumericModeMixin")) for w in writes)
    print("_EVENTS[" + repr(name) + "] = " + repr(events))
    return events


def main(argv):
    proof = json.loads(PROOF.read_text())
    if "--rederive-chain" in argv:
        for name in argv[argv.index("--rederive-chain") + 1:]:  # glue: the named rows, once each
            if name.startswith("--"):
                break
            rederive_chain(proof, name)
        PROOF.write_text(json.dumps(proof, indent=2, ensure_ascii=False) + "\n")
        return 0
    if "--rederive" in argv:
        rederive(proof, argv[argv.index("--rederive") + 1])
        PROOF.write_text(json.dumps(proof, indent=2, ensure_ascii=False) + "\n")
        return 0
    wrapper = proof["mode_wrapper_source"]
    source = ast.parse((ROOT / wrapper["path"]).read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == wrapper["class"])
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == wrapper["method"])
    current = {"ast_sha256": ast_sha(method), "helpers": {
        name: ast_sha(next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == name))
        for name in wrapper["helpers"]}}
    stale = [name for name, digest in current["helpers"].items() if wrapper["helpers"][name] != digest]
    if current["ast_sha256"] != wrapper["ast_sha256"]:
        stale.append(wrapper["method"])
    changed = []
    for row in proof["classes"]:  # every constructor function must still be in its file, unchanged
        for function in row["source_functions"]:
            tree = ast.parse((ROOT / function["path"]).read_text())
            digests = {ast_sha(n) for n in ast.walk(tree)
                       if isinstance(n, ast.FunctionDef) and n.name == function["name"]}
            if function["ast_sha256"] not in digests:
                changed.append(row["declared_class"] + ":" + function["path"] + ":" + function["name"])
    device = {"field": "device", "value": {"parameter": "device"}, "position": "last", "default": None,
              "source": "python/mojolearn/_native_full_reset_params.py _install (every class whose own "
                        "constructor does not name device)",
              "check": "providers/python/device_route_boundary_door.mojo device_admit_class"}
    if "--check" in argv:
        print("stale helpers:", stale or "none")
        print("changed constructors:", changed or "none")
        return 1 if stale or changed or proof.get("installer_device_parameter") != device else 0
    if changed:
        print("REFUSED: constructor source changed; re-derive these rows by reading them:", *changed, sep="\n  ")
        return 1
    note = argv[argv.index("--note") + 1] if "--note" in argv else None
    if stale and not note:
        print("REFUSED: helpers changed (" + ", ".join(stale) + "); pass --note saying why the events are unchanged")
        return 1
    wrapper["ast_sha256"] = current["ast_sha256"]
    wrapper["helpers"] = current["helpers"]
    if stale:
        wrapper["rebound"] = wrapper.get("rebound", "") + " | " + note
    proof["installer_device_parameter"] = device
    PROOF.write_text(json.dumps(proof, indent=2, ensure_ascii=False) + "\n")
    print("rebound:", stale or "nothing stale", "; installer_device_parameter recorded")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
