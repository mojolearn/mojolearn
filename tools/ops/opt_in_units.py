# SPDX-License-Identifier: Apache-2.0
"""THE OPT-IN UNITS of the split C library (AGENTS.md part 5 "Compilation and verification are untangled"): library units
whose code runs only for a caller that gives one parameter one value.

WHY. The planning tools read which units a verify test can run from the seams (tools/ops/check_tiers.py THE SEAM REACH):
a unit whose files hold a split form reaches the unit that form calls. For a unit entered only on request that edge is
false for every test that does not ask: counted, an edit of the unit would re-record every verify test of its caller
and replay the caller's conformance cases.

THE ENTRY (tools/ops/capi_units.json, a unit's optional "opt_in"):

    "opt_in": {"seam": "<the seam module, a key of front.overlay>", "param": "<parameter>", "value": "<its text value>"}

or, for a unit that serves several values of the one parameter (lane w970: the reduced operand formats of the
multi-layer perceptron share one step body and one library),

    "opt_in": {"seam": "<the seam module>", "param": "<parameter>", "values": ["<a text value>", "<another>", ...]}

("value" or "values", never both; the values are distinct). `entries` gives one (unit, seam, param, value) for each
value, in the list's order, so every reader below treats the set as so many single entries of the one unit.
Each of the two states: the unit is entered through that seam only by a state built with that parameter at that value (one
of those values). Or, for a unit entered by the form of a call (lane w969, 2026-12-27),

    "opt_in": {"seam": "<the seam module>", "method": "<method>", "arrays": "pairs"}

which states: only by a call of that method given one array name twice, a tensor's codes and then its scales (a language
model's load_parameters, which unpacks such a tensor in another unit). `entries` gives it as the parameter "<method>()" at
the value "pairs". Then
  - the edge (seam, unit) is no reach of any library that holds the seam (`edges`; check_tiers.unit_reach). Another
    seam that calls the unit, and another unit the same seam calls, stay edges;
  - a verify test that asks (`asks`) lies in the opt-in unit's own table and reference file, whatever estimator it
    makes (tools/ops/gen_verify_table.py verify_units). The table still reaches the units of every class and function
    its tests name, and every library that holds the seam (its tests enter the unit through one of them), so they run
    again when their caller's unit changes;
  - a conformance case that asks belongs to the opt-in unit beside the units of its names (check_tiers.case_index).
The value is one the parameter takes and never its default (`param_problems`), and the seam's split form calls the unit
(tools/ops/check_split_seams.py): each is checked, because a wrong entry would leave a test carried that must run.
No build step reads the entry.

HOW A TEST IS MATCHED (`asks`). On its parsed source, never on its text: a parameter NAME together with its VALUE. The
name is the parameter's, alone or as the last part of a nested name (`mlp__operand_format`); the value is one whole
text equal to the opted one, anywhere in what that name is given: a construct value, a make's, a set_params or grid
candidate, a call's keyword, an entry of a dict or a pair, the case file's written-out dict ("dict_keys" beside
"dict_texts") and nested value ("nodes"), or any of these in a JSON text such as a session's `arguments`. A note, a
refusal's words or another parameter that merely holds the words does not match. A wrong yes costs an extra run (the
test still reaches its own classes); a wrong no would skip one, so a test whose source cannot show the value (a state
read from stored bytes, a function that builds such a state itself) must not be written without naming the parameter
in its construction. A PAIR is matched by its call: the method's name, and among that call's named arrays one key in two
entries. The call's own form says it, whatever a model's element format is (a default one is written in no test), and a test that
gives every tensor once, as float32 words, does not match.

Stdlib only; pure functions over parsed JSON. PARALLEL PLAN: none; one short walk per test, inside the callers' passes.
"""
from __future__ import annotations

import json
from pathlib import Path

KEYS = ("seam", "param", "value")
#: the form of a unit that serves several values of the parameter (module note)
SET_KEYS = ("seam", "param", "values")
#: the form of a unit entered by a call given pairs of arrays (module note), and the one word its "arrays" takes
CALL_KEYS = ("seam", "method", "arrays")
PAIRS = "pairs"
#: the keys under which a construct value, a case value or a grid entry names its parameter
NAMED_BY = ("param", "key")


class OptInError(ValueError):
    """An "opt_in" entry of the unit map that does not read (its words name the unit)."""


def _asked(o) -> list[tuple[str, str]] | None:
    """[(parameter, value)] of the opt_in entry O, in its order: one of the "value" form, one a value of the "values"
    form, ("<method>()", "pairs") of the call form; None when O is no form (three texts; or two texts and a list of one or
    more distinct texts; or a seam, a method and "pairs")."""
    if not isinstance(o, dict) or not all(isinstance(v, str) and v for k, v in o.items() if k != "values"):
        return None
    if set(o) == set(KEYS):
        return [(o["param"], o["value"])]
    if set(o) == set(CALL_KEYS):
        return [(o["method"] + "()", PAIRS)] if o["arrays"] == PAIRS else None
    if set(o) != set(SET_KEYS):
        return None
    values = o["values"]
    if (not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values)
            or len(set(values)) != len(values)):
        return None
    return [(o["param"], v) for v in values]


def entries(m: dict) -> list[tuple[str, str, str, str]]:
    """[(unit, seam, param, value)] of the unit map M, in its order, one for each value of an entry (module note: the
    "values" form gives several of the one unit; a call's entry is ("<method>()", "pairs")). OptInError when an entry is
    none of the forms, names a seam the front does not overlay, or repeats another unit's parameter and value (one test
    would then belong to two tables)."""
    overlay = (m.get("front") or {}).get("overlay") or {}
    out, seen = [], {}
    for u in m.get("units", []):
        o = u.get("opt_in")
        if o is None:
            continue
        name = u["unit"]
        asked = _asked(o)
        if asked is None:
            raise OptInError("unit %s: opt_in is {\"seam\", \"param\", \"value\"}, three texts, or {\"seam\", "
                             "\"param\", \"values\"} with a list of distinct texts, or {\"seam\", \"method\", \"arrays\": "
                             "\"pairs\"}" % name)
        if o["seam"] not in overlay:
            raise OptInError("unit %s: opt_in names the seam %s, which is no key of front.overlay" % (name, o["seam"]))
        for ask in asked:
            if ask in seen:
                raise OptInError("units %s and %s: both opt_in on %s=%r" % (seen[ask], name, *ask))
            seen[ask] = name
            out.append((name, o["seam"], *ask))
    return out


def units_asked(opt_in, source) -> list[str]:
    """The units whose code the parsed test or case SOURCE asks for, each once, in the order of OPT_IN (`entries`): a
    unit of several values is one unit however many of its values the source gives."""
    asked = []
    for unit, _seam, param, value in opt_in:
        if unit not in asked and asks(source, param, value):
            asked.append(unit)
    return asked


def edges(m: dict) -> set[tuple[str, str]]:
    """{(seam module, unit)}: the seam calls that are no reach of the library holding the seam (module note)."""
    return {(seam, unit) for unit, seam, _param, _value in entries(m)}


def of_repo(repo) -> list[tuple[str, str, str, str]]:
    """`entries` of REPO's unit map; [] when it has none."""
    path = Path(repo) / "tools" / "ops" / "capi_units.json"
    return entries(json.loads(path.read_text())) if path.is_file() else []


def _names(word, param: str) -> bool:
    return isinstance(word, str) and (word == param or word.endswith("__" + param))


def _holds(x, value: str) -> bool:
    """Whether the parsed value X is, or holds at any depth, the text VALUE."""
    stack = [x]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            if v == value:
                return True
        elif isinstance(v, dict):
            stack.extend(v.values())
        elif isinstance(v, (list, tuple)):
            stack.extend(v)
    return False


def _inside(x, param: str):
    """What `asks` looks into of the parsed value X: itself when it is a dict or a list, the document of a text that is
    JSON and holds PARAM (a session's `arguments`), else None."""
    if isinstance(x, (dict, list, tuple)):
        return x
    if isinstance(x, str) and param in x and x.lstrip()[:1] in ("{", "["):
        try:
            return json.loads(x)
        except ValueError:
            return None
    return None


def _written_out(x: dict, param: str, value: str) -> bool:
    """Whether the dict X gives PARAM the VALUE in one of the two forms tools/ops/conformance_cases.py writes a nested
    value in: a dict's keys beside its texts (`_dict`), or a tree's nodes in pre-order (`_tree`: a name's value is the
    subtree of the node after it, a dict's or a record's count being its entries, two nodes each)."""
    if any(_names(k, param) and t == value for k, t in zip(x.get("dict_keys") or (), x.get("dict_texts") or ())):
        return True
    nodes = x.get("nodes")
    if not isinstance(nodes, list) or not all(isinstance(n, dict) for n in nodes):
        return False
    for i, node in enumerate(nodes):
        if not _names(node.get("text"), param):
            continue
        owed = 1
        for n in nodes[i + 1:]:
            if n.get("text") == value:
                return True
            owed += n.get("count", 0) * (2 if n.get("kind") in ("dict", "record") else 1) - 1
            if owed <= 0:
                break
    return False


def _gives_a_pair(source, method: str) -> bool:
    """Whether a call of METHOD anywhere in the parsed SOURCE names one array twice (module note, A PAIR)."""
    stack = [source]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if x.get("method") == method and isinstance(x.get("arrays"), (list, tuple)):
                keys = [a["key"] for a in x["arrays"] if isinstance(a, dict) and isinstance(a.get("key"), str)]
                if len(set(keys)) < len(keys):
                    return True
            inner = x.values()
        elif isinstance(x, (list, tuple)):
            inner = x
        else:
            continue
        stack.extend(d for d in (_inside(v, method) for v in inner) if d is not None)
    return False


def asks(source, param: str, value: str) -> bool:
    """Whether the parsed test or case SOURCE gives parameter PARAM the text VALUE anywhere (module note HOW A TEST IS
    MATCHED): in the form {"param" | "key": name, <its value>}, {name: value}, [name, value] or a written-out nested
    value (`_written_out`), a value that is a JSON text read as its document. For a call's entry, PARAM "<method>()":
    whether such a call gives a pair (`_gives_a_pair`)."""
    if param.endswith("()"):
        return _gives_a_pair(source, param[:-2])
    stack = [source]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if (any(_names(x.get(k), param) for k in NAMED_BY)
                    and any(_holds(v, value) for k, v in x.items() if k not in NAMED_BY)):
                return True
            if any(_names(k, param) and _holds(v, value) for k, v in x.items()) or _written_out(x, param, value):
                return True
            inner = x.values()
        elif isinstance(x, (list, tuple)):
            if any(_names(v, param) for v in x) and any(_holds(v, value) for v in x):
                return True
            inner = x
        else:
            continue
        stack.extend(d for d in (_inside(v, param) for v in inner) if d is not None)
    return False


def param_problems(m: dict, estimators) -> list[str]:
    """Every opt-in parameter that no estimator of ESTIMATORS (the manifest's rows) takes, whose default is the opted
    value (every test that leaves it out would then enter the unit with no edge to say so), or whose stated choices hold
    the value in no estimator (no test could then match, and the unit's real tests would be carried); and every call's entry
    whose method no estimator has."""
    problems = []
    for unit, _seam, param, value in entries(m):
        if param.endswith("()"):
            if not any(isinstance(x, dict) and x.get("name") == param[:-2] for e in estimators if isinstance(e, dict)
                       for x in e.get("methods") or []):
                problems.append("unit %s: no estimator has its opt_in method %s" % (unit, param[:-2]))
            continue
        found = [(e.get("name"), p) for e in estimators if isinstance(e, dict)
                 for p in e.get("params") or [] if isinstance(p, dict) and p.get("name") == param]
        if not found:
            problems.append("unit %s: no estimator takes its opt_in parameter %s" % (unit, param))
        problems += ["unit %s: %s's default of %s is the opted value %r" % (unit, name, param, value)
                     for name, p in found if p.get("default") == value]
        if found and all(p.get("choices") and value not in p["choices"] for _name, p in found):
            problems.append("unit %s: no estimator's %s takes the value %r" % (unit, param, value))
    return list(dict.fromkeys(problems))   # (a unit of several values names a missing parameter once)
