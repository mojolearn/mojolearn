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

or, for a unit whose values are the rows of a table in the source (lane w972: the operand formats of the multi-layer
perceptron are ONE table, src/core/operand_formats.mojo, and a format's row names the unit that holds it, so a new
format is a row there and no edit of the unit map),

    "opt_in": {"seam": "<the seam module>", "param": "<parameter>",
               "values_of": {"table": "<a module under src/>", "unit": "<the table's name of this unit>"}}

where the table's rows are the source's calls `OperandFormat("<spelling>", <word>, <UNIT NAME>, ...)` (`table_values`):
the values are the spellings of the rows that name the unit, in the file's order.

("value", "values" or "values_of", one of them; the values are distinct). `entries` gives one (unit, seam, param, value)
for each value, in the list's or the table's order, so every reader below treats the set as so many single entries of
the one unit. Each of the three states: the unit is entered through that seam only by a state built with that parameter
at that value (one of those values). Or, for a unit entered by the form of a call (lane w969, 2026-12-27),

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
import re
from pathlib import Path

KEYS = ("seam", "param", "value")
#: the form of a unit that serves several values of the parameter (module note)
SET_KEYS = ("seam", "param", "values")
#: the form of a unit whose values are the rows of a table in the source (module note)
TABLE_KEYS = ("seam", "param", "values_of")
#: the form of a unit entered by a call given pairs of arrays (module note), and the one word its "arrays" takes
CALL_KEYS = ("seam", "method", "arrays")
PAIRS = "pairs"
#: the keys under which a construct value, a case value or a grid entry names its parameter
NAMED_BY = ("param", "key")
#: the Mojo import root under the checkout: a "values_of" table's path is relative to it
SRC = Path(__file__).resolve().parents[2] / "src"
#: a text or a comment of a Mojo source, whichever starts first: a docstring and a comment hold no row, and a `#` inside a
#: text starts no comment
MOJO_TEXT = re.compile(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|#[^\n]*')
#: where a row of a formats' table is made (src/core/operand_formats.mojo): a call of the row's struct, not its definition
TABLE_CALL = re.compile(r'(?<![A-Za-z0-9_])(?<!struct )OperandFormat\s*\(')
#: a row's first three arguments, each a literal or a name, on one line or several: its spelling, its word, its unit's name
TABLE_ROW = re.compile(r'\s*"([^"\\\n]*)"\s*,\s*(-?\d+)\s*,\s*([A-Z][A-Z0-9_]*)\s*,')


class OptInError(ValueError):
    """An "opt_in" entry of the unit map that does not read (its words name the unit)."""


def table_values(path, unit: str) -> list[str]:
    """The spellings of the rows of the table at PATH that name the unit UNIT, in the file's order (module note). A row is
    a call `OperandFormat("<spelling>", <word>, <UNIT NAME>, ...)` of the source's code, on one line or several: comments
    and docstrings are passed over. The closing row, of no spelling and the word -1, is no format.
    OptInError when the file does not read; when a call is not of that form (a row this reader cannot read would be a
    format whose tests lie in no unit); when the rows' words are not 0, 1, 2 ... in order; when a spelling repeats; or
    when no row names the unit (a wrong name would leave the unit with no test of its own, and its real tests carried)."""
    try:
        text = Path(path).read_text()
    except OSError as e:
        raise OptInError("the table %s does not read: %s" % (path, e))
    code = MOJO_TEXT.sub(lambda t: " " if t[0][:1] == "#" or t[0][:3] in ('"""', "'''") else t[0], text)
    rows = []
    for call in TABLE_CALL.finditer(code):
        row = TABLE_ROW.match(code, call.end())
        if row is None:
            raise OptInError("the table %s has a row that does not read as OperandFormat(\"<spelling>\", <word>, <UNIT "
                             "NAME>, ...): %r" % (path, " ".join(code[call.start():call.start() + 80].split())))
        rows.append((row[1], int(row[2]), row[3]))
    if rows and rows[-1][:2] == ("", -1):
        rows.pop()
    if not rows or any(not s for s, _w, _u in rows) or [w for _s, w, _u in rows] != list(range(len(rows))):
        raise OptInError("the table %s: its rows' words are 0, 1, 2 ... in order, each with a spelling, not %r"
                         % (path, [(s, w) for s, w, _u in rows]))
    if len({s for s, _w, _u in rows}) != len(rows):
        raise OptInError("the table %s gives one spelling to two rows" % path)
    values = [s for s, _w, u in rows if u == unit]
    if not values:
        raise OptInError("the table %s has no row of the unit %s" % (path, unit))
    return values


def _asked(o, src=None) -> list[tuple[str, str]] | None:
    """[(parameter, value)] of the opt_in entry O, in its order: one of the "value" form, one a value of the "values"
    form, one a row of the table of the "values_of" form (read under SRC, default this checkout's src/), ("<method>()",
    "pairs") of the call form; None when O is no form (three texts; two texts and a list of one or more distinct texts;
    two texts and {"table", "unit"}; a seam, a method and "pairs")."""
    if (not isinstance(o, dict)
            or not all(isinstance(v, str) and v for k, v in o.items() if k not in ("values", "values_of"))):
        return None
    if set(o) == set(KEYS):
        return [(o["param"], o["value"])]
    if set(o) == set(CALL_KEYS):
        return [(o["method"] + "()", PAIRS)] if o["arrays"] == PAIRS else None
    if set(o) == set(TABLE_KEYS):
        of = o["values_of"]
        if (not isinstance(of, dict) or set(of) != {"table", "unit"}
                or not all(isinstance(v, str) and v for v in of.values())):
            return None
        return [(o["param"], v) for v in table_values(Path(src or SRC) / of["table"], of["unit"])]
    if set(o) != set(SET_KEYS):
        return None
    values = o["values"]
    if (not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values)
            or len(set(values)) != len(values)):
        return None
    return [(o["param"], v) for v in values]


def entries(m: dict, src=None) -> list[tuple[str, str, str, str]]:
    """[(unit, seam, param, value)] of the unit map M, in its order, one for each value of an entry (module note: the
    "values" form and the "values_of" form give several of the one unit; a call's entry is ("<method>()", "pairs"); SRC:
    where a "values_of" table is read, default this checkout's src/). OptInError when an entry is none of the forms, names
    a seam the front does not overlay, names a table that does not read or has no row of its unit, or repeats another
    unit's parameter and value (one test would then belong to two tables)."""
    overlay = (m.get("front") or {}).get("overlay") or {}
    out, seen = [], {}
    for u in m.get("units", []):
        o = u.get("opt_in")
        if o is None:
            continue
        name = u["unit"]
        try:
            asked = _asked(o, src)
        except OptInError as e:
            raise OptInError("unit %s: %s" % (name, e))
        if asked is None:
            raise OptInError("unit %s: opt_in is {\"seam\", \"param\", \"value\"}, three texts, or {\"seam\", "
                             "\"param\", \"values\"} with a list of distinct texts, or {\"seam\", \"param\", "
                             "\"values_of\": {\"table\", \"unit\"}}, or {\"seam\", \"method\", \"arrays\": \"pairs\"}"
                             % name)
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
    return entries(json.loads(path.read_text()), Path(repo) / "src") if path.is_file() else []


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
