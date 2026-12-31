# SPDX-License-Identifier: Apache-2.0
"""THE TYPED FORMS TESTS' CASES, READ FROM THE EXPECTED CALLS (data, never computed here).

The cases and every record line a typed forms test checks come from src/capi/tests/stand_in/expected_calls.json, which
tools/ops/gen_expected_calls.py writes from the schema alone. A template's forms_typed_<lang> takes them from here and
writes only HOW its language calls each case (the wrapper's spelling); the wrappers themselves are rendered from the
plans and never read this module or that file. So a mistake in the plans (a name, a kind, an order, an output form)
cannot reappear in the expectation: it shows as a record that differs, or a call that does not build.

Every case is called by every language. A case a language's generated adapter does not offer is a GAP, kept in `GAPS`
(tools/ops/gen_adapters.py prints every gap and fails) unless src/capi/tests/stand_in/forms_exclusions.json names it
for that language with a reason ("functions" / "estimators" by name, or "value_kinds": every case sending a value of
that kind). Nothing is filtered away in silence.

A case: {"path" | "name", "arrays": [(name, "positional" | "keyword", rank)], "offsets": {array name: k} (array k is
sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k), "values": [(name, kind, value, required)], "outputs" (functions),
"expect": [(head, [parts])], "session": [(head, [parts])] or None (functions: the same call in a Session)}.
"""
import json
import os
import textwrap

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXPECTED = os.path.join(_ROOT, "src", "capi", "tests", "stand_in", "expected_calls.json")
EXCLUSIONS = os.path.join(_ROOT, "src", "capi", "tests", "stand_in", "forms_exclusions.json")
#: (language, "function" | "estimator", name) of every case a language did not offer and no exclusion names
GAPS = []


#: what the comments of the generated tests say of the arrays they send, and of how a record is read
ARRAYS_SENT = '(expected_calls.json "array_data": array k is sent [1, 2, 3] + 10 k or [[1, 2], [3, 4]] + 10 k)'
BY_HEAD = "every expected line by its head (the arrays by name: their order is no meaning, expected_calls.json)"


class Written(dict):
    """HOW A TEMPLATE WROTE EACH TYPED FUNCTION AND CLASS: {"functions": {path: its record}, "estimators": {name: its record}} and
    the template's own tables of names (`more`), filled as the files are written and read by its forms test, its cross-language
    runner and its views. `start` empties every table, so a second writing holds nothing of the first."""

    def __init__(self, *more):
        super().__init__((table, {}) for table in ("functions", "estimators") + more)

    def start(self):
        for table in self.values():
            table.clear()


def notice(mark, made, record="stub.last", each_below=False):
    """The comment lines at the head of a typed forms test, after the language's comment `mark`: `made` is what it calls beside
    a function (its class, its constructor), `record` the stand-in's entry it reads. (`each_below`: "each" begins the third
    line, as Go's file has it.)"""
    each, below = ("", "each ") if each_below else (" each", "")
    return [mark + line for line in [
        "THE TYPED ENTRIES OF THE FORMS TEST (tools/ops/adapter_forms.sh): ONE generated function and ONE generated",
        "%s per distinct signature shape of the schema (tools/ops/adapter_templates/plan.py forms_cases),%s" % (made, each),
        "%scalled with plain values over the stub library, which answers these functions by their real paths and" % below,
    ] + textwrap.wrap("computes nothing; its record of the call (%s) shows the name, the arrays in order with their ranks, "
                      "shapes and sums, and each value's kind and value." % record, 110)]


def expected(expect, quote, whole, row, bare=None):
    """A case's expected lines [(head, [parts])] in a language: `quote` writes a text, `row` holds a head and its parts, `whole`
    the rows; `bare` is the row of a head alone where the language writes it otherwise."""
    return whole % ", ".join(bare % quote(head) if bare and not parts else row % (quote(head), ", ".join(map(quote, parts)))
                             for head, parts in expect)


def _offers(offered, case, name):
    """Whether a language offers a case: `offered` is None (all), what holds the names it offers, or a function of the case."""
    return offered is None or (offered(case) if callable(offered) else name in offered)


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _excluded(rules, kind, name, values):
    """The reason `rules` (one language's exclusions) gives for a case, or None."""
    reason = (rules.get(kind) or {}).get(name)
    if reason:
        return reason
    for value_kind, why in (rules.get("value_kinds") or {}).items():
        if any(k == value_kind for _n, k, _v, _r in values):
            return why
    return None


def cases(language, offered_function=None, offered_estimator=None):
    """{"functions", "estimators", "session_calls"}: every case of the expected calls this language offers (module note;
    `offered_*`: what holds the names it offers, or a function of the case, `_offers`); a case it does
    not offer and no exclusion names is added to GAPS. "session_calls": the script of a Session as the file
    states it (gen_expected_calls.py `session_calls`), None without one."""
    data = _read(EXPECTED)
    rules = _read(EXCLUSIONS).get(language, {}) if os.path.exists(EXCLUSIONS) else {}
    out = {"functions": [], "estimators": [], "session_calls": data.get("session_calls")}
    facts = (data.get("language_facts") or {}).get(language, {})
    for c in data.get("functions") or []:
        # a language whose stated fact is that it lends no writable array (expected_calls.json "language_facts", from
        # src/capi/tests/stand_in/language_facts.json with its reason) sends no in-place output: that array's line is
        # not expected of it
        # (lanes w620c, w682a: the fact is about OPTIONAL in-place outputs only, out=; a required in-place array,
        # clip_grad_norm_'s grads, is sent by every language, C++'s through its writable mojolearn::InOut)
        dropped = {a["name"] for a in c["arrays"] if a.get("inplace") and a.get("optional")
                   and facts.get("optional_in_place_outputs") is False}
        arrays = [a for a in c["arrays"] if a["name"] not in dropped]
        case = {"path": c["path"],
                "arrays": [(a["name"], a["send"], a["rank"]) for a in arrays],
                "offsets": {a["name"]: a["offset"] for a in arrays},
                "values": [(v["name"], v["kind"], v["value"], v["required"]) for v in c["values"]],
                "outputs": [(o["name"], o["kind"], o["dtype"], o["rank"]) for o in c["outputs"]],
                "expect": [(h, list(p)) for h, p in c["expect"] if h[len("array "):] not in dropped
                           or not h.startswith("array ")],
                # lane w885: the lines of the same function called in a Session, every argument by name (None: no such call)
                "session": [(h, list(p)) for h, p in c["session"]] if c.get("session") else None}
        if _excluded(rules, "functions", c["path"], case["values"]):
            continue
        if not _offers(offered_function, case, c["path"]):
            GAPS.append((language, "function", c["path"]))
            continue
        out["functions"].append(case)
    for c in data.get("estimators") or []:
        case = {"name": c["name"],
                "values": [(v["name"], v["kind"], v["value"], v["required"]) for v in c["values"]],
                "expect": [(h, list(p)) for h, p in c["expect"]]}
        if _excluded(rules, "estimators", c["name"], case["values"]):
            continue
        if not _offers(offered_estimator, case, c["name"]):
            GAPS.append((language, "estimator", c["name"]))
            continue
        out["estimators"].append(case)
    return out
