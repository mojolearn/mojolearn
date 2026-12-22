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
"expect": [(head, [parts])]}.
"""
import json
import os

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EXPECTED = os.path.join(_ROOT, "src", "capi", "tests", "stand_in", "expected_calls.json")
EXCLUSIONS = os.path.join(_ROOT, "src", "capi", "tests", "stand_in", "forms_exclusions.json")
#: (language, "function" | "estimator", name) of every case a language did not offer and no exclusion names
GAPS = []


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
    """{"functions", "estimators"}: every case of the expected calls this language offers (module note); a case it
    does not offer and no exclusion names is added to GAPS."""
    data = _read(EXPECTED)
    rules = _read(EXCLUSIONS).get(language, {}) if os.path.exists(EXCLUSIONS) else {}
    out = {"functions": [], "estimators": []}
    facts = (data.get("language_facts") or {}).get(language, {})
    for c in data.get("functions") or []:
        # a language whose stated fact is that it lends no writable array (expected_calls.json "language_facts", from
        # src/capi/tests/stand_in/language_facts.json with its reason) sends no in-place output: that array's line is
        # not expected of it
        # (lane w620c: an OPTIONAL in-place output only, the fact's own words, "an optional in-place output (fft.fft's
        # out=) is not taken"; a required in-place array, clip_grad_norm_'s grads, is the caller's own array and is sent)
        dropped = {a["name"] for a in c["arrays"]
                   if a.get("inplace") and a.get("optional") and facts.get("in_place_arrays") is False}
        arrays = [a for a in c["arrays"] if a["name"] not in dropped]
        case = {"path": c["path"],
                "arrays": [(a["name"], a["send"], a["rank"]) for a in arrays],
                "offsets": {a["name"]: a["offset"] for a in arrays},
                "values": [(v["name"], v["kind"], v["value"], v["required"]) for v in c["values"]],
                "outputs": [(o["name"], o["kind"], o["dtype"], o["rank"]) for o in c["outputs"]],
                "expect": [(h, list(p)) for h, p in c["expect"] if h[len("array "):] not in dropped
                           or not h.startswith("array ")]}
        if _excluded(rules, "functions", c["path"], case["values"]):
            continue
        if offered_function is not None and not offered_function(case):
            GAPS.append((language, "function", c["path"]))
            continue
        out["functions"].append(case)
    for c in data.get("estimators") or []:
        case = {"name": c["name"],
                "values": [(v["name"], v["kind"], v["value"], v["required"]) for v in c["values"]],
                "expect": [(h, list(p)) for h, p in c["expect"]]}
        if _excluded(rules, "estimators", c["name"], case["values"]):
            continue
        if offered_estimator is not None and not offered_estimator(case):
            GAPS.append((language, "estimator", c["name"]))
            continue
        out["estimators"].append(case)
    return out
