# SPDX-License-Identifier: Apache-2.0
"""MNE's CSP / SPoC refusal texts (captured by tools/oracle/gen_signal_csp.py into
checks/oracle_fixtures/signal_csp_refusal_texts.json) against the words the C path shows (core/schema/csp.json and
signal/csp_member.mojo). Audit-new-csp, 2026-12-06: the lane typed MNE 1.8's texts from memory; this test is what
makes the product's words MNE's. A testing tool: it reads files only. Skipped until the generator has run once
(RUN OWED)."""
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEXTS = ROOT / "src" / "checks" / "oracle_fixtures" / "signal_csp_refusal_texts.json"
SCHEMA = ROOT / "src" / "core" / "schema" / "csp.json"
MEMBER = ROOT / "src" / "signal" / "csp_member.mojo"
CSP_SOURCE = ROOT / "src" / "signal" / "csp.mojo"


def _captured():
    if not TEXTS.exists():
        pytest.skip("RUN OWED: tools/oracle/gen_signal_csp.py --write has not captured MNE's texts yet")
    return json.loads(TEXTS.read_text())


def _param(name, estimator="CSP"):
    schema = json.loads(SCHEMA.read_text())
    for est in schema["estimators"]:
        if est["name"] == estimator:
            for p in est["params"]:
                if p["name"] == name:
                    return p
    raise AssertionError(f"{estimator}.{name} is not in csp.json")


def _schema_texts(p):
    """Every refusal text a schema param carries (kind texts, enum texts, min / max, union forms, refuse_when)."""
    out = [t for t in p.get("kind_texts", []) if t]
    for key in ("enum_text",):
        if p.get(key):
            out.append(p[key])
    for bound in ("min", "max"):
        if bound in p:
            out.append(p[bound]["text"])
    for form in p.get("forms", []):
        for key in ("enum_text", "text"):
            if form.get(key):
                out.append(form[key])
        for bound in ("min", "max"):
            if bound in form:
                out.append(form[bound]["text"])
    for rule in p.get("refuse_when", []):
        out.append(rule["text"])
    return out


@pytest.mark.parametrize("key,param", [
    ("n_components_float", "n_components"),
    ("log_not_bool", "log"),
    ("log_with_csp_space", "log"),
    ("norm_trace_int", "norm_trace"),
])
def test_schema_text_is_mnes(key, param):
    """The exact text MNE raised is one of the texts the schema shows for that parameter."""
    want = _captured()[key]
    assert want in _schema_texts(_param(param)), f"{param}: MNE says {want!r}"


@pytest.mark.parametrize("key,param,given", [
    ("transform_into_unknown", "transform_into", "'bogus'"),
    ("component_order_unknown", "component_order", "'bogus'"),
    ("reg_unknown", "reg", "'bogus'"),
    ("rank_unknown", "rank", "'bogus'"),
    ("cov_est_unknown", "cov_est", "'bogus'"),
    ("reg_out_of_range", "reg", "1.5"),
])
def test_schema_template_is_mnes(key, param, given):
    """A text with the value in it: the schema's template with {repr} filled is MNE's."""
    want = _captured()[key]
    # {repr} is Python's repr of the value and {str} its str (MNE prints rank's value without quotes)
    filled = [t.replace("{repr}", given).replace("{str}", given.strip("'")) for t in _schema_texts(_param(param))]
    assert want in filled, f"{param}: MNE says {want!r}"


def test_rank_float_type_text():
    want = _captured()["rank_float"]
    assert want in _schema_texts(_param("rank")), f"rank: MNE says {want!r}"


@pytest.mark.parametrize("key,source", [
    ("alternate_three_classes", CSP_SOURCE),
    ("one_class", CSP_SOURCE),
    ("inverse_csp_space", MEMBER),
    ("spoc_constant_y", CSP_SOURCE),
])
def test_fixed_text_in_source(key, source):
    """A fixed text (no value in it) appears in the source that raises it (split where the source concatenates)."""
    want = _captured()[key]
    text = re.sub(r'"\s*\+\s*"', "", source.read_text())  # joined where the source concatenates, at any indent
    head = want.split("{")[0]
    if key == "alternate_three_classes":
        # the class count is concatenated in: compare the two fixed halves
        first, _, rest = want.partition(" classes; ")
        assert first.rsplit(" ", 1)[0] in text and rest in text, f"MNE says {want!r}"
        return
    if key in ("one_class", "spoc_constant_y"):
        # MNE 1.13.2 (mne/decoding/csp.py:233-236): "... but got {n_classes} class from {y}", y's repr at the end,
        # which the core does not hold (the source says "from y"): compare the fixed head and the " class from"
        first, sep, rest = want.partition(" but got ")
        assert sep and first + sep in text and " class from" in rest and " class from y" in text, \
            f"MNE says {want!r}"
        return
    assert head in text, f"MNE says {want!r}"
