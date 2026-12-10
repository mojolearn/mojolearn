# SPDX-License-Identifier: Apache-2.0
"""The default exception class, mirrored (lane core9, 2026-12-09): the C library records a refusal text naming no
class word with "ValueError: " in front (src/capi/capi_error.mojo CAPI_CLASS_WORDS / `capi_error_classed`), and the
generators pass every expected refusal text of a case through `gen_member_schema.classed`, the same rule. Pure
functions of their inputs and one read of the Mojo source; no build.

    python3 -m pytest -q tools/tests/test_gen_member_schema_classed.py
"""
import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"

_spec = importlib.util.spec_from_file_location("gen_member_schema", OPS / "gen_member_schema.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def _mojo_words():
    text = (ROOT / "src" / "capi" / "capi_error.mojo").read_text()
    block = re.search(r"comptime CAPI_CLASS_WORDS = \((.*?)\n\)", text, re.S)
    assert block, "capi_error.mojo has no CAPI_CLASS_WORDS block"
    return set("".join(re.findall(r'"([^"]*)"', block.group(1))).split())


def test_the_two_lists_are_one():
    assert _mojo_words() == set(gen.CLASS_WORDS)


@pytest.mark.parametrize("text, want", [
    ("TypeError: x must be an int", "TypeError: x must be an int"),
    ("NotFittedError: fit first", "NotFittedError: fit first"),
    ("UnsupportedModel: a.onnx", "UnsupportedModel: a.onnx"),
    ("C must be positive, got 0.0", "ValueError: C must be positive, got 0.0"),
    ("CausalLM: state arithmetic profile differs", "ValueError: CausalLM: state arithmetic profile differs"),
    ("Error: useless catFeature found", "ValueError: Error: useless catFeature found"),
    ("ValueError:no space", "ValueError: ValueError:no space"),
    ("", ""),
    (None, None),
])
def test_classed(text, want):
    assert gen.classed(text) == want


@pytest.mark.parametrize("d, ok", [
    ({"unknown_text": "TypeError: X: unexpected keyword {key}="}, True),
    ({"unknown_text": "TypeError: X: no {key} or {repr}"}, False),
    ({"unknown_text": "TypeError: X: no key"}, False),
    ({"unknown_text": "TypeError: X: {key}", "unknown_kept": True}, False),
])
def test_unknown_text_rule(d, ok, monkeypatch):
    seen = []
    monkeypatch.setattr(gen, "problem", lambda where, text: seen.append(text))
    gen.check_unknown_text(d, "here")
    assert (not seen) == ok
    if ok:
        assert gen.unknown_text_line("e", d) == '    e.unknown_text = String(%s)' % gen.mojo_str(d["unknown_text"])
