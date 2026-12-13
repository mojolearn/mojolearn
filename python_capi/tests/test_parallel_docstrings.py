# SPDX-License-Identifier: Apache-2.0
"""The public multi-GPU driver modules are public and documented in the user's voice (AGENTS.md part 7: a public
docstring says what the name does, never a status note, an internal file path, a date or a lane name).

Moved from the old package's tests (bindings/mojolearn/tests/test_parallel_public_drivers.py
`test_module_is_public_and_its_drivers_are_documented`, last held at 838ad63a2e) by lane leftovers-tools,
2026-12-09: the same modules, pattern and assertions, asked of the shipped adapter over the C library, whose
docstrings come from the core's schema. A failure is fixed in the schema text, never here. Reads docstrings only:
nothing is fitted and no device is needed. Independent tests, no shared state (pytest -n <cores>).
"""
import re

import pytest

import mojolearn_capi as ml

MODULES = ("parallel_classical", "parallel_ensemble", "parallel_graph", "parallel_neighbors",
           "parallel_neighbors_reference", "parallel_preprocessing", "parallel_forecasting",
           "parallel_gaussian_process", "parallel_ivf")

#: Text that belongs in an engineering comment, never in a user docstring (the old test's pattern).
NOT_USER_VOICE = re.compile(r"lane/|\b20\d\d-\d\d-\d\d\b|\.mojo\b|\.py:\d|\bTODO\b|NOT YET|\bIDENTICAL\b")


def test_the_pattern_catches_what_it_exists_for():
    for text in ("see lane/x6", "added 2026-12-09", "core/x.mojo", "tools/a.py:12", "TODO: later", "NOT YET",
                 "IDENTICAL only"):
        assert NOT_USER_VOICE.search(text), text
    assert not NOT_USER_VOICE.search("Fit on every GPU of `devices`; the answer is the one-device estimator's.")


@pytest.mark.parametrize("name", MODULES)
def test_module_is_public_and_its_drivers_are_documented(name):
    module = getattr(ml, name)
    assert name in ml.__all__
    assert module.__all__, name
    assert module.__doc__ and not NOT_USER_VOICE.search(module.__doc__), name
    for member in module.__all__:
        obj = getattr(module, member)
        assert callable(obj), (name, member)
        doc = obj.__doc__ or ""
        assert doc.strip(), (name, member)
        assert not NOT_USER_VOICE.search(doc), (name, member, NOT_USER_VOICE.search(doc).group(0))
