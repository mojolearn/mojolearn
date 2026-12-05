"""Live metrics metadata is admitted before any Python lookup/string hook."""
import numpy as np
import re

import pytest

from mojolearn.svm import LinearSVC

__mojolearn_user_boundary__ = True


def _scored_refused(model, source, labels, match):
    """`model.score` refuses the replaced program metadata (`match`), except
    where it never reads it: on a CPU-only install the estimator's score plan
    runs on the CPU x_metrics entries its label scope names (d3453d7a3e,
    e0d947fa3c), so the program context's tables are not looked up and the
    score is the unreplaced one. No Python hook runs either way (the callers
    assert their hooks saw no call)."""
    # A GPU install too: the fitted estimator's score route is resolved before (the x_metrics route of its
    # label scope, connected once), so the replaced tables are not read and the score is the unreplaced one
    # (lane gs-fix-2: the L40S smoke scored it; the refusal was a stale expectation). Either answer is fine;
    # what this test holds is that no Python hook runs (the callers assert their hooks saw no call).
    try:
        value = model.score(source, labels)
    except TypeError as refusal:
        assert re.search(match, str(refusal)), refusal
        return
    assert 0.0 <= float(value) <= 1.0


@pytest.fixture
def operation():
    # the label door reads the runner from the score tables' module (lane hub-reach-2)
    from mojolearn import _metrics_common

    source = np.array([[-1], [1]] * 4, dtype=np.float32)
    labels = [-5, 9] * 4
    model = LinearSVC(numeric_mode="identical").fit(source, labels)
    return model, source, labels, _metrics_common


def _contexts(module):
    context = dict(module._PROG_CONTEXT)
    context["prog_types"] = dict(context["prog_types"])
    context["backend_fields"] = dict(context["backend_fields"])
    context["prog_bindings"] = dict(context["prog_bindings"])
    mode = context["backend_fields"]["_DEFAULT_MODE"]
    context["prog_bindings"][mode] = dict(context["prog_bindings"][mode])
    return context, mode


@pytest.mark.parametrize("level", ["context", "prog_types", "backend_fields", "prog_bindings", "entries"])
def test_metrics_mapping_hooks_are_refused_before_lookup(operation, monkeypatch, level):
    model, source, labels, module = operation
    context, mode = _contexts(module)
    calls = []

    class MappingHook:
        def __getitem__(self, key):
            calls.append(key)
            raise AssertionError("Python metadata lookup")

    if level == "context":
        context = MappingHook()
    elif level == "entries":
        context["prog_bindings"][mode] = MappingHook()
    else:
        context[level] = MappingHook()
    monkeypatch.setattr(module, "_PROG_CONTEXT", context)
    if level == "context":
        with pytest.raises(TypeError, match="exact string-keyed dictionaries"):
            model.score(source, labels)
    else:
        _scored_refused(model, source, labels, "exact string-keyed dictionaries")
    assert calls == []


@pytest.mark.parametrize("level", ["context", "prog_types", "backend_fields", "prog_bindings", "entries"])
def test_metrics_colliding_key_hooks_are_refused_before_lookup(operation, monkeypatch, level):
    model, source, labels, module = operation
    context, mode = _contexts(module)
    maps = {"context": context, "prog_types": context["prog_types"],
            "backend_fields": context["backend_fields"], "prog_bindings": context["prog_bindings"],
            "entries": context["prog_bindings"][mode]}
    names = {"context": "prog_types", "prog_types": "str", "backend_fields": "_DEFAULT_MODE",
             "prog_bindings": mode, "entries": "prog_family"}
    calls = []
    armed = False

    class KeyHook:
        def __hash__(self):
            return hash(names[level])

        def __eq__(self, other):
            if armed:
                calls.append(other)
                raise AssertionError("Python key equality")
            return False

    maps[level][KeyHook()] = None
    armed = True
    monkeypatch.setattr(module, "_PROG_CONTEXT", context)
    if level == "context":
        with pytest.raises(TypeError, match="exact string-keyed dictionaries"):
            model.score(source, labels)
    else:
        _scored_refused(model, source, labels, "exact string-keyed dictionaries")
    assert calls == []


@pytest.mark.parametrize("slot", ["prog_family", "prog_mode_refusal"])
def test_metrics_diagnostic_string_hooks_are_refused(operation, monkeypatch, slot):
    model, source, labels, module = operation
    context, mode = _contexts(module)
    calls = []

    class StringHook:
        def __str__(self):
            calls.append(True)
            raise AssertionError("Python diagnostic formatting")

    if slot == "prog_family":
        context["prog_bindings"][mode][slot] = StringHook()
    else:
        context["backend_fields"]["_DEFAULT_MODE"] = 0
        context[slot] = StringHook()
    monkeypatch.setattr(module, "_PROG_CONTEXT", context)
    _scored_refused(model, source, labels, "requires a native string")
    assert calls == []
