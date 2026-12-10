# SPDX-License-Identifier: Apache-2.0
"""The selector's answer as Python's exception (mojolearn_capi/_runtime.py `_choose`).

The x86-64-v3 host check and the ROCm single-runtime step are the selector's (adapters/select/mojolearn_select.c, lane
core10 mechanism 1), run for every language before it answers; what is Python's is the exception class of its answer:
rc 0 the library name, rc 2 RocmRuntimeConflict (the two-runtime refusal), any other nonzero rc LibraryError (an
ImportError), each with the selector's text. The selector is replaced by a stub here, so nothing is loaded.
(lane py-thin: the tests of the deleted Python ROCm helpers went with them; last at 5108d95848.)
"""
import pytest

from mojolearn_capi import _runtime as rt  # noqa: E402


class _Fn:
    def __init__(self, rc, text):
        self.rc, self.text = rc, text

    def __call__(self, libdir, explicit, out, cap):
        out.value = self.text.encode()
        return self.rc


class _Sel:
    def __init__(self, rc, text):
        self.mojolearn_select_library = _Fn(rc, text)


def _stub(monkeypatch, rc, text):
    monkeypatch.setattr(rt.os.path, "isfile", lambda p: True)
    monkeypatch.setattr(rt, "_open", lambda p: _Sel(rc, text))


def test_rc0_answers_the_library_name(monkeypatch):
    _stub(monkeypatch, 0, "mojolearn_core_gfx942_identical")
    assert rt._choose("/lib", "") == "mojolearn_core_gfx942_identical"


def test_rc2_is_the_rocm_conflict(monkeypatch):
    _stub(monkeypatch, 2, "mojolearn: this process already has a ROCm runtime loaded")
    with pytest.raises(rt.RocmRuntimeConflict) as info:
        rt._choose("/lib", "")
    assert "ROCm runtime loaded" in str(info.value)
    assert isinstance(info.value, ImportError)


def test_rc1_is_a_library_error_not_the_rocm_class(monkeypatch):
    _stub(monkeypatch, 1, "Mojolearn's Linux files are built for x86-64-v3 CPUs")
    with pytest.raises(rt.LibraryError) as info:
        rt._choose("/lib", "")
    assert not isinstance(info.value, rt.RocmRuntimeConflict)
    assert "x86-64-v3" in str(info.value)


def test_no_selector_takes_the_explicit_name_or_the_cpu_library(monkeypatch):
    monkeypatch.setattr(rt.os.path, "isfile", lambda p: False)
    assert rt._choose("/lib", "") == "mojolearn_core"
    assert rt._choose("/lib", "mojolearn_core_sm_89_fast") == "mojolearn_core_sm_89_fast"
