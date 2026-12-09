# SPDX-License-Identifier: Apache-2.0
"""The runtime functions agree with each other and with the column the adapter loaded (old-python-core r4 F,
2026-12-08). The value of each call is replayed against stored values by the conformance cases
(capi/tests/function_conformance.json, test_conformance.py); these are the invariants that relate the calls, which
the old package's tests held (bindings/mojolearn/tests/test_runtime_report.py, test_numeric_profile.py,
test_fast_selector.py, test_training_primitives_surface.py, test_public_verifier_gap_methods.py,
test_lowbit_weights.py; last held at 838ad63a2e). Expected words are stored here, never recomputed.

Independent tests, no shared state (pytest -n <cores>); the one that sets the process default profile puts it back.
"""
import pytest

import mojolearn_capi as ml

COLUMN = ml.column()

#: the registered numeric profiles, the baseline first (core/numeric_profile_table.mojo NP_BASELINE / NP_DEFAULT /
#: NP_TRAINING_DEFAULT; the refusal words of an unregistered profile name the same two)
PROFILES = ["fp32_v1", "fixed15_v1"]
INFERENCE_DEFAULT = "fixed15_v1"
TRAINING_DEFAULT = "fp32_v1"
#: lowbit.FORMATS: exactly the formats lowbit.pack accepts
FORMATS = ("float32", "bfloat16", "int8")


def test_mode_and_vendor_are_the_loaded_columns():
    assert ml.numeric_mode() == COLUMN["numeric_mode"]
    assert ml.vendor() == COLUMN["vendor"]
    # set_numeric_mode(None) keeps the default and returns it: this library's own mode
    assert ml.set_numeric_mode(None) == COLUMN["numeric_mode"]


def test_runtime_report_agrees_with_the_public_functions():
    report = ml.runtime_report()
    assert isinstance(report, dict)
    assert report["vendor"] == ml.vendor()
    assert report["numeric_mode"] == ml.numeric_mode()
    assert report["default_mode"] == ml.numeric_mode()
    assert report["gpu_arch"] == ml.gpu_arch()
    assert report["gpu_arch_how"] == ml.gpu_arch_how()
    assert report["cpu_only"] is (COLUMN["vendor"] == "cpu")
    assert report["fallbacks"] == [], "the frozen fallback list is empty"
    # a fresh object per call: changing one answer does not change the next
    report["vendor"] = "changed"
    assert ml.runtime_report()["vendor"] == ml.vendor()


def test_gpu_arch_names_the_target_of_a_gpu_library():
    if COLUMN["vendor"] in ("cpu", "metal"):
        assert ml.gpu_arch() is None
    elif COLUMN["vendor"] == "cuda":
        assert ml.gpu_arch().startswith("sm_")
        assert ml.gpu_arch() in ml.gpu_arch_how()
    else:
        assert ml.gpu_arch().startswith("gfx")
        assert ml.gpu_arch() in ml.gpu_arch_how()


def _one_word(value):
    """A TEXT answer as its one str (the core may answer a rank-0 field, one str, or one element of a list)."""
    if isinstance(value, str):
        return value
    words = list(value)
    assert len(words) == 1, words
    return str(words[0])


def test_training_functions_report_the_library():
    assert _one_word(ml.training.numeric_mode_used()) == ml.numeric_mode()
    assert _one_word(ml.training.vendor_used()) == ml.vendor()


def test_numeric_profiles_lists_the_registered_profiles():
    profiles = ml.numeric_profiles()
    assert [p["name"] for p in profiles] == PROFILES
    assert [p["name"] for p in profiles if p["default"]] == [INFERENCE_DEFAULT]
    assert [p["name"] for p in profiles if p["training_default"]] == [TRAINING_DEFAULT]


def test_set_numeric_profile_returns_the_previous_and_reads_back():
    before = ml.numeric_profile()
    assert before in PROFILES
    other = PROFILES[0] if before != PROFILES[0] else PROFILES[1]
    try:
        assert ml.set_numeric_profile(other) == before
        assert ml.numeric_profile() == other
    finally:
        ml.set_numeric_profile(before)
    assert ml.numeric_profile() == before
    with pytest.raises(Exception, match="not a registered numeric profile|is not offered"):
        ml.set_numeric_profile("int8_v1")
    assert ml.numeric_profile() == before, "a refused profile changed the default"


def test_numeric_profile_measured_is_only_what_was_measured():
    assert ml.numeric_profile_measured("fp32_v1") == {}
    assert ml.numeric_profile_measured(INFERENCE_DEFAULT, "cpu") is None


def test_formats_are_exactly_what_pack_accepts():
    assert tuple(ml.lowbit.FORMATS) == FORMATS
    np = pytest.importorskip("numpy")
    w = np.asarray([[1.0, 2.0], [0.5, -0.25]], dtype=np.float32)
    for fmt in FORMATS:
        # each listed format packs (the packed words themselves: the conformance cases and checks/native_tests/
        # oracle_lowbit.mojo)
        assert ml.lowbit.pack({"w": w}, fmt).weights is not None, fmt
    assert _one_word(ml.lowbit.format_of({"w": w})) == "float32", "nothing packed reads as float32"
    assert not np.asarray(ml.lowbit.is_packed(w)).reshape(-1)[0],"a plain float32 array is not a packed weight"
    with pytest.raises(Exception):
        ml.lowbit.pack({"w": w}, "float16")
