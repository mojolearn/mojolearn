# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASS WORD OF A REFUSAL, AS STRINGS (capi/capi_error.mojo `capi_class_word`, `capi_error_classed`; lane w13-ci,
2026-12-12): the pure string cases lane core9 pinned (2026-12-09) and core9_check lost when it was linked
(w11-checks-capi: nothing outside src/capi may import capi, and the linked check reaches the classing only through
real refusals). Here, in the C layer's own tests (tools/ops/native_checks_report.py TESTSUITE_DIRS src/capi/tests, a
core-compiled check of the CPU column: in the `release` tier's native set and in every `affected` run whose change
reaches capi/capi_error.mojo), they are asked of the function itself, including the three texts no core refusal
produces: an empty text, "ValueError:no space" and a bare "CausalLM: ...". tests/native/core9_check.mojo still reads
the same rule through the built library's refusals.

Cost: a few short strings in memory; no fit, no device. Independent cases, run by TestSuite.
"""
from std.testing import TestSuite, assert_equal
from capi.capi_error import capi_error_classed, capi_class_word


def test_class_word_kept() raises:
    assert_equal(capi_error_classed(String("TypeError: x must be an int")), String("TypeError: x must be an int"),
                 "a TypeError text is kept")
    assert_equal(capi_error_classed(String("NotFittedError: fit first")), String("NotFittedError: fit first"),
                 "NotFittedError is a class word")
    assert_equal(capi_error_classed(String("UnsupportedModel: a.onnx")), String("UnsupportedModel: a.onnx"),
                 "UnsupportedModel is a class word")
    assert_equal(capi_class_word(String("KeyError: 'a'")), String("KeyError"), "the word read")
    # SciPy's own classes, which a caller catches by name
    assert_equal(capi_error_classed(String("FitError: no parameters")), String("FitError: no parameters"),
                 "scipy.stats' FitError is a class word")
    assert_equal(capi_error_classed(String("UNURANError: not T-concave")), String("UNURANError: not T-concave"),
                 "scipy.stats.sampling's UNURANError is a class word")
    assert_equal(capi_error_classed(String("OdrError: cannot restart")), String("OdrError: cannot restart"),
                 "scipy.odr's OdrError is a class word")
    assert_equal(capi_error_classed(String("MatReadError: no header")), String("MatReadError: no header"),
                 "scipy.io.matlab's MatReadError is a class word")
    assert_equal(capi_error_classed(String("QhullError: QH6214")), String("QhullError: QH6214"),
                 "scipy.spatial's QhullError is a class word, the last of the list")


def test_default_class_added() raises:
    assert_equal(capi_error_classed(String("C must be positive, got 0.0")),
                 String("ValueError: C must be positive, got 0.0"), "a bare text defaults to ValueError")
    assert_equal(capi_error_classed(String("Error: useless catFeature found")),
                 String("ValueError: Error: useless catFeature found"), "CatBoost's Error: is part of the message")


def test_texts_no_core_refusal_produces() raises:
    # the three core9_check lost (FOLLOWUPS 2026-12-12, from w11-checks-capi)
    assert_equal(capi_error_classed(String("")), String(""), "an empty text stays empty")
    assert_equal(capi_error_classed(String("ValueError:no space")), String("ValueError: ValueError:no space"),
                 "a word without ': ' is no class word")
    assert_equal(capi_class_word(String("ValueError:no space")), String(""), "no class word without ': '")
    assert_equal(capi_error_classed(String("CausalLM: state arithmetic profile differs")),
                 String("ValueError: CausalLM: state arithmetic profile differs"),
                 "a class name that is no exception is part of the message")
    assert_equal(capi_class_word(String("CausalLM: x")), String(""), "CausalLM is not a class word")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
