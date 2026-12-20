# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# LINKED (lane w22-core, 2026-12-12): was checks/native_tests/parity_c_misc_suite.mojo and its wrapper
# parity_c_misc_check.mojo, which compiled the core in; the steps are native.parity_c_common's over the built C library
# (tests/native/parity_c_common.mojo), same cases, same assertions and words.
"""TSNE THROUGH PCA, THE TOKENIZER'S VOCABULARY REFUSALS AND THE LayerNorm MODULE AT THE CORE'S BOUNDARY (lane checks-c,
2026-12-09), from old tests with no successor check (parity-audit-E, verdict MISSING): test_neural_coverage
test_tsne_fit_transform_through_pca_and_refusals, test_tokenizer_manifest
test_missing_vocabulary_refused_by_name_before_any_load and test_sequence_layers_p2
test_layer_norm_module_refuses_float64_and_wrong_trailing_shape (216b2387dc: bindings/mojolearn/tests/<file>.py).
Driven by name through checks/native_tests/parity_b_common.mojo and parity_c_common.mojo.

  check_tsne               TSNE(2, perplexity 5, init 'pca', 250 iterations, seed 0): fit_transform (30, 2) finite and
                           equal word for word to fit().embedding_
  check_bpe_refusals       BpeTokenizer() refused "needs a vocabulary; mojolearn ships none"; BpeTokenizer(ranks_file) of a
                           missing file refused "does not exist"
  check_layer_norm         LayerNorm(4).forward answers a float64 X as the float32 answer of the same values (the
                           core's one cast; the old door refused it), refuses a trailing size of 5 or 3; (2, 4)
                           float32 is answered with its shape

Light: 30 x 4 points; serial.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_free, pb_new_refusal, pb_fit, pb_fit_transform, pb_attr, has_words, f64s,
)
from native.parity_c_common import (
    Block, pc_call, pc_call_raw, kw_int, kw_text, refused_with, accepted, all_finite, same64, scratch_path, grid,
)
from mojo_api.capi_extern import MEMBER_F64


def _tsne() raises -> Int:
    var kw = kw_int("n_components", 2)
    kw.put_int("perplexity", 5)
    kw.put_text("init", "pca")
    kw.put_int("max_iter", 250)
    kw.put_int("random_state", 0)
    return pb_new(String("TSNE"), kw)


def check_tsne() raises:
    """test_neural_coverage test_tsne_fit_transform_through_pca_and_refusals."""
    var x = grid(120, 7, 13, 8)
    var a = _tsne()
    var b = _tsne()
    try:
        var embedding = pb_fit_transform(a, x, 30, 4, List[Float32](), 2)
        require(len(embedding) == 60 and all_finite(embedding), "TSNE fit_transform is not (30, 2) finite")
        pb_fit(b, x, 30, 4, List[Float32]())
        var fitted = pb_attr(b, String("embedding_"))
        require(len(fitted) == 60, "embedding_ is not (30, 2)")
        for i in range(60):  # small-loop(60 coordinates)
            require(Float64(Float32(fitted[i])) == Float64(Float32(embedding[i])),
                    "fit().embedding_ differs from fit_transform at " + String(i))
    finally:
        pb_free(a)
        pb_free(b)


def check_bpe_refusals() raises:
    """test_tokenizer_manifest test_missing_vocabulary_refused_by_name_before_any_load."""
    refused_with(pb_new_refusal(String("BpeTokenizer"), Kw()), "needs a vocabulary; mojolearn ships none",
                 "BpeTokenizer()")
    var missing = scratch_path("no-such-ranks.tsv")
    refused_with(pb_new_refusal(String("BpeTokenizer"), kw_text("ranks_file", missing)), "does not exist",
                 "BpeTokenizer(ranks_file) of a missing file")


def check_layer_norm() raises:
    """test_sequence_layers_p2 test_layer_norm_module_refuses_float64_and_wrong_trailing_shape."""
    var ln = pb_new(String("LayerNorm"), kw_int("normalized_shape", 4))
    try:
        # A float64 X is cast to float32 ONCE by the core's X admission (core/member_host_door.mojo
        # `member_host_cast`; the product's rule for every float32 surface, b8c778df19), so the old door's float64
        # refusal is superseded: the float64 answer must be the float32 answer of the same values, word for word.
        var ok = grid(8, 3, 7, 4)
        var x64 = List[Float64](length=8, fill=0.0)
        for i in range(8):  # small-loop(fixture)
            x64[i] = Float64(ok[i])
        var b0 = Block()
        var out64 = pc_call_raw(ln, String("forward"), Int(x64.unsafe_ptr()), MEMBER_F64, 2, 4, 1, 0, 0, 0, Kw(), b0)
        _ = len(x64)
        var b1 = Block()
        var out32 = pc_call(ln, String("forward"), ok, 2, 4, 1, Kw(), b1)
        require(len(out64) > 0 and len(out32) > 0 and same64(f64s(out64[0]), f64s(out32[0])),
                "LayerNorm(4).forward of a float64 X is not the float32 answer of the same values")
        var widths: List[Int] = [5, 3]
        for c in range(2):  # small-loop(2 widths)
            var x = List[Float32](length=2 * widths[c], fill=Float32(0))
            var b = Block()
            var r = String("")
            try:
                _ = pc_call(ln, String("forward"), x, 2, widths[c], 1, Kw(), b)
            except error:
                r = String(error)
            require(r.byte_length() > 0, "LayerNorm(4).forward of width " + String(widths[c]) + " was not refused")
        var b2 = Block()
        var out = pc_call(ln, String("forward"), ok, 2, 4, 1, Kw(), b2)
        require(len(out) > 0 and len(f64s(out[0])) == 8, "LayerNorm(4).forward of (2, 4) is not (2, 4)")
    finally:
        pb_free(ln)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_tsne()
        elif which == 1:
            check_bpe_refusals()
        else:
            check_layer_norm()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["tsne", "bpe_refusals", "layer_norm"]
    for k in range(len(names)):  # small-loop(3 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c misc"))


def test_tsne() raises:
    check_tsne()


def test_bpe_refusals() raises:
    check_bpe_refusals()


def test_layer_norm() raises:
    check_layer_norm()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
