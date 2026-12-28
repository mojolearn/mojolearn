# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP's GRAPH OF A SUPERVISED FIT, WHERE A VERIFY TEST DOES NOT READ IT, through the C functions
(tests/native/parity_b_common.mojo): of a model saved and loaded, whose file holds the texts of y
(target_metric='string'), and of the UMAP inside a fitted Pipeline. The memberships are worked by hand in the verify tests
identity.w1055.umap-target-string-pairs and identity.w1039.umap-target-categorical, whose rows and labels these are."""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, pb_attr_state, pb_container, pb_field, pb_fit, pb_fit_text_labels, pb_free, pb_load, pb_new, pb_save,
)


def _rows() -> List[Float32]:
    var x: List[Float32] = [0.0, 1.0, 3.0, 7.0]
    return x^


def _umap(target: String, weight: Float64) raises -> Int:
    var kw = Kw()
    kw.put_int(String("n_neighbors"), 3)
    kw.put_int(String("n_epochs"), 1)
    kw.put_text(String("init"), String("random"))
    kw.put_int(String("random_state"), 0)
    kw.put_text(String("target_metric"), target)
    kw.put_float(String("target_weight"), weight)
    return pb_new(String("UMAP"), kw)


def _judge(handle: Int, want: List[Float64], what: String) raises:
    var got = pb_field(pb_container(handle, String("graph_")), String("data"))
    require(len(got) == len(want), what + ": ten stored edges")
    for e in range(len(want)):  # small-loop(ten edges)
        require(abs(got[e] - want[e]) <= 5e-5, what + ": edge " + String(e) + " reads " + String(got[e]))


def test_a_saved_model_of_texts() raises:
    var labels: List[String] = ["abcdef", "abcdxf", "abcdef", "uvwxyz"]
    var want: List[Float64] = [1.0, 1.0, 1.0, 1.0, 0.65452053, 1.0, 1.0, 1.0, 0.65452053, 1.0]
    var fitted = _umap(String("string"), 0.0)
    pb_fit_text_labels(fitted, _rows(), 4, 1, labels)
    var loaded = pb_load(pb_save(fitted))
    pb_free(fitted)
    _judge(loaded, want, "a loaded model")
    pb_free(loaded)


def test_the_map_of_a_pipeline() raises:
    var names: List[String] = [String("map")]
    var texts = _umap(String("string"), 0.0)
    var kw = Kw()
    kw.put_estimators(String("steps"), names, [texts])
    var pipe = pb_new(String("Pipeline"), kw)
    var labels: List[String] = ["abcdef", "abcdxf", "abcdef", "uvwxyz"]
    pb_fit_text_labels(pipe, _rows(), 4, 1, labels)
    var step = pb_attr_state(pipe, String("named_steps"), 0)
    _judge(step, [1.0, 1.0, 1.0, 1.0, 0.65452053, 1.0, 1.0, 1.0, 0.65452053, 1.0], "a Pipeline's texts")
    pb_free(step)
    pb_free(pipe)
    pb_free(texts)


def test_the_unlabeled_rows_of_a_pipeline() raises:
    # the label -1 is an unlabeled row below a Pipeline too: 2-3 and 1-3 are multiplied by e^-1, not by e^-5
    var names: List[String] = [String("map")]
    var classes = _umap(String("categorical"), 0.5)
    var kw = Kw()
    kw.put_estimators(String("steps"), names, [classes])
    var pipe = pb_new(String("Pipeline"), kw)
    var y: List[Float32] = [0.0, 0.0, 1.0, -1.0]
    pb_fit(pipe, _rows(), 4, 1, y)
    var step = pb_attr_state(pipe, String("named_steps"), 0)
    _judge(step, [1.0, 0.02065339, 1.0, 0.02493018, 0.67427678, 0.02065339, 0.02493018, 1.0, 0.67427678, 1.0],
           "a Pipeline's unlabeled row")
    pb_free(step)
    pb_free(pipe)
    pb_free(classes)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
