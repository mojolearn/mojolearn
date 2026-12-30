# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The BatchNorm RUN half (`x_cnn/bn_run.mojo`) and the shared CNN door RUN
words (`x_cnn/door_run.mojo`), reached without Python (lane
doorsplit-cnn-xseq, 2026-11-11). One case per RUN function: literal words
and the layer's own refusal texts. The native entries the RUN calls are
covered by `xcnn_entry_table_suite.mojo`.

The cases are independent units and run across the native host worker pool.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from x_cnn.door_run import xcnn_size, xcnn_run_fill_f32
from x_cnn.bn_run import (
    BnSettings, bn_run_prep, bn_run_aux_head, bn_run_aux_count, bn_run_untracked_running, bn_run_check_channels,
    bn_run_host_dims, bn_run_check_saved, bn_run_check_nonneg, bn_run_flags, bn_run_dx_shape_check,
)

comptime XCNN_BN_RUN_CASES = 10


def _refuses(problem: Error, text: String) raises:
    require(String(problem) == text, "refusal text: got '" + String(problem) + "', expected '" + text + "'")


def run_case(unit: Int) raises:
    if unit == 0:
        require(xcnn_size([2, 3, 4]) == 24 and xcnn_size(List[Int]()) == 1, "xcnn_size")
    elif unit == 1:
        var words: List[Float32] = [1.0, 2.0, 3.0]
        xcnn_run_fill_f32(Int(words.unsafe_ptr()), 2, 7.0)
        require(words[0] == 7.0 and words[1] == 7.0 and words[2] == 3.0, "fill words")
        _ = words
    elif unit == 2:
        var p = bn_run_prep(BnSettings(4, 1e-5, True, True, 2, False, 0.0))
        require(p.batch_stats and p.counted and p.tracked == 3 and p.factor == 1.0 / 3.0, "cumulative momentum")
    elif unit == 3:
        var p = bn_run_prep(BnSettings(4, 1e-5, True, True, 0, True, 0.1))
        require(p.counted and p.tracked == 1 and p.factor == 0.1, "explicit momentum")
        var e = bn_run_prep(BnSettings(4, 1e-5, False, True, 5, True, 0.1))
        require(not e.batch_stats and not e.counted and e.tracked == 5 and e.factor == 0.0, "eval with tracking")
        var u = bn_run_prep(BnSettings(4, 1e-5, False, False, 0, True, 0.1))
        require(u.batch_stats and not u.counted, "eval without tracking")
    elif unit == 4:
        require(bn_run_aux_count(3) == 23, "aux count")
        var aux = List[Float32](length=23, fill=0.0)
        bn_run_aux_head(Int(aux.unsafe_ptr()), 1e-5, 0.25)
        require(aux[0] == Float32(1e-5) and aux[1] == 0.25 and aux[2] == 0.0, "aux head words")
        _ = aux
    elif unit == 5:
        var running = List[Float32](length=6, fill=0.0)
        bn_run_untracked_running(Int(running.unsafe_ptr()), 3)
        require(running[2] == 0.0 and running[3] == 1.0 and running[5] == 1.0, "untracked running block")
        _ = running
    elif unit == 6:
        var d = bn_run_host_dims([2, 3, 4, 5], 3)
        require(d[0] == 2 and d[1] == 3 and d[2] == 20, "NCHW dims")
        var flat = bn_run_host_dims([2, 3], 3)
        require(flat[2] == 1, "2-D input hw")
        var empty = bn_run_host_dims([0, 3, 4], 3)
        require(empty[2] == 0, "empty batch hw")
    elif unit == 7:
        try:
            _ = bn_run_host_dims([2], 3)
            require(False, "rank-one input accepted")
        except problem:
            _refuses(problem, "IndexError: tuple index out of range")
        try:
            bn_run_check_channels(4, 3)
            require(False, "channel mismatch accepted")
        except problem:
            _refuses(problem, "mojolearn: input has 4 channels, the layer 3")
    elif unit == 8:
        try:
            bn_run_check_saved([2, 3], 3)
            require(False, "rank-two saved shape accepted")
        except problem:
            _refuses(problem, "ValueError: batch normalization requires saved rank-three activation metadata")
        try:
            bn_run_check_saved([2, 4, 5], 3)
            require(False, "changed channels accepted")
        except problem:
            _refuses(problem, "ValueError: batch normalization configuration changed since forward")
        try:
            bn_run_check_nonneg(-1)
            require(False, "negative saved dimension accepted")
        except problem:
            _refuses(problem, "ValueError: batch normalization saved shape must be nonnegative")
    else:
        require(bn_run_flags(True, False, True) == 5 and bn_run_flags(False, True, False) == 2, "residency flags")
        try:
            bn_run_dx_shape_check(5, 6)
            require(False, "gradient size mismatch accepted")
        except problem:
            _refuses(problem, "ValueError: batch normalization gradient must match the saved activation size")


def test_case() raises:
    check_cases("case", XCNN_BN_RUN_CASES, run_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
