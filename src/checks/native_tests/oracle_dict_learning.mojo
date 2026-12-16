# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# oracle-invariant: mojolearn.sparse_encode
# oracle-invariant: mojolearn.SparseCoder
"""Invariants of the dictionary-learning encode and inverse (lane typed-core-L7 wave 2, 2026-12-04).

Every case runs the door's RUN (bindings/dict_learning_run.mojo: `dl_sparse_encode`, `dl_encode_run`,
`dl_split_sign`, `dl_inverse_run`, `dl_encode_budget`, `dl_batch_plan`, `dl_minibatch_iters`) on a DKit over the
host x_decomp image, built as checks/native_tests/oracle_linalg_dense.mojo builds it. The closed forms, with an
orthonormal dictionary D = I (m atoms of width m), so that the Gram is I and X D^T = X:
  - threshold: code = sign(x) * max(|x| - alpha, 0), exact (inputs and alpha are multiples of 1/4);
  - omp and lars with the nonzero budget m: code = X (least squares on I), within 1e-5 absolute, except lars on
    a row with an exact |x| tie, pinned from scikit-learn (see `_encode_identity`);
  - SparseCoder's split_sign round trip: inverse(split_sign(code)) = code @ D for any code and D, within 1e-5;
  - the budget default int(min(max(m / 10, 1), kc)), the mini-batch plan ceil(n / batch) and n_iter_
    ceil(steps / per_pass) against their integer definitions.
The cases are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_dict_learning.mojo
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.entry_table import EntryRef, entry_ref_word
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
from x_decomp.descriptor_host import x_decomp_host_v1
from x_decomp.decomp_kit_run import DKit, DK_HAS_IDN_FLAGS
from x_decomp.dict_learning_run import (
    EncodeWords, Gram, dl_sparse_encode, dl_encode_run, dl_inverse_run, dl_encode_budget, dl_batch_plan,
    dl_minibatch_iters,
)

comptime _ROWS = 5
comptime _WIDTH = 4
comptime _CASES = 5


def _host_entry() -> EntryRef:
    return EntryRef(x_decomp_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XD_OPERATION_COUNT))


def _dkit() -> DKit:
    # the host binding exports `x_decomp_idn_flags` only, as in oracle_linalg_dense.mojo
    return DKit(_host_entry(), True, False, DK_HAS_IDN_FLAGS)


def _x() -> List[Float32]:
    # _ROWS x _WIDTH, multiples of 1/4 with both signs, zeros and values below and above alpha = 0.5
    var values: List[Float32] = [1.5, -0.25, 0.0, 2.0, -1.0, 0.5, 0.75, -2.5, 0.25, -0.75, 3.0, 0.0,
                                 -0.5, 1.25, -3.25, 0.5, 2.25, 0.0, -1.75, 1.0]
    return values^


def _eye(m: Int) -> List[Float32]:
    var values = List[Float32](length=m * m, fill=Float32(0))
    for i in range(m):  # driver-loop: over the identity's diagonal (a fixture)
        values[i * m + i] = Float32(1)
    return values^


def _words(mut kit: DKit, a: Int) raises -> List[Float64]:
    var count = kit.size(a)
    var out = List[Float64](length=max(count, 1), fill=0.0)
    var src = kit.ptr(a)
    for i in range(count):  # driver-loop: over one small result's cells (a widening copy)
        out[i] = Float64(src[i])
    return out^


def _close(got: List[Float64], want: List[Float64], count: Int, tol: Float64, what: String) raises:
    require(len(got) >= count and len(want) >= count, what + ": result holds too few cells")
    for i in range(count):  # driver-loop: over one small result's cells
        var diff = got[i] - want[i]
        if diff < 0.0:
            diff = -diff
        require(diff <= tol, what + ": cell " + String(i) + " is " + String(got[i]) + ", expected " + String(want[i]))


def _encode_identity(algorithm: Int) raises:
    """sparse_encode with D = I: threshold is the soft threshold of X; omp / lars with the full budget give X."""
    var x_words = _x()
    var d_words = _eye(_WIDTH)
    var alpha = 0.5
    var kit = _dkit()
    try:
        var x = kit.borrow(Int(x_words.unsafe_ptr()), _ROWS, _WIDTH)
        var d = kit.borrow(Int(d_words.unsafe_ptr()), _WIDTH, _WIDTH)
        var words = EncodeWords(algorithm, dl_encode_budget(True, _WIDTH, _WIDTH, _WIDTH), alpha, 0, 0, False, False)
        var gram = Gram(-1)
        var code = dl_sparse_encode(kit, x, d, words, -1, gram)
        require(kit.nrows(code) == _ROWS and kit.ncols(code) == _WIDTH, "sparse_encode: code shape")
        var want = List[Float64](length=_ROWS * _WIDTH, fill=0.0)
        for i in range(_ROWS * _WIDTH):  # driver-loop: over the fixture's cells (the closed form)
            var v = Float64(x_words[i])
            if algorithm == 4:
                var mag = (v if v >= 0.0 else -v) - alpha
                want[i] = 0.0 if mag <= 0.0 else (mag if v >= 0.0 else -mag)
            else:
                want[i] = v
        if algorithm == 2:
            # Row 3 ([-0.5, 1.25, -3.25, 0.5]) holds an exact tie |x| = 0.5. scikit-learn's lar path (lars_path,
            # Gram mode) takes one tied atom per step: the step that adds the first moves the actives to their least
            # squares, and the step that adds the second moves every active again along the original signs, so the
            # code is not X there. Pinned from scikit-learn 1.9.1, sparse_encode(X, I, algorithm='lars',
            # n_nonzero_coefs=4) row 3 (nfix-reg, 2026-12-05; omp on the same row gives X): the product's lar path
            # (x_decomp/cells.mojo `lars_row`) is that path, ties to the lower atom.
            var tied: List[Float64] = [-1.0, 1.75, -3.75, 0.5]
            for j in range(_WIDTH):  # driver-loop: over the tied row's cells (a fixture)
                want[3 * _WIDTH + j] = tied[j]
        _close(_words(kit, code), want, _ROWS * _WIDTH, 0.0 if algorithm == 4 else 1e-5,
               "sparse_encode algorithm " + String(algorithm))
    finally:
        kit.close()
    _ = x_words^
    _ = d_words^


def _split_round_trip() raises:
    """SparseCoder(split_sign=True): inverse_transform(transform(X)) = code @ D, the code of the threshold encode."""
    var x_words = _x()
    # a non-orthogonal dictionary: 3 atoms of width 4
    var d_words: List[Float32] = [1.0, 0.5, 0.0, -0.25, 0.0, 1.0, 0.75, 0.5, -0.5, 0.0, 1.0, 0.25]
    var kit = _dkit()
    try:
        var x = kit.borrow(Int(x_words.unsafe_ptr()), _ROWS, _WIDTH)
        var d = kit.borrow(Int(d_words.unsafe_ptr()), 3, _WIDTH)
        var plain = EncodeWords(4, 0, 0.25, 0, 0, False, False)
        var split = EncodeWords(4, 0, 0.25, 0, 0, False, True)
        var g1 = Gram(-1)
        var code = dl_encode_run(kit, x, d, plain, g1)
        var g2 = Gram(-1)
        var halves = dl_encode_run(kit, x, d, split, g2)
        require(kit.ncols(halves) == 6, "SparseCoder split_sign: the split code holds both signs")
        var back = dl_inverse_run(kit, halves, d, True)
        var direct = dl_inverse_run(kit, code, d, False)
        _close(_words(kit, back), _words(kit, direct), _ROWS * _WIDTH, 1e-5, "SparseCoder split_sign round trip")
    finally:
        kit.close()
    _ = x_words^
    _ = d_words^


def _plans() raises:
    """The budget default and the mini-batch counts against their integer definitions."""
    for m in range(0, 40):  # driver-loop: over input widths (a fixture)
        for kc in range(1, 6):  # driver-loop: over atom counts (a fixture)
            var want = max(m // 10, 1) if m >= 10 else 1
            want = min(want, kc)
            require(dl_encode_budget(False, 0, m, kc) == want, "budget m=" + String(m) + " kc=" + String(kc))
    require(dl_encode_budget(True, 7, 100, 2) == 7, "budget: a given n_nonzero_coefs is kept")
    for n in range(1, 30):  # driver-loop: over row counts (a fixture)
        for b in range(1, 12):  # driver-loop: over batch sizes (a fixture)
            var plan = dl_batch_plan(b, n)
            require(plan.batch == min(b, n), "batch n=" + String(n) + " b=" + String(b))
            require(plan.per_pass * plan.batch >= n and (plan.per_pass - 1) * plan.batch < n,
                    "per_pass n=" + String(n) + " b=" + String(b))
    var refused = False
    try:
        _ = dl_batch_plan(0, 5)
    except:
        refused = True
    require(refused, "a zero batch is refused")
    require(dl_minibatch_iters(7, 3) == 3 and dl_minibatch_iters(6, 3) == 2 and dl_minibatch_iters(0, 3) == 0,
            "n_iter_ = ceil(steps / per_pass)")


def _case(unit: Int) raises:
    if unit == 0:
        _encode_identity(4)
    elif unit == 1:
        _encode_identity(3)
    elif unit == 2:
        _encode_identity(2)
    elif unit == 3:
        _split_round_trip()
    else:
        _plans()


def test_dict_learning_oracle() raises:
    check_cases("dict_learning invariants", _CASES, _case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
