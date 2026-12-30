# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One step of an orthogonal basis (x_decomp/orth_step_cells.mojo) by what defines it, judged here in float64: the rows made
from hashed vectors are of length 1 and orthogonal, each length is the vector's own less its part in the rows before it,
and a vector inside their span has the exact length 0 and leaves a zero row. Vectors of 300 elements (one group of partial
sums), of 16,384 (the longest with one) and of 32,773 (three groups, the last of one short partial sum: the launches that
fold). A CPU build runs the host's column; a GPU build runs both and compares every word."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from std.math import sqrt
from x_decomp.cells import F32Ptr
from x_decomp.lanczos_step import lz_break_word
from x_decomp.orth_step_cells import OS_RUN, OrthStep, os_scratch_words
from x_decomp.orth_step_host import orth_step_host

comptime ROWS = 5
#: the state: five lengths, then the largest before each step and after the last
comptime STATE = 2 * ROWS + 1


def _words(v: List[Float32]) -> F32Ptr:
    """A list's words; the caller names the list again after the call that takes them."""
    return F32Ptr(unsafe_from_address=Int(v.unsafe_ptr()))


def _given(n: Int, row: Int) -> List[Float32]:
    """The vector of step `row`: hashed words, and for the last step a sum of the first two."""
    var v = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        if row < ROWS - 1:
            v[i] = lz_break_word(UInt64(row + 1), i)
        else:
            v[i] = Float32(2.0) * lz_break_word(UInt64(1), i) + lz_break_word(UInt64(2), i)
    return v^


def _step(n: Int, row: Int) -> OrthStep:
    return OrthStep(n, row, row, row, ROWS + row, Float32(0.0) if row == 0 else Float32(-1.0))


def _host(n: Int, mut basis: List[Float32], mut state: List[Float32]) raises:
    basis = List[Float32](length=ROWS * n, fill=Float32(0.0))
    state = List[Float32](length=STATE, fill=Float32(0.0))
    var held = List[Float32](length=n, fill=Float32(0.0))
    var room = List[Float32](length=os_scratch_words(n, ROWS), fill=Float32(0.0))
    for row in range(ROWS):
        var v = _given(n, row)
        orth_step_host(_words(v), _words(basis), _words(state), _words(held), _words(room), _step(n, row))
        _ = len(v)  # read through its address above
        for i in range(n):
            require(held[i] == basis[row * n + i], "the vector beside the row is another at " + String(i))
    _ = len(room)  # likewise


def _dot(x: List[Float32], a: Int, y: List[Float32], b: Int, n: Int) -> Float64:
    var sum = 0.0
    for i in range(n):
        sum += Float64(x[a * n + i]) * Float64(y[b * n + i])
    return sum


def _judged(n: Int, basis: List[Float32], state: List[Float32]) raises:
    for a in range(ROWS - 1):
        for b in range(a + 1):
            var got = _dot(basis, a, basis, b, n)
            require(abs(got - (1.0 if a == b else 0.0)) <= 2e-6, "rows " + String(a) + " and " + String(b) + " of " + String(n)
                + " elements have the product " + String(got))
        # |v|^2 less the squares of its parts in the rows before it (orthonormal to 2e-6)
        var v = _given(n, a)
        var square = _dot(v, 0, v, 0, n)
        for b in range(a):
            var part = _dot(v, 0, basis, b, n)
            square -= part * part
        require(abs(Float64(state[a]) - sqrt(square)) <= 1e-5 * sqrt(square), "the length of vector " + String(a) + " is "
            + String(state[a]))
        require(state[ROWS + a + 1] >= state[a] and state[ROWS + a + 1] >= state[ROWS + a] * Float32(1 if a > 0 else 0),
                "the largest length fell")
    require(state[ROWS - 1] == Float32(0.0), "a vector inside the span has the length " + String(state[ROWS - 1]))
    for i in range(n):
        require(basis[(ROWS - 1) * n + i] == Float32(0.0), "and leaves a row that is not zero")


def _device_agrees(n: Int, basis: List[Float32], state: List[Float32], most: Int) raises:
    """`most`: the groups a block adds up itself (`dev_orth_step_run`)."""
    comptime if not CPU_COLUMN_BUILD:
        from x_decomp.orth_step_device import dev_orth_step_run
        from x_decomp.resident import dev_download_run, dev_upload_run, pool_alloc, pool_free
        var iv = pool_alloc(n)
        var ib = pool_alloc(ROWS * n)
        var it = pool_alloc(STATE)
        var ih = pool_alloc(n)
        var ir = pool_alloc(os_scratch_words(n, ROWS))
        for row in range(ROWS):
            var v = _given(n, row)
            _ = dev_upload_run(iv, _words(v), n)
            _ = len(v)  # read through its address above
            dev_orth_step_run(iv, ib, it, ih, ir, STATE, _step(n, row), most)
        var got = List[Float32](length=ROWS * n, fill=Float32(-1.0))
        var said = List[Float32](length=STATE, fill=Float32(-1.0))
        _ = dev_download_run(ib, _words(got), ROWS * n)
        _ = dev_download_run(it, _words(said), STATE)
        for i in range(ROWS * n):
            require(got[i].to_bits() == basis[i].to_bits(), "the device's basis differs at " + String(i) + " of rows of "
                + String(n))
        for i in range(ROWS):
            require(said[i].to_bits() == state[i].to_bits(), "the device's length " + String(i) + " differs")
            require(said[ROWS + i + 1].to_bits() == state[ROWS + i + 1].to_bits(), "the device's largest length differs")
        pool_free(ir)
        pool_free(ih)
        pool_free(it)
        pool_free(ib)
        pool_free(iv)


def _checked(n: Int, totals: Bool = False) raises:
    var basis = List[Float32]()
    var state = List[Float32]()
    _host(n, basis, state)
    _judged(n, basis, state)
    _device_agrees(n, basis, state, OS_RUN)
    if totals:  # the launch that adds the groups up once, which a vector past OS_RUN^3 elements takes
        _device_agrees(n, basis, state, 2)


def test_a_vector_of_one_group() raises:
    _checked(300)
    _checked(16384)


def test_a_vector_of_three_groups() raises:
    _checked(32773, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
