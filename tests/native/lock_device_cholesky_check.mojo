# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# LINKED (lane w40-heavy-import, 2026-12-12): was checks/native_tests/lock_device_cholesky_check.mojo, which compiled the
# whole member route in; the case is native.lock_device_threads' over the built C library, same case and assertions.
"""Cholesky runs on several threads at once with no process lock (lane lock-device, 2026-12-09: MEMBER_GIL_FREE, was
MEMBER_GIL_DOOR; case added by lane lock-audit-b, 2026-12-10): fit(A) on an 8 x 8 symmetric positive definite float32
A (M^T M + 8 I from the harness's generator) and solve(B) on an 8 x 2 B (dst 8 x 2 float32), 8 units on two seeds
across the host cores, each on its own state and equal to the single-thread run, words and digest
(tests/native/lock_device_threads.mojo `lock_device_explicit_case`). Reaches the store, the linalg record's leased call (or the GP
table's), the kept pinned download stage (cholesky/estimator.mojo CHOL_STAGE) and the device pools."""
from std.testing import TestSuite
from mojo_api.capi_extern import MEMBER_OP_PREDICT, MEMBER_F32
from native.lock_device_threads import (
    LockDeviceCase, Y_NONE, ExplicitCase, ExplicitInputs, lock_device_explicit_case, lcg_words,
)

comptime _N = 8
comptime _RHS = 2


def _spd(seed: Int) -> List[Float32]:
    """M^T M + n I for an n x n M in [-1, 1): symmetric word for word (each pair written from one sum)."""
    var m = lcg_words(seed, _N * _N, Float32(-1.0), Float32(2.0))
    var a = List[Float32](length=_N * _N, fill=Float32(0.0))
    for i in range(_N):  # small-loop: the fixed 8 x 8 test matrix
        for j in range(i + 1):  # small-loop: its lower triangle
            var s = Float64(0.0)
            for k in range(_N):  # small-loop: one inner product of eight terms
                s += Float64(m[k * _N + i]) * Float64(m[k * _N + j])
            if i == j:
                s += Float64(_N)
            a[i * _N + j] = Float32(s)
            a[j * _N + i] = Float32(s)
    return a^


def _inputs(seed: Int) -> ExplicitInputs:
    var inp = ExplicitInputs()
    inp.fit_x = _spd(seed)
    inp.fit_x_rows = _N
    inp.fit_x_cols = _N
    inp.ask_x = lcg_words(seed + 5, _N * _RHS, Float32(-1.0), Float32(2.0))
    inp.ask_x_rows = _N
    inp.ask_x_cols = _RHS
    inp.dst_rows = _N
    return inp^


def test_cholesky_threads() raises:
    var base = LockDeviceCase(String("Cholesky"), MEMBER_OP_PREDICT, _RHS, MEMBER_F32, Y_NONE)
    lock_device_explicit_case(ExplicitCase(base^, _inputs(0), _inputs(1)))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
