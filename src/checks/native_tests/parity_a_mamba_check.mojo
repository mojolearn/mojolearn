# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Mamba-2 block on the host column: a prefix forward carried by state and one decode step equal the stateless
forward word for word; the backward of a zero cotangent is zero; a non-finite cotangent is refused by name
(audit parity-tests E, chunk 1, 2026-12-09; from e8b04101e1^ bindings/mojolearn/tests/test_cpu_training_mamba.py
`test_mamba2_state_and_step_match_the_prefill_when_built` and `test_mamba2_backward_zero_and_refusal_when_built`).
The Mamba-3 twin of case 0 is checks/native_tests/mamba3_prefix_step.mojo.

Fixture: the seeded Mamba-2 corpus case 1 (mamba/checks/mamba2_fixture.mojo: B 2, L 4, d_model 32), the case
checks/native_tests/mamba_decode_sessions.mojo steps.

  0  the per-call state body the CPU column runs (mamba/host/mamba_host_shell_impl.mojo `_mamba2_run`, the address
     layout of checks/native_tests/oracle_blocks.mojo `_mamba2_fwd`): the forward of all L tokens from a zero state
     against the carried-state forward of tokens [0, L - 1) from a zero state and one step from the state (and
     open-chunk count) it left; every y word of the step and of the prefix must equal the whole forward's.
  1  `mamba2_prefill_backward` (mamba/host/mamba2_prefill_chain.mojo, the body the host backward runs) with an
     all-zero cotangent: every gradient word (x and the nine weights) is zero.
  2  the same with +inf at flat index 6 of the cotangent: refused with "mamba2 backward: non-finite grad_output at
     flat index 6" (autograd/kernels/mamba_refusal.mojo, the host column's scan).

The three cases are independent units across the host cores (`check_cases`).
"""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from mamba.host.mamba_host_shell_impl import _mamba2_run
from mamba.host.mamba2_prefill_chain import mamba2_prefill_backward
from mamba.checks.mamba2_fixture import (
    m2_corpus_case, m2_case_weights, m2_case_x, M2_CHUNK_SIZE, M2_D_CONV, M2_D_STATE, M2_HEADDIM,
)

comptime PARITY_MAMBA_CASES = 3


def _zeros(n: Int) -> List[Float32]:
    return List[Float32](length=n, fill=Float32(0.0))


def _tokens(x: List[Float32], b: Int, l: Int, dm: Int, start: Int, count: Int) -> List[Float32]:
    """Tokens [start, start + count) of every row: (B, count, d_model)."""
    var out = List[Float32](capacity=b * count * dm)
    for row in range(b):  # small-loop(fixture rows)
        for t in range(start, start + count):  # small-loop(fixture tokens)
            for j in range(dm):  # small-loop(d_model fixture values)
                out.append(x[(row * l + t) * dm + j])
    return out^


def _zero_state(b: Int, cd: Int, nh: Int, h_n: Int) -> List[List[Float32]]:
    """The four Mamba-2 state pieces at zero: conv window, h, the open chunk's xBC and dt."""
    var s = List[List[Float32]]()
    s.append(_zeros(b * cd * M2_D_CONV))
    s.append(_zeros(h_n))
    s.append(_zeros(b * M2_CHUNK_SIZE * cd))
    s.append(_zeros(b * M2_CHUNK_SIZE * nh))
    return s^


def _addresses(x: List[Float32], weights: List[List[Float32]], state: List[List[Float32]], y: List[Float32],
               h_last: List[Float32]) -> List[Int]:
    """x, the nine weights, the four state pieces (conv window, h, open-chunk xBC, open-chunk dt), y, h_last."""
    var a: List[Int] = [Int(x.unsafe_ptr())]
    for i in range(len(weights)):  # small-loop(nine weight slots)
        a.append(Int(weights[i].unsafe_ptr()))
    for i in range(len(state)):  # small-loop(four state pieces)
        a.append(Int(state[i].unsafe_ptr()))
    a.append(Int(y.unsafe_ptr()))
    a.append(Int(h_last.unsafe_ptr()))
    return a^


def _prefix_step() raises:
    var c = m2_corpus_case(1)
    var b = c.b
    var l = c.l
    var dm = c.d_model
    require(l >= 2, "the corpus case needs at least two tokens")
    var w = m2_case_weights(1)
    var dims = w.dims.copy()
    var cd = dims.conv_dim()
    var nh = dims.nheads
    var weights = List[List[Float32]]()
    weights.append(w.norm_w.copy())
    weights.append(w.w_in.copy())
    weights.append(w.conv_w.copy())
    weights.append(w.conv_b.copy())
    weights.append(w.dt_bias.copy())
    weights.append(w.a_log.copy())
    weights.append(w.d_skip.copy())
    weights.append(w.gnorm_w.copy())
    weights.append(w.w_out.copy())
    var x = m2_case_x(1)
    var h_n = b * nh * M2_HEADDIM * M2_D_STATE
    # the whole forward of L tokens from a zero state
    var whole_state = _zero_state(b, cd, nh, h_n)
    var whole = _zeros(b * l * dm)
    var whole_h = _zeros(h_n)
    _ = _mamba2_run(_addresses(x, weights, whole_state, whole, whole_h), b, l, dm, 0, c.dt_lo, c.dt_hi)
    # the carried-state forward of L - 1 tokens, then one step from the state it left
    var state = _zero_state(b, cd, nh, h_n)
    var head = _tokens(x, b, l, dm, 0, l - 1)
    var first = _zeros(b * (l - 1) * dm)
    var first_h = _zeros(h_n)
    var q = _mamba2_run(_addresses(head, weights, state, first, first_h), b, l - 1, dm, 0, c.dt_lo, c.dt_hi)
    var last = _tokens(x, b, l, dm, l - 1, 1)
    var step = _zeros(b * dm)
    var step_h = _zeros(h_n)
    _ = _mamba2_run(_addresses(last, weights, state, step, step_h), b, 1, dm, q, c.dt_lo, c.dt_hi)
    for row in range(b):  # small-loop(fixture rows)
        for t in range(l):  # small-loop(fixture tokens)
            for j in range(dm):  # small-loop(d_model fixture values)
                var want = whole[(row * l + t) * dm + j]
                var got = first[(row * (l - 1) + t) * dm + j] if t < l - 1 else step[row * dm + j]
                if bitcast[DType.uint32](got) != bitcast[DType.uint32](want):
                    raise Error("Mamba-2 prefix + step: row " + String(row) + " token " + String(t) + " word "
                                + String(j) + " is " + String(got) + ", the whole forward's " + String(want))
    # the bodies read and wrote these by address: keep them alive past the last call
    _ = x^
    _ = head^
    _ = last^
    _ = weights^
    _ = whole_state^
    _ = state^
    _ = whole_h^
    _ = first_h^
    _ = step_h^


def _all_zero(values: List[Float32], what: String) raises:
    for i in range(len(values)):  # small-loop(one gradient's words)
        require(values[i] == Float32(0.0), what + ": word " + String(i) + " is " + String(values[i]))


def _backward_zero() raises:
    var c = m2_corpus_case(1)
    var w = m2_case_weights(1)
    var x = m2_case_x(1)
    var g = mamba2_prefill_backward(w, x, _zeros(len(x)), c.b, c.l, c.dt_lo, c.dt_hi)
    _all_zero(g.x, "grad x")
    _all_zero(g.block_norm_weight, "grad block_norm.weight")
    _all_zero(g.in_proj_weight, "grad in_proj.weight")
    _all_zero(g.conv1d_weight, "grad conv1d.weight")
    _all_zero(g.conv1d_bias, "grad conv1d.bias")
    _all_zero(g.dt_bias, "grad dt_bias")
    _all_zero(g.A_log, "grad A_log")
    _all_zero(g.D, "grad D")
    _all_zero(g.norm_weight, "grad norm.weight")
    _all_zero(g.out_proj_weight, "grad out_proj.weight")


def _backward_refusal() raises:
    var c = m2_corpus_case(1)
    var w = m2_case_weights(1)
    var x = m2_case_x(1)
    var bad = _zeros(len(x))
    bad[6] = Float32(1.0) / Float32(0.0)
    try:
        _ = mamba2_prefill_backward(w, x, bad, c.b, c.l, c.dt_lo, c.dt_hi)
        raise Error("a non-finite cotangent was accepted")
    except problem:
        require(String(problem) == "mamba2 backward: non-finite grad_output at flat index 6",
                "unexpected refusal: " + String(problem))


def mamba_case(unit: Int) raises:
    if unit == 0:
        _prefix_step()
    elif unit == 1:
        _backward_zero()
    else:
        _backward_refusal()


def test_mamba2_host_parity() raises:
    check_cases("parity_mamba", PARITY_MAMBA_CASES, mamba_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
