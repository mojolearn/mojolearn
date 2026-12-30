# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One Mamba-1/2/3 resident session `decode` over N tokens equals N session
`step` calls byte for byte, on a GPU column.

Per kind, two sessions open on the same weights and a zero state. The first
steps the fixture's L tokens one at a time; the second decodes them in two
calls (the first ceil(L / 2) tokens, then the rest: the second call
continues the first's state). y (B, L, d_model) of the two must be equal
word for word, then the reports (the last token's), every carried state
piece and the carried integers (Mamba-2 buf_len, Mamba-3 buf_len and
pending).

The session is the resident program mamba/impl/mamba_block_program.mojo
`MambaBlockProgram` (`decode`: x uploaded once, the step op per token on the
device, y down in one copy), what a block's `decode_session` runs on a GPU
column. A CPU column's session is the block member's loop of steps; the verify
tests identity.judged.mamba*-decode-session judge it on every column.

Fixtures: the seeded corpus cases the other Mamba checks use (Mamba-1 corpus
case 1, Mamba-2 corpus case 1, Mamba-3 coverage case; L = 4).

The kinds run one after another on the process's one device context.
"""
from std.memory import bitcast
from autograd.block_step_ops import (
    OPS_M1_STEP, OPS_M2_STEP, OPS_M3_STEP, block_state_sizes, m2_report_floats, m3_report_floats,
)
from mamba.impl.mamba_block_program import MambaBlockProgram
from mamba.checks.mamba_fixture import corpus_case, corpus_case_weights, corpus_case_x
from mamba.checks.mamba2_fixture import m2_corpus_case, m2_case_weights, m2_case_x
from checks.native_tests.mamba3_output_coverage import (
    m3_cov_addresses, m3_cov_weights, m3_cov_shape, m3_cov_x, m3_cov_token, m3_cov_zero_state,
)
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require, check_cases_serial


comptime MAMBA_DECODE_N_KINDS = 3


struct _Case(Movable):
    var kind: Int
    var b: Int
    var l: Int
    var dm: Int
    var dt_lo: Float64
    var dt_hi: Float64
    var weights: List[List[Float32]]
    var x: List[Float32]
    var state_sizes: List[Int]
    var report_sizes: List[Int]

    def __init__(out self, kind: Int) raises:
        var bb: Int
        var ll: Int
        var dm: Int
        var dt_lo = 0.0
        var dt_hi = 0.0
        var weights = List[List[Float32]]()
        var x: List[Float32]
        var state_sizes: List[Int]
        var report_sizes = List[Int]()
        if kind == 1:
            var c = corpus_case(1)
            bb = c.b
            ll = c.l
            dm = c.d_model
            var w = corpus_case_weights(1)
            weights.append(w.norm_w.copy())
            weights.append(w.w_in.copy())
            weights.append(w.conv_w.copy())
            weights.append(w.conv_b.copy())
            weights.append(w.w_x.copy())
            weights.append(w.w_dt.copy())
            weights.append(w.b_dt.copy())
            weights.append(w.a_log.copy())
            weights.append(w.d_skip.copy())
            weights.append(w.w_out.copy())
            x = corpus_case_x(1)
            var ints: List[Int] = [bb, dm]
            state_sizes = block_state_sizes(OPS_M1_STEP, ints)
        elif kind == 2:
            var c = m2_corpus_case(1)
            bb = c.b
            ll = c.l
            dm = c.d_model
            dt_lo = Float64(c.dt_lo)
            dt_hi = Float64(c.dt_hi)
            var w = m2_case_weights(1)
            weights.append(w.norm_w.copy())
            weights.append(w.w_in.copy())
            weights.append(w.conv_w.copy())
            weights.append(w.conv_b.copy())
            weights.append(w.dt_bias.copy())
            weights.append(w.a_log.copy())
            weights.append(w.d_skip.copy())
            weights.append(w.gnorm_w.copy())
            weights.append(w.w_out.copy())
            x = m2_case_x(1)
            var ints: List[Int] = [bb, dm]
            state_sizes = block_state_sizes(OPS_M2_STEP, ints)
            report_sizes.append(m2_report_floats(bb, dm))
        else:
            var shape = m3_cov_shape()
            bb = shape[0]
            ll = shape[1]
            dm = shape[2]
            weights = m3_cov_weights()
            x = m3_cov_x()
            state_sizes = List[Int]()
            var zero = m3_cov_zero_state(bb, dm)
            for i in range(len(zero)):  # small-loop(the ten Mamba-3 state pieces)
                state_sizes.append(len(zero[i]))
            report_sizes = m3_report_floats(bb, dm)
        self.kind = kind
        self.b = bb
        self.l = ll
        self.dm = dm
        self.dt_lo = dt_lo
        self.dt_hi = dt_hi
        self.weights = weights^
        self.x = x^
        self.state_sizes = state_sizes^
        self.report_sizes = report_sizes^


def _same_words(a: List[Float32], b: List[Float32], what: String) raises:
    require(len(a) == len(b), what + ": lengths differ")
    for i in range(len(a)):  # small-loop(fixture piece words compared)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            raise Error(what + ": word " + String(i) + " is " + String(a[i]) + " vs " + String(b[i]))


def _filled(n: Int) -> List[Float32]:
    """`n` floats of 0xFFFFFFFF words (an unwritten word shows as a difference)."""
    return List[Float32](length=n, fill=bitcast[DType.float32](UInt32(0xFFFFFFFF)))


def _chunk(x: List[Float32], b: Int, l: Int, dm: Int, t0: Int, t1: Int) -> List[Float32]:
    """Tokens [t0, t1) of every row: (B, t1 - t0, d_model)."""
    var out = List[Float32](capacity=b * (t1 - t0) * dm)
    for r in range(b):  # small-loop(two fixture rows)
        for i in range(t0 * dm, t1 * dm):  # small-loop(fixture tokens * d_model values)
            out.append(x[r * l * dm + i])
    return out^


def _put(mut y: List[Float32], part: List[Float32], b: Int, l: Int, dm: Int, t0: Int, t1: Int):
    """`part` (B, t1 - t0, d_model) into tokens [t0, t1) of y (B, L, d_model)."""
    var n = t1 - t0
    for r in range(b):  # small-loop(two fixture rows)
        for i in range(n * dm):  # small-loop(fixture tokens * d_model values)
            y[r * l * dm + t0 * dm + i] = part[r * n * dm + i]


def _zeros(sizes: List[Int]) -> List[List[Float32]]:
    var out = List[List[Float32]]()
    for i in range(len(sizes)):  # small-loop(at most ten pieces)
        out.append(List[Float32](length=sizes[i], fill=Float32(0.0)))
    return out^


def _poisoned(sizes: List[Int]) -> List[List[Float32]]:
    var out = List[List[Float32]]()
    for i in range(len(sizes)):  # small-loop(at most four reports)
        out.append(_filled(sizes[i]))
    return out^


def _same_pieces(a: List[List[Float32]], b: List[List[Float32]], what: String) raises:
    require(len(a) == len(b), what + ": piece counts differ")
    for k in range(len(a)):  # small-loop(at most ten pieces)
        _same_words(a[k], b[k], what + " piece " + String(k))


def _same_ints(a: List[Int], b: List[Int], what: String) raises:
    require(len(a) == len(b), what + ": carried integer counts differ")
    for k in range(len(a)):  # small-loop(at most two carried integers)
        require(a[k] == b[k], what + ": carried integer " + String(k) + " is " + String(a[k])
                + " vs " + String(b[k]))


def _code(kind: Int) -> Int:
    if kind == 1:
        return OPS_M1_STEP
    if kind == 2:
        return OPS_M2_STEP
    return OPS_M3_STEP


def run_kind_gpu(kind: Int) raises:
    var c = _Case(kind)
    var name = "Mamba" + String(kind) + " resident session decode"
    var b = c.b
    var l = c.l
    var dm = c.dm
    var split = (l + 1) // 2
    var code = _code(kind)
    var fs = List[Float32]()
    if kind == 2:
        fs.append(Float32(c.dt_lo))
        fs.append(Float32(c.dt_hi))
    var waddr = m3_cov_addresses(c.weights)
    var step_reports = _poisoned(c.report_sizes)
    var step_addresses = m3_cov_addresses(step_reports)
    var decode_reports = _poisoned(c.report_sizes)
    var decode_addresses = m3_cov_addresses(decode_reports)
    var want = _filled(b * l * dm)
    var got = _filled(b * l * dm)
    var step_state = _zeros(c.state_sizes)
    var decode_state = _zeros(c.state_sizes)
    var stepped = MambaBlockProgram(code, b, dm, fs, waddr)
    var decoded = MambaBlockProgram(code, b, dm, fs, waddr)
    try:
        stepped.zero_state()
        decoded.zero_state()
        var step_words = List[Int]()
        for t in range(l):  # driver-loop: over the fixture's decode tokens (each reads the state the last left)
            var token = m3_cov_token(c.x, b, l, dm, t)
            var y = _filled(b * dm)
            step_words = stepped.step(Int(token.unsafe_ptr()), Int(y.unsafe_ptr()), step_addresses)
            _put(want, y, b, l, dm, t, t + 1)
            _ = token^
            _ = y^
        var decode_words = List[Int]()
        var bounds: List[Int] = [0, split, l]
        for k in range(2):  # driver-loop: over the two decode calls (the second continues the first's state)
            var x = _chunk(c.x, b, l, dm, bounds[k], bounds[k + 1])
            var y = _filled(b * (bounds[k + 1] - bounds[k]) * dm)
            decode_words = decoded.decode(Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), bounds[k + 1] - bounds[k],
                                          decode_addresses)
            _put(got, y, b, l, dm, bounds[k], bounds[k + 1])
            _ = x^
            _ = y^
        _same_ints(decode_words, step_words, name + " returned words")
        var exported_step = stepped.export_state(m3_cov_addresses(step_state))
        var exported_decode = decoded.export_state(m3_cov_addresses(decode_state))
        _same_ints(exported_decode, exported_step, name + " exported words")
        _same_words(got, want, name + " y")
        _same_pieces(decode_reports, step_reports, name + " reports")
        _same_pieces(decode_state, step_state, name + " state")
    finally:
        stepped.close()
        decoded.close()
    # the programs read the weights, x and wrote y, the reports and the state by address
    _ = waddr^
    _ = step_addresses^
    _ = step_reports^
    _ = decode_addresses^
    _ = decode_reports^
    _ = step_state^
    _ = decode_state^
    _ = c^


def test_decode_n_tokens() raises:
    # check_cases_serial runs the cases in order: kinds share the one device context (module docstring)
    def ordered_case(unit: Int) raises:
        run_kind_gpu(unit + 1)
    check_cases_serial("decode_n_tokens", MAMBA_DECODE_N_KINDS, ordered_case)


def main() raises:
    # The test by name, not discover_tests: discovery instantiates every function of the module.
    var suite = TestSuite()
    suite.test[test_decode_n_tokens]()
    suite^.run()
