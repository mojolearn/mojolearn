# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The neural blocks against their pinned reference fixtures (lane oracle-G2c, 2026-12-04).

Four public names, one file each under checks/oracle_fixtures/blocks/ (written once, offline, by
tools/oracle/gen_blocks.py from torch float64: transcriptions of the Hugging Face modules, and torch.nn.Sequential
with torch.optim; each file names its reference and version): `TransformerBlock`, `Mamba1Block`, `Mamba2Block`,
`Sequential`.

The cases call the host bodies the CPU bindings run with the GIL released:
  - TransformerBlock: transformer/transformer_host_binding_impl.mojo `_run_forward` (stateless: a zero cache of
    capacity L, not written back; carried: two calls on one cache of capacity L, the second at the first's token
    count) and `_backward_run`, with the addresses `transformer_host_block.mojo` passes (x, nine weights, k / v
    caches, y, eleven absent option addresses; backward: x, nine weights, dy, ten gradients).
  - Mamba1Block / Mamba2Block: mamba/host/mamba_host_shell_impl.mojo `_mamba1_run` / `_mamba2_run` (the per-call
    state body: x, the weights, the state pieces, y, the reports) and `_mamba1_backward_run` /
    `_mamba2_backward_run` (x, the weights, dy, the gradients).
  - Sequential: the description, predict and fit words the Sequential door sends, through
    training_sequential_common.mojo `SeqModel` (autograd/model.mojo model_predict, autograd/model_execution.mojo
    model_fit_native) on a HostExec; a fit starts from the planted parameters as a resumed fit with zero optimizer
    state, one full batch a step, no shuffle.
The files are independent units across the host cores (`check_cases`).

    pixi run mojo run -I . checks/native_tests/oracle_blocks.mojo
"""
# oracle-invariant: mojolearn.TransformerState mojolearn.Mamba1State mojolearn.Mamba2State
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.native_tests.oracle_fixture import (
    OracleCase, oracle_read, oracle_index, oracle_check_out, oracle_refused, oracle_answered, widen,
)
from transformer.block_options import BlockOptions
from transformer.transformer_host_binding_impl import _backward_run, _run_forward
from mamba.host.mamba_host_shell_impl import _mamba1_run, _mamba1_backward_run, _mamba2_run, _mamba2_backward_run
from mamba.checks.mamba2_fixture import M2_CHUNK_SIZE, M2_D_CONV, M2_D_STATE, M2_HEADDIM
from std.memory import bitcast
from autograd.fit_state_words import FIT_STATE_WORDS, FS_BEST, FS_MU, FS_NPARAMS, FS_OPT, FS_PW1, FS_PW2, FS_VALID
from autograd.model_description import (
    LOSS_MSE, TARGET_DENSE, OUT_RAW,
)
from sequence.exec import HostExec
from checks.native_tests.training_sequential_common import SeqModel, L_RELU, L_TANH, L_SIGMOID

#: One file per public name of the family.
comptime BLOCKS_ORACLE_FILES = 4
#: The Mamba-1 conv window and state widths (d_conv 4, d_state 16).
comptime _M1_CONV = 4
comptime _M1_STATE = 16


def _zeros(n: Int) -> List[Float32]:
    return List[Float32](length=max(n, 1), fill=Float32(0))


def _tokens(x: List[Float32], b: Int, l_all: Int, dm: Int, first: Int, count: Int) -> List[Float32]:
    """x[:, first:first + count, :] of a (B, l_all, dm) slab, contiguous."""
    var out = _zeros(b * count * dm)
    for r in range(b):  # driver-loop: over batch rows (a fixture copy)
        for t in range(count):  # driver-loop: over tokens (a fixture copy)
            for d in range(dm):  # driver-loop: over features (a fixture copy)
                out[(r * count + t) * dm + d] = x[(r * l_all + first + t) * dm + d]
    return out^


def _place(mut y: List[Float32], part: List[Float32], b: Int, l_all: Int, dm: Int, first: Int, count: Int):
    """part (B, count, dm) into tokens [first, first + count) of y (B, l_all, dm)."""
    for r in range(b):  # driver-loop: over batch rows (a fixture copy)
        for t in range(count):  # driver-loop: over tokens (a fixture copy)
            for d in range(dm):  # driver-loop: over features (a fixture copy)
                y[(r * l_all + first + t) * dm + d] = part[(r * count + t) * dm + d]


def _tf_addrs(xs: List[Float32], w: List[List[Float32]], k: List[Float32], v: List[Float32],
             ys: List[Float32]) -> List[Int]:
    """The host forward's addresses: x, the nine weights, k / v caches, y, the eleven absent option addresses."""
    var a: List[Int] = [Int(xs.unsafe_ptr())]
    for i in range(9):  # small-loop(nine weight addresses)
        a.append(Int(w[i].unsafe_ptr()))
    a.append(Int(k.unsafe_ptr()))
    a.append(Int(v.unsafe_ptr()))
    a.append(Int(ys.unsafe_ptr()))
    for _ in range(11):  # small-loop(the eleven absent option-tail addresses)
        a.append(0)
    return a^


def _m2_addrs(xs: List[Float32], w: List[List[Float32]], state: List[List[Float32]], ys: List[Float32],
              h_last: List[Float32]) -> List[Int]:
    """The Mamba-2 state body's addresses: x, the nine weights, the four state pieces (conv window, h, the open
    chunk's xBC and dt rows), y, h_last."""
    var a: List[Int] = [Int(xs.unsafe_ptr())]
    for i in range(9):  # small-loop(nine weight addresses)
        a.append(Int(w[i].unsafe_ptr()))
    for i in range(4):  # small-loop(four state pieces)
        a.append(Int(state[i].unsafe_ptr()))
    a.append(Int(ys.unsafe_ptr()))
    a.append(Int(h_last.unsafe_ptr()))
    return a^


def _transformer_fwd(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 0)
    var l = c.word("L", 0)
    var dm = c.word("DM", 0)
    var nh = c.word("NH", 0)
    var nkv = c.word("NKV", 0)
    var hd = c.word("HD", 0)
    var it = c.word("IT", 0)
    var window = c.word("WINDOW", 0)
    var l1 = c.word("L1", 0)
    var x = c.ins[0].words.copy()
    var w = List[List[Float32]]()
    for i in range(9):  # small-loop(nine weight slots)
        w.append(c.ins[1 + i].words.copy())
    var y = _zeros(b * l * dm)
    var k = _zeros(b * nkv * l * hd)
    var v = _zeros(b * nkv * l * hd)

    if l1 == 0:
        _ = _run_forward(_tf_addrs(x, w, k, v, y), b, l, dm, nh, nkv, hd, it, l, 0, window, False, BlockOptions())
    else:
        var x1 = _tokens(x, b, l, dm, 0, l1)
        var x2 = _tokens(x, b, l, dm, l1, l - l1)
        var y1 = _zeros(b * l1 * dm)
        var y2 = _zeros(b * (l - l1) * dm)
        var n = _run_forward(_tf_addrs(x1, w, k, v, y1), b, l1, dm, nh, nkv, hd, it, l, 0, window, True,
                             BlockOptions())
        require(n == l1, c.label() + ": the state holds " + String(n) + " tokens after the first call")
        n = _run_forward(_tf_addrs(x2, w, k, v, y2), b, l - l1, dm, nh, nkv, hd, it, l, n, window, True,
                         BlockOptions())
        require(n == l, c.label() + ": the state holds " + String(n) + " tokens after the second call")
        _place(y, y1, b, l, dm, 0, l1)
        _place(y, y2, b, l, dm, l1, l - l1)
        _ = x1^
        _ = x2^
    # the body read and wrote these by address
    _ = x^
    _ = w^
    _ = k^
    _ = v^
    var out = List[List[Float64]]()
    out.append(widen(y))
    return out^


def _transformer_bwd(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 0)
    var l = c.word("L", 0)
    var dm = c.word("DM", 0)
    var nh = c.word("NH", 0)
    var nkv = c.word("NKV", 0)
    var hd = c.word("HD", 0)
    var it = c.word("IT", 0)
    var x = c.ins[0].words.copy()
    var w = List[List[Float32]]()
    for i in range(9):  # small-loop(nine weight slots)
        w.append(c.ins[1 + i].words.copy())
    var dy = c.ins[10].words.copy()
    var grads = List[List[Float32]]()
    grads.append(_zeros(len(x)))
    for i in range(9):  # small-loop(nine weight gradients)
        grads.append(List[Float32](length=len(w[i]), fill=Float32(-7.0)))
    var a: List[Int] = [Int(x.unsafe_ptr())]
    for i in range(9):  # small-loop(nine weight addresses)
        a.append(Int(w[i].unsafe_ptr()))
    a.append(Int(dy.unsafe_ptr()))
    for i in range(10):  # small-loop(ten gradient addresses)
        a.append(Int(grads[i].unsafe_ptr()))
    _backward_run(a, b, l, dm, nh, nkv, hd, it, c.word("WINDOW", 0), BlockOptions())
    _ = x^
    _ = w^
    _ = dy^
    var out = List[List[Float64]]()
    for i in range(10):  # small-loop(ten gradients)
        out.append(widen(grads[i]))
    return out^


def _mamba1_fwd(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 0)
    var l = c.word("L", 0)
    var dm = c.word("DM", 0)
    var x = c.ins[0].words.copy()
    var w = List[List[Float32]]()
    for i in range(10):  # small-loop(ten weight slots)
        w.append(c.ins[1 + i].words.copy())
    var conv = c.ins[11].words.copy()
    var h = c.ins[12].words.copy()
    require(len(conv) == b * 2 * dm * _M1_CONV and len(h) == b * 2 * dm * _M1_STATE, c.label() + ": state sizes")
    var y = _zeros(b * l * dm)
    var a: List[Int] = [Int(x.unsafe_ptr())]
    for i in range(10):  # small-loop(ten weight addresses)
        a.append(Int(w[i].unsafe_ptr()))
    a.append(Int(conv.unsafe_ptr()))
    a.append(Int(h.unsafe_ptr()))
    a.append(Int(y.unsafe_ptr()))
    _mamba1_run(a, b, l, dm, 0)
    _ = x^
    _ = w^
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(conv))
    out.append(widen(h))
    return out^


def _mamba1_bwd(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 0)
    var l = c.word("L", 0)
    var dm = c.word("DM", 0)
    var x = c.ins[0].words.copy()
    var w = List[List[Float32]]()
    for i in range(10):  # small-loop(ten weight slots)
        w.append(c.ins[1 + i].words.copy())
    var dy = c.ins[11].words.copy()
    var grads = List[List[Float32]]()
    grads.append(_zeros(len(x)))
    for i in range(10):  # small-loop(ten weight gradients)
        grads.append(List[Float32](length=len(w[i]), fill=Float32(-7.0)))
    var a: List[Int] = [Int(x.unsafe_ptr())]
    for i in range(10):  # small-loop(ten weight addresses)
        a.append(Int(w[i].unsafe_ptr()))
    a.append(Int(dy.unsafe_ptr()))
    for i in range(11):  # small-loop(eleven gradient addresses)
        a.append(Int(grads[i].unsafe_ptr()))
    _mamba1_backward_run(a, b, l, dm)
    _ = x^
    _ = w^
    _ = dy^
    var out = List[List[Float64]]()
    for i in range(11):  # small-loop(eleven gradients)
        out.append(widen(grads[i]))
    return out^


def _mamba2_fwd(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 0)
    var l = c.word("L", 0)
    var dm = c.word("DM", 0)
    var l1 = c.word("L1", 0)
    var lo = Float32(c.real("DT_LO", 0.0))
    var hi = Float32(c.real("DT_HI", 0.0))
    var di = 2 * dm
    var nh = di // M2_HEADDIM
    var cd = di + 2 * M2_D_STATE
    var x = c.ins[0].words.copy()
    var w = List[List[Float32]]()
    for i in range(9):  # small-loop(nine weight slots)
        w.append(c.ins[1 + i].words.copy())
    var h_n = b * nh * M2_HEADDIM * M2_D_STATE
    var state = List[List[Float32]]()
    state.append(_zeros(b * cd * M2_D_CONV))
    state.append(_zeros(h_n))
    state.append(_zeros(b * M2_CHUNK_SIZE * cd))
    state.append(_zeros(b * M2_CHUNK_SIZE * nh))
    var h_last = _zeros(h_n)
    var y = _zeros(b * l * dm)

    if l1 == 0:
        _ = _mamba2_run(_m2_addrs(x, w, state, y, h_last), b, l, dm, 0, lo, hi)
    else:
        var x1 = _tokens(x, b, l, dm, 0, l1)
        var x2 = _tokens(x, b, l, dm, l1, l - l1)
        var y1 = _zeros(b * l1 * dm)
        var y2 = _zeros(b * (l - l1) * dm)
        var q = _mamba2_run(_m2_addrs(x1, w, state, y1, h_last), b, l1, dm, 0, lo, hi)
        _ = _mamba2_run(_m2_addrs(x2, w, state, y2, h_last), b, l - l1, dm, q, lo, hi)
        _place(y, y1, b, l, dm, 0, l1)
        _place(y, y2, b, l, dm, l1, l - l1)
        _ = x1^
        _ = x2^
    # the body read and wrote these by address
    _ = x^
    _ = w^
    _ = state^
    var out = List[List[Float64]]()
    out.append(widen(y))
    out.append(widen(h_last))
    return out^


def _mamba2_bwd(c: OracleCase) raises -> List[List[Float64]]:
    var b = c.word("B", 0)
    var l = c.word("L", 0)
    var dm = c.word("DM", 0)
    var x = c.ins[0].words.copy()
    var w = List[List[Float32]]()
    for i in range(9):  # small-loop(nine weight slots)
        w.append(c.ins[1 + i].words.copy())
    var dy = c.ins[10].words.copy()
    var grads = List[List[Float32]]()
    grads.append(_zeros(len(x)))
    for i in range(9):  # small-loop(nine weight gradients)
        grads.append(List[Float32](length=len(w[i]), fill=Float32(-7.0)))
    var a: List[Int] = [Int(x.unsafe_ptr())]
    for i in range(9):  # small-loop(nine weight addresses)
        a.append(Int(w[i].unsafe_ptr()))
    a.append(Int(dy.unsafe_ptr()))
    for i in range(10):  # small-loop(ten gradient addresses)
        a.append(Int(grads[i].unsafe_ptr()))
    _mamba2_backward_run(a, b, l, dm, Float32(c.real("DT_LO", 0.0)), Float32(c.real("DT_HI", 0.0)))
    _ = x^
    _ = w^
    _ = dy^
    var out = List[List[Float64]]()
    for i in range(10):  # small-loop(ten gradients)
        out.append(widen(grads[i]))
    return out^


def _seq_model(c: OracleCase) raises -> SeqModel:
    """linear(H) relu linear(O) (ARCH 0) or linear(H) tanh linear(O) sigmoid (ARCH 1), compiled mse."""
    var m = SeqModel()
    var arch = c.word("ARCH", 0)
    m.linear(c.word("H", 0))
    m.act(L_RELU if arch == 0 else L_TANH)
    m.linear(c.word("O", 0))
    if arch == 1:
        m.act(L_SIGMOID)
    m.compile(LOSS_MSE, "sgd" if c.word("OPT", 0) == 0 else "adam", c.real("LR", 1e-3))
    return m^


def _sequential(c: OracleCase) raises -> List[List[Float64]]:
    var rows = c.word("ROWS", 0)
    var f = c.word("F", 0)
    var m = _seq_model(c)
    var x = c.ins[0].words.copy()
    var n = m.spec(f).n_params
    require(len(c.ins[1].words) == n, c.label() + ": " + String(len(c.ins[1].words)) + " planted words for "
            + String(n) + " parameters")
    m.params = c.ins[1].words.copy()
    var ex = HostExec()
    var out = List[List[Float64]]()
    if c.op == "SEQ_PRED":
        out.append(widen(m.predict(ex, x, rows, f, OUT_RAW)))
        return out^
    # the planted parameters as a resumed fit: zero moments and counters, no earlier epochs. The state words are
    # the ones a fit of zero epochs leaves (autograd/model.mojo model_fit_state's write-back): resume refuses a
    # state whose FS_VALID, FS_OPT or FS_NPARAMS does not name this model and optimizer, so an all-zero state
    # word list is no fit at all; a fresh monitor's best is 1e308 and a fresh OptState's products are 1.0.
    m.m = List[Float32](length=n, fill=Float32(0))
    m.v = List[Float32](length=n, fill=Float32(0))
    m.w = List[Float32](length=n, fill=Float32(0))
    m.state = List[Int64](length=FIT_STATE_WORDS, fill=Int64(0))
    m.state[FS_VALID] = 1
    m.state[FS_BEST] = bitcast[DType.int64](Float64(1.0e308))
    m.state[FS_PW1] = Int64(bitcast[DType.uint32](Float32(1.0)))
    m.state[FS_PW2] = Int64(bitcast[DType.uint32](Float32(1.0)))
    m.state[FS_MU] = Int64(bitcast[DType.uint32](Float32(1.0)))
    m.state[FS_OPT] = Int64(m.opt)
    m.state[FS_NPARAMS] = Int64(n)
    m.curve = List[Float32]()
    m.n_iter = 0
    m.fitted = True
    var y = c.ins[2].words.copy()
    var epochs = c.word("EPOCHS", 1)
    _ = m.fit(ex, x, rows, f, y, c.word("O", 1), TARGET_DENSE, epochs, batch=rows, shuffle=0, seed=0, resume=True)
    out.append(widen(m.params))
    out.append(widen(m.losses()))
    _ = x^
    _ = y^
    return out^


def _run(c: OracleCase) raises -> List[List[Float64]]:
    if c.op == "SEQ_PRED" or c.op == "SEQ_FIT":
        return _sequential(c)
    if c.op == "TF_FWD":
        return _transformer_fwd(c)
    if c.op == "TF_BWD":
        return _transformer_bwd(c)
    if c.op == "M1_FWD":
        return _mamba1_fwd(c)
    if c.op == "M1_BWD":
        return _mamba1_bwd(c)
    if c.op == "M2_FWD":
        return _mamba2_fwd(c)
    if c.op == "M2_BWD":
        return _mamba2_bwd(c)
    raise Error("unknown blocks operation " + c.op)


def _run_case(c: OracleCase) raises:
    var results = List[List[Float64]]()
    try:
        results = _run(c)
    except e:
        oracle_refused(c, String(e))
        return
    oracle_answered(c)
    if len(c.outs) > len(results):
        raise Error(c.label() + ": " + String(len(c.outs)) + " output slots, the call gives " + String(len(results)))
    for o in range(len(c.outs)):  # small-loop(the case's output slots)
        oracle_check_out(c, o, results[o])


def _blocks_file(unit: Int) raises:
    var paths = oracle_index("blocks")
    var fx = oracle_read(paths[unit], "blocks")
    var failures = String("")
    for k in range(len(fx.cases)):  # driver-loop: over one endpoint's cases
        try:
            _run_case(fx.cases[k])
        except e:
            failures += "\n      " + String(e)
    if failures.byte_length() > 0:
        raise Error(fx.endpoint + " (" + fx.reference + "):" + failures)


def test_blocks_oracle() raises:
    var n = len(oracle_index("blocks"))
    require(n == BLOCKS_ORACLE_FILES, "src/checks/oracle_fixtures/blocks/INDEX lists " + String(n)
            + " files, expected " + String(BLOCKS_ORACLE_FILES) + " (one per public name)")
    check_cases("blocks oracle", n, _blocks_file)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
