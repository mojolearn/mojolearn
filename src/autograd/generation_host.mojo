# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The HOST ARM of the generation ops (lane x56d-mamba-samba-train-and-host,
2026-11-09; autograd/generation_ops.mojo has the device bodies and the rule).

A host session (`OpsSession[HostExec]`) runs OPS_LM_PICK and OPS_LM_ALIVE
through these bodies over host storage (an FP is the floats themselves; the
int32 words are stored as float bit patterns, as on the device). The pick
runs the policy's units (transformer/generation_sampling_f32.mojo) on the
host pool, so the rows and, for few rows, the inside of a row spread over
every core; the publish is generation_ops' `lm_publish_unit` and the commit
is in row order. The unit bodies are the GPU threads' own, so the CPU
column's `CausalLM.generate` is the same captured `Program.decode` with the
same tokens as the GPUs'.

This is a HOST module: no GPU binding imports it. Generic session code
reaches it through the executor (`Exec.gen_pick`, `Exec.gen_alive`;
HostExec, sequence/exec.mojo), as the step ops' host arm
(autograd/block_step_host.mojo).
"""
from std.memory import bitcast
from sequence.ops import FP
from transformer.generation_sampling_f32 import sampling_pick_rows_host, greedy_pick_rows_host
from core.host_parallel import host_parallelize
from transformer.generation_rules import rules_append_unit, rules_host, ruled_sampling_host
from autograd.generation_ops import (
    LM_PICK_INTS, LM_PICK_SAMPLE, lm_pick_scratch_words, lm_publish_unit, lm_ruled_scratch_words,
)


@always_inline
def _hw(p: FP, i: Int) -> Int32:
    return bitcast[DType.int32](p[unsafe_offset=i])


@always_inline
def _hput(p: FP, i: Int, v: Int32):
    p[unsafe_offset=i] = bitcast[DType.float32](v)


def lm_pick_host(logits: FP, n_logits: Int, rows: FP, n_rows: Int, ints: List[Int], fs: List[Float32],
                 ids: FP) raises:
    """`lm_pick_run` on a host session (the arguments admitted by `generation_op_check`): the policy's units on
    the host pool, each row's publish, then the status commit in row order."""
    var b = ints[0]
    var v = ints[1]
    if n_logits % (b * v) != 0 or n_logits == 0:
        raise Error("ValueError: ops: lm_pick: the logits hold " + String(n_logits)
                    + " values, not a multiple of b * vocab = " + String(b * v))
    var l = n_logits // (b * v)
    if n_rows < 3 * b + 4:
        raise Error("ValueError: ops: lm_pick: the rows state holds " + String(n_rows) + " words, fewer than 3 * b + 4")
    var pad = Int32(ints[2])
    var words = lm_pick_scratch_words(b, v, ints[3])
    var keys = List[Float32](length=words[0], fill=Float32(0))
    var order = List[Float32](length=words[0], fill=Float32(0))
    var work = List[Float32](length=words[1], fill=Float32(0))
    var kp = FP(unsafe_from_address=Int(keys.unsafe_ptr()))
    var op = FP(unsafe_from_address=Int(order.unsafe_ptr()))
    var wp = FP(unsafe_from_address=Int(work.unsafe_ptr()))
    var ruled = len(ints) != LM_PICK_INTS
    var n_ruled = lm_ruled_scratch_words(b, v, ints)
    var scores = List[Float32](length=n_ruled[0], fill=Float32(0))
    var second = List[Float32](length=n_ruled[1], fill=Float32(0))
    var position = Int(_hw(rows, 3 * b + 2))
    var table = rows.unsafe_offset(ints[7]) if ruled else rows
    var seed = (UInt64(ints[6]) << 32) | UInt64(ints[5])
    if ruled:
        var cp = FP(unsafe_from_address=Int(scores.unsafe_ptr()))
        rules_host(logits, table, b, b, v, l, position, fs[2], ints[8], cp)
        if ints[3] == LM_PICK_SAMPLE:
            ruled_sampling_host(cp, b, v, fs[0], ints[4], fs[1], fs[3], fs[4], fs[5], seed, position, kp, op, wp,
                                FP(unsafe_from_address=Int(second.unsafe_ptr())))
        else:
            greedy_pick_rows_host(cp, b, 1, v, wp)
    elif ints[3] == LM_PICK_SAMPLE:
        sampling_pick_rows_host(logits, b, l, v, fs[0], ints[4], fs[1], seed, 0, position, kp, op, wp)
    else:
        greedy_pick_rows_host(logits, b, l, v, wp)

    def _publish(r: Int) {imm rows, imm ids, imm wp, imm b, imm v, imm pad}:
        lm_publish_unit(r, rows, ids, wp, b, v, pad)

    host_parallelize(_publish, b, b)
    if ruled:
        for r in range(b):  # driver-loop: over the batch rows (one id word each)
            rules_append_unit(r, table, position, ids)
    # keep the scratch alive past the last unit that reads it
    _ = len(scores)
    _ = len(second)
    _ = len(keys)
    _ = len(order)
    _ = len(work)
    _lm_status_host(rows, ids, b)


def _lm_status_host(rows: FP, ids: FP, b: Int):
    """`_lm_status_kernel` on the host: rows before the first failing row
    commit, in row order; then the summary words."""
    var n_eos = Int(_hw(rows, 3 * b + 3))
    var stop = b
    for r in range(b):  # driver-loop: over the batch rows' status words (the first failing row; b words)
        if _hw(rows, 2 * b + r) >= 0:
            stop = r
            break
    var active = Int32(0)
    for r in range(b):  # driver-loop: over the batch rows' status words (the row-order commit; b words)
        if _hw(rows, r) == 0 and r < stop:
            _hput(rows, b + r, _hw(rows, b + r) + 1)
            var pick = _hw(ids, r)
            for i in range(n_eos):  # small-loop(n_eos: the generation's eos ids): id compare, no data
                if pick == _hw(rows, 3 * b + 4 + i):
                    _hput(rows, r, Int32(1))
        if _hw(rows, r) == 0:
            active = 1
    var failed = stop < b
    _hput(rows, 3 * b, Int32(0) if failed else active)
    _hput(rows, 3 * b + 1, _hw(rows, 2 * b + stop) if failed else Int32(-1))
    _hput(rows, 3 * b + 2, _hw(rows, 3 * b + 2) + 1)


def lm_alive_host(rows: FP, n_rows: Int, b: Int, dst: FP) raises:
    """`lm_alive_run` on a host session."""
    if n_rows < 3 * b + 4:
        raise Error("ValueError: ops: lm_alive: the rows state holds " + String(n_rows) + " words, fewer than 3 * b + 4")
    dst[unsafe_offset=0] = Float32(1.0) if _hw(rows, 3 * b) != 0 else Float32(0.0)
