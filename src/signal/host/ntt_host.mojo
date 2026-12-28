# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The exact integer convolution by transform on the host column (lane w705b; signal/ntt_body.mojo holds every unit, the
device kernels' own): each step is a run of independent units split over the cores. State: none."""
from core.host_parallel import host_parallelize
from signal.ntt_body import (
    NTT_PASS, NttPtr, NttWPtr, ntt_constants, ntt_crt_table, ntt_load_unit, ntt_pass_unit, ntt_prime_count,
    ntt_product_unit, ntt_rebuild_unit, ntt_take_unit, ntt_twiddle_unit, ntt_length_log,
)
from signal.sig_body import SigLPtr
from signal.sig_plan import SigProgram

#: Units per host task: the passes' (16 words and up to 32 butterflies each) and the one-word units.
comptime NTT_PASS_CHUNK = 512
comptime NTT_WORD_CHUNK = 4096


@always_inline
def _tasks(units: Int, chunk: Int) -> Int:
    return (units + chunk - 1) // chunk


def _passes[INVERSE: Bool](a: NttPtr, tw: NttPtr, c: NttPtr, log_len: Int) raises:
    """One transform of 2^log_len words in place, its passes one after another."""
    var done = 0
    while done < log_len:  # driver-loop: over the transform's passes
        var stages = min(NTT_PASS, log_len - done)
        var log_half = done + stages - 1 if INVERSE else log_len - 1 - done
        var units = 1 << (log_len - stages)

        def task(t: Int) {imm a, imm tw, imm c, imm log_half, imm stages, imm log_len, imm units}:
            for u in range(t * NTT_PASS_CHUNK, min(units, (t + 1) * NTT_PASS_CHUNK)):  # the task's units
                ntt_pass_unit[INVERSE](u, a, tw, c, log_half, stages, log_len)

        host_parallelize(task, _tasks(units, NTT_PASS_CHUNK), 32 * (1 << log_len))
        done += stages


def ntt_conv_host(p: SigProgram) raises:
    """convolve / correlate of two integer or bool inputs by transform (CONV's program words, p2 = 1), on the host."""
    var g = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=p.b)
    var in1 = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=p.x)
    var in2 = MutPointer[Int64, MutAnyOrigin](unsafe_from_address=p.w22)
    var y = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=p.y)
    var log_len = ntt_length_log(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p.b))
    if log_len < 0:
        raise Error("RuntimeError: x_signal: the integer transform holds at most 2^26 words")
    var length = 1 << log_len
    var roots = max(length >> 1, 1)
    var flip = p.p0 != 0
    var total = p.n_out
    var kind = p.p3
    var count = ntt_prime_count(kind)
    var line_a = List[UInt32](length=length, fill=UInt32(0))
    var line_b = List[UInt32](length=length, fill=UInt32(0))
    var line_w = List[UInt32](length=roots, fill=UInt32(0))
    var residues = List[UInt32](length=count * total, fill=UInt32(0))
    var a = NttPtr(unsafe_from_address=Int(line_a.unsafe_ptr()))
    var b = NttPtr(unsafe_from_address=Int(line_b.unsafe_ptr()))
    var tw = NttPtr(unsafe_from_address=Int(line_w.unsafe_ptr()))
    var res = NttPtr(unsafe_from_address=Int(residues.unsafe_ptr()))
    for i in range(count):  # driver-loop: over the primes (at most five), each transform split over the cores
        var words = ntt_constants(i, log_len)
        var c = NttPtr(unsafe_from_address=Int(words.unsafe_ptr()))

        def roots_task(t: Int) {imm c, imm tw, imm roots}:
            for j in range(t * NTT_WORD_CHUNK, min(roots, (t + 1) * NTT_WORD_CHUNK)):  # the task's roots
                ntt_twiddle_unit(j, c, tw)

        host_parallelize(roots_task, _tasks(roots, NTT_WORD_CHUNK), 32 * roots)

        def load_task(t: Int) {imm in1, imm in2, imm a, imm b, imm g, imm flip, imm c, imm length}:
            for j in range(t * NTT_WORD_CHUNK, min(length, (t + 1) * NTT_WORD_CHUNK)):  # the task's words
                ntt_load_unit(j, in1, a, g, 0, False, c)
                ntt_load_unit(j, in2, b, g, 1, flip, c)

        host_parallelize(load_task, _tasks(length, NTT_WORD_CHUNK), 16 * length)
        _passes[False](a, tw, c, log_len)
        _passes[False](b, tw, c, log_len)

        def product_task(t: Int) {imm a, imm b, imm c, imm length}:
            for j in range(t * NTT_WORD_CHUNK, min(length, (t + 1) * NTT_WORD_CHUNK)):  # the task's words
                ntt_product_unit(j, a, b, c)

        host_parallelize(product_task, _tasks(length, NTT_WORD_CHUNK), 16 * length)
        _passes[True](a, tw, c, log_len)
        var into = res.unsafe_offset(i * total)

        def take_task(t: Int) {imm a, imm into, imm g, imm c, imm total}:
            for o in range(t * NTT_WORD_CHUNK, min(total, (t + 1) * NTT_WORD_CHUNK)):  # the task's output words
                ntt_take_unit(o, a, into, g, c)

        host_parallelize(take_task, _tasks(total, NTT_WORD_CHUNK), 16 * total)
        _ = len(words)  # read through `c` above
    var table = ntt_crt_table(count)
    var crt = NttWPtr(unsafe_from_address=Int(table.unsafe_ptr()))

    def rebuild_task(t: Int) {imm res, imm total, imm count, imm crt, imm y, imm kind}:
        for o in range(t * NTT_WORD_CHUNK, min(total, (t + 1) * NTT_WORD_CHUNK)):  # the task's output words
            ntt_rebuild_unit(o, res, total, count, crt, y, kind)

    host_parallelize(rebuild_task, _tasks(total, NTT_WORD_CHUNK), 64 * total * count)
    _ = len(table)  # every list below was read or written through its address above
    _ = len(line_a)
    _ = len(line_b)
    _ = len(line_w)
    _ = len(residues)
