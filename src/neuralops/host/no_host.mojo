# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The neural-operator family on the host column (lane nf-neural-ops, 2026-12-01): the program of
neuralops/no_plan.mojo, step by step, every element of a step through neuralops/no_body.mojo `no_step_point`,
split across the host's cores in fixed chunks of NO_HOST_CHUNK elements. A step's words do not depend on the split
at all (each element reads only earlier steps' buffers and writes only its own words). The device column is
neuralops/device/no_device.mojo: the same steps, the same body, the same words.

The loop over the steps is the program's driver loop (step s + 1 reads step s); everything inside a step is
parallel. The FFT steps call the FFT family's host pass (x_fft/host/fft_host.mojo `fft_host_pass`, its tables in
that family's process store, a SharedSlot found by name: this binary and the FFT family's share one store safely).

The sabotage arm (-D MOJOLEARN_HOST_SABOTAGE=1, the host gate's negative control) negates the first word of the
first output after every program.
"""
from std.sys.compile import is_defined
from core.host_parallel import host_parallelize
from core.hostptr import f32_ptr, i32_ptr
from x_fft.fft_plan import FftPass
from x_fft.host.fft_host import fft_host_pass
from neuralops.no_body import (
    NoPtr, NoIPtr, no_step_point, no_count, NO_FFT, NO_FFT_FORWARD, NO_FFT_INVERSE,
)
from neuralops.no_plan import NoProgram, NO_BUF_SCRATCH, NO_BUF_INPUT, NO_BUF_OUTPUT

comptime NO_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()

#: Elements per host task (a size rule, not a machine rule).
comptime NO_HOST_CHUNK = 1024


def no_chunks(total: Int) -> Int:
    return (total + NO_HOST_CHUNK - 1) // NO_HOST_CHUNK


def _fp(addr: Int) raises -> NoPtr:
    return f32_ptr(addr).unsafe_origin_cast[MutAnyOrigin]()


def _ip(addr: Int) raises -> NoIPtr:
    return i32_ptr(addr).unsafe_origin_cast[MutAnyOrigin]()


def _zero(dst: NoPtr, n: Int):
    def task(c: Int) {imm dst, imm n}:
        var hi = min(n, (c + 1) * NO_HOST_CHUNK)
        for i in range(c * NO_HOST_CHUNK, hi):  # the task's words
            dst[unsafe_offset=i] = Float32(0)

    host_parallelize(task, no_chunks(n), n)


def _fft_pass(kind: Int, axis: Int, length: Int) -> FftPass:
    """One axis's pass: forward (no scale), inverse scaled 1 / length (numpy's "backward" norm, the scale word made
    by the FFT family's rule), or inverse unscaled. The device column builds the same pass
    (neuralops/device/no_device.mojo)."""
    var inverse = kind != NO_FFT_FORWARD
    var scale = Float32(1)
    var scaled = False
    if kind == NO_FFT_INVERSE and length > 1:
        scale = Float32(Float64(1) / Float64(length))
        scaled = True
    return FftPass(axis, length, length, inverse, False, scale, scaled)


def _host_fft(src: NoPtr, tmp: NoPtr, dst: NoPtr, lines: Int, length: Int, kind: Int, rows: Int) raises:
    """The complex DFT of `lines` lines of `length` points (rows == 0), src into dst; or of `lines` planes of
    (rows, length): the last axis from src into tmp, then the rows from tmp into dst."""
    if rows == 0:
        var dims: List[Int] = [lines, length]
        fft_host_pass(src, False, dims, _fft_pass(kind, 1, length), False, False, False, dst)
        return
    var dims2: List[Int] = [lines, rows, length]
    fft_host_pass(src, False, dims2, _fft_pass(kind, 2, length), False, False, False, tmp)
    fft_host_pass(tmp, False, dims2, _fft_pass(kind, 1, rows), False, False, False, dst)


def no_run_host(p: NoProgram) raises:
    """RUN on the host: the program's buffers (scratch made here, zero filled; outputs zero filled in place), then
    its steps in order."""
    var nf = len(p.f_len)
    var store = List[List[Float32]]()
    var addr = List[Int]()
    for b in range(nf):  # driver-loop: over the program's buffers
        if p.f_kind[b] == NO_BUF_SCRATCH:
            store.append(List[Float32](length=p.f_len[b], fill=Float32(0)))
            addr.append(Int(store[len(store) - 1].unsafe_ptr()))
        else:
            addr.append(p.f_addr[b])
            if p.f_kind[b] == NO_BUF_OUTPUT:
                _zero(_fp(p.f_addr[b]), p.f_len[b])
    var istore = List[List[Int32]]()
    var iaddr = List[Int]()
    for b in range(len(p.i_len)):  # driver-loop: over the program's int buffers
        if p.i_kind[b] == NO_BUF_SCRATCH:
            istore.append(List[Int32](length=p.i_len[b], fill=Int32(0)))
            iaddr.append(Int(istore[len(istore) - 1].unsafe_ptr()))
        else:
            iaddr.append(p.i_addr[b])
    # the word a step's unused slot points at (never read: no body reads a slot its code does not name)
    var dummy_f = List[Float32](length=1, fill=Float32(0))
    var dummy_i = List[Int32](length=1, fill=Int32(0))
    var df = Int(dummy_f.unsafe_ptr())
    var di = Int(dummy_i.unsafe_ptr())
    # audit-e-neural: the step's address lists made once a run and refilled a step (they were two heap lists a step)
    var fa = List[Int](length=5, fill=0)
    var qa = List[Int](length=4, fill=0)
    for s in range(p.step_count()):  # driver-loop: over the program's steps (step s + 1 reads step s)
        var op = p.step_word(s, 0)
        for k in range(5):  # driver-loop: over the step's buffer slots
            var b = p.step_word(s, 1 + k)
            fa[k] = addr[b] if b >= 0 else df
        for k in range(4):  # driver-loop: over the step's int buffer slots
            var b = p.step_word(s, 6 + k)
            qa[k] = iaddr[b] if b >= 0 else di
        var q0 = _ip(qa[0])
        var q1 = _ip(qa[1])
        var q2 = _ip(qa[2])
        var q3 = _ip(qa[3])
        var n0 = p.step_word(s, 10)
        var n1 = p.step_word(s, 11)
        var n2 = p.step_word(s, 12)
        var n3 = p.step_word(s, 13)
        var n4 = p.step_word(s, 14)
        var n5 = p.step_word(s, 15)
        var n6 = p.step_word(s, 16)
        var n7 = p.step_word(s, 17)
        var c0 = p.step_coef(s, 18)
        var c1 = p.step_coef(s, 19)
        var f0 = _fp(fa[0])
        var f1 = _fp(fa[1])
        var f2 = _fp(fa[2])
        var f3 = _fp(fa[3])
        var f4 = _fp(fa[4])
        if op == NO_FFT:
            _host_fft(f0, f1, f2, n0, n1, n2, n3)
            continue
        var count = no_count(op, n0, n1, n2, n3, n4, n5, n6)

        def task(c: Int) {imm op, imm f0, imm f1, imm f2, imm f3, imm f4, imm q0, imm q1, imm q2, imm q3, imm n0,
                          imm n1, imm n2, imm n3, imm n4, imm n5, imm n6, imm n7, imm c0, imm c1, imm count}:
            var hi = min(count, (c + 1) * NO_HOST_CHUNK)
            for i in range(c * NO_HOST_CHUNK, hi):  # the task's elements
                no_step_point(op, i, f0, f1, f2, f3, f4, q0, q1, q2, q3, n0, n1, n2, n3, n4, n5, n6, n7, c0, c1)

        host_parallelize(task, no_chunks(count), 256 * count)
    comptime if NO_HOST_SABOTAGE:
        for b in range(nf):  # driver-loop: the first output
            if p.f_kind[b] == NO_BUF_OUTPUT:
                var o = _fp(p.f_addr[b])
                o[unsafe_offset=0] = -o[unsafe_offset=0]
                break
    _ = len(store)
    _ = len(istore)
    _ = len(dummy_f)
    _ = len(dummy_i)
