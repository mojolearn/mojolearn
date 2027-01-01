# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SPECTRAL FAMILY ON THE TAPE (lane fft-2, 2026-11-29): fft, ifft, rfft and irfft over one to three axes as tape
# operations with first-order rules, so spectral layers (FourCastNet's AFNO, Fourier neural operators) train.
#
# THE TRANSFORM IS mojolearn.fft's. A tape transform is the sequence of passes `mojolearn.fft.fftn` / `ifftn` /
# `rfftn` / `irfftn` run for the same axes and lengths (numpy's pass order), each pass the steps of
# x_fft/fft_body.mojo launched through the Exec (autograd/spectral_ops.mojo): gather, the Stockham stages, Bluestein's
# pointwise product and inverse stages, scatter; even real passes at half size. The twiddles, chirps, real twiddles
# and Bluestein filter spectra are made by the host column's rule (x_fft/fft_tables.mojo `fft_tape_table`) at the
# first use of a length on an executor and kept in that executor for its life (lane fft-3, sequence/exec_kept.mojo):
# the forward, the backward and every later training step of a session or program read them with no upload. So
# the tape's words are the words `mojolearn.fft` returns on every column for the same input.
#
# COMPLEX VALUES on the tape are float32 tensors whose last axis of 2 holds (re, im), the `pairs=True` form:
#   fft, ifft   complex (..., 2) -> complex (..., 2)
#   rfft        real (...)       -> complex (..., 2), the last transformed axis keeps n // 2 + 1 terms
#   irfft       complex (..., 2) -> real (...), the last transformed axis has n points
# `axes` index the logical array (the pair axis is not counted); `s` crops or zero-pads each axis to its length.
#
# THE BACKWARD (tag 206, SpectralRules, answered from ImportRules' range after every older tag). A transform is linear, so
# its backward is passes too, run in the reverse order: WHICH ones is the FFT family's rule (x_fft/fft_rule.mojo, whose
# note has the mathematics), three numbers a pass that this module is handed and runs (`spx_adjoint_steps`): the direction, and
# the weights of the interior terms (OP_SPX_WEIGHT) before and after. No derivative of a transform is stated here (lane
# w1119: it was, and an edit of it rebuilt every library that holds a tape). A recorded node keeps its numbers in its
# saved words f0 .. f5 (`_pack_saved`), from `Tape.fft_rule`; a node of the adjoint (session codes 265 .. 268) is given its own
# by the program that holds it. Every step writes every word of its destination (zeroed_destination False). A
# second-order backward refuses the tag by name (autograd/higher_ops.mojo).
#
# Nothing here loops on the host over data: per pass, one launch per step over every line; the host loops are over
# the passes (the transformed axes) and the radix stages (the plan's structure).
from sequence.exec_trait import Exec
from sequence.ops import FP, Args
from std.math import sqrt
from std.memory import bitcast
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.rankn import ShapeN
from autograd.spectral_ops import (
    OP_SPX_GATHER, OP_SPX_STAGE, OP_SPX_POINTWISE, OP_SPX_SCATTER, OP_SPX_REAL_GATHER, OP_SPX_REAL_SCATTER,
    OP_SPX_HERM_GATHER, OP_SPX_HERM_SCATTER, OP_SPX_WEIGHT, OP_SPX_RESIZE,
)
from x_fft.fft_plan import (
    FftPass, fft_geometry, fft_radices, fft_pass_packed, FFT_SCALE_ONE, FFT_MAX_N,
    FFT_TABLE_TWIDDLE, FFT_TABLE_CHIRP, FFT_TABLE_REAL_TWIDDLE, FFT_TABLE_FILTER, FFT_TABLE_CAP_BYTES, fft_table_key,
)
from x_fft.fft_tables import fft_tape_table
from autograd.spectral_afno_rules import afno_mlp_backward, SPX_AFNO_KIND

comptime SPX_TAG = 206

comptime SPX_FFT = 0
comptime SPX_IFFT = 1
comptime SPX_RFFT = 2
comptime SPX_IRFFT = 3

#: What a saved kind of the adjoint of a transform adds to the transform's own (`spx_adjoint`; past SPX_AFNO_KIND, 4).
comptime SPX_ADJOINT = 8

comptime SPX_NORM_BACKWARD = 0
comptime SPX_NORM_ORTHO = 1
comptime SPX_NORM_FORWARD = 2

#: The most axes one tape transform names (the saved words hold three).
comptime SPX_MAX_AXES = 3

comptime _STEP_PASS = 0
comptime _STEP_WEIGHT = 1
comptime _STEP_RESIZE = 2


def spx_name(kind: Int) -> String:
    if kind == SPX_FFT:
        return "fft"
    if kind == SPX_IFFT:
        return "ifft"
    if kind == SPX_RFFT:
        return "rfft"
    return "irfft"


def _scale(norm: Int, n: Int, inverse: Bool) -> Float32:
    """The float32 scale of a length-n pass (bindings/x_fft_door.mojo `_scale_bits`, the same word): 1 / n,
    1 / sqrt(n) or 1, formed in float64 and rounded once."""
    if norm == SPX_NORM_ORTHO:
        return Float32(Float64(1) / sqrt(Float64(n)))
    if (norm == SPX_NORM_BACKWARD and inverse) or (norm == SPX_NORM_FORWARD and not inverse):
        return Float32(Float64(1) / Float64(n))
    return Float32(1)


def _pass(axis: Int, n: Int, keep: Int, inverse: Bool, herm: Bool, scale: Float32) -> FftPass:
    return FftPass(axis, n, keep, inverse, herm, scale, Int(bitcast[DType.uint32](scale)) != FFT_SCALE_ONE)


@fieldwise_init
struct SpxStep(Copyable, Movable):
    """One step of a tape transform or of its adjoint: a pass (`ps`, with its output real when `dst_real`), a
    per-term weight (`factor` on the complex axis `axis` of length `length`, transform length `n`), or a crop /
    zero-pad of axis `axis` to `length`."""
    var kind: Int
    var ps: FftPass
    var dst_real: Bool
    var axis: Int
    var length: Int
    var n: Int
    var factor: Float32


def _step_pass(ps: FftPass, dst_real: Bool) -> SpxStep:
    return SpxStep(_STEP_PASS, ps.copy(), dst_real, ps.axis, ps.keep, ps.n, Float32(1))


def _step_weight(axis: Int, length: Int, n: Int, factor: Float32) -> SpxStep:
    return SpxStep(_STEP_WEIGHT, _pass(axis, 1, 1, False, False, Float32(1)), False, axis, length, n, factor)


def _step_resize(axis: Int, length: Int) -> SpxStep:
    return SpxStep(_STEP_RESIZE, _pass(axis, 1, 1, False, False, Float32(1)), False, axis, length, 0, Float32(1))


struct SpxPlan(Movable):
    """A tape transform: its passes in numpy's order with the dims each pass reads."""
    var passes: List[FftPass]
    var before: List[List[Int]]
    var out_dims: List[Int]

    def __init__(out self):
        self.passes = List[FftPass]()
        self.before = List[List[Int]]()
        self.out_dims = List[Int]()


def spx_plan(kind: Int, norm: Int, dims: List[Int], axes: List[Int], s: List[Int]) -> SpxPlan:
    """The passes of transform `kind` over `axes` with lengths `s` of a logical array of `dims`
    (bindings/x_fft_door.mojo `_many_axes`' order)."""
    var plan = SpxPlan()
    var cur = dims.copy()
    var k = len(axes)
    var order = List[FftPass]()
    if kind == SPX_RFFT:
        order.append(_pass(axes[k - 1], s[k - 1], s[k - 1] // 2 + 1, False, False, _scale(norm, s[k - 1], False)))
        for i in range(k - 2, -1, -1):  # driver-loop: over the transformed axes, last to first
            order.append(_pass(axes[i], s[i], s[i], False, False, _scale(norm, s[i], False)))
    elif kind == SPX_IRFFT:
        for i in range(k - 1):  # driver-loop: over the transformed axes, first to last
            order.append(_pass(axes[i], s[i], s[i], True, False, _scale(norm, s[i], True)))
        order.append(_pass(axes[k - 1], s[k - 1], s[k - 1], True, True, _scale(norm, s[k - 1], True)))
    else:
        var inverse = kind == SPX_IFFT
        for i in range(k - 1, -1, -1):  # driver-loop: over the transformed axes, last to first
            order.append(_pass(axes[i], s[i], s[i], inverse, False, _scale(norm, s[i], inverse)))
    for i in range(len(order)):  # driver-loop: over the passes
        plan.before.append(cur.copy())
        cur[order[i].axis] = order[i].keep
        plan.passes.append(order[i].copy())
    plan.out_dims = cur^
    return plan^


def spx_forward_steps(kind: Int, plan: SpxPlan) -> List[SpxStep]:
    var steps = List[SpxStep]()
    var last = len(plan.passes) - 1
    for i in range(len(plan.passes)):  # driver-loop: over the passes
        steps.append(_step_pass(plan.passes[i], kind == SPX_IRFFT and i == last))
    return steps^


def spx_adjoint_steps(kind: Int, plan: SpxPlan, saved: Args) -> List[SpxStep]:
    """The steps of a backward, the passes in reverse order, by the rule's numbers in the node's saved words (module note, THE
    BACKWARD): f0 .. f2 a complex pass's (direction, weight before, weight after), f3 .. f5 those of the pass that reads or
    writes real values. A pass goes back from what it wrote to what it read, over the same length with the same scale, and the
    axis to the input's length."""
    var steps = List[SpxStep]()
    var first = 0
    var last = len(plan.passes) - 1
    for i in range(last, -1, -1):  # driver-loop: over the passes, last to first
        ref ps = plan.passes[i]
        var src_len = plan.before[i][ps.axis]
        var real_in = kind == SPX_RFFT and i == first
        var real_out = kind == SPX_IRFFT and i == last
        var real = real_in or real_out
        var turned = (saved.f3 if real else saved.f0) != Float32(0)
        var before = saved.f4 if real else saved.f1
        var after = saved.f5 if real else saved.f2
        var keep = ps.n // 2 + 1 if real_out else min(ps.n, src_len)
        if before != Float32(1):
            steps.append(_step_weight(ps.axis, ps.keep, ps.n, before))
        steps.append(_step_pass(_pass(ps.axis, ps.n, keep, ps.inverse != turned, real_in, ps.scale), real_in))
        if after != Float32(1):
            steps.append(_step_weight(ps.axis, keep, ps.n, after))
        if src_len != keep:
            steps.append(_step_resize(ps.axis, src_len))
    return steps^


# ---------------------------------------------------------------- running steps through an Exec


@always_inline
def _grid_count(dims: List[Int]) -> Int:
    var c = 1
    for i in range(len(dims)):  # driver-loop: over the array's axes
        c *= dims[i]
    return c


#: The spectral family's tag in the executor's kept-buffer keys (sequence/exec_kept.mojo), above every
#: x_fft/fft_plan.mojo `fft_table_key` word (n <= 2**30: 34 bits).
comptime SPX_KEPT_FAMILY = 1 << 40


def _kept_table[E: Exec](mut ex: E, kind: Int, n: Int, inverse: Bool, mut held: List[FP]) raises -> FP:
    """Table `kind` of length n in a buffer of this Exec (lane fft-3): made (x_fft/host/fft_host.mojo
    `fft_tape_table`, the one rule) and uploaded at its first use on this Exec, then kept for the Exec's life
    (sequence/exec_kept.mojo), so the forward, the backward and every later training step on the same session read
    it with no upload. A table past FFT_TABLE_CAP_BYTES is uploaded for its pass and freed with the pass's work
    buffers (`held`), as the columns' stores do not keep it either."""
    var key = SPX_KEPT_FAMILY | fft_table_key(kind, n, inverse)
    var addr = ex.kept_find(key)
    if addr != 0:
        return FP(unsafe_from_address=addr)
    var table = fft_tape_table(kind, n, inverse)
    var count = len(table)
    var p = ex.alloc_unfilled(count)
    ex.upload(p, FP(unsafe_from_address=Int(table.unsafe_ptr())), count)
    _ = len(table)  # the upload copies the words at once
    if 4 * count <= FFT_TABLE_CAP_BYTES:
        ex.kept_add(key, p, count)
    else:
        held.append(p)
    return p


def _stages[E: Exec](mut ex: E, a: FP, b: FP, tw: FP, batch: Int, n: Int, radices: List[Int], inverse: Bool) raises -> Bool:
    """The Stockham stages of `batch` lines of length n, starting in `a`, one launch per stage; True when the
    result ends in `b` (x_fft/device/fft_device.mojo `_device_stages`)."""
    var ns = 1
    var in_a = True
    for s in range(len(radices)):  # driver-loop: over the plan's radix stages
        var r = radices[s]
        var args = Args()
        args.p0 = a if in_a else b
        args.p1 = b if in_a else a
        args.p2 = tw
        args.i0 = n // r
        args.i1 = n
        args.i2 = r
        args.i3 = ns
        args.i4 = 1 if inverse else 0
        ex.launch[OP_SPX_STAGE](args, batch * (n // r))
        ns *= r
        in_a = not in_a
    return not in_a


def spx_pass[E: Exec](mut ex: E, src: FP, src_real: Bool, dims: List[Int], ps: FftPass,
                      dst_real: Bool, dst: FP) raises:
    """One pass through the Exec: the steps of x_fft/device/fft_device.mojo `fft_device_pass`, the same bodies, the
    same order, the same tables."""
    var packed = fft_pass_packed(ps, src_real, dst_real)
    var g = fft_geometry(dims, ps, packed)
    var rest = 1
    var radices = fft_radices(g.line_len, rest)
    var inverse = False if (packed and not ps.herm) else ps.inverse
    var held = List[FP]()
    var tw = _kept_table(ex, FFT_TABLE_TWIDDLE, g.line_len, False, held)
    var chirp = tw
    var rtw = tw
    if g.bluestein:
        chirp = _kept_table(ex, FFT_TABLE_CHIRP, g.size, inverse, held)
    if packed:
        rtw = _kept_table(ex, FFT_TABLE_REAL_TWIDDLE, ps.n, False, held)
    var words = 2 * g.batch * g.line_len
    # (no zero fill: the gather writes every cell of its line, each stage every cell of the line it writes)
    var la = ex.alloc_unfilled(words)
    var lb = ex.alloc_unfilled(words)
    held.append(la)
    held.append(lb)
    var gather_total = g.batch * g.line_len
    var blue = 1 if g.bluestein else 0
    var a = Args()
    if packed and not ps.herm:
        a.p0 = src
        a.p1 = la
        a.p2 = chirp
        a.i0 = g.src_len
        a.i1 = g.inner
        a.i2 = g.size
        a.i3 = g.line_len
        a.i4 = blue
        ex.launch[OP_SPX_REAL_GATHER](a, gather_total)
    elif packed:
        a.p0 = src
        a.p1 = la
        a.p2 = chirp
        a.p3 = rtw
        a.i0 = 1 if src_real else 0
        a.i1 = g.src_len
        a.i2 = g.inner
        a.i3 = g.size
        a.i4 = g.line_len
        a.i5 = 0
        a.i6 = blue
        ex.launch[OP_SPX_HERM_GATHER](a, gather_total)
    else:
        a.p0 = src
        a.p1 = la
        a.p2 = chirp
        a.i0 = 1 if src_real else 0
        a.i1 = g.src_len
        a.i2 = g.inner
        a.i3 = ps.n
        a.i4 = g.line_len
        a.i5 = 1 if ps.herm else 0
        a.i6 = 0
        a.i7 = blue
        ex.launch[OP_SPX_GATHER](a, gather_total)
    var result = la
    var spare = lb
    if g.bluestein:
        var spectrum = _kept_table(ex, FFT_TABLE_FILTER, g.size, inverse, held)
        if _stages(ex, la, lb, tw, g.batch, g.line_len, radices, False):
            result = lb
            spare = la
        var pw = Args()
        pw.p0 = result
        pw.p1 = spectrum
        pw.i0 = g.line_len
        ex.launch[OP_SPX_POINTWISE](pw, gather_total)
        if _stages(ex, result, spare, tw, g.batch, g.line_len, radices, True):
            result = spare
    else:
        if _stages(ex, la, lb, tw, g.batch, g.line_len, radices, inverse):
            result = lb
    var scatter_total = g.batch * ps.keep
    var inv_m = Float32(1.0) / Float32(g.line_len) if g.bluestein else Float32(1)
    var o = Args()
    o.p0 = result
    o.p1 = dst
    o.p2 = chirp
    o.f0 = inv_m
    o.f1 = ps.scale
    if packed and not ps.herm:
        o.p3 = rtw
        o.i0 = g.size
        o.i1 = g.line_len
        o.i2 = ps.keep
        o.i3 = g.inner
        o.i4 = blue
        o.i5 = 1 if ps.scaled else 0
        o.i6 = 1 if ps.inverse else 0
        ex.launch[OP_SPX_REAL_SCATTER](o, scatter_total)
    elif packed:
        o.i0 = g.line_len
        o.i1 = ps.keep
        o.i2 = g.inner
        o.i3 = blue
        o.i4 = 1 if ps.scaled else 0
        ex.launch[OP_SPX_HERM_SCATTER](o, scatter_total)
    else:
        o.i0 = g.line_len
        o.i1 = ps.keep
        o.i2 = g.inner
        o.i3 = blue
        o.i4 = 1 if ps.scaled else 0
        o.i5 = 0
        o.i6 = 1 if dst_real else 0
        ex.launch[OP_SPX_SCATTER](o, scatter_total)
    for i in range(len(held)):  # driver-loop: over this pass's buffers (its two work lines, an over-cap table)
        ex.free(held[i])


def spx_execute[E: Exec](mut ex: E, steps: List[SpxStep], src: FP, src_real: Bool,
                         dims: List[Int], dst: FP) raises:
    """The steps in order from `src` (a logical array of `dims`, real or complex) into `dst`: every intermediate in
    a buffer of the Exec, freed once the next step has read it."""
    var cur = src
    var cur_real = src_real
    var cur_dims = dims.copy()
    var temp = False
    for i in range(len(steps)):  # driver-loop: over the transform's steps (a few per transformed axis)
        ref step = steps[i]
        var last = i == len(steps) - 1
        var next_dims = cur_dims.copy()
        var next_real = cur_real
        if step.kind == _STEP_PASS:
            next_dims[step.axis] = step.ps.keep
            next_real = step.dst_real
        elif step.kind == _STEP_RESIZE:
            next_dims[step.axis] = step.length
        var words = _grid_count(next_dims) * (1 if next_real else 2)
        var target = dst if last else ex.alloc_unfilled(words)  # (each step writes its whole answer)
        if step.kind == _STEP_PASS:
            spx_pass[E](ex, cur, cur_real, cur_dims, step.ps, step.dst_real, target)
        elif step.kind == _STEP_WEIGHT:
            var inner = 1
            for d in range(step.axis + 1, len(cur_dims)):  # driver-loop: over the axes after the weighted one
                inner *= cur_dims[d]
            var a = Args()
            a.p0 = cur
            a.p1 = target
            a.i0 = step.length
            a.i1 = inner
            a.i2 = step.n
            a.f0 = step.factor
            ex.launch[OP_SPX_WEIGHT](a, _grid_count(cur_dims))
        else:
            var inner = 1 if cur_real else 2
            for d in range(step.axis + 1, len(cur_dims)):  # driver-loop: over the axes after the resized one
                inner *= cur_dims[d]
            var a = Args()
            a.p0 = cur
            a.p1 = target
            a.i0 = cur_dims[step.axis]
            a.i1 = step.length
            a.i2 = inner
            ex.launch[OP_SPX_RESIZE](a, words)
        if temp:
            ex.free(cur)
        cur = target
        cur_real = next_real
        cur_dims = next_dims^
        temp = not last


# ---------------------------------------------------------------- the saved words


#: the numbers of the FFT family's rule: three a pass, a complex pass, rfft's, irfft's (x_fft/fft_rule.mojo THE NUMBERS)
comptime SPX_RULE_WORDS = 9


def _put_rule(mut a: Args, kind: Int, rule: List[Float32]):
    """The rule's numbers for transform `kind` into a node's saved words (`spx_adjoint_steps`); a tape that was given none
    (the transform of a constant) leaves them 0, which a backward refuses."""
    if len(rule) != SPX_RULE_WORDS:
        return
    var real = 3 if kind == SPX_RFFT else (6 if kind == SPX_IRFFT else 0)
    a.f0 = rule[0]
    a.f1 = rule[1]
    a.f2 = rule[2]
    a.f3 = rule[real]
    a.f4 = rule[real + 1]
    a.f5 = rule[real + 2]


def _pack_saved(kind: Int, norm: Int, dims: List[Int], axes: List[Int], s: List[Int]) -> Args:
    """i0 kind, i1 norm, i2 rank, i3 axes count, i4..i6 axis | (length << 4), i7..i10 two dims each; f0..f5 the rule's
    numbers (`_put_rule`)."""
    var a = Args()
    a.i0 = kind
    a.i1 = norm
    a.i2 = len(dims)
    a.i3 = len(axes)
    var words = List[Int](length=4, fill=0)
    for i in range(len(dims)):  # driver-loop: over the array's axes (at most 8)
        words[i // 2] |= dims[i] << (32 * (i % 2))
    var packed = List[Int](length=3, fill=0)
    for i in range(len(axes)):  # driver-loop: over the transformed axes (at most 3)
        packed[i] = axes[i] | (s[i] << 4)
    a.i4 = packed[0]
    a.i5 = packed[1]
    a.i6 = packed[2]
    a.i7 = words[0]
    a.i8 = words[1]
    a.i9 = words[2]
    a.i10 = words[3]
    return a


def _unpack_saved(saved: Args, mut dims: List[Int], mut axes: List[Int], mut s: List[Int]):
    var words: List[Int] = [saved.i7, saved.i8, saved.i9, saved.i10]
    var packed: List[Int] = [saved.i4, saved.i5, saved.i6]
    for i in range(saved.i2):  # driver-loop: over the array's axes (at most 8)
        dims.append((words[i // 2] >> (32 * (i % 2))) & 0xFFFFFFFF)
    for i in range(saved.i3):  # driver-loop: over the transformed axes (at most 3)
        axes.append(packed[i] & 15)
        s.append(packed[i] >> 4)


# ---------------------------------------------------------------- the operation


def spx_transform[E: Exec](mut tape: Tape, mut ex: E, kind: Int, x: Tensor, axes_in: List[Int], s_in: List[Int],
                           norm: Int) raises -> Tensor:
    """Transform `kind` of x over `axes_in` (logical axes; empty: the last one, or with `s_in` the last len(s)) with
    lengths `s_in` (empty or -1 entries: the input's length; irfft's last default 2 (m - 1)), norm 0 backward,
    1 ortho, 2 forward. One custom node (tag 206)."""
    var name = spx_name(kind)
    if kind < SPX_FFT or kind > SPX_IRFFT:
        raise Error("spectral: unknown transform kind " + String(kind))
    if norm < SPX_NORM_BACKWARD or norm > SPX_NORM_FORWARD:
        raise Error('ValueError: ops: ' + name + ': norm must be "backward", "ortho" or "forward"')
    var shape = tape.shape_of(x)
    var full = shape.dims()
    var complex_in = kind != SPX_RFFT
    var dims = List[Int]()
    if complex_in:
        if len(full) < 2 or full[len(full) - 1] != 2:
            raise Error("ValueError: ops: " + name + ": the input is complex: a tensor whose last axis of 2 holds "
                        + "(re, im)")
        for i in range(len(full) - 1):  # driver-loop: over the tensor's axes
            dims.append(full[i])
    else:
        dims = full.copy()
        if len(dims) > 7:
            raise Error("ValueError: ops: rfft: the input has at most 7 axes (the result adds the pair axis)")
    var rank = len(dims)
    if rank < 1:
        raise Error("ValueError: ops: " + name + ": the input needs at least one axis")
    var axes = List[Int]()
    var s = List[Int]()
    if len(axes_in) == 0:
        var k = len(s_in) if len(s_in) > 0 else 1
        if k > rank:
            raise Error("ValueError: ops: " + name + ": s names more axes than the input has")
        for i in range(k):  # driver-loop: over the transformed axes
            axes.append(rank - k + i)
    else:
        for i in range(len(axes_in)):  # driver-loop: over the transformed axes
            var a = axes_in[i] + rank if axes_in[i] < 0 else axes_in[i]
            if a < 0 or a >= rank:
                raise Error("ValueError: ops: " + name + ": axis " + String(axes_in[i]) + " is out of range")
            for j in range(len(axes)):  # driver-loop: over the axes named before
                if axes[j] == a:
                    raise Error("ValueError: ops: " + name + ": axis " + String(axes_in[i]) + " is named twice")
            axes.append(a)
    var k = len(axes)
    if k > SPX_MAX_AXES:
        raise Error("ValueError: ops: " + name + ": at most 3 axes per transform")
    if len(s_in) > 0 and len(s_in) != k:
        raise Error("ValueError: ops: " + name + ": s and dim have different lengths")
    for i in range(k):  # driver-loop: over the transformed axes
        var n = s_in[i] if len(s_in) > 0 else -1
        if n == -1:
            n = 2 * (dims[axes[i]] - 1) if (kind == SPX_IRFFT and i == k - 1) else dims[axes[i]]
        if n < 1 or n > FFT_MAX_N:
            raise Error("ValueError: Invalid number of FFT data points (" + String(n) + ") specified.")
        s.append(n)
    var plan = spx_plan(kind, norm, dims, axes, s)
    var out_full = plan.out_dims.copy()
    if kind != SPX_IRFFT:
        out_full.append(2)
    var out_shape = ShapeN.of(out_full)
    var output = tape.reserve(ex, out_shape.count())
    var steps = spx_forward_steps(kind, plan)
    var src = tape.value_of(ex, x)
    spx_execute[E](ex, steps, src, not complex_in, dims, output)
    var saved = _pack_saved(kind, norm, dims, axes, s)
    _put_rule(saved, kind, tape.fft_rule)
    return tape.custom_nd(ex, [x], output, out_shape, SPX_TAG, saved)


def spx_adjoint[E: Exec](mut tape: Tape, mut ex: E, kind: Int, g: Tensor, dims: List[Int], axis: Int, n: Int,
                         norm: Int, rule: List[Float32]) raises -> Tensor:
    """THE DERIVATIVE of transform `kind` as an operation (lane w886): g, the gradient of the output of the length-n
    pass over logical axis `axis` of an array of `dims`, to the gradient of its input, by the very steps the tape's rule
    runs (`spx_adjoint_steps`). `rule`: the pass's three numbers (x_fft/fft_rule.mojo `fft_adjoint_pass`), which the program
    that holds the node states. The backward programs of the `fft` functions hold one per transformed axis
    (signal/rules_linear.mojo), in the order of the rule's passes, so their words are the words of a backward
    through spx_transform. It is linear: its own rule is the transform (tag 206, kind + SPX_ADJOINT)."""
    var name = spx_name(kind) + " adjoint"
    if len(rule) != 3:
        raise Error("ValueError: ops: " + name + " takes the three numbers of its pass")
    if kind < SPX_FFT or kind > SPX_IRFFT or norm < SPX_NORM_BACKWARD or norm > SPX_NORM_FORWARD:
        raise Error("ValueError: ops: " + name + ": malformed words")
    var rank = len(dims)
    if rank < 1 or rank > 7 or axis < 0 or axis >= rank or n < 1 or n > FFT_MAX_N:
        raise Error("ValueError: ops: " + name + ": malformed axis words")
    for i in range(rank):  # driver-loop: over the array's axes (at most 7)
        if dims[i] < 1:
            raise Error("ValueError: ops: " + name + ": malformed dims")
    var axes: List[Int] = [axis]
    var s: List[Int] = [n]
    var plan = spx_plan(kind, norm, dims, axes, s)
    var given = tape.shape_of(g).dims()
    var expected = plan.out_dims.copy()
    if kind != SPX_IRFFT:
        expected.append(2)
    var fits = len(given) == len(expected)
    if fits:
        for i in range(len(given)):  # driver-loop: over the tensor's axes (at most 8)
            if given[i] != expected[i]:
                fits = False
    if not fits:
        raise Error("ValueError: ops: " + name + ": the gradient has not the shape of the transform's output")
    var out_full = dims.copy()
    if kind != SPX_RFFT:
        out_full.append(2)
    var out_shape = ShapeN.of(out_full)
    var output = tape.reserve(ex, out_shape.count())
    var saved = _pack_saved(kind + SPX_ADJOINT, norm, dims, axes, s)
    saved.f0 = rule[0]
    saved.f1 = rule[1]
    saved.f2 = rule[2]
    saved.f3 = rule[0]
    saved.f4 = rule[1]
    saved.f5 = rule[2]
    var steps = spx_adjoint_steps(kind, plan, saved)
    var src = tape.value_of(ex, g)
    spx_execute(ex, steps, src, kind == SPX_IRFFT, plan.out_dims, output)
    return tape.custom_nd(ex, [g], output, out_shape, SPX_TAG, saved)


@fieldwise_init
struct SpectralRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The VJP of the tape transforms (tag 206, saved kinds 0..3): the steps the node's rule numbers say; and of
    AFNO2D's spectral MLP node (saved kind SPX_AFNO_KIND, autograd/spectral_afno_rules.mojo); and of `spx_adjoint`
    (saved kinds SPX_ADJOINT..), which is the transform."""

    @staticmethod
    def owns(tag: Int) -> Bool:
        return tag == SPX_TAG

    def supports(self, tag: Int) -> Bool:
        return tag == SPX_TAG

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # the last adjoint step writes every word of the input's gradient
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # `BackwardRules.reads` (the version counter; audit of lane w1009), from `apply` below: a transform is linear,
        # and its VJP (and the VJP of its adjoint) is a transform of the UPSTREAM alone, planned from the shape words
        # the node kept: no value, as PyTorch's fft functions save none. AFNO2D's spectral MLP node (lane w1040, from
        # afno_mlp_backward: [modes, w1, b1, w2, b2]) keeps both layers' outputs: what lies before the second layer
        # passes through w2, then the modes' gradient reads w1 and w1's the modes; w2's and the biases' read no other
        # input, and nothing reads the result
        if saved.i0 != SPX_AFNO_KIND:
            return False
        return (k == 3 and edge < 3) or (k == 1 and edge == 0) or (k == 0 and edge == 1)

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag != SPX_TAG:
            raise Error("spectral rules: unknown tag")
        if saved.i0 == SPX_AFNO_KIND:
            # AFNO2D's spectral MLP node (autograd/spectral_afno.mojo)
            afno_mlp_backward(ex, saved, upstream, inputs, gradients)
            return
        var dims = List[Int]()
        var axes = List[Int]()
        var s = List[Int]()
        _unpack_saved(saved, dims, axes, s)
        var kind = saved.i0
        if kind >= SPX_ADJOINT:
            kind -= SPX_ADJOINT
            var transform = spx_plan(kind, saved.i1, dims, axes, s)
            spx_execute(ex, spx_forward_steps(kind, transform), upstream, kind == SPX_RFFT, dims, gradients[0])
            return
        if saved.f1 == Float32(0):
            raise Error("RuntimeError: mojolearn: internal error: a Fourier transform was recorded on a tape without the numbers "
                        + "of its derivative (Tape.fft_rule)")
        var plan = spx_plan(kind, saved.i1, dims, axes, s)
        var steps = spx_adjoint_steps(kind, plan, saved)
        spx_execute(ex, steps, upstream, kind == SPX_IRFFT, plan.out_dims, gradients[0])
