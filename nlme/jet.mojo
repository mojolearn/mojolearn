# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Forward derivatives over the structural parameters (lanes nlme-1, nlme-2, pmx-gaps-1).

A `JetN[K, T]` is a value with its gradient and Hessian with respect to the (at
most K) structural parameters of a catalogue model, and for a third-order
width T (`T3` at K = MK, `T3K3` at K = MK3) also its third derivatives (the
packed i <= j <= k entries, nlme/layout.mojo `h3ixk`): the closed-form PK
solutions (nlme/pk.mojo) are written once over jets, so every prediction comes
with its exact first, second and (Laplace's outer gradient only) third
derivatives. Nothing is differenced. The subject body (nlme/subject.mojo)
chains these to the etas, the log THETAs and the covariate THETAs.

THE WIDTH K (lane pmx-gaps-1) is a compile-time setting per structural model
(nlme/layout.mojo `model_width`): K = MK = 5 for the one- and two-compartment
models, K = MK3 = 7 for the three-compartment models. Every operation unrolls
over its K lanes only (`comptime for i in range(K)`), and the Hessian is held
in `HW` lanes (16 at K = 5, 32 at K = 7), so a K = 5 jet holds and computes
exactly what it did before the width existed.

`Jet = JetN[MK, 1]` is the second-order jet every pass of FO, FOCE and FOCEI
uses at width MK: its one-lane `t` is never written or read (each third-order
line sits under `comptime if T > 1`). `S` (comptime) selects whether the
Hessian is carried: the inner eta search needs first derivatives only. The
third order needs the Hessian (`T > 1` implies `S`). Lanes past the model's
parameter count stay exactly zero.

Every operation is the family's pinned float32 arithmetic (nlme/arith.mojo),
in a fixed order, so a jet has the same bits on every vendor and on the host.
"""
# THIRD ORDER IS CALLED, NOT INLINED (lane nlme-light-2, 2026-11-30). A third-order jet operation (`S and T > 1`:
# Laplace's trace pass only) unrolls K(K+1)(K+2)/6 lanes, ~1,600 to ~2,100 scalar operations for jmul / jchain at
# K = 7, 8; inlined at every one of its ~670 sites per Laplace unit (K = 8) it made the four Laplace compile units run past
# the runner's 50-minute step (build-20261129/nlme-light-1-compile). So at third order each of jadd, jsub, jscale,
# jmul and jchain is ONE plain-def instantiation per (K, T, S) (`_j*_called`), called with its operands' and its
# result's words in the thread's workspace op slots on NVIDIA, AMD and the host column (lane nlme-gpu-frame-1:
# `NlmeArena`, `_third`), its lanes in runtime loops over the words (`_j*_words`, lane nlme-apple-laplace-1: the note
# above `_lane`). A Metal kernel has no calls, so there every op at every order is the words form on the jets' own
# storage (`_metal_op`, the METAL note; lane nlme-fable-1). Each
# lane's arithmetic is one `@always_inline` lane function shared by both forms, so every other order (FO, FOCE,
# FOCEI, SAEM, predict, simulate, the Laplace objective's first- and second-order passes) inlines exactly the code
# it inlined before (the `comptime if` folds away). Same bits: the ops are pinned (identical_mul is never fused,
# ftz after every add), and no IEEE-exact fold exists across the call that inlining could have taken (0 + x and
# 0 * x are not foldable without fast-math flags), so a called body returns the inlined body's words. Owed: the
# Laplace timing on the L40S (docs/apple-fast/EXPERIMENTS.md, row NLME third-order called jets).
from std.sys.info import size_of, is_apple_gpu
from nlme.arith import ml, ad, sb, dv, ex, sq
from nlme.layout import MK, T3, T3K3, hixk, h3ixk


# NO IMPLICIT PADDING (lane nlme-bits-1, 2026-11-30; nlme-bits-1-work/layout.md has the offset table). A JetN crosses
# `@no_inline` calls through memory (the third-order `_j*_called` bodies, nlme/pk.mojo `_pk_modes_called`), and on
# the NVIDIA device an implicitly padded jet lost bits there (the old layout: `v` at 0, then 28 bytes of padding before
# `d`; checks/native_tests/jet_return_device_check.mojo V3 / V3b / N5, jobs nvc-measure-20261130T151858Z-06478d,
# -152846Z-7416ec, -154712Z-dc4855), while every layout without that padding crossed exactly (N1 - N4). So the fields
# run from the widest alignment down and every byte belongs to a field: `t` (TT lanes: T, or HW at T = 1, where `t` is
# never written or read), `h`, a pad `z1`, `d`, the value `v` with seven Float32 pads, a pad `z2`. TT, Z1 and Z2 are
# chosen per (HW, T) so each field starts at a multiple of its alignment and the size is a multiple of the struct's
# alignment (4 TT); `jconst` asserts it at compile time for every (K, T) instantiated (`jet_layout_exact`
# for the check). The sizes equal the old ones except at (HW 16, T 1): 256 bytes, was 192. Pads are written
# 0.0 by `jconst` and never read.
@fieldwise_init
struct JetN[K: Int, T: Int](ImplicitlyCopyable, Movable):
    #: Hessian lanes: the K (K + 1) / 2 packed entries, rounded up to a power of two.
    # (lane pmx-gaps-2: 64 at the extended width 8, whose 36 entries do not fit 32; 5 and 7 unchanged)
    comptime HW = 16 if Self.K <= 5 else (32 if Self.K <= 7 else 64)
    #: lanes of `t`: the third-order entries, or HW at first and second order (unused, it carries the alignment)
    comptime TT = Self.T if Self.T > 1 else Self.HW
    #: pad lanes after `h` and at the tail (layout.md: (16,1) 8/8, (16,64) 16/16, (32,1) 8/8, (32,128) 16/64,
    #: (64,1) 16/32, (64,128) 16/32)
    comptime Z1 = 8 if (Self.T == 1 and Self.HW <= 32) else 16
    comptime Z2 = ((8 if Self.HW <= 32 else 32) if Self.T == 1
                   else (16 if Self.HW == 16 else (64 if Self.HW == 32 else 32)))
    var t: SIMD[DType.float32, Self.TT]
    var h: SIMD[DType.float32, Self.HW]
    var z1: SIMD[DType.float32, Self.Z1]
    var d: SIMD[DType.float32, 8]
    var v: Float32
    var p1: Float32
    var p2: Float32
    var p3: Float32
    var p4: Float32
    var p5: Float32
    var p6: Float32
    var p7: Float32
    #: the jet's Float32 words (its size / 4: no padding) and the word index of `v`
    comptime WORDS = Self.TT + Self.HW + Self.Z1 + 8 + 8 + Self.Z2
    comptime OV = Self.TT + Self.HW + Self.Z1 + 8
    var z2: SIMD[DType.float32, Self.Z2]


def jet_layout_exact[K: Int, T: Int]() -> Bool:
    """True when JetN[K, T] has no implicit padding: its size is the sum of its fields' sizes (the native check
    `jet_return_device_check` calls it for every width and order the family instantiates)."""
    comptime J = JetN[K, T]
    comptime fields = 4 * (J.TT + J.HW + J.Z1 + 8 + 8 + J.Z2)
    return size_of[J]() == fields


comptime Jet = JetN[MK, 1]
comptime Jet3 = JetN[MK, T3]


@always_inline
def jconst[K: Int, T: Int](c: Float32) -> JetN[K, T]:
    comptime J = JetN[K, T]
    # every width the family instantiates is laid out with no implicit padding (the NO IMPLICIT PADDING note above)
    comptime assert size_of[J]() == 4 * (J.TT + J.HW + J.Z1 + 8 + 8 + J.Z2), "JetN has implicit padding at this width"
    var z = Float32(0.0)
    return J(SIMD[DType.float32, J.TT](0.0), SIMD[DType.float32, J.HW](0.0), SIMD[DType.float32, J.Z1](0.0),
             SIMD[DType.float32, 8](0.0), c, z, z, z, z, z, z, z, SIMD[DType.float32, J.Z2](0.0))


@always_inline
def jvar[K: Int, T: Int](c: Float32, i: Int) -> JetN[K, T]:
    var r = jconst[K, T](c)
    r.d[i] = Float32(1.0)
    return r


#: a pointer to a jet's Float32 words (the per-thread scratch form of nlme/pk.mojo `SubjectDose.record`)
comptime JetWords = MutPointer[Float32, MutAnyOrigin]


# THE THREAD'S WORKSPACE (lane nlme-gpu-frame-1, 2026-11-30). CUDA reserves a kernel's per-thread local frame for
# every thread the device can hold resident (the L40S: 142 SMs x 1536 = 218,112), whatever the launch size, so state
# kept in the frame costs frame x 218,112 bytes per process: the Laplace kernels at widths MK3 and MKX ran out of
# memory with ONE subject (job nvc-measure-20261130T171518Z-610fa4). The heavy per-thread state (the dosing engine's
# words, the modal jets, the modes, the Laplace trace scratch, the operand and result words of every third-order op)
# lives in a device buffer the backend allocates once per fit, sized by the threads it launches (nlme/pk.mojo
# `NlmeArenaLayout`), and the host twin runs the same bodies over task-local memory of the same layout. On Apple
# (2026-11-30, e680015f01) the workspace is the kernel's own words in its frame instead (nlme/device_backend.mojo
# `nlme_thread_arena`, `NlmeLocalWords`): over the device buffer every NLME kernel returned zeros or a non-finite
# objective on Metal.
# `ew`: the engine words of this thread, contiguous (pkpd/engine.mojo indexes its workspace contiguously; the
# pkpd device column's per-subject `d_ws` form). `jw`: the jet words of this thread, contiguous too, so a jet moves
# as a few whole-vector loads and stores (`jet_store_words` / `jet_load_words`: no per-lane loop, whose run-time
# lane index forced every inlined site's jet into its own frame slot: run of 673f09157a, the MK3 / MKX Laplace
# launches refused with CUDA_ERROR_INVALID_VALUE). Third-order ops use the first three jets of `jw` (operand a,
# operand b, result): fixed slots reused by every op, so no op site keeps memory of its own (NVIDIA, AMD, every host
# column; a Metal kernel's ops use the jets' own words, `_metal_op`, and never touch these slots). Register-passable
# (x_neighbors/graph_par.mojo `GA`'s form): it crosses a call as its two words, never through a reference (the RULE
# beside `_jadd_called`). Its pointer fields are untracked-origin pointers (a struct field cannot expose AnyOrigin:
# box compile of 2408c481ee; GA's FPU form), handed out as the family's any-origin JetWords by `ew()` / `jw()`; no
# other nlme struct holds a workspace pointer (they keep Int word offsets and read through their NlmeArena).
comptime ArenaWords = MutPointer[Float32, MutUntrackedOrigin]


struct NlmeArena(TrivialRegisterPassable):
    var ew_p: ArenaWords
    var jw_p: ArenaWords

    @always_inline
    def __init__(out self, ew: JetWords, jw: JetWords):
        self.ew_p = ew.unsafe_origin_cast[MutUntrackedOrigin]()
        self.jw_p = jw.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def ew(self) -> JetWords:
        """The engine words of this thread (contiguous)."""
        return self.ew_p.unsafe_origin_cast[MutAnyOrigin]()

    @always_inline
    def jw(self) -> JetWords:
        """The jet words of this thread (contiguous)."""
        return self.jw_p.unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def jet_store_words[K: Int, T: Int](j: JetN[K, T], p: JetWords):
    """The jet's words in layout order (t, h, z1, d, v, pads, z2) at p, each field one whole-vector store (alignment
    4: a workspace jet starts at any word); the pads are not written (never read)."""
    comptime J = JetN[K, T]
    comptime assert size_of[J]() == 4 * J.WORDS, "JetN words != its size"
    p.unsafe_store[width=J.TT, alignment=4](0, j.t)
    p.unsafe_store[width=J.HW, alignment=4](J.TT, j.h)
    p.unsafe_store[width=8, alignment=4](J.OV - 8, j.d)
    p[J.OV] = j.v


# TOMBSTONE: `jet_words_of` (the address of a jet's own storage, 42aec9686b's third-order operand form) deleted
# 2026-11-30 by lane nlme-gpu-frame-1: the third-order ops pass their words through the workspace's op slots
# (`_third`). Recoverable at 42aec9686b.
# RESTORED 2026-11-30 by 34443620be for the Apple form (then `_third_own`; since lane nlme-fable-1 `_metal_op` uses it);
# the NVIDIA and AMD builds (device and host columns) keep the op slots (`_third_slots`). The tombstone above stays.


@always_inline
def jet_load_words[K: Int, T: Int](p: JetWords) -> JetN[K, T]:
    """The jet whose words `jet_store_words` wrote at p (pads zero), each field one whole-vector load."""
    comptime J = JetN[K, T]
    var j = jconst[K, T](p[J.OV])
    j.t = p.unsafe_load[width=J.TT, alignment=4](0)
    j.h = p.unsafe_load[width=J.HW, alignment=4](J.TT)
    j.d = p.unsafe_load[width=8, alignment=4](J.OV - 8)
    return j


comptime _OP_JADD = 0
comptime _OP_JSUB = 1
comptime _OP_JSCALE = 2
comptime _OP_JMUL = 3
comptime _OP_JCHAIN = 4


struct JetSlots[K: Int]:
    """The three third-order op slots at the start of a thread's jet words (`NlmeArena`): sized for the widest
    third-order jet the family builds at width K (T3 at K <= MK, T3K3 above: nlme/subject.mojo `_laplace_trace`)."""
    comptime TW = T3 if Self.K <= MK else T3K3
    comptime W = JetN[Self.K, Self.TW].WORDS
    comptime WORDS = 3 * Self.W


@always_inline
def _third[K: Int, T: Int, S: Bool, OP: Int](a: JetN[K, T], b: JetN[K, T], c0: Float32, c1: Float32, c2: Float32,
                                             c3: Float32, ar: NlmeArena) -> JetN[K, T]:
    """Third order on NVIDIA, AMD and every host column (lane nlme-bits-1, lane nlme-gpu-frame-1): ONE called body
    that reads the operands' words and writes the result's words through raw word pointers (no struct field is
    accessed through a reference across the call: the RULE beside `_jadd_called`); the words go through the thread's
    three fixed op slots in its workspace (`NlmeArena`, slots a, b, r), so no op site holds memory of its own. The
    two forms before kept per-site memory in the kernel's frame (three Arrays per site, 42b67a4435; the operands'
    and result's own storage, whose addresses made each site's jets memory-resident, 42aec9686b) and the Laplace
    kernels at widths MK3 and MKX ran the device out of memory with one subject (jobs
    nvc-measure-20261130T164711Z-e7eb80, -171518Z-610fa4). Same bits: the words are copied exactly and the one body
    runs on them. A Metal kernel never reaches this function (`_metal_op`, the METAL note below)."""
    return _third_slots[K, T, S, OP](a, b, c0, c1, c2, c3, ar)


# TOMBSTONE: `_third_own` (the Apple third-order form: the `@no_inline` unrolled bodies over the jets' own words,
# 34443620be) and `_third_ref` / `_j*_ref` (lane nlme-apple-laplace-1's 84d0e0df0b: the same bodies taking the jets by
# reference, the ebf4c6e11d form) deleted 2026-11-30 by lane nlme-fable-1: a Metal kernel takes `_metal_op` at every
# order (the METAL note below). Neither finished its width-MK Laplace pipeline compile on the laptop GPU (900 s and
# 501 s, killed). Recoverable at 84d0e0df0b and at 7961bef67e.


# METAL: EVERY JET OP IS A LOOP OVER THE LANES OF THE JETS' OWN WORDS (lane nlme-fable-1, 2026-11-30; measured on the
# laptop, Apple M4, metal 32023.883, evidence ~/mojolearn-evidence/nlme-fable-1/). A Metal library holds each kernel as
# ONE function: `@no_inline` does not survive (every embedded metallib of the NLME units has one `define`), so
# every "called" body is a copy at each of its sites, and Apple's driver compiles that one function when the kernel is
# first launched (`newComputePipelineState`, MTLCompilerService), at about 3.5 to 4 s per MB of library when the code
# is straight-line: the width-MK FOCEI objective (4.5 MB, 58,000 pinned scalar ops) 14 s, the width-MK3 one (14.4 MB)
# 56 s; the Laplace objectives were 8.5 MB (MK; never finished in 15 minutes: besides its size it carried `h3ixk`'s
# loop 12,265 times, nlme/layout.mojo), 38 MB (MK3) and 54 MB (MKX). The weight is the unrolled lane arithmetic of
# the jet ops (a third-order jmul at K = 8 is ~2,000 scalar ops, a second-order one ~500) times several hundred op
# sites per pass of the closed-form catalogue. So in a Metal kernel (`is_apple_gpu()`: true only while a Metal kernel
# is compiled, so the Apple wheel's host column takes the forms every other host column takes) each of jadd, jsub,
# jscale, jmul and jchain, at every order, is its words form (`_j*_words`: run-time loops over the lanes, a few
# dozen instructions per site whatever K and the order are) run on the operands' and the result's own storage
# (`jet_words_of`): no call, no workspace slot, no wide-vector lane insert. Same bits as the unrolled bodies: each
# lane is the one lane function (`_lane`, `_jmul_d/_h/_t`, `_jchain_h/_t`) on the same words, and no lane reads
# another result lane (checks/native_tests/jet_return_device_check.mojo test_words_form_equals_unrolled_body: every
# word, every op, every order and width). Speed on the Apple GPU is not what `identical` is tuned for (AGENTS.md
# "Measurement process" 2); what this buys is a first fit that starts.
@always_inline
def jet_words_of[K: Int, T: Int](ref j: JetN[K, T]) -> JetWords:
    """The address of a jet's own words (no copy): a JetN is exactly `WORDS` Float32 words in layout order."""
    comptime assert size_of[JetN[K, T]]() == 4 * JetN[K, T].WORDS, "JetN words != its size"
    return UnsafePointer(to=j).unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]().bitcast[Float32]()


@always_inline
def _metal_op[K: Int, T: Int, S: Bool, OP: Int](a: JetN[K, T], b: JetN[K, T], c0: Float32, c1: Float32,
                                                c2: Float32, c3: Float32) -> JetN[K, T]:
    """A Metal kernel's jet op (the METAL note): the words form on the jets' own storage. `b` is read by jadd, jsub
    and jmul only (the others pass `a` again). The result starts as zeros (`jconst`), so the lanes past the width,
    which the loops do not visit, are the zeros the unrolled body leaves there."""
    comptime J = JetN[K, T]
    # the result's words in a buffer of their own, zeros first (the lanes past the width, which the unrolled form
    # does not write, are the zeros the unrolled body's `jconst` leaves there), read back as a jet: a named jet
    # written through its own address and then returned by name came back as zeros on the Metal device (the width-MK
    # Laplace fit: OFV -14.416 against the host's -24.815)
    var w = Array[Float32, J.WORDS](fill=Float32(0.0))
    var pr: JetWords = w.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pa = jet_words_of[K, T](a)
    var pb = jet_words_of[K, T](b)
    _jop_unrolled[K, T, S, OP](pa, pb, c0, c1, c2, c3, pr)
    var r = jet_load_words[K, T](pr)
    # the words were written and read through pr: named here, after the load (AGENTS.md part 6)
    _ = w^
    return r


@always_inline
def _third_call[K: Int, T: Int, S: Bool, OP: Int](pa: JetWords, pb: JetWords, c0: Float32, c1: Float32, c2: Float32,
                                                  c3: Float32, pr: JetWords):
    comptime if OP == _OP_JADD:
        _jadd_called[K, T, S](pa, pb, pr)
    comptime if OP == _OP_JSUB:
        _jsub_called[K, T, S](pa, pb, pr)
    comptime if OP == _OP_JSCALE:
        _jscale_called[K, T, S](pa, c0, pr)
    comptime if OP == _OP_JMUL:
        _jmul_called[K, T, S](pa, pb, pr)
    comptime if OP == _OP_JCHAIN:
        _jchain_called[K, T, S](pa, c0, c1, c2, c3, pr)


@always_inline
def _third_slots[K: Int, T: Int, S: Bool, OP: Int](a: JetN[K, T], b: JetN[K, T], c0: Float32, c1: Float32,
                                                   c2: Float32, c3: Float32, ar: NlmeArena) -> JetN[K, T]:
    """NVIDIA, AMD and the host column: the words go through the thread's three op slots in its workspace."""
    comptime W = JetN[K, T].WORDS
    comptime assert W <= JetSlots[K].W, "a third-order jet wider than the workspace's op slots"
    var pa = ar.jw()
    var pb = pa + W
    var pr = pa + 2 * W
    jet_store_words[K, T](a, pa)
    comptime if OP == _OP_JADD or OP == _OP_JSUB or OP == _OP_JMUL:
        jet_store_words[K, T](b, pb)
    _third_call[K, T, S, OP](pa, pb, c0, c1, c2, c3, pr)
    return jet_load_words[K, T](pr)


@always_inline
def jadd[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JADD](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    elif S and T > 1:
        return _third[K, T, S, _OP_JADD](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), ar)
    else:
        return _jadd_body[S](a, b)


@always_inline
def jadd[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JADD](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        comptime assert not (S and T > 1), "a third-order jadd takes the thread's NlmeArena"
        return _jadd_body[S](a, b)


# RULE (lane nlme-bits-1, 2026-11-30, measured): in an NVIDIA kernel a `@no_inline` function must not access struct
# fields through a reference parameter (operands or result). It takes scalars and raw Float32 word pointers
# (`JetWords`), reads its operand words and writes its result words through them lane by lane (`_j*_words`,
# runtime loops: the note below); its inline wrapper (`_third`) moves the operands' words to and from the thread's op
# slots (`NlmeArena`) on NVIDIA, AMD and the host column. (A Metal kernel has no calls at all: `_metal_op`.)
# Measured on the L40S: with the operands built exactly, every third-order op run INLINE was exact while the same
# body CALLED with JetN reference parameters returned ~63 % of its words with the low byte replaced by trunc(value)
# (checks/native_tests/jet_return_device_check.mojo test_t3c_*, job nvc-measure-20261130T164157Z-f398b5: jadd host
# 0x421d7ae1, device 0x421d7a27); a callee taking flat Float32 word buffers (N6, job
# nvc-measure-20261130T154712Z-dc4855) and a pure copy of a JetN (test_real_jet_*) were exact. The jets also carry no
# implicit padding (the layout note above). Reproducer and the ask: nlme-bits-1-work/MODULAR_ASK.md (not sent).
#
# THIRD-ORDER BODIES ARE RUNTIME LOOPS OVER THE LANES (lane nlme-apple-laplace-1, 2026-11-30).
# Words form of the NVIDIA, AMD and host columns (`_third_slots`). The called bodies below walk the lanes in RUNTIME
# loops over the raw words (`_j*_words`) instead of the unrolled body: at K = 8 jmul / jchain are 120 third-order
# lanes x ~15 pinned ops plus 36 Hessian lanes, ~2,000 scalar operations unrolled; a loop nest is one small body
# whatever K is (shorter NLME compiles; a backend that inlines the call, as the Apple GPU compiler may, then copies a
# loop, not 2,000 ops, per site: it does, and a Metal kernel takes the same words forms at every order, `_metal_op`).
# Each lane's arithmetic is ONE `@always_inline` lane
# function (`_jmul_d`, `_jmul_h`, `_jmul_t`, `_jchain_h`, `_jchain_t`, `_lane`), which the unrolled bodies call too,
# so no second copy of the arithmetic exists. Same bits: every lane is computed by the same pinned ops in the same
# order from the same words; lanes are independent (no lane reads another result lane), so visiting them in a loop
# instead of unrolled changes no word (checks/native_tests/jet_return_device_check.mojo
# test_t3_words_form_equals_unrolled_body: every word, every op, at MK x T3, MK3 x T3K3, MKX x T3K3). The lanes past
# the width are written 0.0 by the called bodies (`_t3_zero_tail`), as the unrolled body's `jconst` left them. The loops visit the pairs (i <= j) and the triples (i <= j <= k)
# lexicographically, the packed order of nlme/layout.mojo `h3ixk` (row by row of the upper triangles), so the running
# indices equal hixk[K](i, j) and h3ixk[K](i, j, k); the three Hessian operands of a third-order lane are `hixk` at run time.


@always_inline
def _lane[OP: Int](x: Float32, y: Float32, c: Float32) -> Float32:
    """One lane of a lane-wise op: jadd x + y, jsub x - y, jscale c x."""
    comptime if OP == _OP_JADD:
        return ad(x, y)
    comptime if OP == _OP_JSUB:
        return sb(x, y)
    return ml(c, x)


@always_inline
def _jmul_d(av: Float32, bv: Float32, adi: Float32, bdi: Float32) -> Float32:
    """jmul's gradient lane i: a.v b_i + a_i b.v."""
    return ad(ml(av, bdi), ml(adi, bv))


@always_inline
def _jmul_h(av: Float32, bv: Float32, ah: Float32, bh: Float32, adi: Float32, bdj: Float32, adj: Float32,
            bdi: Float32) -> Float32:
    """jmul's Hessian lane (i, j): a.v b_ij + a_ij b.v + a_i b_j + a_j b_i."""
    var t = ad(ml(av, bh), ml(ah, bv))
    t = ad(t, ml(adi, bdj))
    return ad(t, ml(adj, bdi))


@always_inline
def _jmul_t(av: Float32, bv: Float32, at: Float32, bt: Float32, adi: Float32, adj: Float32, adk: Float32,
            bdi: Float32, bdj: Float32, bdk: Float32, ahij: Float32, ahik: Float32, ahjk: Float32, bhij: Float32,
            bhik: Float32, bhjk: Float32) -> Float32:
    """jmul's third-order lane (i, j, k): a.v b_ijk + a_ijk b.v + a_i b_jk + a_j b_ik + a_k b_ij + a_ij b_k
    + a_ik b_j + a_jk b_i."""
    var x = ad(ml(av, bt), ml(at, bv))
    x = ad(x, ml(adi, bhjk))
    x = ad(x, ml(adj, bhik))
    x = ad(x, ml(adk, bhij))
    x = ad(x, ml(ahij, bdk))
    x = ad(x, ml(ahik, bdj))
    return ad(x, ml(ahjk, bdi))


@always_inline
def _jchain_h(f1: Float32, f2: Float32, adi: Float32, adj: Float32, ah: Float32) -> Float32:
    """jchain's Hessian lane (i, j): f2 a_i a_j + f1 a_ij."""
    return ad(ml(f2, ml(adi, adj)), ml(f1, ah))


@always_inline
def _jchain_t(f1: Float32, f2: Float32, f3: Float32, adi: Float32, adj: Float32, adk: Float32, ahij: Float32,
              ahik: Float32, ahjk: Float32, at: Float32) -> Float32:
    """jchain's third-order lane (i, j, k): f3 a_i a_j a_k + f2 (a_ij a_k + a_ik a_j + a_jk a_i) + f1 a_ijk."""
    var x = ml(f3, ml(ml(adi, adj), adk))
    var y = ml(ahij, adk)
    y = ad(y, ml(ahik, adj))
    y = ad(y, ml(ahjk, adi))
    x = ad(x, ml(f2, y))
    return ad(x, ml(f1, at))


@always_inline
def _t3_zero_tail[K: Int, T: Int](pr: JetWords):
    """The result lanes past the width (d past K, h past K (K + 1) / 2, t past K (K + 1) (K + 2) / 6): 0.0, the
    words the unrolled body's `jconst` left there. Pads are not written (never read: `jet_load_words`)."""
    comptime J = JetN[K, T]
    comptime NH = (K * (K + 1)) // 2
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    comptime assert T > 1 and NT <= J.TT and NH <= J.HW and K <= 8, "a third-order jet narrower than its width"
    for i in range(K, 8):
        pr[J.OV - 8 + i] = Float32(0.0)
    for m in range(NH, J.HW):
        pr[J.TT + m] = Float32(0.0)
    for n in range(NT, J.TT):
        pr[n] = Float32(0.0)


@always_inline
def _hs[K: Int, T: Int](a: Int, b: Int) -> Int:
    """The word of Hessian lane (a, b), a <= b: TT + hixk[K](a, b) without its ordering selects (a (a - 1) is even
    and not negative, so the shift is the floor division)."""
    return JetN[K, T].TT + a * K - ((a * (a - 1)) >> 1) + (b - a)


@always_inline
def _w_d[K: Int, T: Int, OP: Int](pa: JetWords, pb: JetWords, av: Float32, bv: Float32, c0: Float32, c1: Float32,
                                  pr: JetWords, i: Int):
    """Gradient lane i of op OP over the words (c0: jscale's constant; c1: jchain's first derivative)."""
    comptime D = JetN[K, T].OV - 8
    comptime if OP == _OP_JMUL:
        pr[D + i] = _jmul_d(av, bv, pa[D + i], pb[D + i])
    elif OP == _OP_JCHAIN:
        pr[D + i] = ml(c1, pa[D + i])
    else:
        pr[D + i] = _lane[OP](pa[D + i], pb[D + i], c0)


@always_inline
def _w_h[K: Int, T: Int, OP: Int](pa: JetWords, pb: JetWords, av: Float32, bv: Float32, c0: Float32, c1: Float32,
                                  c2: Float32, pr: JetWords, i: Int, j: Int, m: Int):
    """Hessian lane (i <= j), word m = `_hs(i, j)`, of op OP over the words (c1, c2: jchain's first and second
    derivatives)."""
    comptime D = JetN[K, T].OV - 8
    comptime if OP == _OP_JMUL:
        pr[m] = _jmul_h(av, bv, pa[m], pb[m], pa[D + i], pb[D + j], pa[D + j], pb[D + i])
    elif OP == _OP_JCHAIN:
        pr[m] = _jchain_h(c1, c2, pa[D + i], pa[D + j], pa[m])
    else:
        pr[m] = _lane[OP](pa[m], pb[m], c0)


@always_inline
def _w_t[K: Int, T: Int, OP: Int](pa: JetWords, pb: JetWords, av: Float32, bv: Float32, c0: Float32, c1: Float32,
                                  c2: Float32, c3: Float32, pr: JetWords, n: Int, i: Int, j: Int, k: Int,
                                  hij: Int, hik: Int, hjk: Int):
    """Third-order lane n = h3ixk[K](i, j, k), i <= j <= k, of op OP over the words (c1, c2, c3: jchain's first,
    second and third derivatives); hij, hik, hjk: the words of its three Hessian operands (`_hs`)."""
    comptime D = JetN[K, T].OV - 8
    comptime if OP == _OP_JMUL:
        pr[n] = _jmul_t(av, bv, pa[n], pb[n], pa[D + i], pa[D + j], pa[D + k], pb[D + i], pb[D + j], pb[D + k],
                        pa[hij], pa[hik], pa[hjk], pb[hij], pb[hik], pb[hjk])
    elif OP == _OP_JCHAIN:
        pr[n] = _jchain_t(c1, c2, c3, pa[D + i], pa[D + j], pa[D + k], pa[hij], pa[hik], pa[hjk], pa[n])
    else:
        pr[n] = _lane[OP](pa[n], pb[n], c0)


@always_inline
def _jop_unrolled[K: Int, T: Int, S: Bool, OP: Int](pa: JetWords, pb: JetWords, c0: Float32, c1: Float32,
                                                    c2: Float32, c3: Float32, pr: JetWords):
    """`_jop_words` with every lane unrolled at compile time: the same lane functions on the same words, each word
    index a compile-time constant, no loop (a Metal kernel's form: the METAL note)."""
    comptime J = JetN[K, T]
    var av = pa[J.OV]
    var bv = pb[J.OV]
    comptime if OP == _OP_JMUL:
        pr[J.OV] = ml(av, bv)
    elif OP == _OP_JCHAIN:
        pr[J.OV] = c0
    else:
        pr[J.OV] = _lane[OP](av, bv, c0)
    comptime for i in range(K):
        _w_d[K, T, OP](pa, pb, av, bv, c0, c1, pr, i)
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime m = J.TT + hixk[K](i, j)
                _w_h[K, T, OP](pa, pb, av, bv, c0, c1, c2, pr, i, j, m)
    comptime if S and T > 1:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime for k in range(j, K):
                    comptime n = h3ixk[K](i, j, k)
                    comptime hij = J.TT + hixk[K](i, j)
                    comptime hik = J.TT + hixk[K](i, k)
                    comptime hjk = J.TT + hixk[K](j, k)
                    _w_t[K, T, OP](pa, pb, av, bv, c0, c1, c2, c3, pr, n, i, j, k, hij, hik, hjk)


@always_inline
def _jop_words[K: Int, T: Int, S: Bool, OP: Int](pa: JetWords, pb: JetWords, c0: Float32, c1: Float32, c2: Float32,
                                                 c3: Float32, pr: JetWords, z: Int):
    """Op OP (jadd, jsub, jscale, jmul, jchain) over the raw words of its operands (pa; pb for jadd, jsub, jmul)
    into the words of its result (pr), every used lane by its lane function, in ONE run-time loop (the notes above):
    over the third-order lanes (the triples i <= j <= k in their packed order, so the loop index is
    h3ixk[K](i, j, k)) when `S and T > 1`, with the Hessian lane (i, j) written at the first triple of its pair
    (k == j) and the gradient lane i at the first triple of its row; over the Hessian lanes (the pairs i <= j) when
    `S` at T == 1, the gradient lane i at the first pair of its row; over the K gradient lanes otherwise. No lane
    reads a result lane, so the order the lanes are written in changes no word. The lanes past the width are not
    written (`_t3_zero_tail` for a caller whose result words are reused). c0: jscale's constant or jchain's value;
    c1, c2, c3: jchain's derivatives. `z` is 0: added to the trip count where the caller wants a count the compiler
    cannot fold (`_metal_op`)."""
    comptime J = JetN[K, T]
    comptime NH = (K * (K + 1)) // 2
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    var av = pa[J.OV]
    var bv = pb[J.OV]
    comptime if OP == _OP_JMUL:
        pr[J.OV] = ml(av, bv)
    elif OP == _OP_JCHAIN:
        pr[J.OV] = c0
    else:
        pr[J.OV] = _lane[OP](av, bv, c0)
    comptime if S and T > 1:
        var i = 0
        var j = 0
        var k = 0
        for n in range(NT + z):
            var hij = _hs[K, T](i, j)
            _w_t[K, T, OP](pa, pb, av, bv, c0, c1, c2, c3, pr, n, i, j, k, hij, _hs[K, T](i, k), _hs[K, T](j, k))
            if k == j:
                _w_h[K, T, OP](pa, pb, av, bv, c0, c1, c2, pr, i, j, hij)
                if j == i:
                    _w_d[K, T, OP](pa, pb, av, bv, c0, c1, pr, i)
            k += 1
            if k == K:
                j += 1
                if j == K:
                    i += 1
                    j = i
                k = j
    elif S:
        var i = 0
        var j = 0
        for _ in range(NH + z):
            _w_h[K, T, OP](pa, pb, av, bv, c0, c1, c2, pr, i, j, _hs[K, T](i, j))
            if j == i:
                _w_d[K, T, OP](pa, pb, av, bv, c0, c1, pr, i)
            j += 1
            if j == K:
                i += 1
                j = i
    else:
        for i in range(K + z):
            _w_d[K, T, OP](pa, pb, av, bv, c0, c1, pr, i)


@no_inline
def _jadd_called[K: Int, T: Int, S: Bool](pa: JetWords, pb: JetWords, pr: JetWords):
    """Third order: `jadd`'s one called instantiation per (K, T, S) (module note), lanes in runtime loops."""
    comptime assert S and T > 1, "the called form is third order only"
    _jop_words[K, T, S, _OP_JADD](pa, pb, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), pr, 0)
    _t3_zero_tail[K, T](pr)


@always_inline
def _jadd_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    var r = jconst[K, T](ad(a.v, b.v))
    comptime for i in range(K):
        r.d[i] = ad(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime hij = hixk[K](i, j)
                r.h[hij] = ad(a.h[hij], b.h[hij])
    comptime if S and T > 1:
        comptime for n in range(NT):
            r.t[n] = ad(a.t[n], b.t[n])
    return r


@always_inline
def jsub[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JSUB](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    elif S and T > 1:
        return _third[K, T, S, _OP_JSUB](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), ar)
    else:
        return _jsub_body[S](a, b)


@always_inline
def jsub[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JSUB](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        comptime assert not (S and T > 1), "a third-order jsub takes the thread's NlmeArena"
        return _jsub_body[S](a, b)


@no_inline
def _jsub_called[K: Int, T: Int, S: Bool](pa: JetWords, pb: JetWords, pr: JetWords):
    """Third order: `jsub`'s one called instantiation per (K, T, S) (module note), lanes in runtime loops."""
    comptime assert S and T > 1, "the called form is third order only"
    _jop_words[K, T, S, _OP_JSUB](pa, pb, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), pr, 0)
    _t3_zero_tail[K, T](pr)


@always_inline
def _jsub_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    var r = jconst[K, T](sb(a.v, b.v))
    comptime for i in range(K):
        r.d[i] = sb(a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime hij = hixk[K](i, j)
                r.h[hij] = sb(a.h[hij], b.h[hij])
    comptime if S and T > 1:
        comptime for n in range(NT):
            r.t[n] = sb(a.t[n], b.t[n])
    return r


@always_inline
def jaddc[K: Int, T: Int, //](a: JetN[K, T], c: Float32) -> JetN[K, T]:
    var r = a
    r.v = ad(a.v, c)
    return r


@always_inline
def jscale[K: Int, T: Int, //, S: Bool](a: JetN[K, T], c: Float32, ar: NlmeArena) -> JetN[K, T]:
    """c * a for a constant c."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JSCALE](a, a, c, Float32(0.0), Float32(0.0), Float32(0.0))
    elif S and T > 1:
        return _third[K, T, S, _OP_JSCALE](a, a, c, Float32(0.0), Float32(0.0), Float32(0.0), ar)
    else:
        return _jscale_body[S](a, c)


@always_inline
def jscale[K: Int, T: Int, //, S: Bool](a: JetN[K, T], c: Float32) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JSCALE](a, a, c, Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        comptime assert not (S and T > 1), "a third-order jscale takes the thread's NlmeArena"
        return _jscale_body[S](a, c)


@no_inline
def _jscale_called[K: Int, T: Int, S: Bool](pa: JetWords, c: Float32, pr: JetWords):
    """Third order: `jscale`'s one called instantiation per (K, T, S) (module note), lanes in runtime loops."""
    comptime assert S and T > 1, "the called form is third order only"
    _jop_words[K, T, S, _OP_JSCALE](pa, pa, c, Float32(0.0), Float32(0.0), Float32(0.0), pr, 0)
    _t3_zero_tail[K, T](pr)


@always_inline
def _jscale_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], c: Float32) -> JetN[K, T]:
    comptime NT = (K * (K + 1) * (K + 2)) // 6
    var r = jconst[K, T](ml(c, a.v))
    comptime for i in range(K):
        r.d[i] = ml(c, a.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime hij = hixk[K](i, j)
                r.h[hij] = ml(c, a.h[hij])
    comptime if S and T > 1:
        comptime for n in range(NT):
            r.t[n] = ml(c, a.t[n])
    return r


@always_inline
def jmul[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    """a * b: d = a.v b.d + a.d b.v; h = a.v b.h + a.h b.v + a.d_i b.d_j + a.d_j b.d_i;
    t_ijk = a.v b_ijk + a_ijk b.v + a_i b_jk + a_j b_ik + a_k b_ij + a_ij b_k + a_ik b_j + a_jk b_i."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JMUL](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    elif S and T > 1:
        return _third[K, T, S, _OP_JMUL](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), ar)
    else:
        return _jmul_body[S](a, b)


@always_inline
def jmul[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JMUL](a, b, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
    else:
        comptime assert not (S and T > 1), "a third-order jmul takes the thread's NlmeArena"
        return _jmul_body[S](a, b)


@no_inline
def _jmul_called[K: Int, T: Int, S: Bool](pa: JetWords, pb: JetWords, pr: JetWords):
    """Third order: `jmul`'s one called instantiation per (K, T, S) (module note), lanes in runtime loops."""
    comptime assert S and T > 1, "the called form is third order only"
    _jop_words[K, T, S, _OP_JMUL](pa, pb, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), pr, 0)
    _t3_zero_tail[K, T](pr)


@always_inline
def _jmul_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    # the lane arithmetic is the one lane function each (`_jmul_d`, `_jmul_h`, `_jmul_t`), shared with the
    # third-order words form `_jop_words`; unrolled here. The product runs this body below third order only; the
    # third-order branch is instantiated by checks/native_tests/jet_return_device_check.mojo's inline arms.
    var r = jconst[K, T](ml(a.v, b.v))
    comptime for i in range(K):
        r.d[i] = _jmul_d(a.v, b.v, a.d[i], b.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime k = hixk[K](i, j)
                r.h[k] = _jmul_h(a.v, b.v, a.h[k], b.h[k], a.d[i], b.d[j], a.d[j], b.d[i])
    comptime if S and T > 1:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime for k in range(j, K):
                    comptime n = h3ixk[K](i, j, k)
                    comptime hij = hixk[K](i, j)
                    comptime hik = hixk[K](i, k)
                    comptime hjk = hixk[K](j, k)
                    r.t[n] = _jmul_t(a.v, b.v, a.t[n], b.t[n], a.d[i], a.d[j], a.d[k], b.d[i], b.d[j], b.d[k],
                                     a.h[hij], a.h[hik], a.h[hjk], b.h[hij], b.h[hik], b.h[hjk])
    return r


@always_inline
def jchain[K: Int, T: Int, //, S: Bool](a: JetN[K, T], f0: Float32, f1: Float32, f2: Float32,
                                        f3: Float32, ar: NlmeArena) -> JetN[K, T]:
    """phi(a) for a scalar function with phi(a.v) = f0, phi' = f1, phi'' = f2,
    phi''' = f3 (read only for a third-order jet):
    d = f1 a.d; h = f2 a.d_i a.d_j + f1 a.h;
    t_ijk = f3 a_i a_j a_k + f2 (a_ij a_k + a_ik a_j + a_jk a_i) + f1 a_ijk."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JCHAIN](a, a, f0, f1, f2, f3)
    elif S and T > 1:
        return _third[K, T, S, _OP_JCHAIN](a, a, f0, f1, f2, f3, ar)
    else:
        return _jchain_body[S](a, f0, f1, f2, f3)


@always_inline
def jchain[K: Int, T: Int, //, S: Bool](a: JetN[K, T], f0: Float32, f1: Float32, f2: Float32,
                                        f3: Float32) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    comptime if S and T > 1 and is_apple_gpu():
        return _metal_op[K, T, S, _OP_JCHAIN](a, a, f0, f1, f2, f3)
    else:
        comptime assert not (S and T > 1), "a third-order jchain takes the thread's NlmeArena"
        return _jchain_body[S](a, f0, f1, f2, f3)


@no_inline
def _jchain_called[K: Int, T: Int, S: Bool](pa: JetWords, f0: Float32, f1: Float32, f2: Float32, f3: Float32,
                                             pr: JetWords):
    """Third order: `jchain`'s one called instantiation per (K, T, S) (module note), lanes in runtime loops."""
    comptime assert S and T > 1, "the called form is third order only"
    _jop_words[K, T, S, _OP_JCHAIN](pa, pa, f0, f1, f2, f3, pr, 0)
    _t3_zero_tail[K, T](pr)


@always_inline
def _jchain_body[K: Int, T: Int, //, S: Bool](a: JetN[K, T], f0: Float32, f1: Float32, f2: Float32,
                                              f3: Float32) -> JetN[K, T]:
    # the lane arithmetic is the one lane function each (`_jchain_h`, `_jchain_t`), shared with `_jop_words`;
    # unrolled here (product: below third order only; the third-order branch serves the check's inline arms)
    var r = jconst[K, T](f0)
    comptime for i in range(K):
        r.d[i] = ml(f1, a.d[i])
    comptime if S:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime k = hixk[K](i, j)
                r.h[k] = _jchain_h(f1, f2, a.d[i], a.d[j], a.h[k])
    comptime if S and T > 1:
        comptime for i in range(K):
            comptime for j in range(i, K):
                comptime for k in range(j, K):
                    comptime n = h3ixk[K](i, j, k)
                    comptime hij = hixk[K](i, j)
                    comptime hik = hixk[K](i, k)
                    comptime hjk = hixk[K](j, k)
                    r.t[n] = _jchain_t(f1, f2, f3, a.d[i], a.d[j], a.d[k], a.h[hij], a.h[hik], a.h[hjk], a.t[n])
    return r


@always_inline
def jexp[K: Int, T: Int, //, S: Bool](a: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    var e = ex(a.v)
    return jchain[S](a, e, e, e, e, ar)


@always_inline
def jexp[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    var e = ex(a.v)
    return jchain[S](a, e, e, e, e)


@always_inline
def _recip_f[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> SIMD[DType.float32, 4]:
    """1 / a: phi = 1/a, phi' = -1/a^2, phi'' = 2/a^3, phi''' = -6/a^4 (the last for a third-order jet only)."""
    var inv = dv(Float32(1.0), a.v)
    var inv2 = ml(inv, inv)
    var f = SIMD[DType.float32, 4](0.0)
    f[0] = inv
    f[1] = -inv2
    f[2] = ml(Float32(2.0), ml(inv2, inv))
    comptime if S and T > 1:
        f[3] = ml(Float32(-6.0), ml(inv2, inv2))
    return f


@always_inline
def jrecip[K: Int, T: Int, //, S: Bool](a: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    """1 / a: phi' = -1/a^2, phi'' = 2/a^3, phi''' = -6/a^4."""
    var f = _recip_f[S](a)
    return jchain[S](a, f[0], f[1], f[2], f[3], ar)


@always_inline
def jrecip[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    var f = _recip_f[S](a)
    return jchain[S](a, f[0], f[1], f[2], f[3])


@always_inline
def jdiv[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    return jmul[S](a, jrecip[S](b, ar), ar)


@always_inline
def jdiv[K: Int, T: Int, //, S: Bool](a: JetN[K, T], b: JetN[K, T]) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    return jmul[S](a, jrecip[S](b))


@always_inline
def _sqrt_f[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> SIMD[DType.float32, 4]:
    """sqrt(a): phi' = 1/(2 s), phi'' = -1/(4 s^3), phi''' = 3/(8 s^5) = -3 phi'' phi' / s (third order only)."""
    var s = sq(a.v)
    var f1 = dv(Float32(0.5), s)
    var f2 = -dv(ml(f1, f1), s)
    var f = SIMD[DType.float32, 4](0.0)
    f[0] = s
    f[1] = f1
    f[2] = f2
    comptime if S and T > 1:
        f[3] = ml(Float32(-3.0), dv(ml(f2, f1), s))
    return f


@always_inline
def jsqrt[K: Int, T: Int, //, S: Bool](a: JetN[K, T], ar: NlmeArena) -> JetN[K, T]:
    var f = _sqrt_f[S](a)
    return jchain[S](a, f[0], f[1], f[2], f[3], ar)


@always_inline
def jsqrt[K: Int, T: Int, //, S: Bool](a: JetN[K, T]) -> JetN[K, T]:
    """Below third order only (a third-order op takes the thread's workspace)."""
    var f = _sqrt_f[S](a)
    return jchain[S](a, f[0], f[1], f[2], f[3])
