# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A KRYLOV SOLVE OF A MATRIX KNOWN ONLY BY ITS PRODUCT (lane S12, 2027-01-01): gmres, bicgstab, cg and minres of this family
(spectral/krylov.mojo, krylov_short.mojo) over `CalledOps`, whose product and preconditioner are calls of the asker's own C function
(core/called_words.mojo). Nothing of a solver is written here.

COST (Care): once a solve the iteration's buffers, as every sparse.linalg solve makes them; an iteration the calls its method has products and
preconditioners, each a whole assembly of the asker's and one indirect call. No state.

A RIGHT SIDE OF ANY SIZE: b is the asker's as it is, and the solvers bring one whose squares would leave float32 into range themselves
(spectral/krylov.mojo THE SCALE); the size of A is the asker's to keep, since a product shows none."""
from core.entry_table import EntryRef, entry_ref_call
from core.neural_context import process_ctx
from core.native_descriptor_abi import NativeDescriptorCall
from core.structured_context import STRUCTURED_CTX_SLOT
from operators.words import operator_identity
from core.called_words import CALLED_ANSWER, CALLED_CG, CALLED_GMRES, CALLED_MINRES, CALLED_PRECONDITION, CALLED_PRODUCT, CalledAsk
from spectral.host.krylov_host import KrylovHostOps
from spectral.krylov import (
    KB_X, KrylovAsk, KrylovCsr, KrylovMatrices, KrylovOps, KrylovWords, OF_A, OF_M, PRE_MATRIX, PRE_NONE, gmres_sizes, gmres_solve, minres_sizes,
    minres_solve,
)
from spectral.krylov_device import KrylovDeviceOps
from spectral.krylov_short import SHORT_BICGSTAB, SHORT_CG, short_sizes, short_solve


struct CalledOps[O: KrylovOps & Movable & Deinitable](KrylovOps):
    """The ops of `inner` but for the matrix' product and the preconditioner's, which the asker makes."""
    var inner: Self.O
    var entry: EntryRef
    var asker: Int

    def __init__(out self, var inner: Self.O, entry: EntryRef, asker: Int):
        self.inner = inner^
        self.entry = entry
        self.asker = asker

    def ask(self, operation: Int, src: Int, dst: Int) raises:
        var at: Array[Int, 3] = [self.asker, src, dst]
        var words: Array[Int, 0] = []
        var none: Array[Float64, 0] = []
        _ = entry_ref_call(self.entry, operation, at, words, none)

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        self.inner.dot(slot, a, b, count)

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        self.inner.product(dst, a, b, m, n, k, op)

    def reserve(mut self, m: Int, n: Int, k: Int) raises:
        self.inner.reserve(m, n, k)

    def apply[OF: Int](mut self, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        comptime assert OF == OF_A or OF == OF_M, "spectral/called_run.mojo: a solver that asks for the matrix or its preconditioner alone"
        self.ask(CALLED_PRODUCT if OF == OF_A else CALLED_PRECONDITION, self.inner.place(src, src_at), self.inner.place(dst, dst_at))

    def cells[CELL: Int, S: Int, T: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int, b_at: Int) raises:
        self.inner.cells[CELL, S, T](dst, dst_at, count, a, a_at, b, b_at)

    def step[STEP: Int](mut self, a: Int, b: Int, j: Int) raises:
        self.inner.step[STEP](a, b, j)

    def hashed(mut self, dst: Int, count: Int, seed: UInt64) raises:
        self.inner.hashed(dst, count, seed)

    def diagonal(mut self, dst: Int) raises:
        raise Error("RuntimeError: mojolearn core: a matrix known by its product has no diagonal to read")

    def read(mut self, mut words: List[Float32]) raises:
        self.inner.read(words)

    def said(self, mut words: List[Float32]):
        self.inner.said(words)

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        self.inner.put(dst, src, count)

    def take(mut self, dst: Int, src: KrylovWords, count: Int) raises:
        self.inner.take(dst, src, count)

    def give(mut self, src: Int, count: Int, dst: KrylovWords) raises:
        self.inner.give(src, count, dst)

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        self.inner.load(dst, words, count)

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        self.inner.fetch(src, count, dst)

    def place(self, b: Int, at: Int) -> Int:
        return self.inner.place(b, at)

    def largest(mut self, b: Int, count: Int) raises -> Float32:
        return self.inner.largest(b, count)

    def ldexp(mut self, b: Int, count: Int, k: Int) raises:
        self.inner.ldexp(b, count, k)

    def schur(mut self, n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
        self.inner.schur(n, h, t, z)

    def reorder(mut self, n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
        self.inner.reorder(n, t, z, sort, level)

    def eigen(mut self, n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
        self.inner.eigen(n, t, w, v)

    def ritz(mut self, src: Int, d: Int, q: Int, k: Int, largest: Bool, dst: Int, said: Int, said_at: Int, again: Bool) raises:
        self.inner.ritz(src, d, q, k, largest, dst, said, said_at, again)

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: KrylovWords) raises:
        self.inner.turned(re, im, n, k, dst)


def _run[O: KrylovOps & Movable & Deinitable](mut ask: CalledAsk, var inner: O, there: Bool) raises:
    # the thin C function at that address (capi/split/front/decomposition/seam_iteration_factor.mojo's form)
    var word = ask.code
    var call = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    var ops = CalledOps[O](inner^, EntryRef(call, 0), ask.asker)
    var what = KrylovAsk(KrylovWords(ask.b, there), KrylovWords(0), ask.rtol, ask.atol, Float32(0), Float32(0), Float32(0), Float32(0), ask.maxiter,
                         ask.restart, PRE_MATRIX if ask.with_m else PRE_NONE, False, False, 0, False, False, False, False)
    if ask.method == CALLED_GMRES:
        ask.info = gmres_solve(ops, ask.n, what)
    elif ask.method == CALLED_MINRES:
        ask.info = minres_solve(ops, ask.n, what)
    elif ask.method == CALLED_CG:
        ask.info = short_solve[SHORT_CG](ops, ask.n, what)
    else:
        ask.info = short_solve[SHORT_BICGSTAB](ops, ask.n, what)
    ops.ask(CALLED_ANSWER, ops.place(KB_X, 0), 0)


def called_solve[DEVICE: Bool](mut ask: CalledAsk) raises:
    """The solve that `ask` holds, on the column DEVICE names."""
    var known = PRE_MATRIX if ask.with_m else PRE_NONE
    var sizes: List[Int]
    if ask.method == CALLED_GMRES:
        sizes = gmres_sizes(ask.n, ask.restart, known)
    elif ask.method == CALLED_MINRES:
        sizes = minres_sizes(ask.n, known)
    else:
        sizes = short_sizes(SHORT_CG if ask.method == CALLED_CG else SHORT_BICGSTAB, ask.n, known)
    # the matrix the ops size themselves by, and never read: the identity
    var words = operator_identity(ask.n)
    var matrices = KrylovMatrices.of(KrylovCsr.operator(ask.n, ask.n, Int(words.unsafe_ptr()), len(words)))
    comptime if DEVICE:
        var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
        var inner = KrylovDeviceOps(ctx, matrices, sizes, ask.restart + 1 if ask.method == CALLED_GMRES else 0)
        _ = len(words)  # read through its address above
        try:
            _run[KrylovDeviceOps](ask, inner^, True)
        finally:
            ctx.synchronize()  # (the answer's copy, and every launch over the ops' buffers)
    else:
        var inner = KrylovHostOps(matrices, sizes)
        _run[KrylovHostOps](ask, inner^, False)
        _ = len(words)  # read through its address above
