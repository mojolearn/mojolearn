# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A TAPE UNDER CONSTRUCTION (manifoldopt/words.mojo THE INSTRUCTIONS): registers, constants and instructions, written on the host once a call.
Each method states one matrix operation and answers the register of what it makes, so a manifold's formula reads as its mathematics
(manifoldopt/manifolds.mojo). Registers a tape needs only on the way are given back at the end of the formula (`mark`, `back`).

Host; once a call; the loops are over a call's instructions. No state of the module."""
from core.d64_words import dw
from manifoldopt.words import (
    MF_RECIP, MI_DET, MI_DIAG, MI_DOTS, MI_EXPM, MI_EYE, MI_FILL, MI_GAPS, MI_HAD, MI_LIN, MI_LYAP, MI_MAP, MI_NARROW, MI_PROD, MI_PUT, MI_QR,
    MI_SOLVE, MI_SPREAD, MI_SVD, MI_SYM, MI_SYMF, MI_TURN, MI_WIDER, MI_WORDS, MO_SEGS, NU_HEAD,
)
from manifoldopt.tape_cells import svd_words


struct Tape(Movable):
    var ins: List[Int32]
    var num: List[UInt64]        # the settings' places (NU_*), then the tapes' constants
    var top: Int                 # the first free register
    var most: Int                # the registers' words
    var segs: List[Int]          # first instruction and count, a tape
    var open: Int                # the tape being written

    def __init__(out self):
        self.ins = List[Int32]()
        self.num = List[UInt64](length=NU_HEAD, fill=UInt64(0))
        self.top = 0
        self.most = 0
        self.segs = List[Int](length=2 * MO_SEGS, fill=0)
        self.open = -1

    # ------------------------------------------------------------ registers and tapes
    def reg(mut self, words: Int) -> Int:
        """A register of `words` words."""
        var at = self.top
        self.top += words
        self.most = max(self.most, self.top)
        return at

    def mark(self) -> Int:
        return self.top

    def back(mut self, mark: Int):
        """The registers made since `mark` are free again."""
        self.top = mark

    def begin(mut self, which: Int):
        self.open = which
        self.segs[2 * which] = len(self.ins) // MI_WORDS

    def end(mut self):
        self.segs[2 * self.open + 1] = len(self.ins) // MI_WORDS - self.segs[2 * self.open]
        self.open = -1

    def constant(mut self, value: Float64) -> Int:
        """The place of a constant among the numbers."""
        var word = dw(value)
        for k in range(NU_HEAD, len(self.num)):  # small-loop(a call's constants: a handful)
            if self.num[k] == word:
                return k
        self.num.append(word)
        return len(self.num) - 1

    def emit(mut self, op: Int, dst: Int, a: Int, b: Int, r: Int, k: Int, c: Int, f: Int):
        self.ins.append(Int32(op))
        self.ins.append(Int32(dst))
        self.ins.append(Int32(a))
        self.ins.append(Int32(b))
        self.ins.append(Int32(r))
        self.ins.append(Int32(k))
        self.ins.append(Int32(c))
        self.ins.append(Int32(f))

    # ------------------------------------------------------------ products
    def product(mut self, a: Int, b: Int, r: Int, k: Int, c: Int, flips: Int = 0) -> Int:
        """op(a) op(b), (r x k) (k x c); flips 1: a is stored k x r and read transposed, 2: b is stored c x k."""
        var dst = self.reg(r * c)
        self.emit(MI_PROD, dst, a, b, r, k, c, flips)
        return dst

    # ------------------------------------------------------------ elementwise
    def line(mut self, dst: Int, a: Int, b: Int, count: Int, factor: Float64, scalar: Int = -1):
        """dst = a + factor w[scalar] b; a = -1: without a. dst may be a or b."""
        var f = self.constant(factor)
        self.emit(MI_LIN, dst, a, b, count, scalar, 0, f)

    def plus(mut self, a: Int, b: Int, count: Int, factor: Float64 = 1.0, scalar: Int = -1) -> Int:
        var dst = self.reg(count)
        self.line(dst, a, b, count, factor, scalar)
        return dst

    def store(mut self, dst: Int, a: Int, count: Int):
        """dst = a."""
        self.emit(MI_PUT, dst, a, 0, 1, count, count, count)

    def times(mut self, a: Int, b: Int, count: Int) -> Int:
        var dst = self.reg(count)
        self.emit(MI_HAD, dst, a, b, count, 0, 0, 0)
        return dst

    def over(mut self, a: Int, b: Int, count: Int) -> Int:
        var dst = self.reg(count)
        self.emit(MI_HAD, dst, a, b, count, 0, 0, 1)
        return dst

    def map(mut self, a: Int, count: Int, which: Int) -> Int:
        """The function MF_* of each number."""
        var dst = self.reg(count)
        self.emit(MI_MAP, dst, a, 0, count, 0, 0, which)
        return dst

    def fill(mut self, dst: Int, count: Int, value: Float64):
        var f = self.constant(value)
        self.emit(MI_FILL, dst, 0, 0, count, 0, 0, f)

    # ------------------------------------------------------------ groups: the rows of a matrix, or its columns
    def dots(mut self, a: Int, b: Int, rows: Int, cols: Int, by_column: Bool) -> Int:
        """The products of the rows (or the columns) of two rows x cols matrices, a number each."""
        var groups = cols if by_column else rows
        var dst = self.reg(groups)
        self.emit(MI_DOTS, dst, a, b, groups, rows if by_column else cols, 0, 1 if by_column else 0)
        return dst

    def inner(mut self, dst: Int, a: Int, b: Int, count: Int):
        """The product of two registers, one number."""
        self.emit(MI_DOTS, dst, a, b, 1, count, 0, 0)

    def spread(mut self, a: Int, s: Int, rows: Int, cols: Int, by_column: Bool) -> Int:
        """a with each row (or column) times its number of s."""
        var dst = self.reg(rows * cols)
        self.emit(MI_SPREAD, dst, a, s, cols if by_column else rows, rows if by_column else cols, 0, 1 if by_column else 0)
        return dst

    def unit(mut self, dst: Int, a: Int, rows: Int, cols: Int, by_column: Bool, root: Int):
        """a with each row (or column) over its length. `root`: the function 1 / sqrt."""
        var squares = self.dots(a, a, rows, cols, by_column)
        var scale = self.map(squares, cols if by_column else rows, root)
        var made = self.spread(a, scale, rows, cols, by_column)
        self.store(dst, made, rows * cols)

    # ------------------------------------------------------------ square matrices and factorizations
    def symmetric(mut self, a: Int, n: Int) -> Int:
        var dst = self.reg(n * n)
        self.emit(MI_SYM, dst, a, 0, n, 0, 0, 0)
        return dst

    def skew(mut self, a: Int, n: Int) -> Int:
        var dst = self.reg(n * n)
        self.emit(MI_SYM, dst, a, 0, n, 0, 0, 1)
        return dst

    def eye(mut self, a: Int, n: Int, value: Float64) -> Int:
        """a + value I; a = -1: value I."""
        var dst = self.reg(n * n)
        var f = self.constant(value)
        self.emit(MI_EYE, dst, a, 0, n, 0, 0, f)
        return dst

    def turned(mut self, a: Int, rows: Int, cols: Int) -> Int:
        """The transpose of a rows x cols matrix."""
        var dst = self.reg(rows * cols)
        self.emit(MI_TURN, dst, a, 0, rows, 0, cols, 0)
        return dst

    def put(mut self, dst: Int, across: Int, a: Int, rows: Int, cols: Int):
        """The rows x cols matrix a as a block of a matrix whose rows hold `across` numbers, its corner at dst."""
        self.emit(MI_PUT, dst, a, 0, rows, across, cols, cols)

    def emit_block(mut self, dst: Int, a: Int, rows: Int, cols: Int, across: Int):
        """A rows x cols block, its corner at a, of a matrix whose rows hold `across` numbers, as a matrix of its own."""
        self.emit(MI_PUT, dst, a, 0, rows, cols, cols, across)

    def orthonormal(mut self, a: Int, rows: Int, cols: Int, mut upper: Int) -> Int:
        """The Q of a; `upper`: the register of its R."""
        var dst = self.reg(rows * cols)
        upper = self.reg(2 * cols * cols)
        self.emit(MI_QR, dst, a, upper, rows, 0, cols, 0)
        return dst

    def of_symmetric(mut self, a: Int, n: Int, which: Int) -> Int:
        """The function MF_* of a symmetric matrix."""
        var dst = self.reg(n * n)
        var work = self.reg(4 * n * n + 2 * n)
        self.emit(MI_SYMF, dst, a, work, n, 0, 0, which)
        return dst

    def of_same(mut self, a: Int, n: Int, which: Int) -> Int:
        """Another function of the matrix that `of_symmetric` was just asked one of (it is the last instruction), from the eigenvalues and
        vectors that one left: a matrix is taken apart once."""
        var work = Int(self.ins[len(self.ins) - MI_WORDS + 3])
        var dst = self.reg(n * n)
        self.emit(MI_SYMF, dst, a, work, n, 1, 0, which)
        return dst

    def solved(mut self, a: Int, b: Int, n: Int, cols: Int) -> Int:
        """a^-1 b, a symmetric positive definite."""
        var dst = self.reg(n * cols)
        var work = self.reg(n * n)
        self.emit(MI_SOLVE, dst, a, b, n, work, cols, 0)
        return dst

    def lyapunov(mut self, a: Int, b: Int, n: Int) -> Int:
        """x of a x + x a = b, a symmetric."""
        var dst = self.reg(n * n)
        var work = self.reg(4 * n * n + n)
        self.emit(MI_LYAP, dst, a, b, n, work, 0, 0)
        return dst

    def exponential(mut self, a: Int, n: Int) -> Int:
        var dst = self.reg(n * n)
        var work = self.reg(3 * n * n)
        self.emit(MI_EXPM, dst, a, work, n, 0, 0, 0)
        return dst

    def singular(mut self, a: Int, rows: Int, cols: Int, k: Int, mut values: Int) -> Int:
        """The left vectors (rows x k) of the k largest singular values; `values`: their register, the right vectors (cols x k)
        behind them."""
        var dst = self.reg(rows * k)
        values = self.reg(svd_words(rows, cols, k))
        self.emit(MI_SVD, dst, a, values, rows, k, cols, 0)
        return dst

    def proper(mut self, a: Int, n: Int) -> Int:
        """The orthogonal a with its first two columns exchanged where its determinant is -1."""
        var dst = self.reg(n * n)
        var work = self.reg(n * n)
        self.emit(MI_DET, dst, a, work, n, 0, 0, 0)
        return dst

    def wider(mut self, a: Int, n: Int) -> Int:
        """The real 2 n x 2 n form of a complex n x n matrix: products, transposes and factorizations of the one are those of the other."""
        var dst = self.reg(4 * n * n)
        self.emit(MI_WIDER, dst, a, 0, n, 0, 0, 0)
        return dst

    def narrow(mut self, dst: Int, a: Int, n: Int):
        self.emit(MI_NARROW, dst, a, 0, n, 0, 0, 0)

    def gaps(mut self, s: Int, n: Int) -> Int:
        var dst = self.reg(n * n)
        self.emit(MI_GAPS, dst, s, 0, n, 0, 0, 0)
        return dst

    def diagonal(mut self, a: Int, n: Int) -> Int:
        var dst = self.reg(n * n)
        self.emit(MI_DIAG, dst, a, 0, n, 0, 0, 0)
        return dst

    def reciprocal(mut self, a: Int, count: Int) -> Int:
        return self.map(a, count, MF_RECIP)
