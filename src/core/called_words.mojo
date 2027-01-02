# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A KRYLOV SOLVE OF A MATRIX KNOWN ONLY BY ITS PRODUCT IS ASKED (lane S12, 2027-01-01), a leaf: the words alone, so the unit that asks
(the nonlinear solves of finite elements: fem/solve.mojo) and the front, whose seam hands the request on, compile no
solver. spectral/called_run.mojo answers, through spectral/seam_called_solve.mojo.

THE PRODUCT is a C function of the asker's, called once a product, in the form of every native entry: operation CALLED_PRODUCT, CALLED_PRECONDITION
or CALLED_ANSWER, addresses [the asker's own word, src, dst], float32 vectors of the system's order on this library's column. It enqueues
on the structured solves' queue (core/structured_context.mojo), which the solver runs on too, and need not wait."""

#: dst = A src
comptime CALLED_PRODUCT = 0
#: dst = M src, M near the inverse of A
comptime CALLED_PRECONDITION = 1
#: the solution stands at src until this returns and what it enqueued has run (dst is 0)
comptime CALLED_ANSWER = 2

comptime CALLED_GMRES = 0
comptime CALLED_BICGSTAB = 1
comptime CALLED_CG = 2
comptime CALLED_MINRES = 3


struct CalledAsk(Movable):
    """One solve of A x = b from x = 0, and in `info` its answer: 0 where norm(b - A x) is at most max(rtol norm(b), atol)."""
    var n: Int
    var method: Int
    var b: Int         # the address of n float32 words on the column
    var code: Int      # the address of the product's C function
    var asker: Int     # the word it is handed
    var with_m: Bool
    var rtol: Float32
    var atol: Float32
    var maxiter: Int   # of GMRES the restart cycles
    var restart: Int
    var info: Int

    def __init__(out self, n: Int, method: Int, b: Int, code: Int, asker: Int, with_m: Bool, rtol: Float32, maxiter: Int, restart: Int):
        self.n = n
        self.method = method
        self.b = b
        self.code = code
        self.asker = asker
        self.with_m = with_m
        self.rtol = rtol
        self.atol = Float32(0)
        self.maxiter = maxiter
        self.restart = restart
        self.info = -1
