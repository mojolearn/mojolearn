# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SPREAD INTEGRATION IS ASKED (lane S11), a leaf: words only, so integrate.solve_ivp's side (optimize/stiff_call.mojo), which reads
the call and lowers its programs, compiles none of the steps. The value is the caller's, lent by its address through SEAM_STIFF_SOLVE for
one call; every address in it is read before that call returns, and `result` gets the handle of the answer.

    M dy/dt = L y + f(t, y) + g(t, y)

M: `mass` (absent: the identity); L: `linear` (absent: 0); f: `fun`, and g: `beside`, the part an additive or exponential method takes
explicitly (the other methods have no g: their whole right side is L y + f)."""

comptime STIFF_BDF = 0
comptime STIFF_RADAU = 1
comptime STIFF_ARK = 2
comptime STIFF_EULER = 3
comptime STIFF_ETDRK4 = 4

#: how a linear system is solved: a sparse factorization, or a Krylov iteration that never makes the matrix
comptime SOLVE_SPARSE = 0
comptime SOLVE_GMRES = 1
comptime SOLVE_BICGSTAB = 2
comptime SOLVE_CG = 3

#: the iteration's preconditioner
comptime STIFF_PRE_NONE = 0
comptime STIFF_PRE_JACOBI = 1
comptime STIFF_PRE_ILU = 2
comptime STIFF_PRE_GIVEN = 3


struct StiffMatrix(ImplicitlyCopyable, Movable):
    """An (n, n) argument where it lies: a matrix (dense float32 or a sparse descriptor, as `dtype` says) or a linear operator's `words`
    words. Address 0: not given."""

    var address: Int
    var dtype: Int
    var words: Int  # above 0: an operator

    def __init__(out self, address: Int = 0, dtype: Int = 0, words: Int = 0):
        self.address = address
        self.dtype = dtype
        self.words = words

    @always_inline
    def given(self) -> Bool:
        return self.address != 0

    @always_inline
    def acting(self) -> Bool:
        return self.words > 0


struct StiffAsk(Movable):
    var method: Int
    var solver: Int
    var pre: Int
    var n: Int
    var B: Int
    var is_batch: Bool
    # the clock: the time of f is t0 + sign tl, tl from 0 to span
    var t0: Float64
    var tf: Float64
    var times: List[Float32]  # the times tl of the answer's columns, ascending; none: the solver's own steps
    var t_eval: Int  # those times as the caller gave them, float64 (0: none)
    var rtol: Float32
    var atol: List[Float32]
    var max_step: Float32
    var first_step: Float32
    var most_steps: Int
    var y0: Int  # (B, n) float32 words, on the device where y0_there says so
    var y0_there: Bool
    # the programs' plans (usermodel/words.mojo), each over (t, y, args); empty: that part is not given
    var fun: List[Float32]
    var beside: List[Float32]
    var args: List[Float32]
    var linear: StiffMatrix
    var mass: StiffMatrix
    var given: StiffMatrix  # STIFF_PRE_GIVEN's: the caller's M
    var structure: StiffMatrix  # the places f's Jacobian fills
    var notices: List[String]
    # the gradient (stiff/adjoint.mojo): the cotangent of y, in y's own shape and place, 0: an integration is asked. `pull`: f's gradient in
    # y and args, a program of (t, y, args, w)
    var cotangent: Int
    var cotangent_there: Bool
    var columns: Int  # the cotangent's times
    var pull: List[Float32]
    var pull_beside: List[Float32]  # and g's
    var result: Int

    def __init__(out self, method: Int, n: Int, B: Int):
        self.method = method
        self.solver = SOLVE_SPARSE
        self.pre = STIFF_PRE_NONE
        self.n = n
        self.B = B
        self.is_batch = False
        self.t0 = 0.0
        self.tf = 0.0
        self.times = List[Float32]()
        self.t_eval = 0
        self.rtol = Float32(1e-3)
        self.atol = List[Float32]()
        self.max_step = Float32(0)
        self.first_step = Float32(0)
        self.most_steps = 100000
        self.y0 = 0
        self.y0_there = False
        self.fun = List[Float32]()
        self.beside = List[Float32]()
        self.args = List[Float32]()
        self.linear = StiffMatrix()
        self.mass = StiffMatrix()
        self.given = StiffMatrix()
        self.structure = StiffMatrix()
        self.notices = List[String]()
        self.cotangent = 0
        self.cotangent_there = False
        self.columns = 0
        self.pull = List[Float32]()
        self.pull_beside = List[Float32]()
        self.result = 0

    @always_inline
    def span(self) -> Float32:
        return Float32(abs(self.tf - self.t0))

    @always_inline
    def sign(self) -> Float32:
        return Float32(1.0) if self.tf >= self.t0 else Float32(-1.0)

    @always_inline
    def time(self, tl: Float32) -> Float64:
        """The caller's time at tl."""
        if tl == self.span():
            return self.tf
        return self.t0 + Float64(tl) if self.tf >= self.t0 else self.t0 - Float64(tl)
