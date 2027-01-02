# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SPREAD INTEGRATION IS ASKED (lane S11), a leaf: words only, so integrate.solve_ivp's side (optimize/stiff_call.mojo), which reads
the call and lowers its programs, compiles none of the steps. The value is the caller's, lent by its address through SEAM_STIFF_SOLVE for
one call; every address in it is read before that call returns, and `fields` gets the answer. Imports the floor's result arrays alone.

    M dy/dt = L y + f(t, y) + g(t, y)

M: `mass` (absent: the identity); L: `linear` (absent: 0); f: `fun`, and g: `beside`, the part an additive or exponential method takes
explicitly (of any other method g is a part of the one right side).

THE WORD (lane S10c). `wide`: the integration is float64's, y0, args and the two programs' plans (`fun_wide`, `beside_wide`) its 64-bit words; else
float32's. The clock's and the tolerances' numbers stand here as float64, each the number its word holds, and are read as the word asked for."""
from core.d64_words import dv, dw
from core.result_store import ResultArray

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
#: the call named none: the factorization where every entry's place is known, else GMRES (stiff/run.mojo `solver_of`)
comptime SOLVE_AUTO = 4

#: the iteration's preconditioner
comptime STIFF_PRE_NONE = 0
comptime STIFF_PRE_JACOBI = 1
comptime STIFF_PRE_ILU = 2
comptime STIFF_PRE_GIVEN = 3


@always_inline
def stiff_word[W: DType](x: Float64) -> Scalar[W]:
    """A number of the ask as a word of the integration. Host alone."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dw(x))
    else:
        return rebind[Scalar[W]](Float32(x))


struct StiffMatrix(ImplicitlyCopyable, Movable):
    """An (n, n) argument where it lies: a matrix (dense float32 or float64 or a sparse descriptor, as `dtype` says) or a linear operator's
    `words` words. Address 0: not given."""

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
    var wide: Bool  # (module note THE WORD)
    var times: List[Float64]  # the times tl of the answer's columns, ascending; none: the solver's own steps
    var t_eval: Int  # those times as the caller gave them, float64 (0: none)
    var rtol: Float64
    var atol: List[Float64]
    var max_step: Float64
    var first_step: Float64
    var most_steps: Int
    var y0: Int  # (B, n) words, on the device where y0_there says so
    var y0_there: Bool
    # the programs' plans (usermodel/words.mojo), each over (t, y, args); empty: that part is not given
    var fun: List[Float32]
    var beside: List[Float32]
    var fun_wide: List[UInt64]
    var beside_wide: List[UInt64]
    var args: Int  # args' numbers, words where args_there says
    var args_there: Bool
    var nargs: Int
    var linear: StiffMatrix
    var mass: StiffMatrix
    var given: StiffMatrix  # STIFF_PRE_GIVEN's: the caller's M
    var structure: StiffMatrix  # the places f's Jacobian fills
    var contour: Int  # an exponential method's points of its contour, even (0: the method's own number)
    var notices: List[String]
    # the gradient (stiff/adjoint.mojo): the cotangent of y, in y's own shape and place, 0: an integration is asked. `pull`: f's gradient in
    # y and args, a program of (t, y, args, w)
    var cotangent: Int
    var cotangent_there: Bool
    var slope_cotangent: Int  # and that of dy, where the derivatives are integrated (0: none)
    var slope_cotangent_there: Bool
    var columns: Int  # the cotangent's times
    var pull: List[Float32]
    var pull_beside: List[Float32]  # and g's
    var stored: Bool  # the gradient also in the numbers that `linear` and `mass` store
    # the derivatives of y in y0 and in args, integrated beside it (integrate.forward_sensitivity): `slopes` of each of `points` states, 0: none is
    # asked. The B vectors are then the points' states and behind them their derivatives, all the states' a derivative: B = points (1 + slopes);
    # y's field is two, y (n, times) and dy (n, slopes, times), the states' axis in front of a batch's. Without them points is B
    var points: Int
    var slopes: Int
    var of_y0: Bool
    var of_args: Bool
    var fields: List[ResultArray]  # THE ANSWER: the fields of the call's result, which the asker mints

    def __init__(out self, method: Int, n: Int, B: Int):
        self.method = method
        self.solver = SOLVE_SPARSE
        self.pre = STIFF_PRE_NONE
        self.n = n
        self.B = B
        self.is_batch = False
        self.t0 = 0.0
        self.tf = 0.0
        self.wide = False
        self.times = List[Float64]()
        self.t_eval = 0
        self.rtol = 1e-3
        self.atol = List[Float64]()
        self.max_step = 0.0
        self.first_step = 0.0
        self.most_steps = 2147483647  # (no limit: an integration ends by its span or by a step below the spacing of numbers)
        self.y0 = 0
        self.y0_there = False
        self.fun = List[Float32]()
        self.beside = List[Float32]()
        self.fun_wide = List[UInt64]()
        self.beside_wide = List[UInt64]()
        self.args = 0
        self.args_there = False
        self.nargs = 0
        self.linear = StiffMatrix()
        self.mass = StiffMatrix()
        self.given = StiffMatrix()
        self.structure = StiffMatrix()
        self.contour = 0
        self.notices = List[String]()
        self.cotangent = 0
        self.cotangent_there = False
        self.slope_cotangent = 0
        self.slope_cotangent_there = False
        self.columns = 0
        self.pull = List[Float32]()
        self.pull_beside = List[Float32]()
        self.stored = False
        self.points = B
        self.slopes = 0
        self.of_y0 = False
        self.of_args = False
        self.fields = List[ResultArray]()

    @always_inline
    def span[W: DType = DType.float32](self) -> Scalar[W]:
        return stiff_word[W](abs(self.tf - self.t0))

    @always_inline
    def sign[W: DType = DType.float32](self) -> Scalar[W]:
        return stiff_word[W](1.0 if self.tf >= self.t0 else -1.0)

    def words[W: DType = DType.float32](self, numbers: List[Float64]) -> List[Scalar[W]]:
        """`times` or `atol` as words."""
        var made = List[Scalar[W]](capacity=len(numbers))
        for k in range(len(numbers)):  # admission: the call's times, or its tolerances
            made.append(stiff_word[W](numbers[k]))
        return made^

    @always_inline
    def time[W: DType, //](self, tl: Scalar[W]) -> Float64:
        """The caller's time at tl."""
        if tl == self.span[W]():
            return self.tf
        var t: Float64
        comptime if W == DType.uint64:
            t = dv(rebind[UInt64](tl))
        else:
            t = Float64(rebind[Float32](tl))
        return self.t0 + t if self.tf >= self.t0 else self.t0 - t

    def plan[W: DType](self, beside: Bool) -> List[Scalar[W]]:
        """The plan of f, or of g, in the integration's word."""
        comptime if W == DType.uint64:
            if beside:
                return rebind[List[Scalar[W]]](self.beside_wide).copy()
            return rebind[List[Scalar[W]]](self.fun_wide).copy()
        else:
            if beside:
                return rebind[List[Scalar[W]]](self.beside).copy()
            return rebind[List[Scalar[W]]](self.fun).copy()
