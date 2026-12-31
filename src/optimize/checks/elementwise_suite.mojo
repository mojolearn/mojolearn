# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native check of scipy.optimize.elementwise's bodies on the host (suite body only, `run_checks`; the TestSuite entry is
checks/native_tests/elementwise_check.mojo): A THOUSAND INDEPENDENT PROBLEMS AT ONCE, in float32 and in float64.

Problem k is Kepler's equation E - e sin(E) = M for an orbit of its own, e from 0 to 0.9 and M from 0 to 3. f changes sign between
M - 1 and M + 1, since e < 1. Its integral g(x) = x^2 / 2 + e cos(x) - M x has the root as its one minimum, so the same thousand
numbers come out of the minimizer, in the brackets that the bracket search grows from M.

    roots        every status is 0 and |E - e sin(E) - M| is at rounding
    alone        element k run alone, and the elements run in the opposite order, give the words of the batch
    minima       the brackets hold, and the minima are the roots to the square root of the precision
    gradients    dE/dM = 1 / (1 - e cos(E)), dE/de = sin(E) / (1 - e cos(E)), of the roots and of the minima;
                 in float64 also beside a central difference of the search"""
from std.math import cos, sin, sqrt
from checks.native_tests.testsuite_cases import require
from autograd.program_literals import ProgramLiterals
from optimize.elementwise_call import ElementCall, ElementSource
from optimize.elementwise_host import ew_pull_host, ew_search_host
from optimize.elementwise_words import EW_BRACKET_MINIMUM, EW_MINIMUM, EW_ROOT, ew_own, ew_points
from optimize.program_work import program_work
from usermodel.lower import um_lower_record, um_plan_header, um_widen_plan
from usermodel.words import UH_SLOTS

comptime COUNT = 1000

# a program record's operations (usermodel/lower.mojo THE LANGUAGE)
comptime _ADD = 2
comptime _SUB = 3
comptime _MUL = 4
comptime _SCALE = 12
comptime _SIN = 61
comptime _COS = 62


def _equation() raises -> List[Float32]:
    """The plan of (x, e, m) -> x - e sin(x) - m."""
    var xi: List[Int64] = [
        1,                    # version
        3, 1, 1, 1, 1, 1, 1,  # three inputs, (1,) each
        0,                    # no parameter
        4,                    # four nodes
        _SIN, 1, 0, 0, 0,     # node 0 (ref 3)
        _MUL, 2, 1, 3, 0, 0,  # node 1 (ref 4)
        _SUB, 2, 0, 4, 0, 0,  # node 2 (ref 5)
        _SUB, 2, 5, 2, 0, 0,  # node 3 (ref 6)
        1, 6, 1, 1,           # one output, node 3, (1,)
    ]
    var xf = List[Float32]()
    var held = List[Float32]()
    return um_lower_record(xi, xf, held, "elementwise check")


def _integral() raises -> List[Float32]:
    """The plan of (x, e, m) -> x^2 / 2 + e cos(x) - m x."""
    var xi: List[Int64] = [
        1,                    # version
        3, 1, 1, 1, 1, 1, 1,  # three inputs, (1,) each
        0,                    # no parameter
        7,                    # seven nodes
        _MUL, 2, 0, 0, 0, 0,  # node 0 (ref 3)
        _SCALE, 1, 3, 0, 1,   # node 1 (ref 4)
        _COS, 1, 0, 0, 0,     # node 2 (ref 5)
        _MUL, 2, 1, 5, 0, 0,  # node 3 (ref 6)
        _ADD, 2, 4, 6, 0, 0,  # node 4 (ref 7)
        _MUL, 2, 2, 0, 0, 0,  # node 5 (ref 8)
        _SUB, 2, 7, 8, 0, 0,  # node 6 (ref 9)
        1, 9, 1, 1,           # one output, node 6, (1,)
    ]
    var xf: List[Float32] = [0.5]
    var held = List[Float32]()
    return um_lower_record(xi, xf, held, "elementwise check")


# (T is a list's numbers, W the word a call computes in: float32 and float32, or float64 and uint64)


def _made[W: DType](plan: List[Float32], stride: Int, count: Int) raises -> ElementCall[W]:
    """A call of `count` elements of the program."""
    var words = List[Scalar[W]](capacity=len(plan))
    comptime if W == DType.uint64:
        var wide = um_widen_plan(plan, ProgramLiterals())  # (0.5 is float32's own)
        for k in range(len(wide)):  # small-loop(the program's words)
            words.append(rebind[Scalar[W]](wide[k]))
    else:
        for k in range(len(plan)):  # small-loop(the program's words)
            words.append(rebind[Scalar[W]](plan[k]))
    var shape: List[Int] = [count]
    return ElementCall[W](words^, um_plan_header(plan, UH_SLOTS), program_work(plan), 2, stride, shape)


def _give[T: DType, W: DType](mut call: ElementCall[W], values: List[Scalar[T]], first: Int, count: Int, word: Int):
    """`count` numbers of a list, from `first` on, as the word `word` of the elements."""
    var address = Int(values.unsafe_ptr().unsafe_offset(first))
    call.source(ElementSource(address, count, T == DType.float64, False, word), [1])


struct _Found[T: DType](Movable):
    """What a search answered."""

    var x: List[Scalar[Self.T]]
    var value: List[Scalar[Self.T]]
    var bracket: List[Scalar[Self.T]]
    var values: List[Scalar[Self.T]]
    var status: List[Int32]
    var nit: List[Int32]
    var nfev: List[Int32]
    var success: List[UInt8]

    def __init__(out self, count: Int):
        self.x = List[Scalar[Self.T]](length=count, fill=Scalar[Self.T](0))
        self.value = List[Scalar[Self.T]](length=count, fill=Scalar[Self.T](0))
        self.bracket = List[Scalar[Self.T]](length=3 * count, fill=Scalar[Self.T](0))
        self.values = List[Scalar[Self.T]](length=3 * count, fill=Scalar[Self.T](0))
        self.status = List[Int32](length=count, fill=Int32(99))
        self.nit = List[Int32](length=count, fill=Int32(0))
        self.nfev = List[Int32](length=count, fill=Int32(0))
        self.success = List[UInt8](length=count, fill=UInt8(0))


def _searched[T: DType, W: DType](kind: Int, plan: List[Float32], starts: List[Scalar[T]], e: List[Scalar[T]], m: List[Scalar[T]],
                        first: Int, count: Int, total: Int) raises -> _Found[T]:
    """Elements first .. first + count - 1 of a search from `starts`: its points one behind another, `total` numbers each."""
    var own = ew_own(kind)
    var call = _made[W](plan, own + 2, count)
    call.kind = kind
    call.limit = 1000
    var points = 1 if kind == EW_BRACKET_MINIMUM else ew_points(kind)
    for k in range(points):  # small-loop(the points of a bracket)
        _give[T, W](call, starts, k * total + first, count, k)
        call.given |= 1 << k
    _give[T, W](call, e, first, count, own)
    _give[T, W](call, m, first, count, own + 1)
    # xatol, xrtol, fatol, frtol: 4 eps on a root's x, sqrt(eps) on a minimum's
    var least = Float64(2.2250738585072014e-308) if T == DType.float64 else Float64(1.1754943508222875e-38)
    var eps = Float64(2.220446049250313e-16) if T == DType.float64 else Float64(1.1920928955078125e-07)
    var root_eps = Float64(1.4901161193847656e-08) if T == DType.float64 else Float64(0.00034526698300124393)
    var settings: List[Scalar[T]] = [Scalar[T](least), Scalar[T](root_eps if kind == EW_MINIMUM else 4.0 * eps), Scalar[T](least),
                                     Scalar[T](0)]
    for k in range(4):  # small-loop(the four tolerances)
        call.settings.append(settings.unsafe_ptr().unsafe_bitcast[Scalar[W]]()[unsafe_offset=k])
    _ = len(settings)
    var found = _Found[T](count)
    call.found = Int(found.x.unsafe_ptr())
    call.value = Int(found.value.unsafe_ptr())
    call.bracket = Int(found.bracket.unsafe_ptr())
    call.values = Int(found.values.unsafe_ptr())
    call.status = Int(found.status.unsafe_ptr())
    call.nit = Int(found.nit.unsafe_ptr())
    call.nfev = Int(found.nfev.unsafe_ptr())
    call.success = Int(found.success.unsafe_ptr())
    require(not ew_search_host[W](call), "a factor was refused")
    _ = len(starts)
    _ = len(e)
    _ = len(m)
    return found^


def _gradients[T: DType, W: DType](minimum: Bool, plan: List[Float32], x: List[Scalar[T]], e: List[Scalar[T]],
                         m: List[Scalar[T]]) raises -> List[Scalar[T]]:
    """The gradient of every x in its own e, then in its own m."""
    var ones = List[Scalar[T]](length=COUNT, fill=Scalar[T](1))
    var pulled = List[Scalar[T]](length=2 * COUNT, fill=Scalar[T](0))
    var call = _made[W](plan, 5, COUNT)
    call.minimum = minimum
    _give[T, W](call, x, 0, COUNT, 0)
    _give[T, W](call, ones, 0, COUNT, 1)
    _give[T, W](call, e, 0, COUNT, 3)
    _give[T, W](call, m, 0, COUNT, 4)
    call.pulled = Int(pulled.unsafe_ptr())
    ew_pull_host[W](call)
    _ = len(ones)
    _ = len(x)
    _ = len(e)
    _ = len(m)
    return pulled^


def _near(got: Float64, wanted: Float64, apart: Float64, text: String) raises:
    require(abs(got - wanted) <= apart, text + ": " + String(got) + " for " + String(wanted))


def _check[T: DType, W: DType](name: String, eps: Float64) raises:
    var equation = _equation()
    var integral = _integral()
    var e = List[Scalar[T]](capacity=COUNT)
    var m = List[Scalar[T]](capacity=COUNT)
    for k in range(COUNT):  # small-loop(the problems)
        e.append(Scalar[T](0.9 * (Float64((37 * k) % COUNT) + 0.5) / Float64(COUNT)))
        m.append(Scalar[T](3.0 * (Float64(k) + 0.5) / Float64(COUNT)))
    var ends = List[Scalar[T]](capacity=2 * COUNT)
    for side in range(2):  # small-loop(the two ends)
        for k in range(COUNT):  # small-loop(the problems)
            ends.append(m[k] + Scalar[T](1 if side == 1 else -1))
    # roots
    var roots = _searched[T, W](EW_ROOT, equation, ends, e, m, 0, COUNT, COUNT)
    for k in range(COUNT):  # small-loop(the problems)
        var x = Float64(roots.x[k])
        require(roots.status[k] == Int32(0) and roots.success[k] == UInt8(1), name + ": problem " + String(k) + " has the status "
                + String(roots.status[k]))
        # (the search ends within 4 eps |x| of the root, where the slope is under 2, and the terms are under 4)
        _near(x - Float64(e[k]) * sin(x) - Float64(m[k]), 0.0, 48.0 * eps, name + ", problem " + String(k) + ", what is left")
    # alone, and in the opposite order
    for k in range(0, COUNT, 97):  # small-loop(some of the problems)
        var alone = _searched[T, W](EW_ROOT, equation, ends, e, m, k, 1, COUNT)
        require(alone.x[0] == roots.x[k] and alone.value[0] == roots.value[k] and alone.nfev[0] == roots.nfev[k]
                and alone.bracket[0] == roots.bracket[k] and alone.bracket[1] == roots.bracket[COUNT + k],
                name + ": problem " + String(k) + " alone has other words than among the others")
    var e_back = List[Scalar[T]](capacity=COUNT)
    var m_back = List[Scalar[T]](capacity=COUNT)
    var ends_back = List[Scalar[T]](capacity=2 * COUNT)
    for k in range(COUNT):  # small-loop(the problems)
        e_back.append(e[COUNT - 1 - k])
        m_back.append(m[COUNT - 1 - k])
    for side in range(2):  # small-loop(the two ends)
        for k in range(COUNT):  # small-loop(the problems)
            ends_back.append(ends[side * COUNT + COUNT - 1 - k])
    var back = _searched[T, W](EW_ROOT, equation, ends_back, e_back, m_back, 0, COUNT, COUNT)
    for k in range(COUNT):  # small-loop(the problems)
        require(back.x[COUNT - 1 - k] == roots.x[k] and back.nit[COUNT - 1 - k] == roots.nit[k],
                name + ": problem " + String(k) + " has other words in the opposite order")
    # minima, in the brackets grown from M
    var grown = _searched[T, W](EW_BRACKET_MINIMUM, integral, m, e, m, 0, COUNT, COUNT)
    var brackets = List[Scalar[T]](capacity=3 * COUNT)
    for k in range(3 * COUNT):  # small-loop(the brackets' points)
        brackets.append(grown.bracket[k])
    for k in range(COUNT):  # small-loop(the problems)
        require(grown.status[k] == Int32(0), name + ": problem " + String(k) + " has no bracket")
        require(brackets[k] < brackets[COUNT + k] and brackets[COUNT + k] < brackets[2 * COUNT + k]
                and grown.values[COUNT + k] <= grown.values[k] and grown.values[COUNT + k] <= grown.values[2 * COUNT + k],
                name + ": problem " + String(k) + ": the three points are no bracket")
    var minima = _searched[T, W](EW_MINIMUM, integral, brackets, e, m, 0, COUNT, COUNT)
    # g, whose terms are under 8, is known to 40 eps, so two of its values tell x to sqrt(2 x 80 eps / (1 - e)), 1 - e >= 0.1,
    # and a search ends with two such points about the minimum
    var known = 2.0 * sqrt(1600.0 * eps)
    for k in range(COUNT):  # small-loop(the problems)
        require(minima.status[k] == Int32(0), name + ": problem " + String(k) + " has the minimum's status " + String(minima.status[k]))
        _near(Float64(minima.x[k]), Float64(roots.x[k]), known, name + ", problem " + String(k) + ", the minimum")
    # gradients, both at the roots
    for which in range(2):  # small-loop(the root's rule and the minimum's)
        var pulled = _gradients[T, W](True, integral, roots.x, e, m) if which == 1 else _gradients[T, W](False, equation, roots.x, e, m)
        for k in range(COUNT):  # small-loop(the problems)
            var x = Float64(roots.x[k])
            var slope = 1.0 - Float64(e[k]) * cos(x)
            # (the slope, 0.1 or more, is known to 4 eps: 40 eps of a quotient under 10)
            var apart = 1000.0 * eps
            _near(Float64(pulled[k]), sin(x) / slope, apart, name + ", problem " + String(k) + ", the gradient in e")
            _near(Float64(pulled[COUNT + k]), 1.0 / slope, apart, name + ", problem " + String(k) + ", the gradient in M")
        comptime if T == DType.float64:
            _difference[T, W](name, equation, ends, e, m, pulled)


def _difference[T: DType, W: DType](name: String, equation: List[Float32], ends: List[Scalar[T]], e: List[Scalar[T]],
                                    m: List[Scalar[T]], pulled: List[Scalar[T]]) raises:
    """The gradient in M beside a central difference of the search itself, M moved by h = 1e-5: it errs by h^2 / 6 times E''',
    which is under 3 / (1 - e cos(E))^5 <= 3e5, 5e-6, and by the roots' rounding over h, 1e-9."""
    var h = 1e-5
    var above = List[Scalar[T]](capacity=COUNT)
    var below = List[Scalar[T]](capacity=COUNT)
    for k in range(COUNT):  # small-loop(the problems)
        above.append(m[k] + Scalar[T](h))
        below.append(m[k] - Scalar[T](h))
    var up = _searched[T, W](EW_ROOT, equation, ends, e, above, 0, COUNT, COUNT)
    var down = _searched[T, W](EW_ROOT, equation, ends, e, below, 0, COUNT, COUNT)
    for k in range(COUNT):  # small-loop(the problems)
        _near(Float64(pulled[COUNT + k]), (Float64(up.x[k]) - Float64(down.x[k])) / (2.0 * h), 1e-5,
              name + ", problem " + String(k) + ", the gradient in M beside a difference")


def run_checks() raises:
    _check[DType.float32, DType.float32]("float32", 1.1920928955078125e-07)
    _check[DType.float64, DType.uint64]("float64", 2.220446049250313e-16)
