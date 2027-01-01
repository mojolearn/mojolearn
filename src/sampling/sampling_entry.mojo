# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.stats.sampling behind the C interface: the table "mojolearn.stats.sampling.v1" (core/schema/functions/stats_sampling.json).
SciPy's sampler classes are objects over these functions: a constructor is one of the setups, which answers a table (sampling/words.mojo),
and a method takes that table. OP_* below are the operations.

THE REQUEST (SAMPLING_FN_ADDRESSES, _INTS, _FLOATS):
  addresses k an array of _A_*: 0 dist (a law), 1 args, 2 domain, 3 table, 4 u, q or x, 5 loc, 6 scale, 7 construction points or the
            probabilities, 8 the given gradient (all float64); 9 size's numbers; 10 the column's companion of the laws (the route row's)
  ints      array k's rank at 9 k, its extents at 9 k + 1 ..; 81, 82 the dtype words of arrays 4 (of the probabilities, 7, where a call takes them) and 8; 83 .. 85 the handles of pdf, dpdf
            and cdf; 86 order; 87, 88 random_state and whether it is given; 89 the count of size's numbers; 90 x_error; 91 sample_size;
            92, 93 d and whether it is given; 94 qmc_engine's handle; 95 use_dars, or of a call that
            draws whether its draws stay on the device
  floats    0 mode, 1 center (NaN: None), 2 u_resolution, 3 pdf_area, 4 cdf_at_mode (NaN: None), 5 c, 6 max_squeeze_hat_ratio, 7 urn_factor
            or guide_factor, 8 umax, 9 vmin, 10 vmax

WHERE IT RUNS. The density is asked, and every draw made, on this library's column; the pieces of a table are put together on the host
(sampling/inverse_setup.mojo), which reads a table's head in every call. A probability or a number a session lends is read where it lies,
float32 widened there, and its answer stays there; the probabilities of a discrete table are read there too. Python-free; no
state; each function of this file once per call."""
from core.d64_words import D64_ONE, D64_ZERO, dto_int, dv, dw
from core.device_lent import LentAnswers, device_answer_end
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_companion, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_rank_shape, f5_shape_text,
)
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_state_entry import member_state_find
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.session_context import sequence_ctx
from sampling.density import ASK_CDF, ASK_DPDF, ASK_PDF, Density
from sampling.draws import (
    Given, Gradient, Wanted, errors_of, probability_table, quantile_gradient, quasi_draws, rejection_draws, table_at_points, uniform_draws,
)
from sampling.hat_setup import hat_table, ratio_table, simple_ratio_table
from sampling.inverse_setup import hermite_table, polynomial_table
from sampling.real import Real, larger, real, smaller
from sampling.words import (
    S_CDF, S_GUIDED, S_HAT_PPF, S_PPF, T_A, T_B, T_COUNT, T_HEAD, T_HIGH, T_KIND, T_LOW, T_MAGIC, TABLE_ALIAS, TABLE_GUIDE, TABLE_HAT,
    TABLE_INVERSE, TABLE_MAGIC, TABLE_RATIO, T_GUIDE, T_ORDER,
)

comptime SAMPLING_FN_ABI = "mojolearn.stats.sampling.v1"
comptime SAMPLING_FN_ADDRESSES = 11
comptime SAMPLING_FN_INTS = 96
comptime SAMPLING_FN_FLOATS = 11
comptime SAMPLING_FN_OPERATION_COUNT = 27
comptime SAMPLING_FN_OPERATIONS = "0 numerical_inverse_polynomial -;1 numerical_inverse_hermite -;2 fast_generator_inversion -;3 transformed_density_rejection -;4 simple_ratio_uniforms -;5 ratio_uniforms -;6 discrete_alias_urn -;7 discrete_guide_table -;8 sampler_rvs -;9 inverse_qrvs -;10 inverse_ppf -;11 inverse_cdf -;12 inverse_u_error -;13 fast_inversion_evaluate_error -;14 hat_ppf -;15 guide_ppf -;16 sampler_intervals -;17 inverse_midpoint_error -;18 hat_area -;19 squeeze_area -;20 squeeze_hat_ratio -;21 inverse_support -;22 numerical_inverse_ppf -;23 numerical_inverse_ppf_vjp -;24 discrete_rvs -;25 sampler_ppf_vjp -;26 sampler_random_state -"
#: the address slot of the laws' companion (sampling/function_rows_sampling.mojo)
comptime SAMPLING_FN_LAW_SLOT = 10

comptime OP_POLYNOMIAL = 0
comptime OP_HERMITE = 1
comptime OP_FAST = 2
comptime OP_HAT = 3
comptime OP_SIMPLE_RATIO = 4
comptime OP_RATIO = 5
comptime OP_ALIAS = 6
comptime OP_GUIDE = 7
comptime OP_RVS = 8
comptime OP_QRVS = 9
comptime OP_PPF = 10
comptime OP_CDF = 11
comptime OP_U_ERROR = 12
comptime OP_ERROR = 13
comptime OP_HAT_PPF = 14
comptime OP_GUIDE_PPF = 15
comptime OP_INTERVALS = 16
comptime OP_MIDPOINT_ERROR = 17
comptime OP_HAT_AREA = 18
comptime OP_SQUEEZE_AREA = 19
comptime OP_SQUEEZE_RATIO = 20
comptime OP_SUPPORT = 21
comptime OP_ONE_PPF = 22
comptime OP_ONE_VJP = 23
comptime OP_DISCRETE_RVS = 24
comptime OP_PPF_VJP = 25
comptime OP_RANDOM_STATE = 26

comptime _A_DIST = 0
comptime _A_ARGS = 1
comptime _A_DOMAIN = 2
comptime _A_TABLE = 3
comptime _A_U = 4
comptime _A_LOC = 5
comptime _A_SCALE = 6
comptime _A_POINTS = 7
comptime _A_GIVEN = 8
comptime _A_SIZE = 9
comptime _I_U_DTYPE = 81
comptime _I_GIVEN_DTYPE = 82
comptime _I_PDF = 83
comptime _I_DPDF = 84
comptime _I_CDF = 85
comptime _I_ORDER = 86
comptime _I_SEED = 87
comptime _I_SEED_GIVEN = 88
comptime _I_SIZES = 89
comptime _I_X_ERROR = 90
comptime _I_SAMPLE = 91
comptime _I_D = 92
comptime _I_D_GIVEN = 93
comptime _I_ENGINE = 94
comptime _I_DARS = 95
#: the same word of a call that draws: 1, the caller keeps the draws on the device (the schema's "device_answers")
comptime _I_KEEPS = 95

comptime _MOST_DRAWS = 2147483647
comptime _MOST_NUMBERS = 134217728
comptime _MOST_SAMPLE = 67108864


struct _Call(Movable):
    """One call's request, its name and its answers."""
    var where: String
    var a: F5IntPtr
    var q: F5IntPtr
    var f: F5FloatPtr
    var fields: List[ResultArray]
    var there: LentAnswers

    def __init__(out self, var where: String, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, lent: Bool):
        self.where = where^
        self.a = a
        self.q = q
        self.f = f
        self.fields = List[ResultArray]()
        self.there = LentAnswers(lent)

    def shape(self, k: Int) raises -> List[Int]:
        return f5_rank_shape(self.q, 9 * k, 9 * k + 1)

    def given(self, k: Int) -> Bool:
        return self.a[unsafe_offset=k] != 0

    def numbers(self, k: Int) raises -> List[UInt64]:
        """The words of a small array the host reads (a law, args, a table's); none when it was not given."""
        var made = List[UInt64]()
        if not self.given(k):
            return made^
        var n = f5_count(self.shape(k))
        var src = f5_floats(self.a[unsafe_offset=k])
        for j in range(n):  # admission: a sampler's own numbers
            made.append(dw(src[unsafe_offset=j]))
        return made^

    def option(self, k: Int, other: Real) -> Real:
        """Float k, or `other` where it is None."""
        var x = self.f[unsafe_offset=k]
        return real(x) if x == x else other

    def is_given(self, k: Int) -> Bool:
        return self.f[unsafe_offset=k] == self.f[unsafe_offset=k]

    def positive(self, k: Int, name: String) raises -> Real:
        var x = self.f[unsafe_offset=k]
        if not (x > 0.0 and real(x).finite()):
            raise Error("ValueError: " + self.where + ": " + name + " must be a positive finite number, got " + String(x))
        return real(x)

    def seed(self) raises -> UInt64:
        """random_state; None is the library's fixed seed (core/seed_none.mojo)."""
        if self.q[unsafe_offset=_I_SEED_GIVEN] == 0:
            return seed_of_none(SEED_NONE_SAMPLER, self.where)
        return UInt64(self.q[unsafe_offset=_I_SEED])

    def domain(self, support: List[Real]) raises -> List[Real]:
        """The domain given, inside the density's own support; the support when none was given."""
        if not self.given(_A_DOMAIN):
            return support.copy()
        var ends = self.numbers(_A_DOMAIN)
        if len(ends) != 2 or not (Real(ends[0]) < Real(ends[1])):
            raise Error("ValueError: " + self.where + ": domain must be two numbers, the left one below the right one")
        var low = larger(Real(ends[0]), support[0])
        var high = smaller(Real(ends[1]), support[1])
        if not (low < high):
            raise Error("ValueError: " + self.where + ": the domain holds no part of the distribution's support")
        return [low, high]

    def density(self) raises -> Density:
        """dist, or the programs, with args."""
        var f = Density(self.where)
        f.args = self.numbers(_A_ARGS)
        for k in range(len(f.args)):  # small-loop(args)
            if not Real(f.args[k]).finite():
                raise Error("ValueError: " + self.where + ": args must be finite numbers")
        var programs = self.q[unsafe_offset=_I_PDF] != 0 or self.q[unsafe_offset=_I_DPDF] != 0 or self.q[unsafe_offset=_I_CDF] != 0
        if self.given(_A_DIST):
            if programs:
                raise Error("ValueError: " + self.where + ": give dist, or programs (pdf, dpdf, cdf), not both")
            if len(self.shape(_A_DIST)) != 1:
                raise Error("ValueError: " + self.where + ": dist must be one distribution of mojolearn.stats, with numbers for its parameters")
            f.of_law(self.numbers(_A_DIST), f5_companion(self.a[unsafe_offset=SAMPLING_FN_LAW_SLOT]))
        elif programs:
            f.of_programs(self.q[unsafe_offset=_I_PDF], self.q[unsafe_offset=_I_DPDF], self.q[unsafe_offset=_I_CDF])
        else:
            raise Error("ValueError: " + self.where + ": give dist, a distribution of mojolearn.stats (stats.make_distribution('gamma', 2)), "
                        + "or the density as pdf, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")
        return f^

    def continuous(self) raises -> Density:
        var f = self.density()
        if f.discrete():
            raise Error("ValueError: " + self.where + ": dist must be a continuous distribution; a discrete one goes to DiscreteAliasUrn "
                        + "or DiscreteGuideTable")
        return f^

    def table(self) raises -> List[UInt64]:
        """The sampler's table, whose head says what it is and how long."""
        var t = self.numbers(_A_TABLE)
        var wrong = "ValueError: " + self.where + ": table is no table of a mojolearn.stats.sampling sampler"
        if len(t) < T_HEAD or not Real(t[T_MAGIC]).same(real(Float64(TABLE_MAGIC))):
            raise Error(wrong)
        for k in range(T_KIND, T_GUIDE + 1):  # small-loop(the head's counts)
            if k != T_LOW and k != T_HIGH and not (Real(t[k]) >= real(0.0) and Real(t[k]) <= real(1e9)):
                raise Error(wrong)
        var kind = dto_int(t[T_KIND])
        var n = dto_int(t[T_COUNT])
        var g = dto_int(t[T_GUIDE])
        var order = dto_int(t[T_ORDER])
        var length = T_HEAD
        if kind == TABLE_INVERSE:
            length += 2 * n + 1 + g + n * (2 * order - 1)
        elif kind == TABLE_HAT:
            length += 2 * (n + 1) + 4 * n + g
        elif kind == TABLE_ALIAS:
            length += 2 * n
        elif kind == TABLE_GUIDE:
            length += n + g
        elif kind != TABLE_RATIO:
            raise Error(wrong)
        if len(t) != length or (kind != TABLE_RATIO and n < 1) or (kind == TABLE_INVERSE and order < 1):
            raise Error(wrong)
        return t^

    def table_of(self, kind: Int, asks: String) raises -> List[UInt64]:
        var t = self.table()
        if dto_int(t[T_KIND]) != kind:
            raise Error("ValueError: " + self.where + ": this sampler has no " + asks)
        return t^

    def moved(self) raises -> List[UInt64]:
        """loc and scale, 0 and 1 where they were not given."""
        return self.moved_else([D64_ZERO, D64_ONE])

    def moved_else(self, var made: List[UInt64]) raises -> List[UInt64]:
        """loc and scale, those of `made` where they were not given."""
        for k in range(2):  # small-loop(loc, scale)
            if self.given(_A_LOC + k):
                var own = self.numbers(_A_LOC + k)
                if len(own) != 1:
                    raise Error("ValueError: " + self.where + ": loc and scale are one number each")
                made[k] = own[0]
        if not Real(made[0]).finite() or not (Real(made[1]) > real(0.0) and Real(made[1]).finite()):
            raise Error("ValueError: " + self.where + ": loc must be finite, and scale positive and finite")
        return made^

    def size(self) raises -> List[Int]:
        """The shape asked for: () for None."""
        var shape = List[Int]()
        if self.a[unsafe_offset=_A_SIZE] == 0:
            return shape^
        var src = f5_ints(self.a[unsafe_offset=_A_SIZE])
        for k in range(self.q[unsafe_offset=_I_SIZES]):  # small-loop(the axes)
            if src[unsafe_offset=k] < 0:
                raise Error("ValueError: negative dimensions are not allowed")
            shape.append(src[unsafe_offset=k])
        if len(shape) > 8:
            raise Error("ValueError: " + self.where + ": size has at most 8 axes")
        var count = 1.0
        for k in range(len(shape)):  # small-loop(the axes): a product of Ints could wrap
            count *= Float64(shape[k])
        if count > Float64(_MOST_DRAWS):
            raise Error("ValueError: " + self.where + ": size asks for more than 2147483647 draws in one call")
        return shape^

    def make(mut self, var name: String, shape: List[Int], dtype: Int = MEMBER_F64) raises -> Wanted:
        """One more answer: a host field, or device words of a call that was lent an array there."""
        var count = f5_count(shape)
        if self.there.there and count > 0:
            return Wanted(self.there.make(name^, dtype, shape, 8 * count, len(self.fields)), True)
        self.fields.append(f5_field(name^, dtype, shape, False))
        return Wanted(f5_addr(self.fields[len(self.fields) - 1]), False)

    def number(mut self, var name: String, value: Real) raises:
        var none = List[Int]()
        self.fields.append(f5_field(name^, MEMBER_F64, none, False))
        f5_floats(f5_addr(self.fields[len(self.fields) - 1]))[unsafe_offset=0] = value.value()

    def whole_number(mut self, var name: String, value: Int) raises:
        var none = List[Int]()
        self.fields.append(f5_field(name^, MEMBER_I64, none, False))
        f5_ints(f5_addr(self.fields[len(self.fields) - 1]))[unsafe_offset=0] = value

    def array(mut self, var name: String, words: List[UInt64]) raises:
        var shape: List[Int] = [len(words)]
        self.fields.append(f5_field(name^, MEMBER_F64, shape, False))
        var dst = f5_floats(f5_addr(self.fields[len(self.fields) - 1]))
        for k in range(len(words)):  # PACK: a sampler's table
            dst[unsafe_offset=k] = dv(words[k])

    def landed(mut self, wanted: Wanted, count: Int, dtype: Int = MEMBER_F64) raises:
        """A device answer published (core/device_lent.mojo)."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if wanted.there and count > 0:
                device_answer_end(sequence_ctx(), wanted.address, count, dtype)

    def points(self) raises -> Given:
        return Given(self.a[unsafe_offset=_A_U], f5_count(self.shape(_A_U)), self.q[unsafe_offset=_I_U_DTYPE])

    def mint(mut self, result: Int) raises:
        self.there.give_into(self.fields)
        var fields = List[ResultArray]()
        swap(fields, self.fields)
        f5_mint(fields^, result)


# ---------------------------------------------------------------- the setups


def _polynomial(c: _Call, mut f: Density, order: Int, resolution: Real) raises -> List[UInt64]:
    f.need(ASK_PDF, "(the density)")
    var ends = c.domain(f.support())
    var center = f.middle() if f.is_law() else real(0.0)
    center = c.option(1, c.option(0, center))
    if not center.finite():
        raise Error("ValueError: " + c.where + ": center and mode must be finite")
    return polynomial_table(f, center, ends[0], ends[1], order, resolution)


def _resolution(c: _Call, least: Float64, most: Float64) raises -> Real:
    var x = c.f[unsafe_offset=2]
    if not (x >= least and x <= most):
        raise Error("ValueError: " + c.where + ": u_resolution must be from " + String(least) + " to " + String(most) + ", got " + String(x))
    return real(x)


def _order(c: _Call) raises -> Int:
    var order = c.q[unsafe_offset=_I_ORDER]
    if order < 3 or order > 17:
        raise Error("ValueError: " + c.where + ": `order` must be an integer in the range [3, 17]")
    return order


def _setup(op: Int, mut c: _Call) raises:
    if op == OP_POLYNOMIAL or op == OP_FAST:
        var f = c.continuous()
        if op == OP_FAST:
            if not f.is_law():
                raise Error("ValueError: " + c.where + ": dist must be a distribution of mojolearn.stats; of a density of your own use "
                            + "NumericalInversePolynomial")
            var moved = c.moved_else(f.standard())
            c.array("table", _polynomial(c, f, 5, real(1e-10)))
            c.number("loc", Real(moved[0]))
            c.number("scale", Real(moved[1]))
            return
        c.array("table", _polynomial(c, f, _order(c), _resolution(c, 1e-14, 1e-5)))
    elif op == OP_HERMITE:
        var f = c.continuous()
        var order = c.q[unsafe_offset=_I_ORDER]
        if order != 1 and order != 3 and order != 5:
            raise Error("ValueError: " + c.where + ": `order` must be either 1, 3, or 5")
        f.need(ASK_CDF, "(the distribution function)")
        if order > 1:
            f.need(ASK_PDF, "for order 3 or 5 (order=1 needs cdf alone)")
        if order > 3:
            f.need(ASK_DPDF, "for order 5")
        var ends = c.domain(f.support())
        var own = c.numbers(_A_POINTS)
        var points = List[Real]()
        for k in range(len(own)):  # small-loop(the caller's points)
            if k > 0 and not (own[k] != own[k - 1] and Real(own[k - 1]) < Real(own[k])):
                raise Error("ValueError: `construction_points` must be a strictly monotonically increasing array.")
            points.append(Real(own[k]))
        c.array("table", hermite_table(f, ends[0], ends[1], order, _resolution(c, 1e-14, 1e-2), points))
    elif op == OP_HAT:
        var f = c.continuous()
        f.need(ASK_PDF, "(the density)")
        f.need(ASK_DPDF, "(its derivative)")
        var t = c.f[unsafe_offset=5]
        if t != -0.5 and t != 0.0:
            raise Error("ValueError: " + c.where + ": c must be -0.5 (the transform -1 / sqrt) or 0 (the logarithm), got " + String(t))
        var ends = c.domain(f.support())
        var center = c.option(1, c.option(0, f.middle() if f.is_law() else real(0.0)))
        var given = List[Real]()
        var count = 30
        if c.given(_A_POINTS):
            var own = c.numbers(_A_POINTS)
            if len(c.shape(_A_POINTS)) == 0:
                if not (Real(own[0]) >= real(1.0) and Real(own[0]) <= real(1000.0)):
                    raise Error("ValueError: `construction_points` must be a positive integer.")
                count = dto_int(own[0])
            else:
                for k in range(len(own)):  # small-loop(the caller's points)
                    if k > 0 and not (Real(own[k - 1]) < Real(own[k])):
                        raise Error("ValueError: `construction_points` must be a strictly monotonically increasing array.")
                    given.append(Real(own[k]))
        var ratio = c.f[unsafe_offset=6]
        if not (ratio >= 0.0 and ratio <= 1.0):
            raise Error("ValueError: " + c.where + ": max_squeeze_hat_ratio must be from 0 to 1, got " + String(ratio))
        c.array("table", hat_table(f, center, ends[0], ends[1], 0 if t != 0.0 else 1, count, given, c.q[unsafe_offset=_I_DARS] != 0,
                                   real(ratio)))
    elif op == OP_SIMPLE_RATIO:
        var f = c.continuous()
        f.need(ASK_PDF, "(the density)")
        var ends = c.domain(f.support())
        var at = c.f[unsafe_offset=4]
        if c.is_given(4) and not (at >= 0.0 and at <= 1.0):
            raise Error("ValueError: " + c.where + ": cdf_at_mode must be from 0 to 1, got " + String(at))
        c.array("table", simple_ratio_table(f, c.is_given(0), c.option(0, real(0.0)), c.positive(3, "pdf_area"), c.is_given(4),
                                            c.option(4, real(0.0)), ends[0], ends[1]))
    else:  # OP_RATIO
        var f = c.continuous()
        f.need(ASK_PDF, "(the density)")
        var ends = f.support()
        var umax = c.f[unsafe_offset=8]
        var vmin = c.f[unsafe_offset=9]
        var vmax = c.f[unsafe_offset=10]
        if not (vmin < vmax):
            raise Error("ValueError: vmin must be smaller than vmax.")
        if not (umax > 0.0):
            raise Error("ValueError: umax must be positive.")
        if not (real(umax).finite() and real(vmin).finite() and real(vmax).finite() and real(c.f[unsafe_offset=5]).finite()):
            raise Error("ValueError: " + c.where + ": umax, vmin, vmax and c must be finite")
        c.array("table", ratio_table(real(umax), real(vmin), real(vmax), real(c.f[unsafe_offset=5]), ends[0], ends[1]))


def _probabilities(op: Int, mut c: _Call) raises:
    """DiscreteAliasUrn and DiscreteGuideTable."""
    var kind = TABLE_ALIAS if op == OP_ALIAS else TABLE_GUIDE
    var factor = c.f[unsafe_offset=7]
    if not (factor >= (1.0 if kind == TABLE_ALIAS else 0.0) and factor <= 1000.0):
        raise Error("ValueError: " + c.where + ": " + ("urn_factor must be from 1" if kind == TABLE_ALIAS else "guide_factor must be from 0")
                    + " to 1000, got " + String(factor))
    var f = Density(c.where)
    var pv = Given(0, 0)
    var low = 0
    if c.given(_A_POINTS):
        if c.given(_A_DIST):
            raise Error("ValueError: " + c.where + ": give dist, the probabilities, or pmf, a discrete distribution, not both")
        var shape = c.shape(_A_POINTS)
        if len(shape) != 1 or shape[0] < 1:
            raise Error("ValueError: " + c.where + ": dist must be a vector of probabilities, got shape " + f5_shape_text(shape))
        pv = Given(c.a[unsafe_offset=_A_POINTS], shape[0], c.q[unsafe_offset=_I_U_DTYPE])
        if c.given(_A_DOMAIN):
            var ends = c.numbers(_A_DOMAIN)
            if len(ends) != 2 or not Real(ends[0]).finite():
                raise Error("ValueError: " + c.where + ": domain must be two numbers, the first of them finite")
            low = dto_int(ends[0])
    else:
        f = c.density()
        if not f.discrete():
            raise Error("ValueError: " + c.where + ": pmf must be a discrete distribution of mojolearn.stats, such as "
                        + "stats.make_distribution('binom', 10, 0.2)")
        var ends = c.domain(f.support())
        if not (ends[0].finite() and ends[1].finite()):
            raise Error("ValueError: `domain` must be finite: give domain=(first, last)")
        low = dto_int(ends[0].w)
        if real(Float64(low)) < ends[0]:
            low += 1
        pv = Given(0, dto_int(ends[1].w) - low + 1)
    if pv.count < 1 or pv.count > _MOST_NUMBERS or Float64(pv.count) * factor > Float64(_MOST_NUMBERS):
        raise Error("ValueError: " + c.where + ": " + String(pv.count) + " numbers, times the factor, are none or more than 134217728")
    c.array("table", probability_table(f, pv, low, kind, real(factor)))


# ---------------------------------------------------------------- the draws


def _rvs(op: Int, mut c: _Call) raises:
    var t = c.table()
    var kind = dto_int(t[T_KIND])
    if (op == OP_DISCRETE_RVS) != (kind == TABLE_ALIAS or kind == TABLE_GUIDE):
        raise Error("ValueError: " + c.where + ": the table is of a " + ("continuous" if op == OP_DISCRETE_RVS else "discrete") + " sampler")
    var shape = c.size()
    var n = f5_count(shape)
    var dtype = MEMBER_I64 if op == OP_DISCRETE_RVS else MEMBER_F64
    var wanted = c.make("result", shape, dtype)
    if n == 0:
        return
    if kind == TABLE_HAT or kind == TABLE_RATIO:
        var f = c.density()
        f.need(ASK_PDF, "(the density the sampler was made of)")
        rejection_draws(f, t, n, c.seed(), c.moved(), wanted)
    else:
        uniform_draws(t, n, c.seed(), c.moved(), wanted)
    c.landed(wanted, n, dtype)


def _engine_dimension(handle: Int) raises -> Int:
    """The dimensions of a stats.qmc engine's points, by the record it was made of; another object is refused in SciPy's words."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if (record.name != "Halton" and record.name != "Sobol" and record.name != "LatinHypercube" and record.name != "PoissonDisk"):
        raise Error("ValueError: `qmc_engine` must be an instance of `scipy.stats.qmc.QMCEngine` or `None`.")
    return Int(record.words[1])


def _qrvs(mut c: _Call) raises:
    """Quasi-random draws: the inverse at the points of a stats.qmc engine. SciPy's shapes: size, then d where it is above 1."""
    var t = c.table_of(TABLE_INVERSE, "qrvs: it does not invert a distribution function")
    var engine = c.q[unsafe_offset=_I_ENGINE]
    var given = c.q[unsafe_offset=_I_D_GIVEN] != 0
    var d = c.q[unsafe_offset=_I_D] if given else 1
    if d < 1 or d > 21201:
        raise Error("ValueError: " + c.where + ": d must be from 1 to 21201, got " + String(d))
    if engine != 0:
        var own = _engine_dimension(engine)
        if given and d != own:
            raise Error("ValueError: `d` must be consistent with dimension of `qmc_engine`.")
        d = own
    var shape = c.size()
    var n = f5_count(shape)
    if n * d > _MOST_NUMBERS:
        raise Error("ValueError: " + c.where + ": more than 134217728 quasi-random numbers in one call")
    if d > 1:
        shape.append(d)
    if len(shape) > 8:
        raise Error("ValueError: " + c.where + ": size and d have at most 8 axes together")
    var wanted = c.make("result", shape)
    if n == 0:
        return
    quasi_draws(t, n, d, engine, c.seed(), c.moved(), wanted)
    c.landed(wanted, n * d)


def _at_points(mut c: _Call, t: List[UInt64], what: Int) raises:
    """A table's function at every number of the array."""
    if not c.given(_A_U):
        raise Error("TypeError: " + c.where + ": the numbers are required")
    var shape = c.shape(_A_U)
    var wanted = c.make("result", shape)
    var points = c.points()
    if points.count < 1:
        return
    table_at_points(t, points, c.moved(), what, wanted)
    c.landed(wanted, points.count)


def _errors(op: Int, mut c: _Call) raises:
    var t = c.table_of(TABLE_INVERSE, "error in the probability: it does not invert a distribution function")
    var n = c.q[unsafe_offset=_I_SAMPLE]
    if n < 1000 or n > _MOST_SAMPLE:
        raise Error("ValueError: `sample_size` must be greater than or equal to 1000, and at most 67108864.")
    var f = c.density()
    f.need(ASK_CDF, "(the distribution function the error is measured by)")
    var of_x = op == OP_ERROR and c.q[unsafe_offset=_I_X_ERROR] != 0
    if of_x and not f.is_law():
        raise Error("ValueError: " + c.where + ": x_error needs a distribution of mojolearn.stats, whose own quantiles are the reference")
    # (FastGeneratorInversion's table is of the distribution without its loc and scale, as `_setup` made it)
    var moved = c.moved_else(f.standard()) if op == OP_ERROR else c.moved()
    var e = errors_of(f, t, n, c.seed(), moved, of_x)
    if op == OP_ERROR:
        c.number("u_error", real(e[0]))
        c.number("x_error", real(e[2]))
    else:
        c.number("max_error", real(e[0]))
        c.number("mean_absolute_error", real(e[1]))


def _facts(op: Int, mut c: _Call) raises:
    """What a table says of itself."""
    if op == OP_INTERVALS:
        var t = c.table()
        if dto_int(t[T_KIND]) != TABLE_INVERSE:
            raise Error("ValueError: " + c.where + ": this sampler has no intervals")
        c.whole_number("result", dto_int(t[T_COUNT]))
        return
    if op == OP_MIDPOINT_ERROR:
        c.number("result", Real(c.table_of(TABLE_INVERSE, "midpoint error")[T_A]))
        return
    if op == OP_SUPPORT:
        var t = c.table_of(TABLE_INVERSE, "support of its own")
        var moved = c.moved()
        c.number("low", Real(moved[0]) + Real(moved[1]) * Real(t[T_LOW]))
        c.number("high", Real(moved[0]) + Real(moved[1]) * Real(t[T_HIGH]))
        return
    var t = c.table_of(TABLE_HAT, "hat")
    if op == OP_HAT_AREA:
        c.number("result", Real(t[T_A]))
    elif op == OP_SQUEEZE_AREA:
        c.number("result", Real(t[T_B]))
    else:
        c.number("result", Real(t[T_B]) / Real(t[T_A]))


# ---------------------------------------------------------------- the inverse in one call, and its gradient


def _asked(c: _Call) raises -> List[Int]:
    """The shape of u, which the given gradient has too."""
    if not c.given(_A_U) or not c.given(_A_GIVEN):
        raise Error("TypeError: " + c.where + ": u and grad are required")
    var shape = c.shape(_A_U)
    var other = c.shape(_A_GIVEN)
    if f5_shape_text(shape) != f5_shape_text(other):
        raise Error("ValueError: " + c.where + ": grad has the shape of u, " + f5_shape_text(shape) + ", got " + f5_shape_text(other))
    var count = f5_count(shape)
    if count < 1 or count > _MOST_NUMBERS:
        raise Error("ValueError: " + c.where + ": u is empty, or holds more than 134217728 numbers")
    return shape^


def _ppf_vjp(mut c: _Call) raises:
    """sampler_ppf_vjp: the gradient of inverse_ppf, or of hat_ppf, by the table alone."""
    var shape = _asked(c)
    var points = c.points()
    var t = c.table()
    var kind = dto_int(t[T_KIND])
    if kind != TABLE_INVERSE and kind != TABLE_HAT:
        raise Error("ValueError: " + c.where + ": this sampler has no quantile with a derivative")
    var f = Density(c.where)
    var single: List[Int] = [1]
    var by_u = c.make("grad_u", shape)
    var by_loc = c.make("grad_loc", single)
    var by_scale = c.make("grad_scale", single)
    var given = Given(c.a[unsafe_offset=_A_GIVEN], points.count, c.q[unsafe_offset=_I_GIVEN_DTYPE])
    quantile_gradient(f, t, points, given, c.moved(), List[List[UInt64]](), List[UInt64](),
                      Gradient(by_u, Wanted(0, False), by_loc, by_scale))
    c.landed(by_u, points.count)
    c.landed(by_loc, 1)
    c.landed(by_scale, 1)


def _one_vjp(mut c: _Call) raises:
    """numerical_inverse_ppf_vjp: the setup again, then sampling/draws.mojo `quantile_gradient`."""
    var shape = _asked(c)
    var points = c.points()
    var f = c.continuous()
    # (pieces of degree 5 at the most: the integrals of the derivatives in args take the five-point rule over whole pieces, which the pieces of a
    # higher degree are too long for; every degree answers the same quantile to u_resolution)
    var t = _polynomial(c, f, min(_order(c), 5), _resolution(c, 1e-14, 1e-5))
    var moved = c.moved()
    var one: List[Int] = [len(f.args)]
    var shifts = List[List[UInt64]]()
    var distances = List[UInt64]()
    if f.is_law() and len(f.args) > 0:
        if c.given(_A_DOMAIN):
            raise Error("ValueError: " + c.where + ": the gradient in the shape parameters of dist takes no domain: give the density as pdf")
        for k in range(len(f.args)):  # small-loop(the shape parameters)
            var a = Real(f.args[k])
            var h = (a.size() if a.size() > real(0.0) else real(1.0)) * real(7.62939453125e-06)
            for side in range(2):  # small-loop(above, below)
                var shapes = f.args.copy()
                shapes[k] = (a + h if side == 0 else a - h).w
                shifts.append(f.shaped(f.law, shapes))
            distances.append(((a + h) - (a - h)).w)
    else:
        distances = List[UInt64](length=len(f.args), fill=D64_ONE)
    var single: List[Int] = [1]
    var by_u = c.make("grad_u", shape)
    var by_loc = c.make("grad_loc", single)
    var by_scale = c.make("grad_scale", single)
    var by_args = c.make("grad_args", one) if len(f.args) > 0 else Wanted(0, False)  # (last: absent without args)
    var given = Given(c.a[unsafe_offset=_A_GIVEN], points.count, c.q[unsafe_offset=_I_GIVEN_DTYPE])
    var numbers = len(f.args)
    quantile_gradient(f, t, points, given, moved, shifts, distances, Gradient(by_u, by_args, by_loc, by_scale))
    c.landed(by_u, points.count)
    c.landed(by_args, numbers)
    c.landed(by_loc, 1)
    c.landed(by_scale, 1)


def _name(op: Int) -> String:
    """The public function's name (SAMPLING_FN_OPERATIONS)."""
    var names = String(SAMPLING_FN_OPERATIONS)
    var at = 0
    for part in names.split(";"):  # small-loop(the names, once per call)
        if at == op:
            var row = String(part)
            var name = String("mojolearn.stats.sampling.")
            var k = 0
            for word in row.split(" "):  # small-loop(the row: its number, its name, its parameters)
                if k == 1:
                    name += String(word)
                k += 1
            _ = row.byte_length()  # (the words are views of it)
            return name^
        at += 1
    return String("mojolearn.stats.sampling")


def sampling_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.stats.sampling.v1" (module note)."""
    try:
        if na != SAMPLING_FN_ADDRESSES or np != SAMPLING_FN_INTS or nf != SAMPLING_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn stats.sampling entry: the request layout differs")
        var q = f5_ints(pp)
        var takes = operation == OP_PPF or operation == OP_CDF or operation == OP_HAT_PPF or operation == OP_GUIDE_PPF
        takes = takes or operation == OP_ONE_PPF or operation == OP_ONE_VJP or operation == OP_PPF_VJP
        var lent = takes and (on_device(q[unsafe_offset=_I_U_DTYPE]) or on_device(q[unsafe_offset=_I_GIVEN_DTYPE]))
        if operation == OP_RVS or operation == OP_QRVS or operation == OP_DISCRETE_RVS:
            lent = q[unsafe_offset=_I_KEEPS] != 0
        var c = _Call(_name(operation), f5_ints(aa), q, f5_floats(ff), lent)
        if operation == OP_ALIAS or operation == OP_GUIDE:
            _probabilities(operation, c)
        elif operation >= OP_POLYNOMIAL and operation <= OP_RATIO:
            _setup(operation, c)
        elif operation == OP_RVS or operation == OP_DISCRETE_RVS:
            _rvs(operation, c)
        elif operation == OP_QRVS:
            _qrvs(c)
        elif operation == OP_PPF:
            _at_points(c, c.table_of(TABLE_INVERSE, "ppf: it does not invert a distribution function"), S_PPF)
        elif operation == OP_CDF:
            _at_points(c, c.table_of(TABLE_INVERSE, "cdf: it does not invert a distribution function"), S_CDF)
        elif operation == OP_HAT_PPF:
            _at_points(c, c.table_of(TABLE_HAT, "hat"), S_HAT_PPF)
        elif operation == OP_GUIDE_PPF:
            _at_points(c, c.table_of(TABLE_GUIDE, "ppf"), S_GUIDED)
        elif operation == OP_U_ERROR or operation == OP_ERROR:
            _errors(operation, c)
        elif operation >= OP_INTERVALS and operation <= OP_SUPPORT:
            _facts(operation, c)
        elif operation == OP_ONE_PPF:
            var f = c.continuous()
            var t = _polynomial(c, f, _order(c), _resolution(c, 1e-14, 1e-5))
            _at_points(c, t, S_PPF)
        elif operation == OP_ONE_VJP:
            _one_vjp(c)
        elif operation == OP_PPF_VJP:
            _ppf_vjp(c)
        elif operation == OP_RANDOM_STATE:  # set_random_state: the seed that a sampler holds from then on
            c.whole_number("random_state", Int(c.seed()))
        else:
            raise Error("RuntimeError: mojolearn stats.sampling entry: unknown operation " + String(operation))
        c.mint(result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
