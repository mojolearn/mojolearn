# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF POLYNOMIAL CHAOS EXPANSIONS: the table "mojolearn.pce.functions.v1", one `NativeDescriptorCall` a column
(`pce_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU; pce/function_rows_pce.mojo names the instance).
core/schema/functions/pce.json describes the public functions over the operations below, and the objects J and Polynomial that
hold what they answer (pce/words.mojo has the two arrays).

THE OPERATIONS: 0 joint, 1 joint_inv, 2 joint_fwd, 3 joint_sample, 4 joint_inv_backward, 5 joint_fwd_backward, 6
generate_expansion, 7 generate_quadrature, 8 make_polynomial, 9 polynomial_value, 10 polynomial_value_backward, 11 fit_quadrature, 12
fit_quadrature_backward, 13 fit_regression, 14 E, 15 Var, 16 Std, 17 Cov, 18 Corr, 19 Sens_m, 20 Sens_t, 21 Sens_m2, 22 Skew, 23
Kurt (14 + pce/cells.mojo ST_*), 24 statistic_backward, 25 Perc, 26 Perc_backward.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (PF_ADDRESSES): 0 the coefficients, 1 the expansion, 2 the points (uniforms, nodes, abscissas), 3 the weights, 4 the
    solves, 5 a gradient, 6 the joint law, 7 the list of laws (core/fn_array_list.mojo), 8 the correlation matrix, 9 the
    percentages, 10 this column's compute entry of the distribution objects (the route row's)
  ints (PF_INTS): array k's rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9 (not 7's); 100 the order, 101
    normed, 102 the rule, 103 sparse, 104 growth (-1 None), 105 size, 106 the seed, 107 whether one was given, 108 whether the
    caller keeps device answers, 109 what a gradient is in, 110 the statistic, 111 fisher, 112 the estimator's handle or 0, 113 the
    samples
  floats (PF_FLOATS): 0 the truncation
THE RESULT: a RESULT this entry mints.

WHERE THINGS LIE. Coefficients, points, weights, solves and gradients are read where a session has them, and the answer of a call that
was lent one stays there. An expansion, a joint law, a correlation matrix and percentages are the structure of a model or numbers of
the call: host arrays. A sparse grid is a structure too (pce/quadrature.mojo).

THE REGRESSION is the library's own: `linalg.lstsq` by its C function (core/verify_c.mojo, as a function form calls a class), on the
polynomials at the points in float32, and once more on what is left in float64 words, which gives the coefficients digits that
float32 does not hold; or a copy of the caller's linear estimator, fitted as its class fits.

CARE: once a call; every loop over data is a step of core/cell_call.mojo's run. No state: a second binary compiling this file holds
nothing. Unsafe memory operations: the addresses that a nested call lends, each named again after it."""
from core.c_array_block import CArrayBlock
from core.cell_call import CellCall
from core.d64_words import D64_ONE, D64_ZERO, dfloor, dfrom_int, dge, dgt, dle, dmul, dsub, dto_int, dv, dw
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_lent import LentAnswers, on_device_array
from core.device_write import DEVICE_ARRAY_BIT
from core.estimator_form import FORM_READS_Y, EstimatorForm, FormBeside, FormX
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import FN_F32, FN_F64, FN_I64, FnArray, FnF64Ptr, FnIntPtr, FnResult, fn_array, fn_lent, fn_shape_text
from core.fn_f5_shared import f5_companion
from core.lent_wide import LentWide
from core.member_abi import MemberMatrix
from core.member_dtypes import MEMBER_F32
from core.member_schema_types import SCHEMA_VALUE_NUMBERS, SchemaValue
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import RESULT_LAYOUT_DEVICE, ResultArray
from core.result_store import result_at
from core.same_ints import same_ints
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.verify_c import (
    verify_c_function_call, verify_c_function_find, verify_c_param_names, verify_c_param_value, verify_c_result_free,
    verify_c_state_class,
)
from pce.cells import (
    PC_ADD, PC_CUBE, PC_FIT_BACK, PC_FOLD, PC_GAMMA, PC_GRID, PC_MERGE, PC_MOMENT, PC_NARROW, PC_NODE, PC_NUMBER, PC_PICK,
    PC_PICK_BACK, PC_RESIDUAL, PC_RUN, PC_SLOPE, PC_SQUARE, PC_STAT, PC_STAT_BACK, PC_TABLE, PC_TRIPLE, PC_VALUE, PC_WEIGHED, PC_WIDE,
    ST_CORR, ST_COUNT, ST_COV, ST_E, ST_KURT, ST_KURT_PAIR, ST_SENS_M, ST_SENS_M2, ST_SENS_T, ST_SKEW, ST_SKEW_PAIR, ST_STD, ST_VAR,
    PceCells,
)
from pce.laws import joint_draws, joint_forward, joint_inverse, joint_pull
from pce.quadrature import (
    GRID_MOST, RULE_CLENSHAW_CURTIS, RULE_GAUSSIAN, Rule, expansion_degrees, expansion_recurrence, gauss_numbers, product_degrees,
    rule_of, sparse_grid,
)
from pce.words import Basis, Joint, joint_words, lower_of, pce_refused, words_at

comptime PF_ABI = "mojolearn.pce.functions.v1"
comptime PF_OPERATION_COUNT = 27
comptime PF_OPERATIONS = "0 joint -;1 joint_inv -;2 joint_fwd -;3 joint_sample -;4 joint_inv_backward -;5 joint_fwd_backward -;6 generate_expansion -;7 generate_quadrature -;8 make_polynomial -;9 polynomial_value -;10 polynomial_value_backward -;11 fit_quadrature -;12 fit_quadrature_backward -;13 fit_regression -;14 E -;15 Var -;16 Std -;17 Cov -;18 Corr -;19 Sens_m -;20 Sens_t -;21 Sens_m2 -;22 Skew -;23 Kurt -;24 statistic_backward -;25 Perc -;26 Perc_backward -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime PF_ADDRESSES = 11
comptime PF_INTS = 114
comptime PF_FLOATS = 1
#: the address slot of the laws' compute entry (pce/function_rows_pce.mojo)
comptime PF_LAWS = 10

comptime _A_COEF = 0
comptime _A_EXPANSION = 1
comptime _A_POINTS = 2
comptime _A_WEIGHTS = 3
comptime _A_SOLVES = 4
comptime _A_GRAD = 5
comptime _A_JOINT = 6
comptime _A_LAWS = 7
comptime _A_R = 8
comptime _A_Q = 9
comptime _I_ORDER = 100
comptime _I_NORMED = 101
comptime _I_RULE = 102
comptime _I_SPARSE = 103
comptime _I_GROWTH = 104
comptime _I_SIZE = 105
comptime _I_SEED = 106
comptime _I_SEED_GIVEN = 107
comptime _I_KEEPS = 108
comptime _I_WRT = 109
comptime _I_STATISTIC = 110
comptime _I_FISHER = 111
comptime _I_MODEL = 112
comptime _I_SAMPLE = 113


struct _Given(Movable):
    """An array of the request: float64 words on the host, or on the device where `there`."""
    var x: FnArray
    var there: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int) raises:
        var x = fn_array(a, q, k, 10 * k, 10 * k + 9)
        var there = on_device_array(x)
        self.x = x^
        self.there = there

    def count(self) -> Int:
        return self.x.count() if self.x.given() else 0

    def shape(self) -> String:
        return fn_shape_text(self.x.dims)


struct _Points(Movable):
    """n points of `variables` variables: an array (D, n), or one point, or n numbers of one variable. `tail`: the points' axes in
    an answer."""
    var given: _Given
    var n: Int
    var tail: List[Int]

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, variables: Int, name: String) raises:
        var given = _Given(a, q, _A_POINTS)
        self.tail = List[Int]()
        self.n = 1
        var rank = given.x.rank()
        var fine = rank <= 2
        if rank == 2:
            fine = given.x.dims[0] == variables
            self.n = given.x.dims[1]
            self.tail.append(self.n)
        elif rank == 1 and variables == 1:
            self.n = given.x.dims[0]
            self.tail.append(self.n)
        elif rank == 1:
            fine = given.x.dims[0] == variables
        elif rank == 0:
            fine = variables == 1
        if not fine:
            raise pce_refused(name + " has shape " + given.shape() + "; it is (" + String(variables) + ", n), a row for each variable, or "
                              + ("n numbers" if variables == 1 else "one point of " + String(variables) + " numbers"))
        self.given = given^


struct _Coef(Movable):
    """The coefficients: (P,) of one output, (P, K) of K, or none, for the polynomials of the expansion themselves."""
    var given: _Given
    var outputs: Int
    var line: Bool
    var basis: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, k: Int, basis: Basis, name: String) raises:
        var given = _Given(a, q, k)
        self.basis = given.count() == 0
        self.outputs = basis.many
        self.line = False
        if not self.basis:
            var rank = given.x.rank()
            if rank < 1 or rank > 2 or given.x.dims[0] != basis.many:
                raise pce_refused(name + " has shape " + given.shape() + "; the expansion has " + String(basis.many) + " polynomials: it is ("
                                  + String(basis.many) + ",), or (" + String(basis.many) + ", K) of K outputs")
            self.line = rank == 1
            self.outputs = 1 if rank == 1 else given.x.dims[1]
        self.given = given^

    def lead(self) -> List[Int]:
        """The outputs' axes in an answer."""
        var axes = List[Int]()
        if not self.line:
            axes.append(self.outputs)
        return axes^


struct _Results(Movable):
    """The RESULTs of the functions called inside this one, freed when this value goes: it is named after the last wait."""
    var handles: List[Int]

    def __init__(out self):
        self.handles = List[Int]()

    def keep(self):
        pass

    def __deinit__(deinit self):
        for k in range(len(self.handles)):  # small-loop(at most two calls)
            verify_c_result_free(self.handles[k])


def _basis_at(a: FnIntPtr, q: FnIntPtr, name: String) raises -> Basis:
    var given = _Given(a, q, _A_EXPANSION)
    return Basis(words_at(given.x), name)


def _joint_at(a: FnIntPtr, q: FnIntPtr, name: String) raises -> Joint:
    var given = _Given(a, q, _A_JOINT)
    return Joint(words_at(given.x), name)


def _laws(a: FnIntPtr) raises -> NativeDescriptorCall:
    return f5_companion(a[unsafe_offset=PF_LAWS])


def _joined(first: List[Int], second: List[Int]) -> List[Int]:
    var axes = first.copy()
    axes.extend(second.copy())
    return axes^


def _seed(q: FnIntPtr, who: String) raises -> UInt64:
    if q[unsafe_offset=_I_SEED_GIVEN] != 0:
        return UInt64(q[unsafe_offset=_I_SEED])
    return seed_of_none(SEED_NONE_SAMPLER, who)


def _write_words(mut fields: FnResult, which: Int, shape: List[Int], words: List[UInt64]) raises:
    var to = fn_lent[DType.uint64](fields.alloc(which, shape), len(words))
    for k in range(len(words)):  # small-loop(the words of a structure)
        to[k] = words[k]


def _tabled[KIND: Int, DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], basis: Basis, p: Int, x: Int, n: Int) raises -> Int:
    """The table of the variables' polynomials at the n points of array x."""
    var wide = basis.most + 1
    var stride = 2 * wide if KIND == 1 else (2 * basis.most + 1 if KIND == 2 else wide)
    var table = call.room(basis.variables * n * stride)
    call.run[PC_TABLE, KIND](basis.variables * n, 12 * stride, p, x, 0, 0, table, 0)
    return table


def _summed[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], first: Int, m: Int, many: Int, answer: Int) raises:
    """The m sums of `many` numbers each, a row a sum in array `first`, into `answer`, by runs, in order; `many` 1: `first` is it."""
    var sums = first
    var runs = many
    while runs > 1:  # driver-loop: over the levels of the sum
        var fewer = (runs + PC_RUN - 1) // PC_RUN
        var next = answer if fewer == 1 else call.room(m * fewer)
        call.run[PC_FOLD](m * fewer, PC_RUN, call.says([UInt64(runs), UInt64(fewer)]), sums, 0, 0, next, 0)
        sums = next
        runs = fewer


# ---------------------------------------------------------------- the joint law


def _joint(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """joint(dists, R)."""
    var given = fn_array_list(a[unsafe_offset=_A_LAWS])
    if len(given) < 1:
        raise pce_refused("J takes at least one distribution")
    var laws = List[List[UInt64]]()
    for d in range(len(given)):  # small-loop(the variables)
        if given[d].rank() != 1:
            raise pce_refused("distribution " + String(d) + " has arrays for its parameters: each variable's distribution has numbers")
        var each = Joint(words_at(given[d]), "distribution " + String(d))
        for e in range(each.variables()):  # small-loop(a joint law's variables: one, or those of a J given)
            if each.dependent():
                raise pce_refused("distribution " + String(d) + " is a J of dependent variables: give their distributions, and R for all")
            laws.append(each.laws[e].copy())
    var variables = len(laws)
    var lower = List[UInt64]()
    var matrix = _Given(a, q, _A_R)
    if matrix.x.given():
        if not same_ints(matrix.x.dims, [variables, variables]):
            raise pce_refused("R has shape " + matrix.shape() + "; the correlations of " + String(variables) + " variables are ("
                              + String(variables) + ", " + String(variables) + ")")
        lower = lower_of(words_at(matrix.x), variables)
    var made = Joint(joint_words(laws, lower), String("dists"))
    var fields = FnResult([String("joint")], [FN_F64])
    _write_words(fields, 0, [len(made.words)], made.words)
    return fields^


def _mapped[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, forward: Bool) raises -> FnResult:
    """joint_inv(joint, u) and joint_fwd(joint, x)."""
    var joint = _joint_at(a, q, String("joint"))
    var at = _Points(a, q, joint.variables(), String("x") if forward else String("u"))
    var count = joint.variables() * at.n
    var fields = FnResult([String("u") if forward else String("x")], [FN_F64])
    var there = LentAnswers(at.given.there and count > 0)
    var made = there.alloc(fields, 0, at.given.x.dims)
    if count == 0:
        return fields^
    var call = CellCall[PceCells, DEVICE]()
    var given = call.given(at.given.x.address, count, at.given.there)
    var answer = call.asked(made, count, there.there)
    if forward:
        joint_forward[DEVICE](call, joint, given, answer, at.n, _laws(a))
    else:
        joint_inverse[DEVICE](call, joint, given, answer, at.n, _laws(a))
    call.finish()
    there.give(fields)
    return fields^


def _map_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, forward: Bool) raises -> FnResult:
    """joint_inv_backward(grad_x, joint, u) and joint_fwd_backward(grad_u, joint, x)."""
    var joint = _joint_at(a, q, String("joint"))
    var at = _Points(a, q, joint.variables(), String("x") if forward else String("u"))
    var grad = _Given(a, q, _A_GRAD)
    if not same_ints(grad.x.dims, at.given.x.dims):
        raise pce_refused("the gradient has shape " + grad.shape() + " and the points " + at.given.shape())
    var count = joint.variables() * at.n
    var fields = FnResult([String("gradient")], [FN_F64])
    var there = LentAnswers((at.given.there or grad.there) and count > 0)
    var made = there.alloc(fields, 0, at.given.x.dims)
    if count == 0:
        return fields^
    var call = CellCall[PceCells, DEVICE]()
    var given = call.given(at.given.x.address, count, at.given.there)
    var pull = call.given(grad.x.address, count, grad.there)
    var answer = call.asked(made, count, there.there)
    joint_pull[DEVICE](call, joint, given, pull, answer, at.n, forward, _laws(a))
    call.finish()
    there.give(fields)
    return fields^


def _sampled[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """joint_sample(joint, size, seed)."""
    var joint = _joint_at(a, q, String("joint"))
    var n = q[unsafe_offset=_I_SIZE]
    if n < 0 or n > GRID_MOST // joint.variables():
        raise pce_refused("size must be a whole number of 0 or more, and size times the variables at most " + String(GRID_MOST))
    var count = joint.variables() * n
    var fields = FnResult([String("samples")], [FN_F64])
    var there = LentAnswers(q[unsafe_offset=_I_KEEPS] != 0 and count > 0)
    var made = there.alloc(fields, 0, [joint.variables(), n])
    if count == 0:
        return fields^
    var call = CellCall[PceCells, DEVICE]()
    var answer = call.asked(made, count, there.there)
    joint_draws[DEVICE](call, joint, answer, n, _seed(q, String("mojolearn.pce.joint_sample")), _laws(a))
    call.finish()
    there.give(fields)
    return fields^


# ---------------------------------------------------------------- expansions and rules


def _polynomial_result() -> FnResult:
    """The four fields of a Polynomial."""
    var names: List[String] = [String("coef"), String("expansion"), String("indices"), String("norms")]
    var dtypes: List[Int] = [FN_F64, FN_F64, FN_I64, FN_F64]
    return FnResult(names^, dtypes^)


def _say_basis(mut fields: FnResult, basis: Basis) raises:
    """The last three."""
    var words = basis.words()
    _write_words(fields, 1, [len(words)], words)
    fields.alloc_ints(2, [basis.many, basis.variables], basis.degrees)
    var norms = List[UInt64](capacity=basis.many)
    for j in range(basis.many):  # small-loop(the polynomials: the structure)
        norms.append(basis.norm(j))
    _write_words(fields, 3, [basis.many], norms)


def _independent(joint: Joint, what: String) raises:
    if joint.dependent():
        raise pce_refused(what + " takes independent variables: use a J of independent ones, r, and carry its points over by "
                          + "dist.inv(r.fwd(points))")


def _expansion(a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """generate_expansion(order, dist, normed, cross_truncation)."""
    var joint = _joint_at(a, q, String("dist"))
    _independent(joint, String("generate_expansion"))
    var order = q[unsafe_offset=_I_ORDER]
    var truncation = f[unsafe_offset=0]
    if order < 0:
        raise pce_refused("order must be a whole number of 0 or more")
    if not (truncation > 0.0):
        raise pce_refused("cross_truncation must be above 0: 1 for the total degree, below 1 for a hyperbolic truncation, inf for the "
                          + "full tensor product")
    var variables = joint.variables()
    var recurrence = expansion_recurrence(joint, order, _laws(a))
    var each = 2 * order + 2
    var points = List[Int](length=variables, fill=each)
    for d in range(variables):  # small-loop(the variables)
        for k in range(each - 1, 0, -1):  # small-loop(the degrees)
            if not dgt(recurrence.two[d * each + k], D64_ZERO):
                points[d] = k
    var degrees = expansion_degrees(variables, order, truncation, points)
    var many = len(degrees) // variables
    var norms = List[UInt64](capacity=many)
    for j in range(many):  # small-loop(the polynomials: the structure)
        var norm = D64_ONE
        for d in range(variables):  # small-loop(the variables)
            for k in range(1, degrees[j * variables + d] + 1):  # small-loop(the degrees)
                norm = dmul(norm, recurrence.two[d * each + k])
        if not (dgt(norm, D64_ZERO) and dle(norm, dw(1e300))):
            raise pce_refused("a polynomial's norm leaves float64's range at order " + String(order) + ": lower it, or scale the variables")
        norms.append(norm)
    var basis = Basis(variables, order, q[unsafe_offset=_I_NORMED] != 0, degrees^, recurrence.one.copy(), recurrence.two.copy(),
                      norms^, joint^)
    var fields = _polynomial_result()
    _ = fields.alloc(0, [0])
    _say_basis(fields, basis)
    return fields^


def _quadrature[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """generate_quadrature(order, dist, rule, sparse, growth)."""
    var joint = _joint_at(a, q, String("dist"))
    _independent(joint, String("generate_quadrature"))
    var order = q[unsafe_offset=_I_ORDER]
    var rule = q[unsafe_offset=_I_RULE]
    var sparse = q[unsafe_offset=_I_SPARSE] != 0
    var growth = q[unsafe_offset=_I_GROWTH] == 1
    if order < 0 or order > 1000:
        raise pce_refused("order must be a whole number from 0 to 1000")
    if growth and rule == RULE_GAUSSIAN:
        raise pce_refused("growth=True is for rule='clenshaw_curtis', whose larger rules then hold the smaller ones' points; Gauss' rules "
                          + "share none")
    if q[unsafe_offset=_I_GROWTH] == -1:
        growth = sparse and rule == RULE_CLENSHAW_CURTIS
    var variables = joint.variables()
    var fields = FnResult([String("nodes"), String("weights")], [FN_F64, FN_F64])
    if sparse:
        var grid = sparse_grid[DEVICE](joint, rule, order, growth, _laws(a))
        _write_words(fields, 0, [variables, len(grid.w)], grid.x)
        _write_words(fields, 1, [len(grid.w)], grid.w)
        return fields^
    var rules = List[Rule]()
    var n = 1
    for d in range(variables):  # driver-loop: over the variables
        rules.append(rule_of[DEVICE](joint, d, rule, order, growth, _laws(a)))
        if n > GRID_MOST // len(rules[d].x):
            raise pce_refused("a full grid of more than " + String(GRID_MOST) + " points is not served: use sparse=True, or samples")
        n *= len(rules[d].x)
    if variables > GRID_MOST // n:
        raise pce_refused("a full grid of more than " + String(GRID_MOST) + " numbers is not served: use sparse=True, or samples")
    var numbers: List[UInt64] = [UInt64(variables), UInt64(n)]
    var strides = List[UInt64](length=variables, fill=UInt64(1))
    var offsets = List[UInt64]()
    var x = List[UInt64]()
    var w = List[UInt64]()
    var step = 1
    for back in range(variables):  # small-loop(the variables)
        strides[variables - 1 - back] = UInt64(step)
        step *= len(rules[variables - 1 - back].x)
    for d in range(variables):  # small-loop(the variables)
        numbers.append(UInt64(len(rules[d].x)))
        offsets.append(UInt64(len(x)))
        x.extend(rules[d].x.copy())
        w.extend(rules[d].w.copy())
    numbers.extend(strides^)
    numbers.extend(offsets^)
    var there = LentAnswers(q[unsafe_offset=_I_KEEPS] != 0)
    var made_x = there.alloc(fields, 0, [variables, n])
    var made_w = there.alloc(fields, 1, [n])
    var call = CellCall[PceCells, DEVICE]()
    var p = call.says(numbers^)
    var nodes = call.says(x^)
    var weights = call.says(w^)
    call.run[PC_GRID](variables * n, 4, p, nodes, 0, 0, call.asked(made_x, variables * n, there.there), 0)
    call.run[PC_GRID, 1](n, 6 * variables, p, weights, 0, 0, call.asked(made_w, n, there.there), 0)
    call.finish()
    there.give(fields)
    return fields^


def _polynomial[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """make_polynomial(coef, expansion)."""
    var basis = _basis_at(a, q, String("expansion"))
    var coef = _Coef(a, q, _A_COEF, basis, String("coef"))
    var fields = _polynomial_result()
    if coef.basis:
        raise pce_refused("coef has no coefficients")
    var count = coef.given.count()
    var there = LentAnswers(coef.given.there)
    var made = there.alloc(fields, 0, coef.given.x.dims)
    var call = CellCall[PceCells, DEVICE]()
    var one = UInt64(1)
    var given = call.given(coef.given.x.address, count, coef.given.there)
    var answer = call.asked(made, count, there.there)
    call.run[PC_FOLD](count, 1, call.says([one, one]), given, 0, 0, answer, 0)
    call.finish()
    _say_basis(fields, basis)
    there.give(fields)
    return fields^


# ---------------------------------------------------------------- values


def _value[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """polynomial_value(coef, expansion, x)."""
    var basis = _basis_at(a, q, String("expansion"))
    var coef = _Coef(a, q, _A_COEF, basis, String("coef"))
    var at = _Points(a, q, basis.variables, String("x"))
    var n = at.n
    var count = coef.outputs * n
    var fields = FnResult([String("y")], [FN_F64])
    var there = LentAnswers((at.given.there or coef.given.there) and count > 0)
    var made = there.alloc(fields, 0, _joined(coef.lead(), at.tail))
    if count == 0:
        return fields^
    var call = CellCall[PceCells, DEVICE]()
    var x = call.given(at.given.x.address, basis.variables * n, at.given.there)
    var p = call.says(basis.plan(n, coef.outputs, 0))
    var table = _tabled[0, DEVICE](call, basis, p, x, n)
    var answer = call.asked(made, count, there.there)
    if coef.basis:
        call.run[PC_VALUE, 1](count, 4 * basis.variables, p, table, 0, 0, answer, 0)
    else:
        var c = call.given(coef.given.x.address, coef.given.count(), coef.given.there)
        call.run[PC_VALUE](count, 4 * basis.many * (basis.variables + 1), p, table, c, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _value_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """polynomial_value_backward(grad_y, coef, expansion, x, wrt): in the points, or (wrt 1) in the coefficients."""
    var basis = _basis_at(a, q, String("expansion"))
    var coef = _Coef(a, q, _A_COEF, basis, String("coef"))
    var at = _Points(a, q, basis.variables, String("x"))
    var grad = _Given(a, q, _A_GRAD)
    var n = at.n
    var shape = _joined(coef.lead(), at.tail)
    if not same_ints(grad.x.dims, shape):
        raise pce_refused("grad_y has shape " + grad.shape() + " and the values " + fn_shape_text(shape))
    var in_coef = q[unsafe_offset=_I_WRT] != 0
    if in_coef and coef.basis:
        raise pce_refused("the polynomials of an expansion have no coefficients: give coef for the gradient in it")
    var count = coef.given.count() if in_coef else basis.variables * n
    var fields = FnResult([String("gradient")], [FN_F64])
    var there = LentAnswers((at.given.there or coef.given.there or grad.there) and count > 0)
    var dims = coef.given.x.dims.copy() if in_coef else at.given.x.dims.copy()
    var made = there.alloc(fields, 0, dims)
    if count == 0:
        return fields^
    var call = CellCall[PceCells, DEVICE]()
    var x = call.given(at.given.x.address, basis.variables * n, at.given.there)
    var g = call.given(grad.x.address, coef.outputs * n, grad.there)
    var answer = call.asked(made, count, there.there)
    var work = 4 * basis.many * (basis.variables + coef.outputs)
    if in_coef:
        var runs = max((n + PC_RUN - 1) // PC_RUN, 1)
        var p = call.says(basis.plan(n, coef.outputs, runs))
        var table = _tabled[0, DEVICE](call, basis, p, x, n)
        var sums = answer if runs == 1 else call.room(count * runs)
        call.run[PC_MOMENT](count * runs, 4 * PC_RUN * (basis.variables + 1), p, table, 0, g, sums, 0)
        _summed[DEVICE](call, sums, count, runs, answer)
    else:
        var p = call.says(basis.plan(n, coef.outputs, 0))
        var table = _tabled[1, DEVICE](call, basis, p, x, n)
        if coef.basis:
            call.run[PC_SLOPE, 1](count, work, p, table, 0, g, answer, 0)
        else:
            var c = call.given(coef.given.x.address, coef.given.count(), coef.given.there)
            call.run[PC_SLOPE](count, work, p, table, c, g, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


# ---------------------------------------------------------------- the fits


struct _Solves(Movable):
    """A model's values at n points: (n,) of one output, (n, K) of K."""
    var given: _Given
    var outputs: Int
    var line: Bool

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, n: Int, name: String) raises:
        var given = _Given(a, q, _A_SOLVES)
        var rank = given.x.rank()
        if rank < 1 or rank > 2 or given.x.dims[0] != n or given.count() < 1:
            raise pce_refused(name + " has shape " + given.shape() + "; the model's values at " + String(n) + " points are (" + String(n)
                              + ",), or (" + String(n) + ", K) of K outputs, the points first")
        self.line = rank == 1
        self.outputs = 1 if rank == 1 else given.x.dims[1]
        self.given = given^

    def coef_shape(self, many: Int) -> List[Int]:
        if self.line:
            return [many]
        return [many, self.outputs]


def _weights_at(a: FnIntPtr, q: FnIntPtr, n: Int) raises -> _Given:
    var weights = _Given(a, q, _A_WEIGHTS)
    if not same_ints(weights.x.dims, [n]):
        raise pce_refused("weights has shape " + weights.shape() + "; there are " + String(n) + " nodes")
    return weights^


def _projected[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """fit_quadrature(orth, nodes, weights, solves)."""
    var basis = _basis_at(a, q, String("orth"))
    var at = _Points(a, q, basis.variables, String("nodes"))
    var n = at.n
    var weights = _weights_at(a, q, n)
    var solves = _Solves(a, q, n, String("solves"))
    var count = basis.many * solves.outputs
    var fields = _polynomial_result()
    var there = LentAnswers(at.given.there or weights.there or solves.given.there)
    var made = there.alloc(fields, 0, solves.coef_shape(basis.many))
    var call = CellCall[PceCells, DEVICE]()
    var x = call.given(at.given.x.address, basis.variables * n, at.given.there)
    var w = call.given(weights.x.address, n, weights.there)
    var y = call.given(solves.given.x.address, n * solves.outputs, solves.given.there)
    var answer = call.asked(made, count, there.there)
    var runs = (n + PC_RUN - 1) // PC_RUN
    var p = call.says(basis.plan(n, solves.outputs, runs))
    var table = _tabled[0, DEVICE](call, basis, p, x, n)
    var sums = answer if runs == 1 else call.room(count * runs)
    call.run[PC_MOMENT, 1](count * runs, 4 * PC_RUN * (basis.variables + 2), p, table, w, y, sums, 0)
    _summed[DEVICE](call, sums, count, runs, answer)
    call.finish()
    _say_basis(fields, basis)
    there.give(fields)
    return fields^


def _projected_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """fit_quadrature_backward(grad_coef, orth, nodes, weights, solves, wrt): in the solves (0), the weights (1) or the nodes (2)."""
    var basis = _basis_at(a, q, String("orth"))
    var at = _Points(a, q, basis.variables, String("nodes"))
    var n = at.n
    var weights = _weights_at(a, q, n)
    var solves = _Solves(a, q, n, String("solves"))
    var grad = _Given(a, q, _A_GRAD)
    var shape = solves.coef_shape(basis.many)
    if not same_ints(grad.x.dims, shape):
        raise pce_refused("grad_coef has shape " + grad.shape() + " and the coefficients " + fn_shape_text(shape))
    var wrt = q[unsafe_offset=_I_WRT]
    var fields = FnResult([String("gradient")], [FN_F64])
    var there = LentAnswers(at.given.there or weights.there or solves.given.there or grad.there)
    var dims = solves.given.x.dims.copy()
    if wrt == 1:
        dims = weights.x.dims.copy()
    elif wrt == 2:
        dims = at.given.x.dims.copy()
    var made = there.alloc(fields, 0, dims)
    var call = CellCall[PceCells, DEVICE]()
    var x = call.given(at.given.x.address, basis.variables * n, at.given.there)
    var w = call.given(weights.x.address, n, weights.there)
    var g = call.given(grad.x.address, basis.many * solves.outputs, grad.there)
    var p = call.says(basis.plan(n, solves.outputs, 0))
    var work = 4 * basis.many * (basis.variables + solves.outputs)
    if wrt == 0:
        var table = _tabled[0, DEVICE](call, basis, p, x, n)
        var answer = call.asked(made, n * solves.outputs, there.there)
        call.run[PC_FIT_BACK](n * solves.outputs, work, p, table, g, w, answer, 0)
    else:
        var y = call.given(solves.given.x.address, n * solves.outputs, solves.given.there)
        if wrt == 1:
            var table = _tabled[0, DEVICE](call, basis, p, x, n)
            call.run[PC_FIT_BACK, 1](n, work, p, table, g, y, call.asked(made, n, there.there), 0)
        else:
            var table = _tabled[1, DEVICE](call, basis, p, x, n)
            var each = call.room(n * solves.outputs)
            call.run[PC_WEIGHED](n * solves.outputs, 2, call.says([UInt64(solves.outputs)]), y, w, 0, each, 0)
            var answer = call.asked(made, basis.variables * n, there.there)
            call.run[PC_FIT_BACK, 2](basis.variables * n, work, p, table, g, each, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _field_of(handle: Int, name: String) raises -> Int:
    """The place of a RESULT's field."""
    var found = result_at(handle)
    for k in range(len(found[].arrays)):  # small-loop(one answer's fields)
        if found[].arrays[k].name == name:
            return k
    raise Error("RuntimeError: mojolearn.pce: a function called inside this one did not answer " + name)


def _least_squares[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], design: Int, right: Int, n: Int, many: Int, outputs: Int,
                                 mut held: _Results) raises -> Int:
    """The least-squares solution of the float64 arrays `design` (n, P) and `right` (n, K), as an array (P, K) of float64 words:
    linalg.lstsq of the two in float32."""
    var a = call.room((n * many + 1) // 2)
    call.run[PC_NARROW](n * many, 2, 0, design, 0, 0, a, 0)
    var b = call.room((n * outputs + 1) // 2)
    call.run[PC_NARROW](n * outputs, 2, 0, right, 0, 0, b, 0)
    call.wait()
    var block = CArrayBlock()
    var a_dims: List[Int] = [n, many]
    var b_dims: List[Int] = [n, outputs]
    comptime if DEVICE:
        block.add_described("a", device_lend_record(call.place(a), MEMBER_F32, a_dims), device_lend_word(MEMBER_F32), a_dims)
        block.add_described("b", device_lend_record(call.place(b), MEMBER_F32, b_dims), device_lend_word(MEMBER_F32), b_dims)
    else:
        block.add("a", call.place(a), MEMBER_F32, a_dims)
        block.add("b", call.place(b), MEMBER_F32, b_dims)
    var handle = verify_c_function_call(verify_c_function_find(String("linalg.lstsq")), List[String](), List[SchemaValue](), block.keys,
                                        block.datas, block.ranks, block.shapes, block.dtypes, 0, 0)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    held.handles.append(handle)
    var found = result_at(handle)
    var k = _field_of(handle, String("x"))
    var count = many * outputs
    if found[].arrays[k].count() != count or (found[].arrays[k].dtype & ~RESULT_LAYOUT_DEVICE) != FN_F32:
        raise Error("RuntimeError: mojolearn.pce: linalg.lstsq did not answer one float32 number a coefficient")
    var x: Int
    if found[].arrays[k].on_device():
        x = call.given(found[].arrays[k].device_word(0), (count + 1) // 2, True)
    else:
        x = _narrow_words[DEVICE](call, fn_lent[DType.float32](Int(found[].arrays[k].data.unsafe_ptr()), count))
    var wide = call.room(count)
    call.run[PC_WIDE](count, 2, 0, x, 0, 0, wide, 0)
    return wide


def _narrow_words[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], numbers: Span[Float32, MutUntrackedOrigin]) raises -> Int:
    """Float32 numbers of the host as an array of whole 64-bit words of the call."""
    var words = List[UInt64](length=(len(numbers) + 1) // 2, fill=UInt64(0))
    var to = fn_lent[DType.float32](Int(words.unsafe_ptr()), len(numbers))
    for k in range(len(numbers)):  # small-loop(the coefficients of one model)
        to[k] = numbers[k]
    return call.says(words^)


def _by_estimator[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], handle: Int, design: Int, right: Int, n: Int, many: Int,
                                outputs: Int, mut fields: FnResult) raises -> Int:
    """The coefficients that a copy of the caller's linear estimator finds, as an array (P, K) of float64 words."""
    var name = verify_c_state_class(handle)
    var keys = List[String]()
    var values = List[SchemaValue]()
    var listed = verify_c_param_names(handle)
    var parts = listed.split("\n")
    for k in range(1, len(parts)):  # small-loop(the estimator's parameters)
        var key = String(parts[k])
        if key.byte_length() == 0:
            continue
        var value = verify_c_param_value(handle, key)
        if value.kind > SCHEMA_VALUE_NUMBERS:
            raise pce_refused("fit_regression: model's parameter " + key + " holds an object: give the estimator with a number, a word or None "
                              + "there")
        if key == "fit_intercept" and value.number != 0.0:
            raise pce_refused("fit_regression: model is made with fit_intercept=False: the expansion's first polynomial is the constant")
        keys.append(key^)
        values.append(value^)
    var a = call.room((n * many + 1) // 2)
    call.run[PC_NARROW](n * many, 2, 0, design, 0, 0, a, 0)
    var b = call.room((n * outputs + 1) // 2)
    call.run[PC_NARROW](n * outputs, 2, 0, right, 0, 0, b, 0)
    call.wait()
    var form = EstimatorForm(name, String("pce.fit_regression"), keys, values)
    var word = MEMBER_F32
    comptime if DEVICE:
        word = MEMBER_F32 | DEVICE_ARRAY_BIT
    var x = FormX(form, call.place(a), n, many, word)
    var y = FormBeside(form, x, call.place(b), n, outputs, word, FORM_READS_Y)
    form.fit(x.view, y.view, MemberMatrix(), 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    y.keep()
    form.notices(fields.notice_texts, fields.notice_categories)
    var found = List[ResultArray]()
    form.attribute(String("coef_"), String("coef"), found)
    var count = many * outputs
    if len(found) < 1 or found[0].count() != count:
        raise pce_refused("fit_regression: model has no coef_ of one number a polynomial: it is a linear regression, Lasso(alpha, "
                          + "fit_intercept=False) for a sparse expansion")
    var words = List[UInt64](length=count, fill=D64_ZERO)
    var dtype = found[0].dtype
    if found[0].on_device() or (dtype != FN_F32 and dtype != FN_F64):
        raise Error("RuntimeError: mojolearn.pce: " + name + ".coef_ is no host array of float32 or float64 numbers")
    var narrow = fn_lent[DType.float32](Int(found[0].data.unsafe_ptr()), count if dtype == FN_F32 else 0)
    var wide = fn_lent[DType.float64](Int(found[0].data.unsafe_ptr()), count if dtype == FN_F64 else 0)
    for k in range(outputs):  # small-loop(the outputs of one model)
        for j in range(many):  # small-loop(its polynomials)
            var at = k * many + j
            words[j * outputs + k] = dw(Float64(narrow[at]) if dtype == FN_F32 else wide[at])
    _ = len(found)  # read through its address above
    return call.says(words^)


def _regressed[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """fit_regression(polynomials, abscissas, evals, model)."""
    var basis = _basis_at(a, q, String("polynomials"))
    var at = _Points(a, q, basis.variables, String("abscissas"))
    var n = at.n
    var evals = _Solves(a, q, n, String("evals"))
    var outputs = evals.outputs
    var many = basis.many
    var count = many * outputs
    var fields = _polynomial_result()
    var there = LentAnswers(at.given.there or evals.given.there)
    var made = there.alloc(fields, 0, evals.coef_shape(many))
    var held = _Results()
    var call = CellCall[PceCells, DEVICE]()
    var x = call.given(at.given.x.address, basis.variables * n, at.given.there)
    var y = call.given(evals.given.x.address, n * outputs, evals.given.there)
    var answer = call.asked(made, count, there.there)
    var p = call.says(basis.plan(n, outputs, 0))
    var table = _tabled[0, DEVICE](call, basis, p, x, n)
    var design = call.room(n * many)
    call.run[PC_VALUE, 2](n * many, 4 * basis.variables, p, table, 0, 0, design, 0)
    if q[unsafe_offset=_I_MODEL] != 0:
        var found = _by_estimator[DEVICE](call, q[unsafe_offset=_I_MODEL], design, y, n, many, outputs, fields)
        var one = UInt64(1)
        call.run[PC_FOLD](count, 1, call.says([one, one]), found, 0, 0, answer, 0)
    else:
        var first = _least_squares[DEVICE](call, design, y, n, many, outputs, held)
        var solved = result_at(held.handles[0])
        var rank = _field_of(held.handles[0], String("rank"))
        var reached = Int(fn_lent[DType.int64](Int(solved[].arrays[rank].data.unsafe_ptr()), 1)[0])
        if reached < many:
            fields.notice(1, "mojolearn.pce.fit_regression: the " + String(n) + " points determine " + String(reached) + " of the "
                             + String(many) + " coefficients: the answer is the one of least norm. Give more points, or fewer polynomials")
        var left = call.room(n * outputs)
        call.run[PC_RESIDUAL](n * outputs, 2 * many, call.says([UInt64(many), UInt64(outputs)]), design, first, y, left, 0)
        var more = _least_squares[DEVICE](call, design, left, n, many, outputs, held)
        call.run[PC_ADD](count, 2, 0, first, more, 0, answer, 0)
    call.finish()
    held.keep()
    _say_basis(fields, basis)
    there.give(fields)
    return fields^


# ---------------------------------------------------------------- the statistics


struct _Squared(ImplicitlyCopyable, Movable):
    """The arrays of the square of a centred polynomial: the numbers of its steps, the coupling coefficients and q (pce/cells.mojo),
    and how many polynomials the products have."""
    var p: Int
    var t: Int
    var square: Int
    var many: Int

    def __init__(out self, p: Int, t: Int, square: Int, many: Int):
        self.p = p
        self.t = t
        self.square = square
        self.many = many


def _squared[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], basis: Basis, outputs: Int, centred: Int) raises -> _Squared:
    var products = product_degrees(basis.degrees, basis.variables)
    var many = len(products) // basis.variables
    var points = 2 * basis.most + 1
    var each = 2 * basis.most + 2
    var numbers: List[UInt64] = [UInt64(points)]
    for d in range(basis.variables):  # small-loop(the variables)
        numbers.extend(gauss_numbers(basis.one, basis.two, d * each, basis.points(d)))
        while len(numbers) < 1 + (d + 1) * (4 + 2 * points):  # small-loop(a block's numbers)
            numbers.append(D64_ZERO)
    var nodes = call.room(basis.variables * points)
    var weights = call.room(basis.variables * points)
    call.run[PC_NODE, 1](basis.variables * points, 400 * points, call.says(numbers^), 0, 0, 0, nodes, weights)
    var at_nodes = call.says(basis.plan(points, 1, 0))
    var table = _tabled[2, DEVICE](call, basis, at_nodes, nodes, points)
    var wide = basis.most + 1
    var couplings = basis.variables * wide * wide * points
    var t = call.room(couplings)
    call.run[PC_TRIPLE](couplings, 4 * points, call.says([UInt64(basis.variables), UInt64(basis.most)]), table, weights, 0, t, 0)
    var p = call.says(basis.plan_of(1, outputs, 0, products))
    var square = call.room(many * outputs)
    call.run[PC_SQUARE](many * outputs, 2 * basis.many * basis.many * basis.variables, p, centred, t, 0, square, 0)
    return _Squared(p, t, square, many)


def _statistic_shape(which: Int, variables: Int, coef: _Coef) -> List[Int]:
    var axes = List[Int]()
    if which == ST_SENS_M or which == ST_SENS_T or which == ST_SENS_M2:
        axes.append(variables)
        if which == ST_SENS_M2:
            axes.append(variables)
    if not coef.line:
        axes.append(coef.outputs)
        if which == ST_COV or which == ST_CORR:
            axes.append(coef.outputs)
    return axes^


def _count_of(shape: List[Int]) -> Int:
    var count = 1
    for k in range(len(shape)):  # small-loop(the axes)
        count *= shape[k]
    return count


def _scaled[KIND: Int, DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], coef: _Coef, basis: Basis, p: Int) raises -> Int:
    """The coefficients of the orthonormal polynomials, (P, K); KIND 1: the constant's 0."""
    var count = basis.many * coef.outputs
    var made = call.room(count)
    var c = 0 if coef.basis else call.given(coef.given.x.address, count, coef.given.there)
    if not coef.basis:
        call.run[PC_GAMMA, KIND](count, 2, p, c, 0, 0, made, 0)
        return made
    call.run[PC_GAMMA, 2](count, 2, p, 0, 0, 0, made, 0)
    comptime if KIND == 0:
        return made
    else:  # (the constant itself is polynomial 0 of the expansion: its one number is taken away)
        var numbers = List[UInt64](length=count, fill=D64_ZERO)
        numbers[0] = dw(-1.0)
        var centred = call.room(count)
        call.run[PC_ADD](count, 2, 0, made, call.says(numbers^), 0, centred, 0)
        return centred


def _statistic[DEVICE: Bool](which: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """E .. Kurt of (coef, expansion)."""
    var basis = _basis_at(a, q, String("expansion"))
    var coef = _Coef(a, q, _A_COEF, basis, String("coef"))
    var outputs = coef.outputs
    var shape = _statistic_shape(which, basis.variables, coef)
    var count = _count_of(shape)
    var fields = FnResult([String("statistic")], [FN_F64])
    var there = LentAnswers(coef.given.there and count > 0)
    var made = there.alloc(fields, 0, shape)
    if count == 0:
        return fields^
    var call = CellCall[PceCells, DEVICE]()
    var p = call.says(basis.plan(1, outputs, 0))
    var answer = call.asked(made, count, there.there)
    if which == ST_SKEW or which == ST_KURT:
        var centred = _scaled[1, DEVICE](call, coef, basis, p)
        var squared = _squared[DEVICE](call, basis, outputs, centred)
        var work = 4 * squared.many
        if which == ST_SKEW:
            call.run[PC_STAT, ST_SKEW](count, work, squared.p, centred, squared.square, 0, answer, 0)
        elif q[unsafe_offset=_I_FISHER] == 0:
            call.run[PC_STAT, ST_KURT](count, work, squared.p, centred, squared.square, 0, answer, 0)
        else:
            var pearson = call.room(count)
            call.run[PC_STAT, ST_KURT](count, work, squared.p, centred, squared.square, 0, pearson, 0)
            var less = call.says(List[UInt64](length=count, fill=dw(-3.0)))
            call.run[PC_ADD](count, 2, 0, pearson, less, 0, answer, 0)
    else:
        var gamma = _scaled[0, DEVICE](call, coef, basis, p)
        var work = basis.many * (basis.variables + 4)
        comptime for KIND in range(ST_SKEW):
            if which == KIND:
                call.run[PC_STAT, KIND](count, work, p, gamma, 0, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _statistic_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """statistic_backward(grad, coef, expansion, statistic): the gradient in the coefficients."""
    var which = q[unsafe_offset=_I_STATISTIC]
    var basis = _basis_at(a, q, String("expansion"))
    var coef = _Coef(a, q, _A_COEF, basis, String("coef"))
    if coef.basis:
        raise pce_refused("the polynomials of an expansion have no coefficients: give coef")
    var outputs = coef.outputs
    var grad = _Given(a, q, _A_GRAD)
    var shape = _statistic_shape(which, basis.variables, coef)
    if not same_ints(grad.x.dims, shape):
        raise pce_refused("grad has shape " + grad.shape() + " and the statistic " + fn_shape_text(shape))
    var count = basis.many * outputs
    var fields = FnResult([String("gradient")], [FN_F64])
    var there = LentAnswers(coef.given.there or grad.there)
    var made = there.alloc(fields, 0, coef.given.x.dims)
    var call = CellCall[PceCells, DEVICE]()
    var p = call.says(basis.plan(1, outputs, 0))
    var g = call.given(grad.x.address, _count_of(shape), grad.there)
    var answer = call.asked(made, count, there.there)
    var work = 8 * (outputs + basis.variables * basis.variables + basis.variables)
    var sweep = basis.many * (basis.variables + 4)
    if which == ST_SKEW or which == ST_KURT:
        var centred = _scaled[1, DEVICE](call, coef, basis, p)
        var squared = _squared[DEVICE](call, basis, outputs, centred)
        var pair = call.room(2 * outputs)
        if which == ST_SKEW:
            call.run[PC_STAT, ST_SKEW_PAIR](outputs, 4 * basis.many, squared.p, centred, squared.square, 0, pair, 0)
            call.run[PC_STAT_BACK, ST_SKEW](count, work, squared.p, centred, squared.square, g, answer, pair)
        else:
            call.run[PC_STAT, ST_KURT_PAIR](outputs, 4 * squared.many, squared.p, centred, squared.square, 0, pair, 0)
            var cube = call.room(count)
            call.run[PC_CUBE](count, 2 * basis.many * squared.many * basis.variables, squared.p, centred, squared.t, squared.square,
                              cube, 0)
            call.run[PC_STAT_BACK, ST_KURT](count, work, squared.p, centred, cube, g, answer, pair)
    else:
        var gamma = _scaled[0, DEVICE](call, coef, basis, p)
        var first = 0
        var second = 0
        if which == ST_STD or which == ST_CORR:
            first = call.room(outputs)
            call.run[PC_STAT, ST_STD](outputs, sweep, p, gamma, 0, 0, first, 0)
        if which == ST_CORR:
            second = first
            first = call.room(outputs * outputs)
            call.run[PC_STAT, ST_CORR](outputs * outputs, 3 * sweep, p, gamma, 0, 0, first, 0)
        if which == ST_SENS_M or which == ST_SENS_T or which == ST_SENS_M2:
            first = call.room(outputs)
            call.run[PC_STAT, ST_VAR](outputs, sweep, p, gamma, 0, 0, first, 0)
            second = call.room(_count_of(shape))
            comptime for KIND in range(ST_SENS_M, ST_SKEW):
                if which == KIND:
                    call.run[PC_STAT, KIND](_count_of(shape), sweep, p, gamma, 0, 0, second, 0)
        comptime for KIND in range(ST_SKEW):
            if which == KIND:
                call.run[PC_STAT_BACK, KIND](count, work, p, gamma, first, g, answer, second)
    call.finish()
    there.give(fields)
    return fields^


def _percentiles[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, backward: Bool) raises -> FnResult:
    """Perc(coef, expansion, q, sample, seed), or its gradient in the coefficients: the samples, their values, each output's order by
    merges of runs, and the two values a percentile stands between."""
    var basis = _basis_at(a, q, String("expansion"))
    var coef = _Coef(a, q, _A_COEF, basis, String("coef"))
    if backward and coef.basis:
        raise pce_refused("the polynomials of an expansion have no coefficients: give coef")
    var percent = _Given(a, q, _A_Q)
    var n = q[unsafe_offset=_I_SAMPLE]
    var outputs = coef.outputs
    if percent.x.rank() > 1:
        raise pce_refused("q has shape " + percent.shape() + "; it is a percentage, or a line of them")
    if n < 1 or n > GRID_MOST // max(outputs, basis.variables):
        raise pce_refused("sample must be a whole number of 1 or more, and sample times the outputs at most " + String(GRID_MOST))
    var asked = percent.count()
    var given = fn_lent[DType.uint64](percent.x.address, asked)
    var shape = _joined(percent.x.dims, coef.lead())
    var grad = _Given(a, q, _A_GRAD)
    if backward and not same_ints(grad.x.dims, shape):
        raise pce_refused("grad has shape " + grad.shape() + " and the percentiles " + fn_shape_text(shape))
    var numbers: List[UInt64] = [UInt64(n), UInt64(asked), UInt64(outputs)]
    var high = List[UInt64]()
    var share = List[UInt64]()
    for k in range(asked):  # small-loop(the percentages)
        if not (dge(given[k], D64_ZERO) and dle(given[k], dw(100.0))):
            raise pce_refused("Percentiles must be in the range [0, 100]")
        var place = dmul(dw(dv(given[k]) / 100.0), dfrom_int(n - 1))
        var low = min(dto_int(dfloor(place)), n - 1)
        numbers.append(UInt64(low))
        high.append(UInt64(min(low + 1, n - 1)))
        share.append(dsub(place, dfrom_int(low)))
    numbers.extend(high^)
    numbers.extend(share^)
    var count = basis.many * outputs if backward else asked * outputs
    var fields = FnResult([String("gradient") if backward else String("percentiles")], [FN_F64])
    var there = LentAnswers((coef.given.there or (backward and grad.there)) and count > 0)
    var made = there.alloc(fields, 0, coef.given.x.dims if backward else shape)
    if count == 0:
        return fields^
    var call = CellCall[PceCells, DEVICE]()
    var x = call.room(basis.variables * n)
    joint_draws[DEVICE](call, basis.joint, x, n, _seed(q, String("mojolearn.pce.Perc")), _laws(a))
    var plan = basis.plan(n, outputs, 0)
    var p = call.says(plan.copy())
    var table = _tabled[0, DEVICE](call, basis, p, x, n)
    var values = call.room(outputs * n)
    if coef.basis:
        call.run[PC_VALUE, 1](outputs * n, 4 * basis.variables, p, table, 0, 0, values, 0)
    else:
        var c = call.given(coef.given.x.address, coef.given.count(), coef.given.there)
        call.run[PC_VALUE](outputs * n, 4 * basis.many * (basis.variables + 1), p, table, c, 0, values, 0)
    var order = call.room(outputs * n)
    var other = call.room(outputs * n)
    call.run[PC_NUMBER](outputs * n, 1, call.says([UInt64(n)]), 0, 0, 0, order, 0)
    var width = 1
    while width < n:  # driver-loop: over the merges, runs twice as wide each time
        call.run[PC_MERGE](outputs * n, 40, call.says([UInt64(n), UInt64(width)]), order, values, 0, other, 0)
        swap(order, other)
        width *= 2
    var answer = call.asked(made, count, there.there)
    if backward:
        numbers.extend(plan^)
        var g = call.given(grad.x.address, asked * outputs, grad.there)
        call.run[PC_PICK_BACK](count, 8 * asked * basis.variables, call.says(numbers^), table, order, g, answer, 0)
    else:
        call.run[PC_PICK](count, 8, call.says(numbers^), order, values, 0, answer, 0)
    call.finish()
    there.give(fields)
    return fields^


def _answered[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    if operation == 0:
        return _joint(a, q)
    if operation == 1 or operation == 2:
        return _mapped[DEVICE](a, q, operation == 2)
    if operation == 3:
        return _sampled[DEVICE](a, q)
    if operation == 4 or operation == 5:
        return _map_backward[DEVICE](a, q, operation == 5)
    if operation == 6:
        return _expansion(a, q, f)
    if operation == 7:
        return _quadrature[DEVICE](a, q)
    if operation == 8:
        return _polynomial[DEVICE](a, q)
    if operation == 9:
        return _value[DEVICE](a, q)
    if operation == 10:
        return _value_backward[DEVICE](a, q)
    if operation == 11:
        return _projected[DEVICE](a, q)
    if operation == 12:
        return _projected_backward[DEVICE](a, q)
    if operation == 13:
        return _regressed[DEVICE](a, q)
    if operation < 14 + ST_COUNT:
        return _statistic[DEVICE](operation - 14, a, q)
    if operation == 24:
        return _statistic_backward[DEVICE](a, q)
    return _percentiles[DEVICE](a, q, operation == 26)


def pce_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                            sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.pce.functions.v1" on the column DEVICE names (module note)."""
    try:
        if na != PF_ADDRESSES or np != PF_INTS or nf != PF_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.pce entry: the request layout differs")
        if operation < 0 or operation >= PF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.pce entry: unknown operation " + String(operation))
        var wide = LentWide(aa, na, pp, np)  # (float32 or int32 numbers on the device widened there)
        wide.ranked(_A_COEF, 10 * _A_COEF + 9, 10 * _A_COEF)
        wide.ranked(_A_POINTS, 10 * _A_POINTS + 9, 10 * _A_POINTS)
        wide.ranked(_A_WEIGHTS, 10 * _A_WEIGHTS + 9, 10 * _A_WEIGHTS)
        wide.ranked(_A_SOLVES, 10 * _A_SOLVES + 9, 10 * _A_SOLVES)
        wide.ranked(_A_GRAD, 10 * _A_GRAD + 9, 10 * _A_GRAD)
        var fields = _answered[DEVICE](operation, FnIntPtr(unsafe_from_address=wide.aa), FnIntPtr(unsafe_from_address=wide.pp),
                                       FnF64Ptr(unsafe_from_address=ff))
        wide.keep()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
