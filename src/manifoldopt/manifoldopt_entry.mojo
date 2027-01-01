# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.manifoldopt behind the C interface: the table "mojolearn.manifoldopt.functions.v1" (core/schema/functions/manifoldopt.json).

  1 .. 13   the manifolds: euclidean, positive, sphere, oblique, stiefel, grassmann, special_orthogonal_group, unitary_group,
            symmetric_positive_definite, psd_fixed_rank, elliptope, fixed_rank_embedded, product: each answers a manifold's table
  14, 15    dimension, typical_dist
  16 .. 27  inner_product, norm, dist, projection, embedding, euclidean_to_riemannian_gradient, euclidean_to_riemannian_hessian, retraction, exp,
            log, transport, pair_mean
  28, 29    random_point, random_tangent_vector
  30        manifold_vjp: the gradient through 16 .. 27
  31, 32    riemannian_gradient, riemannian_hessian of a cost
  33 .. 37  steepest_descent, conjugate_gradient, trust_regions, particle_swarm, nelder_mead
  38        problem_vjp: the gradient through 31, 32 and through an optimum
  39        make_problem: a manifold and a cost as one array (manifoldopt/problem.mojo), which 33 .. 38 take in the place of the two

THE REQUEST (read by manifoldopt/admit.mojo):
  addresses 0 the manifold's table (int64, on the host), 1 point, 2 .. 4 the operation's other arrays, 5 the gradient given, 6 args (float64;
            a session's float32 tensor on the device), 7 the problem (int64, on the host). product: 7 the list of its manifolds
            (core/function_call.mojo's table of a list: their count, then address, columns, dtype and the address of [rank, extents] of each)
  ints      k array k's rank, 8 + 8 k .. its extents, 64 + k its dtype word, for k under 7; 80 .. 96 as admit.mojo names them (I_*);
            97 the problem's rank, 98 whether the answers stay on the device of a call that was lent nothing there, 100 .. the problem's
            extents
  floats    0 min_gradient_norm, 1 min_step_size, 2 contraction_factor, 3 sufficient_decrease, 4 initial_step_size, 5 optimism, 6 orth_value,
            7 kappa, 8 theta, 9 rho_prime, 10 rho_regularization, 11 Delta0, 12 Delta_bar, 13 nostalgia or reflection, 14 social or
            expansion, 15 contraction

ON THE DEVICE a call is one launch, an optimization's iterations included (manifoldopt/device_run.mojo); of a call that was lent an array every
answer stays there. Python-free; no state; each function of this file once per call."""
from core.d64_words import dsqrt64, dw
from core.device_lent import LentAnswers
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_lent, f5_mint, f5_text_field,
)
from core.member_dtypes import MEMBER_F64, MEMBER_I32, MEMBER_I64, member_dtype_bytes
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from manifoldopt.admit import (
    A_GIVEN, A_MANIFOLD, A_ONE, A_POINT, A_PROBLEM, Asking, I_BETA, I_COPIES, I_K, I_MAXEVAL, I_MAXINNER, I_MAXITER, I_MAXTRY, I_MININNER,
    I_N, I_OF, I_P, I_POPULATION, I_RETRACTION, I_SEARCH, I_SEED, I_SIZE, Placed, factor_checked, mo_cost, mo_manifold, mo_problem, mo_shape, mo_solver,
)
from manifoldopt.device_run import mo_run_device
from manifoldopt.host_run import mo_run_host
from manifoldopt.manifolds import (
    Factor, OF_DIST, OF_DRAW, OF_EMBED, OF_EXP, OF_GRADIENT, OF_HESSIAN, OF_INNER, OF_LOG, OF_MIDDLE, OF_NORM, OF_PROJECT, OF_RETRACT,
    OF_TRANSPORT,
)
from manifoldopt.problem import factor_row
from manifoldopt.words import (
    END_EVALUATIONS, END_GRADIENT, END_ITERATIONS, END_STEP, JOB_COST_PULL, JOB_GRADIENT, JOB_GRADIENT_PULL, JOB_HESSIAN, JOB_HESSIAN_PULL, JOB_OPTIMUM_PULL, JOB_RANDOM, JOB_SOLVE, JOB_TAPE, JOB_TAPE_PULL, LINE_ADAPTIVE, MF_ROOT_BELOW,
    MH_BETA, MH_DRAWS, MH_MAXEVAL, MH_MAXINNER, MH_MAXITER, MH_MAXTRY, MH_MININNER, MH_NORMALS, MH_SEARCH, MH_STARTS, MK_ELLIPTOPE, MK_EUCLIDEAN,
    MK_FIXED_RANK, MK_GRASSMANN, MK_OBLIQUE, MK_POSITIVE, MK_PSD_RANK, MK_ROTATIONS, MK_SPD, MK_STIEFEL, MK_UNITARY, MT_WORDS, NU_ALL, NU_ENOUGH,
    NU_FIRST, NU_GRAD, NU_HOPE, NU_INWARD, NU_KAPPA, NU_ORTH, NU_RADIUS, NU_REGULAR, NU_RHO, NU_SEED, NU_SELF, NU_SHRINK, NU_STEP, NU_THETA,
    NU_WIDEST, SC_COST, SC_P1, SC_STEP, SG_MAIN, SM_CONJUGATE, SM_REGION, SM_SIMPLEX, SM_SWARM,
)
from optimize.points_asked_cells import PA_UNIT

comptime MO_FN_ABI = "mojolearn.manifoldopt.functions.v1"
comptime MO_FN_PRODUCT = 13
comptime MO_FN_DIMENSION = 14
comptime MO_FN_TYPICAL = 15
comptime MO_FN_INNER = 16
comptime MO_FN_MIDDLE = 27
comptime MO_FN_POINT = 28
comptime MO_FN_TANGENT = 29
comptime MO_FN_VJP = 30
comptime MO_FN_GRADIENT = 31
comptime MO_FN_HESSIAN = 32
comptime MO_FN_DESCENT = 33
comptime MO_FN_SIMPLEX = 37
comptime MO_FN_PROBLEM_VJP = 38
comptime MO_FN_PROBLEM = 39
comptime MO_FN_OPERATION_COUNT = 40  # one past the highest code
comptime MO_FN_ADDRESSES = 8
comptime MO_FN_INTS = 108
comptime MO_FN_FLOATS = 16

comptime _WHERE = "mojolearn.manifoldopt."
comptime _EPS = Float64(2.220446049250313e-16)

# ---- what an argument or an answer of an operation is
comptime _NONE = 0
comptime _POINT = 1
comptime _TANGENT = 2
comptime _AMBIENT = 3
comptime _NUMBER = 4


def _name_of(which: Int) -> String:
    if which == OF_INNER:
        return String("inner_product")
    if which == OF_NORM:
        return String("norm")
    if which == OF_DIST:
        return String("dist")
    if which == OF_PROJECT:
        return String("projection")
    if which == OF_EMBED:
        return String("embedding")
    if which == OF_GRADIENT:
        return String("euclidean_to_riemannian_gradient")
    if which == OF_HESSIAN:
        return String("euclidean_to_riemannian_hessian")
    if which == OF_RETRACT:
        return String("retraction")
    if which == OF_EXP:
        return String("exp")
    if which == OF_LOG:
        return String("log")
    return String("transport") if which == OF_TRANSPORT else String("pair_mean")


def _takes(which: Int) -> List[Int]:
    """What the operation's arrays after the point are, then what it answers."""
    var second = _NONE
    var third = _NONE
    var first = _TANGENT
    var made = _TANGENT
    if which == OF_INNER:
        second = _TANGENT
        made = _NUMBER
    elif which == OF_NORM:
        made = _NUMBER
    elif which == OF_DIST:
        first = _POINT
        made = _NUMBER
    elif which == OF_PROJECT:
        first = _AMBIENT
    elif which == OF_EMBED:
        made = _AMBIENT
    elif which == OF_GRADIENT:
        first = _POINT
    elif which == OF_HESSIAN:
        first = _POINT
        second = _POINT
        third = _TANGENT
    elif which == OF_RETRACT or which == OF_EXP:
        made = _POINT
    elif which == OF_LOG:
        first = _POINT
    elif which == OF_TRANSPORT:
        first = _POINT
        second = _TANGENT
    else:
        first = _POINT
        made = _POINT
    var kinds: List[Int] = [first, second, third, made]
    return kinds^


def _count_of(s: Asking, kind: Int) -> Int:
    if kind == _POINT:
        return s.man.point()
    if kind == _TANGENT:
        return s.man.tangent()
    if kind == _AMBIENT:
        return s.man.ambient()
    return 1


def _shape_of(s: Asking, kind: Int) -> List[Int]:
    """One problem's shape of a point, a tangent, an ambient array or a number."""
    if kind == _NUMBER:
        return List[Int]()
    if kind == _AMBIENT and len(s.man.factors) == 1 and s.man.factors[0].kind == MK_FIXED_RANK:
        ref m = s.man.factors[0]
        var whole: List[Int] = [m.n, m.p]
        return whole^
    return s.own_shape(_count_of(s, kind))


def _answer(mut there: LentAnswers, mut fields: List[ResultArray], name: String, dtype: Int, shape: List[Int]) raises -> Int:
    """One answer's words: on the device where the call was lent an array, else a field of the RESULT."""
    if there.there:
        return there.make(name.copy(), dtype, shape, f5_count(shape) * member_dtype_bytes(dtype), 0)
    fields.append(f5_field(name.copy(), dtype, shape, False))
    return f5_addr(fields[len(fields) - 1])


def _run(s: Asking) raises:
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        mo_run_host(s.call)
    else:
        mo_run_device(s.call)


# ---------------------------------------------------------------- the manifolds


def _table(rows: List[Int64], result: Int) raises:
    var shape: List[Int] = [len(rows) // MT_WORDS, MT_WORDS]
    var fields = List[ResultArray]()
    fields.append(f5_field(String("manifold"), MEMBER_I64, shape, False))
    f5_fill(fields[0], rows)
    f5_mint(fields^, result)


def _constructed(operation: Int, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """1 .. 12, a factor; 13, the factors of several manifolds one after another."""
    if operation == MO_FN_PRODUCT:
        var where = String(_WHERE) + "Product"
        if a[unsafe_offset=A_PROBLEM] == 0:
            raise Error("ValueError: " + where + ": manifolds must hold at least one manifold")
        var table = f5_ints(a[unsafe_offset=A_PROBLEM])
        var rows = List[Int64]()
        for k in range(table[unsafe_offset=0]):  # small-loop(the manifolds)
            var address = table[unsafe_offset=1 + 4 * k]
            var extents = f5_ints(table[unsafe_offset=1 + 4 * k + 3])
            var count = 1
            for e in range(extents[unsafe_offset=0]):  # small-loop(one table's axes)
                count *= extents[unsafe_offset=1 + e]
            _ = mo_manifold(address, count, where)
            rows.extend(f5_lent[DType.int64](address, count))
        _table(rows, result)
        return
    var kinds: List[Int] = [MK_EUCLIDEAN, MK_POSITIVE, MK_OBLIQUE, MK_OBLIQUE, MK_STIEFEL, MK_GRASSMANN, MK_ROTATIONS, MK_UNITARY, MK_SPD,
                            MK_PSD_RANK, MK_ELLIPTOPE, MK_FIXED_RANK]
    var kind = kinds[operation - 1]
    var n = q[unsafe_offset=I_N]
    var p = q[unsafe_offset=I_P]
    var k = q[unsafe_offset=I_K]
    # (the manifolds with a factor k of copies in their classes; of the others a point is one)
    var several = operation == 2 or (operation >= 5 and operation <= 9)
    var made = Factor(kind, n, p, k, q[unsafe_offset=I_COPIES] if several else 1, q[unsafe_offset=I_RETRACTION])
    if operation == 1:       # (n,) or (n, m): the third size says which
        made.k = 0 if p == 0 else p
        made.p = max(p, 1) if p >= 0 else p
    elif operation == 3:     # one unit column of all the numbers; the third size the columns of their shape
        made.k = p
        made.n = n * p if p > 0 else n
        made.p = 1 if p >= 0 and n >= 1 else 0
    elif operation == 4:
        made.k = -1
    elif operation == 7 or operation == 8 or operation == 9:
        made.p = n
    factor_checked(made, String(_WHERE) + made.title())
    _table(factor_row(made), result)


def _problem(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """make_problem."""
    var words = mo_problem(a, q, String(_WHERE) + "Problem")
    var shape: List[Int] = [len(words)]
    var fields = List[ResultArray]()
    fields.append(f5_field(String("problem"), MEMBER_I64, shape, False))
    f5_fill(fields[0], words)
    f5_mint(fields^, result)


def _measured(operation: Int, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """dimension and typical_dist, whole numbers of the table alone."""
    var where = String(_WHERE) + ("dimension" if operation == MO_FN_DIMENSION else "typical_dist")
    var man = mo_manifold(a[unsafe_offset=A_MANIFOLD], f5_count(mo_shape(q, A_MANIFOLD)), where)
    var fields = List[ResultArray]()
    if operation == MO_FN_DIMENSION:
        fields.append(f5_field(String("dimension"), MEMBER_I64, List[Int](), False))
        var own: List[Int64] = [Int64(man.dimension())]
        f5_fill(fields[0], own)
    else:
        fields.append(f5_field(String("typical_dist"), MEMBER_F64, List[Int](), False))
        var own: List[Float64] = [dsqrt64(man.spread())]
        f5_fill(fields[0], own)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- an operation, and the gradient through it


def _refused_where_none(s: Asking, which: Int) raises:
    """The operations a factor has not, in words."""
    if which == OF_EXP or which == OF_LOG or which == OF_DIST or which == OF_MIDDLE:
        var lacks = s.man.lacks(which != OF_EXP)
        if lacks.byte_length() > 0:
            raise Error("NotImplementedError: " + s.where + ": " + lacks + " has no " + ("exponential map" if which == OF_EXP else
                        "logarithm (and so no distance and no middle)") + " in closed form; " + ("retraction" if which == OF_EXP else
                        "transport and projection") + (" is" if which == OF_EXP else " are") + " served for it")
    if which == OF_HESSIAN and s.man.holds(MK_FIXED_RANK):
        raise Error("NotImplementedError: " + s.where + ": the Riemannian Hessian of FixedRankEmbedded is not formed from the Euclidean one; "
                    + "riemannian_hessian of a cost takes it from two gradients")


def _operation(which: Int, pulls: Bool, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """16 .. 27, or (pulls) manifold_vjp of one of them."""
    var where = String(_WHERE) + ("manifold_vjp" if pulls else _name_of(which))
    var s = Asking(a, q, JOB_TAPE_PULL if pulls else JOB_TAPE, where)
    _refused_where_none(s, which)
    var kinds = _takes(which)
    var names: List[String] = [String("point"), String("first") if pulls else String("the second array"),
                               String("second") if pulls else String("the third array"), String("third") if pulls else String("the fourth array")]
    var owns = List[List[Int]]()
    var counts = List[Int]()
    var regs = List[Int]()
    for k in range(4):  # small-loop(the operation's arrays)
        var kind = _POINT if k == 0 else kinds[k - 1]
        regs.append(0)
        counts.append(0)
        owns.append(List[Int]())
        if kind == _NONE:
            if pulls and a[unsafe_offset=A_POINT + k] != 0:
                raise Error("ValueError: " + where + ": " + _name_of(which) + " takes no " + names[k])
            continue
        counts[k] = _count_of(s, kind)
        var placed = s.take(a, q, A_POINT + k, k, counts[k], _shape_of(s, kind), names[k])
        owns[k] = placed.own.copy()
        regs[k] = s.tape.reg(counts[k])
        s.regs[k] = regs[k]
    var made = kinds[3]
    var words = _count_of(s, made)
    var own = _shape_of(s, made)
    # an answer is flat where the array it is most like was given flat
    if made != _NUMBER and len(own) > 1 and len(owns[0]) == 1:
        own = [words]
    if pulls:
        _ = s.take(a, q, A_GIVEN, 4, words, own, "grad")
        s.call.each = counts[0] + counts[1] + counts[2] + counts[3]
    var dst = s.tape.reg(words)
    s.tape.begin(SG_MAIN)
    s.man.write(s.tape, which, regs[0], regs[1], regs[2], regs[3], dst)
    s.tape.end()
    var fields = List[ResultArray]()
    var there = LentAnswers(s.call.there)
    if pulls:
        for k in range(4):  # small-loop(the operation's arrays)
            s.answers(k, dst if k == 0 else 0, counts[k])
            if counts[k] > 0:
                s.call.out_at[k] = _answer(there, fields, String("grad_") + names[k], MEMBER_F64, s.answer_shape(owns[k]))
    else:
        s.answers(0, dst, words)
        s.call.out_at[0] = _answer(there, fields, String("result"), MEMBER_F64, s.answer_shape(own))
    s.finish(List[UInt64]())
    _run(s)
    there.give_into(fields)
    f5_mint(fields^, result)


def _random(operation: Int, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """random_point and random_tangent_vector: problem b draws from stream b of the seed."""
    var points = operation == MO_FN_POINT
    var s = Asking(a, q, JOB_RANDOM, String(_WHERE) + ("random_point" if points else "random_tangent_vector"))
    var point = s.man.point()
    var tangent = s.man.tangent()
    var own = s.own_shape(point if points else tangent)
    var x = 0
    if points:
        var size = q[unsafe_offset=I_SIZE]
        if size == 0 or size < -1:
            raise Error("ValueError: " + s.where + ": size must be a whole number above 0, or None")
        if size > 0:
            var batch: List[Int] = [size]
            s.joins(batch, "size")
        s.step(0, 0, False)
    else:
        var placed = s.take(a, q, A_POINT, 0, point, s.own_shape(point), "point")
        if len(placed.own) == 1:
            own = [tangent]
        x = s.tape.reg(point)
        s.regs[0] = x
    var draws = s.tape.reg(3 * s.man.draws)
    var words = point if points else tangent
    var dst = s.tape.reg(words)
    s.tape.begin(SG_MAIN)
    if points:
        s.man.write(s.tape, OF_DRAW, 0, draws, draws + s.man.draws, 0, dst)
    else:
        s.man.write(s.tape, OF_PROJECT, x, draws + 2 * s.man.draws, 0, 0, dst)
        var square = s.tape.reg(1)
        s.man.write(s.tape, OF_INNER, x, dst, dst, 0, square)
        var scale = s.tape.map(square, 1, MF_ROOT_BELOW)
        s.tape.line(dst, -1, dst, words, 1.0, scale)
    s.tape.end()
    s.tape.num[NU_SEED] = UInt64(q[unsafe_offset=I_SEED])
    s.put(MH_STARTS, 1)
    s.put(MH_NORMALS, draws)
    s.put(MH_DRAWS, s.man.draws)
    var fields = List[ResultArray]()
    var there = LentAnswers(s.call.there)
    s.answers(0, dst, words)
    s.call.out_at[0] = _answer(there, fields, String("result"), MEMBER_F64, s.answer_shape(own))
    s.finish(List[UInt64]())
    _run(s)
    there.give_into(fields)
    f5_mint(fields^, result)


# ---------------------------------------------------------------- a cost


def _derived(operation: Int, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """riemannian_gradient and riemannian_hessian."""
    var bends = operation == MO_FN_HESSIAN
    var s = Asking(a, q, JOB_HESSIAN if bends else JOB_GRADIENT, String(_WHERE) + ("riemannian_hessian" if bends else "riemannian_gradient"))
    var placed = s.take(a, q, A_POINT, 0, s.man.point(), s.own_shape(s.man.point()), "point")
    var tangent = s.man.tangent()
    if bends:
        _ = s.take(a, q, A_ONE, 2, tangent, s.own_shape(tangent), "tangent_vector")
    var plan = List[UInt64]()
    var args = Placed()
    var asks = False
    mo_cost(s, a, q, 1, plan, args, asks)
    var r = mo_solver(s, SM_REGION, asks, _args_of(s, args), 0, True)
    var own = s.own_shape(tangent)
    if len(placed.own) == 1:
        own = [tangent]
    var fields = List[ResultArray]()
    var there = LentAnswers(s.call.there)
    s.answers(0, r.made, tangent)
    s.call.out_at[0] = _answer(there, fields, String("result"), MEMBER_F64, s.answer_shape(own))
    s.finish(plan)
    _run(s)
    there.give_into(fields)
    f5_mint(fields^, result)


def _args_of(s: Asking, args: Placed) -> Int:
    """The numbers of args one problem takes."""
    return f5_count(args.own) if len(args.own) > 0 or s.call.words[1] > 0 else 0


def _problem_vjp(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradient in args through an optimum (of='optimum'), in point and args through the Riemannian gradient ('gradient') and through the cost
    ('cost'), in tangent_vector through the Riemannian Hessian ('hessian')."""
    var of = q[unsafe_offset=I_OF]
    var jobs: List[Int] = [JOB_OPTIMUM_PULL, JOB_GRADIENT_PULL, JOB_HESSIAN_PULL, JOB_COST_PULL]
    var job = jobs[of]
    var s = Asking(a, q, job, String(_WHERE) + "problem_vjp")
    var point = s.man.point()
    var tangent = s.man.tangent()
    if s.man.holds(MK_FIXED_RANK) and of == 0:
        raise Error("NotImplementedError: " + s.where + ": of='optimum' does not serve FixedRankEmbedded: the parts u, s and vt of a matrix are not "
                    + "unique, so they have no derivative; take the optimum over PSDFixedRank or Stiefel, or differentiate the matrix")
    var placed = s.take(a, q, A_POINT, 0, point, s.own_shape(point), "point")
    var words = point if of == 0 else (tangent if of != 3 else 1)
    var shape = s.own_shape(words) if of != 3 else List[Int]()
    if len(placed.own) == 1 and of != 3:
        shape = [words]
    _ = s.take(a, q, A_GIVEN, 4, words, shape, "grad")
    var plan = List[UInt64]()
    var args = Placed()
    var asks = False
    mo_cost(s, a, q, 1, plan, args, asks)
    var count = _args_of(s, args)
    if of == 0 and count == 0:
        raise Error("ValueError: " + s.where + ": of='optimum' is the gradient in args, and the cost takes none: an optimum does not depend on where "
                    + "its search began")
    var r = mo_solver(s, SM_REGION, asks, count, 0, True)
    var fields = List[ResultArray]()
    var there = LentAnswers(s.call.there)
    var args_shape = s.answer_shape(args.own)
    if of == 0:
        # an inner solve to rounding; what is under NU_STEP of the largest curvature is no curvature
        s.tape.num[NU_KAPPA] = dw(Float64(1.0e-06) if asks else Float64(1.0e-12))
        s.tape.num[NU_THETA] = dw(0.0)
        s.tape.num[NU_STEP] = dw(Float64(1.0e-03) if asks else Float64(1.0e-10))
        s.put(MH_MAXINNER, 2 * s.man.dimension() + 20)
        s.answers(0, r.made, count)
        s.call.out_at[0] = _answer(there, fields, String("gradient"), MEMBER_F64, args_shape)
    elif of == 1 or of == 3:
        if of == 1:
            s.call.each = point + count
        s.answers(0, r.made, point)
        s.call.out_at[0] = _answer(there, fields, String("gradient"), MEMBER_F64, s.answer_shape(placed.own))
        if count > 0:
            s.answers(1, r.made + point if of == 3 else 0, count)
            s.call.out_at[1] = _answer(there, fields, String("grad_args"), MEMBER_F64, args_shape)
    else:
        s.call.each = tangent
        s.answers(0, r.made, tangent)
        s.call.out_at[0] = _answer(there, fields, String("gradient"), MEMBER_F64, s.answer_shape(shape))
    s.finish(plan)
    _run(s)
    there.give_into(fields)
    f5_mint(fields^, result)


def _positive(where: String, name: String, value: Float64) raises:
    if not (value > 0.0):
        raise Error("ValueError: " + where + ": " + name + " must be above 0, got " + String(value))


def _reason(how: Int) -> String:
    """What END_* `how` (manifoldopt/words.mojo) says."""
    if how == END_GRADIENT:
        return String("the gradient is shorter than min_gradient_norm")
    if how == END_ITERATIONS:
        return String("max_iterations was reached")
    if how == END_EVALUATIONS:
        return String("max_cost_evaluations was reached")
    if how == END_STEP:
        return String("no step, or only one shorter than min_step_size, lowers the cost")
    return String("a value is not a number")


def _solve(operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """33 .. 37."""
    var method = operation - MO_FN_DESCENT
    var names: List[String] = [String("steepest_descent"), String("conjugate_gradient"), String("trust_regions"), String("particle_swarm"),
                               String("nelder_mead")]
    var where = String(_WHERE) + names[method]
    if a[unsafe_offset=A_PROBLEM] == 0 and a[unsafe_offset=A_MANIFOLD] == 0:
        raise Error("TypeError: " + where + ": give problem, a manifoldopt.Problem(manifold, cost), or cost and manifold")
    var s = Asking(a, q, JOB_SOLVE, where)
    var dimension = s.man.dimension()
    if dimension < 1:
        raise Error("ValueError: " + where + ": the manifold is of dimension 0: there is nothing to optimize over")
    var population = 0
    if method >= SM_SWARM:
        var lacks = s.man.lacks(True)
        if lacks.byte_length() > 0:
            raise Error("NotImplementedError: " + where + ": " + lacks + " has no logarithm in closed form, by which this method moves its points; "
                        + "steepest_descent, conjugate_gradient and trust_regions serve it")
        population = dimension + 1 if method == SM_SIMPLEX else q[unsafe_offset=I_POPULATION]
        if population == -1:
            population = min(40, 10 * dimension)
        if population < 1 or population > 1 << 20:
            raise Error("ValueError: " + where + ": population_size must be a whole number from 1 to 1048576")
    var given = a[unsafe_offset=A_POINT] != 0
    var own = s.own_shape(s.man.point())
    if given:
        var placed = s.take(a, q, A_POINT, 0, s.man.point(), own, "initial_point")
        own = placed.own.copy()
    var plan = List[UInt64]()
    var args = Placed()
    var asks = False
    mo_cost(s, a, q, 1, plan, args, asks)
    if not given:
        s.step(0, 0, False)
    var r = mo_solver(s, method, asks, _args_of(s, args), population, given)
    var maxiter = q[unsafe_offset=I_MAXITER]
    var maxeval = q[unsafe_offset=I_MAXEVAL]
    if maxiter == -1:
        maxiter = max(500, 4 * dimension) if method == SM_SWARM else (max(2000, 4 * dimension) if method == SM_SIMPLEX else 1000)
    if maxeval == -1:
        maxeval = 5000
        if method >= SM_SWARM:
            maxeval = max(5000 if method == SM_SWARM else 1000, 2 * dimension)
        elif method == SM_REGION:
            maxeval = 2147483647
    if maxiter < 0 or maxeval < 1:
        raise Error("ValueError: " + where + ": max_iterations must be 0 or more and max_cost_evaluations 1 or more")
    s.put(MH_MAXITER, maxiter)
    s.put(MH_MAXEVAL, maxeval)
    s.put(MH_BETA, q[unsafe_offset=I_BETA])
    s.put(MH_SEARCH, q[unsafe_offset=I_SEARCH])
    # what the two line searches differ in where the caller says nothing (Pymanopt's BackTrackingLineSearcher and AdaptiveLineSearcher)
    var adaptive = q[unsafe_offset=I_SEARCH] == LINE_ADAPTIVE
    var tries = q[unsafe_offset=I_MAXTRY]
    if tries < -1:
        raise Error("ValueError: " + where + ": max_line_search_iterations must be 0 or more")
    s.put(MH_MAXTRY, (10 if adaptive else 25) if tries == -1 else tries)
    s.put(MH_MININNER, q[unsafe_offset=I_MININNER])
    var inner = q[unsafe_offset=I_MAXINNER]
    s.put(MH_MAXINNER, dimension if inner == -1 else inner)
    s.tape.num[NU_SEED] = UInt64(q[unsafe_offset=I_SEED])
    var places: List[Int] = [NU_GRAD, NU_STEP, NU_SHRINK, NU_ENOUGH, NU_FIRST, NU_HOPE, NU_ORTH, NU_KAPPA, NU_THETA, NU_RHO]
    for k in range(len(places)):  # small-loop(the settings)
        var value = f[unsafe_offset=k]
        if k == 3 and value != value:  # (sufficient_decrease was not given)
            value = 0.5 if adaptive else 1.0e-04
        if k == 6 and value != value:  # (nor orth_value: no restart)
            value = 1.0e300
        if not (value >= 0.0):
            raise Error("ValueError: " + where + ": the tolerances and factors of a search are numbers of 0 or more")
        s.tape.num[places[k]] = dw(value)
    s.tape.num[NU_REGULAR] = dw(f[unsafe_offset=10] * (PA_UNIT if asks else _EPS))
    if method <= SM_CONJUGATE:
        _positive(where, "initial_step_size", f[unsafe_offset=4])
        if not (f[unsafe_offset=2] > 0.0 and f[unsafe_offset=2] < 1.0):
            raise Error("ValueError: " + where + ": contraction_factor must be between 0 and 1")
    if method == SM_REGION:
        var widest = f[unsafe_offset=12]
        if widest != widest:
            widest = dsqrt64(s.man.spread())
        var first = f[unsafe_offset=11]
        if first != first:
            first = widest / 8.0
        _positive(where, "Delta_bar", widest)
        _positive(where, "Delta0", first)
        if first > widest:
            raise Error("ValueError: " + where + ": Delta0 must be at most Delta_bar")
        if inner == 0 or inner < -1 or f[unsafe_offset=9] >= 0.25:
            raise Error("ValueError: " + where + ": maxinner must be above 0 and rho_prime below 1/4")
        s.tape.num[NU_WIDEST] = dw(widest)
        s.tape.num[NU_RADIUS] = dw(first)
    if method >= SM_SWARM:
        s.tape.num[NU_SELF] = dw(f[unsafe_offset=13])
        s.tape.num[NU_ALL] = dw(f[unsafe_offset=14])
        s.tape.num[NU_INWARD] = dw(f[unsafe_offset=15])
    s.call.work *= 1 + min(maxiter, 32) * max(population, 4)
    var fields = List[ResultArray]()
    var there = LentAnswers(s.call.there)
    var number = List[Int]()
    s.answers(0, r.x, s.man.point())
    s.answers(1, r.sc + SC_COST, 1)
    s.answers(2, r.sc + SC_P1, 1)
    s.call.out_at[0] = _answer(there, fields, "point", MEMBER_F64, s.answer_shape(own))
    s.call.out_at[1] = _answer(there, fields, "cost", MEMBER_F64, s.answer_shape(number))
    s.call.iterations = _answer(there, fields, "iterations", MEMBER_I32, s.answer_shape(number))
    s.call.ended = _answer(there, fields, "status", MEMBER_I32, s.answer_shape(number))
    s.call.out_at[2] = _answer(there, fields, "gradient_norm", MEMBER_F64, s.answer_shape(number))
    s.call.evaluations = _answer(there, fields, "cost_evaluations", MEMBER_I32, s.answer_shape(number))
    s.answers(3, r.sc + SC_STEP, 1)
    s.call.out_at[3] = _answer(there, fields, "step_size", MEMBER_F64, s.answer_shape(number))
    s.finish(plan)
    _run(s)
    if not s.call.there:  # (of answers that stay on the device status alone says it: no number comes home for a text)
        var texts = List[String]()
        var how = f5_lent[DType.int32](s.call.ended, s.call.problems)
        for k in range(len(how)):  # PACK: a text a problem
            texts.append(_reason(Int(how[k])))
        fields.append(f5_text_field("stopping_criterion", texts, 0 if len(s.batch) == 0 else 1))
    there.give_into(fields)
    f5_mint(fields^, result)


def manifoldopt_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                            sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.manifoldopt.functions.v1" (module note)."""
    try:
        if na != MO_FN_ADDRESSES or np != MO_FN_INTS or nf != MO_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn manifoldopt entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation >= 1 and operation <= MO_FN_PRODUCT:
            _constructed(operation, a, q, result)
        elif operation == MO_FN_DIMENSION or operation == MO_FN_TYPICAL:
            _measured(operation, a, q, result)
        elif operation >= MO_FN_INNER and operation <= MO_FN_MIDDLE:
            _operation(operation - MO_FN_INNER, False, a, q, result)
        elif operation == MO_FN_POINT or operation == MO_FN_TANGENT:
            _random(operation, a, q, result)
        elif operation == MO_FN_VJP:
            _operation(q[unsafe_offset=I_OF], True, a, q, result)
        elif operation == MO_FN_GRADIENT or operation == MO_FN_HESSIAN:
            _derived(operation, a, q, result)
        elif operation >= MO_FN_DESCENT and operation <= MO_FN_SIMPLEX:
            _solve(operation, a, q, f, result)
        elif operation == MO_FN_PROBLEM_VJP:
            _problem_vjp(a, q, result)
        elif operation == MO_FN_PROBLEM:
            _problem(a, q, result)
        else:
            raise Error("RuntimeError: mojolearn manifoldopt entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
