# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize's older names behind the C interface (lane w750, 2026-12-23): fmin, fmin_powell, fmin_bfgs, fmin_cg,
fmin_ncg, fmin_l_bfgs_b, fmin_tnc, fmin_slsqp, fmin_cobyla, fminbound, brent, golden, bracket, leastsq. scipy has both
names of each operation (minimize(method=...) and fmin_...), so both are offered; every one here is a request of minimize's,
minimize_scalar's or least_squares' own function (optimize/inner_call.mojo) and its answer in the older function's order.
bracket runs the scalar minimizers' own search (optimize/scalar_body.mojo `opt_bracket`), and fmin_slsqp with constraint
programs optimize/rules_fn_run.mojo.

The function, and the constraints of fmin_slsqp, are UserObjectives; the derivatives are the programs' own, exact, so
fprime takes None or a bool and epsilon, approx_grad and epsfcn change nothing; but fmin_ncg's epsilon is the step of its
Hessian products, which are differences of the exact gradient.

THE REQUEST (optimize/search_request.mojo): array 0 x0, then the function's; ints 78 full_output, 84 maxiter and 85 maxfun
(-1: None); floats in the signature's order."""
from core.fn_f5_shared import f5_count, f5_mint, f5_text_field
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from core.result_store import ResultArray
from optimize.fn_shared import opt_put, opt_put_int, opt_put_one
from optimize.inner_call import InnerCall
from optimize.lsq_fn_entry import LSQ_F_COV, LSQ_F_FACTOR, leastsq_code, leastsq_message
from optimize.opt_run import opt_min_message, opt_min_status
from optimize.asked_run import AskedObjective
from optimize.root_fn_entry import leastsq_diag
from optimize.roots_asked import asked_program
from optimize.row_answers import RowAnswers  # lane w922
from optimize.rules_body import rules_row
from optimize.asked_run import AskedObjective, asked_objective_of  # lane w1254
from optimize.lent_parts import LentParts
from optimize.value_objects import RulePrograms, rule_program
from optimize.rules_fn_run import RuledAnswer, RuledProblem, ruled_asked_run, ruled_run, ruled_told
from optimize.scalar_body import (
    SF_BRACKET, SF_BRACKET_LIMIT, SR_FA, SR_FB, SR_FC, SR_LEN, SR_NFEV, SR_XA, SR_XB, SR_XC, opt_bracket,
)
from optimize.open_root_body import OptProgramFn
from optimize.fn_shared import opt_ran_on_cpu
from optimize.asked_one import AskedOne  # lane w1253
from optimize.asked_programs import asked_stands
from optimize.one_device import OneFn, one_check, one_holds_data  # lane w996
from optimize.scalar_fn_entry import _BOUNDED, _BRENT, _GOLDEN, _ONE_NUMBER, _plan_of, _words
from optimize.search_request import (
    S_FULL, S_FUN, S_FUN2, S_FUN3, S_OWN, SEARCH_MOST, SearchCall, SearchNotes, plan_slots, plan_values,
)
from optimize.words import (
    MIN_BFGS, MIN_CG, MIN_COBYLA, MIN_LBFGS, MIN_NELDER_MEAD, MIN_NEWTON_CG, MIN_POWELL, MIN_SLSQP, MIN_TNC,
)

comptime _I_MAXITER = S_OWN
comptime _I_MAXFUN = S_OWN + 1
comptime _I_M = S_OWN + 2      # fmin_l_bfgs_b's m, fmin_tnc's maxCGit
comptime _I_MAXLS = S_OWN + 3
comptime _I_NORM = S_OWN + 4   # fmin_bfgs, fmin_cg: norm was given (else inf); fmin_ncg: epsilon was


struct _Older(Movable):
    """A minimize call, and which of its fields the older function answers, in its order."""

    var solve: InnerCall
    var names: List[String]
    var renamed: List[String]

    def __init__(out self, call: SearchCall):
        self.solve = InnerCall()
        self.solve.array(0, call, 0)
        self.names = List[String]()
        self.renamed = List[String]()

    def limit(mut self, call: SearchCall, slot: Int, key: String):
        """maxiter or maxfun, when it is not None."""
        if call.q[unsafe_offset=slot] >= 0:
            self.solve.option(key, Float64(call.q[unsafe_offset=slot]))

    def answer(mut self, var name: String, var renamed: String):
        self.names.append(name^)
        self.renamed.append(renamed^)

    def run(mut self, call: SearchCall, method: Int) raises:
        call.needs("f" if method == MIN_BFGS or method == MIN_CG or method == MIN_NEWTON_CG else "func")
        self.solve.minimize(call, call.q[unsafe_offset=S_FUN], method)

    def mint(mut self, call: SearchCall, short: Int) raises:
        """The first `short` fields always, the others with full_output."""
        var fields = List[ResultArray]()
        for k in range(len(self.names)):  # small-loop(the older function's answers)
            if k < short or call.q[unsafe_offset=S_FULL] != 0:
                fields.append(self.solve.field(self.names[k], self.renamed[k]))
        var notes = SearchNotes()
        self.solve.done(notes)
        notes.mint(fields^, call.result)


def fmin_run(call: SearchCall) raises:
    """Array 1 initial_simplex; floats 0 xtol, 1 ftol."""
    var o = _Older(call)
    o.solve.option("xatol", call.f[unsafe_offset=0])
    o.solve.option("fatol", call.f[unsafe_offset=1])
    o.limit(call, _I_MAXITER, "maxiter")
    o.limit(call, _I_MAXFUN, "maxfev")
    if call.given(1):  # (lane w795: minimize's own array)
        var shape = call.shape(1)
        if len(shape) != 2:
            raise Error("ValueError: `initial_simplex` should be an array of shape (N+1,N)")
        o.solve.a[15] = call.a[unsafe_offset=1]
        o.solve.q[80] = shape[0]
        o.solve.q[81] = shape[1]
    o.run(call, MIN_NELDER_MEAD)
    o.answer("x", "xopt")
    o.answer("fun", "fopt")
    o.answer("nit", "iter")
    o.answer("nfev", "funcalls")
    o.answer("status", "warnflag")
    o.mint(call, 1)


def fmin_powell_run(call: SearchCall) raises:
    """Array 1 direc; floats 0 xtol, 1 ftol."""
    var o = _Older(call)
    o.solve.option("xtol", call.f[unsafe_offset=0])
    o.solve.option("ftol", call.f[unsafe_offset=1])
    o.limit(call, _I_MAXITER, "maxiter")
    o.limit(call, _I_MAXFUN, "maxfev")
    if call.given(1):
        o.solve.a[12] = call.a[unsafe_offset=1]
        o.solve.q[74] = _order(call, 1, "direc")
    o.run(call, MIN_POWELL)
    o.answer("x", "xopt")
    o.answer("fun", "fopt")
    o.answer("direc", "direc")
    o.answer("nit", "iter")
    o.answer("nfev", "funcalls")
    o.answer("status", "warnflag")
    o.mint(call, 1)


def _order(call: SearchCall, k: Int, name: String) raises -> Int:
    var shape = call.shape(k)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise call.refuse(name + " must be a square matrix")
    return shape[0]


def fmin_bfgs_run(call: SearchCall) raises:
    """Array 1 hess_inv0; floats 0 gtol, 1 norm, 2 xrtol, 3 c1, 4 c2."""
    var o = _Older(call)
    o.solve.option("gtol", call.f[unsafe_offset=0])
    if call.q[unsafe_offset=_I_NORM] != 0:
        o.solve.option("norm", call.f[unsafe_offset=1])
    o.solve.option("xrtol", call.f[unsafe_offset=2])
    o.solve.option("c1", call.f[unsafe_offset=3])
    o.solve.option("c2", call.f[unsafe_offset=4])
    o.limit(call, _I_MAXITER, "maxiter")
    if call.given(1):
        o.solve.a[10] = call.a[unsafe_offset=1]
        o.solve.q[73] = _order(call, 1, "hess_inv0")
    o.run(call, MIN_BFGS)
    o.answer("x", "xopt")
    o.answer("fun", "fopt")
    o.answer("jac", "gopt")
    o.answer("hess_inv", "Bopt")
    o.answer("nfev", "func_calls")
    o.answer("njev", "grad_calls")
    o.answer("status", "warnflag")
    o.mint(call, 1)


def fmin_cg_run(call: SearchCall) raises:
    """Floats 0 gtol, 1 norm, 3 c1, 4 c2."""
    var o = _Older(call)
    o.solve.option("gtol", call.f[unsafe_offset=0])
    if call.q[unsafe_offset=_I_NORM] != 0:
        o.solve.option("norm", call.f[unsafe_offset=1])
    o.solve.option("c1", call.f[unsafe_offset=3])
    o.solve.option("c2", call.f[unsafe_offset=4])
    o.limit(call, _I_MAXITER, "maxiter")
    o.run(call, MIN_CG)
    o.answer("x", "xopt")
    o.answer("fun", "fopt")
    o.answer("nfev", "func_calls")
    o.answer("njev", "grad_calls")
    o.answer("status", "warnflag")
    o.mint(call, 1)


def fmin_ncg_run(call: SearchCall) raises:
    """Floats 0 avextol, 1 epsilon, 3 c1, 4 c2; ints 73 fhess_p, 74 fhess, 88 epsilon given."""
    var o = _Older(call)
    if call.q[unsafe_offset=S_FUN2] != 0 and call.q[unsafe_offset=S_FUN3] != 0:
        raise call.refuse("give fhess or fhess_p, one of them")
    o.solve.q[50] = call.q[unsafe_offset=S_FUN3]  # minimize's hess as a program (lane w1432)
    o.solve.q[49] = call.q[unsafe_offset=S_FUN2]  # minimize's hessp; with it eps is not read, as in scipy
    o.solve.option("xtol", call.f[unsafe_offset=0])
    if call.q[unsafe_offset=_I_NORM] != 0:  # the step of the Hessian's products, which are differences of the gradient
        o.solve.option("eps", call.f[unsafe_offset=1])
    o.solve.option("c1", call.f[unsafe_offset=3])
    o.solve.option("c2", call.f[unsafe_offset=4])
    o.limit(call, _I_MAXITER, "maxiter")
    o.run(call, MIN_NEWTON_CG)
    o.answer("x", "xopt")
    o.answer("fun", "fopt")
    o.answer("nfev", "fcalls")
    o.answer("njev", "gcalls")
    o.answer("nhev", "hcalls")
    o.answer("status", "warnflag")
    o.mint(call, 1)


def fmin_l_bfgs_b_run(call: SearchCall) raises:
    """Array 1 bounds; ints 86 m, 87 maxls; floats 0 factr, 1 pgtol."""
    var o = _Older(call)
    if call.given(1):
        o.solve.array(4, call, 1)
    if not (call.f[unsafe_offset=0] >= 0.0) or not (call.f[unsafe_offset=1] >= 0.0):
        raise call.refuse("factr and pgtol must be nonnegative")
    o.solve.option("maxcor", Float64(call.q[unsafe_offset=_I_M]))
    o.solve.option("maxls", Float64(call.q[unsafe_offset=_I_MAXLS]))
    o.solve.option("ftol", call.f[unsafe_offset=0] * 2.220446049250313e-16)
    o.solve.option("gtol", call.f[unsafe_offset=1])
    o.limit(call, _I_MAXITER, "maxiter")
    o.limit(call, _I_MAXFUN, "maxfun")
    o.run(call, MIN_LBFGS)
    o.answer("x", "x")
    o.answer("fun", "f")
    o.answer("jac", "grad")
    o.answer("message", "task")
    o.answer("nfev", "funcalls")
    o.answer("nit", "nit")
    o.answer("status", "warnflag")
    o.mint(call, 7)


def fmin_tnc_run(call: SearchCall) raises:
    """Arrays 1 bounds, 2 scale, 3 offset; int 86 maxCGit; floats 0 eta, 1 stepmx, 2 accuracy, 3 fmin, 4 ftol, 5 xtol,
    6 pgtol, 7 rescale."""
    var o = _Older(call)
    if call.given(1):
        o.solve.array(4, call, 1)
    if call.given(2):
        o.solve.a[13] = call.a[unsafe_offset=2]
        o.solve.q[75] = f5_count(call.shape(2))
    if call.given(3):
        o.solve.a[14] = call.a[unsafe_offset=3]
        o.solve.q[76] = f5_count(call.shape(3))
    var keys: List[String] = ["eta", "stepmx", "accuracy", "minfev", "ftol", "xtol", "gtol", "rescale"]
    for k in range(len(keys)):  # small-loop(the method's settings)
        o.solve.option(keys[k], call.f[unsafe_offset=k])
    o.solve.option("maxCGit", Float64(call.q[unsafe_offset=_I_M]))
    o.limit(call, _I_MAXFUN, "maxfun")
    o.run(call, MIN_TNC)
    o.answer("x", "x")
    o.answer("nfev", "nfeval")
    o.answer("status", "rc")
    o.mint(call, 3)


def fmin_cobyla_run(call: SearchCall) raises:
    """scipy/optimize/_cobyla_py.py `fmin_cobyla` (lane w787): int 74 cons, whose every value must be at least 0, 85
    maxfun; floats rhobeg, rhoend, catol; consargs (fn_shared.mojo A_RULE_ARGS). It answers x alone."""
    if call.q[unsafe_offset=S_FUN3] == 0:
        raise Error("TypeError: " + call.where + ": no constraint: give cons, a mojolearn.optimize.UserObjective over a "
                    + "saved mojolearn.ops program whose every value must be at least 0")
    var o = _Older(call)
    o.solve.q[78] = call.q[unsafe_offset=S_FUN3]  # minimize's ineq_constraint
    o.solve.rule_args(call)
    o.solve.option("rhobeg", call.f[unsafe_offset=0])
    o.solve.option("tol", call.f[unsafe_offset=1])
    o.solve.option("catol", call.f[unsafe_offset=2])
    o.limit(call, _I_MAXFUN, "maxiter")
    o.run(call, MIN_COBYLA)
    o.answer("x", "x")
    o.mint(call, 1)


def fmin_slsqp_run[DEVICE: Bool](call: SearchCall) raises:
    """Array 1 bounds; ints 73 f_eqcons, 74 f_ieqcons, 84 iter; float 0 acc."""
    if call.q[unsafe_offset=_I_MAXITER] < 0 or call.q[unsafe_offset=_I_MAXITER] > SEARCH_MOST:
        raise call.refuse("iter must be in [0, 16777216], got " + String(call.q[unsafe_offset=_I_MAXITER]))
    if not (call.f[unsafe_offset=0] >= 0.0):
        raise call.refuse("acc must be nonnegative, got " + String(call.f[unsafe_offset=0]))
    if call.q[unsafe_offset=S_FUN2] == 0 and call.q[unsafe_offset=S_FUN3] == 0:
        var o = _Older(call)
        if call.given(1):
            o.solve.array(4, call, 1)
        o.solve.option("maxiter", Float64(call.q[unsafe_offset=_I_MAXITER]))
        o.solve.option("ftol", call.f[unsafe_offset=0])
        o.run(call, MIN_SLSQP)
        o.answer("x", "out")
        o.answer("fun", "fx")
        o.answer("nit", "its")
        o.answer("status", "imode")
        o.answer("message", "smode")
        o.mint(call, 1)
        return
    var batched = False
    var count = 0
    var n = call.starts(0, batched, count)
    if batched:
        raise call.refuse("x0 is one start, (n,), with constraint programs")
    var p = RuledProblem(n)
    p.maxiter = call.q[unsafe_offset=_I_MAXITER]
    p.acc = call.f[unsafe_offset=0]
    # lane w1254: a program that calls the library: solved in rounds (one length word read of each that does not)
    var asked = AskedObjective()
    if call.q[unsafe_offset=S_FUN] != 0:
        asked = asked_objective_of(call.q[unsafe_offset=S_FUN])
    if asked.on or _calls(call.q[unsafe_offset=S_FUN2]) or _calls(call.q[unsafe_offset=S_FUN3]):
        _fmin_slsqp_asked[DEVICE](call, p, n, asked)
        return
    var plan = call.objective(S_FUN, "func", n)
    var eq = List[Float32]()
    var iq = List[Float32]()
    if call.q[unsafe_offset=S_FUN2] != 0:
        eq = call.program(S_FUN2, "f_eqcons")
        call.variables(eq, "f_eqcons", n)
    if call.q[unsafe_offset=S_FUN3] != 0:
        iq = call.program(S_FUN3, "f_ieqcons")
        call.variables(iq, "f_ieqcons", n)
    if call.given(1):
        rule_bounds(call, 1, n, p)
    p.slots_of(plan, eq, iq)
    # lane w922: a start on the device is read there, and the answer's point stays there
    var there = call.lent(0)
    var start = List[Float32](length=n, fill=Float32(0)) if there else call.array(0)
    var r = ruled_run[DEVICE](p, start, call.a[unsafe_offset=0] if there else 0, 1, plan, eq, iq, LentParts())
    var kept = RowAnswers(there)
    var s = ruled_told(r, n, 1, kept)  # (of a kept call the row's own words alone: its vectors came home too, unread)
    _slsqp_mint(call, n, s, kept)


def _slsqp_mint(call: SearchCall, n: Int, s: RuledAnswer, mut kept: RowAnswers) raises:
    """fmin_slsqp's answers of a solve with constraint programs: the point where `kept` holds it, else from its row."""
    var fields = List[ResultArray]()
    if kept.there:
        kept.row(fields, "out", 0, n, rules_row(n), 1, List[Int](length=1, fill=n))
    else:
        fields.append(opt_put("out", s.x(0), 0, List[Int](length=1, fill=n)))
    if call.q[unsafe_offset=S_FULL] != 0:
        _slsqp_words(fields, s)
    kept.give(fields)
    f5_mint(fields^, call.result)


def _calls(handle: Int) raises -> Bool:
    """Whether a constraint is given whose program calls the library."""
    return handle != 0 and asked_objective_of(handle).on


def _fmin_slsqp_asked[DEVICE: Bool](call: SearchCall, mut p: RuledProblem, n: Int, mut asked: AskedObjective) raises:
    """fmin_slsqp with constraint programs where one of its programs calls the library (lane w1254)."""
    var taken = AskedObjective()
    swap(taken, asked)
    var plan = List[Float32]()
    if taken.on:
        _ = taken.begin(n, call.args(), LentParts(), True, call.where)
        if taken.outputs != 1:
            raise call.refuse("the program of func answers " + String(taken.outputs) + " values; it must answer one")
    else:
        plan = call.objective(S_FUN, "func", n)
    var rules = RulePrograms()
    if call.q[unsafe_offset=S_FUN2] != 0:
        rules.eq = rule_program(call.q[unsafe_offset=S_FUN2], n, call.where, "f_eqcons", "f_eqcons must be a "
                                + "mojolearn.optimize.UserObjective", call.args(), rules.eq_asked)
    if call.q[unsafe_offset=S_FUN3] != 0:
        rules.iq = rule_program(call.q[unsafe_offset=S_FUN3], n, call.where, "f_ieqcons", "f_ieqcons must be a "
                                + "mojolearn.optimize.UserObjective", call.args(), rules.iq_asked)
    if call.given(1):
        rule_bounds(call, 1, n, p)
    var there = call.lent(0)  # lane w1318: read there, and the answer's point stays there, as without such a program
    var start = List[Float32](length=n, fill=Float32(0)) if there else call.array(0)
    var solve = ruled_asked_run[DEVICE](p, start, call.a[unsafe_offset=0] if there else 0, 1, plan, LentParts(), taken^, rules,
                                        call.where)
    var kept = RowAnswers(there)
    var s = ruled_told(solve.run, n, 1, kept)
    _slsqp_mint(call, n, s, kept)


def _slsqp_words(mut fields: List[ResultArray], s: RuledAnswer):
    """fmin_slsqp's fields beside the point, with full_output."""
    var texts = List[String]()
    texts.append(opt_min_message(s.code(0), False, True))
    fields.append(opt_put_one("fx", s.fun(0)))
    fields.append(opt_put_int("its", s.nit(0)))
    fields.append(opt_put_int("imode", opt_min_status(s.code(0), False, True)))
    fields.append(f5_text_field("smode", texts, 0))


def rule_bounds(call: SearchCall, k: Int, n: Int, mut p: RuledProblem) raises:
    """Array k, (n, 2) pairs, as the problem's bounds; a NaN is scipy's None."""
    var shape = call.shape(k)
    if len(shape) != 2 or shape[1] != 2 or shape[0] != n:
        raise Error("ValueError: The number of bounds is not compatible with the length of `x0`.")
    var src = call.array(k)
    for j in range(n):  # admission: the variables' bounds
        if src[2 * j + 1] < src[2 * j]:
            raise Error("ValueError: An upper bound is less than the corresponding lower bound.")
        p.bounds[j] = src[2 * j]
        p.bounds[n + j] = src[2 * j + 1]


# ---------------------------------------------------------------- functions of one variable


def _scalar_mint(call: SearchCall, mut solve: InnerCall, names: List[String], renamed: List[String]) raises:
    """The older function's fields; where the solve ran is minimize_scalar's own notice (`solve.done` takes it)."""
    var fields = List[ResultArray]()
    for k in range(len(names)):  # small-loop(the older function's answers)
        if k == 0 or call.q[unsafe_offset=S_FULL] != 0:
            fields.append(solve.field(names[k], renamed[k]))
    var notes = SearchNotes()
    solve.done(notes)
    opt_ran_on_cpu(fields, _ONE_NUMBER)
    notes.mint(fields^, call.result)


def fminbound_run[DEVICE: Bool](call: SearchCall) raises:
    """Floats 0 x1, 1 x2, 2 xtol; int 85 maxfun."""
    call.needs("func")
    var solve = InnerCall()
    var ends: List[Float32] = [Float32(call.f[unsafe_offset=0]), Float32(call.f[unsafe_offset=1])]
    solve.lend(1, ends, List[Int](length=1, fill=2))
    solve.option("xatol", call.f[unsafe_offset=2])
    solve.option("maxiter", Float64(call.q[unsafe_offset=_I_MAXFUN]))
    solve.minimize_scalar(call, call.q[unsafe_offset=S_FUN], _BOUNDED)
    _ = len(ends)
    var names: List[String] = ["x", "fun", "status", "nfev"]
    var renamed: List[String] = ["xopt", "fval", "ierr", "numfunc"]
    _scalar_mint(call, solve, names, renamed)


def brent_run[DEVICE: Bool](call: SearchCall, golden: Bool) raises:
    """Array 0 brack; int 84 maxiter; float 0 tol."""
    call.needs("func")
    var solve = InnerCall()
    if call.given(0):
        solve.array(0, call, 0)
    solve.option("xtol", call.f[unsafe_offset=0])
    solve.option("maxiter", Float64(call.q[unsafe_offset=_I_MAXITER]))
    solve.minimize_scalar(call, call.q[unsafe_offset=S_FUN], _GOLDEN if golden else _BRENT)
    if golden:
        var names: List[String] = ["x", "fun", "nfev"]
        var renamed: List[String] = ["xmin", "fval", "funcalls"]
        _scalar_mint(call, solve, names, renamed)
    else:
        var names: List[String] = ["x", "fun", "nit", "nfev"]
        var renamed: List[String] = ["xmin", "fval", "iter", "funcalls"]
        _scalar_mint(call, solve, names, renamed)


def bracket_run[DEVICE: Bool](call: SearchCall) raises:
    """Floats 0 xa, 1 xb, 2 grow_limit; int 84 maxiter. The chain of points is the host's on every column, as
    minimize_scalar's is: each evaluation of one number chooses the next. A program that holds an array of data is
    evaluated on the library's column (optimize/one_device.mojo)."""
    var plan = _plan_of(call.q[unsafe_offset=S_FUN], "func", call.where, call.args())
    if call.q[unsafe_offset=_I_MAXITER] < 0:
        raise call.refuse("maxiter must be nonnegative, got " + String(call.q[unsafe_offset=_I_MAXITER]))
    if not (call.f[unsafe_offset=2] > 0.0):
        raise call.refuse("grow_limit must be positive, got " + String(call.f[unsafe_offset=2]))
    var slots = 2 * plan_slots(plan)
    var scr = List[Float32](length=slots + 1, fill=Float32(0))
    var r = List[Float32](length=SR_LEN, fill=Float32(0))
    var fun = OptProgramFn(_words(plan), _words(scr), _words(scr).unsafe_offset(slots))
    var flag = 0
    var failed = List[Float32](length=1, fill=Float32(0))
    if asked_stands(plan):  # lane w1253: a program that calls the library, replayed; one word of the plan read a call
        var asked = AskedOne(call.q[unsafe_offset=S_FUN], "func", call.args(), call.where)
        flag = opt_bracket(asked, Float32(call.f[unsafe_offset=0]), Float32(call.f[unsafe_offset=1]), _words(r).unsafe_origin_cast[MutAnyOrigin](),
                           Float32(call.f[unsafe_offset=2]), call.q[unsafe_offset=_I_MAXITER])
        asked.finish()
    elif DEVICE and one_holds_data(plan):
        # lane w996: a program that holds data is evaluated on the library's column (optimize/one_device.mojo), the
        # same body over it; was every evaluation in one host thread, with a notice
        var dev = OneFn[DEVICE](plan, plan, plan, False, False, False, False, _words(failed))
        flag = opt_bracket(dev, Float32(call.f[unsafe_offset=0]), Float32(call.f[unsafe_offset=1]), _words(r).unsafe_origin_cast[MutAnyOrigin](),
                           Float32(call.f[unsafe_offset=2]), call.q[unsafe_offset=_I_MAXITER])
    else:
        flag = opt_bracket(fun, Float32(call.f[unsafe_offset=0]), Float32(call.f[unsafe_offset=1]), _words(r).unsafe_origin_cast[MutAnyOrigin](),
                           Float32(call.f[unsafe_offset=2]), call.q[unsafe_offset=_I_MAXITER])
    one_check(failed, call.where)
    _ = len(plan)
    _ = len(scr)
    if flag == SF_BRACKET_LIMIT:
        raise Error("RuntimeError: No valid bracket was found before the iteration limit was reached. Consider trying "
                    + "different initial points or increasing `maxiter`.")
    if flag == SF_BRACKET:
        raise Error("RuntimeError: The algorithm terminated without finding a valid bracket. Consider trying different "
                    + "initial points.")
    var fields = List[ResultArray]()
    fields.append(opt_put_one("xa", r[SR_XA]))
    fields.append(opt_put_one("xb", r[SR_XB]))
    fields.append(opt_put_one("xc", r[SR_XC]))
    fields.append(opt_put_one("fa", r[SR_FA]))
    fields.append(opt_put_one("fb", r[SR_FB]))
    fields.append(opt_put_one("fc", r[SR_FC]))
    fields.append(opt_put_int("funcalls", Int(r[SR_NFEV])))
    var notes = SearchNotes()
    opt_ran_on_cpu(fields, _ONE_NUMBER)
    notes.mint(fields^, call.result)


# ---------------------------------------------------------------- leastsq


def leastsq_run[DEVICE: Bool](call: SearchCall) raises:
    """Array 1 diag; int 85 maxfev (0: 200 (n + 1)); floats 0 ftol, 1 xtol, 2 gtol, 3 factor."""
    var batched = False
    var count = 0
    var n = call.starts(0, batched, count)
    if batched:
        raise call.refuse("x0 must have 1 dimension, got 2")
    var asked = AskedObjective()
    var bound = LentParts()  # (args on the device: least_squares reads them there; the plan is asked for its counts alone)
    var plan = asked_program(call, S_FUN, "func", asked, bound)  # (lane w1255: least_squares replays one that calls the library)
    call.variables(plan, "func", n)
    var m = plan_values(plan)
    if m < n:
        raise Error("TypeError: Improper input: func input vector length N=" + String(n) + " must not exceed func output "
                    + "vector length M=" + String(m))
    if not (call.f[unsafe_offset=3] > 0.0):
        raise call.refuse("factor must be positive, got " + String(call.f[unsafe_offset=3]))
    var limit = call.q[unsafe_offset=_I_MAXFUN]
    if limit < 0:
        raise call.refuse("maxfev must be nonnegative, got " + String(limit))
    if limit == 0:
        limit = 200 * (n + 1)
    var solve = InnerCall()
    solve.array(0, call, 0)
    solve.f[LSQ_F_FACTOR] = call.f[unsafe_offset=3]
    if call.q[unsafe_offset=S_FULL] != 0:
        # lane w1328: cov_x is (J^T J)^-1 of the solve's last model, made where that model lies (curve_fit's pcov is
        # made the same way). Before, the Jacobian came home and was factored a second time
        solve.f[LSQ_F_COV] = 1.0
    solve.least_squares_lm(call, call.q[unsafe_offset=S_FUN], leastsq_diag(call, n), call.f[unsafe_offset=0], call.f[unsafe_offset=1], call.f[unsafe_offset=2], limit)
    var code = leastsq_code(solve.whole("status"))
    var text = leastsq_message(code, call.f[unsafe_offset=1], call.f[unsafe_offset=0], call.f[unsafe_offset=2], limit)
    var notes = SearchNotes()
    var fields = List[ResultArray]()
    fields.append(solve.field("x", "x"))
    if call.q[unsafe_offset=S_FULL] != 0:
        if solve.has("cov_x"):  # (a Jacobian of full rank: scipy answers None for another)
            fields.append(solve.field("cov_x", "cov_x"))
        fields.append(solve.field("nfev", "nfev"))
        fields.append(solve.field("fun", "fvec"))
        var texts = List[String]()
        texts.append(text)
        fields.append(f5_text_field("mesg", texts, 0))
    elif code == 5:
        notes.add(text.copy(), MEMBER_NOTICE_CATEGORY_RUNTIME)
    fields.append(opt_put_int("ier", code))
    solve.done(notes)
    notes.mint(fields^, call.result)
