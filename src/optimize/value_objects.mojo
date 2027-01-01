# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize's VALUE OBJECTS read back from their states (lane w813, 2026-12-24): NonlinearConstraint
(_constraints.py) and the Jacobian approximations BroydenFirst, BroydenSecond, Anderson, DiagBroyden, LinearMixing,
ExcitingMixing, KrylovJacobian and InverseJacobian (_nonlin.py). Each is a specification made by name
(core/schema/optimize_objective.json) and given to minimize, shgo, differential_evolution, root or newton_krylov, which read
its words here once per call. Python-free, no state.

THE WORDS (a specification of the BAYES family's kind 5, as UserObjective's; word 1 is 0: no program stands where a
UserObjective's does):
  NonlinearConstraint   [5, 0, 1, fun's word count, lb's count, ub's count, keep_feasible's, jac: 0 'exact', 1 '2-point', 2
                        '3-point', 3 'cs' (optimize/difference_body.mojo), hess: 0 None, scipy's BFGS(), 1 to 3 as jac, 4
                        'exact', 5 'BFGS', 6 'SR1', 7 a strategy, the strategy's count (optimize/quasi_strategy.mojo),
                        finite_diff_rel_step's count], then fun's words (a UserObjective's: [5, the plan's float32 count,
                        the plan two words a float64, ...]), lb's numbers, ub's, the strategy, keep_feasible's (not 0: true)
                        and finite_diff_rel_step's
  the Jacobians         [5, 0, 2, alpha given, alpha, reduction_method, max_rank given, max_rank, w0, M, alphamax, rdiff
                        given, rdiff, method, inner_maxiter, outer_k, the count of the nested object's words], then those (a
                        KrylovJacobian's word 3: inner_maxiter given)

THE CONSTRAINT lb <= fun(x) <= ub as minimize's own two programs (`rule_programs`): the values with lb = ub as fun - lb = 0,
the others as fun - lb >= 0 and ub - fun >= 0 for each side that is finite. Each is fun's own plan with two instructions
behind it (usermodel/words.mojo: a product with a matrix of 1, -1 and 0 that picks the values, then the limits), so every
method's body, its derivatives included, runs as it does for a program of the caller's."""
from std.memory import bitcast
from checks.numerics import _nd_inf
from bayes.bayes_schema import BAYES_USER_HEAD
from core.member_state_entry import member_state_find
from optimize.difference_body import (
    DF_EQ_HESS, DF_EQ_JAC, DF_IQ_HESS, DF_IQ_JAC, DF_LEN, DIFF_CENTRAL, DIFF_EXACT, DIFF_FORWARD,
    DIFF_KEPT, difference_scheme,
)
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR  # lane w1254: a constraint whose program calls the library
from optimize.asked_rules import RT_LEN, RT_ROWS
from optimize.asked_run import AskedObjective, asked_objective_of
from optimize.fn_shared import opt_objective_plan, opt_with_args
from optimize.quasi_strategy import QY_DENOMINATOR, QY_HEAD, QY_KIND, kept_words, strategy_whole
from optimize.search_request import S_FUN2, SearchCall
from usermodel.arith import int_word
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_NCONST, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS, UI_WORDS, UO_ADD,
    UO_MATMUL,
)

comptime _CONSTRAINT = "NonlinearConstraint"
comptime _C_FUN = 3
comptime _C_LOWER = 4
comptime _C_UPPER = 5
comptime _C_KEEP = 6
comptime _C_JAC = 7
comptime _C_HESS = 8
comptime _C_STRATEGY = 9
comptime _C_STEPS = 10
comptime _C_HEAD = 11
comptime _H_BFGS = 0     # None, scipy's default
comptime _H_EXACT = 4
comptime _H_BFGS_NAMED = 5
comptime _H_SR1 = 6
comptime _H_STRATEGY = 7
comptime _J_ALPHA = 3
comptime _J_REDUCTION = 5
comptime _J_MAX_RANK = 6
comptime _J_W0 = 8
comptime _J_MEMORY = 9
comptime _J_ALPHAMAX = 10
comptime _J_METHOD = 13
comptime _J_INNER_GIVEN = 3  # (a KrylovJacobian has no alpha: the word says whether inner_maxiter was given)
comptime _J_INNER_MAXITER = 14
comptime _J_OUTER = 15
comptime _J_NESTED = 16
comptime _J_HEAD = 17

#: a nested object's name is not among its words: the code of each Jacobian (its word 2) is
comptime VO_BROYDEN_FIRST = 2
comptime VO_BROYDEN_SECOND = 3
comptime VO_ANDERSON = 4
comptime VO_DIAG_BROYDEN = 5
comptime VO_LINEAR_MIXING = 6
comptime VO_EXCITING_MIXING = 7
comptime VO_KRYLOV = 8
comptime VO_INVERSE = 9


def inner_steps(method: Int) -> Int:
    """The steps of one inner solve by the method RK_* (optimize/roots_body.mojo) where inner_maxiter is not given: 30 for
    lgmres (RK_LGMRES, 0), its cycle, since scipy's KrylovJacobian runs it with maxiter=1 and lgmres' own inner_m=30; 20 for
    the others, scipy's inner_maxiter (gmres: its cycle too, restart=inner_maxiter with maxiter=1)."""
    return 30 if method == 0 else 20


def jacobian_name(code: Int) -> String:
    var names: List[String] = [
        "BroydenFirst", "BroydenSecond", "Anderson", "DiagBroyden", "LinearMixing", "ExcitingMixing", "KrylovJacobian",
        "InverseJacobian",
    ]
    return names[code - VO_BROYDEN_FIRST].copy()


def _packed(w: List[Float64], at: Int, count: Int) -> List[Float32]:
    """`count` float32 words packed two a float64 from word `at` on."""
    var l = List[Float32](capacity=count)
    for k in range(count):  # admission: a plan's words, once per call
        var both = bitcast[DType.uint64](w[at + k // 2])
        l.append(bitcast[DType.float32](UInt32((both >> UInt64(32 * (k % 2))) & UInt64(0xFFFFFFFF))))
    return l^


# ---------------------------------------------------------------- the constraint


struct ConstraintObject(Movable):
    """A NonlinearConstraint: its program's plan, lb then ub for each of the program's values, and keep_feasible of each
    (1 or 0; no word: none is kept). `jac` and `hess`: the schemes of its derivatives (DIFF_*; DIFF_KEPT: by `strategy`,
    quasi_strategy.mojo QY_*); `hess_named`: another hess than scipy's default was given; `steps`: finite_diff_rel_step, one
    number or one a variable (none: the default steps)."""

    var plan: List[Float32]
    var limits: List[Float32]
    var keep: List[Float32]
    var jac: Int
    var hess: Int
    var hess_named: Bool
    var strategy: List[Float64]
    var steps: List[Float32]
    var asked: AskedObjective  # lane w1254: `on`: fun's program calls the library, and `plan` is empty

    def __init__(out self, var plan: List[Float32], var limits: List[Float32], var keep: List[Float32]):
        self.asked = AskedObjective()
        self.plan = plan^
        self.limits = limits^
        self.keep = keep^
        self.jac = DIFF_EXACT
        self.hess = DIFF_EXACT
        self.hess_named = False
        self.strategy = List[Float64]()
        self.steps = List[Float32]()

    def ignored(self) -> String:
        return constraint_ignored(len(self.steps) > 0, len(self.keep) > 0, self.hess_named)


def constraint_ignored(steps: Bool, keep: Bool, hess: Bool) -> String:
    """scipy's words (_constraints.py `new_constraint_to_old`), of a method that reads neither of finite_diff_rel_step,
    keep_feasible and hess of a constraint: those given ("": none is)."""
    var names = String("")
    if steps:
        names += "`finite_diff_rel_step`"
    if keep:
        names += String(" and " if steps and not hess else (", " if steps else "")) + "`keep_feasible`"
    if hess:
        names += String(" and " if steps or keep else "") + "`hess`"
    if names.byte_length() == 0:
        return names^
    if (1 if steps else 0) + (1 if keep else 0) + (1 if hess else 0) > 1:
        return "Constraint options " + names + " are ignored by this method."
    return "Constraint option " + names + " is ignored by this method."


def is_constraint(handle: Int) raises -> Bool:
    """Whether a state is a NonlinearConstraint."""
    if handle == 0:
        return False
    var entry = member_state_find(handle)
    return entry[].record.name == _CONSTRAINT


def _fun_asked(handle: Int) -> AskedObjective:
    """The program of a NonlinearConstraint whose fun packed no plan, where it calls the library: read from the UserObjective
    the constraint was made with (`on` False: another reason, or that state is freed)."""
    try:
        var entry = member_state_find(handle)
        ref record = entry[].record
        for k in range(len(record.keys)):  # small-loop(the specification's named values: a handful)
            if record.keys[k] == "fun" and record.values[k].kind == SCHEMA_VALUE_ESTIMATOR:
                return asked_objective_of(Int(record.values[k].integer))
    except:
        pass
    return AskedObjective()


def constraint_object(handle: Int, where: String, asks: Bool = False) raises -> ConstraintObject:
    """The NonlinearConstraint of a state (`is_constraint`). `asks` (lane w1254): the caller's method takes a program that
    calls the library, which `asked` then is."""
    var entry = member_state_find(handle)
    var w = entry[].record.words.copy()
    if len(w) < _C_HEAD + BAYES_USER_HEAD:
        raise Error("TypeError: " + where + ": the NonlinearConstraint holds no program")
    var fun = Int(w[_C_FUN])
    var count = Int(w[_C_HEAD + 1]) if fun >= BAYES_USER_HEAD and w[_C_HEAD] == w[0] else 0
    var asked = AskedObjective()
    var plan = List[Float32]()
    var values = 0
    if count < 1 or fun < BAYES_USER_HEAD + (count + 1) // 2:
        if asks:
            asked = _fun_asked(handle)
        if not asked.on:
            raise Error("TypeError: " + where + ": a NonlinearConstraint's fun must be a mojolearn.optimize.UserObjective over a "
                        + "saved mojolearn.ops program (a file of one)")
        values = asked.outputs
    else:
        plan = _packed(w, _C_HEAD + BAYES_USER_HEAD, count)
        values = um_plan_header(plan, UH_OUTN)
    var limits = List[Float32](capacity=2 * values)
    var at = _C_HEAD + fun
    for side in range(2):  # small-loop(the two sides)
        var given = Int(w[_C_LOWER + side])
        if given > 1 and given != values:
            raise Error("ValueError: " + where + ": a constraint's lb and ub hold one number, or one for each of the "
                        + String(values) + " values its program answers")
        for i in range(values):  # admission: the constraint's values
            if given == 0:
                limits.append(-_nd_inf() if side == 0 else _nd_inf())
            else:
                limits.append(Float32(w[at + (i if given == values else 0)]))
        at += given
    for i in range(values):  # admission: the two sides in order
        if not (limits[i] <= limits[values + i]):
            raise Error("ValueError: " + where + ": a constraint's lb must be at most its ub")
    var strategy = List[Float64]()
    var steps = List[Float32]()
    for k in range(Int(w[_C_STRATEGY])):  # admission: the strategy's numbers
        strategy.append(w[at + k])
    at += len(strategy)
    for k in range(Int(w[_C_STEPS])):  # admission: finite_diff_rel_step's
        steps.append(Float32(w[at + Int(w[_C_KEEP]) + k]))
    var given = Int(w[_C_KEEP])
    if given > 1 and given != values:
        raise Error("ValueError: `keep_feasible` has a wrong shape.")
    var keep = List[Float32]()
    var any = False
    for i in range(values if given > 0 else 0):  # admission: the constraint's values
        var on = w[at + (i if given == values else 0)] != 0.0
        any = any or on
        keep.append(Float32(1.0) if on else Float32(0.0))
    if not any:
        keep.clear()
    var hess = Int(w[_C_HESS])
    if w[_C_JAC] != 0.0 and hess > _H_BFGS and hess < _H_EXACT:
        raise Error("ValueError: Whenever the Jacobian is estimated via finite-differences, we require the Hessian to be "
                    + "estimated using one of the quasi-Newton strategies.")
    var made = ConstraintObject(plan^, limits^, keep^)
    if asked.on and difference_scheme(Int(w[_C_JAC])) == DIFF_EXACT and values > 1:  # (of one value: the program's gradient)
        raise Error("ValueError: " + where + ": a NonlinearConstraint's jac='exact' or 'cs' is not available for a program that "
                    + "calls a function of the library and answers more than one value: give jac='2-point' or '3-point'")
    swap(made.asked, asked)
    made.jac = difference_scheme(Int(w[_C_JAC]))
    swap(made.steps, steps)
    if hess == _H_STRATEGY:
        if not strategy_whole(strategy):
            raise Error("ValueError: " + where + ": a NonlinearConstraint's hess, given as numbers, must be the strategy of a "
                        + "mojolearn.optimize.BFGS or SR1")
        made.hess = DIFF_KEPT
        swap(made.strategy, strategy)
        made.hess_named = made.strategy[QY_KIND] != 1.0  # (scipy names no BFGS, whatever its settings)
    elif hess == _H_BFGS or hess == _H_BFGS_NAMED or hess == _H_SR1:
        made.hess = DIFF_KEPT
        made.hess_named = hess == _H_SR1
        made.strategy = List[Float64](length=QY_HEAD, fill=0.0)  # (scipy's defaults: init_scale 'auto')
        made.strategy[QY_KIND] = 2.0 if hess == _H_SR1 else 1.0
        made.strategy[QY_DENOMINATOR] = 1e-8
    else:
        made.hess = difference_scheme(hess)  # (3 'cs' and 4 'exact': DIFF_EXACT)
        made.hess_named = True
    return made^


def search_constraint(call: SearchCall, name: String) raises -> ConstraintObject:
    """The constraint of shgo and differential_evolution: int S_FUN2 a NonlinearConstraint, or a program whose lb and ub are
    arrays 5 and 6 (`limits` is then empty: `_two_sides` reads them)."""
    if not is_constraint(call.q[unsafe_offset=S_FUN2]):
        var asked = asked_objective_of(call.q[unsafe_offset=S_FUN2])  # lane w1264: `on`: it calls the library, and has no plan
        if asked.on:
            var made = ConstraintObject(List[Float32](), List[Float32](), List[Float32]())
            swap(made.asked, asked)
            return made^
        return ConstraintObject(call.program(S_FUN2, name, False), List[Float32](), List[Float32]())
    if call.given(5) or call.given(6):
        raise call.refuse("a NonlinearConstraint holds its lb and ub: they are not given beside it")
    return constraint_object(call.q[unsafe_offset=S_FUN2], call.where, True)


def _picked(plan: List[Float32], picks: List[Int], signs: List[Float32], added: List[Float32]) -> List[Float32]:
    """The program of values signs[r] c[picks[r]] + added[r], c the values of `plan`; an empty list of no rows."""
    var rows = len(picks)
    if rows == 0:
        return List[Float32]()
    var values = um_plan_header(plan, UH_OUTN)
    var inst = um_plan_header(plan, UH_INST)
    var consts = um_plan_header(plan, UH_CONST)
    var slots = um_plan_header(plan, UH_SLOTS)
    var held = um_plan_header(plan, UH_NCONST)
    var made = List[Float32](capacity=len(plan) + 2 * UI_WORDS + rows * (values + 1))
    for e in range(consts):  # lowering: the header, the inputs' table and the instructions
        made.append(plan[e])
    # value(r) = sum over k of S(r, k) c(k), then + added(r)
    var product: List[Int] = [UO_MATMUL, slots, -(held + 1), um_plan_header(plan, UH_OUT), rows, 1, values, values, 1, 1, 0]
    var sum_: List[Int] = [UO_ADD, slots + rows, slots, -(held + rows * values + 1), 1, rows, 1, 0, 1, 0, 1]
    for e in range(UI_WORDS - 1):  # small-loop(an instruction's words)
        made.append(int_word(product[e]))
    made.append(Float32(0))
    for e in range(UI_WORDS - 1):  # small-loop(an instruction's words)
        made.append(int_word(sum_[e]))
    made.append(Float32(0))
    for e in range(consts, consts + held):  # admission: the program's own constants
        made.append(plan[e])
    for r in range(rows):  # admission: the matrix that picks
        for k in range(values):  # admission: one row
            made.append(signs[r] if k == picks[r] else Float32(0))
    for r in range(rows):  # admission: the limits
        made.append(added[r])
    made[UH_NINST] = int_word(um_plan_header(plan, UH_NINST) + 2)
    made[UH_SLOTS] = int_word(slots + 2 * rows)
    made[UH_CONST] = int_word(consts + 2 * UI_WORDS)
    made[UH_NCONST] = int_word(held + rows * (values + 1))
    made[UH_OUT] = int_word(slots + rows)
    made[UH_OUTN] = int_word(rows)
    made[UH_OUT_ROWS] = int_word(1)
    made[UH_OUT_COLS] = int_word(rows)
    return made^


def _row_table(values: Int, picks: List[Int], signs: List[Float32], added: List[Float32]) -> List[Float32]:
    """`_picked` of a program that calls the library (lane w1254): the rows as numbers (optimize/asked_rules.mojo THE ROW
    TABLE), which the solver's kernel reads its answers by; an empty list of no rows."""
    var table = List[Float32](capacity=RT_ROWS + RT_LEN * len(picks))
    if len(picks) == 0:
        return table^
    table.append(Float32(values))
    for r in range(len(picks)):  # admission: the rows
        table.append(Float32(picks[r]))
        table.append(signs[r])
        table.append(added[r])
    return table^


def rule_rows(words: List[Float32], asked: Bool) -> Int:
    """The rows of one of minimize's two programs: its plan's values, or its table's rows (`asked`)."""
    if len(words) == 0:
        return 0
    return (len(words) - RT_ROWS) // RT_LEN if asked else um_plan_header(words, UH_OUTN)


def _asked_plain(asked: AskedObjective) -> List[Float32]:
    """The table of a UserObjective given as a constraint: every value a row, as it is."""
    var picks = List[Int](capacity=asked.outputs)
    var signs = List[Float32](length=asked.outputs, fill=Float32(1))
    var added = List[Float32](length=asked.outputs, fill=Float32(0))
    for i in range(asked.outputs):  # admission: the program's values
        picks.append(i)
    return _row_table(asked.outputs, picks, signs, added)


def asked_again(asked: AskedObjective) -> AskedObjective:
    """The same program once more, for another solve or for the other of the two constraints: a session, a tape and a state
    of its own."""
    var twin = AskedObjective()
    twin.on = asked.on
    twin.path = asked.path.copy()
    twin.inputs = asked.inputs.copy()
    twin.outputs = asked.outputs
    twin.args = asked.args.copy()
    twin.bound = asked.bound.copy()
    twin.product = asked.product.copy()
    twin.own = asked.own
    twin.matrix = asked.matrix
    return twin^


struct RulePrograms(Movable):
    """minimize's two programs: every value of `eq` is 0, every value of `iq` at least 0 (empty: none). `keep`: 1 for a value
    of `iq` that a NonlinearConstraint keeps feasible, else 0 (empty: none is kept). `eq_asked`, `iq_asked` (lane w1254):
    `on`, that program calls the library, and `eq` or `iq` is its row table and not a plan."""

    var eq_asked: AskedObjective
    var iq_asked: AskedObjective
    var hess_named: Bool  # a NonlinearConstraint asked for another hess than a kept one of a program that calls the library
    var eq: List[Float32]
    var iq: List[Float32]
    var keep: List[Float32]
    var schemes: List[Float32]  # the programs' derivatives (difference_body.mojo DF_*; DF_HESS stays the objective's)
    var steps: List[Float32]  # finite_diff_rel_step, a word a variable (empty: the default steps)
    var learning: List[Float32]  # the settings of the kept Hessian (words.mojo KF_*), where a scheme is DIFF_KEPT
    var notice: String

    def __init__(out self):
        self.eq_asked = AskedObjective()
        self.iq_asked = AskedObjective()
        self.hess_named = False
        self.eq = List[Float32]()
        self.iq = List[Float32]()
        self.keep = List[Float32]()
        self.schemes = List[Float32](length=DF_LEN, fill=Float32(DIFF_EXACT))
        self.steps = List[Float32]()
        self.learning = List[Float32]()
        self.notice = String("")

    def asks(self) -> Bool:
        """Whether either program calls the library."""
        return self.eq_asked.on or self.iq_asked.on

    def differ(mut self):
        """The Jacobian of a program that calls the library and answers several values, where the exact one was meant: the
        central difference of its values (one value's is its own gradient). For the methods that read a Jacobian."""
        if self.eq_asked.on and self.eq_asked.outputs > 1 and self.schemes[DF_EQ_JAC] == Float32(DIFF_EXACT):
            self.schemes[DF_EQ_JAC] = Float32(DIFF_CENTRAL)
        if self.iq_asked.on and self.iq_asked.outputs > 1 and self.schemes[DF_IQ_JAC] == Float32(DIFF_EXACT):
            self.schemes[DF_IQ_JAC] = Float32(DIFF_CENTRAL)

    def ignored(self) -> String:
        """`constraint_ignored` of the NonlinearConstraint these came from."""
        return self.notice.copy()


def rule_program(handle: Int, n: Int, where: String, name: String, wrong: String, args: List[Float32],
                 mut asked: AskedObjective) raises -> List[Float32]:
    """A UserObjective given as the constraint `name`, of n variables and then `args`: its plan; or, where its program calls
    the library, its row table, the program itself into `asked` (one length word read of one its construction lowered)."""
    asked = asked_objective_of(handle)
    if asked.on:
        asked.args = args.copy()
        _asked_variables(asked, n, where, name)
        return _asked_plain(asked)
    var plan = opt_with_args(opt_objective_plan(handle, where, wrong), args, where)
    _of_variables(plan, n, where, name)
    return plan^


def rule_programs(eq: Int, iq: Int, n: Int, where: String, args: List[Float32]) raises -> RulePrograms:
    """The programs of minimize's eq_constraint (a UserObjective) and ineq_constraint (one, or a NonlinearConstraint), each a
    state's handle or 0, of n variables. `args`: the numbers a UserObjective given as ineq_constraint takes after them
    (fmin_cobyla's consargs; empty: none)."""
    var rules = RulePrograms()
    if eq != 0:
        rules.eq = rule_program(eq, n, where, "eq_constraint", "eq_constraint must be a mojolearn.optimize.UserObjective",
                                List[Float32](), rules.eq_asked)
    if iq == 0:
        return rules^
    if not is_constraint(iq):
        rules.iq = rule_program(iq, n, where, "ineq_constraint", "ineq_constraint must be a mojolearn.optimize.UserObjective or a "
                                + "mojolearn.optimize.NonlinearConstraint", args, rules.iq_asked)
        return rules^
    var c = constraint_object(iq, where, True)
    if c.asked.on:
        _asked_variables(c.asked, n, where, "the NonlinearConstraint")
        rules.hess_named = c.hess != DIFF_KEPT
    else:
        _of_variables(c.plan, n, where, "the NonlinearConstraint")
    _limit_rows(rules, c.plan, c.asked, c.limits, c.keep, c.jac, c.hess, where)
    rules.notice = c.ignored()
    if c.hess == DIFF_KEPT:
        rules.learning = kept_words(c.strategy, n, where, "the NonlinearConstraint's ")
    if len(c.steps) > 0:
        if len(c.steps) != 1 and len(c.steps) != n:
            raise Error("ValueError: " + where + ": a constraint's finite_diff_rel_step holds one number, or one for each of the "
                        + String(n) + " variables")
        for j in range(n):  # admission: the variables' steps
            rules.steps.append(c.steps[j if len(c.steps) == n else 0])
            if (c.hess == DIFF_FORWARD or c.hess == DIFF_CENTRAL) and rules.steps[j] != rules.steps[0]:
                raise Error("ValueError: " + where + ": a constraint's Hessian by finite differences steps along directions: its "
                            + "finite_diff_rel_step is one number")
    return rules^


def _limit_rows(mut rules: RulePrograms, plan: List[Float32], asked: AskedObjective, limits: List[Float32], keep: List[Float32],
                jac: Int, hess: Int, where: String) raises:
    """THE CONSTRAINT of the module note into `rules`: the program `plan`, or `asked` where it calls the library, between `limits`."""
    var calls = asked.on
    var values = len(limits) // 2
    var same = List[Int]()
    var same_signs = List[Float32]()
    var same_added = List[Float32]()
    var picks = List[Int]()
    var signs = List[Float32]()
    var added = List[Float32]()
    for i in range(values):  # admission: the constraint's values
        var low = limits[i]
        var high = limits[values + i]
        if low == high:
            same.append(i)
            same_signs.append(Float32(1))
            same_added.append(-low)
            continue
        if low > -_nd_inf():
            picks.append(i)
            signs.append(Float32(1))
            added.append(-low)
            if len(keep) > 0:
                rules.keep.append(keep[i])
        if high < _nd_inf():
            picks.append(i)
            signs.append(Float32(-1))
            added.append(high)
            if len(keep) > 0:
                rules.keep.append(keep[i])
    if len(same) > 0 and len(rules.eq) > 0:
        raise Error("ValueError: " + where + ": the NonlinearConstraint holds an equality (lb = ub) and eq_constraint is given "
                    + "too: state both in one program")
    if len(same) > 0:
        if calls:
            rules.eq = _row_table(values, same, same_signs, same_added)
            rules.eq_asked = asked_again(asked)
        else:
            rules.eq = _picked(plan, same, same_signs, same_added)
        rules.schemes[DF_EQ_JAC] = Float32(jac)
        rules.schemes[DF_EQ_HESS] = Float32(hess)
    if calls:
        rules.iq = _row_table(values, picks, signs, added)
        if len(picks) > 0:
            rules.iq_asked = asked_again(asked)
    else:
        rules.iq = _picked(plan, picks, signs, added)
    if len(picks) > 0:
        rules.schemes[DF_IQ_JAC] = Float32(jac)
        rules.schemes[DF_IQ_HESS] = Float32(hess)


def limit_programs(plan: List[Float32], asked: AskedObjective, limits: List[Float32], jac: Int) raises -> RulePrograms:
    """The constraint of shgo and differential_evolution (`search_constraint`'s program and its limits) as minimize's two programs, for
    a descent in rounds (lane w1264: optimize/many_asked.mojo `many_descent`); its Jacobian by the scheme `jac`."""
    var rules = RulePrograms()
    _limit_rows(rules, plan, asked, limits, List[Float32](), jac, DIFF_EXACT, "")
    return rules^


def _asked_variables(asked: AskedObjective, n: Int, where: String, name: String) raises:
    """`_of_variables` of a program that calls the library, its args behind the variables; and that it answers something."""
    var d = -len(asked.args)
    for k in range(len(asked.inputs)):  # small-loop(the program's inputs)
        d += asked.inputs[k]
    if d != n or asked.outputs < 1:
        raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the program of " + name + " takes "
                    + String(d) + " and answers " + String(asked.outputs) + " values")


def _of_variables(plan: List[Float32], n: Int, where: String, name: String) raises:
    var d = um_plan_header(plan, UH_D)
    if d != n:
        raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables; the program of " + name + " takes "
                    + String(d))


# ---------------------------------------------------------------- the Jacobian approximations


struct JacobianObject(Copyable, Movable):
    """One of _nonlin.py's Jacobians: `code` (VO_*) and its numbers; `nested` the words of the object it holds
    (KrylovJacobian's inner_M, InverseJacobian's jacobian; empty: none)."""

    var code: Int
    var w: List[Float64]

    def __init__(out self, var w: List[Float64], where: String, name: String) raises:
        if len(w) < _J_HEAD or w[1] != 0.0 or Int(w[2]) < VO_BROYDEN_FIRST or Int(w[2]) > VO_INVERSE:
            raise Error("TypeError: " + where + ": " + name + " must be one of mojolearn.optimize's Jacobian approximations "
                        + "(BroydenFirst, BroydenSecond, Anderson, DiagBroyden, LinearMixing, ExcitingMixing, "
                        + "KrylovJacobian, InverseJacobian)")
        self.code = Int(w[2])
        self.w = w^

    def alpha(self, where: String) raises -> Float64:
        """alpha, 0 for None (SciPy's guess from x0 and F(x0))."""
        if self.w[_J_ALPHA] == 0.0:
            return 0.0
        var v = self.w[_J_ALPHA + 1]
        if not (v == v) or v == 0.0:
            raise Error("ValueError: " + where + ": alpha must not be 0: the first Jacobian is -1 / alpha")
        return v

    def reduction(self) -> Int:
        return Int(self.w[_J_REDUCTION])

    def max_rank(self, where: String) raises -> Int:
        """max_rank, 0 for None (no reduction)."""
        if self.w[_J_MAX_RANK] == 0.0:
            return 0
        var v = Int(self.w[_J_MAX_RANK + 1])
        if v < 2 or v > 16777216:
            raise Error("ValueError: " + where + ": max_rank must be in [2, 16777216], got " + String(v))
        return v

    def w0(self) -> Float64:
        return self.w[_J_W0]

    def alphamax(self) -> Float64:
        return self.w[_J_ALPHAMAX]

    def memory(self) -> Int:
        return Int(self.w[_J_MEMORY])

    def inner_method(self) -> Int:
        return Int(self.w[_J_METHOD])

    def inner_maxiter(self) -> Int:
        """inner_maxiter; None: `inner_steps` of its method."""
        return Int(self.w[_J_INNER_MAXITER]) if self.w[_J_INNER_GIVEN] != 0.0 else inner_steps(self.inner_method())

    def outer(self) -> Int:
        return Int(self.w[_J_OUTER])

    def holds(self) -> Bool:
        return self.w[_J_NESTED] > 0.0

    def nested(self, where: String, name: String) raises -> JacobianObject:
        """The object it holds."""
        var count = Int(self.w[_J_NESTED])
        var inner = List[Float64](capacity=count)
        for k in range(count):  # small-loop(a nested object's words: a few dozen)
            inner.append(self.w[_J_HEAD + k])
        return JacobianObject(inner^, where, name)


def jacobian_object(handle: Int, where: String, name: String) raises -> JacobianObject:
    """The Jacobian approximation of a state."""
    var entry = member_state_find(handle)
    return JacobianObject(entry[].record.words.copy(), where, name)


def preconditioner_chain(var given: JacobianObject, where: String) raises -> List[JacobianObject]:
    """The approximations whose inverses precondition the inner solves: inner_M is InverseJacobian(the first); each one but
    the last is a KrylovJacobian, whose own inner_M is InverseJacobian(the next), to any depth."""
    var chain = List[JacobianObject]()
    var next = given^
    while True:  # small-loop(the objects, each inside the one before)
        var held = _inverse_of(next, where)
        var on = held.code == VO_KRYLOV and held.holds()
        if on:
            next = held.nested(where, "inner_M")
        chain.append(held^)
        if not on:
            return chain^


def _inverse_of(given: JacobianObject, where: String) raises -> JacobianObject:
    """The approximation an InverseJacobian holds."""
    if given.code != VO_INVERSE:
        raise Error("TypeError: " + where + ": inner_M is a " + jacobian_name(given.code) + ", which stands for the Jacobian: "
                    + "give its inverse, InverseJacobian(" + jacobian_name(given.code) + "(...))")
    if not given.holds():
        raise Error("TypeError: " + where + ": InverseJacobian holds no Jacobian")
    var held = given.nested(where, "InverseJacobian's jacobian")
    if held.code == VO_INVERSE:
        raise Error("TypeError: " + where + ": InverseJacobian of an InverseJacobian stands for the Jacobian: inner_M "
                    + "approximates its inverse")
    return held^
