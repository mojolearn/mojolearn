# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.dmd (lanes w1293 and w1310, 2026-12-31) inside a recorded program, each its function's own formula
(autograd/function_rule_state.mojo), with the rows of the family for the rule door. The fits' are in dmd/rules_fits.mojo, the steps in
dmd/rule_parts.mojo; here is what is made of a fit. ' is the conjugate transpose, o the product element by element; complex numbers are
float pairs, a last axis of 2, and every matrix here is taken as one.

  dmd_forecast, dmd_dynamics, mrdmd_reconstruct and the bopdmd_ ones
             Phi (b o w^e): in the modes and the amplitudes as they stand, in w by e w^e dw / w; in the times by w^e log(w) / dt
  dmd_predict          Phi (w o Phi^+ X)
  dmd_frequency, ..    Im and Re of dw / w over dt (an exponent's own parts for bopdmd_)
  pseudo_hankel_matrix, zero_mean        linear
  compute_svd          s: ds_i = Re u_i' dX v_i
  compute_tlsq         X P with P = V1 V1' the projection on the leading right singular vectors of X above Y
  pod and the other functions of reduced models      dmd/rules_reduced.mojo

REFUSED: an eigenvalue 0 where its logarithm is asked, and what dmd/rules_fits.mojo names.
CARE: once per node, output and set of shapes; the loops are over a call's arguments. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import FN_EXTENT_KEPT, FN_EXTENT_PAIRS
from autograd.function_rule_kit import RuleCall, RULE_EQ, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _counting
from autograd.rule_door import RULE_T_PAIRS, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.member_schema_types import SCHEMA_VALUE_BOOL
from dmd.rule_parts import _at, _inverted, _is_real, _least, _numbers, _one_over, _pairs, _projected, _stacked, _step, _times
from dmd.rules_fits import fit_outputs, fit_state
from dmd.rules_reduced import reduced_constants, reduced_named, reduced_outputs, reduced_state, reduced_words

comptime DMD_FIRST = 22600
#: the fits whose formula is one: dmd_fit, fbdmd_fit, hankeldmd_fit, hodmd_fit, spdmd_fit and optdmd_fit
comptime _FIT = DMD_FIRST
comptime _FORECAST = DMD_FIRST + 1
comptime _DYNAMICS = DMD_FIRST + 2
comptime _PREDICT = DMD_FIRST + 3
comptime _FREQUENCY = DMD_FIRST + 4
comptime _GROWTH = DMD_FIRST + 5
comptime _HANKEL = DMD_FIRST + 6
comptime _MEAN = DMD_FIRST + 7
comptime _EXP_FORECAST = DMD_FIRST + 8
comptime _EXP_DYNAMICS = DMD_FIRST + 9
comptime _EXP_FREQUENCY = DMD_FIRST + 10
comptime _EXP_GROWTH = DMD_FIRST + 11
comptime _LEVELS = DMD_FIRST + 12
comptime _SVD = DMD_FIRST + 13
comptime _TLSQ = DMD_FIRST + 14
#: cdmd_fit and rdmd_fit: the same formula, which reads the random numbers their recording call kept
comptime _SKETCHED = DMD_FIRST + 15
#: dmdc_fit, dmdc_reconstruct, mrdmd_fit and bopdmd_fit
comptime _OTHER_FITS = DMD_FIRST + 16
#: the reduced models: dmd/rules_reduced.mojo
comptime _REDUCED = DMD_FIRST + 17

comptime _TWO_PI_BACK = Float32(0.15915494309189535)
#: what every refusal adds (lane S10e; `state` refuses such a call)
comptime _FLOAT64_WORDS = ". With dtype='float64' it has no gradient: a Session's gradients are float32"


# ---------------------------------------------------------------- the dynamics


def _moves(call: RuleCall, mut s: RuleStatement, wide: Int, rate: Bool, levels: Bool) raises -> Int:
    """b o w^e, (r, wide, 2), with its derivative in the eigenvalues, the amplitudes and the times."""
    if not _at(s, String("eigs")) or not _at(s, String("amplitudes")):
        return -1
    var eigs = _pairs(s, String("eigs"), 1)
    var b = _pairs(s, String("amplitudes"), 1)
    if s.p.rank(eigs) != 2 or s.p.rank(b) != 2:
        return -1
    var r = s.p.dim(eigs, 0)
    var still = s.hold(eigs)
    var ones = s.p.pair_of(s.p.full([r], Float32(1)), s.p.full([r], Float32(0)))
    var given = _at(s, String("t"))
    var from_ = 0 if rate or levels else _counted_from(call)
    var args: List[Int] = [still, ones]
    var members = rule_mark(String("eigs"), 0, True) + ", " + rule_mark(String("amplitudes"), 1, True)
    var place: String
    if levels:
        # (the windows as whole numbers; modes of the identity make the dynamics themselves)
        place = String("dmd.mrdmd_reconstruct")
        args.append(s.p.pair_of(s.p.pattern(r, RULE_EQ), s.p.full([r, r], Float32(0))))
        args.append(s.raw[_place_of(call, String("windows"))])
        args.append(s.raw[_place_of(call, String("levels"))])
        members += ", " + rule_mark(String("modes"), 2, True) + ", " + rule_mark(String("windows"), 3) + ", " + rule_mark(
            String("levels"), 4) + _numbers(call, String("n_samples")) + _numbers(call, String("level"))
    else:
        place = String("dmd.bopdmd_dynamics") if rate else String("dmd.dmd_dynamics")
        if given:
            args.append(s.p.line(s.hold(s.arg(String("t")))))
            members += ", " + rule_mark(String("t"), 2)
        if not rate:
            members += _numbers(call, String("n_samples")) + _numbers(call, String("t0")) + _numbers(call, String("dt"))
            if from_ > 0:
                members += ", \"opt\": " + String(from_)
    var powers = s.hold(s.p.call(place, args, members, [r, wide, 2]))
    # e, the steps from the time the amplitudes are of
    var e: Int
    if levels:
        var starts = s.p.narrow(s.arg(String("windows")), 1, 0, 1)
        e = s.p.sub(s.p.reshape(_counting(s.p, wide), [1, wide]), starts)
    elif given:
        var t = s.p.reshape(s.arg(String("t")), [1, wide])
        if not rate:
            var from_first = s.p.sub(t, s.p.full([1, 1], Float32(call.real("t0", 0.0))))
            t = s.p.scale(from_first, Float32(1.0 / call.real("dt", 1.0)))
        e = t
    else:
        e = s.p.reshape(_counting(s.p, wide), [1, wide])
    if from_ > 0:
        e = s.p.sub(e, s.p.full([1, 1], Float32(from_)))
    var e_still = s.p.reshape(s.hold(e), [s.p.dim(e, 0), wide, 1])
    var amplitudes = s.p.reshape(b, [r, 1, 2])
    var made = _times(s, amplitudes, powers)
    var known = s.hold(made)
    # e dw / w, or t dw
    var step = _step(s, eigs)
    if not rate:
        step = _times(s, step, _one_over(s, still))
    made = s.p.add(made, _times(s, known, s.p.mul(s.p.reshape(step, [r, 1, 2]), e_still)))
    if given and not levels and s.wants(String("t")):
        var slope = still
        if not rate:
            slope = _logarithm(s, still)
        var move = s.p.reshape(_step(s, e), [1, wide, 1])
        made = s.p.add(made, s.p.mul(_times(s, known, s.p.reshape(slope, [r, 1, 2])), move))
    return made


def _counted_from(call: RuleCall) -> Int:
    """The snapshot whose amplitudes are given: the one opt names, else the first (dmd/dmd_fn_entry.mojo `_dynamics`)."""
    var at = call.at(String("opt"))
    if at < 0 or call.values[at].kind == SCHEMA_VALUE_BOOL:
        return 0
    var named = call.whole(String("opt"), 0)
    return named if named >= 0 else named + call.whole(String("n_samples"), 0)


def _place_of(call: RuleCall, name: String) -> Int:
    """Where array argument `name` stands among the call's arrays."""
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == name:
            return k
    return -1


def _logarithm(mut s: RuleStatement, w: Int) raises -> Int:
    """log w of still pairs (r, 2), by the library's own growth rate and frequency."""
    var r = s.p.dim(w, 0)
    var mark = rule_mark(String("eigs"), 0, True)
    var re = s.p.call(String("dmd.dmd_growth_rate"), [w], mark, [r])
    var turn = s.p.call(String("dmd.dmd_frequency"), [w], mark, [r])
    return s.hold(s.p.pair_of(re, s.p.scale(turn, Float32(6.283185307179586))))


def _forecast(call: RuleCall, mut s: RuleStatement, rate: Bool, levels: Bool) raises -> Int:
    if not _at(s, String("modes")) or call.out_shape.ndim != 3 or call.output != 0:
        return -1
    if levels and (not _at(s, String("windows")) or not _at(s, String("levels"))):
        return -1
    var modes = _pairs(s, String("modes"), 2)
    if s.p.rank(modes) != 3:
        return -1
    var moved = _moves(call, s, call.out_shape.d[1], rate, levels)
    if moved < 0:
        return -1
    return s.p.pair_matmul(modes, moved)


def _predict(mut s: RuleStatement) raises -> Int:
    if not _at(s, String("modes")) or not _at(s, String("eigs")) or not _at(s, String("X")):
        return -1
    var modes = _pairs(s, String("modes"), 2)
    var eigs = _pairs(s, String("eigs"), 1)
    var x = _pairs(s, String("X"), 2)
    if s.p.rank(modes) != 3 or s.p.rank(eigs) != 2 or s.p.rank(x) != 3:
        return -1
    var still = s.hold(modes)
    var turned = s.p.adjoint(still, True)
    var gram = _inverted(s, s.p.pair_matmul(turned, still))
    var z = s.hold(s.p.pair_matmul(gram, s.p.pair_matmul(turned, s.hold(x))))
    var inside = _least(s, still, s.p.sub(modes, still), x, z)
    var by = s.p.reshape(eigs, [s.p.dim(eigs, 0), 1, 2])
    return s.p.pair_matmul(modes, _times(s, by, inside))


def _rate_of(call: RuleCall, mut s: RuleStatement, rule: Int) raises -> Int:
    if not _at(s, String("eigs")):
        return -1
    var eigs = _pairs(s, String("eigs"), 1)
    if s.p.rank(eigs) != 2:
        return -1
    var step = _step(s, eigs)
    if rule == _FREQUENCY or rule == _GROWTH:
        step = s.p.scale(_times(s, step, _one_over(s, s.hold(eigs))), Float32(1.0 / call.real("dt", 1.0)))
    var moved: Int
    if rule == _FREQUENCY or rule == _EXP_FREQUENCY:
        moved = s.p.scale(s.p.pair_part(step, 1), _TWO_PI_BACK)
    else:
        moved = s.p.pair_part(step, 0)
    return s.p.add(s.hold(s.answer), moved)


# ---------------------------------------------------------------- the tools


def _tools(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _at(s, String("X")):
        return -1
    var x = s.arg(String("X"))
    var complex = not _is_real(s, String("X"), 2)
    if s.p.rank(x) != (3 if complex else 2):
        return -1
    var n = s.p.dim(x, 1)
    if rule == _HANKEL:
        var d = call.whole("d", 1)
        if d < 1 or d > n:
            return -1
        return _stacked(s, x, d)
    if rule == _MEAN:
        var mean = s.mean(x, [1])
        if call.output == 1:
            return mean
        return s.p.sub(x, mean)
    var pairs = _pairs(s, String("X"), 2)
    if rule == _SVD:
        if call.output != 1 or len(s.others) != 2:
            return -1
        var u = s.others[0]
        var v = s.others[1]
        var r = s.p.dim(u, 1)
        if not complex:
            u = s.p.pair_of(u, s.p.full(s.p.dims(u), Float32(0)))
            v = s.p.pair_of(v, s.p.full(s.p.dims(v), Float32(0)))
        var seen = s.p.pair_matmul(_step(s, pairs), v)
        var each = s.p.sum(s.p.sum(s.p.mul(u, seen), [0]), [2])
        return s.p.add(s.hold(s.answer), s.p.reshape(each, [r]))
    # compute_tlsq
    if not _at(s, String("Y")) or call.output > 1:
        return -1
    var rank = call.whole("tlsq_rank", 0)
    if rank < 1:  # (no projection: the arrays themselves)
        return s.arg(String("X")) if call.output == 0 else s.arg(String("Y"))
    var real = not complex and _is_real(s, String("Y"), 2)
    var made = _projected(s, pairs, _pairs(s, String("Y"), 2), rank, real)
    var own = made.one if call.output == 0 else made.two
    if real:
        return s.p.pair_part(own, 0)
    return own


struct DmdRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("dmd."):
            return -1
        var names: List[String] = [
            String("dmd.dmd_fit"), String("dmd.dmd_forecast"), String("dmd.dmd_dynamics"), String("dmd.dmd_predict"),
            String("dmd.dmd_frequency"), String("dmd.dmd_growth_rate"), String("dmd.pseudo_hankel_matrix"), String("dmd.zero_mean"),
            String("dmd.bopdmd_forecast"), String("dmd.bopdmd_dynamics"), String("dmd.bopdmd_frequency"), String("dmd.bopdmd_growth_rate"),
            String("dmd.mrdmd_reconstruct"), String("dmd.compute_svd"), String("dmd.compute_tlsq"),
        ]
        for k in range(len(names)):  # small-loop(the family's functions)
            if names[k] == name:
                return DMD_FIRST + k
        if name == "dmd.cdmd_fit" or name == "dmd.rdmd_fit":
            return _SKETCHED
        if name == "dmd.dmdc_fit" or name == "dmd.dmdc_reconstruct" or name == "dmd.mrdmd_fit" or name == "dmd.bopdmd_fit":
            return _OTHER_FITS
        if reduced_named(name):
            return _REDUCED
        return _FIT if name.endswith("_fit") else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= DMD_FIRST and rule <= _REDUCED

    @staticmethod
    def words(name: String) raises -> String:
        # (tools/ops/rule_readers.py reads the arguments a rule serves out of these sentences)
        if not name.startswith("dmd."):
            return String("")
        if reduced_named(name):
            return reduced_words(name) + _FLOAT64_WORDS
        if name == "dmd.reduced_program":
            return String(". It answers a program, whose gradients are those of what runs it")
        if name == "dmd.mrdmd_fit":
            return String(". Its rule serves modes, eigs and amplitudes in X, with the modes each window kept held, for opt False and "
                          + "tlsq_rank 0; levels, windows and n_samples are whole numbers") + _FLOAT64_WORDS
        if name == "dmd.bopdmd_fit":
            return String(". Its rule serves modes, eigs, amplitudes and t in X and t, where the iteration reached the least error; "
                          + "init_alpha is where it begins, and the answer does not move with it; the eig_constraints 'conjugate_pairs' has none") + _FLOAT64_WORDS
        if name == "dmd.dmdc_fit":
            return String(". Its rule serves every answer in X, control_input and B_known, at the ranks the call chose") + _FLOAT64_WORDS
        if name == "dmd.dmdc_reconstruct":
            return String(". Its rule serves the snapshots in modes, eigs, B, start and control_input, where the modes do not depend on each other") + _FLOAT64_WORDS
        if name == "dmd.fbdmd_fit" or name == "dmd.dmd_fit" or name == "dmd.spdmd_fit" or name == "dmd.optdmd_fit":
            return String(". Its rule serves modes, eigs and amplitudes in X and Y, at the rank the call chose, with every setting but "
                          + "rescale_mode; n_samples is a whole number") + _FLOAT64_WORDS
        if name.endswith("_fit"):
            return String(". Its rule serves modes, eigs and amplitudes in X, at the ranks the call chose, with every setting but "
                          + "rescale_mode; n_samples is a whole number") + _FLOAT64_WORDS
        if name == "dmd.compute_svd":
            return String(". Its rule serves s in X; for the vectors take linalg.svd, which has one") + _FLOAT64_WORDS
        if name == "dmd.compute_rank":
            return String(". A rank is a whole number, which has no derivative")
        return String(". Its rule serves the arrays of numbers; whole numbers have no derivative") + _FLOAT64_WORDS

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_PAIRS

    @staticmethod
    def extent_kind(rule: Int) -> Int:
        # (which arrays are complex is said by their rank: dmd/rule_parts.mojo `_is_real`)
        return FN_EXTENT_KEPT if rule == _SKETCHED else FN_EXTENT_PAIRS

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        if reduced_named(call.name):
            return reduced_constants(call)
        var names = List[String]()
        if call.name == "dmd.bopdmd_fit":
            names.append(String("init_alpha"))
            if call.output == 3:  # the times themselves
                names.append(String("X"))
        if call.name == "dmd.dmdc_fit" and call.output == 4:  # the first snapshot
            names.append(String("control_input"))
            names.append(String("B_known"))
        if call.name == "dmd.dmdc_fit" and call.output == 3 and call.array(String("B_known")) >= 0:  # the matrix given
            names.append(String("X"))
            names.append(String("control_input"))
        return names^

    @staticmethod
    def stated(rule: Int) -> Bool:
        return True

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if call.name.endswith("_fit"):
            fit_outputs(call, outputs, dims)
            return
        if rule == _REDUCED:
            reduced_outputs(call, outputs, dims)
            return
        var x = call.array(String("X"))
        if x < 0:
            return
        if rule == _SVD and call.output == 1 and call.in_shapes[x].ndim >= 2:
            var m = call.in_shapes[x].d[0]
            var n = call.in_shapes[x].d[1]
            var r = call.out_shape.d[0]
            outputs.append(0)
            outputs.append(2)
            if call.in_complex[x]:
                dims.append([m, r, 2])
                dims.append([n, r, 2])
            else:
                dims.append([m, r])
                dims.append([n, r])

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if call.text("dtype", "") == "float64":  # (lane S10e: a Session's gradients are float32)
            return -1
        if rule == _FIT or rule == _SKETCHED or rule == _OTHER_FITS:
            return fit_state(call, s)
        if rule == _REDUCED:
            return reduced_state(call, s)
        if rule == _FORECAST or rule == _EXP_FORECAST or rule == _LEVELS:
            return _forecast(call, s, rule == _EXP_FORECAST, rule == _LEVELS)
        if rule == _DYNAMICS or rule == _EXP_DYNAMICS:
            if call.out_shape.ndim != 3 or call.output != 0:
                return -1
            return _moves(call, s, call.out_shape.d[1], rule == _EXP_DYNAMICS, False)
        if rule == _PREDICT:
            return _predict(s)
        if rule == _HANKEL or rule == _MEAN or rule == _SVD or rule == _TLSQ:
            return _tools(rule, call, s)
        return _rate_of(call, s, rule)


def rule_rows_dmd(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of mojolearn.dmd's rules to one question of the rule door (module note)."""
    return rule_rows_of[DmdRules](operation, ask, made)
