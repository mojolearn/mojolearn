# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A LEARNED DICTIONARY AND ITS CODES, IN THE DATA (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4), answered by
decomposition/rules_embeddings.mojo for decomposition.dict_learning and dict_learning_online. The passes take turns at

  the codes U of the rows on the atoms V    min 1/2 |X - U V|^2 + alpha |U|_1
  the atoms, each of length at most 1       v_j <- v_j + (U' R)_j / (U' U)_jj, over its length where that is above 1;  R = X - U V

and where they no longer change anything both conditions hold together: with m_j the length's multiplier,

  (R V')_ia = alpha sign(U_ia)  where U_ia is not 0        (U' R)_j = m_j v_j,  |v_j| = 1

These are the stationary points of one function with the lengths held, so U, V and m move with X by one symmetric linear system, the
signs and the zeros of U standing (dict_learning's own iterations are unread: the implicit function theorem). H, over (U where it is not
0, V, m):

  U, U    (V V')_ab on one row                 U, V    U_ib V_aq - R_iq [a = b]
  V, V    ((U' U)_ab + m_a [a = b]) [q = r]    V, m    V_aq [a = c]
  and the right side what dX moves the conditions by: (dX V')_ia, (U' dX)_aq, 0

REFUSED in words: passes that ended before the conditions hold (dict_learning_online with few passes: its atoms are those of a running
mean of the codes), an atom that no row uses, positive_dict (its zeros are edges of their own), more than 512 unknowns, the errors of the
passes.

CARE: once per node, output and set of shapes; one solve. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE, rule_mark
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_support import _moving

comptime _MOST_UNKNOWN = 512


def learned_words() -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    return String(". Its rule serves X, the code and the dictionary where the passes have converged (a small tol, enough max_iter), of at "
                  + "most 512 unknowns, without positive_dict")


def learned_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other of the two answers."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.out_shape.ndim != 2 or call.output > 1:
        return
    if call.output == 0:
        outputs.append(1)
        dims.append([call.out_shape.d[1], call.in_shapes[x].d[1]])
    elif call.truth("return_code", True):
        outputs.append(0)
        dims.append([call.in_shapes[x].d[0], call.out_shape.d[0]])


def learned_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The code or the dictionary, moving with X (module note), -1 where these arguments have none."""
    var x = s.arg(String("X"))
    if (x < 0 or s.p.rank(x) != 2 or call.output > 1 or call.truth("positive_dict", False) or s.wants(String("dict_init"))
            or s.wants(String("code_init"))):
        return -1
    var n = s.p.dim(x, 0)
    var m = s.p.dim(x, 1)
    var alpha = call.real("alpha", 1.0)
    var u: Int
    var v: Int
    if call.output == 0:
        if len(s.others) != 1:
            return -1
        u = s.answer
        v = s.others[0]
    else:
        v = s.answer
        if len(s.others) == 1:
            u = s.others[0]
        else:
            # (return_code=False: the codes of the rows on the atoms answered)
            var members = (rule_mark(String("X"), 0) + ", " + rule_mark(String("dictionary"), 1) + ", \"algorithm\": \"lasso_lars\", \"alpha\": "
                           + String(alpha))
            u = s.p.call(String("decomposition.sparse_encode"), [s.hold(x), v], members, [n, s.p.dim(v, 0)])
    return _learned(s, x, u, v, alpha, call.output == 0)


def learned_atoms(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """A fitted dictionary's atoms (DictionaryLearning.components_, MiniBatchDictionaryLearning.components_), moving with the
    rows `x` the state was fitted on (lane w1376): the same stationary point as the function's (module note), with the
    codes of those rows on the atoms answered found again, as the function's own rule finds them for return_code=False.
    -1 where these settings have none (positive_dict, positive_code: their zeros are edges of their own). The guard is
    the statement's: a fit whose passes ended before the two conditions hold is refused in its words."""
    if s.p.rank(x) != 2 or call.out_shape.ndim != 2 or call.truth("positive_dict", False) or call.truth("positive_code", False):
        return -1
    var n = s.p.dim(x, 0)
    var k = call.out_shape.d[0]
    if call.out_shape.d[1] != s.p.dim(x, 1):
        return -1
    var alpha = call.real("alpha", 1.0)
    var v = s.p.reshape(s.answer, [k, s.p.dim(x, 1)])
    var members = (rule_mark(String("X"), 0) + ", " + rule_mark(String("dictionary"), 1) + ", \"algorithm\": \"lasso_lars\", \"alpha\": "
                   + String(alpha))
    var u = s.p.call(String("decomposition.sparse_encode"), [s.hold(x), v], members, [n, k])
    return _learned(s, x, u, v, alpha, False)


def _learned(mut s: RuleStatement, x: Int, u: Int, v: Int, alpha: Float64, codes: Bool) raises -> Int:
    """The codes `u` (`codes`) or the atoms `v`, moving with the rows `x` by the one system of the module note; -1 where
    the extents do not fit or there are more than 512 unknowns."""
    var n = s.p.dim(x, 0)
    var m = s.p.dim(x, 1)
    var k = s.p.dim(v, 0)
    if s.p.dim(v, 1) != m or s.p.dim(u, 0) != n or s.p.dim(u, 1) != k or n * k + k * m + k > _MOST_UNKNOWN:
        return -1
    var held = s.hold(x)
    var rest = s.p.sub(held, s.p.matmul(u, v))  # R
    var used = s.hold(s.p.compare(RULE_NE, u, s.p.number(u, Float32(0))))  # (n, k)
    var by_atoms = s.p.matmul(rest, s.p.transpose(v))  # R V'
    var by_codes = s.p.matmul(s.p.transpose(u), rest)  # U' R
    var pulls = s.p.sum(s.p.mul(by_codes, v), [1])  # (k, 1): the multipliers m
    # the two conditions, to a hundredth of the penalty and of the greatest multiplier
    s.refuse(s.formula(String("i*gt(abs(r-a*sign(u)),0.01*a+0.00001)"), [String("i"), String("r"), String("a"), String("u")],
                       [used, by_atoms, s.p.full([1, 1], Float32(alpha)), u]),
             String("the codes are not those of the atoms answered: the passes ended before they converged"))
    s.refuse(s.formula(String("gt(abs(g-m*v),0.01*w+0.00001)"), [String("g"), String("m"), String("v"), String("w")],
                       [by_codes, pulls, v, s.p.reshape(s.p.worst(s.p.abs(pulls)), [1, 1])]),
             String("the atoms still move with the codes answered: the passes ended before they converged"))
    s.refuse(s.formula(String("le(s,0)"), [String("s")], [s.p.sum(used, [0])]), String("an atom is used by no row"))
    s.refuse(s.formula(String("gt(abs(q-1),0.001)"), [String("q")], [s.p.sum(s.p.mul(v, v), [1])]), String("an atom is shorter than 1"))
    var rows = s.p.reshape(s.p.pattern(n, RULE_EQ), [n, 1, n, 1])
    var axes = s.p.reshape(s.p.pattern(m, RULE_EQ), [1, m, 1, m])
    var atoms = s.p.pattern(k, RULE_EQ)
    var codes_codes = s.p.reshape(s.p.mul(s.p.reshape(s.p.matmul(v, s.p.transpose(v)), [1, k, 1, k]), rows), [n * k, n * k])
    var codes_atoms = s.p.reshape(
        s.p.sub(s.p.mul(s.p.reshape(u, [n, 1, k, 1]), s.p.reshape(v, [1, k, 1, m])),
                s.p.mul(s.p.reshape(rest, [n, 1, 1, m]), s.p.reshape(atoms, [1, k, k, 1]))), [n * k, k * m])
    var gram = s.p.add(s.p.matmul(s.p.transpose(u), u), s.p.mul(atoms, pulls))
    var atoms_atoms = s.p.reshape(s.p.mul(s.p.reshape(gram, [k, 1, k, 1]), axes), [k * m, k * m])
    var lengths = s.p.reshape(s.p.mul(s.p.reshape(v, [k, m, 1]), s.p.reshape(atoms, [k, 1, k])), [k * m, k])
    # a code that is 0 stays 0: its equation is that its move is 0
    var there = s.p.reshape(used, [n * k, 1])
    var both = s.p.mul(there, s.p.transpose(there))
    var idle = s.p.mul(s.p.pattern(n * k, RULE_EQ), s.p.sub(s.p.number(there, Float32(1)), there))
    codes_codes = s.p.add(s.p.mul(codes_codes, both), idle)
    codes_atoms = s.p.mul(codes_atoms, there)
    var top = s.p.join([codes_codes, codes_atoms, s.p.full([n * k, k], Float32(0))], 1)
    var middle = s.p.join([s.p.transpose(codes_atoms), atoms_atoms, lengths], 1)
    var bottom = s.p.join([s.p.full([k, n * k], Float32(0)), s.p.transpose(lengths), s.p.full([k, k], Float32(0))], 1)
    var moved = _moving(s, x)
    var right = s.p.join([
        s.p.mul(s.p.reshape(s.p.matmul(moved, s.p.transpose(v)), [n * k, 1]), there),
        s.p.reshape(s.p.matmul(s.p.transpose(u), moved), [k * m, 1]),
        s.p.full([k, 1], Float32(0)),
    ], 0)
    var size = n * k + k * m + k
    var step = s.call(String("linalg.solve"), [String("a"), String("b")], [s.hold(s.p.join([top, middle, bottom], 0)), right], [size, 1])
    if codes:
        return s.p.add(u, s.p.reshape(s.p.narrow(step, 0, 0, n * k), [n, k]))
    return s.p.add(v, s.p.reshape(s.p.narrow(step, 0, n * k, k * m), [k, m]))
