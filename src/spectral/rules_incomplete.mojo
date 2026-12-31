# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sparse.linalg.spilu AS ITS OWN FORMULA, over autograd/function_rule_state.mojo; answered by spectral/rule_rows_sparse.mojo through
spectral/rules_sparse.mojo.

WHAT IT COMPUTES. With B = Pr A Pc, the permutations standing, an elimination in which a finished column leaves entries out: at step k
the row u_k = W[k, k:] is the pivot's row whole, the column l_k = W[k+1:, k] / W[k, k] keeps the entries that L stores and 0 at the
others, and W loses l_k u_k. An entry of U that is left out has done its part before it is left out, so U is that row at the places it
stores. WHICH ENTRIES ARE LEFT OUT is a decision about sizes: the derivative is the one between two such decisions, in the stored
values of A.

The places L keeps are L's own of the same call. The gradient of U asks for them too, and no shape of U's says how many they are: the
factorization is asked again in the backward and its L read as a dense table.

REFUSED in words: an order above MOST_STEPS (the elimination is written a step a column), and a factor that the elimination does not
give again to 0.002 of its size.

CARE: once per node, output and set of shapes; one outer product of the order's size a step. State: none. Unsafe memory operations:
none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_NE
from autograd.function_rule_parts import sparse_marker
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _add_at, _index
from autograd.rule_sparse import SparseArg, sparse_cells, sparse_lines, sparse_members
from core.c_array_block import C_SPARSE_CSR

#: the order of a matrix whose elimination is written again
comptime MOST_STEPS = 256


def incomplete_factors(call: RuleCall, mut s: RuleStatement, a: SparseArg) raises -> Int:
    """The stored values of L (output 7) or of U (output 8)."""
    var n = a.rows
    if n > MOST_STEPS or a.cols != n or len(s.others) != 4 or (call.output != 7 and call.output != 8):
        return -1
    var mine = a.copy()
    sparse_cells(s, mine)
    var count = call.out_shape.count()
    var row = _index(s.p, s.others[2], [mine.row], [mine.count])
    var col = _index(s.p, s.others[3], [mine.col], [mine.count])
    var w = _add_at(s.p, [n, n], [row, col], [mine.count], mine.values)
    var lines = sparse_lines(s, s.others[1], count)
    var kept = _kept(call, s, n)
    var lower = List[Int]()
    var upper = List[Int]()
    for k in range(n):  # small-loop(the steps: at most MOST_STEPS, once per binding)
        var u = s.p.narrow(w, 0, k, 1)
        upper.append(u)
        var pivot = s.p.narrow(u, 1, k, 1)
        var l = s.p.div(s.p.mul(s.p.narrow(w, 1, k, 1), s.p.narrow(kept, 1, k, 1)), pivot)
        lower.append(l)
        if k < n - 1:
            w = s.p.sub(w, s.p.matmul(l, u))
    var table: Int
    if call.output == 7:
        table = s.p.add(s.p.join(lower, 1), s.p.pattern(n, RULE_EQ))
    else:
        table = s.p.join(upper, 0)
    var made = _index(s.p, table, [lines, s.others[0]], [count])
    stated_checked(s, made, s.answer)
    return made


def _kept(call: RuleCall, mut s: RuleStatement, n: Int) raises -> Int:
    """(n, n): 1 at the places below the diagonal that L stores, from the same factorization asked again."""
    var args = List[Int]()
    var members = sparse_members(call, s, List[String](), args)
    var one: List[Int] = [1]
    var again = s.p.call(call.name, args, members, one)
    # (L's three parts, in the extents the call itself answers: they go to a function of the library, which reads their own)
    var values = s.p.output(again, 7, one)
    var columns = s.p.output(again, 14, one)
    var offsets = s.p.output(again, 21, one)
    var words = String("\"csgraph\": ") + sparse_marker(C_SPARSE_CSR, n, n, 0) + ", \"null_value\": 0"
    var dense = s.p.call(String("sparse.csgraph.csgraph_to_dense"), [values, columns, offsets], words, [n, n])
    return s.hold(s.p.mul(s.p.compare(RULE_NE, dense, s.p.full([1, 1], Float32(0))), s.p.pattern(n, RULE_GT)))
