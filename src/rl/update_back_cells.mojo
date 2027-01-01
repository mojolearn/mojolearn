# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BACK THROUGH THE UPDATES A ROLLOUT PAID FOR: one function a launch (rl/cells.mojo; the driver: rl/update_back.mojo). An update of A2C or PPO is
    g = sum_b dL_b/dw,   g' = h g, h = min(M / (|g| + e), 1),   (w, m, v) -> the optimizer's step by g'
and its adjoint takes the gradient in (w, m, v) after it to that before it, in the rollout and in the values it was made with:
    the step's own transposed is written out an optimizer (`rl_back_step`), and leaves the gradient u' in g';
    u = h u' - (u' . g) h / ((|g| + e) |g|) g where h is below 1, else u';
    of L = sum_b L_b the numbers d(u . g)/dw = H u and d(u . g)/d(data): the derivative of every sample's sweeps along u.
THE SECOND DERIVATIVES are usermodel/eval.mojo's tangents over the network's plan. The direction lies in the plan's constants, the weights, which have no
tangent there, so a layer's own part is added where the layer ends: to the tangent of z = a W + c the sum a U + U_c, and to the tangent of a's adjoint
the sum of z's adjoint times U, before the sweep, since what is gathered in it is a sum. The tangent of the loss' slopes in the network's answer is
`_turned`'s, beside the slopes of agent_cells.mojo `rl_rollout_seeds`, and with it stand the derivatives in the rollout's own numbers.

THE LOSS of the last batch is a number of the record too: its price, the gradient given in it, adds its first derivative to each of these.

A thread a sample, a weight or a run. No allocation, no state."""
from core.d64_words import (
    D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfma, dfrom_int, dgt, dlt, dmul, dneg, dsqrt, dsub, dto_int,
)
from optimize.quad_words import QuadArgs
from rl.agent_cells import (
    _ADAM_EPS, _BETA1, _BETA2, _NORM_EPS, _RMS_KEEP, _SPREAD_EPS, rl_rolled_slot, rl_rollout_seeds, rl_sample_words, rl_weighed, rl_weight_spot,
)
from rl.env_body import W64, rl_answer, rl_copied, rl_evaluated, rl_swept
from rl.net import LAYER_WORDS, LY_A, LY_FIRST, LY_IN, LY_OUT, LY_Z
from rl.policy_cells import log_prob, log_total, value_place
from rl.value_cells import rl_clipped, rl_value_held
from rl.words import (
    AK_PPO, F_ADV, F_BASE, F_ENT, F_MAXNORM, F_NA, F_ND, F_NO, F_NORMAL, F_PI, F_ROW, F_ROWS, F_SCQ, F_SCR, F_SCW, F_VF, OP_ADAM, OP_RMSPROP,
    OP_RMSPROP_TF, RL_RUN, RW, fw,
)
from usermodel.arith import word_int
from usermodel.eval import um_backward_tangent, um_header, um_tangent_placed
from usermodel.words import UH_CONST, UH_INST, UH_NINST, UH_OUT, UH_SLOTS, UI_DST, UI_WORDS

# the places of the gradients, whole numbers in the column from a launch's i8 on
comptime LB_COUNTED = 0      # a batch's, in the advantages as it counts them
comptime LB_ADVANTAGE = 1    # a row's: in its advantage, its return, its first log-probability, its first value, what was seen and the action
comptime LB_RETURN = 2
comptime LB_OLD = 3
comptime LB_VALUE = 4
comptime LB_SEEN = 5
comptime LB_ACTION = 6
comptime LB_LAST = 7         # an environment's: in the value behind the last step, and in what was seen there
comptime LB_AFTER = 8
comptime LB_DIRECTION = 9    # a weight's: u
comptime LB_PRICE = 10       # the word of the loss' price
comptime LB_TABLE = 11       # the layers' table and how many they are
comptime LB_LAYERS = 12
comptime LB_WORDS = 13


@always_inline
def _gathered(w: RW, at: Int, x: D64):
    w[unsafe_offset=at] = dadd(w[unsafe_offset=at], x)


@always_inline
def _second_words(w: RW, b: Int) -> RW:
    """Sample b's tangents: of its values, and behind them of its adjoints."""
    return w.unsafe_offset(fw(w, F_SCQ) + b * fw(w, F_SCW))


# ---------------------------------------------------------------- along a direction of the weights


@always_inline
def _tangent(w: RW, lay: Int, inputs: Int, scr: RW, tan: RW):
    """The tangents of every value of the evaluation in `scr` along the weights' direction; the observation has none."""
    var plan = w.unsafe_offset(fw(w, F_PI))
    var at = um_header[W64](plan, UH_INST)
    var consts = um_header[W64](plan, UH_CONST)
    var table = w.unsafe_offset(fw(w, lay + LB_TABLE))
    var layers = fw(w, lay + LB_LAYERS)
    var u = w.unsafe_offset(fw(w, lay + LB_DIRECTION))
    for j in range(inputs):  # an observation's numbers
        tan[unsafe_offset=j] = D64_ZERO
    var k = 0
    for s in range(um_header[W64](plan, UH_NINST)):  # the instructions, in order
        um_tangent_placed[W64](plan, scr, tan, s, 1, at, consts)
        if k == layers:
            continue
        var layer = table.unsafe_offset(k * LAYER_WORDS)
        var z = fw(layer, LY_Z)
        if word_int(plan[unsafe_offset=at + s * UI_WORDS + UI_DST]) != z:
            continue
        # the layer ends here: a U + U_c
        var wide = fw(layer, LY_OUT)
        var deep = fw(layer, LY_IN)
        var a = scr.unsafe_offset(fw(layer, LY_A))
        var of = u.unsafe_offset(fw(layer, LY_FIRST))
        for j in range(wide):  # the layer's outputs
            var total = dadd(tan[unsafe_offset=z + j], of[unsafe_offset=deep * wide + j])
            for i in range(deep):  # its inputs
                total = dfma(a[unsafe_offset=i], of[unsafe_offset=i * wide + j], total)
            tan[unsafe_offset=z + j] = total
        k += 1


@always_inline
def _adjoints_begun(w: RW, lay: Int, slots: Int, adj: RW, dadj: RW):
    """The tangents of the adjoints before their sweep: of every layer's inputs the part the weights' direction makes, sum_j adj(z_j) U(i, j)."""
    for e in range(slots):  # every one begins at 0
        dadj[unsafe_offset=e] = D64_ZERO
    var table = w.unsafe_offset(fw(w, lay + LB_TABLE))
    var u = w.unsafe_offset(fw(w, lay + LB_DIRECTION))
    for k in range(fw(w, lay + LB_LAYERS)):  # small-loop(the layers)
        var layer = table.unsafe_offset(k * LAYER_WORDS)
        var wide = fw(layer, LY_OUT)
        var z = adj.unsafe_offset(fw(layer, LY_Z))
        var to = dadj.unsafe_offset(fw(layer, LY_A))
        var of = u.unsafe_offset(fw(layer, LY_FIRST))
        for i in range(fw(layer, LY_IN)):  # the layer's inputs
            var total = to[unsafe_offset=i]
            for j in range(wide):  # its outputs
                total = dfma(z[unsafe_offset=j], of[unsafe_offset=i * wide + j], total)
            to[unsafe_offset=i] = total


@always_inline
def _turned[KIND: Int](b: Int, a: QuadArgs, w: RW, slot: Int, row: RW, y: RW, dy: RW, turned: RW):
    """Of sample b's loss L(y), whose answer moves by dy along the direction: the tangents of dL/dy, to `turned`, and d(dy . dL/dy), with the price times
    dL, in the rollout's numbers, each to its place. With l = log pi(action), its tangent dl, and the policy's term T:
        T = -min(r A, clip(r) A), r = e^(l - l_old):   dT/dl = -r A, whose own slope in l is itself, or both 0 where it is clipped
        T = -A l (A2C):                                 dT/dl = -A, which does not move with l."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var nd = fw(w, F_ND)
    var lay = a.i8
    var over = dfrom_int(a.i1)
    var action = row.unsafe_offset(no)
    var tail = row.unsafe_offset(no + na)
    var np = value_place(w)
    var price = w[unsafe_offset=fw(w, lay + LB_PRICE)]
    var advantage = rl_weighed(w, a, tail[unsafe_offset=4])
    var now = log_prob(w, y, action)
    var slope: D64
    var curve = D64_ZERO
    var term: D64                # dT/dA, and that slope's in l
    var turns = dneg(D64_ONE)
    comptime if KIND == AK_PPO:
        var made = rl_clipped(now, tail[unsafe_offset=3], advantage, UInt64(a.i6))
        slope = made[1]
        curve = made[1]
        term = made[2]
        if made[2] != dneg(made[3]):  # (the clipped product counts, whose ratio stands still)
            turns = D64_ZERO
        else:
            turns = made[2]
    else:
        slope = dneg(advantage)
        term = dneg(now)
    var moved = D64_ZERO         # dl
    if nd > 0:
        var ent = w[unsafe_offset=F_ENT]
        var whole = log_total(y, nd)
        var mean = D64_ZERO
        var entropy = D64_ZERO
        for c in range(nd):  # the actions
            var l = dsub(y[unsafe_offset=c], whole)
            var p = dexp(l)
            mean = dfma(p, dy[unsafe_offset=c], mean)
            entropy = dsub(entropy, dmul(p, l))
        var falls = D64_ZERO     # the entropy's tangent
        for c in range(nd):
            var l = dsub(y[unsafe_offset=c], whole)
            falls = dsub(falls, dmul(dmul(dexp(l), dsub(dy[unsafe_offset=c], mean)), l))
        var taken = dto_int(action[unsafe_offset=0])
        moved = dsub(dy[unsafe_offset=taken], mean)
        var bent = dmul(curve, moved)
        for c in range(nd):
            var l = dsub(y[unsafe_offset=c], whole)
            var p = dexp(l)
            var past = dsub(dy[unsafe_offset=c], mean)
            var dp = dmul(p, past)
            var g = dsub(dmul(bent, dsub(D64_ONE if c == taken else D64_ZERO, p)), dmul(slope, dp))
            var h = dadd(dmul(dp, dadd(l, entropy)), dmul(p, dadd(past, falls)))
            turned[unsafe_offset=c] = ddiv(dfma(ent, h, g), over)
    else:
        for j in range(na):  # the action's numbers
            var width = dexp(y[unsafe_offset=na + 1 + j])
            var z = ddiv(dsub(action[unsafe_offset=j], y[unsafe_offset=j]), width)
            moved = dfma(ddiv(z, width), dy[unsafe_offset=j], moved)
            moved = dfma(dsub(dmul(z, z), D64_ONE), dy[unsafe_offset=na + 1 + j], moved)
        var bent = dmul(curve, moved)
        var to = fw(w, lay + LB_ACTION) + slot * na
        for j in range(na):
            var width = dexp(y[unsafe_offset=na + 1 + j])
            var z = ddiv(dsub(action[unsafe_offset=j], y[unsafe_offset=j]), width)
            var of_mean = ddiv(z, width)
            var step = ddiv(dy[unsafe_offset=j], width)
            var widens = dy[unsafe_offset=na + 1 + j]
            var dz = dneg(dfma(z, widens, step))
            var of_mean_moves = dsub(ddiv(dz, width), dmul(of_mean, widens))
            turned[unsafe_offset=j] = ddiv(dfma(bent, of_mean, dmul(slope, of_mean_moves)), over)
            turned[unsafe_offset=na + 1 + j] = ddiv(dfma(bent, dsub(dmul(z, z), D64_ONE), dmul(slope, dmul(D64_TWO, dmul(z, dz)))), over)
            # the action itself: dl/d(action) = -z / width
            var g = ddiv(dmul(slope, dfma(dmul(D64_TWO, z), widens, step)), width)
            g = dsub(g, dmul(dfma(price, slope, bent), of_mean))
            _gathered(w, to + j, ddiv(g, over))
    w[unsafe_offset=fw(w, lay + LB_COUNTED) + b] = ddiv(dfma(turns, moved, dmul(price, term)), over)
    comptime if KIND == AK_PPO:
        _gathered(w, fw(w, lay + LB_OLD) + slot, dneg(ddiv(dfma(curve, moved, dmul(price, slope)), over)))
    turned[unsafe_offset=np] = D64_ZERO
    if fw(w, F_BASE) != 1:
        return
    # the value's squared error
    var value = y[unsafe_offset=np]
    var moves = True
    comptime if KIND == AK_PPO:
        if a.i7 != 0:
            var held = rl_value_held(value, tail[unsafe_offset=2], UInt64(a.i7))
            moves = held == value
            value = held
    var twice = ddiv(dmul(D64_TWO, w[unsafe_offset=F_VF]), over)
    var priced = dmul(price, dsub(value, tail[unsafe_offset=5]))
    var through = priced
    if moves:
        turned[unsafe_offset=np] = dmul(twice, dy[unsafe_offset=np])
        through = dadd(priced, dy[unsafe_offset=np])
    else:
        _gathered(w, fw(w, lay + LB_VALUE) + slot, dmul(twice, priced))
    _gathered(w, fw(w, lay + LB_RETURN) + slot, dneg(dmul(twice, through)))


@always_inline
def rl_back_sample[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """RC_BACK_SAMPLE. Sample b of a batch (rl/agent_cells.mojo `rl_rolled`, i0 to i7 as RC_SAMPLE's): its evaluation and sweep, and both along the
    direction, which stay in its words, and the gradients in the rollout's numbers, added to their places (i8)."""
    var no = fw(w, F_NO)
    var lay = a.i8
    var slot = rl_rolled_slot(w, b, a)
    var row = w.unsafe_offset(fw(w, F_ROWS) + slot * fw(w, F_ROW))
    var scr = rl_sample_words(w, b)
    var at = fw(w, F_PI)
    var plan = w.unsafe_offset(at)
    rl_copied(row, no, scr)
    var y = rl_evaluated(w, at, scr)
    var count = rl_rollout_seeds[KIND](b, a, w, row, y, own)
    var adj = rl_swept(w, at, scr, own, count)
    var slots = um_header[W64](plan, UH_SLOTS)
    var tan = _second_words(w, b)
    var dadj = tan.unsafe_offset(slots)
    _tangent(w, lay, no, scr, tan)
    _adjoints_begun(w, lay, slots, adj, dadj)
    var turned = own.unsafe_offset(count)
    _turned[KIND](b, a, w, slot, row, y, rl_answer(plan, tan), turned)
    rl_copied(turned, count, dadj.unsafe_offset(um_header[W64](plan, UH_OUT)))
    um_backward_tangent[W64](plan, scr, tan, dadj)
    var price = w[unsafe_offset=fw(w, lay + LB_PRICE)]
    if dgt(dabs(price), D64_ZERO):
        for e in range(slots):  # the adjoints
            dadj[unsafe_offset=e] = dfma(price, adj[unsafe_offset=e], dadj[unsafe_offset=e])
    var to = fw(w, lay + LB_SEEN) + slot * no
    for j in range(no):  # the observation's numbers
        _gathered(w, to + j, dadj[unsafe_offset=j])


@always_inline
def rl_back_weights(p: Int, a: QuadArgs, w: RW):
    """RC_BACK_WEIGHTS. Weight p of a network of i1 layers whose table stands at i0, of `i3` slots: over i2 samples the tangent of the gradient in it, the
    sum of d adj(z) a + adj(z) da, added to i4 + p."""
    var spot = rl_weight_spot(p, a.i0, a.i1, w)
    var stride = fw(w, F_SCW)
    var first = fw(w, F_SCR)
    var second = fw(w, F_SCQ)
    var z = a.i3 + spot[1]
    var total = w[unsafe_offset=a.i4 + p]
    for b in range(a.i2):  # the samples
        var dg = w[unsafe_offset=second + z + stride * b]
        if spot[0] < 0:
            total = dadd(total, dg)
        else:
            total = dfma(dg, w[unsafe_offset=first + spot[0] + stride * b], total)
            total = dfma(w[unsafe_offset=first + z + stride * b], w[unsafe_offset=second + spot[0] + stride * b], total)
    w[unsafe_offset=a.i4 + p] = total


# ---------------------------------------------------------------- the step, and the bound of its norm


@always_inline
def rl_back_step[OPT: Int](p: Int, a: QuadArgs, w: RW):
    """RC_BACK_STEP. Weight p's step transposed: of the gradients in the weight after it, at i0 + p, and in its moments, at i1 + p and i2 further, those
    in the moments before it, in their places, and in the gradient it was made by, to i6 + p (that in the weight passes on). The moments after the step
    stand at i3 + p, the gradients at i4 + p, what they were multiplied by at i5; the rate and the root are the words i7 and i8, as RC_STEP's. Where a
    running square is 0 nothing was ever taken from the gradient, and its root does not move with it."""
    var g = dmul(w[unsafe_offset=a.i5], w[unsafe_offset=a.i4 + p])
    var of_w = w[unsafe_offset=a.i0 + p]
    var rate = UInt64(a.i7)
    var root = UInt64(a.i8)
    var m = a.i1 + p
    var v = a.i1 + a.i2 + p
    var square = w[unsafe_offset=a.i3 + a.i2 + p]
    comptime if OPT == OP_ADAM:
        var rooted = dsqrt(square)
        var over = dadd(ddiv(rooted, root), _ADAM_EPS)
        var falls = ddiv(dmul(rate, of_w), over)
        var of_m = dsub(w[unsafe_offset=m], falls)
        var of_v = w[unsafe_offset=v]
        if dgt(square, D64_ZERO):
            of_v = dadd(of_v, ddiv(dmul(falls, w[unsafe_offset=a.i3 + p]), dmul(over, dmul(D64_TWO, dmul(root, rooted)))))
        w[unsafe_offset=m] = dmul(_BETA1, of_m)
        w[unsafe_offset=v] = dmul(_BETA2, of_v)
        w[unsafe_offset=a.i6 + p] = dfma(dsub(D64_ONE, _BETA1), of_m, dmul(dmul(D64_TWO, dsub(D64_ONE, _BETA2)), dmul(g, of_v)))
    elif OPT == OP_RMSPROP or OPT == OP_RMSPROP_TF:
        var over: D64
        var slides: D64          # how much the divisor moves with the square: 1 over this
        comptime if OPT == OP_RMSPROP:
            var rooted = dsqrt(square)
            over = dadd(rooted, root)
            slides = dmul(D64_TWO, rooted)
        else:
            over = dsqrt(dadd(square, root))
            slides = dmul(D64_TWO, over)
        var falls = ddiv(dmul(rate, of_w), over)
        var of_v = w[unsafe_offset=v]
        if dgt(slides, D64_ZERO):
            of_v = dadd(of_v, ddiv(dmul(falls, g), dmul(over, slides)))
        w[unsafe_offset=v] = dmul(_RMS_KEEP, of_v)
        w[unsafe_offset=a.i6 + p] = dsub(dmul(dmul(D64_TWO, dsub(D64_ONE, _RMS_KEEP)), dmul(g, of_v)), falls)
    else:
        w[unsafe_offset=a.i6 + p] = dneg(dmul(rate, of_w))


@always_inline
def rl_back_dots(r: Int, a: QuadArgs, w: RW):
    """RC_BACK_DOTS. Over run r of i1 numbers the sum of the products of those at i0 and i2, to i3 + r, and of the latter's squares, i4 runs behind."""
    var total = D64_ZERO
    var squares = D64_ZERO
    for p in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i1)):  # the run
        var g = w[unsafe_offset=a.i2 + p]
        total = dfma(w[unsafe_offset=a.i0 + p], g, total)
        squares = dfma(g, g, squares)
    w[unsafe_offset=a.i3 + r] = total
    w[unsafe_offset=a.i3 + a.i4 + r] = squares


@always_inline
def rl_back_factor(a: QuadArgs, w: RW):
    """RC_BACK_FACTOR. Of the sums of i1 runs at i0 (`rl_back_dots`): what u' is multiplied by, h, to i2, and what g is, behind it (module note)."""
    var total = D64_ZERO
    var squares = D64_ZERO
    for r in range(a.i1):  # the runs
        total = dadd(total, w[unsafe_offset=a.i0 + r])
        squares = dadd(squares, w[unsafe_offset=a.i0 + a.i1 + r])
    var norm = dsqrt(squares)
    var past = dadd(norm, _NORM_EPS)
    var h = ddiv(w[unsafe_offset=F_MAXNORM], past)
    var bound = dlt(h, D64_ONE) and dgt(norm, D64_ZERO)
    w[unsafe_offset=a.i2] = h if bound else D64_ONE
    w[unsafe_offset=a.i2 + 1] = dneg(ddiv(dmul(total, h), dmul(past, norm))) if bound else D64_ZERO


@always_inline
def rl_back_turn(p: Int, a: QuadArgs, w: RW):
    """RC_BACK_TURN. Number p at i0 times the word i2, and that at i1 times the word behind it."""
    w[unsafe_offset=a.i0 + p] = dfma(w[unsafe_offset=a.i2 + 1], w[unsafe_offset=a.i1 + p], dmul(w[unsafe_offset=a.i2], w[unsafe_offset=a.i0 + p]))


# ---------------------------------------------------------------- the advantages' spread, and the values they came from


@always_inline
def rl_back_spread(r: Int, a: QuadArgs, w: RW):
    """RC_BACK_SPREAD. Over run r of the batch the sum of the gradients in the advantages as it counts them, to i4 + r, and that of these times how far
    each advantage is from the mean, i5 runs behind."""
    var given = fw(w, a.i8 + LB_COUNTED)
    var at = fw(w, F_NO) + fw(w, F_NA) + 4
    var mean = w[unsafe_offset=fw(w, F_ADV)]
    var total = D64_ZERO
    var across = D64_ZERO
    for b in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i1)):  # the run
        var g = w[unsafe_offset=given + b]
        total = dadd(total, g)
        across = dfma(g, dsub(w[unsafe_offset=fw(w, F_ROWS) + rl_rolled_slot(w, b, a) * fw(w, F_ROW) + at], mean), across)
    w[unsafe_offset=a.i4 + r] = total
    w[unsafe_offset=a.i4 + a.i5 + r] = across


@always_inline
def rl_back_unspread(b: Int, a: QuadArgs, w: RW):
    """RC_BACK_UNSPREAD. Sample b's gradient in its advantage as the rollout holds it, added to its row's: with q = 1 / (s + 10^-8), s the deviation of the
    batch of n, q (g - sum g / n) - q^2 (A - mean) sum g (A - mean) / ((n - 1) s), the sums at i9; or g itself where the batch takes them as they are."""
    var g = w[unsafe_offset=fw(w, a.i8 + LB_COUNTED) + b]
    var slot = rl_rolled_slot(w, b, a)
    if fw(w, F_NORMAL) == 1 and a.i1 > 1:
        var q = w[unsafe_offset=fw(w, F_ADV) + 1]
        var spread = dsub(ddiv(D64_ONE, q), _SPREAD_EPS)
        g = dmul(q, dsub(g, ddiv(w[unsafe_offset=a.i9], dfrom_int(a.i1))))
        if dgt(spread, D64_ZERO):
            var advantage = w[unsafe_offset=fw(w, F_ROWS) + slot * fw(w, F_ROW) + fw(w, F_NO) + fw(w, F_NA) + 4]
            var far = dmul(dmul(q, q), dsub(advantage, w[unsafe_offset=fw(w, F_ADV)]))
            g = dsub(g, ddiv(dmul(far, w[unsafe_offset=a.i9 + 1]), dmul(dfrom_int(a.i1 - 1), spread)))
    _gathered(w, fw(w, a.i8 + LB_ADVANTAGE) + slot, g)


@always_inline
def rl_back_appraise(b: Int, a: QuadArgs, w: RW, own: RW):
    """RC_BACK_APPRAISE. RC_APPRAISE transposed, of its unit i0 + b: back through the network from the gradients in row u's value and log-probability, or,
    for u from i1 on, in the value of observation u - i1 of those at i2; to what was seen and, of an action that is numbers, to it. The adjoints stay in
    sample b's words."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var nd = fw(w, F_ND)
    var lay = a.i8
    var u = a.i0 + b
    var behind = u >= a.i1
    var row = w.unsafe_offset(a.i2 + (u - a.i1) * no if behind else fw(w, F_ROWS) + u * fw(w, F_ROW))
    var scr = rl_sample_words(w, b)
    var at = fw(w, F_PI)
    rl_copied(row, no, scr)
    var y = rl_evaluated(w, at, scr)
    var np = value_place(w)
    var count = np + 1 + (0 if nd > 0 else na)
    for c in range(count):  # the answer's numbers
        own[unsafe_offset=c] = D64_ZERO
    if behind:
        own[unsafe_offset=np] = w[unsafe_offset=fw(w, lay + LB_LAST) + u - a.i1]
    else:
        own[unsafe_offset=np] = w[unsafe_offset=fw(w, lay + LB_VALUE) + u]
        var g = w[unsafe_offset=fw(w, lay + LB_OLD) + u]
        var action = row.unsafe_offset(no)
        if nd > 0:
            var whole = log_total(y, nd)
            var taken = dto_int(action[unsafe_offset=0])
            for c in range(nd):  # the actions
                own[unsafe_offset=c] = dmul(g, dsub(D64_ONE if c == taken else D64_ZERO, dexp(dsub(y[unsafe_offset=c], whole))))
        else:
            for j in range(na):  # the action's numbers
                var width = dexp(y[unsafe_offset=na + 1 + j])
                var z = ddiv(dsub(action[unsafe_offset=j], y[unsafe_offset=j]), width)
                var of_mean = dmul(g, ddiv(z, width))
                own[unsafe_offset=j] = of_mean
                own[unsafe_offset=na + 1 + j] = dmul(g, dsub(dmul(z, z), D64_ONE))
                _gathered(w, fw(w, lay + LB_ACTION) + u * na + j, dneg(of_mean))
    var adj = rl_swept(w, at, scr, own, count)
    var to = fw(w, lay + LB_AFTER) + (u - a.i1) * no if behind else fw(w, lay + LB_SEEN) + u * no
    for j in range(no):  # the observation's numbers
        _gathered(w, to + j, adj[unsafe_offset=j])
