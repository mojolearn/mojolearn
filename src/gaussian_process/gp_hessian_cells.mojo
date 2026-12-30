# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The second derivatives of a Gaussian process kernel with respect to theta, the log of its free hyperparameters
(lane w1116): d2 k(x_i, x_j) / d theta_p d theta_q of every cell of k(X, X), F x F a cell, theta in the kernel's own
order (gaussian_process/host/gp_theta.mojo DEVIATION 2880). ONE body, `gp_hess_cell`: the host column calls it for the
cells of its rows (host/gp_kernel_eval_host.mojo) and the device kernel for its thread's cell
(gp_kernel_eval.mojo), so every column makes the same operations in the same order. It is a SECOND walk of the
kernel's postfix nodes, made only when the second derivatives are asked; the value walk and the first derivatives'
walk (checks/kernels.mojo, checks/kernel_gradient.mojo) are not touched by it.

THE WALK OF ONE CELL. The nodes are walked once, on the host, into a plan (`gp_hess_plan`): GP_HESS_WORDS int32 words
a node [kind, the stack slot it writes, its first theta entry, its entries, (an operator: the right operand's entries;
a RationalQuadratic: its first free value), its table offset, its table length, its form]. A cell then keeps, in its
own words: the operand stack's values (GP_HESS_STACK), the first derivatives G (F) and the F x F answer H. A leaf writes
its value, its G entries and its own diagonal block of H. The operators, on the operands' blocks A then B (adjacent
in theta's order):

    Sum      the value k1 + k2; G and both blocks unchanged; the cross block 0
    Product  block A times k2, block B times k1, the cross block G1_p G2_q (both ways: H is symmetric), then
             G1 times k2, G2 times k1 and the value k1 k2 (the first derivatives' own order: Product's rule reads the
             operands' values before their product)

THE LEAVES, in the log of each hyperparameter (G the first derivative, the value checks/kernel_gradient.mojo answers):

    ConstantKernel, WhiteKernel   k is linear in the value: H = G = k
    DotProduct (log sigma_0)      k = x . y + sigma_0^2: G = 2 sigma_0^2, H = 2 G
    RBF                           D_f the feature's squared scaled difference (the scaled squared distance itself for
                                  one length scale): G_f = D_f k, H_fg = D_f G_g - 2 [f = g] G_f
    Matern                        r the scaled distance, share_f = D_f / r^2:
                                  H_fg = share_f share_g C - 2 [f = g] G_f, with
                                    nu 0.5   C = k (1 + r) r
                                    nu 1.5   C = 3 exp(-s) s r^2, s = sqrt(3) r
                                    nu 2.5   C = (25 / 3) exp(-s) r^4, s = sqrt(5) r
                                    another  C = 2 nu k r^2 - (2 nu - 2) W, (k, W) core/matern_nu.mojo's cell
                                  (from k = phi(r): H_fg = D_f D_g (phi'' / r^2 - phi' / r^3) + 2 [f = g] D_f phi' / r);
                                  0 at a distance of 0, as G is
    RationalQuadratic             t = d^2 / (2 alpha l^2), share = t / (1 + t), weight = alpha k,
    (log alpha, log l)            m = alpha (share - log(1 + t)), n = 2 alpha share:
                                    H[alpha, alpha] = G_alpha (1 + m) + weight share^2
                                    H[alpha, l]     = m G_l + 2 weight share^2
                                    H[l, l]         = G_l (n - 2 + 2 share)

    ExpSineSquared                gaussian_process/gp_leaf_cells.mojo `gp_expsine_hess_cell` (its note has the
    (log l, log p)                formulas): H[l, l] = G_l (A - 2), H[l, p] = G_p (A - 2),
                                  H[p, p] = G_p (B - 1) - 4 u^2 (c^2 - s^2) k
    PairwiseKernel (log gamma)    `gp_pairwise_hess_cell`: G (1 + u) for the exponential metrics, G (1 - 2 k a) for the
                                  sigmoid, G + n (n - 1) (a + coef0)^(n - 2) a^2 for the polynomial, 0 for a metric
                                  that reads no gamma
    TanimotoKernel, MinMaxKernel  k is linear in the variance: H = G = k

EXPONENTIATION (a node of one operand, k1 ** e, e a setting and no hyperparameter): on the operand's block,
    H_pq <- e k1^(e - 1) H_pq + e (e - 1) k1^(e - 2) G_p G_q,   then G_p <- e k1^(e - 1) G_p and the value k1^e
(the first derivatives' own order and cell, `gp_pow_grad_cell`: they read the operand's value before it is raised);
the second term is left out where e (e - 1) is 0, so no power of a negative exponent is read for it.

Every product is the pinned one and every stored value passes `ftz`, as the kernels' cells do. H is written
symmetric bit for bit: an off-diagonal value is computed once and stored at both places.

EVERY KERNEL OF THE FAMILY IS SERVED (audit w1116a: ExpSineSquared, Exponentiation, PairwiseKernel, TanimotoKernel and
MinMaxKernel were refused in words; each second derivative is a closed form). PAIR, the cell's second compile-time
word, is the LEAF CODE OF THE KERNEL'S PAIRWISE METRIC (lane w1121; it was a Bool, and the cell then chose among the
nine metrics' formulas by the node's code at run time, inside the kernel): -1 for a kernel with no PairwiseKernel,
which holds no metric's formulas at all; the metric's code for one with a PairwiseKernel, which holds that metric's
formulas alone; PK_KIND_COUNT for a kernel holding two PairwiseKernels of DIFFERENT metrics, where one walk cannot
carry two compile-time codes and the node's own code decides, as before. The device launch chooses the word once
(gaussian_process/gp_kernel_eval.mojo); the host column, which has no shader compiler and no kernel-size budget,
keeps the one PK_KIND_COUNT instantiation.

Nothing here imports a GPU module."""
from std.memory import bitcast

from checks.numerics import (
    ftz, identical_div, identical_exp, identical_log1p, identical_mul, identical_sqrt,
)
from core.matern_nu import gp_matern_nu_cell, matern_nu_words_f32
from gaussian_process.gp_fp_items import gp_combine_cell, gp_fp_value, gp_white_cell
from gaussian_process.gp_grad_items import (
    GP_KIND_MATERN, GP_KIND_PROD, GP_KIND_RBF, GP_KIND_SUM, gp_free_count, gp_free_entries, gp_free_first,
)
from gaussian_process.gp_leaf_cells import (
    GP_K_DOT, GP_K_EXPSINE, GP_K_PAIRWISE, GP_K_POW, GP_K_RATQUAD, GP_LEAF_DOT, GP_LEAF_EXPSINE, GP_LEAF_RATQUAD,
    GPPower, gp_expsine_hess_cell, gp_leaf_cell, gp_leaf_code, gp_leaf_grad_cell, gp_leaf_words, gp_matern_nu_grad,
    gp_pairwise_hess_cell, gp_pow_cell, gp_pow_grad_cell, gp_power_of,
)
from kernel_methods.kernel_cells import PK_KIND_COUNT
from gaussian_process.gp_stationary_cells import gp_ls_gradient_value, gp_matern_cell, gp_rbf_cell
from neighbors.impl.distance.detail.distance_cells import l2_unexp_core, sqeuclidean_rows

comptime _P = MutPointer[Float32, MutAnyOrigin]
comptime _IP = MutPointer[Int32, MutAnyOrigin]

#: a node's plan words, and the operand stack a cell keeps (gaussian_process/checks/kernels.mojo GP_MAX_STACK)
comptime GP_HESS_WORDS = 8
comptime GP_HESS_STACK = 4

#: the kinds of checks/kernels.mojo that are not named in gp_grad_items.mojo or gp_leaf_cells.mojo
comptime _K_CONST = 0
comptime _K_WHITE = 1
comptime _K_TANIMOTO = 6
comptime _K_MINMAX = 7

#: a stationary leaf's form: `gp_ls_gradient_value`'s 0 .. 3, then the Matern of a general nu
comptime GP_HESS_RBF = 0
comptime GP_HESS_MATERN_NU = 4


@fieldwise_init
struct GPHessPlan(Movable):
    """What `gp_hess_cell` reads, made once per call."""
    var words: List[Int32]     # GP_HESS_WORDS a node
    var floats: List[Float32]  # the kernel's length-scale table, then one parameter a node
    var par: Int               # the first parameter's place in `floats`
    var nodes: Int
    var free: Int              # F, theta's length
    var general: Bool          # a Matern of a general nu is among the leaves
    # (lane w1121) THE CELL'S `PAIR`: the leaf code of the PairwiseKernel among the leaves, -1 for a kernel with
    # none, and PK_KIND_COUNT where the kernel holds SEVERAL PairwiseKernels of DIFFERENT metrics (one walk cannot
    # carry two compile-time codes: that one keeps the metric's run-time choice, said in the module note). It was a
    # Bool, so every kernel with a PairwiseKernel chose its metric by a run-time code inside the kernel (audit w1116a's
    # Apple first-use risk; AGENTS.md part 6 "A kernel does not choose among many float formulas by a run-time code").
    var pair: Int


def gp_hess_cell_words(free: Int) -> Int:
    """The float32 words a cell keeps beside its answer: G, then the operand stack's values."""
    return free + GP_HESS_STACK


def _stationary_form(kind: Int, nu: Float32) -> Int:
    """`gp_ls_gradient_value`'s form of an RBF or Matern node; GP_HESS_MATERN_NU for a nu with no closed form
    (checks/kernels.mojo `gp_matern_nu_selector`: the three orders by their bits)."""
    if kind == GP_KIND_RBF:
        return GP_HESS_RBF
    var bits = bitcast[DType.uint32](nu)
    if bits == UInt32(0x3F000000):
        return 1
    if bits == UInt32(0x3FC00000):
        return 2
    if bits == UInt32(0x40200000):
        return 3
    return GP_HESS_MATERN_NU


def gp_hess_plan(
    kinds: List[Int32], params: List[Float32], ls_off: List[Int32], ls_len: List[Int32], length_scales: List[Float32],
    free: List[Int32],
) raises -> GPHessPlan:
    """The plan of a kernel's second derivatives, on either column, once per call; refuses in words a kernel whose
    second derivatives are not served and one with no free hyperparameter."""
    var total = gp_free_count(kinds, ls_len, free)
    if total == 0:
        raise Error("ValueError: hessian: the kernel has no free hyperparameter (every bound is \"fixed\"), so it "
                    + "has no second derivative with respect to theta")
    var nodes = len(kinds)
    var words = List[Int32](length=nodes * GP_HESS_WORDS, fill=Int32(0))
    var firsts = List[Int]()
    var counts = List[Int]()
    var sp = 0
    var gi = 0
    var general = False
    var pair = -1  # (lane w1121) the one PairwiseKernel metric of this kernel, or PK_KIND_COUNT for several
    for t in range(nodes):  # driver-loop: over the kernel's nodes (model structure)
        var kind = Int(kinds[t])
        var at = t * GP_HESS_WORDS
        words[at] = Int32(kind)
        if kind == GP_K_POW:
            # Exponentiation: one operand, whose slot and theta entries stay its own (the exponent is the node's
            # parameter, a setting)
            if sp < 1:
                raise Error("gp_hess_plan: node " + String(t) + " is an Exponentiation with no operand")
            words[at + 1] = Int32(sp - 1)
            words[at + 2] = Int32(firsts[len(firsts) - 1])
            words[at + 3] = Int32(counts[len(counts) - 1])
            continue
        if kind == GP_KIND_SUM or kind == GP_KIND_PROD:
            if sp < 2:
                raise Error("gp_hess_plan: node " + String(t) + " is an operator with fewer than two operands")
            var cb = counts.pop()
            _ = firsts.pop()
            var ca = counts.pop()
            var fa = firsts.pop()
            words[at + 1] = Int32(sp - 2)
            words[at + 2] = Int32(fa)
            words[at + 3] = Int32(ca)
            words[at + 4] = Int32(cb)
            firsts.append(fa)
            counts.append(ca + cb)
            sp -= 1
            continue
        if sp >= GP_HESS_STACK:
            raise Error("gp_hess_plan: the kernel's operand stack is deeper than " + String(GP_HESS_STACK))
        var flag = Int(free[t])
        var made = 0
        words[at + 1] = Int32(sp)
        words[at + 2] = Int32(gi)
        words[at + 5] = ls_off[t]
        words[at + 6] = ls_len[t]
        if kind == _K_CONST or kind == _K_WHITE or kind == GP_K_DOT or kind == _K_TANIMOTO or kind == _K_MINMAX:
            made = 1 if flag != 0 else 0
        elif kind == GP_KIND_RBF or kind == GP_KIND_MATERN:
            var form = _stationary_form(kind, params[t])
            general = general or form == GP_HESS_MATERN_NU
            words[at + 7] = Int32(form)
            made = Int(ls_len[t]) if flag != 0 else 0
        elif kind == GP_K_RATQUAD or kind == GP_K_EXPSINE:
            made = gp_free_entries(kind, Int(ls_len[t]), flag)
            words[at + 4] = Int32(gp_free_first(flag))
        elif kind == GP_K_PAIRWISE:
            # its one hyperparameter is gamma (the table's first entry; the two after it are settings); the leaf code
            # of its metric and degree, as the value's and the gradient's walks take it (`gp_leaf_code`)
            if Int(ls_off[t]) + 3 > len(length_scales):
                raise Error("gp_hess_plan: node " + String(t) + " is a PairwiseKernel whose three values are not in the "
                            + "kernel's table")
            made = 1 if flag != 0 else 0
            var code = gp_leaf_code(kind, params[t], gp_power_of(length_scales[Int(ls_off[t]) + 2]))
            words[at + 7] = Int32(code)
            # (lane w1121) the kernel's compile-time metric: this one, or PK_KIND_COUNT once two leaves differ
            if pair < 0:
                pair = Int(code)
            elif pair != Int(code):
                pair = PK_KIND_COUNT
        else:
            raise Error("gp_hess_plan: node " + String(t) + " has the kind " + String(kind)
                        + ", which is no kernel of this family")
        words[at + 3] = Int32(made)
        firsts.append(gi)
        counts.append(made)
        gi += made
        sp += 1
    if sp != 1 or gi != total:
        raise Error("gp_hess_plan: the kernel's nodes leave " + String(sp) + " operands and " + String(gi)
                    + " of " + String(total) + " theta entries")
    var floats = List[Float32](capacity=len(length_scales) + nodes)
    for v in range(len(length_scales)):  # small-loop(the kernel's table)
        floats.append(length_scales[v])
    for t in range(nodes):  # small-loop(the kernel's nodes)
        floats.append(params[t])
    return GPHessPlan(words^, floats^, len(length_scales), nodes, total, general, pair)


@always_inline
def _hess_stationary[NU: Bool](
    x: _P, i: Int, j: Int, d: Int, fl: _P, off: Int, ln: Int, form: Int, nu: Float32, count: Int, g0: Int, work: _P,
    wb: Int, dst: _P, hb: Int, free: Int, sqrt3: Float32, sqrt5: Float32,
) -> Float32:
    """An RBF or Matern leaf: its value (returned), and with `count` free length scales its G entries and its block
    of H. The block's diagonal holds D_f, then share_f, until its own value is written last."""
    var ard = ln > 1 and count > 0
    var acc = Float32(0.0)
    for f in range(d):
        var li = f
        if ln == 1:
            li = 0
        var lv = ftz(fl.unsafe_load(off + li))
        var xv = ftz(identical_div(ftz(x.unsafe_load(i * d + f)), lv))
        var yv = ftz(identical_div(ftz(x.unsafe_load(j * d + f)), lv))
        acc = l2_unexp_core(acc, xv, yv)
        if ard:
            var diff = ftz(xv - yv)
            dst.unsafe_store(hb + (g0 + f) * free + g0 + f, ftz(identical_mul(diff, diff)))
    var d2 = ftz(acc)
    var k = Float32(0.0)
    var w = Float32(0.0)
    if form == GP_HESS_RBF:
        k = gp_rbf_cell[1](d2)[0]
    elif form < GP_HESS_MATERN_NU:
        k = gp_matern_cell[1](d2, form - 1, sqrt3, sqrt5)[0]
    else:
        comptime if NU:
            var pair = gp_matern_nu_cell(d2, matern_nu_words_f32(nu))
            k = pair[0]
            w = pair[1]
    if count == 0:
        return k
    if not ard:
        dst.unsafe_store(hb + g0 * free + g0, d2)
    # C of the module note (0 for the RBF, which reads G instead)
    var r = ftz(identical_sqrt(d2))
    var c = Float32(0.0)
    if form == 1:
        c = ftz(identical_mul(ftz(identical_mul(k, ftz(Float32(1.0) + r))), r))
    elif form == 2:
        var s = ftz(identical_mul(r, sqrt3))
        var e = ftz(identical_exp(-s))
        c = ftz(identical_mul(ftz(identical_mul(ftz(identical_mul(Float32(3.0), e)), s)), d2))
    elif form == 3:
        var s5 = ftz(identical_mul(r, sqrt5))
        var e5 = ftz(identical_exp(-s5))
        var lead = ftz(identical_div(ftz(identical_mul(Float32(25.0), e5)), Float32(3.0)))
        c = ftz(identical_mul(ftz(identical_mul(lead, d2)), d2))
    elif form == GP_HESS_MATERN_NU:
        var twice = ftz(nu + nu)
        c = ftz(ftz(identical_mul(ftz(identical_mul(twice, k)), d2))
                - ftz(identical_mul(ftz(twice - Float32(2.0)), w)))
    var far = d2 > Float32(0.0)
    for f in range(count):
        var at = hb + (g0 + f) * free + g0 + f
        var dd = ftz(dst.unsafe_load(at))
        var g = Float32(0.0)
        if form < GP_HESS_MATERN_NU:
            g = gp_ls_gradient_value(form, dd, d2, k, sqrt3, sqrt5)
        else:
            g = gp_matern_nu_grad(dd, d2, w)
        work.unsafe_store(wb + g0 + f, g)
        if form != GP_HESS_RBF:
            dst.unsafe_store(at, ftz(identical_div(dd, d2)) if far else Float32(0.0))
    for f in range(1, count):
        var sf = dst.unsafe_load(hb + (g0 + f) * free + g0 + f)
        for q in range(f):
            var cross = Float32(0.0)
            if form == GP_HESS_RBF:
                cross = ftz(identical_mul(sf, work.unsafe_load(wb + g0 + q)))
            else:
                var sq = dst.unsafe_load(hb + (g0 + q) * free + g0 + q)
                cross = ftz(identical_mul(ftz(identical_mul(sf, sq)), c))
            dst.unsafe_store(hb + (g0 + f) * free + g0 + q, cross)
            dst.unsafe_store(hb + (g0 + q) * free + g0 + f, cross)
    for f in range(count):
        var at = hb + (g0 + f) * free + g0 + f
        var sf = dst.unsafe_load(at)
        var gf = work.unsafe_load(wb + g0 + f)
        var head = Float32(0.0)
        if form == GP_HESS_RBF:
            head = ftz(identical_mul(sf, gf))
        else:
            head = ftz(identical_mul(ftz(identical_mul(sf, sf)), c))
        dst.unsafe_store(at, ftz(head - ftz(identical_mul(Float32(2.0), gf))))
    return k


@always_inline
def _hess_ratquad(
    x: _P, i: Int, j: Int, d: Int, fl: _P, off: Int, count: Int, first: Int, g0: Int, work: _P, wb: Int, dst: _P,
    hb: Int, free: Int,
) -> Float32:
    """A RationalQuadratic leaf: `count` of its two values free, from the `first`-th."""
    var none = GPPower(0, Float32(0.0), True, False)
    var w = gp_leaf_words[GP_LEAF_RATQUAD](fl.unsafe_offset(off))
    var k = gp_leaf_cell[GP_LEAF_RATQUAD](x, i, x, j, d, w, none)
    if count == 0:
        return k
    var pair = gp_leaf_grad_cell[GP_LEAF_RATQUAD](x, i, x, j, d, w, none, none, k)
    var t = ftz(identical_div(ftz(sqeuclidean_rows(x, i * d, x, j * d, d)), w[1]))
    var share = ftz(identical_div(t, ftz(Float32(1.0) + t)))
    var bend = ftz(identical_mul(ftz(identical_mul(w[0], k)), ftz(identical_mul(share, share))))
    var m = ftz(identical_mul(w[0], ftz(share - ftz(identical_log1p(t)))))
    var n = ftz(identical_mul(ftz(identical_mul(Float32(2.0), w[0])), share))
    var haa = ftz(ftz(identical_mul(pair[0], ftz(Float32(1.0) + m))) + bend)
    var hal = ftz(ftz(identical_mul(m, pair[1])) + ftz(identical_mul(Float32(2.0), bend)))
    var hll = ftz(identical_mul(pair[1], ftz(ftz(n - Float32(2.0)) + ftz(identical_mul(Float32(2.0), share)))))
    var at = hb + g0 * free + g0
    if count == 2:
        work.unsafe_store(wb + g0, pair[0])
        work.unsafe_store(wb + g0 + 1, pair[1])
        dst.unsafe_store(at, haa)
        dst.unsafe_store(at + 1, hal)
        dst.unsafe_store(at + free, hal)
        dst.unsafe_store(at + free + 1, hll)
    elif first == 0:
        work.unsafe_store(wb + g0, pair[0])
        dst.unsafe_store(at, haa)
    else:
        work.unsafe_store(wb + g0, pair[1])
        dst.unsafe_store(at, hll)
    return k


@always_inline
def _hess_expsine(
    x: _P, i: Int, j: Int, d: Int, fl: _P, off: Int, count: Int, first: Int, g0: Int, work: _P, wb: Int, dst: _P,
    hb: Int, free: Int,
) -> Float32:
    """An ExpSineSquared leaf (audit w1116a): `count` of its two values free, from the `first`-th; its block of H by
    gaussian_process/gp_leaf_cells.mojo `gp_expsine_hess_cell`."""
    var none = GPPower(0, Float32(0.0), True, False)
    var w = gp_leaf_words[GP_LEAF_EXPSINE](fl.unsafe_offset(off))
    var k = gp_leaf_cell[GP_LEAF_EXPSINE](x, i, x, j, d, w, none)
    if count == 0:
        return k
    var pair = gp_leaf_grad_cell[GP_LEAF_EXPSINE](x, i, x, j, d, w, none, none, k)
    var h = gp_expsine_hess_cell(x, i, x, j, d, w, k, pair)
    var at = hb + g0 * free + g0
    if count == 2:
        work.unsafe_store(wb + g0, pair[0])
        work.unsafe_store(wb + g0 + 1, pair[1])
        dst.unsafe_store(at, h[0])
        dst.unsafe_store(at + 1, h[1])
        dst.unsafe_store(at + free, h[1])
        dst.unsafe_store(at + free + 1, h[2])
    elif first == 0:
        work.unsafe_store(wb + g0, pair[0])
        dst.unsafe_store(at, h[0])
    else:
        work.unsafe_store(wb + g0, pair[1])
        dst.unsafe_store(at, h[2])
    return k


@always_inline
def _hess_pairwise[PAIR: Int](
    x: _P, i: Int, j: Int, d: Int, fl: _P, off: Int, code: Int, count: Int, g0: Int, work: _P, wb: Int, dst: _P,
    hb: Int, free: Int,
) -> Float32:
    """A PairwiseKernel leaf (audit w1116a): its value, and with gamma free its G entry and its entry of H, by the
    leaf code's own cells. THE METRIC IS A COMPILE-TIME WORD (lane w1121): `PAIR` is this kernel's one metric code
    (`gp_hess_plan`), so the kernel holds that metric's formulas and no run-time choice among the nine (AGENTS.md
    part 6). `PAIR` = PK_KIND_COUNT is the kernel that holds two PairwiseKernels of DIFFERENT metrics: there the
    node's own code decides, as before, and that one kernel carries them all."""
    var degree = fl.unsafe_load(off + 2)
    var power = gp_power_of(degree)
    var less = gp_power_of(degree - Float32(1.0))
    var least = gp_power_of(degree - Float32(2.0))
    var k = Float32(0.0)
    comptime if PAIR < PK_KIND_COUNT:
        var w = gp_leaf_words[PAIR](fl.unsafe_offset(off))
        k = gp_leaf_cell[PAIR](x, i, x, j, d, w, power)
        if count == 1:
            var g = gp_leaf_grad_cell[PAIR](x, i, x, j, d, w, power, less, k)[0]
            work.unsafe_store(wb + g0, g)
            dst.unsafe_store(hb + g0 * free + g0,
                             gp_pairwise_hess_cell[PAIR](x, i, x, j, d, w, power, least, k, g))
    else:
        comptime for c in range(PK_KIND_COUNT):
            if code == c:
                var w = gp_leaf_words[c](fl.unsafe_offset(off))
                k = gp_leaf_cell[c](x, i, x, j, d, w, power)
                if count == 1:
                    var g = gp_leaf_grad_cell[c](x, i, x, j, d, w, power, less, k)[0]
                    work.unsafe_store(wb + g0, g)
                    dst.unsafe_store(hb + g0 * free + g0,
                                     gp_pairwise_hess_cell[c](x, i, x, j, d, w, power, least, k, g))
    return k


@always_inline
def _hess_raise(k: Float32, power: GPPower) -> Float32:
    """k ** power by the Exponentiation's own cell (`gp_pow_cell`: the repeated products of a whole exponent up to
    PK_MAX_INT_DEGREE, else the pinned power)."""
    if power.degree < 0:
        return gp_pow_cell[True](k, power)
    return gp_pow_cell[False](k, power)


@always_inline
def _hess_power(work: _P, wb: Int, dst: _P, hb: Int, free: Int, slot: Int, g0: Int, count: Int, exponent: Float32):
    """Exponentiation of the operand at stack slot `slot`, whose theta entries are `count` from `g0` (the module note,
    audit w1116a): its block of H, then its G entries by the first derivatives' own cell, then its value."""
    var k1 = ftz(work.unsafe_load(wb + free + slot))
    var less = gp_power_of(exponent - Float32(1.0))
    if count > 0:
        var slope = ftz(identical_mul(exponent, _hess_raise(k1, less)))
        var twice = ftz(identical_mul(exponent, ftz(exponent - Float32(1.0))))
        var curve = Float32(0.0)
        if twice != Float32(0.0):
            curve = ftz(identical_mul(twice, _hess_raise(k1, gp_power_of(exponent - Float32(2.0)))))
        for p in range(g0, g0 + count):
            var gp = work.unsafe_load(wb + p)
            for q in range(g0, p + 1):
                var at = hb + p * free + q
                var value = ftz(ftz(identical_mul(slope, dst.unsafe_load(at)))
                                + ftz(identical_mul(curve, ftz(identical_mul(gp, work.unsafe_load(wb + q))))))
                dst.unsafe_store(at, value)
                dst.unsafe_store(hb + q * free + p, value)
        for p in range(g0, g0 + count):
            var inner = work.unsafe_load(wb + p)
            if less.degree < 0:
                work.unsafe_store(wb + p, gp_pow_grad_cell[True](inner, k1, exponent, less))
            else:
                work.unsafe_store(wb + p, gp_pow_grad_cell[False](inner, k1, exponent, less))
    work.unsafe_store(wb + free + slot, _hess_raise(k1, gp_power_of(exponent)))


@always_inline
def _hess_combine(work: _P, wb: Int, dst: _P, hb: Int, free: Int, slot: Int, g0: Int, ca: Int, cb: Int, product: Bool):
    """Sum or Product of the operands at stack slots `slot` and `slot` + 1, whose theta entries are `ca` from `g0`
    and the `cb` after them (the module note)."""
    var k1 = work.unsafe_load(wb + free + slot)
    var k2 = work.unsafe_load(wb + free + slot + 1)
    var b0 = g0 + ca
    if product:
        for p in range(g0, b0):
            for q in range(g0, b0):
                var at = hb + p * free + q
                dst.unsafe_store(at, gp_combine_cell(dst.unsafe_load(at), k2, True))
        for p in range(b0, b0 + cb):
            for q in range(b0, b0 + cb):
                var at = hb + p * free + q
                dst.unsafe_store(at, gp_combine_cell(dst.unsafe_load(at), k1, True))
    for p in range(g0, b0):
        var gp = work.unsafe_load(wb + p)
        for q in range(b0, b0 + cb):
            var cross = Float32(0.0)
            if product:
                cross = gp_combine_cell(gp, work.unsafe_load(wb + q), True)
            dst.unsafe_store(hb + p * free + q, cross)
            dst.unsafe_store(hb + q * free + p, cross)
    if product:
        for p in range(g0, b0):
            work.unsafe_store(wb + p, gp_combine_cell(work.unsafe_load(wb + p), k2, True))
        for q in range(b0, b0 + cb):
            work.unsafe_store(wb + q, gp_combine_cell(work.unsafe_load(wb + q), k1, True))
    work.unsafe_store(wb + free + slot, gp_combine_cell(k1, k2, product))


@always_inline
def gp_hess_cell[NU: Bool, PAIR: Int](
    x: _P, i: Int, j: Int, d: Int, plan: _IP, nodes: Int, fl: _P, par: Int, work: _P, wb: Int, dst: _P, hb: Int,
    free: Int, sqrt3: Float32, sqrt5: Float32,
):
    """The F x F second derivatives of cell (i, j) of k(X, X) into `dst[hb ..]`, row-major; `work[wb ..]` the cell's
    `gp_hess_cell_words(free)` words. NU: the kernel holds a Matern of a general nu (`GPHessPlan.general`). PAIR
    (lane w1121): the leaf code of its PairwiseKernel's METRIC, chosen once per launch (`GPHessPlan.pair`), -1 for a
    kernel with none (which then holds no metric's formulas at all) and PK_KIND_COUNT for one holding two metrics."""
    for t in range(nodes):  # the kernel's nodes: at most checks/kernels.mojo GP_MAX_NODES
        var at = t * GP_HESS_WORDS
        var kind = Int(plan.unsafe_load(at))
        var slot = Int(plan.unsafe_load(at + 1))
        var g0 = Int(plan.unsafe_load(at + 2))
        var count = Int(plan.unsafe_load(at + 3))
        if kind == GP_KIND_SUM or kind == GP_KIND_PROD:
            _hess_combine(work, wb, dst, hb, free, slot, g0, count, Int(plan.unsafe_load(at + 4)), kind == GP_KIND_PROD)
            continue
        var value = Float32(0.0)
        var param = fl.unsafe_load(par + t)
        if kind == GP_K_POW:
            _hess_power(work, wb, dst, hb, free, slot, g0, count, param)
            continue
        var off = Int(plan.unsafe_load(at + 5))
        if kind == GP_KIND_RBF or kind == GP_KIND_MATERN:
            value = _hess_stationary[NU](
                x, i, j, d, fl, off, Int(plan.unsafe_load(at + 6)), Int(plan.unsafe_load(at + 7)), param, count, g0,
                work, wb, dst, hb, free, sqrt3, sqrt5,
            )
        elif kind == GP_K_RATQUAD:
            value = _hess_ratquad(x, i, j, d, fl, off, count, Int(plan.unsafe_load(at + 4)), g0, work, wb, dst, hb, free)
        elif kind == GP_K_EXPSINE:
            value = _hess_expsine(x, i, j, d, fl, off, count, Int(plan.unsafe_load(at + 4)), g0, work, wb, dst, hb, free)
        elif kind == GP_K_PAIRWISE:
            value = Float32(0.0)  # (never left so: the plan sets `pair`, and with it PAIR, for such a node)
            comptime if PAIR >= 0:
                value = _hess_pairwise[PAIR](x, i, j, d, fl, off, Int(plan.unsafe_load(at + 7)), count, g0, work, wb,
                                             dst, hb, free)
        else:
            var g = Float32(0.0)
            var h = Float32(0.0)
            if kind == GP_K_DOT:
                var none = GPPower(0, Float32(0.0), True, False)
                var w = gp_leaf_words[GP_LEAF_DOT](fl.unsafe_offset(off))
                value = gp_leaf_cell[GP_LEAF_DOT](x, i, x, j, d, w, none)
                g = gp_leaf_grad_cell[GP_LEAF_DOT](x, i, x, j, d, w, none, none, value)[0]
                h = ftz(identical_mul(Float32(2.0), g))
            else:
                # ConstantKernel, WhiteKernel, TanimotoKernel, MinMaxKernel: linear in the value (the fingerprint
                # kernels' is the variance times a similarity of the rows alone)
                if kind == _K_CONST:
                    value = ftz(param)
                elif kind == _K_WHITE:
                    value = gp_white_cell(i, j, True, param)
                else:
                    value = gp_fp_value(x, i, x, j, d, kind == _K_MINMAX, param)
                g = value
                h = value
            if count == 1:
                work.unsafe_store(wb + g0, g)
                dst.unsafe_store(hb + g0 * free + g0, h)
        work.unsafe_store(wb + free + slot, value)
