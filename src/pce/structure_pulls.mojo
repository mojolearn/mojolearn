# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS IN AN EXPANSION AND IN A JOINT LAW, the two arrays that stand for a model's structure (pce/words.mojo). What made them
(generate_expansion, joint, stats' distributions) takes them on to the distributions' parameters.

AN EXPANSION (`BasisPull`). A polynomial is phi_j = s_j prod_d psi_(i(j)_d), s_j the root of its norm h_j, or 1 of normed ones:
  h_j            what is a function of the coefficients c_jk times s_j alone moves with h_j by the sum over k of c_jk times its gradient
                 in c_jk, over 2 h_j: the values at points and every statistic. fit_quadrature's c_jk are a sum over s_j: the same with
                 the other sign
  a_k, b_k       of the values at points: the adjoint of each variable's recurrence at each point (pce/cells.mojo PC_CHAIN), summed over
                 the points; b_k by its root, r_k = sqrt(b_k)
                 of the skewness and the kurtosis: through the means E psi_i psi_j psi_m, which Gauss' rule of the products' degrees
                 gives: the same adjoint at the rule's nodes, and the rule's own pull (pce/pulls.mojo `gauss_pull`)
                 the other statistics read none
  the law        read by Perc alone, whose draws are points of it
The degrees, the counts and the other whole numbers have none.

A LAW (`joint_law_pull`). With H_i the gradient in point i of a variable at a held probability (joint_inv: the gradient of the point
itself; joint_fwd: less the gradient in the point given), a component (x - loc) / scale = z of weight w, f and F the law's density
and lower tail, f_k and F_k the component's:
  shift          sum H w f_k / f         scale   sum H z w f_k / f        weight   -sum H F_k / f
(of one component w f_k / f is 1). The root L of dependent variables: sum over the points of the gradient in y = L z times z.
Served of distributions that a shift and a scale alone move, and mixtures of them; another is refused in words, as a table is, whose
points have no density.

CARE: once a call; the sums over the points are steps on the call's column, and a few numbers of the structure come home. No state."""
from core.cell_call import CellCall
from core.d64_words import D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dgt, dlt, dmul, dneg, dsqrt, dw
from core.dist_law_words import CW_WEIGHT, DL_MAGIC, LawPart
from core.native_descriptor_abi import NativeDescriptorCall
from pce.cells import (
    PC_CHAIN, PC_CHAIN_POINT, PC_CHAIN_SUM, PC_LAW_SUM, PC_LOWER_SUM, PC_MOMENT, PC_NORM_PULL, PC_OWN_MOMENT, PC_RATIO, PC_RUN, PceCells,
)
from pce.laws import ASK_DENSITY, ASK_TAIL, asked_of
from pce.pulls import _affine, _give_affine, _moves_whole, gauss_pull, pulls_laid
from pce.recurrence import Recurrence
from pce.table_steps import summed
from pce.words import EW_HEAD, JW_HEAD, Basis, Joint, pce_refused


def _zeros(count: Int) -> List[UInt64]:
    return List[UInt64](length=count, fill=D64_ZERO)


def _runs_of(n: Int) -> Int:
    return max((n + PC_RUN - 1) // PC_RUN, 1)


# ---------------------------------------------------------------- an expansion


struct BasisPull(Movable):
    """The gradient in the numbers of an expansion's array."""
    var one: List[UInt64]  # in the a_k, 2 N + 2 a variable
    var two: List[UInt64]  # in the b_k
    var norms: List[UInt64]
    var law: List[UInt64]

    def __init__(out self, basis: Basis):
        self.one = _zeros(len(basis.one))
        self.two = _zeros(len(basis.two))
        self.norms = _zeros(basis.many)
        self.law = _zeros(len(basis.joint.words))

    def words(self, basis: Basis) -> List[UInt64]:
        """The gradient as an array of the expansion's shape (pce/words.mojo AN EXPANSION)."""
        var made = _zeros(EW_HEAD + basis.many * basis.variables)
        made.extend(self.one.copy())
        made.extend(self.two.copy())
        made.extend(self.norms.copy())
        made.extend(self.law.copy())
        return made^

    def take_chain(mut self, basis: Basis, found: List[Float64], wide: Int):
        """`chain_sums` of chains of `wide` degrees, added."""
        var each = 2 * basis.most + 2
        for d in range(basis.variables):  # small-loop(the variables)
            for m in range(1, wide):  # small-loop(the degrees of one variable)
                var at = d * each + m
                self.one[at - 1] = dadd(self.one[at - 1], dw(found[2 * d * wide + m]))
                var root = dsqrt(basis.two[at])
                if dgt(root, D64_ZERO):
                    self.two[at] = dadd(self.two[at], ddiv(dmul(D64_HALF, dw(found[(2 * d + 1) * wide + m])), root))

    def take_norms(mut self, found: List[Float64], less: Bool):
        for j in range(len(self.norms)):  # small-loop(the polynomials: the structure)
            self.norms[j] = dneg(dw(found[j])) if less else dw(found[j])


def chain_sums[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], chain: Int, variables: Int, n: Int, wide: Int) raises -> Int:
    """The sums over the n points of PC_CHAIN's answers, 2 `wide` a variable."""
    var runs = _runs_of(n)
    var rows = 2 * variables * wide
    var first = call.room(rows * runs)
    call.run[PC_CHAIN_SUM](rows * runs, PC_RUN, call.says([UInt64(n), UInt64(2 * wide), UInt64(runs)]), chain, 0, 0, first, 0)
    if runs == 1:
        return first
    var sums = call.room(rows)
    summed[DEVICE](call, first, rows, runs, sums)
    return sums


def chain_points[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], chain: Int, variables: Int, n: Int, wide: Int) raises -> Int:
    """The gradient in the points (D, n) that PC_CHAIN's answers hold."""
    var made = call.room(variables * n)
    call.run[PC_CHAIN_POINT](variables * n, 2 * wide, call.says([UInt64(wide)]), chain, 0, 0, made, 0)
    return made


struct ValueSteps(ImplicitlyCopyable, Movable):
    """The arrays of a pull through the values at points: the chains, their sums, and the gradient in the norms (0 of normed
    polynomials)."""
    var chain: Int
    var sums: Int
    var norms: Int

    def __init__(out self, chain: Int, sums: Int, norms: Int):
        self.chain = chain
        self.sums = sums
        self.norms = norms


def value_steps[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], basis: Basis, p: Int, table: Int, c: Int, g: Int, x: Int, n: Int,
                              outputs: Int) raises -> ValueSteps:
    """From the gradient g (K, n) of the values at the n points x, whose plan with `_runs_of(n)` runs is p; `c` the coefficients, 0 for the
    expansion's own polynomials as the outputs."""
    var chain = call.room(basis.variables * n * 2 * (basis.most + 1))
    var work = 4 * basis.many * (basis.variables + outputs)
    if c == 0:
        call.run[PC_CHAIN, 1](basis.variables * n, 4 * basis.many * basis.variables, p, table, 0, g, chain, x)
    else:
        call.run[PC_CHAIN](basis.variables * n, work, p, table, c, g, chain, x)
    var sums = chain_sums[DEVICE](call, chain, basis.variables, n, basis.most + 1)
    if basis.normed:
        return ValueSteps(chain, sums, 0)
    var runs = _runs_of(n)
    var rows = basis.many if c == 0 else basis.many * outputs
    var first = call.room(rows * runs)
    if c == 0:
        call.run[PC_OWN_MOMENT](rows * runs, 4 * PC_RUN * (basis.variables + 1), p, table, 0, g, first, 0)
    else:
        call.run[PC_MOMENT](rows * runs, 4 * PC_RUN * (basis.variables + 1), p, table, 0, g, first, 0)
    var made = first if runs == 1 else call.room(rows)
    summed[DEVICE](call, first, rows, runs, made)
    var norms = call.room(basis.many)
    if c == 0:
        call.run[PC_NORM_PULL, 2](basis.many, 4, p, made, 0, 0, norms, 0)
    else:
        call.run[PC_NORM_PULL](basis.many, 2 * outputs, p, made, c, 0, norms, 0)
    return ValueSteps(chain, sums, norms)


def value_home[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], basis: Basis, steps: ValueSteps, less: Bool = False) raises -> BasisPull:
    """The gradient of `steps` in the expansion; `less`: the norms' with the other sign. The call is not ended."""
    var pull = BasisPull(basis)
    pull.take_chain(basis, call.home(steps.sums), basis.most + 1)
    if steps.norms != 0:
        pull.take_norms(call.home(steps.norms), less)
    return pull^


def rule_pull[DEVICE: Bool](basis: Basis, nodes: List[Float64], in_nodes: List[Float64], in_weights: List[Float64], mut pull: BasisPull) raises:
    """What the gradients in the nodes and the weights of Gauss' rules of the products' degrees (2 N + 1 places a variable) add in the
    a_k and b_k."""
    var points = 2 * basis.most + 1
    var each = 2 * basis.most + 2
    for d in range(basis.variables):  # driver-loop: over the variables
        var own = basis.points(d)
        var recurrence = Recurrence(each)
        for k in range(each):  # small-loop(the degrees of one variable)
            recurrence.one[k] = basis.one[d * each + k]
            recurrence.two[k] = basis.two[d * each + k]
        var x = List[UInt64](capacity=own)
        var by_x = List[UInt64](capacity=own)
        var by_w = List[UInt64](capacity=own)
        for q in range(own):  # small-loop(the nodes of one rule)
            x.append(dw(nodes[d * points + q]))
            by_x.append(dw(in_nodes[d * points + q]))
            by_w.append(dw(in_weights[d * points + q]))
        var one = _zeros(own)
        var two = _zeros(own)
        gauss_pull[DEVICE](recurrence, x, by_x, by_w, one, two)
        for k in range(own):  # small-loop(as above)
            pull.one[d * each + k] = dadd(pull.one[d * each + k], one[k])
            pull.two[d * each + k] = dadd(pull.two[d * each + k], two[k])


# ---------------------------------------------------------------- a joint law


def joint_served(joint: Joint) raises:
    """The gradient in the numbers of a joint law's array, refused in words where a variable's distribution has none here."""
    for d in range(joint.variables()):  # small-loop(the variables)
        var law = joint.law(d)
        for k in range(len(law.parts)):  # small-loop(a mixture's components)
            if not _moves_whole(law.parts[k]):
                raise pce_refused("no gradient of the points is served in the numbers of variable " + String(d) + "'s distribution: it is of "
                                  + "one with a shift and a scale alone (normal, uniform, exponential, ..), or a mixture of those")


struct LawPull(Movable):
    """The gradient in the words of each variable's law, and in L, row by row (empty of independent variables)."""
    var parts: List[List[UInt64]]
    var lower: List[UInt64]

    def __init__(out self):
        self.parts = List[List[UInt64]]()
        self.lower = List[UInt64]()

    def words(self, joint: Joint) -> List[UInt64]:
        """As an array of the joint law's words."""
        var made = _zeros(JW_HEAD + joint.variables())
        made.extend(self.lower.copy())
        for d in range(len(self.parts)):  # small-loop(the variables)
            made.extend(self.parts[d].copy())
        return made^

    def laid(self, given: List[UInt64], joint: Joint) -> List[UInt64]:
        """As the array `given`: a joint law's, or one distribution's by itself."""
        if joint.dependent():
            return self.words(joint)
        return pulls_laid(given, joint, self.parts)


def _component(words: List[UInt64], part: LawPart) raises -> Joint:
    """One component of a mixture as a law by itself."""
    var own: List[UInt64] = [dw(Float64(DL_MAGIC)), D64_ONE]
    for k in range(part.words()):  # small-loop(the words of a law)
        own.append(words[part.at + k])
    own[2 + CW_WEIGHT] = D64_ONE
    return Joint(own^, String("dist"))


def _signed(found: Float64, less: Bool) raises -> UInt64:
    var word = dneg(dw(found)) if less else dw(found)
    if not dlt(dabs(word), dw(1.0e300)):
        raise pce_refused("the gradient in a distribution's numbers is not finite: a point lies at the end of a distribution's support")
    return word


def joint_law_pull[DEVICE: Bool](mut call: CellCall[PceCells, DEVICE], joint: Joint, x: Int, held: Int, y_grad: Int, z: Int, n: Int,
                                 less: Bool, compute: NativeDescriptorCall) raises -> LawPull:
    """The gradient in the law from `held`, the gradient (D, n) in the points x at held probabilities, and of dependent variables from
    the gradient `y_grad` in L z; `less`: with the other sign. The law is one of `joint_served`. The call is not ended."""
    var variables = joint.variables()
    var runs = _runs_of(n)
    var numbers: List[UInt64] = [UInt64(n), UInt64(runs)]
    var mixed = False
    for d in range(variables):  # small-loop(the variables)
        var law = joint.law(d)
        var by = _affine(joint.laws[d], law.parts[0])
        numbers.append(by[0])
        numbers.append(by[1])
        mixed = mixed or len(law.parts) > 1
    var first = call.room(2 * variables * runs)
    call.run[PC_LAW_SUM](2 * variables * runs, 4 * PC_RUN, call.says(numbers^), held, x, 0, first, 0)
    var sums = first if runs == 1 else call.room(2 * variables)
    summed[DEVICE](call, first, 2 * variables, runs, sums)
    var of_parts = List[Int]()  # by component of the mixtures, one after another, its three sums
    if mixed:
        var density = call.room(variables * n)
        for d in range(variables):  # driver-loop: over the variables
            var row = 8 * d * n
            asked_of[DEVICE](joint, d, call.place(x) + row, call.place(density) + row, n, ASK_DENSITY, compute)
        var ones = call.says(List[UInt64](length=variables * n, fill=D64_ONE))
        var over = call.room(variables * n)
        call.run[PC_RATIO](variables * n, 4, 0, held, ones, density, over, 0)
        for d in range(variables):  # driver-loop: over the variables
            var law = joint.law(d)
            for k in range(len(law.parts) if len(law.parts) > 1 else 0):  # driver-loop: over a mixture's components
                var alone = _component(joint.laws[d], law.parts[k])
                var own_density = call.room(n)
                var own_tail = call.room(n)
                var at = call.place(x) + 8 * d * n
                asked_of[DEVICE](alone, 0, at, call.place(own_density), n, ASK_DENSITY, compute)
                asked_of[DEVICE](alone, 0, at, call.place(own_tail), n, ASK_TAIL, compute)
                var by = _affine(joint.laws[d], law.parts[k])
                var p = call.says([UInt64(n), UInt64(runs), UInt64(d * n), by[0], by[1], joint.laws[d][law.parts[k].at + CW_WEIGHT]])
                var some = call.room(3 * runs)
                call.run[PC_LAW_SUM, 1](3 * runs, 6 * PC_RUN, p, over, x, own_density, some, own_tail)
                var three = some if runs == 1 else call.room(3)
                summed[DEVICE](call, some, 3, runs, three)
                of_parts.append(three)
    var in_lower = 0
    if joint.dependent():
        var some = call.room(variables * variables * runs)
        call.run[PC_LOWER_SUM](variables * variables * runs, 2 * PC_RUN, call.says([UInt64(variables), UInt64(n), UInt64(runs)]), y_grad, z, 0,
                               some, 0)
        in_lower = some if runs == 1 else call.room(variables * variables)
        summed[DEVICE](call, some, variables * variables, runs, in_lower)
    var made = LawPull()
    var plain = call.home(sums)
    var mixtures = call.homes(of_parts) if mixed else List[List[Float64]]()
    var next = 0
    for d in range(variables):  # driver-loop: over the variables
        var law = joint.law(d)
        var pull = _zeros(len(joint.laws[d]))
        if len(law.parts) == 1:
            _give_affine(law.parts[0], _signed(plain[2 * d], less), _signed(plain[2 * d + 1], less), pull)
        else:
            for k in range(len(law.parts)):  # driver-loop: over a mixture's components
                _give_affine(law.parts[k], _signed(mixtures[next][0], less), _signed(mixtures[next][1], less), pull)
                pull[law.parts[k].at + CW_WEIGHT] = _signed(mixtures[next][2], less)
                next += 1
        made.parts.append(pull^)
    if in_lower != 0:
        var found = call.home(in_lower)
        for k in range(variables * variables):  # small-loop(the variables' pairs)
            made.lower.append(_signed(found[k], less))
    return made^
