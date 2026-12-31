# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A JOINT LAW AND AN EXPANSION AS ARRAYS: what the objects J and Polynomial hold and every function of the family takes.

A JOINT LAW (`Joint`), float64 words: JW_MAGIC, the variables D, whether they depend (0 or 1), the length of each variable's law;
of dependent ones the D x D lower triangular L, row by row; then the laws one after another (core/dist_law_words.mojo THE LAW).
Dependent variables are the Nataf (Gaussian copula) law: x_d = F_d^-1(Phi((L z)_d)) of independent standard normal z, L L^T
the correlation given. One law by itself, the array a distribution of mojolearn.stats holds, is a joint law of one variable.

AN EXPANSION (`Basis`), float64 words: EW_MAGIC, D, the polynomials P, the highest degree of one variable N, whether they are
normed, the length of the joint law; the P x D degrees; for each variable a_0 .. a_(2N+1), then for each b_0 .. b_(2N+1) of its
law's recurrence; the P squared norms h_j of the monic polynomials; the joint law. Polynomial 0 is the constant.

Host side, once a call: these words are the structure of a model, never its data. No state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, ddiv, dgt, dmul, dsqrt, dsub, dv, dw
from core.dist_law_words import DL_MAGIC, Law, law_parse
from core.fn_entry_kit import FnArray, fn_lent
from pce.cells import PL_HEAD

comptime JW_MAGIC = 1297
comptime JW_HEAD = 3
comptime EW_MAGIC = 12970
comptime EW_HEAD = 6
#: the most variables, polynomials and degrees served
comptime PCE_VARIABLES = 4096
comptime PCE_POLYNOMIALS = 1 << 20
comptime PCE_DEGREE = 1000


def pce_refused(text: String) -> Error:
    return Error("ValueError: mojolearn.pce: " + text)


def words_at(x: FnArray) -> List[UInt64]:
    """The 64-bit words of a host array of the request."""
    var lent = fn_lent[DType.uint64](x.address, x.count())
    var words = List[UInt64](capacity=len(lent))
    for k in range(len(lent)):  # small-loop(the words of a structure)
        words.append(lent[k])
    return words^


def _count(words: List[UInt64], at: Int, most: Int) -> Int:
    """The whole number in word `at`, -1 where it is none from 0 to `most`."""
    if at >= len(words):
        return -1
    var v = dv(words[at])
    if not (v >= 0.0 and v <= Float64(most)):
        return -1
    var n = Int(v)
    return n if Float64(n) == v else -1


def _part(words: List[UInt64], at: Int, count: Int) -> List[UInt64]:
    var part = List[UInt64](capacity=max(count, 1))
    for k in range(count):  # small-loop(the words of a structure)
        part.append(words[at + k])
    return part^


struct Joint(Copyable, Movable):
    """A joint law, parsed (module note)."""
    var words: List[UInt64]
    var laws: List[List[UInt64]]
    #: L of dependent variables, row by row; empty of independent ones
    var lower: List[UInt64]

    def __init__(out self, var words: List[UInt64], name: String) raises:
        var wrong = name + " is no joint law of this library: give what pce.J answers, or one distribution of mojolearn.stats"
        self.laws = List[List[UInt64]]()
        self.lower = List[UInt64]()
        if _count(words, 0, 1000000) == DL_MAGIC:
            self.laws.append(words.copy())
            self.words = joint_words(self.laws, self.lower)
            _ = self.law(0)
            return
        var variables = _count(words, 1, PCE_VARIABLES)
        var dependent = _count(words, 2, 1)
        if _count(words, 0, 1000000) != JW_MAGIC or variables < 1 or dependent < 0:
            raise pce_refused(wrong)
        var at = JW_HEAD + variables
        if dependent == 1:
            if len(words) < at + variables * variables:
                raise pce_refused(wrong)
            self.lower = _part(words, at, variables * variables)
            at += variables * variables
        for d in range(variables):  # small-loop(the variables)
            var held = _count(words, JW_HEAD + d, len(words))
            if held < 1 or at + held > len(words):
                raise pce_refused(wrong)
            self.laws.append(_part(words, at, held))
            at += held
        if at != len(words):
            raise pce_refused(wrong)
        self.words = words^

    def variables(self) -> Int:
        return len(self.laws)

    def dependent(self) -> Bool:
        return len(self.lower) > 0

    def law(self, d: Int) raises -> Law:
        """The structure of variable d's law."""
        var shape = List[Int]()
        return law_parse(String("mojolearn.pce"), self.laws[d], shape^, 1)


def joint_words(laws: List[List[UInt64]], lower: List[UInt64]) -> List[UInt64]:
    """The array of a joint law of these."""
    var words: List[UInt64] = [dw(Float64(JW_MAGIC)), dw(Float64(len(laws))), D64_ONE if len(lower) > 0 else D64_ZERO]
    for d in range(len(laws)):  # small-loop(the variables)
        words.append(dw(Float64(len(laws[d]))))
    words.extend(lower.copy())
    for d in range(len(laws)):  # small-loop(the variables)
        words.extend(laws[d].copy())
    return words^


def lower_of(given: List[UInt64], variables: Int) raises -> List[UInt64]:
    """L of a correlation matrix R = L L^T (Cholesky and Banachiewicz, row by row); none of the unit matrix: those variables are
    independent."""
    var lower = List[UInt64](length=variables * variables, fill=D64_ZERO)
    var apart = True
    for i in range(variables):  # small-loop(the variables of a law: a matrix of its structure)
        if dv(given[i * variables + i]) != 1.0:
            raise pce_refused("R is a correlation matrix, with ones on its diagonal")
        for j in range(i + 1):  # small-loop(as above)
            var r = given[i * variables + j]
            if dv(dabs(dsub(r, given[j * variables + i]))) > 1e-12:
                raise pce_refused("R is not symmetric")
            if i != j and dv(r) != 0.0:
                apart = False
            var left = r
            for k in range(j):  # small-loop(as above)
                left = dsub(left, dmul(lower[i * variables + k], lower[j * variables + k]))
            if i == j:
                if not dgt(left, dw(1e-14)):
                    raise pce_refused("R is not positive definite")
                lower[i * variables + i] = dsqrt(left)
            else:
                lower[i * variables + j] = ddiv(left, lower[j * variables + j])
    if apart:
        return List[UInt64]()
    return lower^


struct Basis(Copyable, Movable):
    """An expansion, parsed (module note)."""
    var variables: Int
    var many: Int  # the polynomials
    var most: Int  # the highest degree of one variable
    var normed: Bool
    var degrees: List[Int]  # (P, D)
    var one: List[UInt64]  # a_k, 2 N + 2 a variable
    var two: List[UInt64]  # b_k
    var norms: List[UInt64]  # h_j of the monic polynomials
    var joint: Joint

    def __init__(out self, variables: Int, most: Int, normed: Bool, var degrees: List[Int], var one: List[UInt64],
                 var two: List[UInt64], var norms: List[UInt64], var joint: Joint):
        self.variables = variables
        self.many = len(degrees) // variables
        self.most = most
        self.normed = normed
        self.degrees = degrees^
        self.one = one^
        self.two = two^
        self.norms = norms^
        self.joint = joint^

    def __init__(out self, words: List[UInt64], name: String) raises:
        var wrong = name + " is no expansion of this library: give what pce.generate_expansion answers"
        var variables = _count(words, 1, PCE_VARIABLES)
        var many = _count(words, 2, PCE_POLYNOMIALS)
        var most = _count(words, 3, PCE_DEGREE)
        var normed = _count(words, 4, 1)
        var held = _count(words, 5, len(words))
        var fine = _count(words, 0, 1000000) == EW_MAGIC and variables > 0 and many > 0 and most >= 0 and normed >= 0 and held > 0
        var each = 2 * most + 2
        if not fine or len(words) != EW_HEAD + many * variables + 2 * variables * each + many + held:
            raise pce_refused(wrong)
        self.variables = variables
        self.many = many
        self.most = most
        self.normed = normed == 1
        self.degrees = List[Int](capacity=many * variables)
        var at = EW_HEAD
        for k in range(many * variables):  # small-loop(the degrees: the structure)
            var degree = _count(words, at + k, most)
            if degree < 0 or (k < variables and degree != 0):
                raise pce_refused(wrong)
            self.degrees.append(degree)
        at += many * variables
        self.one = _part(words, at, variables * each)
        at += variables * each
        self.two = _part(words, at, variables * each)
        at += variables * each
        self.norms = _part(words, at, many)
        at += many
        self.joint = Joint(_part(words, at, held), name)
        if self.joint.variables() != variables:
            raise pce_refused(wrong)

    def words(self) -> List[UInt64]:
        """The array of the expansion."""
        var words: List[UInt64] = [
            dw(Float64(EW_MAGIC)), dw(Float64(self.variables)), dw(Float64(self.many)), dw(Float64(self.most)),
            D64_ONE if self.normed else D64_ZERO, dw(Float64(len(self.joint.words))),
        ]
        for k in range(len(self.degrees)):  # small-loop(the degrees: the structure)
            words.append(dw(Float64(self.degrees[k])))
        words.extend(self.one.copy())
        words.extend(self.two.copy())
        words.extend(self.norms.copy())
        words.extend(self.joint.words.copy())
        return words^

    def norm(self, j: Int) -> D64:
        """The mean of the square of polynomial j as it is answered."""
        return D64_ONE if self.normed else self.norms[j]

    def points(self, d: Int) -> Int:
        """The points of the Gauss rule that integrates three of variable d's polynomials: 2 N + 1, or all the points of a law
        with no more."""
        var each = 2 * self.most + 2
        for k in range(1, each):  # small-loop(the degrees of one variable)
            if not dgt(self.two[d * each + k], D64_ZERO):
                return k
        return 2 * self.most + 1

    def plan(self, points: Int, outputs: Int, runs: Int) -> List[UInt64]:
        """The numbers of a step (pce/cells.mojo THE PLAN), without products."""
        var none = List[Int]()
        return self.plan_of(points, outputs, runs, none)

    def plan_of(self, points: Int, outputs: Int, runs: Int, products: List[Int]) -> List[UInt64]:
        """`plan` with the degrees of the products' polynomials."""
        var words = List[UInt64](length=PL_HEAD, fill=UInt64(0))
        words[0] = UInt64(self.variables)
        words[1] = UInt64(self.many)
        words[2] = UInt64(self.most)
        words[3] = UInt64(points)
        words[4] = UInt64(outputs)
        words[5] = UInt64(len(products) // self.variables)
        words[6] = UInt64(runs)
        for k in range(len(self.degrees)):  # small-loop(the degrees: the structure)
            words.append(UInt64(self.degrees[k]))
        for j in range(self.many):  # small-loop(the polynomials: the structure)
            words.append(D64_ONE if self.normed else dsqrt(self.norms[j]))
        var each = 2 * self.most + 2
        for d in range(self.variables):  # small-loop(the variables)
            for k in range(each):  # small-loop(the degrees of one variable)
                words.append(self.one[d * each + k])
            for k in range(each):  # small-loop(as above)
                words.append(dsqrt(self.two[d * each + k]))
        for k in range(len(products)):  # small-loop(the products' degrees: the structure)
            words.append(UInt64(products[k]))
        return words^
