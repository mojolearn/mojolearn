# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SAVED PROGRAM OF (t, y, *args) AND ITS TANGENT OVER MANY STATES, A THREAD AN ELEMENT (lane S11): what a right-hand side of a large state
is. The program is cut in stages (usermodel/stages.mojo), one launch each over all the states; a tangent's stages are the value's, over the
values of a finished evaluation (usermodel/tangent_element.mojo), so a product J v costs about one evaluation and O(slots) words, and no
entry of J is made.

TWO PLACES FOR VALUES. `values` is written over by every evaluation; `point` keeps the one the tangents are taken at, which a step's Newton
iteration holds while it evaluates elsewhere.

THE SAME VALUE IN EVERY FORM: the launches make the words one thread would but for a sum of more than UM_RUN terms, which is cut in runs by its own
count (usermodel/stages.mojo); a program's large evaluation by the linear operators (operators/steps.mojo `program_steps`) has the same rule.

A PULLBACK (stiff/adjoint.mojo) is one more such program, whose last input is a cotangent: `cotangent` says where it stands.

W, the word of the plan, the states and every value: float32, or float64 in 64 bits (lane S10c).

CARE: the stages are made once a run; an evaluation is its stages' launches and two more, the point's load and the answer. State: none."""
from operators.steps import ST_MEET, ST_STAGE, ST_TERMS
from stiff.cells import Answer, AnswerTangent, LoadEachOf, LoadGroup, LoadPoint, LoadSeed, LoadSharedOf, ProgramPart
from stiff.column import StiffArgsOf, StiffColumn, StiffWords, word_bytes
from usermodel.arith import word_int
from usermodel.stages import UM_RUN, UmStage, um_runs, um_spare, um_stages
from usermodel.words import (
    UH_INST, UH_NINST, UH_OUT, UH_SLOTS, UI_A, UI_B, UI_C, UI_DST, UI_OP, UI_R, UI_SAC, UI_SAR, UI_SBC, UI_SBR, UI_WORDS, UO_REDUCE,
    um_is_binary, um_is_unary,
)


struct StiffProgram[DEVICE: Bool, W: DType = DType.float32](Movable):
    comptime BYTES = word_bytes[Self.W]()
    var n: Int  # the state's components
    var states: Int  # of a point
    var most: Int  # evaluations at once
    var most_tangents: Int
    var slots: Int
    var spare: Int
    var out: Int  # the answer's reference
    var cotangent: Int  # the word a cotangent begins at (0: the program takes none)
    var nargs: Int
    var seeds: Int  # the first of the derivatives that is in args' numbers (-1: none is asked for, and args' tangents stay 0)
    var stages: List[UmStage]
    var plan: Int  # addresses on the column
    var values: Int
    var point: Int
    var tangents: Int
    var sums: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], plan: List[Scalar[Self.W]], args: Int, nargs: Int, n: Int, states: Int, most: Int,
                 most_tangents: Int, cotangent: Bool = False) raises:
        """`most` evaluations of the plan at once over states of n components, and `most_tangents` tangents (0: none is taken) at `states`
        points; `args`: where args' nargs numbers stand on the column."""
        self.n = n
        self.states = states
        self.most = most
        self.most_tangents = most_tangents
        self.slots = word_int(plan[UH_SLOTS])
        self.out = word_int(plan[UH_OUT])
        self.cotangent = 1 + n + nargs if cotangent else 0
        self.nargs = nargs
        self.seeds = -1
        self.stages = um_stages[Self.W](plan, 0)
        self.spare = um_spare(self.stages)
        self.plan = col.put[Self.W](plan)
        self.values = col.room[Self.W](most * self.slots)
        self.point = col.room[Self.W](states * self.slots) if most_tangents > 0 else self.values
        # (an input no launch loads, the time's and args' tangents, keeps the 0 it has here)
        self.tangents = col.room[Self.W](most_tangents * self.slots, True) if most_tangents > 0 else 0
        self.sums = col.room[Self.W](max(most, most_tangents) * self.spare) if self.spare > 0 else 0
        if nargs > 0:
            var g = StiffArgsOf[Self.W](n=nargs, i0=self.slots, i1=1 + n)
            col.word_cells[LoadSharedOf[Self.W]](most * nargs, 1, g, StiffWords(a=self.values, b=args))
            if most_tangents > 0:
                col.word_cells[LoadSharedOf[Self.W]](states * nargs, 1, g, StiffWords(a=self.point, b=args))

    def _run[TANGENT: Bool](self, mut col: StiffColumn[Self.DEVICE], k: Int, values: Int, points: Int) raises:
        """The stages over k evaluations whose inputs stand in `values`, or over k tangents at the values there, tangent v at those of evaluation
        v mod `points`."""
        var own = self.tangents if TANGENT else values
        var ranked = self.most_tangents if TANGENT else self.most
        for s in range(len(self.stages)):  # driver-loop: over the program's stages
            var g = self.stages[s]
            if g.terms == 0:
                col.word_cells[ProgramPart[ST_STAGE, TANGENT, Self.W]](
                    k * g.elements, g.work * (2 if TANGENT else 1),
                    StiffArgsOf[Self.W](n=g.elements, i0=self.slots, i1=self.slots, i2=self.slots, i3=g.first, i4=g.count, i5=0, i6=points),
                    StiffWords(a=own, b=values, c=self.tangents, d=self.plan))
                continue
            var runs = um_runs(g.terms)
            var step = g.elements * runs
            col.word_cells[ProgramPart[ST_TERMS, TANGENT, Self.W]](
                k * step, 2 * min(UM_RUN, g.terms),
                StiffArgsOf[Self.W](n=step, i0=self.slots, i1=step, i2=self.slots, i3=g.first, i4=runs, i5=g.terms, i6=points),
                StiffWords(a=self.sums, b=values, c=self.tangents, d=self.plan))
            var from_ = self.sums
            var used = ranked * step
            while runs > 1:  # driver-loop: over the levels of a long sum
                var terms = runs
                runs = um_runs(terms)
                var to = own + Self.BYTES * g.into if runs == 1 else self.sums + Self.BYTES * used
                var wide = self.slots if runs == 1 else g.elements * runs
                col.word_cells[ProgramPart[ST_MEET, TANGENT, Self.W]](
                    k * g.elements * runs, 2 * min(UM_RUN, terms),
                    StiffArgsOf[Self.W](n=g.elements * runs, i0=self.slots, i1=wide, i2=step, i3=0, i4=runs, i5=terms, i6=points),
                    StiffWords(a=to, b=from_, c=self.tangents, d=self.plan))
                step = g.elements * runs
                used += ranked * step
                from_ = to

    def evaluate(self, mut col: StiffColumn[Self.DEVICE], times: Int, each: Int, y: Int, k: Int, at_point: Bool = False, given: Int = 0,
                 apart: Int = 0) raises:
        """The program at the k states y, the times one for every `each` of them; into `point` where `at_point` says so. `given`: the k
        cotangents of a pullback, of `apart` states again and again (0: each has a state of its own)."""
        var into = self.point if at_point else self.values
        col.word_cells[LoadPoint[Self.W]](k * (1 + self.n), 1, StiffArgsOf[Self.W](n=self.n, i0=self.slots, i1=each, i2=apart if apart > 0 else k),
                                          StiffWords(a=into, b=y, c=times))
        if self.cotangent > 0:
            col.word_cells[LoadEachOf[Self.W]](k * self.n, 1, StiffArgsOf[Self.W](n=self.n, i0=self.slots, i1=self.cotangent),
                                               StiffWords(a=into, b=given))
        self._run[False](col, k, into, self.states)

    def answer[ADD: Bool](self, mut col: StiffColumn[Self.DEVICE], k: Int, scale: Scalar[Self.W], kept: Scalar[Self.W], dst: Int, first: Int = 0,
                          count: Int = 0) raises:
        """dst = scale times the last evaluation's answer (or `kept` dst + that), its numbers first .. first + count - 1 (0: n)."""
        var wide = count if count > 0 else self.n
        col.word_cells[Answer[ADD, Self.W]](k * wide, 2, StiffArgsOf[Self.W](n=wide, i0=self.slots, i1=self.out, i2=first, s0=scale, s1=kept),
                                            StiffWords(a=dst, b=self.values, d=self.plan))

    def push[ADD: Bool](self, mut col: StiffColumn[Self.DEVICE], v: Int, k: Int, scale: Scalar[Self.W], kept: Scalar[Self.W], dst: Int,
                        sloped: Bool = False) raises:
        """dst = scale J v (or `kept` dst + that) for k vectors, J at the point of state (vector mod states). `sloped`: the slope of the last
        evaluation along the k derivatives v of its states, a derivative after a derivative, those from `seeds` on in args' numbers one by
        one, which args' tangents say."""
        col.word_cells[LoadEachOf[Self.W]](k * self.n, 1, StiffArgsOf[Self.W](n=self.n, i0=self.slots, i1=1), StiffWords(a=self.tangents, b=v))
        self._seeded(col, k, self.seeds if sloped else k)
        self._run[True](col, k, self.values if sloped else self.point, self.states)
        col.word_cells[AnswerTangent[ADD, Self.W]](k * self.n, 2, StiffArgsOf[Self.W](n=self.n, i0=self.slots, i1=self.out, s0=scale, s1=kept),
                                                   StiffWords(a=dst, c=self.tangents))

    def _seeded(self, mut col: StiffColumn[Self.DEVICE], k: Int, first: Int) raises:
        """Args' tangents of k vectors: a unit one for each derivative from `first` on, and 0 for all of them where `first` is k. Nothing where no
        derivative is in args: they hold the 0 of their start."""
        if self.seeds >= 0:
            col.word_cells[LoadSeed[Self.W]](k * self.nargs, 1, StiffArgsOf[Self.W](n=self.nargs, i0=self.slots, i1=1 + self.n, i2=first, i3=self.states),
                                             StiffWords(a=self.tangents))

    def second(self, mut col: StiffColumn[Self.DEVICE], v: Int, k: Int) raises:
        """Of a pullback's last evaluation, whose first `states` cotangents are the states' own and whose k others those of their derivatives v: the
        slope of each of those k along its own derivative, left in `tangents` (stiff/adjoint.mojo THE GRADIENT OF THE DERIVATIVES)."""
        col.word_cells[LoadEachOf[Self.W]](k * self.n, 1, StiffArgsOf[Self.W](n=self.n, i0=self.slots, i1=1), StiffWords(a=self.tangents, b=v))
        self._seeded(col, k, self.seeds)
        self._run[True](col, k, self.values + Self.BYTES * self.states * self.slots, k)

    def push_groups(self, mut col: StiffColumn[Self.DEVICE], groups: Int, first: Int, count: Int) raises:
        """The tangents of `count` groups of components from `first` on, each at every state: left in `tangents`, a state after a state within a
        group."""
        var k = count * self.states
        col.word_cells[LoadGroup[Self.W]](k * self.n, 1, StiffArgsOf[Self.W](n=self.n, i0=self.slots, i1=1, i2=first, i3=self.states),
                                          StiffWords(a=self.tangents, p=groups))
        self._seeded(col, k, k)  # (the derivatives' last slope left units there, which a Jacobian in y has not)
        self._run[True](col, k, self.point, self.states)


def program_pointwise(plan: List[Float32], n: Int) -> Bool:
    """Whether component i of the program's answer is made of component i of the state alone (and of t, args and the program's data), read off its
    instructions: every one whose operand follows the state is elementwise over n elements and reads its own element of it. Then its Jacobian is
    diagonal. False is no proof of the contrary: a matrix product with a diagonal table is one the instructions do not show. Once a call."""
    var starts = List[Int]()  # where a value that follows the state begins: each is n words
    starts.append(1)
    var at = word_int(plan[UH_INST])
    for s in range(word_int(plan[UH_NINST])):  # driver-loop: over the program's instructions
        var w = at + s * UI_WORDS
        var op = word_int(plan[w + UI_OP])
        var rows = word_int(plan[w + UI_R])
        var cols = word_int(plan[w + UI_C])
        var follows = False
        for side in range(1 if um_is_unary(op) else 2):  # small-loop(the operands)
            var r = word_int(plan[w + (UI_A if side == 0 else UI_B)])
            if op == UO_REDUCE and side == 1:
                continue  # (a reduction has one operand)
            var found = -1
            for k in range(len(starts)):  # small-loop(the values so far)
                if r >= starts[k] and r < starts[k] + n:
                    found = starts[k]
            if found < 0:
                continue
            if r != found or not (um_is_binary(op) or um_is_unary(op)) or rows * cols != n:
                return False
            var down = word_int(plan[w + (UI_SAR if side == 0 else UI_SBR)])
            var across = word_int(plan[w + (UI_SAC if side == 0 else UI_SBC)])
            if not ((rows == 1 or down == cols) and (cols == 1 or across == 1)):
                return False
            follows = True
        if follows:
            starts.append(word_int(plan[w + UI_DST]))
    var answer = word_int(plan[UH_OUT])
    if answer < 0:
        return True
    for k in range(len(starts)):  # small-loop(the values that follow the state)
        if answer == starts[k]:
            return True
        if answer > starts[k] and answer < starts[k] + n:
            return False
    return True  # (the answer does not follow the state at all)
