# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A PROBLEM AS ONE ARRAY (manifoldopt/words.mojo MP_*): a manifold, a cost over it and the cost's further numbers, which the Problem of every
language holds and stands for, and which an optimizer's run takes. The cost is its program as it was lowered (usermodel/packing.mojo) with the
numbers that float32 rounded, so no file is read again but that of a program that calls functions of the library, whose plan holds its place. Every word holds a whole number of at most 32 bits, a float64 number two of them, so
a problem written out as numbers (a recorded call's text) loses nothing.

Host; once a call. No state."""
from autograd.program_literals import ProgramLiterals
from core.fn_f5_shared import f5_count, f5_lent
from manifoldopt.manifolds import Factor
from manifoldopt.words import MP_ARGS, MP_FACTORS, MP_HEAD, MP_LITERALS, MP_MAGIC, MP_MAGIC_WORD, MP_PLAN, MP_RANK, MT_WORDS
from usermodel.packing import LITERAL_WORDS, literals_put, literals_taken, number_at, number_put, plan_put, plan_taken


def factor_row(m: Factor) -> List[Int64]:
    """A factor's row of the manifold's table."""
    var row: List[Int64] = [Int64(m.kind), Int64(m.n), Int64(m.p), Int64(m.k), Int64(m.copies), Int64(m.retraction)]
    return row^


def factors_of(table: List[Int64], first: Int, count: Int) -> List[Factor]:
    """The `count` factors whose rows begin at word `first`."""
    var factors = List[Factor]()
    for i in range(count):  # small-loop(the factors)
        var at = first + i * MT_WORDS
        factors.append(Factor(Int(table[at]), Int(table[at + 1]), Int(table[at + 2]), Int(table[at + 3]), Int(table[at + 4]), Int(table[at + 5])))
    return factors^


def is_problem(words: List[Int64]) -> Bool:
    """Whether the words begin as a problem's do."""
    return (len(words) >= MP_HEAD and words[MP_MAGIC] == Int64(MP_MAGIC_WORD) and words[MP_FACTORS] >= 1
            and Int(words[MP_FACTORS]) <= (len(words) - MP_HEAD) // MT_WORDS)


struct MoProblem(Movable):
    """What the array holds. `given`: there is one."""

    var given: Bool
    var factors: List[Factor]
    var plan: List[Float32]
    var literals: ProgramLiterals
    var args: List[Float64]
    var args_shape: List[Int]

    def __init__(out self):
        self.given = False
        self.factors = List[Factor]()
        self.plan = List[Float32]()
        self.literals = ProgramLiterals()
        self.args = List[Float64]()
        self.args_shape = List[Int]()

    def packed(self) -> List[Int64]:
        """The array."""
        var words = List[Int64](length=MP_HEAD, fill=Int64(0))
        words[MP_MAGIC] = Int64(MP_MAGIC_WORD)
        words[MP_FACTORS] = Int64(len(self.factors))
        words[MP_PLAN] = Int64(len(self.plan))
        words[MP_LITERALS] = Int64(len(self.literals.at))
        words[MP_ARGS] = Int64(len(self.args))
        words[MP_RANK] = Int64(len(self.args_shape))
        for i in range(len(self.factors)):  # small-loop(the factors)
            words.extend(factor_row(self.factors[i]))
        for i in range(len(self.args_shape)):  # small-loop(the axes)
            words.append(Int64(self.args_shape[i]))
        for i in range(len(self.args)):  # admission: args' numbers, once a problem
            number_put[DType.int64](words, self.args[i])
        plan_put[DType.int64](words, self.plan)
        literals_put[DType.int64](words, self.literals)
        return words^


def problem_of(address: Int, count: Int, where: String) raises -> MoProblem:
    """The problem that an array of `count` words holds."""
    var words = f5_lent[DType.int64](address, count)
    var made = MoProblem()
    var fine = is_problem(words)
    if fine:
        for k in range(MP_PLAN, MP_HEAD):  # small-loop(the head)
            fine = fine and words[k] >= 0 and words[k] <= Int64(count)
    if fine:
        fine = count == (MP_HEAD + MT_WORDS * Int(words[MP_FACTORS]) + Int(words[MP_RANK]) + 2 * Int(words[MP_ARGS]) + Int(words[MP_PLAN])
                         + LITERAL_WORDS * Int(words[MP_LITERALS]))
    if not fine:
        raise Error("TypeError: " + where + ": problem must be a manifoldopt.Problem, or the array one holds")
    made.given = True
    made.factors = factors_of(words, MP_HEAD, Int(words[MP_FACTORS]))
    var at = MP_HEAD + MT_WORDS * len(made.factors)
    for _ in range(Int(words[MP_RANK])):  # small-loop(the axes)
        made.args_shape.append(Int(words[at]))
        at += 1
    for _ in range(Int(words[MP_ARGS])):  # admission: args' numbers, once a call
        made.args.append(number_at[DType.int64](words, at))
        at += 2
    if len(made.args) > 0 and f5_count(made.args_shape) != len(made.args):
        raise Error("TypeError: " + where + ": problem must be a manifoldopt.Problem, or the array one holds")
    var plan = Int(words[MP_PLAN])
    made.plan = plan_taken[DType.int64](words, at, plan)
    made.literals = literals_taken[DType.int64](words, at + plan, Int(words[MP_LITERALS]))
    return made^
