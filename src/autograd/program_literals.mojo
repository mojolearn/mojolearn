# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FLOAT64 NUMBERS OF A PROGRAM (audit w763a). A program's float arguments are float32 words: what the Session's own
kernels compute with. A number a caller wrote that float32 does not hold (0.1) is kept beside its word, so that a 64-bit
evaluation of the program (usermodel/lower.mojo `um_widen_plan`: the quadrature functions, solve_bvp) reads the number
itself. A number that float32 holds needs nothing: its word widens to it.

IN A RECORD (autograd/program.mojo `program_words`) they stand behind the last output's shape: their count, then for each
the index of its float word and the bits of the float64. A program without one ends at that shape, word for word what it
was. A CONSTANT TENSOR'S NUMBERS (lane S10c, 2027-01-01) are kept so too where the program's writer had them in float64
(mol/record.mojo): number j of the parameters, counted over all of them, has the index -1 - j, so the indices ascend from the last
constant to the last float word, and a transform that adds parameters behind a program's own moves none.

A LEAF: the lowering of a user model reads a record without compiling the autograd modules."""
from std.memory import bitcast


struct ProgramLiterals(Copyable, Movable):
    """Float words by index, ascending, and the float64 number each was rounded from; below 0 the constants' (module note)."""

    var at: List[Int]
    var value: List[Float64]

    def __init__(out self):
        self.at = List[Int]()
        self.value = List[Float64]()

    def clear(mut self):
        self.at.clear()
        self.value.clear()

    def keep(mut self, at: Int, word: Float32, value: Float64):
        """Word `at` was rounded from `value`: kept when the word is another number (never for a NaN)."""
        if value == value and Float64(word) != value:
            self.at.append(at)
            self.value.append(value)

    def of_floats(self) -> Self:
        """Those of the float words alone: for a program whose constants stand elsewhere than in this one's."""
        var made = Self()
        for k in range(len(self.at)):  # small-loop(the program's numbers)
            if self.at[k] >= 0:
                made.at.append(self.at[k])
                made.value.append(self.value[k])
        return made^

    def put(self, mut xi: List[Int64]):
        """Behind the words of a record; nothing when there are none."""
        if len(self.at) == 0:
            return
        xi.append(Int64(len(self.at)))
        for k in range(len(self.at)):  # small-loop(the program's numbers)
            xi.append(Int64(self.at[k]))
            xi.append(bitcast[DType.int64](self.value[k]))


def program_literals_read(xi: List[Int64], first: Int, xf: List[Float32], constants: Int, what: String) raises -> ProgramLiterals:
    """What stands behind a record that ends at word `first`: nothing, or `put`'s words, checked (the indices ascend
    inside the `constants` numbers of the parameters and the float words `xf`, and each number rounds to its float word; a
    constant's is compared where the parameters are in hand, usermodel/lower.mojo)."""
    var found = ProgramLiterals()
    var n = len(xi)
    if first >= n:
        return found^
    var count = Int(xi[first])
    if count < 1 or count > len(xf) + constants or n - first - 1 != 2 * count:
        raise Error(what + ": the program record holds extra words")
    var last = -constants - 1
    for k in range(count):  # small-loop(the program's numbers)
        var at = Int(xi[first + 1 + 2 * k])
        if at <= last or at >= len(xf):
            raise Error(what + ": the program record holds a number of no float word")
        var value = bitcast[DType.float64](xi[first + 2 + 2 * k])
        if at >= 0 and Float32(value) != xf[at]:
            raise Error(what + ": the program record holds a number that is not its float word's")
        found.at.append(at)
        found.value.append(value)
        last = at
    return found^
