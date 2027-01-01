# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL of a stochastic solver as its column runs it, a leaf: the ints and floats of sde/words.mojo and the arrays' addresses.
Made by sde/sde_entry.mojo; read by sde/run_host.mojo and sde/run_device.mojo."""
from sde.words import SP_D, SP_K, SP_NT, SP_PATHS

#: of a float32 call: every gradient's, and every one whose programs call the library
comptime SdeCall = SdeCallOf[DType.float32]


struct SdeCallOf[W: DType](Movable):
    """The words, and where the caller's arrays and the answers are, in the word W (float32, or a binary64 in 64 bits). `*_there`: a device
    address."""

    var p: List[Int]
    var c: List[Scalar[Self.W]]
    var y0: Int
    var y0_there: Bool
    var args: Int          # args that lie on the device, whose words `c` does not hold: their place is behind it (0: none)
    var ys: Int            # the answer (times, paths, d); 0: made for the run alone
    var given: Int         # the gradient in the answer
    var given_there: Bool
    var y0_bar: Int
    var args_bar: Int
    var there: Bool        # the answers are device memory
    var taken: List[Int32]     # what each path's steps came to
    var rejected: List[Int32]
    var floor: List[Int32]
    var failed: List[Int32]

    def __init__(out self, var p: List[Int], var c: List[Scalar[Self.W]], y0: Int, y0_there: Bool, args: Int):
        var paths = p[SP_PATHS]
        self.p = p^
        self.c = c^
        self.y0 = y0
        self.y0_there = y0_there
        self.args = args
        self.ys = 0
        self.given = 0
        self.given_there = False
        self.y0_bar = 0
        self.args_bar = 0
        self.there = False
        self.taken = List[Int32](length=paths, fill=Int32(0))
        self.rejected = List[Int32](length=paths, fill=Int32(0))
        self.floor = List[Int32](length=paths, fill=Int32(0))
        self.failed = List[Int32](length=paths, fill=Int32(0))

    def answer_words(self) -> Int:
        return self.p[SP_NT] * self.p[SP_PATHS] * self.p[SP_D]

    def state_words(self) -> Int:
        return self.p[SP_PATHS] * self.p[SP_D]

    def args_words(self) -> Int:
        """The words of the args' gradient: a row a path."""
        return self.p[SP_PATHS] * self.p[SP_K]


def sde_ints(p: List[Int]) -> List[Int32]:
    """The call's ints as every column's bodies read them."""
    var words = List[Int32](capacity=len(p))
    for k in range(len(p)):  # admission: the call's ints and its times
        words.append(Int32(p[k]))
    return words^
