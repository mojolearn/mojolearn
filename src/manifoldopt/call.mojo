# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CALL of mojolearn.manifoldopt as its column runs it, a leaf: the words of manifoldopt/words.mojo, the caller's arrays and where the answers
go. Made by manifoldopt/admit.mojo; read by manifoldopt/host_run.mojo and device_run.mojo."""
from manifoldopt.words import JOB_GRADIENT, JOB_GRADIENT_PULL, JOB_RANDOM, JOB_TAPE, JOB_TAPE_PULL, JOB_HESSIAN_PULL, MO_INPUTS, MO_OUTPUTS
from optimize.points_asked_plan import PointsPlace


struct MoCall(Movable):
    var job: Int
    var spec: List[Int32]
    var num: List[UInt64]
    var problems: Int
    var each: Int              # the units of a problem
    var scratch: Int           # the words of a unit before its registers
    var wide: Int              # the registers
    var work: Int              # the scalar operations a unit is expected to take
    # the arrays: address, numbers, the lent word of core/lent_operand.mojo (bit 0: on the device; the recast bit: in float32)
    var at: List[Int]
    var words: List[Int]
    var lent: List[Int]
    # the answers: float64 arrays, then a solve's three of int32 (0: not asked for)
    var out_at: List[Int]
    var out_words: List[Int]
    var ended: Int
    var iterations: Int
    var evaluations: Int
    var there: Bool            # they are device memory
    var asked: List[PointsPlace]   # a cost that calls functions of the library (one place; none for any other)
    var where: String
    var own_args: List[Float64]    # args' numbers of a call whose problem holds them (`at` is then their address)

    def __init__(out self, job: Int, where: String):
        self.job = job
        self.spec = List[Int32]()
        self.num = List[UInt64]()
        self.problems = 1
        self.each = 1
        self.scratch = 0
        self.wide = 0
        self.work = 1
        self.at = List[Int](length=MO_INPUTS, fill=0)
        self.words = List[Int](length=MO_INPUTS, fill=0)
        self.lent = List[Int](length=MO_INPUTS, fill=0)
        self.out_at = List[Int](length=MO_OUTPUTS, fill=0)
        self.out_words = List[Int](length=MO_OUTPUTS, fill=0)
        self.ended = 0
        self.iterations = 0
        self.evaluations = 0
        self.there = False
        self.asked = List[PointsPlace]()
        self.where = where.copy()
        self.own_args = List[Float64]()

    def units(self) -> Int:
        return self.problems * self.each

    def is_tape(self) -> Bool:
        """No cost is evaluated."""
        return self.job == JOB_TAPE or self.job == JOB_TAPE_PULL or self.job == JOB_RANDOM

    def pulls(self) -> Bool:
        """The answers are written a unit a number (manifoldopt/unit_cells.mojo PULL)."""
        return self.job == JOB_TAPE_PULL or self.job == JOB_GRADIENT_PULL or self.job == JOB_HESSIAN_PULL

    def unit_words(self) -> Int:
        """A unit's words: a pull's registers have tangents."""
        return self.scratch + self.wide * (2 if self.pulls() else 1)
