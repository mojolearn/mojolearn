# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FIT KEEPS OF ITS STEPS FOR ITS TRANSPOSE (lane w1446, 2027-01-01; the design: autograd/program_fit_back.mojo's note). A LEAF:
the store and its copies; no session, no graph.

Program.fit's loop has one instance that keeps (autograd/program_runtime.mojo `_train_program_control[.., kept=True]`,
`train_program_kept`): before a step's update it hands each trained tensor's words here, and the step's host numbers. Every other instance
of the loop names nothing of this file.

  a step's block   4 T float32, T the trained numbers of the fit: the weights w, the loss's gradient g, and the optimizer's two moments
                   m and v, each BEFORE the update, one trained tensor behind another in each of the four
  a step's record  the optimizer's step count t the update takes (one-based), its rate, the schedule's epoch (the key of the epoch's
                   order), the first row of the batch in that order and its rows

CARE: `put` is four copies a trained tensor a kept step, `stepped` five appends; nothing of them in a fit that does not keep. State:
none. Unsafe memory operations: the store's address arithmetic (4 bytes a float32), as the fit's own buffers'."""
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_COPY


struct FitKeep(Movable):
    """The store of one kept run (module note). `sizes[j]`: the words of program parameter j where it is trained, else 0; `offsets[j]`:
    where they begin in each of a block's four parts."""
    var store: Int
    var capacity: Int
    var trained: Int
    var sizes: List[Int]
    var offsets: List[Int]
    var t: List[Int]
    var rate: List[Float32]
    var epoch: List[Int]
    var start: List[Int]
    var rows: List[Int]

    def __init__(out self):
        self.store = 0
        self.capacity = 0
        self.trained = 0
        self.sizes = List[Int]()
        self.offsets = List[Int]()
        self.t = List[Int]()
        self.rate = List[Float32]()
        self.epoch = List[Int]()
        self.start = List[Int]()
        self.rows = List[Int]()

    def open[E: Exec](mut self, mut ex: E, var sizes: List[Int], steps: Int) raises:
        """A store for `steps` steps of a fit whose program parameter j trains `sizes[j]` words (0: not trained)."""
        self.offsets = List[Int](length=len(sizes), fill=0)
        self.trained = 0
        for j in range(len(sizes)):  # driver-loop: over the program's parameters, once a kept run
            self.offsets[j] = self.trained
            self.trained += sizes[j]
        self.sizes = sizes^
        self.capacity = steps
        self.store = Int(ex.alloc(max(1, 4 * self.trained * steps)))
        self.clear()

    def clear(mut self):
        """No step kept (the store is written again from its first block)."""
        self.t.clear()
        self.rate.clear()
        self.epoch.clear()
        self.start.clear()
        self.rows.clear()

    def close[E: Exec](mut self, mut ex: E) raises:
        if self.store != 0:
            ex.free(FP(unsafe_from_address=self.store))
        self.store = 0
        self.capacity = 0

    def steps(self) -> Int:
        return len(self.t)

    def at(self, step: Int, part: Int, j: Int) -> FP:
        """Part `part` (0 w, 1 g, 2 m, 3 v) of program parameter j in step `step`'s block."""
        return FP(unsafe_from_address=self.store + 4 * ((4 * step + part) * self.trained + self.offsets[j]))

    def put[E: Exec](mut self, mut ex: E, j: Int, w: FP, g: FP, m: FP, v: FP) raises:
        """Program parameter j's words of the step that is about to be taken (the next `stepped` closes it)."""
        var step = len(self.t)
        if step >= self.capacity:
            raise Error("RuntimeError: Program.fit: a kept run took more steps than its store was opened for (a defect of the fit's "
                        + "transpose, not of the call)")
        var srcs: List[FP] = [w, g, m, v]
        for part in range(4):  # small-loop(a step's four parts)
            var c = Args()
            c.p0 = srcs[part]
            c.p1 = self.at(step, part, j)
            ex.launch[OP_COPY](c, self.sizes[j])

    def stepped(mut self, t: Int, rate: Float32, epoch: Int, start: Int, rows: Int):
        """The step whose tensors `put` took is closed with its host numbers."""
        self.t.append(t)
        self.rate.append(rate)
        self.epoch.append(epoch)
        self.start.append(start)
        self.rows.append(rows)
