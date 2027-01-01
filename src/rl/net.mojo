# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN AGENT'S NETWORKS: dense towers over one input, written as a plan (usermodel/words.mojo) whose CONSTANTS ARE THE WEIGHTS. In the column the weights lie
behind the plan, where its constants belong, so an evaluation reads them where the optimizer writes them and usermodel/eval.mojo's sweeps are the
networks' forward and backward: no layer, activation or adjoint is written in this family.

A SWEEP BACK LEAVES the adjoint of every value of a sample. The gradient in the weight from input i to output j of a layer is then the sum over the samples
of adjoint(z_j) a_i, and in a bias that of adjoint(z_j): THE LAYERS' TABLE says where a and z lie, LAYER_WORDS integers a layer.

THE WEIGHTS of a layer are (inputs, outputs), row after row, then its biases; layer after layer, tower after tower. Host, once a call; no state."""
from autograd.program_literals import ProgramLiterals
from core.d64_words import dfrom_f32, dfrom_int, ddiv, dmul, dsqrt, dsub, dv, dw
from optimize.program_work import program_work
from randstreams.stream import rs_stream, rs_uniform_at
from rl.words import AC_RELU, RS_INIT
from usermodel.lower import um_widen_plan
from usermodel.packing import plan_begun, plan_ended, plan_instruction
from usermodel.words import UO_ADD, UO_COPY, UO_MATMUL, UO_RELU, UO_TANH

comptime LAYER_WORDS = 5     # the first weight, the inputs, the outputs, the slot of a, the slot of z
comptime LY_FIRST = 0
comptime LY_IN = 1
comptime LY_OUT = 2
comptime LY_A = 3
comptime LY_Z = 4


struct RlHead(Copyable, Movable):
    """A tower: hidden layers of these widths, then `outputs` numbers, held to (-1, 1) by tanh where `squashed`. `free`: no tower, `outputs` weights that
    are answered as they are. `gain`: what the last layer's first weights are multiplied by."""

    var widths: List[Int]
    var outputs: Int
    var squashed: Bool
    var free: Bool
    var gain: Float64

    def __init__(out self, widths: List[Int], outputs: Int, squashed: Bool = False, free: Bool = False, gain: Float64 = 1.0):
        self.widths = widths.copy()
        self.outputs = outputs
        self.squashed = squashed
        self.free = free
        self.gain = gain


struct RlNet(Movable):
    var plan: List[UInt64]
    var layers: List[Int]
    var gains: List[Float64]   # a layer's
    var weights: Int
    var slots: Int             # the values of an evaluation: a sample holds twice as many words
    var work: Int

    def __init__(out self, inputs: Int, heads: List[RlHead], activation: Int):
        var starts = List[Int]()
        var plan = plan_begun([inputs], starts)
        var layers = List[Int]()
        var gains = List[Float64]()
        var outputs = 0
        for h in range(len(heads)):  # small-loop(the towers)
            outputs += heads[h].outputs
        var to = inputs               # the answers stand side by side behind the input
        var at = inputs + outputs
        var p = 0
        var act = UO_RELU if activation == AC_RELU else UO_TANH
        for h in range(len(heads)):  # small-loop(the towers)
            ref head = heads[h]
            var made = head.outputs
            if head.free:
                plan_instruction(plan, UO_COPY, to, -p - 1, 0, 1, made, 0, 0, 1, 0, 0)
                var row: List[Int] = [p, 0, made, 0, to]
                layers.extend(row^)
                gains.append(0.0)
                p += made
                to += made
                continue
            var a = 0
            var wide = inputs
            for l in range(len(head.widths) + 1):  # small-loop(the tower's layers)
                var last = l == len(head.widths)
                var out_wide = made if last else head.widths[l]
                var product = at
                at += out_wide
                var z = to
                if not last or head.squashed:
                    z = at
                    at += out_wide
                plan_instruction(plan, UO_MATMUL, product, a, -p - 1, 1, out_wide, wide, 0, 1, out_wide, 1)
                plan_instruction(plan, UO_ADD, z, product, -(p + wide * out_wide) - 1, 1, out_wide, 0, 0, 1, 0, 1)
                var row: List[Int] = [p, wide, out_wide, a, z]
                layers.extend(row^)
                gains.append(head.gain if last else 1.0)
                p += (wide + 1) * out_wide
                if last:
                    if head.squashed:
                        plan_instruction(plan, UO_TANH, to, z, 0, 1, out_wide, 0, 0, 1, 0, 0)
                else:
                    plan_instruction(plan, act, at, z, 0, 1, out_wide, 0, 0, 1, 0, 0)
                    a = at
                    at += out_wide
                    wide = out_wide
            to += made
        plan_ended(plan, inputs, at, 1, outputs, List[Float32]())
        self.work = program_work(plan)
        self.plan = um_widen_plan(plan, ProgramLiterals())
        self.layers = layers^
        self.gains = gains^
        self.weights = p
        self.slots = at

    def table(self) -> List[UInt64]:
        """The layers' table as words."""
        var words = List[UInt64](capacity=len(self.layers))
        for k in range(len(self.layers)):  # small-loop(the layers)
            words.append(UInt64(self.layers[k]))
        return words^

    def count(self) -> Int:
        return len(self.layers) // LAYER_WORDS

    def begun(self, seed: UInt64, first: Int) -> List[Float64]:
        """The first weights: each uniform in +- gain / sqrt(the layer's inputs), number `first` + its place of the seed's stream RS_INIT; the biases 0."""
        var numbers = List[Float64](length=self.weights, fill=0.0)
        var stream = rs_stream(seed, UInt64(RS_INIT))
        for k in range(self.count()):  # small-loop(the layers)
            var wide = self.layers[k * LAYER_WORDS + LY_IN]
            if wide == 0:
                continue
            var at = self.layers[k * LAYER_WORDS + LY_FIRST]
            var bound = ddiv(dw(self.gains[k]), dsqrt(dfrom_int(wide)))
            for e in range(wide * self.layers[k * LAYER_WORDS + LY_OUT]):  # admission: an agent's first weights, once an agent
                var u = dfrom_f32(rs_uniform_at(stream, UInt64(first + at + e), Float32(0), Float32(1)))
                numbers[at + e] = dv(dmul(bound, dsub(dmul(dw(2.0), u), dw(1.0))))
        return numbers^
