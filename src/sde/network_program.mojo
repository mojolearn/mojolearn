# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A REACTION NETWORK AS A SAVED PROGRAM (usermodel/lower.mojo THE RECORD) of (t, y, rates), which every solver takes as it takes a caller's own:

  propensities   (reactions,)   v, the reactions' rates at the amounts y
  rates          (species,)     N v, the right side of the rate equations: integrate.solve_ivp's fun, the drift of the chemical Langevin equation
  noise          (species reactions,)   N_ir sqrt(v_r), a row a species: sde.sdeint's g with noise_type='general' (D. Gillespie, J. Chem. Phys.
                                113 (2000) 297)

The amounts are real numbers, so mass action is k times the product of the amounts taken, a factor a copy. Every reaction's rate is made side by
side: with z the row (1, species), the k-th factor of every reaction is z times a matrix of 0 and 1, and a 1 where a reaction has no such factor.
So nothing divides by an amount, and the derivative of mass action and of Michaelis and Menten's law at 0 is the mathematical one. A Hill law raises
the two shares x / (x + K) and K / (x + K), which add up to 1: no power of an amount leaves a float32's range (1e10 to the 4th does), and one of them
is at least 1/2, so nothing is divided by 0. A share is raised from 1e-30 on, whose logarithm is finite: at x = 0 the law's slope in x is then 0, which it is
for n > 1 (n = 1 is 'michaelis_menten').

rates: a number a reaction, or three (the constant or the largest rate, K, n) where some law is not mass action. Host, once a call; no state."""
from sde.network import Network
from sde.network_words import LAW_HILL, LAW_MASS, LAW_MENTEN
from usermodel.lower import UmRecord
from usermodel.record_writer import RecordWriter

# the record's operation codes (usermodel/lower.mojo _OPS_*)
comptime _MATMUL = 1
comptime _ADD = 2
comptime _MUL = 4
comptime _DIV = 5
comptime _RELU = 6
comptime _SQRT = 11
comptime _TRANSPOSE = 13
comptime _RESHAPE = 14
comptime _RESHAPE_N = 33
comptime _POW = 65
comptime _MAXIMUM = 67

comptime PROGRAM_PROPENSITIES = 0
comptime PROGRAM_RATES = 1
comptime PROGRAM_NOISE = 2


def _row(n: Network, law: Int, inside: Float32, outside: Float32) -> List[Float32]:
    """A number a reaction: `inside` for those of this law, `outside` for the others."""
    var values = List[Float32](capacity=n.reactions)
    for r in range(n.reactions):  # small-loop(the reactions)
        values.append(inside if n.laws[r] == law else outside)
    return values^


def _read(n: Network, law: Int) -> List[Float32]:
    """(species, reactions): 1 at the species a reaction of this law reads."""
    var cut = List[Float32](length=n.species * n.reactions, fill=Float32(0))
    for r in range(n.reactions):  # small-loop(the reactions)
        if n.laws[r] == law:
            cut[n.reads[r] * n.reactions + r] = Float32(1)
    return cut^


def network_record(n: Network, what: Int) raises -> UmRecord:
    """The record (module note)."""
    var s = n.species
    var m = n.reactions
    var none = List[Int]()
    var w = RecordWriter()
    w.inputs.append(1)
    w.inputs.append(s)
    var single = n.by_mass()
    w.inputs.append(m if single else 3 * m)
    var z = w.node(_RESHAPE, [1], [1, s])
    var turned = 0
    var v: Int
    if single:
        v = w.node(_RESHAPE, [2], [1, m])
    else:  # (a column a number a reaction, turned: its three rows)
        var laid = w.node(_RESHAPE, [2], [m, 3])
        turned = w.node(_TRANSPOSE, [laid], none)
        var first = w.constant(1, 3, [Float32(1), Float32(0), Float32(0)])
        v = w.node(_MATMUL, [first, turned], none)
    # mass action: a factor a copy taken, the k-th of every reaction at once
    var k = 0
    while True:  # driver-loop: over the places of a factor (the model's largest order)
        var cut = List[Float32](length=s * m, fill=Float32(0))
        var ones = List[Float32](length=m, fill=Float32(1))
        var some = False
        var whole = True
        for r in range(m):  # small-loop(the reactions)
            var before = k
            if n.laws[r] == LAW_MASS:
                for i in range(s):  # small-loop(the species)
                    var copies = n.taken[r * s + i]
                    if before < copies:
                        cut[i * m + r] = Float32(1)
                        ones[r] = Float32(0)
                        break
                    before -= copies
            if ones[r] == Float32(0):
                some = True
            else:
                whole = False
        if not some:
            break
        var lay = w.constant(s, m, cut^)
        var part = w.node(_MATMUL, [z, lay], none)
        if not whole:
            var rest = w.constant(1, m, ones^)
            part = w.node(_ADD, [part, rest], none)
        v = w.node(_MUL, [v, part], none)
        k += 1
    if not single:
        var second = w.constant(1, 3, [Float32(0), Float32(1), Float32(0)])
        var half = w.node(_MATMUL, [second, turned], none)
        var has_menten = LAW_MENTEN in n.laws
        var has_hill = LAW_HILL in n.laws
        if has_menten:  # x / (K + x), and 1 / 1 elsewhere
            var lay = w.constant(s, m, _read(n, LAW_MENTEN))
            var x = w.node(_MATMUL, [z, lay], none)
            var others = w.constant(1, m, _row(n, LAW_MENTEN, Float32(0), Float32(1)))
            var mine = w.constant(1, m, _row(n, LAW_MENTEN, Float32(1), Float32(0)))
            var over = w.node(_ADD, [x, others], none)
            var held = w.node(_MUL, [half, mine], none)
            var under = w.node(_ADD, [over, held], none)
            var share = w.node(_DIV, [over, under], none)
            v = w.node(_MUL, [v, share], none)
        if has_hill:  # a^n / (a^n + b^n), a = x / (x + K), b = K / (x + K); and 1 / (1 + 1e-30) elsewhere, which is 1
            var lay = w.constant(s, m, _read(n, LAW_HILL))
            var x = w.node(_MATMUL, [z, lay], none)
            var others = w.constant(1, m, _row(n, LAW_HILL, Float32(0), Float32(1)))
            var mine = w.constant(1, m, _row(n, LAW_HILL, Float32(1), Float32(0)))
            var least = w.constant(1, m, List[Float32](length=m, fill=Float32(1e-30)))
            var third = w.constant(1, 3, [Float32(0), Float32(0), Float32(1)])
            var power = w.node(_MATMUL, [third, turned], none)
            var own = w.node(_MUL, [power, mine], none)
            power = w.node(_ADD, [own, others], none)
            var base = w.node(_ADD, [x, others], none)
            var held = w.node(_MUL, [half, mine], none)
            var both = w.node(_ADD, [base, held], none)
            var over = w.node(_DIV, [base, both], none)
            over = w.node(_MAXIMUM, [over, least], none)
            over = w.node(_POW, [over, power], none)
            held = w.node(_DIV, [held, both], none)
            held = w.node(_MAXIMUM, [held, least], none)
            held = w.node(_POW, [held, power], none)
            var under = w.node(_ADD, [held, over], none)
            var share = w.node(_DIV, [over, under], none)
            v = w.node(_MUL, [v, share], none)
    if what == PROGRAM_PROPENSITIES:
        var answer = w.node(_RESHAPE_N, [v], [0, m])
        return w.finished(answer, m, "mojolearn.kinetics: the network's propensities")
    if what == PROGRAM_RATES:
        var turn = List[Float32](capacity=m * s)
        for r in range(m):  # small-loop(the reactions)
            for i in range(s):  # small-loop(the species)
                turn.append(Float32(n.change(r, i)))
        var by = w.constant(m, s, turn^)
        var sum = w.node(_MATMUL, [v, by], none)
        var answer = w.node(_RESHAPE_N, [sum], [0, s])
        return w.finished(answer, s, "mojolearn.kinetics: the network's rate equations")
    var across = List[Float32](capacity=s * m)
    for i in range(s):  # small-loop(the species)
        for r in range(m):  # small-loop(the reactions)
            across.append(Float32(n.change(r, i)))
    var by = w.constant(s, m, across^)
    # (an amount that the noise took below 0 makes no number of a root)
    var held = w.node(_RELU, [v], none)
    var root = w.node(_SQRT, [held], none)
    var cells = w.node(_MUL, [by, root], none)
    var answer = w.node(_RESHAPE_N, [cells], [0, s * m])
    return w.finished(answer, s * m, "mojolearn.kinetics: the noise of the network's Langevin equation")
