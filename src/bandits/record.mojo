# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RECORD A POLICY IS (bandits/words.mojo THE RECORD): its settings on the host, by which the launches are laid out, and a new one. Host; no
state."""
from core.d64_words import dsqrt64, dw
from core.fn_f5_shared import F5IntPtr
from optimize.word_given import word_numbers
from bandits.admit import A_STATE, BD_MOST, bd_given, bd_required, bd_shape
from bandits.words import (
    BANDIT_MAGIC, BH_D, BH_K, BH_KIND, BH_LEN, BH_M, BH_MAGIC, BH_P0, BH_P1, BH_ROUNDS, BH_S, BH_SEED_HIGH, BH_SEED_LOW, BK_COUNT, BdPlaces, F_P0,
    F_ROUND, F_SEED, F_TOLD, F_WAIT, bd_is_linear,
)


struct BdHead(Copyable, Movable):
    """The BH_LEN settings."""

    var numbers: List[Float64]

    def __init__(out self, kind: Int, k: Int, d: Int, s: Int, m: Int):
        self.numbers = List[Float64](length=BH_LEN, fill=0.0)
        self.numbers[BH_MAGIC] = Float64(BANDIT_MAGIC)
        self.numbers[BH_KIND] = Float64(kind)
        self.numbers[BH_K] = Float64(k)
        self.numbers[BH_D] = Float64(d)
        self.numbers[BH_S] = Float64(s)
        self.numbers[BH_M] = Float64(m)

    def __init__(out self, var numbers: List[Float64]):
        self.numbers = numbers^

    def whole(self, field: Int) -> Int:
        return Int(self.numbers[field])

    def kind(self) -> Int:
        return self.whole(BH_KIND)

    def places(self) -> BdPlaces:
        return BdPlaces(self.whole(BH_K), self.whole(BH_D), self.whole(BH_S), self.whole(BH_M))

    def set_seed(mut self, seed: UInt64):
        self.numbers[BH_SEED_LOW] = Float64(Int(seed & 0xFFFF))
        self.numbers[BH_SEED_HIGH] = Float64(Int((seed >> 16) & 0xFFFF))

    def seed(self) -> UInt64:
        return UInt64(self.whole(BH_SEED_LOW)) | (UInt64(self.whole(BH_SEED_HIGH)) << 16)

    def frame(self, at: Int, pending: Int) -> List[UInt64]:
        """The frame of a call over the record at `at`, whose first round comes after `pending` that were asked and not told."""
        var words = self.places().frame(at)
        var told = self.whole(BH_ROUNDS)
        words[F_ROUND] = UInt64(told + pending)
        words[F_WAIT] = UInt64(pending)
        words[F_TOLD] = UInt64(told)
        words[F_SEED] = self.seed()
        for p in range(4):  # small-loop(the parameters)
            words[F_P0 + p] = dw(self.numbers[BH_P0 + p])
        return words^


def bd_head_of(a: F5IntPtr, q: F5IntPtr, where: String) raises -> BdHead:
    """The settings of the record given: BH_LEN numbers, which come home from one on the device (the sizes its words are laid out by)."""
    var refusal = String("TypeError: ") + where + ": state must be a policy of mojolearn.bandits, or the float64 array one holds"
    bd_required(a, A_STATE, "state", where)
    var shape = bd_shape(q, A_STATE)
    if len(shape) != 1 or shape[0] < BH_LEN:
        raise Error(refusal)
    var numbers = word_numbers(bd_given(a, q, A_STATE), 0, BH_LEN)
    var fine = numbers[BH_MAGIC] == Float64(BANDIT_MAGIC) and numbers[BH_KIND] >= 0.0 and numbers[BH_KIND] < Float64(BK_COUNT)
    for k in range(BH_K, BH_ROUNDS):  # small-loop(the sizes)
        fine = fine and numbers[k] >= 0.0 and numbers[k] <= Float64(BD_MOST)
    if not fine or numbers[BH_K] < 1.0:
        raise Error(refusal)
    var head = BdHead(numbers^)
    if head.places().total() != shape[0]:
        raise Error(refusal)
    return head^


def bd_begun(head: BdHead, where: String) raises -> List[Float64]:
    """A record with nothing told: no rounds, and of a linear policy the ridge alone, whose factor's inverse is 1 / sqrt(lambda)."""
    var p = head.places()
    var wide = Float64(p.k) * (Float64(p.wide()) * Float64(p.wide()) + Float64(p.wide()) + Float64(p.d) * Float64(p.wide() + 1))
    if wide + Float64(p.s) * Float64(p.s + 1) + 3.0 * Float64(p.k) + Float64(p.m + BH_LEN) > Float64(BD_MOST):
        raise Error("ValueError: " + where + ": the policy's record passes 2147483647 numbers")
    var numbers = List[Float64](length=p.total(), fill=0.0)
    for k in range(BH_LEN):  # small-loop(the settings)
        numbers[k] = head.numbers[k]
    if not bd_is_linear(head.kind()):
        return numbers^
    var ridge = head.numbers[BH_P1]
    var inverse = Float64(1.0) / dsqrt64(ridge)
    for arm in range(p.k):  # small-loop(the arms' diagonals)
        for j in range(p.d):
            numbers[p.gram() + (arm * p.wide() + j) * p.wide() + j] = ridge
            numbers[p.inverse() + (arm * p.d + j) * p.d + j] = inverse
    for j in range(p.s):  # small-loop(the shared diagonal)
        numbers[p.shared_inverse() + j * p.s + j] = inverse
    return numbers^
