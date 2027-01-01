# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHETHER ROUNDS ARE WHAT THEY SAY: the arms are the policy's, the rewards and the probabilities in their ranges, an advice a probability vector. Counted
where the column runs; the host reads three counts (one for an advice), once a call, and refuses by them before anything is made. No state."""
from core.d64_words import dto_int
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from bandits.words import BC_FOLD, BC_UNSURE, BC_WRONG, bd_runs


def bd_check_room(n: Int) -> Int:
    """The words of the counts of n rounds."""
    return 3 * bd_runs(n) + 3


def bd_check_on[C: WordColumn](mut c: C, n: Int, k: Int, room: Int, shares: Bool, where: String) raises:
    """The frame's rounds: their arms and, where the frame places them, their rewards (`shares`: within [0, 1]) and their propensities."""
    var runs = bd_runs(n)
    var counts = room + 3 * runs
    c.run[BC_WRONG](runs, 0, 0, 4 * (n // max(runs, 1)), QuadArgs(room, runs, 1 if shares else 0))
    c.run[BC_FOLD](3, 0, 0, runs, QuadArgs(counts, room, runs))
    var found = c.take(counts, 3)
    if dto_int(found[0]) > 0:
        raise Error("ValueError: " + where + ": " + String(dto_int(found[0])) + " of the arms are not from 0 to " + String(k - 1))
    if dto_int(found[1]) > 0:
        raise Error("ValueError: " + where + ": " + String(dto_int(found[1])) + " of the rewards are not "
                    + ("from 0 to 1, as this policy's must be" if shares else "finite numbers"))
    if dto_int(found[2]) > 0:
        raise Error("ValueError: " + where + ": " + String(dto_int(found[2])) + " of the probabilities of the arms taken are not above 0 and at most 1")


def bd_unsure_on[C: WordColumn](mut c: C, at: Int, vectors: Int, k: Int, room: Int, name: String, where: String) raises:
    """`vectors` vectors of k numbers at `at` are probabilities; `room`: bd_check_room(vectors) words."""
    var runs = bd_runs(vectors)
    c.run[BC_UNSURE](runs, 0, 0, vectors // max(runs, 1) * k, QuadArgs(room, at, vectors))
    c.run[BC_FOLD](1, 0, 0, runs, QuadArgs(room + runs, room, runs))
    var found = c.take(room + runs, 1)
    if dto_int(found[0]) > 0:
        raise Error("ValueError: " + where + ": " + name + " must hold probabilities over the arms, of the sum 1; " + String(dto_int(found[0]))
                    + " of its rows are none")
