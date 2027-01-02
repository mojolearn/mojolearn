# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF ONE CALL of kinetics.simulate_network, a leaf: the call's ints (NP_*, then the tables they place), its float block (NF_*, the lengths
between the times, a caller's program, the rates), a path's ints (NI_*) and where a path's floats are (`NetPlace`). Written by
sde/network_entry.mojo, read by the bodies on every column."""
from usermodel.arith import UF32P

comptime IPtr = MutPointer[Int32, MutAnyOrigin]

# ---------------------------------------------------------------- the call's ints
comptime NP_S = 0            # the species
comptime NP_R = 1            # the reactions
comptime NP_P = 2            # the rates' numbers
comptime NP_WIDE = 3         # the numbers a reaction has of them (1 or 3; a program's own are not dealt to reactions: 0)
comptime NP_NT = 4           # the times of ts
comptime NP_PATHS = 5
comptime NP_SCORE = 6        # 1: the score is added up
comptime NP_PLAN = 7         # a caller's propensities: their plan's first word in the float block
comptime NP_SLOTS = 8        # the words one evaluation of it holds
comptime NP_RATES = 9        # the rates' first word in the float block
comptime NP_FIXED = 10       # tau-leaping: 1 where the caller gave tau
comptime NP_SEED_LO = 11     # the seed's two words, as int32 bits
comptime NP_SEED_HI = 12
comptime NP_MOST = 13        # max_steps
comptime NP_LAUNCH = 14      # the turns one launch takes of a path
# the tables, each at the int this word holds
comptime NP_LAW = 15         # R: each reaction's law (LAW_*)
comptime NP_READS = 16       # R: the species a law that is not mass action reads
comptime NP_IN_PTR = 17      # R + 1, then the species a reaction takes and how many of each
comptime NP_IN_AT = 18
comptime NP_IN_MANY = 19
comptime NP_BY_PTR = 20      # R + 1, then the species a reaction changes and by how many
comptime NP_BY_AT = 21
comptime NP_BY_MANY = 22
comptime NP_OF_PTR = 23      # S + 1, then the reactions that change a species and by how many
comptime NP_OF_AT = 24
comptime NP_OF_MANY = 25
comptime NP_NEXT_PTR = 26    # R + 1, then the reactions whose propensity reads what a reaction changes (none under a caller's program)
comptime NP_NEXT_AT = 27
comptime NP_ORDER = 28       # S: the highest order of a reaction that reads the species (0: none does)
comptime NP_COPIES = 29      # S: how many of it that reaction takes; -1 less that where a Hill law reads it too
comptime NP_STRIDE = 30      # the floats between two paths' first counts (S; 0: every path begins at the same ones)
comptime NP_HEAD = 31

# ---------------------------------------------------------------- the float block's head; behind it NP_NT - 1 lengths between the times
comptime NF_EPSILON = 0
comptime NF_TAU = 1
comptime NF_HEAD = 2

# ---------------------------------------------------------------- the laws of a rate
comptime LAW_MASS = 0        # k x (x - 1) .. for each copy taken
comptime LAW_MENTEN = 1      # V x / (K + x)
comptime LAW_HILL = 2        # V x^n / (K^n + x^n)

# ---------------------------------------------------------------- the methods
comptime SSA_DIRECT = 0
comptime SSA_NEXT = 1
comptime SSA_LEAP = 2

# ---------------------------------------------------------------- a path's ints; behind them S counts, S counts tried (leaps) and R firings
comptime NI_STATE = 0
comptime NI_AT = 1           # the next time of ts to answer
comptime NI_TAKEN = 2        # the reactions fired, or the leaps taken
comptime NI_FIRED = 3        # what the propensities have to be made again for: a reaction, FIRED_ALL, or FIRED_NONE
comptime NI_EXACT = 4        # leaps: the single reactions still to be taken
comptime NI_DRAWN = 5        # the blocks of the direct method's stream read so far
comptime NI_LEAPS = 6        # the rows of Poisson numbers drawn so far
comptime NI_PENDING = 7      # 1: a waiting time was drawn and has not run out
comptime NI_HEAD = 8

comptime FIRED_ALL = -1
comptime FIRED_NONE = -2

comptime NET_RUNNING = 0
comptime NET_DONE = 1
comptime NET_BAD_RATE = 2    # a propensity below 0 or not finite
comptime NET_TOO_MANY = 3    # a count above NET_MOST_COUNT
comptime NET_TOO_LONG = 4    # max_steps reached before the last time
comptime NET_BAD_START = 5   # a first count that is no whole number from 0 to NET_MOST_COUNT

#: the largest count a path may hold: float32 has every whole number up to it
comptime NET_MOST_COUNT = 16777216
#: the turns one launch takes of a path: it bounds a launch's time and changes no word of the answer
comptime NET_LAUNCH = 512

#: the streams' purposes (the fourth word of the counter; 1 to 4 are mcrisk/streams.mojo's, 5 sde/brownian.mojo's, 6 sampling's, 8 to 10 vi's)
comptime NET_PURPOSE = UInt32(11)        # waiting times and choices
comptime NET_LEAP_PURPOSE = UInt32(12)   # the Poisson numbers of a leap


@always_inline
def np(spec: IPtr, k: Int) -> Int:
    return Int(spec[unsafe_offset=k])


def net_ints(spec: IPtr) -> Int:
    """A path's ints."""
    return NI_HEAD + 2 * np(spec, NP_S) + np(spec, NP_R)


@fieldwise_init
struct NetPlace(Copyable, Movable):
    """Where one path's floats are."""

    var rate: Int      # R: the propensities
    var total: Int     # their sum
    var left: Int      # the time to the next one of ts
    var wait: Int      # the direct method: the time to the next reaction
    var pick: Int      # and the number that chooses it
    var clock: Int     # R: next reaction: what is left of each one's own time; leaps: the firings
    var score: Int     # P
    var scr: Int       # a program's scratch, twice as long where the score is asked
    var words: Int


@always_inline
def net_place(spec: IPtr) -> NetPlace:
    var reactions = np(spec, NP_R)
    var scored = np(spec, NP_SCORE) != 0
    var total = reactions
    var clock = total + 4
    var score = clock + reactions
    var scr = score + (np(spec, NP_P) if scored else 0)
    return NetPlace(0, total, total + 1, total + 2, total + 3, clock, score, scr, scr + np(spec, NP_SLOTS) * (2 if scored else 1))
