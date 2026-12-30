# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS OF THE PAIR ADJOINT (lane w1110c; AGENTS.md "Where a body lives"): the session operation's code, what a node of it
computes, its metrics and its integer words, moved here unchanged from autograd/pair_adjoint.mojo (whose module note explains
them), so that a rule that writes such a node (spatial/rules_distances.mojo) compiles neither its kernels nor the tape.

State: none. Unsafe memory operations: none."""

comptime OPS_PAIR_ADJOINT = 313
#: what a node computes (ints[0])
comptime PAIR_ADJOINT_ROWS = 0
comptime PAIR_ADJOINT_WEIGHTS = 1
comptime PAIR_ADJOINT_PAIRS = 2
#: the metric (ints[1])
comptime PAIR_CITYBLOCK = 0
comptime PAIR_CHEBYSHEV = 1
comptime PAIR_MINKOWSKI = 2
comptime PAIR_CANBERRA = 3
comptime PAIR_BRAYCURTIS = 4
comptime PAIR_JENSENSHANNON = 5
comptime PAIR_CHI2 = 6
#: how many integer words a node holds
comptime PAIR_ADJOINT_WORDS = 7


def pair_adjoint_words(what: Int, metric: Int, turned: Bool, has_g: Bool, has_p: Bool, has_w: Bool, below: Bool) -> List[Int]:
    """The integer words of one node (autograd/pair_adjoint.mojo, module note)."""
    var words: List[Int] = [
        what, metric, 1 if turned else 0, 1 if has_g else 0, 1 if has_p else 0, 1 if has_w else 0, 1 if below else 0,
    ]
    return words^
