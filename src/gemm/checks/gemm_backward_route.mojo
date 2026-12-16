# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ROUTING TABLE OF THE IDENTICAL GEMM BACKWARD, WITHOUT ITS LAUNCHERS: the three backward sabotage switches,
the two side words and the two pure functions that say which contract operation computes `dA` and `dB`, at which
shape, with `dC` on which side (`gemm_backward_a_call`, `gemm_backward_b_call`), plus the banner names.

Moved unchanged out of gemm/checks/gemm_backward.mojo by lane w57-decls (2026-12-13). That file holds the device
launchers (`identical_gemm_backward_*_into`) and so imports gemm/checks/gemm_identical.mojo, the device GEMM kernels.
The host oracle of the transformer backward (transformer/checks/transformer_backward_oracle.mojo) needs only the
table: importing it from here, a library that runs the backward on the host only (the byte LM's host unit) stops
compiling the device kernels. gemm/checks/gemm_backward.mojo imports every name back, so its other importers are
unchanged; the table's derivation, the routing table itself and DEVIATIONS 850 to 852 stay in that file's module
docstring. Words and pure host functions only: this module imports the contract's operation words and nothing that
reaches a device, and it must stay so.
"""

from std.sys.compile import is_defined

from gemm.contract import OP_NN, OP_NT, OP_TN, op_name


# ===========================================================================
# THE SABOTAGE SWITCHES
# ===========================================================================
# OFF in every build that does not name them, exactly as
# `gemm_identical.mojo`'s six are. Each one is a specific way to get the
# ROUTING wrong that a plausible implementation could reach by accident, and
# each exists so the gates named in `IDENTICAL_BACKWARD_PLAN.md` section 5
# can be SHOWN to fail. A gate that has never failed is a gate nobody has
# tested.
#
# None of them touches the arithmetic, because this file has none. They move
# WHICH product is computed, which is the only thing here that can be wrong.
#
# Build with, e.g.:
#     tools/with_identical_mode.sh pixi run mojo run \
#         -D MOJOLEARN_GEMM_SABOTAGE_BWD_UNTRANSPOSED=1 \
#         -I . gemm/checks/gemm_backward_check.mojo
#
#: EVERY backward call is routed as `OP_NN`, i.e. the transpose bookkeeping
#: is dropped and `dA = dC . B` / `dB = A . dC` are computed as written. This
#: is the mistake the whole file exists to prevent, and at a square shape with
#: a symmetric fixture it is the mistake most likely to survive a careless
#: gate: it computes a perfectly plausible matrix of the right size. Only a
#: FINITE-DIFFERENCE check or a non-square shape separates it.
comptime SAB_BWD_UNTRANSPOSED = is_defined[
    "MOJOLEARN_GEMM_SABOTAGE_BWD_UNTRANSPOSED"
]()
#: The `dC` side flag is IGNORED and `dC` is always passed as the left
#: operand. Correct for three of the six calls and wrong for the other three
#: (`OP_TN`'s `dA`, and `dB` for forward `OP_NN` and `OP_TN`), so a gate that
#: exercises only forward `OP_NN`'s `dA` cannot see it.
comptime SAB_BWD_OPERAND_ORDER = is_defined[
    "MOJOLEARN_GEMM_SABOTAGE_BWD_OPERAND_ORDER"
]()
#: The bias gradient reduces the WRONG AXIS: `OP_NT(dC, ones)` at `(m, 1, n)`,
#: which is `sum over j` rather than `sum over i`. At `m == n` it produces a
#: vector of the right length and the wrong contents, so the gate for it must
#: run at `m != n` and must compare VALUES rather than shapes.
comptime SAB_BWD_BIAS_AXIS = is_defined[
    "MOJOLEARN_GEMM_SABOTAGE_BWD_BIAS_AXIS"
]()

comptime ANY_BWD_SABOTAGE = (
    SAB_BWD_UNTRANSPOSED or SAB_BWD_OPERAND_ORDER or SAB_BWD_BIAS_AXIS
)


def gemm_backward_sabotage_name() -> String:
    """Which sabotage this binary compiled with, for a check's banner.

    The twin of `gemm_identical.mojo::gemm_sabotage_name`. A check must print
    BOTH, because a backward binary can carry a forward sabotage as well and a
    banner that names only one of them mislabels the run.
    """
    comptime if SAB_BWD_UNTRANSPOSED:
        return String("BWD_UNTRANSPOSED")
    comptime if SAB_BWD_OPERAND_ORDER:
        return String("BWD_OPERAND_ORDER")
    comptime if SAB_BWD_BIAS_AXIS:
        return String("BWD_BIAS_AXIS")
    return String("none")


# ===========================================================================
# THE ROUTING TABLE'S ONE DOOR
# ===========================================================================
# `gemm_identical.mojo` makes "launch geometry cannot reach the arithmetic" a
# property of the call graph by giving `(L, P)` exactly one producer. The same
# discipline applies here to a different quantity: THE BACKWARD SHAPE HAS
# EXACTLY TWO PRODUCERS, `gemm_backward_a_call` and `gemm_backward_b_call`,
# and every launcher and every sizing helper of gemm/checks/gemm_backward.mojo
# calls one of them. To
# change which product a backward pass computes you would have to edit one of
# two functions, and both are pure, host-side and testable with no device.

#: `dC` is the LEFT operand of the backward call.
comptime BWD_DC_LEFT = 0
#: `dC` is the RIGHT operand of the backward call.
comptime BWD_DC_RIGHT = 1


def gemm_backward_a_call(
    op: Int, m: Int, n: Int, k: Int
) -> Tuple[Int, Int, Int, Int, Int]:
    """`(op', m', n', k', dc_side)` for `dA`, given the FORWARD `(op, m, n, k)`.

    The first row of the routing table (gemm/checks/gemm_backward.mojo's
    module docstring), as a pure function. `op'`
    is one of `OP_NN` / `OP_NT` / `OP_TN`; `(m', n', k')` is the shape the
    call is made at; `dc_side` says whether `dC` goes in the left or the right
    operand slot.

        OP_NN  ->  OP_NT(dC, B) at (m, k, n),  dC LEFT
        OP_NT  ->  OP_NN(dC, B) at (m, k, n),  dC LEFT
        OP_TN  ->  OP_NT(B, dC) at (k, m, n),  dC RIGHT

    **`dA` always has `A`'s shape**, which is `m x k` for `OP_NN` and `OP_NT`
    and `k x m` for `OP_TN`, and each row above returns exactly that as
    `(m', n')`. The derivation and the stride-level check against contract
    section 3 are in `IDENTICAL_BACKWARD_PLAN.md` section 2; the assertion
    that the derivation is right is a GATE, not this docstring.

    **`k'` is `n` in all three rows**, i.e. the contraction of the `dA`
    product is over the OUTPUT width. For a linear layer that is
    `out_features`, so `dA`'s partition is the same order of magnitude as the
    forward's and nothing new happens to the leaf rule. `dB` is where that
    stops being true; see `gemm_backward_b_call`.

    Pure: it reads `op`, `m`, `n`, `k` and nothing else, so the backward call
    at any shape gets a deterministic plan for the same reason the forward
    does (contract 6.1, `choose_gemm_plan`'s own docstring).

    DEVIATION 850, contract sections 0.1, 2 and 3.
    """
    comptime if SAB_BWD_UNTRANSPOSED:
        # SABOTAGE: the transpose bookkeeping dropped. `dA = dC . B` as
        # written, at the shape that happens to typecheck.
        return (OP_NN, m, k, n, BWD_DC_LEFT)
    var bop = OP_NT
    var bm = m
    var bn = k
    var side = BWD_DC_LEFT
    if op == OP_NT:
        bop = OP_NN
    elif op == OP_TN:
        bm = k
        bn = m
        side = BWD_DC_RIGHT
    comptime if SAB_BWD_OPERAND_ORDER:
        # SABOTAGE: the side flag ignored, `dC` always left.
        side = BWD_DC_LEFT
    return (bop, bm, bn, n, side)


def gemm_backward_b_call(
    op: Int, m: Int, n: Int, k: Int
) -> Tuple[Int, Int, Int, Int, Int]:
    """`(op', m', n', k', dc_side)` for `dB`, given the FORWARD `(op, m, n, k)`.

    The second row of the routing table (gemm/checks/gemm_backward.mojo's
    module docstring), as a pure function.

        OP_NN  ->  OP_TN(A, dC) at (k, n, m),  dC RIGHT
        OP_NT  ->  OP_TN(dC, A) at (n, k, m),  dC LEFT
        OP_TN  ->  OP_NN(A, dC) at (k, n, m),  dC RIGHT

    **`dB` always has `B`'s shape**, which is `k x n` for `OP_NN` and `OP_TN`
    and `n x k` for `OP_NT`, and each row returns exactly that as `(m', n')`.

    **`k'` IS `m` IN ALL THREE ROWS, AND THAT IS THE FINDING OF THIS LANE.**
    `m` is the forward's batch dimension, so the weight gradient contracts
    over the tokens. Contract 6.1 forbids the leaf size from depending on `m`
    or `n` precisely because `m` is a batch dimension and the FORWARD must be
    batch invariant; here the batch dimension arrives as `k`, where section 6
    REQUIRES the leaf size to depend on it. Both statements are the contract
    working correctly and together they say:

      - `dB` is bit identical across vendors, launches and plans at a fixed
        token count. That is what this profile promises and it is unaffected.
      - `dB` at 1024 tokens is NOT the same bits as `dB` at 512 tokens
        accumulated twice, and cannot be under any fixed partition, because
        the two are different sums with different partitions. The microbatch
        schedule is therefore part of a training run's numerical
        specification, not an execution detail.

    It also means `k'` is unbounded in a way a forward `k` never is: a forward
    `k` is a layer width, and this one is however many tokens the caller
    passed. `contract_leaf_size` holds `L` at `K_LEAF_MIN = 128` only while
    `k <= 131072`; above that `L = ceil(k / 1024)` and the serial ascending
    chain inside one leaf grows without bound. The forward gate sweep reaches
    `k = 4,000,000` (`gemm_device_check.mojo::check_device_matches_oracle`,
    case `k4M.P1024.cap`), so a token count up to four million is inside the
    range the partition has actually been exercised at. Past that it is not,
    and a gate has to say so rather than a docstring.

    DEVIATION 850, contract sections 0.1, 2, 3, 6 and 6.1.
    """
    comptime if SAB_BWD_UNTRANSPOSED:
        # SABOTAGE: `dB = A . dC` as written.
        return (OP_NN, k, n, m, BWD_DC_RIGHT)
    var bop = OP_TN
    var bm = k
    var bn = n
    var side = BWD_DC_RIGHT
    if op == OP_NT:
        bm = n
        bn = k
        side = BWD_DC_LEFT
    elif op == OP_TN:
        bop = OP_NN
    comptime if SAB_BWD_OPERAND_ORDER:
        side = BWD_DC_LEFT
    return (bop, bm, bn, m, side)


def gemm_backward_call_name(call: Tuple[Int, Int, Int, Int, Int]) -> String:
    """`"NT(dC,W) 64x32x128"`, for a gate's per-case banner.

    `W` is the OTHER forward operand, which is `B` for a `dA` call and `A` for
    a `dB` call. This function cannot tell which, and deliberately does not
    try: the caller knows and the gate prints it.
    """
    var left = String("dC")
    var right = String("W")
    if call[4] == BWD_DC_RIGHT:
        left = String("W")
        right = String("dC")
    return (
        op_name(call[0])
        + "("
        + left
        + ","
        + right
        + ") "
        + String(call[1])
        + "x"
        + String(call[2])
        + "x"
        + String(call[3])
    )
