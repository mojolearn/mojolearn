# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""minimize's options return_all: the point after every iteration (scipy's allvecs), for Nelder-Mead (the family table's
operation 4) and BFGS, CG, Newton-CG, Powell, dogleg, trust-ncg, trust-krylov and trust-exact (operation 5).

HOW. A solve is a fixed chain of iterations, and the point it answers when maxiter stops it after k of them is its k-th
point. So once the solve has said how many iterations it took, the same operation runs on that many copies of the problem,
copy k stopped after k iterations (MW_EACH; Nelder-Mead counts its first simplex as one, as scipy does), side by side: a device
thread each on a GPU, the host's workers on the CPU. The methods' bodies keep no record, and a call that does not ask for the
points pays nothing. The last copy is the solve itself, so its point is x, word for word. A record kept by the bodies would cost every solve a branch an iteration and an output
sized by maxiter, which is known before the solve where the iterations are not.

(An objective whose program calls the library is solved in rounds, which save its point at every iteration: lane w1264,
optimize/asked_methods_run.mojo `KeptIterates`.)

A range of copies at a time where all of them would not fit (OPT_WS_WORDS). No state."""
from core.fn_f5_shared import f5_lent
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.result_store import ResultArray
from optimize.fn_shared import opt_put
from optimize.words import (
    MW_BATCH, MW_EACH, MW_LEN, MW_MAXITER, MW_N, MW_SA, MW_SB, MW_SX0, OPT_OP_MIN_METHOD, OPT_WS_WORDS, OW_LENT, XI_LEN,
)


def opt_one_start(where: String) -> String:
    """The words that refuse return_all for a batch of starts (scipy has none)."""
    return ("ValueError: " + where + ": options['return_all']=True answers the points of one solve: give x0 as one point, "
            + "(n,), not a batch")


def opt_iterates(table: NativeDescriptorCall, operation: Int, x0: Int, a: Int, b: Int, block: Int, ints: List[Int],
                 floats: List[Float64], first: List[Float32], start: Int, matrix: Bool, steps: Int,
                 least: Int) raises -> ResultArray:
    """The field allvecs, (steps + 1, n): `first`, then the point after each of the `steps` steps of a solve, which
    `least` as maxiter stops after the first (1; for Nelder-Mead 2: it counts its first simplex). The solve is of the one
    problem that `ints` and `floats` (its own request's) describe. x0, a, b, block: its addresses; `matrix`: the method
    answers an n x n matrix, which begins as the caller's at `start` (0: none)."""
    var n = ints[MW_N]
    var points = first.copy()
    var square = n * n if matrix else 1
    var room = max(1, OPT_WS_WORDS // (2 * n + XI_LEN + square))
    var plan = ints.copy()
    plan[MW_SX0] = 0
    plan[MW_SA] = 0
    plan[MW_SB] = 0
    plan[MW_EACH] = 1
    if len(plan) > MW_LEN:  # (what the call was lent is read there again; the answers of the copies come home)
        plan[MW_LEN + OW_LENT] &= 7
    var given = f5_lent[DType.float32](start, n * n)
    var done = 0
    while done < steps:  # driver-loop: over the ranges of the copies
        var count = min(room, steps - done)
        plan[MW_BATCH] = count
        plan[MW_MAXITER] = done + least
        var x = List[Float32](length=count * n, fill=Float32(0))
        var g = List[Float32](length=count * n, fill=Float32(0))
        var info = List[Float32](length=count * XI_LEN, fill=Float32(0))  # (operation 4's rows are shorter)
        var addresses: List[Int] = [x0, a, b, Int(x.unsafe_ptr()), Int(g.unsafe_ptr()), Int(info.unsafe_ptr()), block]
        var square_words = List[Float32]()
        if operation == OPT_OP_MIN_METHOD:
            if start != 0:
                square_words.reserve(count * square)
                for _ in range(count):  # admission: the caller's start, one copy a problem
                    square_words.extend(Span(given))
            else:
                square_words.resize(count * square if matrix else 1, Float32(0))
            addresses.append(Int(square_words.unsafe_ptr()))
        _ = native_descriptor_call(table, operation, addresses, plan, floats)
        _ = len(g)
        _ = len(info)
        _ = len(square_words)
        points.extend(x^)
        done += count
    var shape: List[Int] = [steps + 1, n]
    return opt_put("allvecs", points, 0, shape)
