# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LAW GIVEN AS AN ARRAY (out of core/dist_law_entry.mojo, lane w1434, 2027-01-01): the shape of its parameters, its structure's words and
the structure itself (core/dist_law_words.mojo `law_parse`). A leaf beside that entry: sobol_indices reads the distributions of a list
(x_prep/stats_sensitivity_entry.mojo) and compiles none of the objects' methods. No law's body, no state."""
from core.dist_law_words import Law, law_parse
from core.fn_entry_kit import fn_lent
from core.fn_f5_shared import f5_count
from core.tails_plan import TAILS_RANK_MAX

#: the most axes of a law's parameters, and of an object's answer: a method puts one more in front of them (its runs)
comptime LAW_RANK_MAX = TAILS_RANK_MAX - 1


def law_batch(where: String, address: Int, shape: List[Int]) raises -> List[Int]:
    """The shape of the parameters of the law at `address`, an array of `shape`."""
    if address == 0 or len(shape) == 0 or f5_count(shape) == 0:
        raise Error("ValueError: " + where + ": the array is no distribution of mojolearn.stats")
    var batch = List[Int]()
    for d in range(1, len(shape)):  # small-loop(the parameters' axes)
        batch.append(shape[d])
    if len(batch) > LAW_RANK_MAX:
        raise Error("ValueError: " + where + ": the parameters of a distribution have at most " + String(LAW_RANK_MAX) + " axes")
    return batch^


def law_first_words(address: Int, words: Int, count: Int) -> List[UInt64]:
    """A law's words at the first of its `count` parameters, which say its structure, from host memory."""
    var values = fn_lent[DType.uint64](address, words * count)
    var first = List[UInt64](capacity=words)
    for word in range(words):  # small-loop(the law's words)
        first.append(values[word * count])
    return first^


def law_at(where: String, address: Int, shape: List[Int]) raises -> Law:
    """The structure of the law at `address` in host memory, an array of `shape`."""
    var batch = law_batch(where, address, shape)
    var count = f5_count(batch)
    var first = law_first_words(address, shape[0], count)
    return law_parse(where, first, batch^, count)
