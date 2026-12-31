# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The few numbers a signal entry makes on the host, written into its RESULT's fields (lane w752b, 2026-12-23): the one
place where the filter designs (signal/filters_fn_entry.mojo) and the samples entry (signal/samples_fn_entry.mojo) turn a
field's address (core/fn_entry_kit.mojo `FnResult.alloc`) into a typed pointer. Everything before it is Lists.

A field made of samples is not written here: the column's run writes it (signal/samples_run.mojo).

CARE: once per field. No state."""
from core.fn_entry_kit import FnF64Ptr, FnResult
from core.host_ran import HOST_RAN_REPORTS
from core.result_array import result_ran_on_cpu
from signal.sig_math import C64


def few_on_cpu(var r: FnResult) -> FnResult:
    """The answer of a function of a few numbers, whose body ran on the CPU (core/host_ran.mojo A FUNCTION OF A FEW NUMBERS), with
    the word that says so to a session's record. Nothing in a CPU library, which runs every call there."""
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(r.fields, "a filter's own few numbers, no array of data")
    return r^


def put_f64(mut r: FnResult, which: Int, values: List[Float64], shape: List[Int]) raises:
    """`values`, as many as `shape` holds, into the float64 field `which`."""
    var dst = FnF64Ptr(unsafe_from_address=r.alloc(which, shape))
    for i in range(len(values)):  # small-loop(a filter's numbers, or the frequencies of a response)
        dst[unsafe_offset=i] = values[i]


def put_i64(mut r: FnResult, which: Int, values: List[Int], shape: List[Int]) raises:
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=r.alloc(which, shape))
    for i in range(len(values)):  # small-loop(counts, lags or places)
        dst[unsafe_offset=i] = Int64(values[i])


def put_vector(mut r: FnResult, which: Int, values: List[Float64]) raises:
    put_f64(r, which, values, [len(values)])


def put_number(mut r: FnResult, which: Int, value: Float64) raises:
    put_f64(r, which, [value], List[Int]())


def put_int(mut r: FnResult, which: Int, value: Int) raises:
    put_i64(r, which, [value], List[Int]())


def put_complex(mut r: FnResult, which: Int, values: List[C64], shape: List[Int]) raises:
    """Into the complex128 field `which`."""
    var words = List[Float64](capacity=2 * len(values))
    for i in range(len(values)):  # small-loop(a filter's numbers)
        words.append(values[i].re)
        words.append(values[i].im)
    put_f64(r, which, words, shape)
