# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The shared pieces of the mcrisk native checks (lane nf-montecarlo, 2026-12-01): failure reporting, tolerance
compares, the word compare of the host and device columns, and an FNV-1a digest. No product code."""
from std.memory import bitcast
from mcrisk.dispatch import mcrisk_check


def mc_fail(suite: String, message: String) raises:
    print("FAIL", suite, message)
    raise Error(suite + ": " + message)


def mc_require(suite: String, ok: Bool, message: String) raises:
    if not ok:
        mc_fail(suite, message)


def mc_close(suite: String, name: String, got: Float64, want: Float64, abs_tol: Float64, rel_tol: Float64) raises:
    var bound = abs_tol + rel_tol * abs(want)
    if not (abs(got - want) <= bound):
        # the measured difference and the bound it broke, on the failure line itself (lane w503, 2026-12-18: the 0.9.1
        # fast gate's report named neither)
        mc_fail(suite, name + ": got " + String(got) + ", want " + String(want) + " (|got - want| "
                + String(abs(got - want)) + " above the bound " + String(bound) + " = abs " + String(abs_tol)
                + " + rel " + String(rel_tol) + " x |want|)")


def mc_same_words(suite: String, name: String, a: List[Float32], b: List[Float32]) raises:
    """Host and device words equal, bit for bit (NaN words included)."""
    if len(a) != len(b):
        mc_fail(suite, name + ": word counts differ")
    for i in range(len(a)):  # small-loop(check words)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            mc_fail(suite, name + ": host and device differ at word " + String(i) + " (" + String(a[i]) + " vs "
                    + String(b[i]) + ")")


def mc_digest(words: List[Float32]) -> UInt64:
    var d = UInt64(1469598103934665603)
    for i in range(len(words)):  # small-loop(check digest): fixture-sized, no product work
        d = (d ^ UInt64(bitcast[DType.uint32](words[i]))) * UInt64(1099511628211)
    return d


def mc_request[NA: Int, NP: Int](operation: Int, a: Array[Int, NA], p: Array[Int, NP], ff: Int, nf: Int) raises:
    """The shape check the door makes of every request (mcrisk/dispatch.mojo `mcrisk_check`), made of a check's own:
    these checks call the table's functions directly, so a request the ABI has since widened was read past its end, on the
    device column only (lane w1206: the lent word lane w913 added)."""
    var pp = Int(p.unsafe_ptr())
    mcrisk_check(operation, Int(a.unsafe_ptr()), NA, pp, NP, ff, nf, pp)
    _ = a
    _ = p


def mc_addr_f(words: List[Float32]) -> Int:
    return Int(words.unsafe_ptr())


def mc_addr_i(words: List[Int32]) -> Int:
    return Int(words.unsafe_ptr())
