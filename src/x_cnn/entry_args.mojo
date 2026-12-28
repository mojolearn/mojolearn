# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the convolutional operations admit of a request's words, once a call, for the device image
(x_cnn/entry_runs.mojo) and the CPU column's (x_cnn/host/entry_runs_host.mojo). A leaf, no import, no state."""


def xcnn_need(p: List[Int], k: Int, what: String) raises:
    """At least `k` parameter words (the Python entries raised IndexError)."""
    if len(p) < k:
        raise Error("x_cnn " + what + ": " + String(k) + " parameter words required")


def xcnn_addrs(a: List[Int], k: Int) raises:
    if len(a) != k:
        raise Error("x_cnn: this entry takes " + String(k) + " addresses")


def xcnn_count(p: List[Int]) raises -> Int:
    xcnn_need(p, 1, "count")
    var n = p[0]
    if n <= 0:
        raise Error("x_cnn: a positive element count is required")
    return n


def xcnn_linear_words(p: List[Int]) raises -> Tuple[Int, Int, Int]:
    xcnn_need(p, 3, "linear")
    var n = p[0]
    var d_in = p[1]
    var d_out = p[2]
    if n <= 0 or d_in <= 0 or d_out <= 0:
        raise Error("x_cnn linear: positive rows, in and out features required")
    return (n, d_in, d_out)


def xcnn_batchnorm_words(p: List[Int]) raises -> List[Int32]:
    xcnn_need(p, 4, "batchnorm")
    var N = p[0]
    var C = p[1]
    var HW = p[2]
    if N <= 0 or C <= 0 or HW <= 0:
        raise Error("x_cnn batchnorm: positive N, C and H*W required")
    var out: List[Int32] = [Int32(N), Int32(C), Int32(HW)]
    return out^


def xcnn_adaptive_words(p: List[Int]) raises -> Tuple[List[Int32], Int]:
    """The adaptive pooling's [N, C, H, W, OH, OW] and its kind."""
    xcnn_need(p, 7, "adaptive pool")
    var prm = List[Int32]()
    for k in range(6):  # small-loop(the six adaptive pool shape words)
        var v = p[k]
        if v <= 0:
            raise Error("x_cnn adaptive pool: positive N, C, H, W, OH, OW required")
        prm.append(Int32(v))
    var kind = p[6]
    if kind < 0 or kind > 3:
        raise Error("x_cnn adaptive pool: kind in 0..3")
    return (prm^, kind)


def xcnn_float_words(address: Int, count: Int) raises -> List[Float64]:
    if count < 0 or (count > 0 and address == 0):
        raise Error("native descriptor: null or invalid scalar span")
    var source = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)
    var out = List[Float64](capacity=count)
    for i in range(count):  # small-loop(validated native launch scalar words)
        out.append(source[unsafe_offset=i])
    return out^
