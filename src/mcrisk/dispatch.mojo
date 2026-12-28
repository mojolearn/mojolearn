# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed transport of the Monte Carlo requests (mcrisk/api.mojo) shared by the device and host tables
(mcrisk/device.mojo, mcrisk/host.mojo): the ABI checks and the request words read into typed values. The door has
refused every malformed public argument by name before a request is built; these checks refuse a malformed request
(a programming error), never user data. No GPU import."""
from mcrisk.arith import FPtr, IPtr, UPtr
from mcrisk.streams import McSeed
from mcrisk.api import (
    MC_MODE, MC_BS, MC_IV, MC_SDE, MC_PRICE, MC_AMERICAN, MC_VAR, MC_MCVAR, MC_STRESS, MC_COPULA,
)
from mcrisk.bs import BS_WHAT_MAX


@always_inline
def mc_word(address: Int, index: Int) -> Int:
    return Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=index]


@always_inline
def mc_real(address: Int, index: Int) -> Float64:
    return Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=index]


@always_inline
def mc_f32(address: Int, index: Int) -> Float32:
    """Float word `index` of the request's float64 words, rounded once to float32 (the same rounding on every
    column: the request is read on the host)."""
    return Float32(mc_real(address, index))


@always_inline
def mc_fptr(address: Int) -> FPtr:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def mc_iptr(address: Int) -> IPtr:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def mc_seed(pp: Int, at: Int) -> McSeed:
    """The 64-bit key from request words at, at + 1 (low, high 32 bits)."""
    return McSeed(UInt32(mc_word(pp, at) & 0xFFFFFFFF), UInt32(mc_word(pp, at + 1) & 0xFFFFFFFF))


def _shape(na: Int, np: Int, nf: Int, want_a: Int, want_p: Int, want_f: Int, what: String) raises:
    if na != want_a or np != want_p or nf != want_f:
        raise Error("mcrisk ABI: invalid " + what + " request")


def _strides(pp: Int, first: Int, count: Int) raises:
    for i in range(first, first + count):  # small-loop(the request's stride words, at most nine)
        var s = mc_word(pp, i)
        if s != 0 and s != 1:
            raise Error("mcrisk ABI: a stride is 0 or 1")


def mcrisk_check(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    if result == 0 or (na > 0 and aa == 0) or (np > 0 and pp == 0) or (nf > 0 and ff == 0):
        raise Error("mcrisk ABI: missing request or result span")
    if operation == MC_MODE:
        _shape(na, np, nf, 0, 0, 0, "mode")
        return
    if operation == MC_BS:
        _shape(na, np, nf, 8, 10, 0, "black_scholes")
        if mc_word(pp, 0) < 1 or mc_word(pp, 1) < 0 or mc_word(pp, 1) > BS_WHAT_MAX:
            raise Error("mcrisk ABI: invalid black_scholes sizes")
        _strides(pp, 2, 7)
        return
    if operation == MC_IV:
        _shape(na, np, nf, 9, 10, 1, "implied_volatility")
        if mc_word(pp, 0) < 1 or mc_word(pp, 1) < 1:
            raise Error("mcrisk ABI: invalid implied_volatility sizes")
        _strides(pp, 2, 7)
        return
    if operation == MC_SDE:
        _shape(na, np, nf, 1, 6, 9, "sde")
        if mc_word(pp, 2) < 1 or mc_word(pp, 3) < 1 or mc_word(pp, 2) > 0xFFFFFFFF:
            raise Error("mcrisk ABI: invalid sde sizes")
        return
    if operation == MC_PRICE:
        _shape(na, np, nf, 1, 7, 9, "price")
        if mc_word(pp, 1) < 2 or mc_word(pp, 2) < 1 or mc_word(pp, 1) > 0xFFFFFFFF:
            raise Error("mcrisk ABI: invalid price sizes")
        return
    if operation == MC_AMERICAN:
        _shape(na, np, nf, 1, 5, 7, "american")
        if mc_word(pp, 0) < 2 or mc_word(pp, 1) < 1 or mc_word(pp, 0) > 0xFFFFFFFF:
            raise Error("mcrisk ABI: invalid american sizes")
        return
    if operation == MC_VAR:
        _shape(na, np, nf, 3, 4, 0, "value_at_risk")
        if mc_word(pp, 0) < 1 or mc_word(pp, 1) < 1 or mc_word(pp, 2) < 1 or mc_word(pp, 2) > mc_word(pp, 0):
            raise Error("mcrisk ABI: invalid value_at_risk sizes")
        return
    if operation == MC_MCVAR:
        _shape(na, np, nf, 6, 6, 1, "monte_carlo_var")
        if mc_word(pp, 0) < 1 or mc_word(pp, 1) < 1 or mc_word(pp, 2) < 1 or mc_word(pp, 2) > mc_word(pp, 0):
            raise Error("mcrisk ABI: invalid monte_carlo_var sizes")
        return
    if operation == MC_STRESS:
        _shape(na, np, nf, 3, 3, 0, "stress")
        if mc_word(pp, 0) < 1 or mc_word(pp, 1) < 1:
            raise Error("mcrisk ABI: invalid stress sizes")
        return
    if operation == MC_COPULA:
        _shape(na, np, nf, 4, 7, 0, "copula")
        if mc_word(pp, 2) < 1 or mc_word(pp, 3) < 2 or mc_word(pp, 6) < 1:
            raise Error("mcrisk ABI: invalid copula sizes")
        return
    raise Error("mcrisk ABI: unknown operation")


def mcrisk_answer(result: Int, value: Int):
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value
