# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed transport of the pharmacometrics requests (pkpd/pkpd_api.mojo) shared by the device and host tables
(pkpd/pkpd_device.mojo, pkpd/pkpd_host.mojo): the ABI checks, the request words read into typed values, the per-unit
workspace sizes. The door has refused every malformed public argument by name before a request is built; these
checks refuse a malformed request (a programming error), never user data."""
from core.request_words import request_int as pk_word, request_real as pk_real
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import (
    PK_NMAX, PK_MMAX, PK_METHOD_ANALYTIC3, PK_METHOD_EXPM, PK_METHOD_RK45, PK_METHOD_BDF, PK_ROUTE_IV, PK_ROUTE_ORAL,
    PK3_PARAMS, PK_METHOD_RK45_TANGENT, PK_METHOD_EXPM_TANGENT, PK_TANGENT_NMAX,
)
from pkpd.expm_bodies import pk_expm_ws_words
from pkpd.engine import PkOptions, pk_engine_words
from pkpd.linear3_bodies import pk3_states
from pkpd.rhs_bodies import pk_spec_check
from pkpd.pkpd_api import PKPD_MODE, PKPD_EXPM, PKPD_EXPM_AFFINE, PKPD_SIM
from core.host_parallel import host_parallelize

#: Units per host task of the first-failure scan (lane audit-devices): one status word each.
comptime _PK_STATUS_CHUNK = 65536


@always_inline
def pk_fptr(address: Int) -> FPtr:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def pk_iptr(address: Int) -> IPtr:
    return MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


def pkpd_check(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    if result == 0 or (na > 0 and aa == 0) or (np > 0 and pp == 0) or (nf > 0 and ff == 0):
        raise Error("pkpd ABI: missing request or result span")
    if operation == PKPD_MODE:
        if na != 0 or np != 0 or nf != 0:
            raise Error("pkpd ABI: mode takes no arguments")
        return
    if operation == PKPD_EXPM:
        if na != 3 or np != 3 or nf != 0:
            raise Error("pkpd ABI: invalid expm request")
        var b = pk_word(pp, 0)
        var n = pk_word(pp, 1)
        # lane w641 (T3): any order (the workspace and the pivots are the launch's, n words each per matrix); was
        # n > PK_MMAX refused, linalg.expm's 17 x 17 bound
        if b < 1 or n < 1:
            raise Error("pkpd ABI: invalid expm sizes")
        return
    if operation == PKPD_EXPM_AFFINE:
        if na != 6 or np != 4 or nf != 0:
            raise Error("pkpd ABI: invalid expm_affine request")
        var b = pk_word(pp, 0)
        var n = pk_word(pp, 1)
        var m = pk_word(pp, 2)
        if b < 1 or n < 1 or n > PK_NMAX or m < 1:
            raise Error("pkpd ABI: invalid expm_affine sizes")
        return
    if operation != PKPD_SIM:
        raise Error("pkpd ABI: unknown operation")
    if na != 9 or np != 9 or nf != 6:
        raise Error("pkpd ABI: invalid simulation request")
    var method = pk_word(pp, 0)
    var route = pk_word(pp, 1)
    var n = pk_word(pp, 2)
    var subjects = pk_word(pp, 3)
    var rows = pk_word(pp, 4)
    var nparams = pk_word(pp, 5)
    if method >= PK_METHOD_RK45_TANGENT and method <= PK_METHOD_EXPM_TANGENT:
        # lane w1116 (pkpd/codes.mojo THE TANGENT RUNS): a unit of 2 m states and a row of two halves; the linear one's
        # row is its 2 m x 2 m matrix, an ODE one's the subject's row then the direction's, each K and the terms
        if subjects < 1 or rows < 1 or n < 2 or n > PK_TANGENT_NMAX or n % 2 != 0:
            raise Error("pkpd ABI: invalid tangent simulation sizes")
        if method == PK_METHOD_EXPM_TANGENT:
            if nparams < n * n:
                raise Error("pkpd ABI: a tangent parameter row must hold the 2 m x 2 m matrix")
            if Int(pk_iptr(pk_word(aa, 6))[unsafe_offset=0]) != 0:
                raise Error("pkpd ABI: terms need an ODE method")
        elif nparams % 2 != 0 or not pk_spec_check(pk_iptr(pk_word(aa, 6)), n // 2, nparams // 2):
            raise Error("pkpd ABI: invalid tangent term table")
        return
    if method < PK_METHOD_ANALYTIC3 or method > PK_METHOD_BDF or subjects < 1 or rows < 1 or n < 1 or n > PK_NMAX:
        raise Error("pkpd ABI: invalid simulation sizes")
    if method == PK_METHOD_ANALYTIC3:
        if (route != PK_ROUTE_IV and route != PK_ROUTE_ORAL) or n != pk3_states(route) or nparams != PK3_PARAMS:
            raise Error("pkpd ABI: invalid closed-form model")
    elif nparams < n * n:
        raise Error("pkpd ABI: a parameter row must hold the rate matrix")
    if method == PK_METHOD_RK45 or method == PK_METHOD_BDF:
        if not pk_spec_check(pk_iptr(pk_word(aa, 6)), n, nparams):
            raise Error("pkpd ABI: invalid term table")
    elif Int(pk_iptr(pk_word(aa, 6))[unsafe_offset=0]) != 0:
        raise Error("pkpd ABI: terms need an ODE method")


def pkpd_answer(result: Int, value: Int):
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value


def pkpd_options(pp: Int, ff: Int) -> PkOptions:
    return PkOptions(pk_word(pp, 1), pk_word(pp, 2), pk_word(pp, 6) != 0, Float32(pk_real(ff, 0)),
                     Float32(pk_real(ff, 1)), Float32(pk_real(ff, 2)), Float32(pk_real(ff, 3)), pk_word(pp, 7),
                     Float32(pk_real(ff, 4)), Float32(pk_real(ff, 5)), pk_word(pp, 8))


@always_inline
def pkpd_affine_words(n: Int) -> Int:
    """Workspace words of one (matrix, time) unit: the exponential of order n + 1 and the augmented matrix."""
    return pk_expm_ws_words(n + 1) + (n + 1) * (n + 1)


def pkpd_first_failure(operation: Int, aa: Int, pp: Int) -> Int:
    """The first unit whose status word is not 0, or -1: the request's answer, so the door reads one status word
    instead of scanning them (one pass over the status words, one per unit, after the run)."""
    var units: Int
    var at: IPtr
    var stride = 1
    if operation == PKPD_EXPM:
        units = pk_word(pp, 0)
        at = pk_iptr(pk_word(aa, 2))
    elif operation == PKPD_EXPM_AFFINE:
        units = pk_word(pp, 0) * pk_word(pp, 2)
        at = pk_iptr(pk_word(aa, 5))
    else:
        units = pk_word(pp, 3)
        if pk_word(aa, 8) < 0:  # a hand-off word: the statistics stay on the device, where the entry looks at them
            return -1
        at = pk_iptr(pk_word(aa, 8))
        stride = 6
    # lane audit-devices (2026-11-29): each task finds the first failing unit of its chunk, then the lowest task
    # with one answers (was one serial walk over every unit's status word): the same index
    var chunk = _PK_STATUS_CHUNK
    var tasks = (units + chunk - 1) // chunk
    var firsts = List[Int](length=max(1, tasks), fill=-1)
    var fp = firsts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    def scan(task: Int) {imm at, imm fp, imm units, imm stride, imm chunk}:
        for i in range(task * chunk, min(units, (task + 1) * chunk)):  # the task's units
            if at[unsafe_offset=i * stride] != Int32(0):
                fp[unsafe_offset=task] = i
                return

    host_parallelize(scan, tasks, 2 * units)
    for t in range(tasks):  # driver-loop: over the scan's tasks (one per chunk of units), lowest first
        if firsts[t] >= 0:
            return firsts[t]
    return -1
