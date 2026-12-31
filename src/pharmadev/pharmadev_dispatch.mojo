# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Typed transport of the drug-development requests (pharmadev/pharmadev_api.mojo) shared by the device and host
tables (pharmadev/pharmadev_device.mojo, pharmadev/pharmadev_host.mojo): the ABI checks and the first refused unit.
The door has refused every malformed public argument by name before a request is built; these checks refuse a
malformed request (a programming error), never user data. The word readers are the pkpd family's
(pkpd/pkpd_dispatch.mojo), called, not copied."""
from pkpd.bodies import IPtr
from pkpd.pkpd_dispatch import pk_word, pk_iptr
from core.host_parallel import host_parallelize
from pharmadev.codes import PD_AUC_LINEAR, PD_AUC_LINLOG, PD_NCA_INTS, PD_DRC_LL4, PD_DRC_SIGEMAX, PD_DRC_INTS
from pharmadev.pharmadev_api import PD_MODE, PD_NCA, PD_DRC, PD_PBPK, PD_BE
from pharmadev.pharmadev_api import PD_TANGENT  # lane w1116
from pharmadev.pharmadev_api import PD_CONC  # lane w1121
from pharmadev.codes import PB_PHYS
from pkpd.codes import PK_METHOD_RK45_TANGENT, PK_METHOD_EXPM_TANGENT
from pkpd.codes import PK_METHOD_EXPM, PK_METHOD_BDF, PK_STAT_WORDS
from pkpd.pkpd_dispatch import pk_real
from pkpd.engine import PkOptions
from pkpd.codes import PK_ROUTE_IV
from pharmadev.codes import PB_N
from pharmadev.drc_bodies import pd_drc_params

#: Units per host task of the first-failure scan: one status word each.
comptime _PD_STATUS_CHUNK = 65536


def pd_check(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int) raises:
    if result == 0 or (na > 0 and aa == 0) or (np > 0 and pp == 0) or (nf > 0 and ff == 0):
        raise Error("pharmadev ABI: missing request or result span")
    if operation == PD_MODE:
        if na != 0 or np != 0 or nf != 0:
            raise Error("pharmadev ABI: mode takes no arguments")
        return
    if operation == PD_NCA:
        if na != 7 or np != 7 or nf != 1:
            raise Error("pharmadev ABI: invalid nca request")
        var subjects = pk_word(pp, 0)
        var rows = pk_word(pp, 1)
        var method = pk_word(pp, 2)
        if subjects < 1 or rows < 1 or method < PD_AUC_LINEAR or method > PD_AUC_LINLOG or pk_word(pp, 4) < 3:
            raise Error("pharmadev ABI: invalid nca sizes")
        return
    if operation == PD_DRC:
        if na != 9 or np != 7 or nf != 1:
            raise Error("pharmadev ABI: invalid drc request")
        var model = pk_word(pp, 0)
        if model < PD_DRC_LL4 or model > PD_DRC_SIGEMAX or pk_word(pp, 3) != pd_drc_params(model):
            raise Error("pharmadev ABI: invalid drc model")
        if pk_word(pp, 1) < 1 or pk_word(pp, 2) < 1 or pk_word(pp, 4) < 1:
            raise Error("pharmadev ABI: invalid drc sizes")
        if (pk_word(pp, 5) != 0 and pk_word(aa, 2) == 0) or (pk_word(pp, 6) != 0 and pk_word(aa, 4) == 0):
            raise Error("pharmadev ABI: drc weights or start flagged without a buffer")
        return
    if operation == PD_PBPK:
        if na != 10 or np != 7 or nf != 6:
            raise Error("pharmadev ABI: invalid pbpk request")
        var method = pk_word(pp, 0)
        if method < PK_METHOD_EXPM or method > PK_METHOD_BDF or pk_word(pp, 1) < 1 or pk_word(pp, 2) < 1:
            raise Error("pharmadev ABI: invalid pbpk sizes")
        if method == PK_METHOD_EXPM and pk_word(pp, 3) != 0:
            raise Error("pharmadev ABI: the saturable term needs an ODE method")
        return
    if operation == PD_TANGENT:
        # lane w1116 (pharmadev/pharmadev_api.mojo PD_TANGENT; the engine checks its own request once it is laid out)
        if na != 9 or np != 9 or nf != 6:
            raise Error("pharmadev ABI: invalid tangent request")
        var method = pk_word(pp, 0)
        if (method < PK_METHOD_RK45_TANGENT or method > PK_METHOD_EXPM_TANGENT or pk_word(pp, 1) < 1
                or pk_word(pp, 2) < 1 or pk_word(pp, 7) < 1 or pk_word(pp, 8) < -3 or pk_word(pp, 8) >= PB_PHYS):
            raise Error("pharmadev ABI: invalid tangent sizes")
        if method == PK_METHOD_EXPM_TANGENT and pk_word(pp, 3) != 0:
            raise Error("pharmadev ABI: the saturable term needs an ODE method")
        return
    if operation == PD_CONC:
        # lane w1121: the concentration sensitivities (pharmadev/pharmadev_api.mojo PD_CONC)
        if na != 5 or np != 4 or nf != 0:
            raise Error("pharmadev ABI: invalid concentration-sensitivity request")
        if (pk_word(pp, 0) < 1 or pk_word(pp, 1) < 1 or pk_word(pp, 2) < 1 or pk_word(pp, 3) < -3
                or pk_word(pp, 3) >= PB_PHYS):
            raise Error("pharmadev ABI: invalid concentration-sensitivity sizes")
        return
    if operation == PD_BE:
        if na != 5 or np != 4 or nf != 3:
            raise Error("pharmadev ABI: invalid bioequivalence request")
        var design = pk_word(pp, 0)
        if design < 0 or design > 2 or pk_word(pp, 1) < 0 or pk_word(pp, 2) < 0 or pk_word(pp, 3) < 1:
            raise Error("pharmadev ABI: invalid bioequivalence sizes")
        if design == 0 and pk_word(aa, 2) == 0:
            raise Error("pharmadev ABI: a 2x2 bioequivalence request needs its sequences")
        return
    raise Error("pharmadev ABI: unknown operation")


def pd_answer(result: Int, value: Int):
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = value


def _first_nonzero(at: IPtr, units: Int, stride: Int) -> Int:
    """The first unit whose word at[unit * stride] is not 0, or -1: each task finds its chunk's first, then the
    lowest task with one answers."""
    var chunk = _PD_STATUS_CHUNK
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


def pd_first_failure(operation: Int, aa: Int, pp: Int) -> Int:
    """The first unit refused for its rows, or -1 (one pass over the status words after the run). A dose-response
    curve's fit status is reported, never refused: only its row word (the fourth int) is scanned. A simulation whose
    statistics are a hand-off word (core/device_lent.mojo) leaves them on the device, where the entry looks at them: -1."""
    if operation == PD_PBPK and pk_word(aa, 9) < 0 or operation == PD_TANGENT and pk_word(aa, 8) < 0:
        return -1
    if operation == PD_DRC:
        return _first_nonzero(pk_iptr(pk_word(aa, 8) + 4 * 3), pk_word(pp, 1), PD_DRC_INTS)
    if operation == PD_PBPK:
        return _first_nonzero(pk_iptr(pk_word(aa, 9)), pk_word(pp, 1), PK_STAT_WORDS)
    if operation == PD_CONC:  # lane w1121: every unit writes its own words; nothing is refused here
        return -1
    if operation == PD_TANGENT:  # lane w1116: one statistics row a unit, dirs S units
        return _first_nonzero(pk_iptr(pk_word(aa, 8)), pk_word(pp, 7) * pk_word(pp, 1), PK_STAT_WORDS)
    if operation == PD_BE:
        return _first_nonzero(pk_iptr(pk_word(aa, 4)), pk_word(pp, 3), 2)
    return _first_nonzero(pk_iptr(pk_word(aa, 6)), pk_word(pp, 0), PD_NCA_INTS)


def pd_pbpk_options(pp: Int, ff: Int) -> PkOptions:
    """The pkpd engine's options of a PBPK request (the intravenous route word: the model has no closed form)."""
    return PkOptions(PK_ROUTE_IV, PB_N, pk_word(pp, 4) != 0, Float32(pk_real(ff, 0)), Float32(pk_real(ff, 1)),
                     Float32(pk_real(ff, 2)), Float32(pk_real(ff, 3)), pk_word(pp, 5), Float32(pk_real(ff, 4)),
                     Float32(pk_real(ff, 5)), pk_word(pp, 6))
