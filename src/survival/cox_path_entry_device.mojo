# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GPU column's entry of `survival.cox_elastic_net_path` (lane NEW-BIOMED, 2026-12-06): the table
`mojolearn.survival.coxpath.v1` of survival/cox_path_entry.mojo (the same request and refusals), the path on the
shared device steps (survival/cox_path_device.mojo)."""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from survival.common import F64P
from survival.cox_path_entry import (
    SURVIVAL_PATH_ADDRESSES, SURVIVAL_PATH_INTS, SURVIVAL_PATH_FLOATS, SURVIVAL_PATH_X_DTYPE, cox_path_admit,
    cox_path_admit_lent, cox_path_publish,
)
from core.device_write import on_device
from core.lent_wide import LentWide
from survival.cox_path_device import cox_path_device, cox_path_lent

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def survival_path_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                            context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != SURVIVAL_PATH_ADDRESSES or np != SURVIVAL_PATH_INTS or nf != SURVIVAL_PATH_FLOATS or not aa
                or not pp or not ff or not result):
            raise Error("RuntimeError: cox path entry: the request layout differs")
        if operation != 0:
            raise Error("RuntimeError: unknown cox path operation " + String(operation))
        var f = F64P(unsafe_from_address=ff)
        var there = 0  # which of the rows' arrays lie on the device, one bit an address slot
        for slot in range(6):  # small-loop(the request's arrays of rows)
            if on_device(_IntP(unsafe_from_address=pp)[unsafe_offset=SURVIVAL_PATH_X_DTYPE + slot]):
                there |= 1 << slot
        if there != 0:
            var wide = LentWide(aa, na, pp, np)
            var n = _IntP(unsafe_from_address=pp)[unsafe_offset=0]
            for slot in range(6):  # small-loop(the request's arrays of rows: X, then n words each)
                wide.array(slot, SURVIVAL_PATH_X_DTYPE + slot, n * _IntP(unsafe_from_address=pp)[unsafe_offset=1] if slot == 0 else n)
            var la = _IntP(unsafe_from_address=wide.aa)
            var c = cox_path_admit_lent(la, _IntP(unsafe_from_address=wide.pp), f)
            var path = cox_path_lent(la[unsafe_offset=0], la[unsafe_offset=1], la[unsafe_offset=2], la[unsafe_offset=3],
                                     la[unsafe_offset=4], la[unsafe_offset=5], c.n, c.p, c.factor, c.alphas, c.spec, there)
            _IntP(unsafe_from_address=result)[] = cox_path_publish(path, la, _IntP(unsafe_from_address=wide.pp)[unsafe_offset=3])
            wide.keep()  # its words are read by the run above
            return 0
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var c = cox_path_admit(a, q, f)
        var entry = List[Float64](length=1, fill=0.0)
        var ea = a[unsafe_offset=5] if a[unsafe_offset=5] != 0 else Int(entry.unsafe_ptr())
        var path = cox_path_device(a[unsafe_offset=0], a[unsafe_offset=1], Int(c.e.unsafe_ptr()), Int(c.w.unsafe_ptr()), Int(c.codes.unsafe_ptr()),
                                   c.has_strata, c.k, ea, a[unsafe_offset=5] != 0, c.n, c.p, c.factor, c.alphas, c.spec, c.plain)
        _IntP(unsafe_from_address=result)[] = cox_path_publish(path, a, q[unsafe_offset=3])
        _ = len(entry)
        _ = c^
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
