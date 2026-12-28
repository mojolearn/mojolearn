# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU column's pointer forms and task count, one of each for the three host files of the family (region_host.mojo,
seg_host.mojo, reg_host.mojo; lane w1078, 2026-12-28). A leaf, no state."""
from core.host_predict_threads import host_predict_task_count_work
from medimg.body import MiF32Ptr, MiI32Ptr, MiU8Ptr, MiU32Ptr, MiI64Ptr


@always_inline
def mi_f32(addr: Int) -> MiF32Ptr:
    return MiF32Ptr(unsafe_from_address=addr)


@always_inline
def mi_i32(addr: Int) -> MiI32Ptr:
    return MiI32Ptr(unsafe_from_address=addr)


@always_inline
def mi_u8(addr: Int) -> MiU8Ptr:
    return MiU8Ptr(unsafe_from_address=addr)


@always_inline
def mi_u32(addr: Int) -> MiU32Ptr:
    return MiU32Ptr(unsafe_from_address=addr)


@always_inline
def mi_i64(addr: Int) -> MiI64Ptr:
    return MiI64Ptr(unsafe_from_address=addr)


def mi_tasks(n: Int, cost: Int) -> Int:
    """The tasks of n units of `cost` operations each."""
    return host_predict_task_count_work(n, n * max(cost, 1))
