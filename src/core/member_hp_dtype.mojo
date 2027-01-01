# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A member call's element dtype (core/member_abi.mojo MEMBER_*) as the hot-path kernels' dtype code
(core/hotpath_impl.mojo HP_*). The one body of the `_hp` copies that conformal/conformal_member.mojo and
xtrees/explain_member.mojo carried byte-identical until lane dedup-core (2026-12-10). A compare chain, once
per view per call (never per row)."""
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_I8, MEMBER_U32
from core.hotpath_impl import HP_F32, HP_F64, HP_I32, HP_I64, HP_U8, HP_I8, HP_U32


@always_inline
def member_hp_dtype(dtype: Int) -> Int:
    """The HP_* code of a MEMBER_* element dtype; -1 for a dtype the hot-path kernels do not take."""
    if dtype == MEMBER_F32:
        return HP_F32
    if dtype == MEMBER_F64:
        return HP_F64
    if dtype == MEMBER_I32:
        return HP_I32
    if dtype == MEMBER_I64:
        return HP_I64
    if dtype == MEMBER_U8:
        return HP_U8
    if dtype == MEMBER_I8:
        return HP_I8
    if dtype == MEMBER_U32:
        return HP_U32
    return -1
