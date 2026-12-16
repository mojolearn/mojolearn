# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host buffers as the word bodies read them (GPU-gap round, lane cov-nf-b, 2026-12-01): a float64 list or address as
float64 words, a group-start list as 64-bit integers (the same bytes; no copy). Host code only; no module state."""
from mixedmodels.gee_words import WP, SP


@always_inline
def mm_wptr(values: List[Float64]) -> WP:
    """The float64 words of a host list (the same bytes)."""
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())).unsafe_origin_cast[
        MutAnyOrigin]()


@always_inline
def mm_sptr(values: List[Int]) -> SP:
    """A host Int list as 64-bit integers (Int is a 64-bit word on every host)."""
    return MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(values.unsafe_ptr())).unsafe_origin_cast[
        MutAnyOrigin]()


@always_inline
def mm_addr_w(address: Int) -> WP:
    """A caller's float64 buffer, by address, as float64 words."""
    return MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()
