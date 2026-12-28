# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One word of an operations table's request, read on the host from the span the caller holds for the call. A leaf,
no import, no state."""


@always_inline
def request_int(address: Int, index: Int) -> Int:
    """Whole number `index` of the request's words at `address`."""
    return Pointer[Int, ImmUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=index]


@always_inline
def request_real(address: Int, index: Int) -> Float64:
    """Real number `index` of the request's float64 words at `address`."""
    return Pointer[Float64, ImmUntrackedOrigin](unsafe_from_address=address)[unsafe_offset=index]
