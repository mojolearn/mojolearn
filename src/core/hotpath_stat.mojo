# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ANSWER OF A `reduce_stat`, AS A VALUE (lane w57-decls, 2026-12-13): `HpStat` and its three kind words.

Moved unchanged out of core/hotpath_impl.mojo, which keeps `reduce_stat` and every other typed host kernel. The label
entry words (core/labels_native_api.mojo, core/labels_prepare.mojo) and the base helpers' call forms
(core/base_helpers_calls.mojo) name this struct in a signature and call none of those kernels: importing it from
here, a unit whose only use of the host kernels is that signature compiles none of them. core/hotpath_impl.mojo
imports every name back, so its other importers are unchanged. No import; words and one struct only.
"""

#: The Python type of a `reduce_stat` answer: an int, a float, or the
#: (hi, mid, low) tuple of the exact integer sum.
comptime HP_STAT_INT = 0
comptime HP_STAT_FLOAT = 1
comptime HP_STAT_TUPLE = 2


@fieldwise_init
struct HpStat(Copyable, Movable):
    """A `reduce_stat` answer, typed: `kind` says which Python object the
    shell builds (`i` for an int, `f` for a float, (`hi`, `mid`, `low`) for
    the exact integer sum)."""
    var kind: Int
    var i: Int
    var f: Float64
    var hi: Int
    var mid: Int
    var low: Int
