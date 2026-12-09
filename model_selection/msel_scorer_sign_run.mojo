# SPDX-License-Identifier: Apache-2.0
"""RUN of a scorer's sign over an average=None metric's per-label values
(lane FW-MS, wave 6; moved unchanged out of bindings/msel_scorer_native_door.mojo
`_signed_array`, scikit-learn's `_Scorer._score`: `sign * score_func(...)`).

The door allocates the new array of the metric's dtype (PACK) and hands both
addresses here; this writes the negated values. One pass over the labels'
values (k words, a few per call): nothing to split across cores. No Python
object is read, built or called here.
"""


@always_inline
def msel_scorer_signed(sign: Int, value: Float64) -> Float64:
    """`sign * score` of a scorer whose metric answered one real value (lane MSL, wave 6; moved unchanged out of
    bindings/msel_scorer_native_door.mojo `_scorer_metric`, which checked `sign` is 1 or -1 and read `value`)."""
    return Float64(sign) * value


def msel_scorer_negated(src: Int, dst: Int, n: Int, wide: Bool):
    """`dst[i] = -src[i]` for the n float64 (`wide`) or float32 values at
    `src`; the caller keeps both buffers alive and `dst` holds n words."""
    if wide:
        var s = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(n):  # driver-loop: over the labels' values (the sign)
            d[i] = -s[i]
    else:
        var s = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)
        var d = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst)
        for i in range(n):  # driver-loop: over the labels' values (the sign)
            d[i] = -s[i]
