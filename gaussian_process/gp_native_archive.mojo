# SPDX-License-Identifier: Apache-2.0
"""Typed saved GP kernel metadata: the scale-table slice of one postfix node.

GPArchiveKernelPlan (typed loads of the saved kernel words at raw addresses of
the published Arrays) was removed by lane ARCH2 (wave 6) with its one caller,
the GaussianProcessClassifier loader, which now reads those words through the
saved-model reader (core/native_archive_reader.mojo native_archive_gpc_plan:
byte loads of the member in place, which need not be aligned). The slice
normalization below is its `span`, moved unchanged.
"""


@fieldwise_init
struct GPArchiveScaleSpan(ImplicitlyCopyable, Movable):
    var start: Int
    var count: Int
    var next_offset: Int


def gp_archive_scale_span(length: Int, offset: Int, size: Int) -> GPArchiveScaleSpan:
    """The scale-table slice `table[offset:offset + length]` of one saved
    node (`size` scales), with Python's step-one slice normalization."""
    var end = offset + length
    # Preserve Python's step-one slice normalization, including negative
    # lengths/offsets and truncated saved tables; do not add refusals.
    var first = max(0, offset + size) if offset < 0 else min(offset, size)
    var last = max(0, end + size) if end < 0 else min(end, size)
    return GPArchiveScaleSpan(first, max(0, last - first), end)
