# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WALK'S ENTRY PUBLISHED BY A MINT THAT HOLDS NO WALK (2026-12-27; the form of core/seam_meta_state.mojo): the mint
of a state that holds states publishes core/meta_fitted_copy.mojo `meta_walk_copy_v1` into the late-bound slot first
(core/meta_fitted_copy_late.mojo reads it). core/member_state_ops.mojo hands the entry to the mint itself; the mint of a
library that has no use for the model file's code (core/member_state_mint.mojo, the `_plain` forms) publishes it through
this seam. In the single library that is the direct publication, inlined. A split build stages
capi/split/front/core/seam_meta_walk.mojo over this file: the meta unit, which holds the walk, publishes it at its
HELLO, so a library that only mints a state output compiles no model file code.

Once per mint of a state that holds states through a `_plain` form; never on a fit's, a predict's or a step's path."""
from core.member_late_entry import member_late_publish
from core.meta_fitted_copy import meta_walk_copy_v1
from core.meta_fitted_copy_late import META_WALK_COPY_LATE_KEY


@always_inline
def seam_meta_walk_publish() raises:
    """The walk's late-bound entry published for this library (a repeat is a no-op)."""
    member_late_publish(META_WALK_COPY_LATE_KEY, meta_walk_copy_v1)


@always_inline
def seam_meta_walk_forget() raises:
    """For a check alone: nothing to forget here, every `seam_meta_walk_publish` publishes. The split form makes the meta
    unit an unopened one, whose HELLO publishes again."""
    pass
