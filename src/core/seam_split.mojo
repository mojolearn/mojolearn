# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SHARED CODE'S CALL INTO THE SPLITTERS (lane split-seams-b, 2026-12-08): a `cv` given as a splitter state is read
into its spec by the SPLIT family's member (core/split_member.mojo `split_spec_of_handle`). In the single library the
direct call below; a split build stages capi/split/front/core/seam_split.mojo over this file (the same name, through
the unit that holds SPLIT: SEAM_SPLIT_SPEC). Once per construction / set_params that reads such a cv.

Lane seams (2026-12-10): a stats function's `method=` SPLIT state is read into the tests' resampling words the same
way (`seam_split_resample_of_handle`, SEAM_SPLIT_RESAMPLE), so the stats image (x_prep/stats_entry.mojo) no longer
compiles the whole SPLIT member. Once per stats call with `method=`."""
from core.abi.abi_core import MemberCall, MemberMatrix
from core.msel_split_words import MselSplitSpec, StBootstrap, StResample
from core.seam_front_words import PrepSplitsHeld
from model_selection.msel_member_splits import msel_word_splits
from model_selection.split_member import split_bootstrap_of_handle, split_spec_of_handle, split_resample_of_handle


@always_inline
def seam_split_spec_of_handle(handle: Int) raises -> MselSplitSpec:
    """core/split_member.mojo `split_spec_of_handle`."""
    return split_spec_of_handle(handle)


@always_inline
def seam_split_resample_of_handle(handle: Int, allow_mc: Bool, who: String) raises -> StResample:
    """model_selection/split_member.mojo `split_resample_of_handle` (once per stats call with `method=`)."""
    return split_resample_of_handle(handle, allow_mc, who)


@always_inline
def seam_split_word_splits(word: Float64, call: MemberCall, n: Int, mut held: PrepSplitsHeld) raises -> MemberMatrix:
    """model_selection/msel_member_splits.mojo `msel_word_splits` (once per nested fit given a splitter)."""
    return msel_word_splits(word, call, n, held)


@always_inline
def seam_split_bootstrap_of_handle(handle: Int, who: String) raises -> StBootstrap:
    """model_selection/split_member.mojo `split_bootstrap_of_handle` (lane w816: once per interval with `method=`)."""
    return split_bootstrap_of_handle(handle, who)
