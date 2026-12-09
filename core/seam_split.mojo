# SPDX-License-Identifier: Apache-2.0
"""SHARED CODE'S CALL INTO THE SPLITTERS (lane split-seams-b, 2026-12-08): a `cv` given as a splitter state is read
into its spec by the SPLIT family's member (core/split_member.mojo `split_spec_of_handle`). In the single library the
direct call below; a split build stages capi/split/front/core/seam_split.mojo over this file (the same name, through
the unit that holds SPLIT: SEAM_SPLIT_SPEC). Once per construction / set_params that reads such a cv."""
from model_selection.msel_split_spec_run import MselSplitSpec
from model_selection.split_member import split_spec_of_handle


@always_inline
def seam_split_spec_of_handle(handle: Int) raises -> MselSplitSpec:
    """core/split_member.mojo `split_spec_of_handle`."""
    return split_spec_of_handle(handle)
