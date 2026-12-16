# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ITERATIVEIMPUTER OWNER'S ENTRY, NAMED BY THE META ADMISSION (lane seams, 2026-12-10; layer-ens-audit.md 'Owed':
the rule-b edge model_selection/meta_admit_select.mojo -> x_prep/meta_iterimp_owner.mojo). The meta admission builds
an IterativeImputer's plan around the owner's member entry (x_prep/meta_iterimp_owner.mojo `meta_iterimp_owner_v1`)
and reads the owner's NEW words from core/meta_iterimp_words.mojo. In the single library the function below is the
entry itself, inlined (@always_inline: the same pointer as before, no call added). A split build stages
capi/split/front/x_prep/seam_iterimp_owner.mojo over this file: the same name, one call of the prep unit
(SEAM_PREP_ITERIMP_OWNER, core/seam_ids_w3.mojo) answering the entry's address, so the meta image compiles no
IterativeImputer owner.

WHEN. Once per IterativeImputer construction (the plan keeps the entry; every later call of the state is the same one
indirect call through it). Nothing per fit, transform or row.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from x_prep.meta_iterimp_owner import meta_iterimp_owner_v1


@always_inline
def seam_meta_iterimp_owner() raises -> NativeDescriptorCall:
    """x_prep/meta_iterimp_owner.mojo `meta_iterimp_owner_v1`."""
    return meta_iterimp_owner_v1
