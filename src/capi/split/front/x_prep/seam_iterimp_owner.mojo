# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_prep/seam_iterimp_owner.mojo IN A SPLIT BUILD (lane seams, 2026-12-10; staged over it by tools/ops/capi_split.py,
overlay "x_prep/seam_iterimp_owner.mojo", for the front and every unit): the same name, one call of the prep unit
(capi/split/unit_prep.mojo answers SEAM_PREP_ITERIMP_OWNER with the address of its own `meta_iterimp_owner_v1`). Once
per IterativeImputer construction (the single form's note). Imports no family or stack module; the entry the plan
keeps points into the prep unit's code, which is never closed."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_PREP
from core.seam_ids_prep import prep_entry_of
from core.seam_ids_w3 import SEAM_PREP_ITERIMP_OWNER


def seam_meta_iterimp_owner() raises -> NativeDescriptorCall:
    var addresses = List[Int]()
    var ints = List[Int]()
    var address = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_ITERIMP_OWNER, addresses, ints^)
    if address == 0:
        raise Error("RuntimeError: mojolearn core: the prep unit answered no IterativeImputer owner entry")
    return prep_entry_of(address)
