# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""image/seam_ndi.mojo IN A SPLIT BUILD (lane w860, 2026-12-25; staged over it by tools/ops/capi_split.py, overlay
"image/seam_ndi.mojo", for the front and every unit): the same name, one call of the image unit (capi/split/unit_image.mojo
answers SEAM_NDI_RANKED with the direct call on its column). Once per call of order_filter, medfilt or medfilt2d. The program
(image/ndi_program.mojo `NdiProgram`: its type is the caller's, named by neither file of the family here) crosses by address,
a value the caller holds past the call; `src` and `dst` are the caller's host arrays, or with `lent` device memory. Imports no image module."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_series import SEAM_NDI_RANKED
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_IMAGE


def seam_ndi_ranked[DEVICE: Bool, P: AnyType](src: Int, program: P, single: Bool, dst: Int, lent: Bool = False) raises:
    comptime assert DEVICE != MEMBER_ROUTE_COLUMN_HOST, "the image unit answers on this library's column"
    var addresses: List[Int] = [src, Int(UnsafePointer(to=program)), dst]
    var ints: List[Int] = [1 if single else 0, 1 if lent else 0]
    _ = split_unit_seam(SPLIT_UNIT_IMAGE, SEAM_NDI_RANKED, addresses, ints^)
    _ = program  # read through its address by the call above
