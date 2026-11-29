# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The `family_img_*` operation names of the classical owner's code table (lane image-resample, 2026-11-29):
# python/mojolearn/image.py's public functions. bindings/native_operation_codes.mojo appends them LAST, after
# every existing family name, and routes the prefix to the owner FR_IMAGE (tested after every existing owner of
# the linalg door, bindings/classical_linalg_door.mojo), so no existing operation's route, leaf or door changes
# and no existing call makes one more compare. A leaf: no Python, no imports of an owner. A constant is
# `IMG_OPN_<operation name, upper case>`, the form tools/boundary_keys_plain.py reads back as the name.

comptime IMG_OPN_FAMILY_IMG_RESIZE = 0
comptime IMG_OPN_FAMILY_IMG_RESCALE = 1
comptime IMG_OPN_FAMILY_IMG_ZOOM = 2
comptime IMG_OPN_FAMILY_IMG_MAP_COORDINATES = 3
comptime IMG_OPN_FAMILY_IMG_SPLINE_FILTER = 4
comptime IMG_OPN_FAMILY_IMG_SPLINE_FILTER1D = 5
comptime IMG_OPN_FAMILY_IMG_RESAMPLE_TO_SPACING = 6


def operation_names_image(mut names: List[String], mut leaves: List[Int]):
    """Straight-line appends, once per process."""
    names.append("family_img_resize")
    leaves.append(IMG_OPN_FAMILY_IMG_RESIZE)
    names.append("family_img_rescale")
    leaves.append(IMG_OPN_FAMILY_IMG_RESCALE)
    names.append("family_img_zoom")
    leaves.append(IMG_OPN_FAMILY_IMG_ZOOM)
    names.append("family_img_map_coordinates")
    leaves.append(IMG_OPN_FAMILY_IMG_MAP_COORDINATES)
    names.append("family_img_spline_filter")
    leaves.append(IMG_OPN_FAMILY_IMG_SPLINE_FILTER)
    names.append("family_img_spline_filter1d")
    leaves.append(IMG_OPN_FAMILY_IMG_SPLINE_FILTER1D)
    names.append("family_img_resample_to_spacing")
    leaves.append(IMG_OPN_FAMILY_IMG_RESAMPLE_TO_SPACING)
