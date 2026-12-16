# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The image binding's typed operations table ("mojolearn.image.v1"), host image (lane image-resample,
2026-11-29): image/image_native.mojo's operations, words and checks (`image_native_words`, shared), each run on
the host column (image/host/resample_host.mojo). HOST ONLY: no GPU import. Its slot name differs from the device
table's, so a process holding both images (device="cpu" beside a GPU set) keeps one table per image."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from image.image_plan import (
    IMAGE_NATIVE_ABI_NAME, IMG_OP_NUMERIC_MODE, IMG_OP_ZOOM, IMG_OP_MAP_COORDINATES, IMG_OP_SPLINE_FILTER,
    IMG_OP_PIL, IMG_OP_AREA, IMG_OP_LABELS,
)
from image.image_words import image_native_words, IMAGE_NATIVE_MAX_FLOATS
from image.host.resample_host import (
    image_zoom_host, image_map_coordinates_host, image_spline_filter_host, image_pil_host, image_area_host,
    image_labels_host, image_pil_reduced_host,
)


def image_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == IMG_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("image native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    image_native_words(op, a, p, f)
    if op == IMG_OP_ZOOM:
        image_zoom_host(a, p, f)
    elif op == IMG_OP_MAP_COORDINATES:
        image_map_coordinates_host(a, p, f)
    elif op == IMG_OP_SPLINE_FILTER:
        image_spline_filter_host(a, p, f)
    elif op == IMG_OP_PIL:
        image_pil_host(a, p, f)
    elif op == IMG_OP_AREA:
        image_area_host(a, p, f)
    elif op == IMG_OP_LABELS:
        image_labels_host(a, p, f)
    else:
        image_pil_reduced_host(a, p, f)  # IMG_OP_PIL_REDUCED, after every older operation (lane ref-gaps-2)
    return 0


def image_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the one entry body (core/native_descriptor_call.mojo native_descriptor_entry; lane dedup-core, 2026-12-10)
    return native_descriptor_entry(image_native_operation, "image", IMAGE_NATIVE_MAX_FLOATS, op, aa, na, pp, np, ff,
                                   nf, result, context, sink)


struct ImageNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(IMAGE_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(image_native_v1)


comptime IMAGE_NATIVE_TABLE = SharedSlot[ImageNativeTable, ("MojolearnImageHostNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnImageHostNativeTableFastV1")]
