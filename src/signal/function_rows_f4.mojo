# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane P3-F4 FN-SIGNAL (2026-12-06; core/function_route.mojo THE ROUTE ROWS): the four
typed function entries of this lane, one table each, ONE core entry for both columns (each holds its family door's
sequence, Python-free), and each runs its work on its FAMILY'S OWN TABLE of this library's column, which the row
lends by address (slot 2 of every one of the four requests: a `NativeDescriptorCall` the plan keeps), as
core/function_rows_f1.mojo lends the metrics program entry:

  mojolearn.image.functions.v1      image/fn_entry.mojo `image_fn_entry_v1`      -> "mojolearn.image.v1"
                                    (image/host/image_native.mojo on the CPU column, image/image_native.mojo on a GPU
                                    column: `image_native_v1` of each)
  mojolearn.medimg.functions.v1     medimg/fn_entry.mojo `medimg_fn_entry_v1`    -> the medimg table (medimg/host/
                                    native.mojo, medimg/native.mojo: `medimg_native_v1` of each)
  mojolearn.signal.functions.v1     signal/fn_entry.mojo `signal_fn_entry_v1`    -> "mojolearn.signal.v1" (signal/host/
                                    native_entry.mojo `signal_host_native_v1`, signal/native_entry.mojo
                                    `signal_native_v1`)
  mojolearn.neuralops.functions.v1  neuralops/fn_entry.mojo `neuralops_fn_entry_v1` -> "mojolearn.neuralops.v1"
                                    (neuralops/host/native_entry.mojo `neuralops_host_native_v1`,
                                    neuralops/native_entry.mojo `neuralops_native_v1`)

The family tables are the ones the Python doors run (bits: the same program on the same column). The wiring lane adds
the two dispatch lines to core/function_route.mojo `_rows_route` (p3-f4-RESULT.md WIRING LINES). No state (a plan
holds the row it returns).

Lane w742 (2026-12-23) adds a fifth table, whose entry names its column at compile time and lends no table:
  mojolearn.feature_extraction.image.functions.v1  image/patches_entry.mojo `patches_fn_entry_v1[DEVICE]`
Lane w753 (2026-12-23) a sixth, in the same form:
  mojolearn.ndimage.functions.v1  image/ndi_entry.mojo `ndimage_fn_entry_v1[DEVICE]`"""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from image.fn_entry import image_fn_entry_v1, IMAGE_FN_ABI, IMAGE_FN_OPERATION_COUNT
from image.ndi_entry import ndimage_fn_entry_v1, NDIMAGE_FN_ABI, NDIMAGE_FN_OPERATION_COUNT
from image.patches_entry import patches_fn_entry_v1, PATCHES_FN_ABI, PATCHES_FN_OPERATION_COUNT
from medimg.fn_entry import medimg_fn_entry_v1, MEDIMG_FN_ABI, MEDIMG_FN_OPERATION_COUNT
from signal.fn_entry import signal_fn_entry_v1, SIGNAL_FN_ABI, SIGNAL_FN_OPERATION_COUNT
from neuralops.fn_entry import neuralops_fn_entry_v1, NEURALOPS_FN_ABI, NEURALOPS_FN_OPERATION_COUNT
from image.host.image_native import image_native_v1 as image_host_table_v1
from image.image_native import image_native_v1 as image_device_table_v1
from medimg.host.native import medimg_native_v1 as medimg_host_table_v1
from medimg.native import medimg_native_v1 as medimg_device_table_v1
from signal.host.native_entry import signal_host_native_v1
from signal.native_entry import signal_native_v1
from neuralops.host.native_entry import neuralops_host_native_v1
from neuralops.native_entry import neuralops_native_v1

#: the tables this file routes, for the refusal's words (one line)
comptime FN_F4_ROUTE_TABLES = "mojolearn.image.functions.v1, mojolearn.medimg.functions.v1, mojolearn.signal.functions.v1, mojolearn.neuralops.functions.v1, mojolearn.feature_extraction.image.functions.v1, mojolearn.ndimage.functions.v1"

#: The address slot of every request of the image, medimg and signal entries that receives the family table of the
#: column.
comptime _TABLE_SLOT = 2
#: lane fnfix2: the neuralops entry reads its table at address 3 (neuralops/fn_entry.mojo _A_TABLE; audit P3-F4's
#: compacted request, where address 2 is edge_index / deeponet's y). The row lent it at 2, so the call's array
#: overwrote it (edges given) and address 3 stayed 0: every neuralops function that reached its RUN refused "names no
#: family table" (function smoke gcn_conv, sage_conv, gin_conv, spectral_conv1d, deeponet and their backwards).
comptime _NEURALOPS_TABLE_SLOT = 3


def fn_f4_route_serves(table: String) -> Bool:
    """Six compares per table; no state."""
    return (table == IMAGE_FN_ABI or table == MEDIMG_FN_ABI or table == SIGNAL_FN_ABI or table == NEURALOPS_FN_ABI
            or table == PATCHES_FN_ABI or table == NDIMAGE_FN_ABI)


def fn_f4_route(table: String) raises -> FunctionRoute:
    """The row of one of the six tables on this library's column (once per function per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == NDIMAGE_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(ndimage_fn_entry_v1[False], entry_ref_word(m, v, NDIMAGE_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(ndimage_fn_entry_v1[True], entry_ref_word(m, v, NDIMAGE_FN_OPERATION_COUNT)))
    if table == PATCHES_FN_ABI:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return FunctionRoute(EntryRef(patches_fn_entry_v1[False], entry_ref_word(m, v, PATCHES_FN_OPERATION_COUNT)))
        else:
            return FunctionRoute(EntryRef(patches_fn_entry_v1[True], entry_ref_word(m, v, PATCHES_FN_OPERATION_COUNT)))
    if table == IMAGE_FN_ABI:
        var route = FunctionRoute(EntryRef(image_fn_entry_v1, entry_ref_word(m, v, IMAGE_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_TABLE_SLOT, image_host_table_v1)
        else:
            route.companion(_TABLE_SLOT, image_device_table_v1)
        return route^
    if table == MEDIMG_FN_ABI:
        var route = FunctionRoute(EntryRef(medimg_fn_entry_v1, entry_ref_word(m, v, MEDIMG_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_TABLE_SLOT, medimg_host_table_v1)
        else:
            route.companion(_TABLE_SLOT, medimg_device_table_v1)
        return route^
    if table == SIGNAL_FN_ABI:
        var route = FunctionRoute(EntryRef(signal_fn_entry_v1, entry_ref_word(m, v, SIGNAL_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_TABLE_SLOT, signal_host_native_v1)
        else:
            route.companion(_TABLE_SLOT, signal_native_v1)
        return route^
    if table == NEURALOPS_FN_ABI:
        var route = FunctionRoute(EntryRef(neuralops_fn_entry_v1,
                                           entry_ref_word(m, v, NEURALOPS_FN_OPERATION_COUNT)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            route.companion(_NEURALOPS_TABLE_SLOT, neuralops_host_native_v1)
        else:
            route.companion(_NEURALOPS_TABLE_SLOT, neuralops_native_v1)
        return route^
    raise Error("RuntimeError: mojolearn core: no P3-F4 function row for table '" + table + "'")
