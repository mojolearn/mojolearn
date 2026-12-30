# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The slots of a Ridge or LinearRegression route (core/device_route.mojo `DeviceRoute`), filled once per estimator by
the family's route rows (glm/member_route_rows_own.mojo, glm/ridge_named_route.mojo): `entry` is the fit entry,
`second` the predict entry, `third` Ridge's weighted and one-column solve (`has_third`), `fourth` LinearRegression's
TSQR table (`has_fourth`), `fifth` the R^2 metrics program (`has_fifth`). `key_mode` / `key_vendor` are the words the
entries' layout words carry; `mode` / `vendor` the route's own."""
from core.entry_table import EntryRef, entry_ref_word
from glm.linear_fit_types import LINEAR_FIT_OPERATION_COUNT
from core.native_descriptor_abi import NativeDescriptorCall
from x_decomp.descriptor_schema import XD_OPERATION_COUNT
from core.device_route import DeviceRoute


@always_inline
def linear_route_slots(mut route: DeviceRoute, mode: Int, vendor: Int, fit: NativeDescriptorCall,
                       predict: NativeDescriptorCall, key_mode: Int, key_vendor: Int):
    """The fit (`entry`) and predict (`second`) slots and the route's mode and vendor words."""
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(fit, entry_ref_word(key_mode, key_vendor, LINEAR_FIT_OPERATION_COUNT))
    route.second = EntryRef(predict, entry_ref_word(key_mode, key_vendor, 1))
    route.has_second = True


@always_inline
def linear_route_weighted_slot(mut route: DeviceRoute, entry: NativeDescriptorCall, key_mode: Int, key_vendor: Int):
    """Ridge's weighted / one-column / multi-target solve (`third`)."""
    route.third = EntryRef(entry, entry_ref_word(key_mode, key_vendor, 1))
    route.has_third = True


@always_inline
def linear_route_tsqr_slot(mut route: DeviceRoute, entry: NativeDescriptorCall, key_mode: Int, key_vendor: Int):
    """LinearRegression's TSQR table (`fourth`; x_linear/tsqr_descriptor_*.mojo, XD_OPERATION_COUNT operations)."""
    route.fourth = EntryRef(entry, entry_ref_word(key_mode, key_vendor, XD_OPERATION_COUNT))
    route.has_fourth = True
