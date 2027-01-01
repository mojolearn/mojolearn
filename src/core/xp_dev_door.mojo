# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A RESIDENT STORE OPERATION, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): THE DEVICE DOOR, device
work of several steps in one store call (lane w1185; x_prep/device_door.mojo; its first integer names the work:
core/io/door_numbers.mojo). No import, no state: one number, imported by the wrappers that ask and by the store that
answers only.

Until tools/ops/abi_split_apply.py is applied nothing asks it and the store's dispatch has no row for it: the store
refuses it as unknown, as it refuses every number it does not ship. The switch adds the row
(x_prep/store_transport_device.mojo) and the wrappers (tools/ops/abi_split_forms.txt); its shape is already in the
store's schema (x_prep/store_transport_schema.mojo)."""

#: the work and what it takes: core/io/door_numbers.mojo. Same shippers as XP_DEV_CREATE.
comptime XP_DEV_DOOR = 47         # a, i: core/io/door_numbers.mojo
