# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The survx GPU image's typed-table words (lane typed-core-L8 wave 5), apart from the entry so the host door
(bindings/survx_run_door.mojo) reads them without importing the device bodies.

  SURVX_OP_DEVICE_RUN  a [request words address]  p [word count]  -> 0  (a read, survx/reads.mojo `ReadWords`, or a
                       fit request, survx/aj.mojo / finegray.mojo / aft.mojo; survx/survx_device.mojo
                       `survx_run_device`)"""

comptime SURVX_NATIVE_ABI = "mojolearn.survx.v1"
comptime SURVX_NATIVE_COUNT = 1
comptime SURVX_OP_DEVICE_RUN = 0
