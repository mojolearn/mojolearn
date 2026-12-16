# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The conformal GPU image's typed-table words (lane typed-core-L8 wave 5), apart from the entry so the host door
(bindings/conformal_column_door.mojo) reads them without importing the device bodies.

  CONFORMAL_OP_DEVICE_RUN  a [request words address]  p [word count]  -> 0  (conformal/request.mojo words,
                           conformal/device.mojo `run_device`)"""

comptime CONFORMAL_NATIVE_ABI = "mojolearn.conformal.v1"
comptime CONFORMAL_NATIVE_COUNT = 1
comptime CONFORMAL_OP_DEVICE_RUN = 0
