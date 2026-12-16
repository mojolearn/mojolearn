# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The chem GPU image's typed-table words (lane typed-core-L8 wave 4g), apart from the entry so the host door
(bindings/chem_door.mojo) reads them without importing the device bodies."""

comptime CHEM_NATIVE_ABI = "mojolearn.chem.v1"
comptime CHEM_NATIVE_COUNT = 1
comptime CHEM_OP_DEVICE_RUN = 0
