# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The geostat GPU image's typed-table words (lane typed-core-L8 wave 4g), apart from the entry so the host door
(bindings/geostat_door.mojo) reads them without importing the device bodies."""

comptime GEOSTAT_NATIVE_ABI = "mojolearn.geostat.v1"
comptime GEOSTAT_NATIVE_COUNT = 1
comptime GEOSTAT_OP_DEVICE_RUN = 0
