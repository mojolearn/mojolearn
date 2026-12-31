# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The geostat GPU image's typed-table words (lane typed-core-L8 wave 4g), apart from the entry so the host door
(bindings/geostat_door.mojo) reads them without importing the device bodies."""

comptime GEOSTAT_NATIVE_COUNT = 1
comptime GEOSTAT_OP_DEVICE_RUN = 0

#: THE LENT WORD (lane w923): an optional last word of a RUN_VARIO or RUN_BINS request (geostat/run.mojo), written by the
#: function entry only (geostat/host_entry.mojo) for a call given an array on the device: which of its addresses are device
#: memory on the session's queue. The points, laid out (d, n) as GSTools gives them; the values; gamma; the pair counts;
#: the edges.
comptime GEO_LENT_POS = 1
comptime GEO_LENT_FIELD = 2
comptime GEO_LENT_GAMMA = 4
comptime GEO_LENT_COUNTS = 8
comptime GEO_LENT_EDGES = 16
#: the variogram's bin edges and its unit directions
comptime GEO_LENT_BINS = 32
comptime GEO_LENT_DIRS = 64
