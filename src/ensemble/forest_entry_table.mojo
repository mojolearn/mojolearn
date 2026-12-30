# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The family word of the forest store transports (ensemble/forest_store_transport.mojo): RandomForest or ExtraTrees.
The forest entries themselves are named by the route rows (ensemble/member_route_rows_forest.mojo).
"""
comptime FOREST_TABLE_RF = 0
comptime FOREST_TABLE_ET = 1
