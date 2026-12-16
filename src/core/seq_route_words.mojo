# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The member-store bit of a route's flags, alone (lane w55-layers, 2026-12-13). A leaf: no imports. Words only.

It was defined in core/seq_member_rows.mojo (the resident route's row reading: the arena cache, the x_sequence entry
table, the host pool), and core/scaler_route_words.mojo imported that module for this one word; through
core/member_route_rows.mojo that put the row reader and what only it reaches into 16 units of the split C library
that route no resident rows (tools/ops/core_reach.py hubs.tsv: 30 (file, unit) pairs, 6,822 lines x units).
core/seq_member_rows.mojo imports the word from here, so every module that names it there still does."""

#: `route.flags` bit: `route.fifth` is the image's member device store.
comptime SEQ_ROUTE_STORE = 1048576
