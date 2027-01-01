# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RESIDENT STORE OPERATIONS, a leaf (core/transport_abi.mojo "A NEW OPERATION IS A LEAF"): sparse matrices whose parts
lie in slots or at device addresses. No import, no state: the numbers and the words of a join's part, moved unchanged
out of core/transport_abi.mojo (lane w1371), imported by the callers that ask and by the store that answers
(x_prep/store_transport_device.mojo, x_prep/store_transport_schema.mojo, x_prep/csr_join_device.mojo) only. Same
shippers as XP_DEV_CREATE."""

#: (lane w999) the entries of a slot's n x d float32 rows, the words that are not zero: with columns 0 the n + 1 int32 row
#: starts into `starts`, else the int32 columns and the float32 values into arrays sized by the starts, which are read back
#: from `starts` (x_prep/dense_entries_device.mojo). Same shippers.
comptime XP_DEV_ENTRIES = 24       # a: [starts, columns, values]     i: [id, n, d]           -> the number of entries
#: (audit w1095a) rows of a CSR matrix whose int32 row starts, int32 columns and float32 values are three slots: the rows
#: `numbers` names, in their order, repeats allowed, each row's entries in stored order, as three fresh slots whose ids go
#: into `made` (x_prep/csr_rows_device.mojo). Same shippers.
comptime XP_DEV_CSR_ROWS = 28      # a: [numbers int32, made int64 x 3]  i: [starts_id, columns_id, values_id, n, count] -> entries
#: (lane w1090) a fresh slot: the stored entries of a sparse n x n graph whose three parts lie at DEVICE addresses (float32
#: values, int32 indices, int32 pointers or COO rows; layout 1 CSR, 2 CSC, 3 COO), as float32 rows, columns and values, one
#: block after another (x_prep/edge_triples_device.mojo). Parts that are no such graph: -1, no slot. Same shippers.
comptime XP_DEV_EDGES = 31        # i: [values, indices, pointers, layout, n, stored] -> slot id, or -1
#: (lane w1108) one CSR of `parts` blocks of n rows side by side, a union's sparse answer (x_prep/csr_join_device.mojo), as
#: three fresh slots whose ids go into `made`. A part's seven integers: its kind, three slots, its columns, its entries and
#: the bits of the float32 its values are multiplied by. CSR_JOIN_ROWS: a CSR's int32 row starts, int32 columns and float32
#: values; CSR_JOIN_DENSE: the first slot's n x cols float32 rows, whose words that are not zero are its entries (the other
#: two slots and the entries unread). Same shippers.
comptime XP_DEV_CSR_JOIN = 37      # a: [made int64 x 3]              i: [n, parts, then seven integers a part] -> entries
comptime CSR_JOIN_PART_WORDS = 7
comptime CSR_JOIN_ROWS = 0
comptime CSR_JOIN_DENSE = 1
