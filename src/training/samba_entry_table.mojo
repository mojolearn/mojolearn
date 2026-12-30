# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes of the neural primitive table (`PRIMITIVE_ABI_NAME`, core/native_descriptor_abi.mojo). Words only.

The table is training/native_primitive_dispatch.mojo `native_primitive_v1` on a GPU column and
training/host/native_primitive_dispatch.mojo `host_primitive_v1` on the CPU column; a caller holds the entry its unit
resolved (autograd/seam_nnrt_entries.mojo) and calls it with plain spans. (The slots per tier and vendor it was
published in went with the separate images: docs/TOMBSTONES.md NEURAL_ENTRY_TABLES.)
"""

# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (the Samba stack program's publication, core/samba_entry_table_programs.mojo, training/samba_program_entry.mojo)

comptime SAMBA_PRIMITIVE_OPERATIONS = 29

# Neural primitive operation ids (the dispatchers' `op` words).
comptime SAMBA_PRIM_EMBEDDING_FORWARD = 0
comptime SAMBA_PRIM_EMBEDDING_BACKWARD = 1
comptime SAMBA_PRIM_RMS_NORM_FORWARD = 2
comptime SAMBA_PRIM_RMS_NORM_BACKWARD = 3
comptime SAMBA_PRIM_LINEAR_FORWARD = 4
comptime SAMBA_PRIM_LINEAR_BACKWARD = 5
comptime SAMBA_PRIM_NEURAL_RNG = 6
comptime SAMBA_PRIM_CE_LOSS = 8
comptime SAMBA_PRIM_ACCUMULATE = 9  # (the ordered pair fold)
comptime SAMBA_PRIM_OPTIMIZER_STEP = 25  # (the per-call step)
