# SPDX-License-Identifier: Apache-2.0
"""The safetensors reader's typed decisions, re-exported for the Python door (lane LM3, 2026-12-07).

The body moved into core, whole (`git mv`): transformer/checkpoint_plan.mojo, which the C library's safetensors
reader (transformer/safetensors_core.mojo: models.SafetensorsFile, models.Checkpoint) also runs (ONE BODY). This file
keeps the import path of bindings/causal_checkpoint_door.mojo, so no door is edited before the Python pass; that pass
imports from core and deletes this file.
"""
from transformer.checkpoint_plan import (
    checkpoint_header_length, checkpoint_offsets_check, checkpoint_itemsize, checkpoint_info_count, CheckpointReadPlan,
    checkpoint_read_plan, checkpoint_mapped_check, checkpoint_row_major, CHECKPOINT_HEADER_LIMIT,
)
