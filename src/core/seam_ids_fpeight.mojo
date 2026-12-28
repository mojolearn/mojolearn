# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BLOCK-SCALED FP8 AND FP4 UNPACKING'S SEAM WORDS (audit w965a, 2026-12-27; seam ids 810-819): the numbers a family
unit's call into the reduced operands' unit (capi/split/unit_operands.mojo) carries through `core/split_unit.mojo` SPLIT_OP_SEAM. Constants only, no
import: the single form (training/seam_mx_unpack.mojo), its split form (capi/split/front/training/seam_mx_unpack.mojo) and
the unit root import it; it is never overlaid."""

#: A block-scaled tensor unpacked on the host: ints 1 .. 6 the addresses of the values, codes and scales, rows, cols, the
#: element format (gemm/mx_words.mojo). Once a tensor of a model load.
comptime SEAM_MX_UNPACK_HOST = 810
#: The same on the caller's device context: addresses 0 .. 3 the DeviceContext and the DeviceBuffers of the values (uint32
#: words), codes and scales, borrowed for the call; ints 1 .. 3 rows, cols, the element format. One launch, enqueued. Once a
#: tensor of a model load.
comptime SEAM_MX_UNPACK_DEVICE = 811
