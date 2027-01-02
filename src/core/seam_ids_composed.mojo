# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAMS OF THE UNIT `composed` (lane w1474, 2027-01-02; core/split_unit.mojo SPLIT_OP_SEAM): the one compiled evaluator of a stored
program, asked by the families' units. Words alone."""

# ---- composed/seam_composed.mojo: one call of a function whose body is a stored program (composed/run.mojo), asked by its entry once a call.
#: addresses [the caller's ComposedAsk (core/composed_ask.mojo), which is read until this returns]; no ints after the id; no answer word.
comptime SEAM_COMPOSED_RUN = 820
# ---- composed/seam_points.mojo: the entry of a caller's saved program at many points, its values and its slopes (composed/points.mojo
# `points_entry_v1`), asked by a family once a call of its function, and then called straight, once a launch (core/points_ask.mojo).
#: addresses [the caller's Int (assigned the entry's address)]; no ints after the id; no answer word.
comptime SEAM_COMPOSED_POINTS = 821
