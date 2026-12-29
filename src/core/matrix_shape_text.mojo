# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A matrix's shape as NumPy prints it, for the refusals that name one. A leaf, no import, no state."""


def matrix_shape_text(rows: Int, cols: Int) -> String:
    """(rows, cols)."""
    return "(" + String(rows) + ", " + String(cols) + ")"
