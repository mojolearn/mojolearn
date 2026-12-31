# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Use MAX buffers with Mojolearn."""
# Written by hand beside max.py (tools/tests/test_python_stubs.py compares the two).
from typing import Any

from max.driver import Buffer

from .. import ImportedProgram
from .._typing import NDArray

__all__ = ["run", "to_array", "to_buffer"]


def run(program: ImportedProgram, *buffers: Buffer) -> Buffer | tuple[Buffer, ...]:
    """Run an imported program on MAX buffers, on their accelerator, without a trip through host memory."""
def to_array(buffer: Any) -> NDArray:
    """Return a MAX buffer's data as a NumPy array."""
def to_buffer(result: Any) -> Buffer:
    """Return a Mojolearn result as a MAX buffer over the same memory."""
