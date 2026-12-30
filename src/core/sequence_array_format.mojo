# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Float32 output formatting for the sequence tensor's native array protocol.
# This is output preparation, not an optimizer/training kernel.
# The digits are core/float_text.mojo's, exact by integer arithmetic: the same
# text on every machine (they were the C library's, in a locale set for each
# number). NumPy's rules choose the notation.
from core.float_text import numpy_scalar_text, schema_float_g
from std.memory import bitcast


def numpy_legacy_text(value: Float64, digits: Int) -> String:
    """NumPy's 1.13 legacy notation of a finite value ('%.<digits>g', with ".0"
    behind an integral digit string)."""
    var text = schema_float_g(value, digits)
    if text.find(".") < 0 and text.find("e") < 0:
        text += ".0"
    return text^


def sequence_float_text(bits: UInt32, print_mode: Int = 2147483647) raises -> String:
    """Shortest decimal that round-trips to this binary32, in NumPy's
    scalar notation, with its configured legacy print mode. The notation is
    chosen from the value itself, not its digits, including values just below
    1e-4."""
    var value = Float64(bitcast[DType.float32](bits))
    if print_mode <= 113 and value - value == 0.0:
        # NumPy scalartypes.c.src FLOATPREC_STR=6 in its 1.13 legacy
        # formatting contract.
        return numpy_legacy_text(value, 6)
    # NumPy1.26--2.2 used 1e16 for float32;2.3 introduced 1e6 while
    # retaining 1e16 for legacy<=2.2. This is scalar notation, not a
    # workload-size threshold or a numerical-kernel dispatch rule.
    return numpy_scalar_text(value, 4, Float64(1e16) if print_mode <= 202 else Float64(1e6))


def sequence_write_text(bits: UInt32, destination: Int, width: Int, unicode: Bool, little: Bool, print_mode: Int = 2147483647) raises:
    var text = sequence_float_text(bits, print_mode)
    var out = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=destination)
    var count = min(text.byte_length(), width // 4 if unicode else width)
    for index in range(width):
        out[index] = 0
    for index in range(count):
        out[index * 4 + (0 if little else 3) if unicode else index] = UInt8(text.unsafe_ptr()[index])
