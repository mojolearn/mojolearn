# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed numeric promotion of admitted columns, and the one store of a promoted number (Arrow and pandas input)."""
from std.memory import bitcast
from core.cast_in import f64_to_f32_bits, CAST_KIND_UNSIGNED, CAST_KIND_SIGNED, CAST_KIND_FLOAT, CAST_KIND_BOOL
from core.admitted_convert import _lin_store

def sequence_promote(mut kind: String, mut size: Int, incoming: String, width: Int) raises:
    if (incoming != "b" and incoming != "i" and incoming != "u" and incoming != "f") or (
        incoming == "f" and width != 2 and width != 4 and width != 8
    ) or (incoming != "f" and width != 1 and width != 2 and width != 4 and width != 8):
        raise Error("TypeError: inputs must contain supported numeric scalars")
    if size == 0 or kind == "b":
        kind = incoming
        size = width
    elif incoming == "b":
        return
    elif kind == incoming:
        size = max(size, width)
    elif kind == "f" or incoming == "f":
        var integer_width = width if kind == "f" else size
        var float_width = size if kind == "f" else width
        # Numeric dtype promotion: half holds 8-bit integers, single holds
        # 16-bit integers; 32/64-bit integer mixtures use double precision.
        size = max(float_width, 2 if integer_width <= 1 else (4 if integer_width <= 2 else 8))
        kind = "f"
    else:
        var signed_width = size if kind == "i" else width
        var unsigned_width = size if kind == "u" else width
        if signed_width > unsigned_width:
            kind = "i"
            size = signed_width
        elif unsigned_width < 8:
            kind = "i"
            size = unsigned_width * 2
        else:
            kind = "f"
            size = 8


def sequence_kind_code(kind: String) -> Int:
    return CAST_KIND_FLOAT if kind == "f" else (CAST_KIND_SIGNED if kind == "i" else (CAST_KIND_BOOL if kind == "b" else CAST_KIND_UNSIGNED))


def _sequence_store(word: UInt64, kind: Int, target_kind: Int, width: Int,
    destination: Int, index: Int):
    """Item `index` of the destination: `word` of `kind` as `target_kind` of `width` bytes (a floating target is 4 or 8:
    core/arrow_table_plan.mojo `_table_written`)."""
    var bits = word
    if target_kind == CAST_KIND_FLOAT:
        var number = bitcast[DType.float64](word) if kind == CAST_KIND_FLOAT else (
            Float64(bitcast[DType.int64](word)) if kind == CAST_KIND_SIGNED else Float64(word))
        # array.array constructs a float from a Python number via C double;
        # preserve that double rounding for large integer inputs.
        bits = bitcast[DType.uint64](number)
        if width == 4:
            bits = UInt64(f64_to_f32_bits(bits))
    _lin_store(destination, index, width, bits)
