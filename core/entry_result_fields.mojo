# SPDX-License-Identifier: Apache-2.0
"""RESULT FIELDS MINTED BY A TYPED FUNCTION ENTRY (lane audit-p3-f2b, 2026-12-06). A function whose Python result has
a shape the call layout cannot state from the dims alone (a table of n_features x a bound known only after the run,
a shape that follows the rank the caller gave, a ragged list, a list of texts) has its entry mint the RESULT itself:
the mechanism of ~/mojolearn-evidence/briefs-20261206/audit-p3-f3b-RESULT.md SN2 ("entry_result": the entry mints the
RESULT; the call body returns that handle as the call's RESULT), the one used by x_fft/fn_entry.mojo `_mint` and the
F2a stats entry. A TEXT field is W1C-CORE's decision (a): dtype SCHEMA_DTYPE_TEXT (5), `rows` NUL-ended UTF-8 values
back to back, cols 0, rank 1 (core/result_store.mojo RESULT_DTYPE_TEXT on lane/w1c-core).

Each helper builds ONE field: a scalar (rank 0), a vector (rank 1, cols 0) or a row-major matrix (rank 2) of the
bytes the entry wrote. Once per field per call; no loop over elements here but the TEXT bytes' copy. No state.
"""
from core.member_abi import MEMBER_F64, MEMBER_I64
from core.member_schema_types import SCHEMA_DTYPE_TEXT
from core.result_store import ResultArray, result_item_bytes, result_mint


def field_bytes(count: Int, dtype: Int) -> List[UInt8]:
    """Zeroed bytes for `count` elements of `dtype` (at least one byte: an address the entry may hand out)."""
    return List[UInt8](length=max(count * result_item_bytes(dtype), 1), fill=UInt8(0))


def field_f64(name: String, value: Float64) -> ResultArray:
    """A float64 scalar field (rank 0)."""
    var data = field_bytes(1, MEMBER_F64)
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[0] = value
    return ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^)


def field_i64(name: String, value: Int) -> ResultArray:
    """An int64 scalar field (rank 0)."""
    var data = field_bytes(1, MEMBER_I64)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[0] = Int64(value)
    return ResultArray(name.copy(), MEMBER_I64, 0, 1, 0, data^)


def field_vector(name: String, dtype: Int, rows: Int, var data: List[UInt8]) -> ResultArray:
    """A vector field (rank 1) of `rows` elements the entry wrote into `data` (field_bytes(rows, dtype))."""
    return ResultArray(name.copy(), dtype, 1, rows, 0, data^)


def field_matrix(name: String, dtype: Int, rows: Int, cols: Int, var data: List[UInt8]) -> ResultArray:
    """A row-major matrix field (rank 2, rows x cols) the entry wrote into `data` (field_bytes(rows * cols, dtype))."""
    return ResultArray(name.copy(), dtype, 2, rows, cols, data^)


def field_text(name: String, values: List[String]) -> ResultArray:
    """A TEXT field (rank 1): the values NUL-ended back to back (none: zero values, one NUL-free empty buffer)."""
    var data = List[UInt8]()
    for i in range(len(values)):  # small-loop(the field's values: model-sized)
        var bytes = values[i].as_bytes()
        for k in range(len(bytes)):  # small-loop(one value's bytes)
            data.append(bytes[k])
        data.append(UInt8(0))
    return ResultArray(name.copy(), SCHEMA_DTYPE_TEXT, 1, len(values), 0, data^)


def fields_mint(var fields: List[ResultArray]) raises -> Int:
    """The RESULT handle of the fields (the call body answers it as the call's RESULT: audit-p3-f3b SN2)."""
    return result_mint(-1, fields^)
