# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A TYPED LIST AS A FIELD OF A RESULT (lane w781, 2026-12-23): the one place where a function entry's words become the
bytes of a `ResultArray`. An entry hands over the list it computed and takes no address of its own (AGENTS.md "Reducing
unsafe memory operations is an engineering objective"). Beside core/result_array.mojo and not in it: that file is
compiled into every library, this one into the families that call it. Cost: one copy per field. No state."""
from std.memory import unsafe_memcpy
from std.sys.info import size_of
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.result_array import ResultArray


def result_bytes[dt: DType, source: Origin, //](src: Pointer[Scalar[dt], source], count: Int) -> List[UInt8]:
    """The bytes of the `count` words at `src` as a field's `data`: one copy."""
    var bytes = List[UInt8](unsafe_uninit_length=max(count * size_of[Scalar[dt]](), 8))
    if count > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr().unsafe_bitcast[Scalar[dt]](), src=src, count=count)
    return bytes^


def result_words[dt: DType, //](
    var name: String, words: List[Scalar[dt]], rank: Int = 1, cols: Int = 0
) -> ResultArray:
    """A field of `words` (float32, float64, int32 or int64), row-major: rank 0 its one word, rank 1 all of them, rank 2
    rows of `cols`."""
    comptime assert dt == DType.float32 or dt == DType.float64 or dt == DType.int32 or dt == DType.int64
    comptime code = MEMBER_F32 if dt == DType.float32 else (
        MEMBER_F64 if dt == DType.float64 else (MEMBER_I32 if dt == DType.int32 else MEMBER_I64))
    var count = len(words)
    var rows = 1
    if rank == 1:
        rows = count
    elif rank == 2:
        rows = count // max(cols, 1)
    return ResultArray(name^, code, rank, rows, cols if rank == 2 else 0, result_bytes(words.unsafe_ptr(), count))
