# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The refusal words of an embedding index that does not fit int32. Lookup and
# duplicate-gradient folds remain in the existing embedding kernels.
from core.hotpath_impl import _refused


def _embedding_refusal[source: DType](addr: Int, count: Int) raises:
    var words = MutPointer[Scalar[source], MutUntrackedOrigin](unsafe_from_address=addr)
    for i in range(count):
        var value = words[unsafe_offset=i]
        if _refused[source, DType.int32, 1](value):
            comptime if source.is_floating_point():
                if value != value:
                    raise Error("ValueError: cannot convert float NaN to integer")
            raise Error("OverflowError: embedding index does not fit int32")
    raise Error("RuntimeError: the native index cast refused without an invalid input")


def embedding_cast_refusal(addr: Int, code: Int, count: Int) raises:
    if code == 0:
        _embedding_refusal[DType.float32](addr, count)
    elif code == 1:
        _embedding_refusal[DType.float64](addr, count)
    elif code == 3:
        _embedding_refusal[DType.int64](addr, count)
    elif code == 4:
        _embedding_refusal[DType.uint32](addr, count)
    elif code == 8:
        _embedding_refusal[DType.float16](addr, count)
    else:
        raise Error("RuntimeError: an exactly representable native index cast refused")
