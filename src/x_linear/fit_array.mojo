# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""An optional array of a linear estimator's fit (its FIT method's "arrays" in core/schema): SGD's coef_init and
intercept_init (x_linear/sgd_member.mojo) and Lars' Xy (x_linear/xlinear_member.mojo) read theirs here. Once per given
array per fit. No state."""
from core.abi.abi_core import MemberCall
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.admitted_cast_elements import admitted_cast_elements
from core.hotpath_impl import HP_F32, HP_F64

comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


def fit_array(call: _CallP, i: Int, estimator: String, name: String,
              mut held: List[Float32]) raises -> Tuple[Int, Int, Int]:
    """The fit's array i as (the address of its row-major float32 words, element count, rank); (0, 0, 0) when it is not
    given. A float64 array is converted once into `held`, which the caller keeps past its last read of the address."""
    if i >= call[].array_count or call[].arrays == 0:
        return (0, 0, 0)
    var address = _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    if address == 0:
        return (0, 0, 0)
    var dtype = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i])
    var code = dtype & 255
    if (code != MEMBER_F32 and code != MEMBER_F64) or (dtype & 256) != 0:
        raise Error("TypeError: mojolearn core C API: " + estimator + ".fit's " + name + " is a row-major float32 or "
            + "float64 array, got dtype word " + String(dtype))
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i])
    var count = 1
    var shape = _I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])
    for axis in range(rank):  # small-loop(the array's rank, at most 2)
        count *= Int(shape[unsafe_offset=axis])
    if code == MEMBER_F64:
        held = List[Float32](length=max(count, 1), fill=0.0)
        _ = admitted_cast_elements(address, HP_F64, Int(held.unsafe_ptr()), HP_F32, count)
        address = Int(held.unsafe_ptr())
    return (address, count, rank)
