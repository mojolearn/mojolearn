# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CPU-only residual-dropout forward/backward with the exact shared graph."""
from std.math import isfinite
from checks.numerics import ftz
from training.residual_dropout_contract import residual_dropout_admit,nn_dropout_cell
comptime _HP = MutPointer[Float32,MutUntrackedOrigin]


def residual_dropout_host[BACKWARD: Bool](first: _HP,second: _HP,x: _HP,residual: _HP,
    n: Int,offset: Int,p: Float32,seed_lo: Int,seed_hi: Int,stream: Int) raises -> Int:
    var scale = residual_dropout_admit(n,offset,p,seed_lo,seed_hi,stream)
    for i in range(n):
        if not isfinite(x[unsafe_offset=i]):
            raise Error("residual_dropout refuses nonfinite input")
        comptime if not BACKWARD:
            if not isfinite(residual[unsafe_offset=i]):
                raise Error("residual_dropout refuses nonfinite residual")
    # Match device failure behavior: produce into owned temporary output,
    # then publish only after the entire layer's finite-output admission.
    var output = List[Float32](length=n,fill=Float32(0))
    var dside = List[Float32](length=n if BACKWARD else 0,fill=Float32(0))
    var dropped = List[Float32](length=n,fill=Float32(0))
    for i in range(n):
        dropped[i] = nn_dropout_cell(x[unsafe_offset=i],p,scale,UInt32(seed_lo),UInt32(seed_hi),UInt32(stream),offset+i)
    for i in range(n):
        comptime if BACKWARD:
            output[i] = dropped[i]
            dside[i] = x[unsafe_offset=i]
        else:
            output[i] = ftz(ftz(residual[unsafe_offset=i])+ftz(dropped[i]))
    for i in range(n):
        if not isfinite(output[i]):
            raise Error("residual_dropout produced a nonfinite output")
    for i in range(n):
        first[unsafe_offset=i] = output[i]
        comptime if BACKWARD:
            second[unsafe_offset=i] = dside[i]
    return n
