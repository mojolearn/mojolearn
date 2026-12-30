# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column of the coordinate-descent entry
(solver/solver_entry_table.mojo has its operations and layouts), over the host
bodies of solver/mojolearn_solver_host_impl.mojo.
"""
from core.hostptr import f32_ptr
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from solver.solver_entry_table import SV_OP_CD_FIT, SV_OP_CD_PREDICT, sv_ops_check_spans
from solver.mojolearn_solver_host_impl import cd_fit_host_into, cd_predict_host_into


def solver_ops_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        sv_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        var r = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)
        if a[unsafe_offset=0] < 0:
            # THE FOLD X WORD (core/fold_x_device.mojo) names a device slot; the
            # host column reads host X only (core/cd_member.mojo sends it on GPU routes).
            raise Error("solver ops: the host column reads no device fold X word")
        if operation == SV_OP_CD_FIT and (a[unsafe_offset=1] < 0 or a[unsafe_offset=4] < 0):
            # THE PER-INPUT PINS (lane vdf-scope-pins): a fold y / weights word
            # names a device slot too; the host column reads host words only.
            raise Error("solver ops: the host column reads no device fold y or sample_weight word")
        if operation == SV_OP_CD_FIT:
            var has_sw = p[unsafe_offset=5] != 0
            if has_sw and a[unsafe_offset=4] == 0:
                raise Error("cd_fit: has_sample_weight needs the weight address as params[10]")
            var cp = f32_ptr(a[unsafe_offset=2])
            var ip = f32_ptr(a[unsafe_offset=3])
            r[] = cd_fit_host_into(a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=4] if has_sw else 0, cp, ip, p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3],
                                   Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]), p[unsafe_offset=4] != 0, has_sw, p[unsafe_offset=6] != 0,
                                   p[unsafe_offset=7] != 0, p[unsafe_offset=8], p[unsafe_offset=9] != 0, p[unsafe_offset=10], a[unsafe_offset=5])
        else:
            var op = f32_ptr(a[unsafe_offset=2])
            cd_predict_host_into(a[unsafe_offset=0], a[unsafe_offset=1], op, p[unsafe_offset=0], p[unsafe_offset=1], Float32(f[unsafe_offset=0]))
            r[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
