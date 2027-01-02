# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The flows behind the C interface: the table "mojolearn.flow.functions.v1" (core/schema/functions/pde_flow.json; the request: flow/request.mojo).

  0 navier_stokes_2d, 1 navier_stokes_2d_vjp, 2 navier_stokes_3d, 3 navier_stokes_3d_vjp     flow/navier_entry.mojo
  4 reaction_diffusion, 5 reaction_diffusion_vjp                                             flow/reaction.mojo
  6 darcy, 7 darcy_vjp                                                                       flow/darcy.mojo
  8 navier_stokes_walls, 9 navier_stokes_walls_vjp                                           flow/walls.mojo
  10 finite_volume, 11 finite_volume_vjp                                                     flow/volume_entry.mojo
  12 lattice_boltzmann, 13 lattice_boltzmann_vjp                                             flow/lattice.mojo

The column is chosen here, once: the host's cores, or the session's device. So is the word of every number, float32 or, with dtype='float64', a binary64 in 64 bits:
one body, two instances (pkpd/width_steps.mojo). Python-free; no state."""
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_floats, f5_ints
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from flow.darcy import darcy, darcy_vjp
from flow.lattice import lattice_boltzmann, lattice_boltzmann_vjp
from flow.navier_entry import navier_stokes, navier_stokes_vjp
from flow.reaction import reaction_diffusion, reaction_diffusion_vjp
from flow.request import FLOW_FN_ADDRESSES, FLOW_FN_FLOATS, FLOW_FN_INTS, asks_wide
from flow.volume_entry import finite_volume, finite_volume_vjp
from flow.walls import navier_stokes_walls, navier_stokes_walls_vjp

comptime FLOW_FN_ABI = "mojolearn.flow.functions.v1"
comptime FLOW_FN_OPERATION_COUNT = 14  # one past the highest code
comptime FLOW_FN_OPERATIONS = "0 navier_stokes_2d -;1 navier_stokes_2d_vjp -;2 navier_stokes_3d -;3 navier_stokes_3d_vjp -;4 reaction_diffusion -;5 reaction_diffusion_vjp -;6 darcy -;7 darcy_vjp -;8 navier_stokes_walls -;9 navier_stokes_walls_vjp -;10 finite_volume -;11 finite_volume_vjp -;12 lattice_boltzmann -;13 lattice_boltzmann_vjp -"


def _run[DEVICE: Bool, W: DType](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == 0 or operation == 2:
        navier_stokes[DEVICE, W](a, q, f, 2 + operation // 2, result)
    elif operation == 1 or operation == 3:
        navier_stokes_vjp[DEVICE, W](a, q, f, 2 + operation // 2, result)
    elif operation == 4:
        reaction_diffusion[DEVICE, W](a, q, f, result)
    elif operation == 5:
        reaction_diffusion_vjp[DEVICE, W](a, q, f, result)
    elif operation == 6:
        darcy[DEVICE, W](a, q, f, result)
    elif operation == 7:
        darcy_vjp[DEVICE, W](a, q, f, result)
    elif operation == 8:
        navier_stokes_walls[DEVICE, W](a, q, f, result)
    elif operation == 9:
        navier_stokes_walls_vjp[DEVICE, W](a, q, f, result)
    elif operation == 10:
        finite_volume[DEVICE, W](a, q, f, result)
    elif operation == 11:
        finite_volume_vjp[DEVICE, W](a, q, f, result)
    elif operation == 12:
        lattice_boltzmann[DEVICE, W](a, q, result)
    elif operation == 13:
        lattice_boltzmann_vjp[DEVICE, W](a, q, result)
    else:
        raise Error("RuntimeError: mojolearn flow entry: unknown operation " + String(operation))


def flow_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                     sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.flow.functions.v1" (module note)."""
    try:
        if na != FLOW_FN_ADDRESSES or np != FLOW_FN_INTS or nf != FLOW_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn flow entry: the request layout differs")
        var q = f5_ints(pp)
        if asks_wide(q):
            _run[not MEMBER_ROUTE_COLUMN_HOST, DType.uint64](operation, f5_ints(aa), q, f5_floats(ff), result)
        else:
            _run[not MEMBER_ROUTE_COLUMN_HOST, DType.float32](operation, f5_ints(aa), q, f5_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
