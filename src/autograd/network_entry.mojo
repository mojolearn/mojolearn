# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY of the table "mojolearn.neuralops.network.v1" (lanes S7 and S7a, 2027-01-01): the calls behind PINN and DeepONet
(autograd/network_fit.mojo) and those behind PINO (autograd/pino_fit.mojo), each in a session of its own, which is closed when the call
ends, whatever ended it.

CARE: one session and one load of the equation's program a call; no loop here. State: none. Unsafe memory operations: none of its own (the
addresses of the request are read by the two modules)."""
from autograd.model_checkpoint import ops_load_program
from autograd.network_fit import network_evaluate_call, network_fit_call, network_init_call, network_residual_path
from autograd.network_fit_words import (
    I_QUANTITY, I_RESIDUAL, NETWORK_ADDRESSES, NETWORK_FLOATS, NETWORK_INTS, NETWORK_OP_BACKWARD, NETWORK_OP_EVALUATE, NETWORK_OP_FIT,
    NETWORK_OP_FIT_BACKWARD, NETWORK_OP_INIT, NETWORK_OP_PINO_BACKWARD, NETWORK_OP_PINO_EVALUATE, NETWORK_OP_PINO_FIT,
    NETWORK_OP_PINO_FIT_BACKWARD, NETWORK_OP_PINO_INIT,
)
from autograd.ops_api import OPS_DEVICE, OPS_HOST, ops_session, ops_session_close
from autograd.pino_fit import pino_evaluate_call, pino_fit_call, pino_init_call
from autograd.session_parts import _open_session
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, fn_floats, fn_ints
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec


def _run[E: Exec & Movable & Deinitable, KIND: Int](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    var sid = _open_session(False)
    try:
        # the equation's program is placed by the session's number, so before the session is lent to the operation
        var loaded = 0
        if q[unsafe_offset=I_RESIDUAL] != 0 and (
                operation == NETWORK_OP_FIT or operation == NETWORK_OP_PINO_FIT or operation == NETWORK_OP_FIT_BACKWARD
                or operation == NETWORK_OP_PINO_FIT_BACKWARD or q[unsafe_offset=I_QUANTITY] == 1):
            loaded = ops_load_program[E, KIND](sid, network_residual_path(q[unsafe_offset=I_RESIDUAL], String("mojolearn.neuralops")))
        var s = ops_session[E, KIND](sid)
        if operation == NETWORK_OP_INIT:
            network_init_call(s[], a, q, result)
        elif operation == NETWORK_OP_FIT:
            network_fit_call[E, False](s[], loaded, a, q, f, result)
        elif operation == NETWORK_OP_FIT_BACKWARD:
            network_fit_call[E, True](s[], loaded, a, q, f, result)
        elif operation == NETWORK_OP_PINO_FIT_BACKWARD:
            pino_fit_call[E, True](s[], loaded, a, q, f, result)
        elif operation == NETWORK_OP_EVALUATE:
            network_evaluate_call[E, False](s[], loaded, a, q, result)
        elif operation == NETWORK_OP_BACKWARD:
            network_evaluate_call[E, True](s[], loaded, a, q, result)
        elif operation == NETWORK_OP_PINO_INIT:
            pino_init_call(s[], a, q, f, result)
        elif operation == NETWORK_OP_PINO_FIT:
            pino_fit_call[E, False](s[], loaded, a, q, f, result)
        elif operation == NETWORK_OP_PINO_EVALUATE:
            pino_evaluate_call[E, False](s[], loaded, a, q, f, result)
        elif operation == NETWORK_OP_PINO_BACKWARD:
            pino_evaluate_call[E, True](s[], loaded, a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn neuralops network entry: unknown operation " + String(operation))
    finally:
        ops_session_close[E, KIND](sid)


def network_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                        sink: NativeDescriptorError) abi("C") -> Int:
    """The entry (module note), on this library's column."""
    try:
        if na != NETWORK_ADDRESSES or np != NETWORK_INTS or nf != NETWORK_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn neuralops network entry: the request layout differs")
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[HostExec, OPS_HOST](operation, fn_ints(aa), fn_ints(pp), fn_floats(ff), result)
        else:
            _run[DeviceExec, OPS_DEVICE](operation, fn_ints(aa), fn_ints(pp), fn_floats(ff), result)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
