# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN of `Session.tensor`, `Session.ids` and `Session.state` (no Python): one admitted host input uploaded into
the session, declared as state for `Session.state`. Moved unchanged out of the ops door
(providers/python/autograd_ops_frontend_pyapi_door.mojo `ops_session_call_admitted_py`, the _SOP_TENSOR / _SOP_IDS /
_SOP_STATE branch; lane typed-core-L11 wave 6, FW-OPT), which keeps UNPACK (program_input: the array or sequence
admitted into a ProgramInput, the flags read) and PACK (the handle as an int)."""
from sequence.exec_trait import Exec
from autograd.ops_api import OpsSession
from autograd.program_io import ProgramInput


def session_input_tensor[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], input: ProgramInput, as_ids: Bool, state: Bool, requires_grad: Bool,
) raises -> Int:
    """The session handle of `input`, uploaded once: as int32 ids (`as_ids`: Session.ids, or Session.state with
    ids), as float32 state without a gradient (`state`), or as a float32 tensor with `requires_grad`
    (Session.tensor). `state` then declares the handle as the session's state. The caller keeps `input` (and the
    array it addresses) alive through the call."""
    var handle: Int
    if as_ids:
        handle = s.upload_ids(input.src, input.shape)
    elif state:
        handle = s.upload_nd(input.src, input.shape, False)
    else:
        handle = s.upload_nd(input.src, input.shape, requires_grad)
    if state:
        s.declare_state(handle)
    return handle
