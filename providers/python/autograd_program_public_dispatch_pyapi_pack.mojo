# SPDX-License-Identifier: Apache-2.0
# The owning Session image completes the whole public Program operation.
# The PACK half of the former `providers/python/autograd_program_public_dispatch_pyapi.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `providers/python/autograd_program_public_dispatch_pyapi_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type, py_setitem
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_json_door import native_path
from sequence.exec_trait import Exec
from autograd.ops_api import ops_session
from autograd.control_checkpoint import control_save
from providers.python.autograd_program_owner_pyapi_door import program_owner_fields, program_native_sequence, program_release_fields
from providers.python.autograd_program_arrays_pyapi_door import program_numeric_scalar, program_admit_value, uint64_input
from providers.python.autograd_program_pyapi_door import ops_program_execute_py, ops_program_inspect_py, ops_program_fit_native_py, fit_stop_options, _integer, ops_program_fit_source_py
from providers.python.autograd_program_pyapi_door import ops_program_fit_extras_py  # scvi-2
from providers.python.autograd_program_control_pyapi_pack import ops_program_control_py, ops_program_decode_py
from providers.python.autograd_program_control_grad_pyapi_pack import ops_program_control_vjp_py
from providers.python.autograd_program_save_pyapi_door import ops_program_save_fields_py
from providers.python.autograd_owned_program_public_pyapi_door import ops_owned_program_create_request_py


from providers.python.autograd_program_public_dispatch_pyapi_unpack import (
    _arguments,
    _option,
)
from bindings.autograd_keys_unpack import (
    autograd_keys,
    AUTOGRAD_OPN_FREE,
    AUTOGRAD_OPN_PARTITION,
    AUTOGRAD_OPN_DISTRIBUTE,
    AUTOGRAD_OPN_RUN,
    AUTOGRAD_OPN_PROFILE,
    AUTOGRAD_OPN_RUN_DYNAMIC,
    AUTOGRAD_OPN_INSPECT,
    AUTOGRAD_OPN_RUN_IF,
    AUTOGRAD_OPN_WHILE_LOOP,
    AUTOGRAD_OPN_VJP_IF,
    AUTOGRAD_OPN_VJP_WHILE,
    AUTOGRAD_OPN_DECODE,
    AUTOGRAD_OPN_FIT,
    AUTOGRAD_OPN_FIT_IF,
    AUTOGRAD_OPN_SAVE,
    AUTOGRAD_OPN_SAVE_CONTROL,
    AUTOGRAD_OPN_SAVE_TRAINING,
)
from autograd.program_training_checkpoint import program_training_save
from providers.python.batch_source_pyapi_door import batch_source_training_part
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item


def _component(owner: PythonObject, session: PythonObject) raises -> PythonObject:
    var fields = program_owner_fields(owner)
    var nk = autograd_keys()
    if py_item(fields, nk[].k__s) is not session:
        raise Error("ValueError: control and training components must belong to the same session")
    return PythonObject(_integer(py_item(fields, nk[].k__id), "program", 1))


def ops_program_public_execute_py[E: Exec & Movable & Deinitable, KIND: Int](
    session: PythonObject, state: PythonObject, request: PythonObject,
) raises -> PythonObject:
    _arguments(request, 5)
    var owner = request[0]
    var fields = request[1]
    var output_fields = request[2]
    if py_type(fields) is not py_type(Python.dict()) or py_type(output_fields) is not py_type(Python.dict()):
        raise Error("TypeError: Program requires native captured storage")
    if output_fields is not program_owner_fields(owner):
        raise Error("TypeError: Program output storage differs from its admitted owner")
    var keys = py_call(native_loaded_module("builtins").list, fields)
    for i in range(len(keys)):  # driver-loop: direct native callers cannot supply key comparison callbacks
        if py_type(keys[i]) is not py_type(PythonObject("")):
            raise Error("TypeError: Program snapshot requires native string keys")
    var nk = autograd_keys()
    if py_item(fields, nk[].k__id) is not py_item(output_fields, nk[].k__id):
        raise Error("TypeError: Program snapshot differs from its admitted handle")
    if py_item(fields, nk[].k__id) is not None and py_type(py_item(fields, nk[].k__id)) is not py_type(PythonObject(0)):
        raise Error("TypeError: Program handle requires an exact native integer")
    if py_type(request[3]) is not py_type(PythonObject("")):
        raise Error("TypeError: Program requires an exact operation string")
    var name = py_op_code(nk[].ops, request[3])
    var args = request[4]
    if py_item(fields, nk[].k__s) is not session or py_item(output_fields, nk[].k__s) is not session:
        raise Error("ValueError: Program belongs to another Session")
    if name == AUTOGRAD_OPN_FREE:
        _arguments(args, 0)
        if py_item(state, nk[].k__id) is not None and py_item(fields, nk[].k__id) is not None:
            var s = ops_session[E, KIND](Int(py=py_item(state, nk[].k__id)))
            s[].program_free(_integer(py_item(fields, nk[].k__id), "program", 1))
        py_setitem(output_fields, nk[].k__id, PythonObject(None))
        return PythonObject(None)
    if py_item(state, nk[].k__id) is None:
        raise Error("ValueError: this session is closed")
    var sid = py_item(state, nk[].k__id)
    var pid = PythonObject(_integer(py_item(fields, nk[].k__id), "program", 1))
    if name == AUTOGRAD_OPN_PARTITION or name == AUTOGRAD_OPN_DISTRIBUTE:
        _arguments(args, 2)
        return ops_owned_program_create_request_py(state, Int(py=pid), String(py=request[3]), args)
    if name == AUTOGRAD_OPN_RUN or name == AUTOGRAD_OPN_PROFILE or name == AUTOGRAD_OPN_RUN_DYNAMIC:
        _arguments(args, 4)
        program_native_sequence(args[0])
        for i in range(1, 4):  # small-loop(3: native execution flags)
            _option(args[i])
        return ops_program_execute_py[E, KIND](sid, pid, sid, args[0], args[1], args[2], args[3])
    if name == AUTOGRAD_OPN_INSPECT:
        _arguments(args, 1)
        _option(args[0])
        return ops_program_inspect_py[E, KIND](sid, pid, args[0])
    if name == AUTOGRAD_OPN_RUN_IF or name == AUTOGRAD_OPN_WHILE_LOOP or name == AUTOGRAD_OPN_VJP_IF or name == AUTOGRAD_OPN_VJP_WHILE:
        _arguments(args, 7)
        var condition = _component(args[0], session)
        if (name == AUTOGRAD_OPN_RUN_IF or name == AUTOGRAD_OPN_VJP_IF) and args[1] is None:
            raise Error("TypeError: a conditional Program operation requires an otherwise Program")
        var other = PythonObject(0)
        if args[1] is not None:
            other = _component(args[1], session)
        program_native_sequence(args[2])
        var limit = PythonObject(_integer(args[3], "max_iterations", 0))
        _option(args[4])
        if name == AUTOGRAD_OPN_VJP_IF or name == AUTOGRAD_OPN_VJP_WHILE:
            # Type admission precedes the VJP's len/index of multi-output seeds
            # and handle selections; buffer metadata is captured by its input
            # owner once, when it is consumed.
            program_admit_value(args[5])
            program_admit_value(args[6])
            return ops_program_control_vjp_py[E, KIND](sid, pid,
                Python.tuple(sid, condition, sid, other, args[5], args[6]), args[2], limit)
        if name == AUTOGRAD_OPN_WHILE_LOOP:
            # args[5]: check_every (None = 0: the loop's chunk rule, lane x1b),
            # args[6]: iteration (None = False)
            var every = 0
            if args[5] is not None:
                every = _integer(args[5], "check_every", 1)
            var iteration = False
            if args[6] is not None:
                _option(args[6])
                iteration = Bool(py=args[6])
            return ops_program_control_py[E, KIND](sid, pid, condition, other, sid, sid, args[2], limit, args[4],
                                                   every, iteration)
        return ops_program_control_py[E, KIND](sid, pid, condition, other, sid, sid, args[2], limit, args[4])
    if name == AUTOGRAD_OPN_DECODE:
        # lane x1: args (arrays, n, unroll, iteration, state)
        _arguments(args, 5)
        program_native_sequence(args[0])
        var n = PythonObject(_integer(args[1], "n", 0))
        # unroll None = 0: the loop's chunk rule (lane x1b)
        var unroll = 0 if args[2] is None else _integer(args[2], "unroll", 1)
        _option(args[3])
        if args[4] is not None and py_type(args[4]) is not py_type(Python.dict()):
            raise Error("TypeError: decode state must be a dict of state handle -> array, or None")
        return ops_program_decode_py[E, KIND](sid, pid, args[0], n, unroll, Bool(py=args[3]), args[4])
    if name == AUTOGRAD_OPN_FIT or name == AUTOGRAD_OPN_FIT_IF:
        # lane scvi-2: Program.fit passes a seventh item, (schedule, validation, validation_targets,
        # validation_program, check_val_every_n_epoch); with a schedule or validation it takes the EXTRAS entry
        var extra = PythonObject(None)
        if name == AUTOGRAD_OPN_FIT and len(args) == 7:
            _arguments(args, 7)
            _arguments(args[6], 5)
            if args[6][0] is not None or args[6][1] is not None:
                extra = args[6]
        else:
            _arguments(args, 6)
        var condition = 0
        var otherwise = 0
        if name == AUTOGRAD_OPN_FIT_IF:
            condition = Int(py=_component(args[0], session))
            otherwise = Int(py=_component(args[1], session))
        program_native_sequence(args[2])
        var options = args[4]
        _arguments(options, 10)
        program_admit_value(options)
        if py_type(options[2]) is not py_type(PythonObject("")):
            raise Error("TypeError: Program loss requires an exact native string")
        _option(options[5])
        _option(options[7])
        var replaced = Python.tuple("loss_curve_", "n_iter_", "branch_counts_") if name == AUTOGRAD_OPN_FIT_IF else Python.tuple("loss_curve_", "n_iter_")
        program_release_fields(output_fields, replaced)
        # lane batch-source: args[5] = (source, steps); a source replaces the arrays (fit only)
        var streamed = args[5]
        _arguments(streamed, 2)
        if streamed[0] is not None:
            if extra is not None:
                raise Error("ValueError: Program.fit(source=) does not take schedule= or validation=")
            if name == AUTOGRAD_OPN_FIT_IF:
                raise Error("ValueError: Program.fit_if does not take a source")
            if len(args[2]) != 0:
                raise Error("ValueError: Program.fit(source=) takes no arrays: the source supplies every input")
            var sresult = ops_program_fit_source_py[E, KIND](sid, pid, streamed[0], streamed[1], args[3],
                options[0], options[1], options[2], options[3], options[7], 0, 0, options[8] is not None,
                options[4], options[5], options[6])
            py_setitem(output_fields, nk[].k_loss_curve_, sresult[0])
            py_setitem(output_fields, nk[].k_n_iter_, sresult[1])
            return owner
        if streamed[1] is not None:
            raise Error("ValueError: Program.fit steps applies to a source (source=)")
        var stop = fit_stop_options(options)
        if extra is not None:
            var vpid = 0 if extra[3] is None else Int(py=_component(extra[3], session))
            var xresult = ops_program_fit_extras_py[E, KIND](sid, pid, args[2], args[3],
                options[0], options[1], options[2], options[3], options[4], options[5], options[6], options[7],
                stop[0], stop[1], extra, vpid)
            py_setitem(output_fields, nk[].k_loss_curve_, xresult[0])
            py_setitem(output_fields, nk[].k_n_iter_, xresult[1])
            py_setitem(output_fields, PythonObject("validation_curve_"), xresult[2])
            return owner
        var result = ops_program_fit_native_py[E, KIND](sid, pid, args[2], args[3],
            options[0], options[1], options[2], options[3], options[4], options[5], options[6], options[7],
            condition, otherwise, stop[0], stop[1])
        py_setitem(output_fields, nk[].k_loss_curve_, result[0])
        py_setitem(output_fields, nk[].k_n_iter_, result[1])
        if name == AUTOGRAD_OPN_FIT_IF:
            py_setitem(output_fields, nk[].k_branch_counts_, result[2])
        return owner
    if name == AUTOGRAD_OPN_SAVE:
        # (path,) or (path, verify): `verify` False skips the seeded replay
        # and the sidecar (row N167: checkpoints saved in a loop).
        var replay = True
        if py_type(args) is py_type(Python.tuple()) and len(args) == 2:
            if py_type(args[1]) is not py_type(PythonObject(True)):
                raise Error("TypeError: Program.save verify must be True or False")
            replay = Bool(py=args[1])
        else:
            _arguments(args, 1)
        return ops_program_save_fields_py[E, KIND](fields, state, args[0], output_fields, replay)
    if name == AUTOGRAD_OPN_SAVE_TRAINING:
        # lane batch-source: (path, optimizer, source) -> the byte count; one file holds the graph, parameters,
        # optimizer groups and states, schedule and the source's consumed position
        _arguments(args, 3)
        var opt = _integer(args[1], "optimizer", 1)
        var part = batch_source_training_part(args[2])
        var file = native_path(args[0])
        return PythonObject(program_training_save[E, KIND](Int(py=sid), Int(py=pid), opt, String(py=file), part))
    if name == AUTOGRAD_OPN_SAVE_CONTROL:
        _arguments(args, 6)
        var condition = Int(py=_component(args[1], session))
        var loop = args[2] is None
        var other = 0
        var limit = 0
        if loop:
            limit = _integer(args[3], "max_iterations", 0)
        else:
            other = Int(py=_component(args[2], session))
        var optimizer = 0 if args[4] is None else _integer(args[4], "optimizer", 1)
        var seed = uint64_input(args[5], "seed")
        var path = native_path(args[0])
        return PythonObject(control_save[E, KIND](Int(py=sid), Int(py=sid), Int(py=pid),
            Int(py=sid), condition, loop, 0 if loop else Int(py=sid), other,
            args[3] is not None, limit, String(py=path), optimizer, seed))
    raise Error("ValueError: unsupported native Program operation " + String(py=request[3]))
