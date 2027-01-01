# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A helper module of the native checks: `fn_call`, a schema function run by name the way the C library runs one
(core/verify_run.mojo `_call_function`). No `main()` and no `test_*` here: a helper module, never a check file of its
own. Its one importer is checks/native_tests/w28_compose.mojo (cross_val_score by name).

THE REST OF THIS MODULE IS REMOVED (audit lane w80a-misc, 2026-12-14): the sessions, programs, file fixtures, ONNX
writers, optimizer arrays, dicts, calls with inputs and LM fixtures of lane checks-c. The parity_c checks that used
them moved to tests/native/ with their own copy (tests/native/parity_c_common2.mojo, linked over the Mojo adapter;
lane 7dafc7613b), and no module of src/ imports any of them (`git grep checks.native_tests.parity_c_common2`: only
w28_compose's `fn_call`). Recoverable at a115eb634e (whole file) and 63c97c0405^ (opt_step / opt_step_refusal).

Serial by nature: one call; the helper names its input lists again after the call that read them through an address
(AGENTS.md part 6).
"""
from checks.native_tests.testsuite_cases import require
from checks.native_tests.parity_b_common import Kw
from checks.native_tests.parity_c_common import Block
from core.result_store import ResultArray, result_at, result_release
from core.function_route import function_find, function_run, function_plan_at, function_sizes
from core.function_call import FunctionView, FUNCTION_SIZE_WORDS, FUNCTION_OUTPUT_SCALAR
from core.member_dtypes import MEMBER_F64


def fn_call(name: String, kw: Kw, array_keys: List[String], mut block: Block) raises -> List[ResultArray]:
    """Schema function `name` run by name with `kw` and the arrays of `block` under `array_keys` (a list array: its
    key once per item), as core/verify_run.mojo `_call_function` runs one: the arrays as ranked views, the visible
    SCALAR outputs as rank-0 float64 fields, then the RESULT's fields copied out and the RESULT released. An array
    the function writes in place (clip_grad_norm_'s grads) is read back from `block.bytes`."""
    var id = function_find(name)
    require(id >= 0, "no function named " + name + " in the core schema")
    var views = List[FunctionView](capacity=block.count())
    for j in range(block.count()):  # small-loop(the call's arrays: a few)
        views.append(FunctionView.ranked(Int(block.bytes[j].unsafe_ptr()), Int(block.ranks[j]),
                                         Int(block.dims[j].unsafe_ptr()) if len(block.dims[j]) > 0 else 0,
                                         Int(block.dtypes[j])))
    var plan = function_plan_at(id)
    var n_scalars = len(plan[].scalars)
    var scalars = List[Float64](length=n_scalars if n_scalars > 0 else 1, fill=0.0)
    var sizes = function_sizes(id, kw.keys, kw.values, array_keys, views)
    var handle = function_run(id, kw.keys, kw.values, array_keys, views, List[FunctionView](),
                              Int(scalars.unsafe_ptr()), n_scalars)
    block.keep()
    var out = List[ResultArray]()
    try:
        var s = 0
        var scalars_in_values = not plan[].layout.result_object
        for k in range(len(plan[].visible) if scalars_in_values else 0):  # small-loop(the visible outputs)
            ref o = plan[].layout.outputs[plan[].visible[k]]
            if o.kind != FUNCTION_OUTPUT_SCALAR:
                continue
            if sizes[FUNCTION_SIZE_WORDS * k + 1] >= 0 and s < len(scalars):
                var word = List[UInt8](length=8, fill=UInt8(0))
                MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(word.unsafe_ptr()))[] = scalars[s]
                out.append(ResultArray(o.name.copy(), MEMBER_F64, 0, 1, 0, word^))
            s += 1
        if handle != 0:
            var kept = result_at(handle)
            for f in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
                out.append(kept[].arrays[f].copy())
    except error:
        result_release(handle)
        raise error^
    result_release(handle)
    _ = len(scalars)
    _ = len(views)
    return out^
