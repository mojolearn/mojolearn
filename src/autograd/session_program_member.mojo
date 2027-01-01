# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROGRAM'S METHODS OF THE NN_SESSION MEMBER, all but the fits (audit w981a, 2026-12-28: moved unchanged out of
autograd/session_member.mojo; autograd/session_parts.mojo THE CALL OF A PART): run, profile, run_dynamic, inspect,
validate, describe, io_layout, run_if, while_loop, decode, vjp_if, vjp_while, the three saves and free, of a Program or an
ImportedProgram; and Session.run(program, ...), the same run asked of the session. One entry, `session_program_v1`, the
state's `route.second`.

ONE BODY, THE COLUMN, THE STORE: autograd/session_member.mojo's module note; the program entries are
autograd/program_entries.mojo, program_control.mojo, program_control_grad.mojo and the checkpoints'. No state."""
from std.ffi import c_int, external_call
from std.sys.info import CompilationTarget
from core.cast_in import CastIn
from core.cast_in import CAST_KIND_SIGNED  # lane w1106i: a component's whole-number parameters
from core.cast_in import CAST_KIND_FLOAT  # lane w451a-audit: a device output's kind (float32 or int32 words)
from core.device_result import device_result_field, device_result_free  # lane w683: outputs the core allocates
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_DTYPE_MASK
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_json_value import (
    JsonDoc, json_add_int, json_add_string, json_add_array, json_add_object, json_push, json_put,
    json_parse, json_member, json_count, json_item, json_string,
)
from core.package_version_read import package_version  # audit changed-only D1: the version, read at run time
from core.result_store import ResultArray
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.autograd_ops_frontend_run import _SOP_PROGRAM_RUN
from autograd.autograd_program_control_run import control_state_view
from autograd.autograd_program_run import imported_declared_shape, imported_input_shape
from autograd.batch_source import ProgramTrainingSource, batch_source_part_of
from autograd.control_checkpoint import control_save
from autograd.function_lend import fn_lends  # lane w1122: whether two sessions' executors run on the one shared context
from autograd.ops_api import OpsSession, OPS_HOST, OPS_DEVICE
from autograd.program import OpsProgram, PROGRAM_IN_IDS, shape_text
from autograd.program_control import control_prepare, control_prepare_of, control_run
from autograd.program_control_grad import control_vjp_prepare, control_vjp_forward, control_vjp_finish, control_vjp_abort
from autograd.program_device_execution import program_device_execute  # lane forms-c: a run on the caller's device arrays
from autograd.program_entries import program_execute_prepare, program_execute_run
from autograd.program_io import ProgramInput, HostArray
from autograd.program_kept import program_place_fixed
from autograd.program_kept import program_run_refused  # lane w1390
from autograd.program_save import program_save_verified
from autograd.program_slots import (  # lane w1252: the library's own slots
    LentSlot, program_slots_run, program_slots_vjp, slots_points,
)
from autograd.program_slots_push import program_slots_push  # lane w1261: J v on the same slots
from autograd.program_slots_second import program_slots_second  # lane w1401: H v on the same slots
from autograd.program_training_checkpoint import program_training_save_at  # lane driver-gaps
# lane w1301: the transforms of a Program (vmap and the derivative programs)
from autograd.program_transforms import program_transform, SESSION_Q_TRANSFORM_FIRST, SESSION_Q_TRANSFORM_LAST
# lane w1213: the reports of a program without a run (inspect, validate), over one walk
from autograd.program_validate import program_validate_json, SESSION_Q_PROGRAM_VALIDATE
from autograd.program_explain import program_explain_json  # lane w1353: inspect(explain=True)
from autograd.program_walk import program_inspect_json, walk_op_name, json_shapes as _json_shapes
from autograd.rankn import ShapeN
from autograd.session_op_admit import OWN_CONTRACT, OWN_NEGATED, OWN_SECOND, SessionArgs, SessionArrays, SessionSink
from autograd.session_op_admit import OWN_PUSHES, OWN_WEIGHTS  # lane w1418: a product of the weighed output
from autograd.session_parts import (
    SESSION_Q_PROGRAM_RUN, SESSION_Q_PROGRAM_INSPECT, SESSION_Q_PROGRAM_PROFILE, SESSION_Q_PROGRAM_RUN_IF,
    SESSION_Q_PROGRAM_RUN_DYNAMIC, SESSION_Q_PROGRAM_VJP_IF, SESSION_Q_PROGRAM_VJP_WHILE, SESSION_Q_PROGRAM_WHILE_LOOP,
    SESSION_Q_PROGRAM_DECODE, SESSION_Q_PROGRAM_SAVE_CONTROL, SESSION_Q_PROGRAM_SAVE_TRAINING, SESSION_Q_PROGRAM_SAVE,
    SESSION_Q_PROGRAM_FREE, SESSION_Q_PROGRAM_DESCRIBE, SESSION_Q_PROGRAM_IO_LAYOUT, session_part_open,
    session_call_arrays, session_call_sink, session_call_answer, _session_ptr, _owner_slot, _program_of_handle,
    _program_component, _source_of_handle, _need_sealed, _fit_parameters, _program_inputs, _shape_field, _json_text,
    _execution_profile_json, _sized_alone, vmap_made_free,
)
from autograd.program_vmap_open import vmap_component, vmap_sized  # lane w1341: vmap without axis_size
from autograd.session_store import _STORE, _SlotPtr
from autograd.session_words import SESSION_KIND_SESSION, SESSION_KIND_IMPORTED

comptime _I64P = Pointer[Int64, MutUntrackedOrigin]
comptime _IP = Pointer[Int, MutUntrackedOrigin]
comptime _F32P = Pointer[Float32, MutUntrackedOrigin]

#: capi MOJOLEARN_ARRAY_INOUT (capi/capi_abi.mojo CAPI_ARRAY_INOUT 512): in an array block's dtype word, "the core writes
#: this array". Lane w683 (ABI 17): with MOJOLEARN_LAYOUT_DEVICE beside it, a device array the caller gives as one of a
#: device run's OUTPUTS (PyTorch's `out`): the explicit word that tells an output from an input (never the count)
comptime _ARRAY_INOUT = 512
#: capi MOJOLEARN_LAYOUT_DEVICE (core/member_host_door.mojo MEMBER_LAYOUT_DEVICE)
comptime _ARRAY_DEVICE = 16384


# ---------------------------------------------------------------- a program's outputs


def _f32_bytes(values: List[Float32]) -> List[UInt8]:
    var data = List[UInt8](length=4 * len(values), fill=0)
    var dst = _F32P(unsafe_from_address=Int(data.unsafe_ptr()))
    for j in range(len(values)):  # parallel-exempt: one copy of an output already on the host (PACK), as host_array_py's memcpy
        dst[unsafe_offset=j] = values[j]
    return data^


def _host_field(var name: String, h: HostArray) -> ResultArray:
    """One host result (a program output, a gradient) as a float32 RESULT field of its shape; int32 when its words are
    int32 values (token ids, the decode "tokens" history: `HostArray.int_words`), as the deleted door tagged them
    (old bindings/autograd_program_arrays_pyapi_door.mojo:239, lane deleted-doors-audit: they were read as floats)."""
    return _shape_field(name^, h.shape, _f32_bytes(h.data), MEMBER_I32 if h.int_words else MEMBER_F32)


def _output_field(k: Int, h: HostArray, ranks: List[Int], n_in: Int, integer: Bool = False) raises -> ResultArray:
    """Program output k as its RESULT field: `_host_field` at the shape the model declares (`ranks`, `n_in` the program's
    inputs: autograd/autograd_program_run.mojo `imported_declared_shape`), int32 when `integer` too."""
    return _shape_field("output" + String(k), imported_declared_shape(h.shape, ranks, n_in + k), _f32_bytes(h.data),
                        MEMBER_I32 if integer or h.int_words else MEMBER_F32)


# ---------------------------------------------------------------- the checkpoint's platform word


def _uname_field(buf: List[UInt8], first: Int, width: Int) -> String:
    """One NUL-ended field of a `struct utsname` buffer."""
    var bytes = List[UInt8]()
    for k in range(width):  # small-loop(one utsname field's bytes: at most 256)
        var b = buf[first + k]
        if b == 0:
            break
        bytes.append(b)
    return String(unsafe_from_utf8=bytes^)


def _platform_word() -> String:
    """The checkpoint's provenance platform word (lane nn1b; Python writes `platform.platform()`,
    bindings/autograd_program_save_pyapi_door.mojo). platform.platform() is assembled by the Python interpreter from
    uname(2) AND from what only the interpreter knows (macOS's product version from its plist, the C library's name
    and version through the interpreter's own executable, the interpreter's bits): a library with no interpreter
    cannot know those parts, so the C library writes the uname(2) parts platform.platform() starts with, joined as it
    joins them: `<system>-<release>-<machine>` (for example `Linux-6.8.0-45-generic-x86_64`, `Darwin-24.5.0-arm64`).
    Provenance only: the program's bytes and its verify sidecar's replay are the same. Once per save."""
    # struct utsname: five fields of 256 bytes on macOS (sysname, nodename, release, version, machine); six of 65 on
    # Linux (the same five, then domainname)
    var width = 256 if CompilationTarget.is_macos() else 65
    var fields = 5 if CompilationTarget.is_macos() else 6
    var buf = List[UInt8](length=width * fields, fill=UInt8(0))
    var rc = Int(external_call["uname", c_int](buf.unsafe_ptr()))
    if rc != 0:
        return String("mojolearn-core C library")
    var system = _uname_field(buf, 0, width)
    var release = _uname_field(buf, 2 * width, width)
    var machine = _uname_field(buf, 4 * width, width)
    _ = len(buf)  # read through its pointer by uname: alive past the reads
    return system + "-" + release + "-" + machine


# ---------------------------------------------------------------- a run


def _out_tail(arrays: SessionArrays, first: Int, count: Int) -> Int:
    """Lane w683: how many entries END the block as a device run's caller-given outputs (MOJOLEARN_ARRAY_INOUT with
    MOJOLEARN_LAYOUT_DEVICE in the dtype word). One bit test for a block whose last entry is not one (every host run
    and every run that asks the core to allocate its outputs); a few for a run given its outputs. Once per call."""
    if count <= 0 or arrays.dtypes == 0:
        return 0
    var tail = 0
    var k = first + count - 1
    while k >= first:  # small-loop(the call's trailing output arrays: none, or one per program output)
        var word = Int(_I64P(unsafe_from_address=arrays.dtypes)[unsafe_offset=k])
        if (word & (_ARRAY_INOUT | _ARRAY_DEVICE)) != (_ARRAY_INOUT | _ARRAY_DEVICE):
            break
        tail += 1
        k -= 1
    return tail


def _program_device_run(p: OpsProgram, sid: Int, pid: Int, arrays: SessionArrays, first: Int, count: Int,
                        prepared: Bool, int_outs: List[Int], ranks: List[Int], mut sink: SessionSink,
                        stream: Int = 0) raises:
    """Lane forms-c (ABI 15; capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE): a Program's run on device arrays the
    CALLER owns (the old door's device route of ImportedProgram.run_torch, bindings/autograd_torch_program_pyapi_door.mojo
    and bindings/autograd_device_provider_pyapi_unpack.mojo, over the same body autograd/program_device_execution.mojo
    `program_device_execute`). Inputs are read device to device into the program's input slots; nothing crosses the
    host. Borrowed for the call: the caller finished its writes to the inputs before it (the adapter synchronizes its
    framework's stream) and the outputs are written when it returns (the core synchronizes its own queue). Every array
    on this library's device (`SessionArrays.device_input` refuses any other in words); no optimize, dynamic shapes or
    profile (the old device route took none). Once per call: driver loops over the program's inputs and outputs.
    LANE w683 (ABI 17; Design 1 item 2 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md), OUTPUTS BY ONE RULE,
    SAID BY AN EXPLICIT WORD: the block is the program's n_in inputs, then, only when the caller gives its own output
    arrays (PyTorch's `out`), one device array per program output (4-byte words in C order: float32, or int32 for an
    integer output) each marked MOJOLEARN_ARRAY_INOUT in its dtype word, which the core writes. With no output arrays
    the core ALLOCATES each output on the inputs' device (core/device_result.mojo `device_result_alloc`) and
    answers RESULT fields `output0` ... that live there (core/device_result.mojo `device_result_field`: exported with
    mojolearn_result_dlpack as kDLCUDA / kDLROCM tensors, freed with the RESULT). Was (ABI 15/16): the inputs, then
    ALWAYS one output array per program output, told apart by the count (a caller's off-by-one became the other
    behaviour without a word): replaced, no second form kept. Refused in words naming both counts: inputs other than
    n_in, output arrays other than 0 or n_out."""
    if prepared:
        raise Error("TypeError: a run on device arrays takes no optimize, dynamic shapes or profile; pass host arrays "
                    + "for those")
    var n_in = p.n_in
    var n_out = len(p.out_shapes)
    var given_out = _out_tail(arrays, first, count)
    if count - given_out != n_in:
        raise Error("ValueError: a run on device arrays takes the program's " + String(n_in) + " input arrays, got "
                    + String(count - given_out) + " (output arrays, when given, follow them, each marked "
                    + "MOJOLEARN_ARRAY_INOUT)")
    if given_out != 0 and given_out != n_out:
        raise Error("ValueError: a run on device arrays takes no output arrays (the core allocates them on the inputs' "
                    + "device) or one per program output (" + String(n_out) + "), got " + String(given_out))
    var allocate = given_out == 0
    if allocate and sink.results == 0:
        # audit w683a: the core's own outputs are answered ONLY as RESULT fields (SessionSink.put_field drops a field
        # when the caller asked no RESULT, which would leave the allocated device words with no holder to free them):
        # refused in words before anything is allocated. One compare per device run
        raise Error("ValueError: a run on device arrays given no output arrays answers its outputs as RESULT fields on "
                    + "the device: ask for the RESULT, or give one output array per program output (" + String(n_out)
                    + "), each marked MOJOLEARN_ARRAY_INOUT")
    var srcs = List[CastIn](capacity=n_in)
    var shapes = List[ShapeN](capacity=n_in)
    for k in range(n_in):  # driver-loop: over the program's declared inputs (descriptors only)
        if not arrays.device(first + k):
            raise Error("ValueError: the inputs use different devices: input " + String(k) + " is a host array among "
                        + "device arrays; give every input on the same device")
        var made = arrays.device_input(first + k, "numeric program input", p.in_kinds[k] == PROGRAM_IN_IDS, True)  # w642
        srcs.append(made[0])
        shapes.append(imported_input_shape(k, made[1], p.in_shapes[k], ranks, False, False))  # lane w979: `ranks`
    var counts = List[Int](capacity=n_out)
    var addresses = List[Int](capacity=n_out)
    var texts = List[String](capacity=n_out)
    var floats = List[Bool](capacity=n_out)  # lane w451a-audit: a float32 output gets the device publishing pass
    for k in range(n_out):  # driver-loop: over the program's declared outputs (descriptors only)
        if allocate:
            # lane w683: the core's own output, of the program's declared shape, float32 or int32 (an ImportedProgram's
            # int32 output, `int_outs`, made once at import_model)
            counts.append(p.out_shapes[k].count())
            texts.append(shape_text(p.out_shapes[k]))
            floats.append(not (k < len(int_outs) and int_outs[k] != 0))
            continue
        var what = "program output " + String(k)
        var made = arrays.device_input(first + n_in + k, what, False)
        if made[0].itemsize != 4 or not made[0].is_c_order():
            raise Error("TypeError: " + what + " must hold 4-byte elements (float32, or int32 for an integer output) "
                        + "in C order")
        counts.append(made[1].count())
        addresses.append(made[0].addr)
        texts.append(shape_text(made[1]))
        floats.append(made[0].kind == CAST_KIND_FLOAT)  # (an int32 output's words are never read as floats)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        # (unreached: `device_input` refuses every device array in the CPU library)
        raise Error("TypeError: the CPU library reads host arrays only")
    else:
        var owners = List[Int]()
        # lane w687: `stream`, the caller's stream handle (the run's `stream` keyword), waited on by the library's queue
        # once before the first read (program_device_execution.mojo); 0: the caller synchronized
        program_device_execute[OPS_DEVICE](sid, pid, srcs, shapes, counts, addresses, texts, floats, allocate, owners,
                                           stream)
        if allocate:
            # lane w683: each output a RESULT device field over the device words the run allocated (moved to the
            # RESULT: its last holder frees them, core/device_result.mojo); once per output of the call
            var taken = 0
            try:
                for k in range(n_out):  # driver-loop: over the program's outputs (descriptors only)
                    var extents = imported_declared_shape(p.out_shapes[k], ranks, n_in + k).dims()
                    sink.put_field(device_result_field("output" + String(k), MEMBER_F32 if floats[k] else MEMBER_I32,
                                                       extents, addresses[k], owners[k]))
                    taken += 1
            except error:
                # the outputs no field took are freed here (a taken one goes with its RESULT)
                for k in range(taken, len(owners)):  # driver-loop: over the run's outputs (refusal path)
                    device_result_free(owners[k])
                raise error


# lane w1252 begin: A RUN AND A VJP ON THE LIBRARY'S OWN SLOTS (autograd/program_slots.mojo; `SessionArrays.own_slot`). The
# block: the program's inputs; for a VJP one seed an output behind them; then the destinations, each marked
# MOJOLEARN_ARRAY_INOUT as a device run's outputs are (`_out_tail`): one an output, and for a VJP one an input behind
# those, of no element where that input's gradient is not asked. Nothing is answered in the RESULT: the answers are in
# the destinations when the call returns. Once a call: a few words an array.


def _own_slots(arrays: SessionArrays, first: Int, count: Int, what: String) raises -> List[LentSlot]:
    """`count` arrays of the block from `first` on, each the library's own lend."""
    var slots = List[LentSlot](capacity=count)
    for k in range(count):  # small-loop(the call's arrays of one role: a handful)
        var made = arrays.own_slot(first + k, what + " " + String(k))
        slots.append(LentSlot(made[0], made[1], made[2]))
    return slots^


def _program_slots_run[E: Exec & Movable & Deinitable, KIND: Int](
    n_in: Int, sid: Int, pid: Int, arrays: SessionArrays, first: Int, count: Int, prepared: Bool,
) raises:
    """A Program's run whose arrays are the library's own: the inputs, then one destination an output."""
    if prepared:
        raise Error("TypeError: a run on the library's own slots takes no optimize, dynamic shapes, profile or stream")
    var given_out = _out_tail(arrays, first, count)
    if count - given_out != n_in:
        raise Error("ValueError: a run on the library's own slots takes the program's " + String(n_in)
                    + " input arrays, got " + String(count - given_out) + " (the destinations follow them, each marked "
                    + "MOJOLEARN_ARRAY_INOUT)")
    var inputs = _own_slots(arrays, first, n_in, "program input")
    var outputs = _own_slots(arrays, first + n_in, given_out, "program output")
    program_slots_run[E, KIND](sid, pid, inputs, outputs)


def _program_slots_vjp[E: Exec & Movable & Deinitable, KIND: Int](
    n_in: Int, sid: Int, pid: Int, condition: Int, other: Int, arrays: SessionArrays,
) raises:
    """vjp_if whose arrays are the library's own: the inputs, one seed an output, then the destinations (one an output,
    one an input)."""
    var tail = _out_tail(arrays, 0, arrays.count)
    var n_out = tail - n_in
    if n_out < 0 or arrays.count != n_in + n_out + tail:
        raise Error("ValueError: vjp_if on the library's own slots takes the program's " + String(n_in) + " inputs, one "
                    + "seed per output, then one destination per output and one per input, each marked "
                    + "MOJOLEARN_ARRAY_INOUT; got " + String(arrays.count) + " arrays, " + String(tail) + " of them "
                    + "destinations")
    var inputs = _own_slots(arrays, 0, n_in, "program input")
    var seeds = _own_slots(arrays, n_in, n_out, "seed")
    var values = _own_slots(arrays, n_in + n_out, n_out, "program output")
    var gradients = _own_slots(arrays, n_in + 2 * n_out, n_in, "input gradient")
    # (audit w1252a: several products with J^T on one recorded replay, said by the first seed's record; (1, 0, 0) and one
    # bit test for a single gradient)
    var repeat = (1, 0, 0)
    var form = 0
    if n_out > 0:
        repeat = arrays.own_repeat(n_in, "seed 0")
        form = arrays.own_form(n_in)  # (lane w1261: the contraction, the sign; 0 for a plain VJP)
        var product = arrays.own_product(n_in)
        if product != 0:
            # lane w1261: products J v by the double pull (autograd/program_slots_push.mojo): the seed's slot is the first
            # direction, the first asked gradient's destination the first answer. One bit test more a VJP on lent slots
            # (lane w1401: the same test, of two bits; the second says products H v: autograd/program_slots_second.mojo)
            if n_out != 1 or condition != pid or other != pid:
                raise Error("ValueError: products with a program's Jacobian (J v) or with its second derivative (H v) "
                            + "on the library's own slots are asked of one program of one output, the condition and "
                            + "the otherwise being the program itself")
            # lane w1418 (usermodel/replay.mojo, what is served of 'dot'): the output WEIGHED by another lent array, which
            # the seed's record names (`SessionArrays.own_weights`): the products are those of the one number
            # sum(u * output). No weights: a slot of no element, and each product is the program's own, as before
            var weights = LentSlot(0, 0, 0)
            if (product & OWN_WEIGHTS) != 0:
                var named = arrays.own_weights(n_in, "seed 0")
                weights = LentSlot(named[0], named[1], named[2])
            if (product & OWN_SECOND) != 0:
                program_slots_second[E, KIND](sid, pid, inputs, seeds[0], values[0], gradients, repeat[0], repeat[1],
                                              repeat[2], weights)
                return
            if (product & OWN_PUSHES) != 0:
                program_slots_push[E, KIND](sid, pid, inputs, seeds[0], values[0], gradients, repeat[0], repeat[1],
                                            repeat[2], weights)
                return
            # the weights alone: pulls of the one number, each with its cotangent's one word (the seed's slot), on one
            # recorded replay: the contraction of `program_slots_vjp`, its backward seeded with the cotangent
            program_slots_vjp[E, KIND](sid, pid, condition, other, inputs, seeds, values, gradients, repeat[0], repeat[1],
                                       repeat[2], True, False, weights.address, weights.count)
            return
    program_slots_vjp[E, KIND](sid, pid, condition, other, inputs, seeds, values, gradients, repeat[0], repeat[1],
                               repeat[2], (form & OWN_CONTRACT) != 0, (form & OWN_NEGATED) != 0)
# lane w1252 end


def _program_out_ids[E: Exec & Movable & Deinitable](s: OpsSession[E], pid: Int, declared: List[Int]) raises -> List[Int]:
    """1 per output of program `pid` whose words are int32, empty when none is: an ImportedProgram's `declared` ones
    (its slot's `ints`), else what capture or the saved record kept (OpsProgram.out_ids). Once per run (lane w878)."""
    if len(declared) > 0:
        return declared.copy()
    return s.programs[s._program_index(pid)].out_ids.copy()


def _program_execute[E: Exec & Movable & Deinitable, KIND: Int](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], sid: Int, pid: Int, arrays: SessionArrays, first: Int,
    count: Int, dynamic: Bool, optimize: Bool, profile: Bool, variable_rank: Bool, mut sink: SessionSink,
    int_outs: List[Int], ranks: List[Int], stream: Int = 0,
) raises:
    """`ops_program_execute_py` (bindings/autograd_program_pyapi_door.mojo:372): the fixed-shape route
    (`_program_run_fixed`: the outputs written into the caller's dsts when it sized them, else RESULT fields
    `output0` ...) or the prepared route (dynamic shapes, optimize, profile). Lane forms-c: a block of the caller's
    device arrays is the DEVICE route (`_program_device_run`; two bit tests per call: the first array's word and the
    last one's, which is a device output in every device run, so a host input among device arrays meets the device
    route's words). `int_outs`: an ImportedProgram's outputs declared int32 (1; its slot's `ints`, made once at
    import_model), tagged int32 in the RESULT and never written into a caller's float32 dst, as the deleted door
    returned them (old bindings/autograd_program_pyapi_door.mojo:845-846 `output_array_dims(want, "int32")`; audit
    deleted-doors-audit: they were tagged float32); empty for a Program (one length compare per output). `ranks`: an
    ImportedProgram's declared ranks (its slot's `hs`, autograd/autograd_program_run.mojo `imported_ranks`): an input or
    output the model declares with one axis, or an output with none, has that shape here (lane w979); empty for a
    Program and for a model that declares none (one length compare per tensor)."""
    if count > 0 and (arrays.device(first) or arrays.device(first + count - 1)):
        if arrays.own(first):
            # lane w1252: the library's own slots (a solver's point and the row its answer belongs in), on every column;
            # one bit test more a run on a caller's device arrays, none a run on host arrays
            _program_slots_run[E, KIND](s[].programs[s[]._program_index(pid)].n_in, sid, pid, arrays, first, count,
                                        dynamic or optimize or profile or stream != 0)
            return
        _program_device_run(s[].programs[s[]._program_index(pid)], sid, pid, arrays, first, count,
                            dynamic or optimize or profile, int_outs, ranks, sink, stream)
        return
    if stream != 0:
        # lane w687a: a run on host arrays reads them on the host now; a stream it would not wait on is refused in
        # words, never accepted and ignored (pinned host memory a kernel writes must be synchronized first). One compare
        raise Error("ValueError: run(stream=...) waits on a CUDA / HIP stream before reading CUDA / ROCm tensors; these "
                    + "inputs are host arrays: synchronize their producer and give stream=0")
    if not profile and not optimize and not dynamic:
        var pi = s[]._program_index(pid)
        if s[].tape.is_recording():
            raise Error("program execution requires an inference session")
        var inputs = _program_inputs(s[].programs[pi], arrays, first, count, False, ranks)
        var srcs = List[CastIn](capacity=len(inputs))
        for k in range(len(inputs)):  # driver-loop: over program input descriptors
            srcs.append(inputs[k].src)
        var n_out = len(s[].programs[pi].out_shapes)
        var dsts = List[FP](capacity=n_out)
        var held = List[List[UInt8]]()
        var direct = List[Bool](capacity=n_out)
        for k in range(n_out):  # driver-loop: over program outputs, one result array each
            var at = sink.dst(k)
            if (at != 0 and (sink.dst_dtype(k) & MEMBER_DTYPE_MASK) == MEMBER_F32
                    and not (k < len(int_outs) and int_outs[k] != 0)):
                dsts.append(FP(unsafe_from_address=at))
                direct.append(True)
                held.append(List[UInt8]())
            else:
                held.append(List[UInt8](length=4 * s[].programs[pi].out_shapes[k].count(), fill=0))
                dsts.append(FP(unsafe_from_address=Int(held[k].unsafe_ptr())))
                direct.append(False)
        program_place_fixed(s[], pi)  # lane w1130: where its values lie, made at the first run (one test after it)
        comptime if E.IS_DEVICE:
            # lane w1390: a program the device cannot hold is refused HERE, in words made once with the plan, before
            # its inputs are uploaded (the driver's error came at some launch). One length test a run; none in the
            # CPU library
            program_run_refused(s[], pi)
        s[].run_program(pid, srcs, dsts)
        _ = inputs^
        for k in range(n_out):  # driver-loop: over program outputs (the ones the caller gave no dst)
            if not direct[k]:
                var data = List[UInt8]()
                swap(data, held[k])
                sink.put_field(_shape_field("output" + String(k),
                    imported_declared_shape(s[].programs[pi].out_shapes[k], ranks, len(srcs) + k), data^,
                    MEMBER_I32 if (k < len(int_outs) and int_outs[k] != 0) else MEMBER_F32))
        _ = len(held)
        return
    var plan = program_execute_prepare[E, KIND](sid, pid, sid, optimize, profile)
    var inputs = _program_inputs(plan.program, arrays, first, count, dynamic, ranks, variable_rank)
    var r = program_execute_run[E, KIND](sid, plan, inputs^, profile)
    for k in range(len(r.outputs)):  # driver-loop: over program outputs
        sink.put_field(_output_field(k, r.outputs[k], ranks, count, k < len(int_outs) and int_outs[k] != 0))
    if not profile:
        return
    var doc = JsonDoc()
    var report = json_add_object(doc)
    # w31-pa (box run 0098, parity_a program row 5): the executor's counters over the run (program_execute_run's
    # `executor`, its execution profile begun and ended around the run) as the report's "executor", the old door's
    # key (8d12e1df4b ops_program_execute_py: report["executor"] = execution_profile_object(...)); the move into core
    # measured them and dropped them
    json_put(doc, report, "executor", _execution_profile_json(doc, r.executor))
    json_put(doc, report, "timing", json_add_string(doc, "host enqueue and synchronized wait; profiling serializes the queue"))
    json_put(doc, report, "original_nodes", json_add_int(doc, plan.original_nodes))
    json_put(doc, report, "executed_nodes", json_add_int(doc, plan.program.n_nodes()))
    json_put(doc, report, "plans_built", json_add_int(doc, plan.plans_built))  # lane w1130: plans made in the program's life
    json_put(doc, report, "input_logical_bytes", json_add_int(doc, r.upload_bytes))
    json_put(doc, report, "input_device_bytes", json_add_int(doc, r.input_bytes))
    json_put(doc, report, "output_bytes", json_add_int(doc, r.download_bytes))
    json_put(doc, report, "parameter_bytes", json_add_int(doc, r.parameter_bytes))
    json_put(doc, report, "peak_tape_reserved_bytes", json_add_int(doc, s[].program_trace.peak_tape_bytes))
    json_put(doc, report, "upload_and_cast_ns", json_add_int(doc, r.upload_ns))
    json_put(doc, report, "download_and_allocate_ns", json_add_int(doc, r.download_ns))
    json_put(doc, report, "node_sync_count", json_add_int(doc, s[].program_trace.sync_count))
    json_put(doc, report, "node_sync_ns", json_add_int(doc, s[].program_trace.sync_ns))
    var rows = json_add_array(doc)
    for j in range(len(s[].program_trace.nodes)):  # driver-loop: over diagnostic rows
        var row = json_add_object(doc)
        json_put(doc, row, "node", json_add_int(doc, s[].program_trace.nodes[j]))
        json_put(doc, row, "source_node", json_add_int(doc,
                 plan.optimization.source_nodes[s[].program_trace.nodes[j]]))
        json_put(doc, row, "op", json_add_string(doc, walk_op_name(s[].program_trace.codes[j])))
        json_put(doc, row, "output_bytes", json_add_int(doc, s[].program_trace.output_bytes[j]))
        json_put(doc, row, "enqueue_ns", json_add_int(doc, s[].program_trace.enqueue_ns[j]))
        json_put(doc, row, "wait_ns", json_add_int(doc, s[].program_trace.wait_ns[j]))
        json_push(doc, rows, row)
    json_put(doc, report, "nodes", rows)
    sink.put_text("profile", _json_text(doc, report))


# ---------------------------------------------------------------- an imported model's inputs by name, the layout


struct _NamedInputs(Movable):
    """The caller's array block reordered to an ImportedProgram's declared inputs (the words a SessionArrays views:
    kept alive by the caller of `_imported_inputs` until the run returns)."""
    var arrays: List[Int]
    var ranks: List[Int64]
    var shapes: List[Int]
    var dtypes: List[Int64]

    def __init__(out self):
        self.arrays = List[Int]()
        self.ranks = List[Int64]()
        self.shapes = List[Int]()
        self.dtypes = List[Int64]()


def _io_names(io: String, which: String) raises -> List[String]:
    """The declared names of an ImportedProgram's `which` ("inputs" or "outputs") from its io JSON (made once at
    import_model, `session_member_import`): one parse of a few hundred bytes. Read by a named run (`_imported_inputs`)
    and by io_layout (lane w683: the one reader of the names, moved out of `_imported_inputs`), never per element."""
    var raw = List[UInt8]()
    var bytes = io.as_bytes()
    for j in range(len(bytes)):  # small-loop(the descriptors' JSON, a few hundred bytes, once per such call)
        raw.append(bytes[j])
    var doc = JsonDoc()
    var root = json_parse(doc, raw)
    var items = json_member(doc, root, which)
    var n = json_count(doc, items)
    var names = List[String](capacity=n)
    for q in range(n):  # driver-loop: over the model's declared inputs or outputs (descriptors)
        names.append(json_string(doc, json_item(doc, json_item(doc, items, q), 0)))
    return names^


comptime _IO_LAYOUT_WORDS = 12


def _io_layout_rows(shapes: List[ShapeN], ints: List[Bool], ranks: List[Int], first: Int) raises -> List[UInt8]:
    """Lane w683 (io_layout): one row of _IO_LAYOUT_WORDS int64 words per tensor: rank, extents 0 .. 7 (0 past the
    rank), the MOJOLEARN_DTYPE_* code the program reads or writes without a cast (float32 0, or int32 2 where `ints`),
    the element bytes (4) and the byte count. Once per io_layout call: driver loop over the program's tensors.
    `ranks` from `first`: the ranks an imported model declares for them (`_program_execute`): the shapes a run takes
    and answers."""
    var data = List[UInt8](length=8 * _IO_LAYOUT_WORDS * len(shapes), fill=0)
    var w = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(shapes)):  # driver-loop: over the program's declared tensors (descriptors only)
        var row = k * _IO_LAYOUT_WORDS
        var sh = imported_declared_shape(shapes[k], ranks, first + k)
        w[unsafe_offset=row] = Int64(sh.ndim)
        for a in range(sh.ndim):  # small-loop(rank: at most eight axes): shape metadata
            w[unsafe_offset=row + 1 + a] = Int64(sh.d[a])
        w[unsafe_offset=row + 9] = Int64(MEMBER_I32 if ints[k] else MEMBER_F32)
        w[unsafe_offset=row + 10] = Int64(4)
        w[unsafe_offset=row + 11] = Int64(4 * shapes[k].count())
    return data^


def _io_layout_names(names: List[String]) -> List[UInt8]:
    """A TEXT field's bytes: each name and its NUL, back to back."""
    var data = List[UInt8]()
    for k in range(len(names)):  # driver-loop: over the program's declared tensors (descriptors only)
        for b in names[k].as_bytes():  # small-loop(one name's bytes)
            data.append(b)
        data.append(0)
    return data^


def _variadic_key(key_at: Int) -> Bool:
    """The caller's key at `key_at` (a NUL-terminated name) is "arrays", the variadic parameter's OWN name in the schema
    (core/schema/nn_session.json ImportedProgram.run `arrays`): the inputs given as that parameter, in order, never a
    declared input's name (lane w696: the C replay keys every array by its parameter, so ImportedProgram.run was refused
    "the model has no input 'arrays'"; member cases catalog_import.mnist_12_import_run, defaults.fn__importers__onnx__
    read). Such inputs are positional (the count is checked against the declared inputs), so a model whose own input
    is named "arrays" still binds them in order. At most seven byte compares per keyed input, once per call."""
    var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=key_at)
    return (p[unsafe_offset=0] == UInt8(97) and p[unsafe_offset=1] == UInt8(114) and p[unsafe_offset=2] == UInt8(114) and p[unsafe_offset=3] == UInt8(97)
            and p[unsafe_offset=4] == UInt8(121) and p[unsafe_offset=5] == UInt8(115) and p[unsafe_offset=6] == UInt8(0))


def _imported_inputs(io: String, given: SessionArrays, n_in: Int, mut held: _NamedInputs) raises -> SessionArrays:
    """ImportedProgram.run / profile / run_dynamic: the inputs by position or BY NAME, as the deleted door read them
    (old bindings/autograd_program_pyapi_door.mojo:779-811 `ops_imported_run_py`, lane deleted-doors-audit: the
    schema's run is "named", but nothing read the names, so named inputs in another order bound the wrong arrays).
    Named: every caller key a declared input, every declared input given, reordered into the declared order; the
    door's four refusals in its words. The arrays are not copied: only their words are reordered into `held`.
    Positional (no caller key: every C caller that passes array_keys NULL, the core verify's positional lanes): one
    compare of the count against `n_in` (the program's inputs, which import_model made the declared inputs), no
    parse. Named only: one parse of the io JSON (a few hundred bytes) and the names, paid by the caller who names
    (audit deleted-doors-audit-AUDIT: was parsed on every run, positional ones included)."""
    # lane w683 (ABI 17): a device run's caller-given output arrays END the block (MOJOLEARN_ARRAY_INOUT with
    # MOJOLEARN_LAYOUT_DEVICE, `_out_tail`: one bit test when there are none); they are no input: never named, never
    # counted here, and passed on after the inputs as given (the device route checks their count)
    var tail = _out_tail(given, 0, given.count)
    var n_given = given.count - tail
    var keyed = 0
    if given.keys != 0:
        for i in range(n_given):  # small-loop(the caller's inputs: a handful)
            var key_at = _IP(unsafe_from_address=given.keys)[unsafe_offset=i]
            if key_at != 0 and not _variadic_key(key_at):
                keyed += 1
    if keyed == 0:
        if n_given != n_in:
            raise Error("ValueError: the model takes " + String(n_in) + " inputs, got " + String(n_given))
        return given
    if keyed != n_given:
        raise Error("ValueError: pass the inputs either in order or by name, not both")
    var names = _io_names(io, "inputs")
    var n = len(names)
    var keys = List[String](capacity=n_given)
    for i in range(n_given):  # small-loop(the caller's inputs: a handful)
        var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=_IP(unsafe_from_address=given.keys)[unsafe_offset=i])
        var k = List[UInt8]()
        var b = 0
        while p[unsafe_offset=b] != 0:  # small-loop(one name's bytes)
            k.append(p[unsafe_offset=b])
            b += 1
        keys.append(String(unsafe_from_utf8=k^))
    for i in range(len(keys)):  # small-loop(the caller's inputs: a handful)
        var known = False
        for q in range(n):  # small-loop(the declared inputs)
            if names[q] == keys[i]:
                known = True
        if not known:
            var listed = String("")
            for q in range(n):  # small-loop(the declared inputs, refusal path only)
                listed += (", " if q > 0 else "") + names[q]
            raise Error("ValueError: the model has no input '" + keys[i] + "' (inputs: " + listed + ")")
    for q in range(n):  # driver-loop: over the model's declared inputs
        var at = -1
        for i in range(len(keys)):  # small-loop(the caller's inputs: a handful)
            if keys[i] == names[q]:
                at = i
        if at < 0:
            raise Error("ValueError: input '" + names[q] + "' is missing")
        held.arrays.append(_IP(unsafe_from_address=given.arrays)[unsafe_offset=at])
        held.ranks.append(_I64P(unsafe_from_address=given.ranks)[unsafe_offset=at] if given.ranks != 0 else Int64(0))
        held.shapes.append(_IP(unsafe_from_address=given.shapes)[unsafe_offset=at] if given.shapes != 0 else 0)
        held.dtypes.append(_I64P(unsafe_from_address=given.dtypes)[unsafe_offset=at])
    for i in range(n_given, given.count):  # small-loop(lane w683: the device run's output arrays, after the inputs)
        held.arrays.append(_IP(unsafe_from_address=given.arrays)[unsafe_offset=i])
        held.ranks.append(_I64P(unsafe_from_address=given.ranks)[unsafe_offset=i] if given.ranks != 0 else Int64(0))
        held.shapes.append(_IP(unsafe_from_address=given.shapes)[unsafe_offset=i] if given.shapes != 0 else 0)
        held.dtypes.append(_I64P(unsafe_from_address=given.dtypes)[unsafe_offset=i])
    return SessionArrays(Int(held.arrays.unsafe_ptr()), n + tail, Int(held.ranks.unsafe_ptr()),
                         Int(held.shapes.unsafe_ptr()), Int(held.dtypes.unsafe_ptr()))


# ---------------------------------------------------------------- the methods


def _device_words_copy[E: Exec](mut ex: E, dst: FP, src_ex: E, src: FP, n: Int) raises:
    """`n` words at `src`, a buffer of the executor `src_ex`, into `dst`, a buffer of `ex`, DEVICE TO DEVICE (lane w1122):
    both executors run on the one shared context (the caller asked `fn_lends` of each), so the copy is queued on the one
    queue behind the work that writes the source, and nothing waits and nothing crosses to the host. The views are the
    executors' own (`DeviceExec._find`, `_sub`), released once the copy is queued, as `DeviceExec.download_async` releases
    its own. A host executor compiles nothing of it. Once per brought parameter."""
    comptime if E.IS_DEVICE:
        var from_found = rebind[DeviceExec](src_ex)._find(src, n)
        var from_view = rebind[DeviceExec](src_ex)._sub(from_found[0], from_found[1], n)
        var to_found = rebind[DeviceExec](ex)._find(dst, n)
        var to_view = rebind[DeviceExec](ex)._sub(to_found[0], to_found[1], n)
        var ctx = rebind[DeviceExec](ex).ctx.copy()
        ctx.enqueue_copy(dst_buf=to_view, src_buf=from_view)
        _ = to_view^
        _ = from_view^


def _component_id[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], handle: Int, owner: Int, what: String, arrays: SessionArrays,
) raises -> Int:
    """The program id of a component of the same session as the program it is given to (its kept plan serves the call);
    0 for one brought from another session. Once per component (lane w1130). `arrays`: `_component`'s."""
    var slot = _program_of_handle(handle, what, True)
    return vmap_sized[E](s, slot, arrays, 0, arrays.count) if slot[].owner == owner else 0


def _component[E: Exec & Movable & Deinitable](
    s: Pointer[OpsSession[E], MutUntrackedOrigin], handle: Int, owner: Int, what: String, mut brought: List[Int],
    arrays: SessionArrays,
) raises -> OpsProgram:
    """The program a condition or an otherwise is, its parameters tensors of session `s`. One of the same session as the
    program it is given to: its description, as before. Lane w1106i: ONE OF ANOTHER SESSION, which was refused, so that two
    imported models, or two programs loaded for a node of another session (each of which has a session of its own), could not
    be a loop and its condition: its description with every parameter copied into `s` for this call, their tensors into
    `brought`, which the caller frees. Carried state written in place belongs to its session and is still refused.
    `arrays` (lane w1341): the call's, which say the count of units of a component mapped by vmap without axis_size."""
    var slot = _program_of_handle(handle, what, True)
    if slot[].owner == owner:
        return s[].program(vmap_sized[E](s, slot, arrays, 0, arrays.count))
    if len(slot[].vmap_steps) > 0:  # (lane w1410: the words are joined for a refusal alone, not at every call)
        _sized_alone(slot, what + " of another Session")
    var other = _session_ptr[E](_owner_slot(slot))
    var p = other[].program(slot[].pid)
    # lane w1122 (the planner's inventory, A2): BOTH SESSIONS HOLD THE PARAMETER ON THE DEVICE. Where their executors run
    # on the one shared context (`fn_lends`: core/session_context.mojo), each parameter goes device to device
    # (`_device_words_copy`), queued behind the work that wrote it: no wait and no host crossing. Before, each one came to
    # the host (a wait and a download of the other session, each behind a wait of its own that the download made again)
    # and went up again (an upload of this one), at every call. Any other pair of executors, and the CPU library, copy
    # through host words as before, less that second wait. One test a call
    var there = False
    comptime if E.IS_DEVICE:
        there = fn_lends(other[].ex) and fn_lends(s[].ex)
    for j in range(len(p.params)):  # driver-loop: over the component's parameters
        if other[].is_state(p.params[j]):
            raise Error("ValueError: control and training components must belong to the same session")
        var at = other[]._slot(p.params[j])
        var count = p.param_shapes[j].count()
        var held = 0
        if there:
            var buf = s[].ex.alloc(count)
            try:
                _device_words_copy(s[].ex, buf, other[].ex, FP(unsafe_from_address=other[].owned[at]), count)
            except error:
                s[].ex.free(buf)
                raise error^
            held = s[].own_words(buf, p.param_shapes[j], other[].int_words[at])
        else:
            var words = List[Float32](length=count, fill=0.0)
            other[].ex.download(FP(unsafe_from_address=Int(words.unsafe_ptr())), FP(unsafe_from_address=other[].owned[at]), count)
            var rows = other[].rows[at]
            var cols = other[].cols[at]
            if other[].int_words[at]:
                held = s[].upload_ids(CastIn(Int(words.unsafe_ptr()), CAST_KIND_SIGNED, 4, rows, cols, cols * 4, 4),
                                      p.param_shapes[j])
            else:
                held = s[].upload_nd(CastIn.f32_c(Int(words.unsafe_ptr()), rows, cols), p.param_shapes[j], False)
            _ = len(words)  # read through its address by the upload
        brought.append(held)
        p.params[j] = held
    return p^


def _program_method[E: Exec & Movable & Deinitable, KIND: Int](
    slot: _SlotPtr, query: Int, a: SessionArgs, arrays: SessionArrays, mut sink: SessionSink,
) raises:
    """One Program method (bindings/autograd_program_public_dispatch_pyapi_pack.mojo `ops_program_public_execute_py`
    over typed values). The Program's `*arrays` are the array block (C54 variadic, in capture order), then the
    named arrays of the method (`targets`, the validation set) after them."""
    if query == SESSION_Q_PROGRAM_FREE:
        if slot[].pid != 0 and len(slot[].vmap_steps) > 0:
            # lane w1341: with the programs made for the counts of units met (none where its session is closed: they went)
            var home = _SlotPtr(unsafe_from_address=_STORE.lookup(slot[].owner))
            if home[].addr != 0:
                vmap_made_free[E](Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=home[].addr), slot)
        if slot[].pid != 0:
            var owner = _SlotPtr(unsafe_from_address=_STORE.lookup(slot[].owner))
            if owner[].addr != 0:
                var o = Pointer[OpsSession[E], MutUntrackedOrigin](unsafe_from_address=owner[].addr)
                o[].program_free(slot[].pid)
            slot[].pid = 0
        return
    var owner = _owner_slot(slot)
    var s = _session_ptr[E](owner)
    var sid = owner[].sid
    var pid = slot[].pid
    if len(slot[].vmap_steps) > 0 and query != SESSION_Q_TRANSFORM_FIRST:
        # lane w1341: a Program mapped without axis_size (autograd/program_vmap_open.mojo): the program for the count of
        # units this call's arrays say, where the call has the program's inputs; every other method is refused in words,
        # but vmap, the first of the transforms. One length test a call of every other program
        if not (query == SESSION_Q_PROGRAM_RUN or query == SESSION_Q_PROGRAM_PROFILE or query == SESSION_Q_PROGRAM_RUN_DYNAMIC
                or query == SESSION_Q_PROGRAM_RUN_IF or query == SESSION_Q_PROGRAM_WHILE_LOOP
                or query == SESSION_Q_PROGRAM_VJP_IF or query == SESSION_Q_PROGRAM_VJP_WHILE):
            _sized_alone(slot, "this method of a Program")
        pid = vmap_sized[E](s, slot, arrays, 0, arrays.count)
    if query == SESSION_Q_PROGRAM_RUN or query == SESSION_Q_PROGRAM_PROFILE or query == SESSION_Q_PROGRAM_RUN_DYNAMIC:
        var block = arrays
        var held = _NamedInputs()
        if slot[].kind == SESSION_KIND_IMPORTED:
            # ImportedProgram: positional or by name (lane deleted-doors-audit); one compare for a Program
            block = _imported_inputs(slot[].io, arrays, s[].programs[s[]._program_index(pid)].n_in, held)
        var out_ids = _program_out_ids(s[], pid, slot[].ints)
        if query == SESSION_Q_PROGRAM_RUN_DYNAMIC:
            # run_dynamic(*arrays, optimize=False, profile=False): dynamic_shapes 2 (compatibility checked at each node)
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, True, a.truthy(0), a.truthy(1), True, sink,
                                      out_ids, slot[].hs)
        elif query == SESSION_Q_PROGRAM_RUN and slot[].kind == SESSION_KIND_IMPORTED:
            # lane w687: ImportedProgram.run / run_torch(*arrays, stream=0): its one parameter, the caller's stream
            # handle (no dynamic shapes or optimize: it had no parameters before, so a.truthy(0) / (1) read False)
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, False, False, False, False, sink,
                                      out_ids, slot[].hs, a.integer(0, "stream", 0))
        elif query == SESSION_Q_PROGRAM_RUN:
            # run(*arrays, dynamic_shapes=False, optimize=False, stream=0) (lane w687: the stream, parameter 2)
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, a.truthy(0), a.truthy(1), False, False,
                                      sink, out_ids, slot[].hs, a.integer(2, "stream", 0))
        else:
            # profile(...): run's form with the report
            _program_execute[E, KIND](s, sid, pid, block, 0, block.count, a.truthy(0), a.truthy(1),
                                      query == SESSION_Q_PROGRAM_PROFILE, False, sink, out_ids, slot[].hs)
        _ = held^  # the reordered words the run read, kept alive past it
        return
    if query == SESSION_Q_PROGRAM_IO_LAYOUT:
        # lane w683 (Design 1 item 1): THE TYPED DESCRIPTORS, asked once per program (a program's layout never changes
        # after it is made): `inputs` / `outputs` int64 (n, 12) rows (`_io_layout_rows`), `input_names` /
        # `output_names` TEXT (an ImportedProgram's declared names; a Program's input0 ... / output0 ...). Read in place
        # lane w1261 (audit w1251a's part B): `elementwise`, one int64 word: 1 where every node of the program is
        # elementwise in its arrays (autograd/program_slots.mojo `slots_points`: one walk of the nodes and, a call, its
        # function's own declaration, once a program and kept with it), which the solvers' replay door reads before it
        # replays a program over many points in one run
        var each_point = List[UInt8](length=8, fill=UInt8(0))
        each_point[0] = UInt8(1) if slots_points(s[], s[]._program_index(pid)) else UInt8(0)
        ref d = s[].programs[s[]._program_index(pid)]
        var in_ints = List[Bool](capacity=len(d.in_shapes))
        for k in range(len(d.in_shapes)):  # driver-loop: over the program's inputs (descriptors, once per read)
            in_ints.append(k < len(d.in_kinds) and d.in_kinds[k] == PROGRAM_IN_IDS)
        var out_ids = _program_out_ids(s[], pid, slot[].ints)
        var out_ints = List[Bool](capacity=len(d.out_shapes))
        for k in range(len(d.out_shapes)):  # driver-loop: over the program's outputs (descriptors, once per read)
            out_ints.append(k < len(out_ids) and out_ids[k] != 0)
        var in_names = List[String]()
        var out_names = List[String]()
        if slot[].kind == SESSION_KIND_IMPORTED:
            in_names = _io_names(slot[].io, "inputs")
            out_names = _io_names(slot[].io, "outputs")
        else:
            for k in range(len(d.in_shapes)):  # driver-loop: over the program's inputs
                in_names.append("input" + String(k))
            for k in range(len(d.out_shapes)):  # driver-loop: over the program's outputs
                out_names.append("output" + String(k))
        sink.put_field(ResultArray(String("inputs"), MEMBER_I64, 2, len(d.in_shapes), _IO_LAYOUT_WORDS,
                                   _io_layout_rows(d.in_shapes, in_ints, slot[].hs, 0)))
        sink.put_field(ResultArray(String("outputs"), MEMBER_I64, 2, len(d.out_shapes), _IO_LAYOUT_WORDS,
                                   _io_layout_rows(d.out_shapes, out_ints, slot[].hs, len(d.in_shapes))))
        sink.put_field(ResultArray(String("input_names"), 5, 1, len(in_names), 0, _io_layout_names(in_names)))
        sink.put_field(ResultArray(String("output_names"), 5, 1, len(out_names), 0, _io_layout_names(out_names)))
        sink.put_field(ResultArray(String("elementwise"), MEMBER_I64, 1, 1, 0, each_point^))
        return
    if query == SESSION_Q_PROGRAM_DESCRIBE:
        # lane parity-nn: the four descriptor attributes of Python's Program, read in place (no program copy)
        ref d = s[].programs[s[]._program_index(pid)]
        var doc = JsonDoc()
        var root = json_add_object(doc)
        json_put(doc, root, "input_shapes", _json_shapes(doc, d.in_shapes))
        json_put(doc, root, "output_shapes", _json_shapes(doc, d.out_shapes))
        var kinds = json_add_array(doc)
        for k in range(len(d.in_kinds)):  # driver-loop: over the program's inputs (descriptors, once per read)
            json_push(doc, kinds, json_add_int(doc, d.in_kinds[k]))
        json_put(doc, root, "input_kinds", kinds)
        var handles = json_add_array(doc)
        for k in range(len(d.params)):  # driver-loop: over the program's parameter handles (once per read)
            json_push(doc, handles, json_add_int(doc, d.params[k]))
        json_put(doc, root, "params", handles)
        sink.put_text("info", _json_text(doc, root))
        return
    if query == SESSION_Q_PROGRAM_INSPECT:
        # inspect(*, optimize=False) (bindings/autograd_program_pyapi_door.mojo:434), as JSON
        # (lane w1213: the body is autograd/program_walk.mojo's, over the one walk that validate reads too)
        # lane w1353: explain=True answers, in its place, where each operation runs, what its value holds and what rewrites
        # it (autograd/program_explain.mojo). One test a report
        if a.truthy(1):
            var names = List[String]()
            if slot[].kind == SESSION_KIND_IMPORTED:
                names = _io_names(slot[].io, "inputs")
            sink.put_text("report", program_explain_json[E](s[], pid, names, a.truthy(0)))
            return
        sink.put_text("report", program_inspect_json(s[].programs[s[]._program_index(pid)], a.truthy(0)))
        return
    if query == SESSION_Q_PROGRAM_VALIDATE:
        # validate(*, device=None, mode=None, training=False, wrt=None) (lane w1213): the program's checks without a run,
        # as JSON (autograd/program_validate.mojo). `wrt` names inputs and parameters; an imported model's inputs have
        # the names its file declares
        var names = List[String]()
        if slot[].kind == SESSION_KIND_IMPORTED:
            names = _io_names(slot[].io, "inputs")
        sink.put_text("report", program_validate_json[E](s[], pid, names, a.word(0), a.word(1), a.truthy(2), a.value(3)))
        return
    if query == SESSION_Q_PROGRAM_RUN_IF or query == SESSION_Q_PROGRAM_WHILE_LOOP:
        # run_if(condition, otherwise, *arrays, optimize=False); while_loop(*arrays, condition, max_iterations,
        # optimize=False, check_every=None, iteration=False)
        var loop = query == SESSION_Q_PROGRAM_WHILE_LOOP
        if s[].tape.is_recording():
            raise Error("control flow requires an inference session")
        var body = s[].program(pid)
        var limit = 0
        var optimize = False
        var every = 1
        var iteration = False
        var brought = List[Int]()  # the parameters of a component of another session, for this call (`_component`)
        try:
            var condition = _component[E](s, a.handle_of(0), slot[].owner, "condition", brought, arrays)
            var other = body.copy()
            if loop:
                limit = a.integer(1, "max_iterations", 0)
                optimize = a.truthy(2)
                every = 0 if a.nil(3) else a.integer(3, "check_every", 1)
                iteration = a.truthy(4)
            else:
                if a.nil(1):
                    raise Error("TypeError: a conditional Program operation requires an otherwise Program")
                other = _component[E](s, a.handle_of(1), slot[].owner, "otherwise", brought, arrays)
                optimize = a.truthy(2)
            var condition_id = 0
            var other_id = 0
            if optimize:  # lane w1130: the plans the programs keep; no plan is asked without optimize
                condition_id = _component_id[E](s, a.handle_of(0), slot[].owner, "condition", arrays)
                if not loop:
                    other_id = _component_id[E](s, a.handle_of(1), slot[].owner, "otherwise", arrays)
            var plan = control_prepare_of(s, body^, condition^, other^, loop, True, limit, optimize, every if loop else 1,
                                          iteration, False, pid, condition_id, other_id)
            var inputs: List[ProgramInput]
            if plan.is_loop and plan.iteration_input:
                inputs = _program_inputs(control_state_view(plan.body), arrays, 0, arrays.count, True, slot[].hs)
            else:
                inputs = _program_inputs(plan.body, arrays, 0, arrays.count, True, slot[].hs)
            var r = control_run[E, KIND](sid, plan, inputs^)
            for k in range(len(r.outputs)):  # driver-loop: over program outputs
                sink.put_field(_output_field(k, r.outputs[k], slot[].hs, plan.body.n_in))
            if plan.is_loop:
                # dst k is the schema's output k (core/schema/nn_session.json while_loop: outputs, iterations, stopped), as
                # every adapter lays its dst block; were dsts 0 and 1, so a caller's iterations word stayed 0 and a dst
                # given for `outputs` would have taken an int (w31-pa, box run 0098, parity_a program row 2)
                sink.put_int(1, "iterations", r.iterations)
                sink.put_int(2, "stopped", 1 if r.stopped else 0)
        finally:
            for k in range(len(brought)):  # small-loop(a component's parameters: none for one of the same session)
                s[].free(brought[k])
        return
    if query == SESSION_Q_PROGRAM_DECODE:
        # decode(*arrays, n, state=None, unroll=None, iteration=False) (bindings/autograd_program_control_pyapi_pack
        # .mojo:51); `state` a DICT of state handle -> array: through C the state arrays come after the inputs in the
        # array block, and `state` lists their handles in the same order (an INTEGERS value)
        var n_state = 0 if a.nil(1) else a.count(1)
        var n_inputs = arrays.count - n_state
        if n_state > 0:
            for i in range(n_state):  # driver-loop: over the caller's state tensors
                var h = a.item(1, i, "state handle", 1)
                if not s[].is_state(h):
                    raise Error("ValueError: decode: handle " + String(h) + " is not a state tensor of this session")
                var made = arrays.input(n_inputs + i, "decode state", s[].is_integer(h), True)  # w642 N5
                s[].load_into(h, made[0])
        var unroll = 0 if a.nil(2) else a.integer(2, "unroll", 1)
        var plan = control_prepare[E, KIND](sid, pid, 0, 0, sid, sid, a.integer(0, "n", 0), False, unroll,
                                            a.truthy(3), True)
        var inputs: List[ProgramInput]
        if plan.iteration_input:
            inputs = _program_inputs(control_state_view(plan.body), arrays, 0, n_inputs, True, slot[].hs)
        else:
            inputs = _program_inputs(plan.body, arrays, 0, n_inputs, True, slot[].hs)
        var r = control_run[E, KIND](sid, plan, inputs^)
        for k in range(len(r.outputs)):  # driver-loop: over program outputs
            sink.put_field(_output_field(k, r.outputs[k], slot[].hs, plan.body.n_in))
        sink.put_field(_host_field("tokens", r.history[0]))
        sink.put_int(2, "iterations", r.iterations)  # schema output 2 (decode: outputs, tokens, iterations; row 0)
        return
    if query == SESSION_Q_PROGRAM_VJP_IF or query == SESSION_Q_PROGRAM_VJP_WHILE:
        # vjp_if(condition, otherwise, *arrays, seeds, parameters=None); vjp_while(*arrays, condition,
        # max_iterations, seeds, parameters=None). The seeds are arrays after the inputs (one per output: the
        # array block's tail), `seeds` their count
        var loop = query == SESSION_Q_PROGRAM_VJP_WHILE
        var condition = vmap_component[E](s, a.handle_of(0), slot[].owner, "condition", arrays)
        var other = 0
        var limit = 0
        var params_at = 2
        if loop:
            limit = a.integer(1, "max_iterations", 0)
        else:
            if a.nil(1):
                raise Error("TypeError: a conditional Program operation requires an otherwise Program")
            other = vmap_component[E](s, a.handle_of(1), slot[].owner, "otherwise", arrays)
        if not loop and arrays.own(0):
            # lane w1252: vjp_if on the library's own slots (a solver's gradient where its state lies); one bit test a
            # call on host arrays. It answers the outputs and the inputs' gradients, no parameter's. (A caller's device
            # tensor is no such array: it goes on to `SessionArrays.input`, which refuses it in its words.)
            if not a.nil(params_at):
                raise Error("TypeError: vjp_if on the library's own slots answers the outputs and the gradients of the "
                            + "inputs; parameters= is answered for host arrays")
            _program_slots_vjp[E, KIND](s[].programs[s[]._program_index(pid)].n_in, sid, pid, condition, other, arrays)
            return
        var words: List[Int] = [sid, condition, sid, other]
        var plan = control_vjp_prepare[E, KIND](sid, pid, words, limit)
        var n_inputs = plan.body.n_in
        # (no declared ranks: a gradient call answers and takes the captured shapes, its seeds included)
        var prepared = _program_inputs(plan.body, arrays, 0, n_inputs, True, List[Int](), not plan.is_loop)
        var requested = _fit_parameters(a, params_at)
        var st = control_vjp_forward[E, KIND](sid, plan, prepared^, requested[1], requested[0])
        var seed_list = List[ProgramInput]()
        try:
            if arrays.count - n_inputs != len(st.outputs):
                raise Error("ValueError: control VJP needs one seed per output")
            for k in range(len(st.outputs)):  # small-loop(outputs: one seed per program output)
                var made = arrays.input(n_inputs + k, "seed", False, True)  # w642 N5
                seed_list.append(ProgramInput(made[0], made[1], List[Float64](), List[Int64]()))
        except error:
            control_vjp_abort[E, KIND](sid, st^)
            raise error^
        var r = control_vjp_finish[E, KIND](sid, st^, seed_list^)
        for k in range(len(r.values)):  # driver-loop: over program outputs
            sink.put_field(_host_field("output" + String(k), r.values[k]))
        for k in range(len(r.input_gradients)):  # small-loop(inputs: one gradient per program input)
            if r.input_present[k]:
                sink.put_field(_host_field("input_gradient" + String(k), r.input_gradients[k]))
        for k in range(len(r.parameters)):  # small-loop(parameters: one gradient per parameter)
            if r.parameter_present[k]:
                sink.put_field(_host_field("parameter_gradient" + String(r.parameters[k]), r.parameter_gradients[k]))
        # schema outputs 3 and 4 (vjp_while: outputs, input_gradients, parameter_gradients, iterations, stopped)
        sink.put_int(3, "iterations", r.iterations)
        sink.put_int(4, "stopped", 1 if r.stopped else 0)
        return
    # (fit and fit_if are autograd/session_fit_member.mojo's: the member sends them there)
    if query == SESSION_Q_PROGRAM_SAVE:
        # save(path, *, verify=True) (bindings/autograd_program_save_pyapi_door.mojo:79): no input / output names
        # (an ImportedProgram's names are its importer's: NN2b)
        program_save_verified[E, KIND](sid, pid, a.text(0), List[String](), List[String](),
                                       package_version(), _platform_word(), a.truthy(1))
        return
    if query == SESSION_Q_PROGRAM_SAVE_TRAINING:
        # save_training(path, *, optimizer, source=None)
        var opt = a.integer(1, "optimizer", 1)
        var part = ProgramTrainingSource()
        if not a.nil(2):
            var src = _source_of_handle(a.handle_of(2), "Program.save_training")
            _need_sealed(src[].spec, "a training checkpoint with source=")
            part = batch_source_part_of(src[].spec)
        # lane driver-gaps: a program loaded at a position inside an epoch and not fitted since keeps it in the file
        sink.put_int(0, "bytes", program_training_save_at[E, KIND](sid, pid, opt, a.text(0), part, slot[].array_at))
        return
    if query == SESSION_Q_PROGRAM_SAVE_CONTROL:
        # save_control(path, *, condition, otherwise=None, max_iterations=None, optimizer=None, seed=0)
        var condition = _program_component(a.handle_of(1), slot[].owner, "condition")
        var loop = a.nil(2)
        var other = 0
        var limit = 0
        if loop:
            limit = a.integer(3, "max_iterations", 0)
        else:
            other = _program_component(a.handle_of(2), slot[].owner, "otherwise")
        var optimizer = 0 if a.nil(4) else a.integer(4, "optimizer", 1)
        sink.put_int(0, "bytes", control_save[E, KIND](sid, sid, pid, sid, condition, loop, 0 if loop else sid, other,
                                                       not a.nil(3), limit, a.text(0), optimizer, a.seed64(5, "seed")))
        return
    if query >= SESSION_Q_TRANSFORM_FIRST and query <= SESSION_Q_TRANSFORM_LAST:
        # lane w1301: vmap, grad, jacrev, jacfwd, hessian, jvp, vjp: another Program of the same session
        # (autograd/program_transforms.mojo). Behind every other method's test: none of them pays a compare for these
        program_transform[E](s, slot, query, a, sink)
        return
    raise Error("NotImplementedError: mojolearn core: Program method number " + String(query)
        + " is not offered through the C functions; call one of the Program methods the library's manifest lists")


def _session_run[E: Exec & Movable & Deinitable, KIND: Int](
    slot: _SlotPtr, handle: Int, a: SessionArgs, arrays: SessionArrays, mut sink: SessionSink,
) raises:
    """ops door:821: Session.run(program, *arrays, dynamic_shapes=False, optimize=False); `slot` the Session's,
    `handle` its member handle."""
    var s = _session_ptr[E](slot)
    var program = _program_of_handle(a.handle_of(0), "program", True)
    if program[].owner != handle:
        raise Error("ValueError: Program belongs to another Session")
    # (lane w1341: the program itself, or for one mapped without axis_size the program for the arrays' count of units)
    var pid = vmap_sized[E](s, program, arrays, 0, arrays.count)
    var out_ids = _program_out_ids(s[], pid, program[].ints)
    _program_execute[E, KIND](s, slot[].sid, pid, arrays, 0, arrays.count, a.truthy(1), a.truthy(2), False,
                              False, sink, out_ids, program[].hs)


# ---------------------------------------------------------------- the entry


def _program_part[E: Exec & Movable & Deinitable, KIND: Int](operation: Int, aa: Int, na: Int, np: Int, nf: Int) raises:
    var request = session_part_open(aa, na, np, nf)
    var call = request[0]
    var slot = request[1]
    var a = SessionArgs(call[].values, call[].value_count)
    var arrays = session_call_arrays(call)
    var sink = session_call_sink(call)
    if slot[].kind == SESSION_KIND_SESSION:
        if operation != _SOP_PROGRAM_RUN:
            raise Error("NotImplementedError: mojolearn core: Session method number " + String(operation)
                + " is not one of a Program's runs")
        _session_run[E, KIND](slot, call[].state, a, arrays, sink)
    else:
        _program_method[E, KIND](slot, operation, a, arrays, sink)
    session_call_answer(call, sink)


def session_program_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The Program methods' part of the NN_SESSION member (module note), on this library's column: `operation` the
    method's number, addresses [the caller's MemberCall, the state's slot] (autograd/session_parts.mojo)."""
    try:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _program_part[HostExec, OPS_HOST](operation, aa, na, np, nf)
        else:
            _program_part[DeviceExec, OPS_DEVICE](operation, aa, na, np, nf)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
