# SPDX-License-Identifier: Apache-2.0
"""Native ordered gradient sum for the parallel owners.

`parallel_training.ordered_sum_gradients` folds gradient shards here in their
given order. This module owns admission and
the fold's kernel sequence; it introduces no new numerical kernel or
topology-dependent reduction order.

UNPACK and PACK only: the extent rule and the ordered fold are typed, in
bindings/parallel_mlp_native_run.mojo (device) and
core/ordered_gradient_sum_host.mojo (CPU).
"""
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (the SmallMLPTrainer state and gradient operations of the parallel owners: mlp_validate_state,
# mlp_snapshot, mlp_publish, mlp_from_state, mlp_batch, mlp_targets, mlp_gradients_open / _close / _on /
# _from_state / _from_checked, mlp_apply_from_state, the operations snapshot, validate, from_state,
# publish, gradient and apply, and the boundary's model and optimizer classes). The module and its
# `parallel_mlp_call` entry keep their names: the ordered sum is what they hold now.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from std.memory import unsafe_memcpy
from bindings.optimizer_admission_door import opt_guards, opt_value
from bindings.generation_buffers_door import GENERATION_BOUNDARY, generation_array
from bindings.py_balanced import py_call, py_setitem, py_type
from bindings.parallel_byte_native_door import _parallel_array, _parallel_view
from core.shared_slot import SharedSlot
from std.python._cpython import GILReleased
from core.entry_table import EntryRef, entry_ref_unresolved
from core.samba_entry_table import SambaEntryKey, samba_ref, samba_vendor_word, SAMBA_TABLE_TRAINING
from core.function_device import FunctionDevice, function_device_decide
from core.ordered_gradient_sum_host import ordered_gradient_sum_cpu
from providers.python.device_route_boundary_door import device_unpack
from bindings.parallel_mlp_native_run import mlp_registry_extent, mlp_ordered_fold
from bindings.parallel_keys_unpack import (
    parallel_keys,
    PARALLEL_MLP_OPN_INITIALIZE,
    PARALLEL_MLP_OPN_ORDERED_SUM,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item


struct ParallelMlpBoundary(Defaultable, Movable):
    var bi: PythonObject
    var entries: PythonObject
    var mode: String
    # The training image's neural primitive entry (core/samba_entry_table.mojo,
    # SAMBA_TABLE_TRAINING), resolved ONCE at initialize for the admitted
    # (mode, vendor) key. `accumulate` (op 9) is called through it with
    # plain words (`optimizer_step`, op 25, left with SmallMLPTrainer); they were Python attribute
    # fetches of the binding called through CPython (lane
    # entangled-native-modules, 2026-11-12). A resolution refusal is kept and
    # raised at the first call, so initialize refuses exactly what it did.
    var primitives: EntryRef
    var primitives_error: String
    # True when the admitted vendor is the host's (vendor word 0: a CPU-only
    # installation), decided ONCE at initialize (lane ogs-cpu): the ordered
    # gradient sum then runs its CPU fold (core/ordered_gradient_sum_host.mojo)
    # for device=None, and an explicit device="gpu" is refused in words.
    var host_process: Bool
    # The optimizer owner's admission context (python/mojolearn/_training_impl.py
    # `_OPT_CONTEXT`), connected at initialize: the public ordered sum admits its
    # shards by the optimizer's rules (bindings/optimizer_admission_door.mojo).
    var admission: PythonObject

    def __init__(out self):
        self.bi = PythonObject(None)
        self.entries = PythonObject(None)
        self.mode = String()
        self.primitives = entry_ref_unresolved()
        self.primitives_error = String("parallel MLP: training primitives are not connected")
        self.host_process = False
        self.admission = PythonObject(None)


# V2: the layout gained the resolved primitive entry (V1 held Python entries).
# V3 (lane ogs-cpu): the layout gained `host_process`.
# V4 (2026-12-01): the layout lost the SmallMLPTrainer and AdamW classes, the
# environment mapping and the lock, with SmallMLPTrainer.
# V5 (2026-12-01, lane p090n-sambarm): the layout gained the admission context, with
# ParallelNeuralTrainer's removal (its dispatcher admitted the public ordered sum).
comptime PARALLEL_MLP_BOUNDARY = SharedSlot[ParallelMlpBoundary, "MojolearnParallelMlpBoundaryV5"]


def _mlp_primitives() raises -> EntryRef:
    var b = PARALLEL_MLP_BOUNDARY.get_or_create_ptr()
    if b[].primitives.word == 0:
        raise Error(b[].primitives_error)
    return b[].primitives


def ordered_sum_initialize(binding: PythonObject, mode: String, vendor: String, admission: PythonObject) raises:
    """Import-time connection (`parallel_training.py`): the training image of the
    process mode, read once for its mode and vendor, the neural primitive entry
    the device fold calls, and the optimizer admission context."""
    var b = PARALLEL_MLP_BOUNDARY.get_or_create_ptr()
    b[].bi = Python.import_module("builtins")
    b[].mode = mode
    b[].admission = admission
    b[].entries = b[].bi.dict()
    for name in [String("training_numeric_mode"), String("training_vendor")]:  # small-loop(the fixed training entry names)
        var entry = PythonObject(None)
        try:
            entry = py_call(b[].bi.getattr, binding, name)
        except:
            pass
        if entry is not None and py_type(entry) is not py_type(b[].bi.len):
            raise Error("parallel MLP: training entries must be compiled native functions")
        py_setitem(b[].entries, name, entry)
    var nk = parallel_keys()
    if Int(py=py_item(b[].entries, nk[].k_training_numeric_mode)()) != (1 if mode == "identical" else 0) or String(py_item(b[].entries, nk[].k_training_vendor)()) != vendor:
        raise Error("parallel MLP: compiled mode/vendor admission mismatch")
    b[].primitives = entry_ref_unresolved()
    var word = samba_vendor_word(vendor)
    b[].host_process = word == 0
    if word < 0:
        b[].primitives_error = String("parallel MLP: unsupported native vendor ") + vendor
    else:
        try:
            b[].primitives = samba_ref[SAMBA_TABLE_TRAINING](SambaEntryKey(1 if mode == "identical" else 0, word))
        except problem:
            b[].primitives_error = String(problem)

def _mlp_mode() raises:
    if PARALLEL_MLP_BOUNDARY.get_or_create_ptr()[].mode != "identical":
        raise Error("parallel training requires an identical model")


comptime ORDERED_SUM_NAME = "mojolearn.parallel_training.ordered_sum_gradients"


def neural_ordered_sum_device(parts: PythonObject, device_value: PythonObject) raises -> PythonObject:
    """UNPACK of the public `ordered_sum_gradients(parts, device=...)` (lane
    ogs-cpu): the `device` word admitted ONCE, by the estimators' read
    (`device_unpack`) and the public functions' rule (`function_device_decide`,
    core/function_device.mojo), before any work. Both implementations exist:
    the GPU pair fold and the CPU fold (core/ordered_gradient_sum_host.mojo).
    `None` costs one identity compare and runs exactly today's route."""
    _mlp_mode()  # first, as before: the boundary (and its builtins) is admitted
    var b = PARALLEL_MLP_BOUNDARY.get_or_create_ptr()
    var request = device_unpack(device_value, b[].bi)
    var device = function_device_decide(request, b[].host_process, True, True, String(ORDERED_SUM_NAME))
    return neural_ordered_sum_on(parts, device)


def _ordered_sum_container(value: PythonObject, label: String) raises:
    var b = PARALLEL_MLP_BOUNDARY.get_or_create_ptr()
    var cls = py_type(value)
    if cls is not b[].bi.list and cls is not b[].bi.tuple:
        raise Error("TypeError: parallel " + label + " requires a native list or tuple; Python iteration hooks are not accepted")


def ordered_sum_public(parts: PythonObject, device_value: PythonObject) raises -> PythonObject:
    """UNPACK admission of the public `ordered_sum_gradients(parts, device=...)`:
    the shards and each shard's tensors are native lists or tuples, and every
    tensor is admitted by the optimizer's rules (exact Array, native buffers,
    NumPy arrays; no Python protocol or hook runs) after the class-layout guards.
    It was ParallelNeuralTrainer's dispatcher's admission of this operation (by
    the Samba admission walk) until that trainer left with Samba (2026-12-01).
    Then the fold (`neural_ordered_sum_device`)."""
    _mlp_mode()  # first, as before: the boundary (and its builtins) is admitted
    var b = PARALLEL_MLP_BOUNDARY.get_or_create_ptr()
    _ordered_sum_container(parts, "gradient shards")
    for i in range(len(parts)):  # driver-loop: over logical shard containers before native reduction
        _ordered_sum_container(parts[i], "gradient tensors")
    opt_guards(b[].admission)
    opt_value(parts, b[].admission)
    return neural_ordered_sum_device(parts, device_value)


def neural_ordered_sum_on(parts: PythonObject, device: FunctionDevice) raises -> PythonObject:
    """The ordered fold after the caller's mode admission (`_mlp_mode`, once)."""
    var b = PARALLEL_MLP_BOUNDARY.get_or_create_ptr()
    # The CPU fold runs for an explicit device="cpu" beside a GPU set, and on
    # a CPU-only installation for every admitted word (its one device is the
    # host; it ran the host training image's `accumulate` before lane ogs-cpu:
    # the same per-element step, so the same bits). Decided once per call.
    var host = device.host_beside or b[].host_process
    var shards = py_call(b[].bi.list, parts)
    if len(shards) == 0:
        raise Error("ordered reduction needs at least one shard")
    var first = py_call(b[].bi.list, shards[0])
    var total = b[].bi.list()
    var dims = List[List[Int]]()
    var counts = List[Int]()
    var count = 0
    for j in range(len(first)):  # driver-loop: over the caller's gradient tensor registry
        var view = _parallel_view(first[j])
        var shape = first[j].shape if py_type(first[j]) is GENERATION_BOUNDARY.get_or_create_ptr()[].array_cls else view.shape
        var axes = List[Int]()
        for axis in range(len(shape)):  # small-loop(gradient shape dimension words)
            axes.append(Int(py=shape[axis]))
        var n = mlp_registry_extent(axes, count)
        count += n
        counts.append(n)
        # Ordered addition historically admits nonfinite float32 inputs; the
        # existing accumulation kernel owns canonicalization. Do not turn a
        # preparation helper's finite scan into a new reduction restriction.
        _ = py_call(total.append, _parallel_array(first[j], axes, False, False))
        dims.append(axes^)
    if len(shards) == 1:
        return total
    if len(first) == 0 or count == 0:
        raise Error("ordered reduction needs nonempty gradient tensors")
    # Row N093: every shard is copied ONCE into one [S, count] buffer (slot
    # k = shard k), then the same pair fold as before runs in the same
    # ascending order IN PLACE: step k reads slots k-1 (the running total)
    # and k (shard k) as one [2, count] block and writes the pair's sum over
    # slot k. The `accumulate` entry uploads its parts before it writes its
    # output, so the overlap is safe, and the operands of every pair add are
    # the same values as the former copy-in / copy-out walk: same bits. Host
    # copies per step drop from 3 * (S - 1) * count words to (S + 1) * count.
    var n_shards = len(shards)
    var stacked = generation_array([n_shards, count])
    var stack = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(py=stacked._addr))
    var offset = 0
    for j in range(len(total)):  # driver-loop: over the first shard's gradient tensors
        unsafe_memcpy(dest=stack + offset, src=Pointer[UInt32, ImmUntrackedOrigin](unsafe_from_address=Int(py=total[j]._addr)), count=counts[j])
        offset += counts[j]
    for shard in range(1, n_shards):  # driver-loop: over logical gradient shards (one copy each)
        var current = py_call(b[].bi.list, shards[shard])
        if len(current) != len(total):
            raise Error("ordered reduction gradient tensor count mismatch")
        offset = 0
        for j in range(len(total)):  # driver-loop: over this shard's gradient tensors
            var value = _parallel_array(current[j], dims[j], False, False)
            unsafe_memcpy(dest=stack + shard * count + offset, src=Pointer[UInt32, ImmUntrackedOrigin](unsafe_from_address=Int(py=value._addr)), count=counts[j])
            offset += counts[j]
            _ = value^
    var base = Int(py=stacked._addr)
    # The slot that holds the folded total: n_shards - 1 on the GPU side (the
    # pair fold writes step k over slot k), 0 on the CPU side.
    var last = n_shards - 1
    if host:
        # RUN, CPU side: the same fold order and per-element step
        # (core/ordered_gradient_sum_host.mojo), elements across the host's
        # cores, under the one GIL release.
        with GILReleased(Python()):
            last = ordered_gradient_sum_cpu(base, count, n_shards)
    else:
        # Primitive op 9 (the former `accumulate` entry: addresses [out, parts],
        # ints [n, a, t_tokens]) through the entry resolved at initialize. One GIL
        # release covers the whole ordered fold (the Python entry released it per
        # shard); the fold order and every pair add are unchanged.
        var primitives = _mlp_primitives()
        with GILReleased(Python()):
            mlp_ordered_fold(primitives, base, count, n_shards)
    _ = stacked  # keep the Python owner alive through the native calls above
    var source = Pointer[UInt32, ImmUntrackedOrigin](unsafe_from_address=base) + last * count
    offset = 0
    for j in range(len(total)):  # driver-loop: over owned folded gradient output tensors
        var destination = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(py=total[j]._addr))
        unsafe_memcpy(dest=destination, src=source + offset, count=counts[j])
        offset += counts[j]
    _ = stacked^
    return total


def mlp_call(operation: Int, name: PythonObject, args: PythonObject) raises -> PythonObject:
    """`operation` is a `PARALLEL_MLP_OPN_*` code (-1 for a name the table
    does not hold); `name` is read only for the unknown operation's text."""
    if operation == PARALLEL_MLP_OPN_INITIALIZE:
        ordered_sum_initialize(args[0], String(args[1]), String(args[2]), args[3])
    elif operation == PARALLEL_MLP_OPN_ORDERED_SUM:
        # the public ordered_sum_gradients(parts, device=...): (parts, device)
        return ordered_sum_public(args[0], args[1])
    else:
        raise Error("parallel MLP: unknown operation " + String(name))
    return PythonObject(None)


def parallel_mlp_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    var args = PythonObject(from_borrowed=args_ptr)
    try:
        var nk = parallel_keys()
        var result = mlp_call(py_op_code(nk[].ops_mlp, args[0]), args[0], args[1])
        return result.steal_data()
    except error:
        if String(error).startswith("TypeError:"):
            return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
        if String(error).startswith("RuntimeError:"):
            return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
        if String(error).startswith("ImportError:"):
            return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
        return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
