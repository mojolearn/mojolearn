# SPDX-License-Identifier: Apache-2.0
# Cholesky `fit`, one native call (python/mojolearn/_cholesky_impl.py). The
# shell hands over `_door_binding()`: the binding that serves this object's
# tier (the CPU binding on a CPU-only install, whose mode read-back is
# `linalg_numeric_mode`; the GPU binding's is `gp_numeric_mode`). This owner makes the
# Python method's refusals, cross-checks the mode (`_extension`), reads the
# profile's ridge for `jitter=None`, and runs fit and solve on the Cholesky
# member (cholesky/cholesky_member.mojo, family 38; lane typed-core-L5, wave 5:
# the image's GP-table or linalg-table factor and solve, moved there with the
# same words), then stores the fitted fields, L_ a view of the held state. The
# same kernel on the same inputs: the bits do not move.
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.py_balanced import py_call, py_get, py_fields, py_setitem
from bindings.classical_arrays_door import classical_address
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.py_model_records import records_stamped_get, records_stamped_put, records_stampable, ContentRecord, RECORDS_PREPARED
from bindings.family_common_unpack import (
    FAMILY_F64P,
    family_repr,
    family_shape_repr,
)
from bindings.family_common_pack import (
    family_call,
    family_entry,
    family_array,
)
from bindings.py_balanced import py_contains, py_type
from bindings.parallel_plan_door import plan_devices, plan_enter, plan_exit, plan_require_identical
from core.device_plan import DEVICE_PLAN_WORKER, DEVICE_PLAN_CHOLESKY
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.classical_pandas_door import classical_admit_value
from bindings.host_inference_scalars_door import host_inference_scalar
from providers.python.estimator_binding_pyapi_door import estimator_binding
from providers.python.estimator_lifecycle_pyapi_unpack import estimator_fit_begin, estimator_fit_end
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_entry
from bindings.image_identity_pack import image_identity_mode_of, image_identity_words_of
from bindings.native_owner_lifetime_door import native_release_admit
from bindings.linalg_keys_unpack import linalg_keys, LinalgKeys
from bindings.py_balanced import py_item
from bindings.mode_answer_door import fast_answers_compiled_code
from providers.python.device_route_boundary_door import (
    device_binding_held, device_binding_device, device_admit, device_route_clear,
)
from core.device_route import DeviceRoute, DEVICE_CPU
from core.mode_answer import MODE_FAMILY_LINALG
from bindings.gp_native_boundary_door import gp_entry_key
from core.gp_entry_table import gp_table_resolve
from core.gp_native_api import GPDriver, GPCholLoadRequest, GP_CHOL_FACTOR, GP_CHOL_SOLVE
from bindings.linalg_ops_lowbit_run import LIN_OP_CHOL_FACTOR, LIN_OP_CHOL_SOLVE, LIN_OP_CHOL_JITTER, LIN_OPERATION_COUNT
from bindings.linalg_ops_lowbit_run import LIN_OP_LOAD, LIN_OP_FREE
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_connect_once, neural_descriptor_execute
from std.python._cpython import GILReleased
from std.memory import bitcast
from bindings.member_held_view_door import (
    member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify, member_held_object_view,
)
from bindings.member_view_array_pack import member_view_native_array
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_provider_id
from core.neural_descriptor_run import neural_descriptor_record_admit, neural_descriptor_record_call
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free, member_resolve_family,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE,
    MEMBER_F64,
)
from core.member_families import MEMBER_FAMILY_CHOLESKY
from core.device_route import DEVICE_GPU
from cholesky.cholesky_member import (
    CHOLESKY_KIND, CHOLESKY_PARAM_COUNT, CHOLESKY_IMAGE_WORD, CHOLESKY_RECORD_WORD, CHOLESKY_JITTER_WORD,
    CHOLESKY_SCALAR_COUNT, CHOLESKY_BLOCK_FACTOR, CHOLESKY_X_LOADED,
)
from bindings.operation_names_chol import (
    CHOL_OPN_FAMILY_CHOL_INITIALIZE, CHOL_OPN_FAMILY_CHOL_LOGDET, CHOL_OPN_FAMILY_CHOL_BINDING,
    CHOL_OPN_FAMILY_CHOL_DOOR, CHOL_OPN_FAMILY_CHOL_VENDOR, CHOL_OPN_FAMILY_CHOL_PROFILE_JITTER,
    CHOL_OPN_FAMILY_CHOL_FIT, CHOL_OPN_FAMILY_CHOL_SOLVE, CHOL_OPN_FAMILY_CHOL_PAR_FIT,
    CHOL_OPN_FAMILY_CHOL_PAR_SOLVE)


@fieldwise_init
struct CholImage(Movable):
    """The compiled image of one Cholesky estimator: the GP device image
    (`gp`: it links every cholesky kernel; readers `gp_*`) or the linalg CPU
    image (readers `linalg_*`), from the estimator's binding route."""
    var module: PythonObject
    var gp: Bool
    #: the tier word the image answers (`gp_numeric_mode` / `linalg_numeric_mode`), -1 when it was not asked
    #: (`_chol_image`) or the module answers none; the Cholesky member's CPU route is keyed by it (wave 5)
    var mode: Int


def _chol_image(model: PythonObject, context: PythonObject) raises -> CholImage:
    """The estimator's image, from its binding route
    (providers/python/device_route_boundary_door.mojo). The route holds the
    module under the name it was resolved by: `_mojolearn_gp` on a device
    route, `_mojolearn_linalg` on a CPU route (a CPU-only installation, or
    `device="cpu"` beside a device set: the CPU identical module connected at
    import, `_mojolearn_linalg_host`). A hit is one or two held-binding reads
    (record read, name and pointer compares); the process is not asked which
    set it is and the device is not read. A miss (first operation, a changed
    mode object, after `__init__` or `set_params`) reads the device once,
    picks the name from it and resolves through the shared estimator door."""
    var nk = linalg_keys()
    var requested = py_get(py_fields(model), nk[].k_numeric_mode)
    var backend = py_item(context, nk[].k_backend_fields)
    var default_mode = PythonObject(None)
    if requested is None:
        default_mode = py_item(backend, nk[].k__DEFAULT_MODE)
    var held = device_binding_held(model, "_mojolearn_gp", False, requested, default_mode, context)
    if held is not None:
        return CholImage(held, True, -1)
    held = device_binding_held(model, "_mojolearn_linalg", False, requested, default_mode, context)
    if held is not None:
        return CholImage(held, False, -1)
    var cpu_only = py_item(backend, nk[].k__CPU_ONLY) is not None
    var gp = not cpu_only
    if gp:
        gp = device_binding_device(model, py_fields(model), context, cpu_only,
                                   native_loaded_module("builtins")) != DEVICE_CPU
    var name = "_mojolearn_gp" if gp else "_mojolearn_linalg"
    return CholImage(estimator_binding(model, name, context, False), gp, -1)


def _chol_field(fields: PythonObject, key: PythonObject, name: String) raises -> PythonObject:
    """`family_field` with the held key (bw2-linalg): `fields[name]`, refused
    as the attribute lookup refused it; `name` is the refusal text only (it
    built the key str up to twice per call)."""
    var value = py_get(fields, key, PythonObject(None))
    if value is None and not py_contains(fields, key):
        raise Error("AttributeError: object has no attribute '" + name + "'")
    return value


def _chol_meta_key(nk: UnsafePointer[LinalgKeys, MutUntrackedOrigin], i: Int) -> PythonObject:
    """The held key of fixed Cholesky metadata field `i` (jitter, numeric_mode,
    n_, info_, nb_, _logdet, jitter_): the loops pick their key by index and
    build no str (they built one per field and test)."""
    if i == 0:
        return nk[].k_jitter.copy()
    if i == 1:
        return nk[].k_numeric_mode.copy()
    if i == 2:
        return nk[].k_n_.copy()
    if i == 3:
        return nk[].k_info_.copy()
    if i == 4:
        return nk[].k_nb_.copy()
    if i == 5:
        return nk[].k__logdet.copy()
    return nk[].k_jitter_.copy()


def _chol_fit_key(nk: UnsafePointer[LinalgKeys, MutUntrackedOrigin], i: Int) -> PythonObject:
    """The held key of fit-owned field `i` (n_, L_, info_, nb_, _logdet,
    jitter_, _mojolearn_fitted)."""
    if i == 0:
        return nk[].k_n_.copy()
    if i == 1:
        return nk[].k_L_.copy()
    if i == 2:
        return nk[].k_info_.copy()
    if i == 3:
        return nk[].k_nb_.copy()
    if i == 4:
        return nk[].k__logdet.copy()
    if i == 5:
        return nk[].k_jitter_.copy()
    return nk[].k__mojolearn_fitted.copy()


def _chol_admit_state(fields: PythonObject, context: PythonObject) raises:
    var nk = linalg_keys()
    # Exact owner storage is admitted by the shared family frontdoor. Its
    # scalar fields still require admission before any native conversion slot.
    for i in range(7):  # driver-loop: fixed Cholesky metadata fields
        var name = _chol_meta_key(nk, i)
        if py_contains(fields, name):
            host_inference_scalar(py_item(fields, name), context)
    if py_contains(fields, nk[].k_L_):
        classical_admit_value(py_item(fields, nk[].k_L_), context)
    if py_contains(fields, nk[].k__mojolearn_after_fit):
        raise Error("TypeError: Cholesky cannot invoke Python fit callbacks")


comptime _CHOL_STAMP = "linalg_chol_scalars_stamp_v1"


def _chol_admit_state_once(model: PythonObject, fields: PythonObject, context: PythonObject) raises:
    """`_chol_admit_state` with its scalar half admitted once per generation
    (lane ne1-e-records, row N238): while the model's generation word
    (bindings/py_model_records.mojo) is unchanged, its stored names and
    values are the same objects, and exact builtin scalars admit the same
    way again. `L_` is admitted on every call (an ndarray can be reshaped or
    retyped in place)."""
    var nk = linalg_keys()
    var stamped = records_stamped_get(RECORDS_PREPARED, model, _CHOL_STAMP)
    if stamped is not None and stamped[0] is fields:
        if py_contains(fields, nk[].k_L_):
            classical_admit_value(py_item(fields, nk[].k_L_), context)
        return
    _chol_admit_state(fields, context)
    if not (py_fields(model) is fields) or not records_stampable(model):
        return
    # restored by audit lane A1 (wave 5): wave 4f deleted this read while the loop below still reads `b`
    var b = builtin_types()
    for i in range(7):  # small-loop(fixed Cholesky metadata fields)
        var name = _chol_meta_key(nk, i)
        if py_contains(fields, name):
            var value = py_item(fields, name)
            var cls = py_type(value)
            if not (value is None or cls is b[].t_bool or cls is b[].t_int or cls is b[].t_float or cls is b[].t_str):
                return
    _ = records_stamped_put(RECORDS_PREPARED, model, _CHOL_STAMP, ContentRecord(), Python.tuple(fields))


def _chol_initialize(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = linalg_keys()
    var b = native_loaded_module("builtins")
    var jitter = args[0]
    classical_admit_value(jitter, context)
    if jitter is not None:
        if py_type(jitter) is b.bool or not Bool(py=py_call(b.isinstance, jitter, Python.tuple(b.int, b.float))):
            raise Error("TypeError: mojolearn Cholesky: jitter must be a float, 0.0 or None")
    # The parameter is stored as given (scikit-learn's get_params/clone
    # contract is identity); fit converts it to a float.
    var fields = py_fields(model)
    var mode = args[1]
    # NumericModeMixin's former constructor kept an existing instance mode
    # when numeric_mode=None was supplied during reinitialization.
    if mode is None and py_contains(fields, nk[].k_numeric_mode):
        mode = py_item(fields, nk[].k_numeric_mode)
    if mode is not None and py_type(mode) is not b.str:
        raise Error("ValueError: numeric_mode must be fast, identical or None")
    # `device=None | "gpu" | "cpu"`: checked where it is given, in the shared
    # words, before any field is published. The native reconstruction of
    # `set_params` and the model-selection constructor pass it third.
    var device = PythonObject(None)
    if len(args) > 2:
        device = args[2]
        classical_admit_value(device, context)
        device_admit(device, 0 if py_item(py_item(context, nk[].k_backend_fields), nk[].k__CPU_ONLY) is not None else 1, b)
    # Reinitialization must admit every released owner before publishing any
    # replacement. A user can have assigned an object with a Python finalizer
    # since the previous constructor; retaining the dictionary until this pass
    # succeeds keeps refusal atomic and runs none of those lifecycle hooks.
    var names = Python.tuple(nk[].k_jitter, nk[].k_numeric_mode)
    var replacements = Python.tuple(jitter, mode)
    for i in range(len(names)):  # driver-loop: two constructor-owned fields, admitted before any replacement
        if py_contains(fields, names[i]) and fields[names[i]] is not replacements[i]:
            native_release_admit(fields[names[i]], context)
    py_setitem(fields, nk[].k_jitter, jitter)
    py_setitem(fields, nk[].k_numeric_mode, mode)
    py_setitem(fields, "device", device)
    # A constructor run again (`set_params`) resolves the image again.
    device_route_clear(model)
    return PythonObject(None)


def _chol_extension(model: PythonObject, binding: PythonObject, context: PythonObject) raises -> CholImage:
    var nk = linalg_keys()
    # The public route is resolved from the connected registry. Legacy internal
    # callers may still provide the exact module; read its dictionary directly,
    # never an optional Python module __getattr__ hook.
    var b = builtin_types()
    var fields = py_fields(model)
    var want = py_get(fields, nk[].k_numeric_mode)
    if want is None:
        want = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    if py_type(want) is not b[].t_str:
        raise Error("ValueError: numeric_mode must be fast, identical or None")
    # The module it was handed answers which image it is: the GP image
    # exports `gp_numeric_mode`, the linalg CPU image `linalg_numeric_mode`.
    # Lane AIDR (wave 6): from the image's identity record (core/image_identity.mojo, no allocation) when the
    # module published one: it answers `gp` exactly when the image exports `gp_numeric_mode`, `linalg` when it
    # exports `linalg_numeric_mode`. A module with no record answering either is probed by name, as before.
    var got = image_identity_mode_of(binding, "gp")
    var gp = got >= 0
    if not gp:
        got = image_identity_mode_of(binding, "linalg")
    var recorded = got >= 0
    var getter = PythonObject(None)
    if not recorded:
        getter = neural_descriptor_entry(binding, "gp_numeric_mode", False)
        gp = getter is not None
        if getter is None:
            getter = neural_descriptor_entry(binding, "linalg_numeric_mode", False)
    if recorded or getter is not None:
        if not recorded:
            got = Int(py=family_call(getter))
        var codes = py_item(context, nk[].k_family_chol_mode_codes)
        var wanted = py_get(codes, want, PythonObject(None))
        if wanted is None or Int(py=wanted) != got:
            # lane fx-fast-mask: `fast` answered by the identical set (LINALG)
            # passes on the mismatch branch only; a matching call pays nothing.
            if not fast_answers_compiled_code(want, codes, got, MODE_FAMILY_LINALG):
                raise Error("RuntimeError: mojolearn Cholesky: requested numeric mode differs from the compiled binding")
    return CholImage(binding, gp, got)


# lane typed-core-L8 wave 4f: the three Cholesky entries run on the image's typed table, the GIL released: the GP image
# (device route, `gp_numeric_mode`) through GP_CHOL_* of its published GP table (core/gp_native_api.mojo), the linalg
# CPU image (`linalg_numeric_mode`) through LIN_OP_CHOL_* of its operations table (gemm/host/linalg_dispatch.mojo). Was
# the by-name `cholesky_factor` / `cholesky_solve` / `cholesky_profile_jitter` called with two Python lists of boxed
# words, which the binding read back word by word.


def _chol_gp(module: PythonObject) raises -> GPDriver:
    """The GP image's published table entry: one read of its `gp_native_key` and one table resolve."""
    return GPDriver(gp_table_resolve(gp_entry_key(module)).call)


def _chol_lin(module: PythonObject) raises -> PythonObject:
    """The linalg CPU image's operations-table provider, connected once per process (a hit is one entry read and
    one identity compare)."""
    return neural_descriptor_connect_once(module, "linalg_native_api_v1", String("mojolearn.linalg.v1"), LIN_OPERATION_COUNT)


def _f64_bits(value: Float64) -> Int:
    """A binary64 value as its bit pattern in the linalg table's integer span (exact)."""
    return Int(bitcast[DType.int64](value))


def _chol_jitter(image: CholImage) raises -> Float64:
    """The profile's pinned ridge, read from the image's table."""
    if image.gp:
        var driver = _chol_gp(image.module)
        var value = Float64(0)
        with GILReleased(Python()):
            value = driver.chol_jitter()
        return value
    var word = List[Float64](length=1, fill=0.0)
    _ = neural_descriptor_execute(_chol_lin(image.module), LIN_OP_CHOL_JITTER, [Int(word.unsafe_ptr())], List[Int](),
                                  List[Float64]())
    var value = word[0]
    _ = word^
    return value


# THE MEMBER (lane typed-core-L5, wave 5): fit and solve are UNPACK -> the Cholesky member (cholesky/cholesky_member.mojo,
# family 38, kind 0: the same GP-table or linalg-table calls on the same words, moved there) -> PACK. L_ is a VIEW of
# the held state's factor block (a mojolearn Array of this context's class, as the old `family_array`), pinned by the
# estimator's held owner (bindings/member_held_view_door.mojo). THE VIEW HOLD: plan key = the image module, context =
# this family's connected context (one dict per process); THE OBJECT KEY [the admitted L_'s address, the L_ field's
# identity] (audit lane A5, wave 5), words [n_, info_, nb_, _logdet, jitter_] (what the old solve read by name per
# call). A solve finds the held state; a miss (a loaded model, an
# assigned L_ or word) imports L_ and the words ONCE and re-points L_ to the new state's view.


def _chol_member_plan(model: PythonObject, image: CholImage, jitter: Float64, context: PythonObject,
    mut pins: PythonObject) raises -> MemberPlan:
    """The member plan of `image`: the GP image's published GP table (`gp_table_resolve`, the old `_chol_gp`), or
    the linalg CPU table's connected record (the old `_chol_lin`, as an id the plan pins); the member entry resolved
    once per image (a refit reads the held plan's). `pins` receives the image module and the provider."""
    var route = DeviceRoute(DEVICE_CPU)
    var record = 0
    var provider = PythonObject(None)
    if image.gp:
        var key = gp_entry_key(image.module)
        route = DeviceRoute(DEVICE_CPU if key.vendor == 0 else DEVICE_GPU)
        route.mode = key.mode
        route.vendor = key.vendor
        route.entry = gp_table_resolve(key)
    else:
        provider = _chol_lin(image.module)
        record = neural_descriptor_provider_id(provider)
        route.mode = image.mode
        route.vendor = 0
    # A CPU module that answers no numeric mode (`_chol_extension`: no `linalg_numeric_mode`) was run by the old
    # door on its own table with no mode check. The member's CPU route runs only that table's record (`record`), the
    # same code in either tier's image, whose states share one store: the entry of either tier serves, identical
    # first (audit lane A5, wave 5: this was refused).
    var any_tier = not image.gp and image.mode < 0
    var plan = MemberPlan()
    var prior = member_held_route_plan(model, image.module, context)
    if (prior.published and prior.plan.family == MEMBER_FAMILY_CHOLESKY and prior.plan.route.vendor == route.vendor
            and (prior.plan.route.mode == route.mode or any_tier)):
        plan.member = prior.plan.member
        route.mode = prior.plan.route.mode
    elif any_tier:
        route.mode = 1
        try:
            plan.member = member_resolve_family(MEMBER_FAMILY_CHOLESKY, route)
        except:
            route.mode = 0
            plan.member = member_resolve_family(MEMBER_FAMILY_CHOLESKY, route)
    else:
        plan.member = member_resolve_family(MEMBER_FAMILY_CHOLESKY, route)
    plan.route = route
    plan.family = MEMBER_FAMILY_CHOLESKY
    plan.kind = CHOLESKY_KIND
    var words = List[Float64](length=CHOLESKY_PARAM_COUNT, fill=0.0)
    words[0] = Float64(CHOLESKY_KIND)
    words[CHOLESKY_IMAGE_WORD] = 1.0 if image.gp else 0.0
    words[CHOLESKY_RECORD_WORD] = Float64(record)
    words[CHOLESKY_JITTER_WORD] = jitter
    plan.params = words^
    pins = Python.tuple(image.module, provider)
    return plan^


def _chol_member_call(plan: MemberPlan, operation: Int, lin_operation: Int, mut call: MemberCall) raises:
    """One member FIT / PREDICT with the GIL released, as the old door released it around the same table call. On
    the linalg CPU table the record's operation admission (which counts the call) is made first under the GIL, as
    `neural_descriptor_execute` made it."""
    if plan.params[CHOLESKY_IMAGE_WORD] == 0.0:
        neural_descriptor_record_admit(Int(plan.params[CHOLESKY_RECORD_WORD]), lin_operation)
    var py = Python()
    with GILReleased(py):
        _ = member_call(plan.member, operation, call)


# THE TWO PHASES (lane XG-A, wave 7b; the GIL-window decision, option (a)). The by-name exports of f2ed0dbf1e copied
# A (the GP images' factor) and L, B (every image's solve) with the GIL HELD and computed released; the member's
# one-call table entries make those copies inside the release. So the door makes the same copies first, with the GIL
# held, on the plan's table (GP_CHOL_LOAD, or the linalg CPU table's LIN_OP_LOAD for the solve: its factor export
# copied released already, so the linalg factor stays one call), hands the handle to the member
# (CHOLESKY_X_LOADED, `call.block`), and frees it after the call and on every refusal. A handle 0 (the GP device
# factor under CHOL_FAST_DEVIO reads A in place, as its export did) leaves the one-call entry.


def _chol_load(plan: MemberPlan, target: Int, first: Int, second: Int, n: Int, nrhs: Int) raises -> Int:
    """The copies of `target` (GP_CHOL_FACTOR: A; GP_CHOL_SOLVE: L and B) made on the plan's table with the GIL
    held; the handle (0: that table's body copies nothing)."""
    if plan.params[CHOLESKY_IMAGE_WORD] != 0.0:
        return GPDriver(plan.route.entry.call).chol_load(GPCholLoadRequest(target, first, second, n, nrhs))
    # the linalg CPU table: only the solve is loaded (op 33's range refusal, then its two copies)
    var word: List[Int] = [0]
    _ = neural_descriptor_record_call(Int(plan.params[CHOLESKY_RECORD_WORD]), LIN_OP_LOAD,
                                      [first, second, Int(word.unsafe_ptr())], [LIN_OP_CHOL_SOLVE, n, nrhs],
                                      List[Float64]())
    var handle = word[0]
    _ = word^
    return handle


def _chol_free(plan: MemberPlan, handle: Int) raises:
    """The handle `_chol_load` answered, released on its table (0: nothing)."""
    if handle == 0:
        return
    if plan.params[CHOLESKY_IMAGE_WORD] != 0.0:
        GPDriver(plan.route.entry.call).chol_free(handle)
        return
    _ = neural_descriptor_record_call(Int(plan.params[CHOLESKY_RECORD_WORD]), LIN_OP_FREE, [handle], List[Int](),
                                      List[Float64]())


def _chol_export(plan: MemberPlan, mut call: MemberCall, block: Int) raises -> MemberMatrix:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _chol_keep(model: PythonObject, image: CholImage, context: PythonObject, plan: MemberPlan, state: Int,
    pins: PythonObject, mut words: List[Float64]) raises -> Tuple[PythonObject, PythonObject]:
    """PACK AS A VIEW: `state` to the estimator's held owner keyed on its factor block and its five words; returns
    (owner, L_ the view Array); `words` receives [n, info, nb, logdet, jitter]. Frees `state` on a failed export."""
    var out = MemberCall(plan.route, state)
    words = List[Float64](length=CHOLESKY_SCALAR_COUNT, fill=0.0)
    var factor = MemberMatrix()
    try:
        var scalars_view = _chol_export(plan, out, MEMBER_BLOCK_SCALARS)
        var scalars = FAMILY_F64P(unsafe_from_address=scalars_view.data)
        for i in range(CHOLESKY_SCALAR_COUNT):  # small-loop(the five fitted scalars)
            words[i] = scalars[i]
        factor = _chol_export(plan, out, CHOLESKY_BLOCK_FACTOR)
    except error:
        member_free(plan, out)
        raise error^
    var owner = member_held_object_keep(model, image.module, context, pins, plan, state, words.copy())
    var l_view = member_view_native_array(owner, factor.data, factor.rows, factor.cols, "<f4", context)
    # THE OBJECT KEY (audit lane A5, wave 5; lane HK's recipe): the published L_ view's (address, identity)
    var keys = List[Int](capacity=2)
    member_held_key(keys, l_view, factor.data)
    member_held_view_identify(owner, keys, List[Int]())
    return (owner, l_view)


def _chol_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`Cholesky.fit(A)`: factor A + jitter * I."""
    var nk = linalg_keys()
    classical_connect_numpy(context)
    var fields = py_fields(model)
    for i in range(7):  # driver-loop: admit replaced fit owners before numerical work or publication
        var name = _chol_fit_key(nk, i)
        if py_contains(fields, name):
            native_release_admit(py_item(fields, name), context)
    var a = admit_family(args[1], 2, "A", context).array
    var n = Int(py=a.shape[0])
    var m = Int(py=a.shape[1])
    if n != m:
        raise Error("mojolearn Cholesky: A must be square, got shape " + family_shape_repr(a))
    var image = _chol_extension(model, args[0], context)
    var given = _chol_field(fields, nk[].k_jitter, "jitter")
    var jitter = _chol_jitter(image) if given is None else Float64(py=given)
    var pins = PythonObject(None)
    var plan = _chol_member_plan(model, image, jitter, context, pins)
    var call = member_new(plan)
    var a_addr = Int(py=classical_address(a))
    call.x = MemberMatrix(a_addr, n, n)
    var handle = 0
    try:
        if plan.params[CHOLESKY_IMAGE_WORD] != 0.0:
            # THE TWO PHASES: A copied with the GIL held on the GP table (handle 0 under CHOL_FAST_DEVIO)
            handle = _chol_load(plan, GP_CHOL_FACTOR, a_addr, 0, n, 0)
            if handle != 0:
                call.flags = call.flags | CHOLESKY_X_LOADED
                call.block = handle
        _chol_member_call(plan, MEMBER_OP_FIT, LIN_OP_CHOL_FACTOR, call)
    except error:
        _chol_free(plan, handle)
        member_free(plan, call)
        raise error^
    _chol_free(plan, handle)
    _ = a  # keep the Python object alive through the native call above
    _ = a^
    var words = List[Float64]()
    var kept = _chol_keep(model, image, context, plan, call.state, pins, words)
    py_setitem(fields, nk[].k_n_, PythonObject(n))
    py_setitem(fields, nk[].k_L_, kept[1])
    py_setitem(fields, nk[].k_info_, PythonObject(Int(words[1])))
    py_setitem(fields, nk[].k_nb_, PythonObject(Int(words[2])))
    py_setitem(fields, nk[].k__logdet, PythonObject(words[3]))
    py_setitem(fields, nk[].k_jitter_, PythonObject(words[4]))


def _chol_solve(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Cholesky.solve(B)`: A X = B from the factor, in the method's refusal
    order and wording; args (binding, B)."""
    var nk = linalg_keys()
    classical_connect_numpy(context)
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_L_):
        raise Error("ValueError: mojolearn Cholesky: call fit before solve")
    var b = admit_family(args[1], -1, "B", context).array
    var rank = Int(py=b.ndim)
    var rows: Int
    var nrhs: Int
    if rank == 1:
        rows = Int(py=b.shape[0])
        nrhs = 1
    elif rank == 2:
        rows = Int(py=b.shape[0])
        nrhs = Int(py=b.shape[1])
    else:
        raise Error("ValueError: mojolearn Cholesky: B must be 1-D or 2-D, got " + String(rank) + "-D")
    var n = Int(py=_chol_field(fields, nk[].k_n_, "n_"))
    if rows != n:
        raise Error("ValueError: mojolearn Cholesky: B has " + String(rows) + " rows, the factor is "
                    + String(n) + " x " + String(n))
    if nrhs < 1:
        raise Error("ValueError: mojolearn Cholesky: B must have at least one column")
    var l_field = _chol_field(fields, nk[].k_L_, "L_")
    var l = admit_family(l_field, 2, "L_", context).array
    if Int(py=l.size) != n * n:
        raise Error("ValueError: mojolearn Cholesky: L_ size differs from its fitted matrix dimensions")
    var x_out = family_array(Python.tuple(n) if rank == 1 else Python.tuple(n, nrhs), "<f4", context)
    var image = _chol_extension(model, args[0], context)
    # the fitted words, read once here as before: the hold's key words
    var info = Int(py=_chol_field(fields, nk[].k_info_, "info_"))
    var nb = Int(py=_chol_field(fields, nk[].k_nb_, "nb_"))
    var logdet = Float64(py=_chol_field(fields, nk[].k__logdet, "_logdet"))
    var jitter = Float64(py=_chol_field(fields, nk[].k_jitter_, "jitter_"))
    var l_addr = Int(py=classical_address(l))
    # THE OBJECT KEY: the admitted L_'s address (as before) and the identity of the L_ field it was admitted from
    var keys = List[Int](capacity=2)
    member_held_key(keys, l_field, l_addr)
    var words: List[Float64] = [Float64(n), Float64(info), Float64(nb), logdet, jitter]
    var held = member_held_object_view(model, image.module, context, keys, words)
    var plan = MemberPlan()
    var state = 0
    var keeper = PythonObject(None)
    # the held state's factor: on a hit the admitted L_ is its view (the key's address); a miss re-points it below
    var factor_addr = l_addr
    if held.published:
        plan = held.plan.copy()
        state = held.state
        keeper = held.keeper
    else:
        # the miss: L_ and the five words imported ONCE into a new state, L_ re-pointed to its view
        var pins = PythonObject(None)
        plan = _chol_member_plan(model, image, jitter, context, pins)
        var fresh = member_new(plan)
        try:
            fresh.flags = 0
            fresh.block = MEMBER_BLOCK_SCALARS
            fresh.x = MemberMatrix(Int(words.unsafe_ptr()), 1, CHOLESKY_SCALAR_COUNT, MEMBER_F64)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, fresh)
            fresh.block = CHOLESKY_BLOCK_FACTOR
            fresh.x = MemberMatrix(l_addr, n, n)
            fresh.flags = MEMBER_IMPORT_DONE
            _ = member_call(plan.member, MEMBER_OP_IMPORT, fresh)
        except error:
            member_free(plan, fresh)
            raise error^
        _ = words
        _ = l
        state = fresh.state
        var imported = List[Float64]()
        var kept = _chol_keep(model, image, context, plan, state, pins, imported)
        keeper = kept[0]
        factor_addr = Int(py=classical_address(kept[1]))
        py_setitem(fields, nk[].k_L_, kept[1])
    var call = MemberCall(plan.route, state)
    var b_addr = Int(py=classical_address(b))
    call.x = MemberMatrix(b_addr, n, nrhs)
    call.dst = MemberMatrix(Int(py=classical_address(x_out)), n, nrhs)
    # THE TWO PHASES: L (the held state's factor, `factor_addr`) and B copied with the GIL held
    var handle = _chol_load(plan, GP_CHOL_SOLVE, factor_addr, b_addr, n, nrhs)
    call.flags = call.flags | CHOLESKY_X_LOADED
    call.block = handle
    try:
        _chol_member_call(plan, MEMBER_OP_PREDICT, LIN_OP_CHOL_SOLVE, call)
    except error:
        _chol_free(plan, handle)
        raise error^
    _chol_free(plan, handle)
    _ = keeper  # the held owner keeps the state alive through the call above
    _ = x_out  # keep the Python object alive through the native call above
    _ = l^
    _ = b^
    return x_out


# ---------------------------------------------------------------------------
# parallel_classical.fit_cholesky / solve_cholesky, one native call each
# (lane/native-parallel-driver-20261024). The old cooperative worker set
# MOJOLEARN_CHOLESKY_DEVICE_COUNT for these two operations only; the plan
# carries the same families (the worker's environment plus Cholesky).
# ---------------------------------------------------------------------------

comptime _CHOL_REBUILD = "rebuild GP binding for operation-level multi-GPU Cholesky"


def _chol_par_admit(model: PythonObject, context: PythonObject) raises:
    """`parallel_classical._admit_cholesky`."""
    var nk = linalg_keys()
    if py_type(model) is not py_item(context, nk[].k_family_chol_par_class):
        raise Error("TypeError: requires mojolearn.Cholesky")
    plan_require_identical(model, "parallel Cholesky requires IDENTICAL numeric mode", MODE_FAMILY_LINALG)


def _chol_par(model: PythonObject, args: PythonObject, solve: Bool, context: PythonObject) raises -> PythonObject:
    """args (binding, A or B, devices): the binding `Cholesky._door_binding`
    resolves."""
    _chol_par_admit(model, context)
    if solve:
        var nk = linalg_keys()
        if not py_contains(py_fields(model), nk[].k_L_):
            raise Error("ValueError: Cholesky is not fitted")
    var devices = plan_devices(args[2], String("cholesky_solve") if solve else String("cholesky_fit"), True, context)
    var binding = args[0]
    var out = PythonObject(None)
    plan_enter(binding, devices, _CHOL_REBUILD, DEVICE_PLAN_WORKER | DEVICE_PLAN_CHOLESKY)
    try:
        if solve:
            out = _chol_solve(model, Python.tuple(binding, args[1]), context)
        else:
            _chol_fit(model, Python.tuple(binding, args[1]), context)
            out = model
    finally:
        plan_exit(binding)
    return out


def linalg_unknown_operation(operation: String) raises:
    """The error of a `family_chol_*` name that is not an operation (it has no
    leaf code): the owner's unchanged text. Always raises."""
    raise Error("RuntimeError: unknown linalg operation " + operation)


def linalg_operation(model: PythonObject, operation: Int, var args: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    # bw2-linalg: `operation` is the leaf code of bindings/operation_names_chol.mojo,
    # resolved once by the family door (it was up to 14 String compares here).
    var nk = linalg_keys()
    classical_connect_numpy(context)
    if operation == CHOL_OPN_FAMILY_CHOL_INITIALIZE:
        return _chol_initialize(model, args, context)
    var fields = py_fields(model)
    _chol_admit_state_once(model, fields, context)
    if operation == CHOL_OPN_FAMILY_CHOL_LOGDET:
        if not py_contains(fields, nk[].k_info_):
            raise Error("AttributeError: mojolearn Cholesky: logdet_ is set by fit")
        var info = Int(py=py_item(fields, nk[].k_info_))
        if info != 0:
            raise Error("ValueError: mojolearn Cholesky: the factorization failed (info=" + String(info)
                        + "), so there is no determinant to report (DEVIATION 1634)")
        return _chol_field(fields, nk[].k__logdet, "_logdet")
    if operation >= CHOL_OPN_FAMILY_CHOL_BINDING and operation <= CHOL_OPN_FAMILY_CHOL_PROFILE_JITTER:
        var image = _chol_image(model, context)
        var routed = _chol_extension(model, image.module, context)
        var binding = routed.module
        if operation == CHOL_OPN_FAMILY_CHOL_BINDING:
            return binding
        if operation == CHOL_OPN_FAMILY_CHOL_DOOR:
            return Python.tuple(binding, PythonObject("gp_numeric_mode" if image.gp else "linalg_numeric_mode"))
        if operation == CHOL_OPN_FAMILY_CHOL_VENDOR:
            # Lane AIDR (wave 6): from the image's identity record when the module published one answering the
            # stem (it does exactly when the image exports `<stem>_vendor`); else the optional export by name.
            var vendor_text = String()
            var vendor_mode = 0
            if image_identity_words_of(binding, String("gp") if image.gp else String("linalg_host"), vendor_text, vendor_mode):
                return PythonObject(vendor_text)
            var name = "gp_vendor" if image.gp else "linalg_host_vendor"
            var getter = neural_descriptor_entry(binding, name, False)
            return PythonObject(None) if getter is None else family_call(getter)
        return PythonObject(_chol_jitter(routed))
    if len(args) > 0 and args[0] is None:
        # The public form names no binding: the estimator's image takes the
        # first slot. Fixed public argument counts (fit and solve two, the
        # parallel pair three): the tuple is built directly.
        var module = _chol_image(model, context).module
        if len(args) == 2:
            args = Python.tuple(module, args[1])
        elif len(args) == 3:
            args = Python.tuple(module, args[1], args[2])
        elif len(args) == 1:
            args = Python.tuple(module)
        else:
            raise Error("TypeError: mojolearn Cholesky: an operation takes at most three arguments")
    if operation == CHOL_OPN_FAMILY_CHOL_FIT:
        var depth = estimator_fit_begin(fields)
        try:
            _chol_fit(model, args, context)
        finally:
            estimator_fit_end(model, depth)
        py_setitem(fields, nk[].k__mojolearn_fitted, PythonObject(True))
        return model
    if operation == CHOL_OPN_FAMILY_CHOL_SOLVE:
        return _chol_solve(model, args, context)
    if operation == CHOL_OPN_FAMILY_CHOL_PAR_FIT:
        return _chol_par(model, args, False, context)
    if operation == CHOL_OPN_FAMILY_CHOL_PAR_SOLVE:
        return _chol_par(model, args, True, context)
    # Unreachable from the family door (every leaf is handled above).
    raise Error("RuntimeError: unknown linalg operation " + String(operation))
