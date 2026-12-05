# SPDX-License-Identifier: Apache-2.0
# The UNPACK and PACK half of the native decomposition owners' kit (lane
# entangled-decompkit, 2026-11-12): the admission helpers (decomp_input,
# decomp_shape, decomp_seed, decomp_entries, ...), the door's typed-kit
# construction (decomp_kit_unpack: the image's dispatch and optional entries
# read once), the borrowed inputs a door adds (DecompDoor, decomp_door_*),
# PACK's fresh public Arrays (decomp_kit_publish / decomp_kit_out_shape; the
# copy itself is the kit's `DKit.copy_out`) and the read-only rule.
# The RUN half, python/mojolearn/_expansion_decomp.py's `_Kit` / `_M` with no
# Python, is bindings/decomp_kit_run.mojo (DKit).
from core.mode_answer import MODE_FAMILY_DECOMP_KIT, answer_mode_word
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from providers.python.device_route_boundary_door import device_cpu_connect_late
from bindings.decomp_device_route_door import (
    decomp_route_table_hit, decomp_route_keep_table, decomp_route_resolve_device, decomp_route_on_cpu_image,
    decomp_device_admit, decomp_route_clear, decomp_route_mode,
)
from core.device_route import device_vendor_word, device_mode_word
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_prepared_owner_unpack import prepared_drop
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable_any, fitted_freeze_any
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from bindings.py_balanced import py_call, py_get, py_type, py_contains, py_setattr, py_fields
from bindings.classical_arrays_door import classical_typed, classical_address, classical_kind
from bindings.classical_arrays_door import classical_wrap_layout
from bindings.native_array_storage_door import native_array_unfilled
from core.native_array_layout import NativeArrayLayout
from providers.python.array_layout_boundary_unpack import native_shape_unpack
from bindings.admitted_input_unpack import admit_x
from std.python._cpython import GILReleased
from core.linear_entry_table import LinearEntryKey
from core.entry_table import EntryRef, entry_ref_unresolved
from core.decomp_entry_table import decomp_ref
from x_decomp.descriptor_schema import XD_DEV_ALLOC, XD_DEV_FREE, XD_DEV_UPLOAD
from bindings.classical_validate_unpack import classical_view
from bindings.host_sparse_native_door import host_sparse_format, host_sparse_dense
from bindings.decomp_kit_run import (
    DKit, DK_HAS_DEV_SVD, DK_HAS_DEV_LU, DK_HAS_DEV_CODE_ROWS, DK_HAS_DEV_EIGH_TO, DK_HAS_S_FLAGS,
    DK_HAS_QFIX_FLAGS, DK_HAS_IDN_FLAGS,
)

comptime DecompF32 = MutPointer[Float32, MutUntrackedOrigin]

# TOMBSTONE: DecompKit's elementwise and move code copies (XD_ADD .. XD_SELECT, XD_TAKE_ROWS ..
# XD_I32_MAX) moved with the kit to bindings/decomp_kit_run.mojo (DK_*) by lane entangled-decompkit, 2026-11-12.
comptime XD_SPARSE_ALGOS = "('lasso_lars', 'lasso_cd', 'lars', 'omp', 'threshold')"
comptime XD_RESHAPE_HINT = ". Reshape your data either using array.reshape(-1, 1) if your data has a single feature or array.reshape(1, -1) if it contains a single sample."


def _repr(value: PythonObject) raises -> String:
    return String(py_call(native_loaded_module("builtins").repr, value))


def decomp_int(value: PythonObject) raises -> Int:
    """`int(value)`."""
    return Int(py=py_call(builtin_types()[].t_int, value))


def decomp_float(value: PythonObject) raises -> Float64:
    """`float(value)`."""
    return Float64(py=py_call(builtin_types()[].t_float, value))


def decomp_seed(random_state: PythonObject) raises -> PythonObject:
    """`_expansion_decomp._seed_of`: None is 0; anything but an int refused."""
    var b = native_loaded_module("builtins")
    if random_state is None:
        return PythonObject(0)
    if Bool(py=py_call(b.isinstance, random_state, b.bool)) or not Bool(py=py_call(b.isinstance, random_state, b.int)):
        raise Error("TypeError: random_state must be None or an int (the counter-based RNG takes an integer seed)")
    return random_state


def decomp_seed_word(seed: PythonObject) raises -> Int:
    """`int(seed) & 0xFFFFFFFF`, with Python's integer semantics."""
    var masked = py_call(native_loaded_module("operator").and_, py_call(builtin_types()[].t_int, seed),
                         PythonObject(4294967295))
    return Int(py=masked)


def decomp_is_a(model: PythonObject, cls: PythonObject) raises -> Bool:
    """The model's class MRO holds cls."""
    # CPython's own subtype test walks the same tp_mro by identity in one
    # native call (no builtins module check, MRO tuple fetch or per-entry
    # Python indexing per call). An MRO holds classes only, so anything
    # that is not a class is never found, as before.
    var meta = py_type(py_type(PythonObject(0)))  # the builtin `type`
    # Resolved once per process in the shared table (pass 2), not by name per call.
    var t = cpython_table()
    if t[].PyType_IsSubtype(py_type(cls)._obj_ptr, meta._obj_ptr) == 0:
        return False
    return t[].PyType_IsSubtype(py_type(model)._obj_ptr, cls._obj_ptr) != 0


def decomp_class_attr(model: PythonObject, name: String) raises -> PythonObject:
    """A class attribute (a fixed estimator constant such as `_deflation`),
    read from the class dictionaries along the MRO, None when absent."""
    var b = builtin_types()
    var mro = py_call(b[].t_type.__dict__["__mro__"].__get__, py_type(model))
    for k in range(len(mro)):  # driver-loop: over the model class's MRO
        var fields = py_call(b[].t_type.__dict__["__dict__"].__get__, mro[k])
        if py_contains(fields, PythonObject(name)):
            return fields[name]
    return PythonObject(None)


def decomp_mode(value: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_expansion_decomp._mode`: the estimator's numeric_mode, None the
    process default (the value the estimator records as numeric_mode_)."""
    if value is None:
        return context["backend_fields"]["_DEFAULT_MODE"]
    return value


def decomp_entries(mode_value: PythonObject, context: PythonObject) raises -> PythonObject:
    """The connected x_decomp entries of a numeric mode, refused as
    `_backend.binding` refuses the mode (or as it refused at connection)."""
    var b = builtin_types()
    var mode = decomp_mode(mode_value, context)
    if py_type(mode) is not b[].t_str:
        raise Error("numeric_mode must be fast, identical or None")
    # An exact canonical spelling needs no strip()/lower() calls (both would
    # return it unchanged); any other spelling is normalized as before.
    var name = String(py=mode)
    if name != "identical" and name != "fast":
        name = String(py=py_call(py_call(mode.strip).lower))
    if name != "identical" and name != "fast":
        raise Error("numeric_mode must be fast, identical or None")
    answer_mode_word(name, MODE_FAMILY_DECOMP_KIT)
    var entries = context["decomp_bindings"][name]
    if py_type(entries) is b[].t_str:
        raise Error(String(py=entries))
    return entries


def decomp_entries_routed(model: PythonObject, fields: PythonObject, mode_value: PythonObject,
                          context: PythonObject) raises -> PythonObject:
    """The connected x_decomp entries of an ESTIMATOR: of the device image, or
    of the CPU image for `device="cpu"` beside a device set (identical
    only), resolved once per estimator into its device route
    (providers/python/device_route_boundary_door.mojo; glue in
    bindings/decomp_device_route_door.mojo). `fields` is the estimator's
    instance dictionary, `mode_value` the mode it selects by (its
    `numeric_mode_` or `numeric_mode`; None is the process default).

    A hit is one record read and three pointer compares: no mode String, no
    strip/lower, no table read, and the device is not read. A miss (the
    estimator's first operation after construction, `set_params` or a changed
    mode) runs the admission of `decomp_entries` below, reads the device once
    and stores the table. Same refusals, same words.

    `decomp_entries(mode, context)` stays for the callers with no estimator
    (the dense linear algebra functions): they run this installation's set."""
    var mode = decomp_mode(mode_value, context)
    var held = decomp_route_table_hit(model, mode, context)
    if held is not None:
        return held
    if py_type(mode) is not py_type(PythonObject("")):
        raise Error("numeric_mode must be fast, identical or None")
    var name = String(py=mode)
    if name != "identical" and name != "fast":
        name = String(py=py_call(py_call(mode.strip).lower))
    if name != "identical" and name != "fast":
        raise Error("numeric_mode must be fast, identical or None")
    answer_mode_word(name, MODE_FAMILY_DECOMP_KIT)
    var tier = 1 if name == "identical" else 0
    var device = decomp_route_resolve_device(fields, tier, context)
    var entries = PythonObject(None)
    if decomp_route_on_cpu_image(device, context):
        # The CPU image beside the device set
        # (python/mojolearn/_native_decomp_kit_bridge.py `_connect_cpu_image`).
        # Connected at the first device="cpu" admission (lane fx-leftovers
        # item 4: no longer at import); an estimator restored without
        # construction connects it here, once, at its first route.
        var cpu = py_get(context, "decomp_cpu_bindings")
        if cpu is None and device_cpu_connect_late(context):
            cpu = py_get(context, "decomp_cpu_bindings")
        if cpu is None:
            raise Error("ImportError: device='cpu' is not connected in this installation")
        entries = cpu[name]
    else:
        entries = context["decomp_bindings"][name]
    if py_type(entries) is py_type(PythonObject("")):
        raise Error(String(py=entries))
    decomp_route_keep_table(model, device, tier, mode, context, entries)
    return entries


def decomp_entries_vendor(entries: PythonObject) raises -> String:
    """`vendor_used` of a kit estimator: the vendor word of the image its
    entries table names (its published table key), `cpu` for the CPU image."""
    var key = py_get(entries, "x_decomp_native_key")
    if key is None:
        raise Error("ImportError: mojolearn: the x_decomp binding publishes no native entry table")
    return device_vendor_word(Int(py=key[1]))


def decomp_kit_device_operation(model: PythonObject, set_device: Bool, args: PythonObject,
                                context: PythonObject) raises -> PythonObject:
    """The two device operations every kit door serves the same way.
    `device_set` (the constructor and `set_params` of a class with a Python
    constructor): the device is checked where it is given, in the shared
    words, before the estimator changes, and its route is dropped.
    `vendor_used`: the vendor of the image the estimator's route names."""
    if set_device:
        decomp_device_admit(args[0], context)
        decomp_route_clear(model)
        return PythonObject(None)
    var fields = py_fields(model)
    return PythonObject(decomp_entries_vendor(
        decomp_entries_routed(model, fields, decomp_route_mode(fields, context), context)))


def decomp_entries_numeric_mode(entries: PythonObject) raises -> String:
    """`numeric_mode_used` of a kit estimator (lane mode-readback-2): the tier
    word (`identical` or `fast`) of the image its entries table names (the
    compiled tier in its published table key, the image's own
    `x_decomp_numeric_mode`)."""
    var key = py_get(entries, "x_decomp_native_key")
    if key is None:
        raise Error("ImportError: mojolearn: the x_decomp binding publishes no native entry table")
    return device_mode_word(Int(py=key[0]))


def decomp_kit_numeric_mode_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`numeric_mode_used()` of a kit estimator (lane mode-readback-2): the
    tier of the image the estimator's route names, selected exactly as
    `vendor_used` selects it (`decomp_kit_device_operation`). A metadata
    operation, in no loop."""
    var fields = py_fields(model)
    return PythonObject(decomp_entries_numeric_mode(
        decomp_entries_routed(model, fields, decomp_route_mode(fields, context), context)))


def decomp_input(source: PythonObject, name: String, context: PythonObject,
                 defer_finite: Bool = False) raises -> PythonObject:
    """`_M.from_input`: a SciPy sparse X densified (exact), then a nonempty
    2-D input cast once to C-order float32 (the input itself when it is one),
    non-finite values refused, in `_buffer.as_f32_c`'s and `_M`'s words.
    `defer_finite` (randomized_svd under RSVD_FAST_DEVSCAN, restored
    2026-11-09): a borrowed input is not scanned here; the caller's native
    call tests its device copy."""
    var value = source
    var format = host_sparse_format(source)
    if format.byte_length() > 0:
        value = host_sparse_dense(source, format, context)
    var view = classical_view(value, context, name)
    var nd = Int(py=view.ndim)
    # The shape's repr names a refusal only; it is built on that path alone
    # (it was formatted through builtins.repr on every call).
    if nd != 2:
        raise Error("mojolearn: " + name + " must be 2-D, got " + String(nd) + "-D shape " + _repr(view.shape)
                    + (String(XD_RESHAPE_HINT) if nd < 2 else String("")))
    var rows = Int(py=view.shape[0])
    var cols = Int(py=view.shape[1])
    if rows * cols == 0:
        var shape = _repr(view.shape)
        var what = String("feature(s)") if rows > 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what
                    + " (shape=" + shape + ") while a minimum of 1 is required.")
    var kind = classical_kind(view, context)
    if kind != "b" and kind != "i" and kind != "u" and kind != "f":
        raise Error("TypeError: mojolearn: " + name + " has a non-numeric dtype")
    try:
        return admit_x(view, 2, name, context, admitted=True, defer_finite=defer_finite)
    except error:
        if String(error) == "Input " + name + " contains NaN or infinity":
            raise Error(name + ": input must be finite; NaN/inf are unsupported")
        raise Error(String(error))


def decomp_shape(source: PythonObject, name: String, context: PythonObject) raises -> Tuple[Int, Int]:
    """The (rows, cols) `_buffer.as_f32_c(source, ndim=2)` accepts, with its
    refusals, and no conversion (SparseCoder.fit reads only the width)."""
    var view = classical_view(source, context, name)
    var nd = Int(py=view.ndim)
    # The shape's repr names a refusal only; it is built on that path alone
    # (it was formatted through builtins.repr on every call).
    if nd != 2:
        raise Error("mojolearn: " + name + " must be 2-D, got " + String(nd) + "-D shape " + _repr(view.shape)
                    + (String(XD_RESHAPE_HINT) if nd < 2 else String("")))
    var rows = Int(py=view.shape[0])
    var cols = Int(py=view.shape[1])
    if rows * cols == 0:
        var shape = _repr(view.shape)
        var what = String("feature(s)") if rows > 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what
                    + " (shape=" + shape + ") while a minimum of 1 is required.")
    return (rows, cols)


def decomp_freeze_array(array: PythonObject) raises:
    """Make an owned mojolearn Array read-only at the buffer level: its
    `_readonly` flag and a read-only memoryview (`memoryview.toreadonly()`),
    so NumPy views made from it from now on are writeable=False and cannot
    be turned writable again. Native kernels still write by address."""
    var view = array._mv
    if not Bool(py=view.readonly):
        py_setattr(array, "_mv", py_call(view.toreadonly))
    if not Bool(py=array._readonly):
        py_setattr(array, "_readonly", PythonObject(True))


# The prepared-registry slot of the old door-side resident record (dropped at
# a fit by `decomp_resident_drop`; no live code writes it since wave 6, see
# the TOMBSTONE-NOTE below).
comptime _DK_RESIDENT_SLOT = "decomp_resident_operands_v1"


# TOMBSTONE: DecompMatrix and the Python-holding DecompKit (its entries dict, output context,
# one Python Array per matrix, input owners and query model) deleted 2026-11-12 by lane
# entangled-decompkit; the typed DKit (bindings/decomp_kit_run.mojo) is the kit, the door
# half (DecompDoor, decomp_kit_unpack, decomp_door_*, decomp_kit_publish) is below. Code
# recoverable at 2999c0855c (git show 2999c0855c:bindings/decomp_kit_native.mojo).


# ---------------------------------------------------------------------------
# Device-resident fitted operands of the decomposition owners (lane
# perf2-pca-decomp; shared with IncrementalPCA, AlternatingLeastSquares and
# the random projections by lane ne1-a-decomp-resident). The device copies a
# query keeps now live in the member states (core/xdecomp_member.mojo
# `_kit_operand` / `_kit_keep_gram`, x_decomp/pls_member.mojo), each with its
# own lifetime; what stays here is the read-only rule the member doors apply
# before a state is built over a fitted array (`decomp_resident_freeze`), the
# GPU-binding test (`decomp_resident_binding`) and the drop of a model's old
# prepared-registry record at a fit (`decomp_resident_drop`).
# ---------------------------------------------------------------------------
# TOMBSTONE-NOTE (lane typed-core-L1, wave 6 FW-MISC): the door-side resident record (`decomp_resident_generation`,
# `decomp_resident_frozen`, `decomp_resident_find`, `decomp_resident_hold`, `decomp_door_resident_hit`,
# `decomp_door_resident_input`, `decomp_door_resident_derived`, `decomp_door_resident_keep`: a device alloc, upload
# and free plus a Python dict of capsules per model) had no caller left: every query that kept a fitted operand on the
# device moved onto a member, which keeps it in its state (core/xdecomp_member.mojo:1557 `_kit_operand`, :1575
# `_kit_keep_gram`, :3389). Only import lines named them (bindings/dict_learning_native_pack.mojo,
# dict_learning_native_unpack.mojo). Recoverable at the parent of this commit.


def decomp_resident_freeze(source: PythonObject) raises -> Bool:
    """The read-only rule: an exact mojolearn Array owning its words
    (`_base` None; a view's base could still be written) is made read-only
    (fitted_freeze_any's flag plus decomp_freeze_array's read-only
    memoryview) and True is returned; any other storage is left alone and
    keeps the per-call upload (False)."""
    if not fitted_is_freezable_any(source):
        return False
    if source._base is not None:
        return False
    _ = fitted_freeze_any(source)
    decomp_freeze_array(source)
    return True


def decomp_resident_drop(owner: PythonObject) raises:
    """Drop the model's old door-side resident record (a fit is about to
    publish new fitted arrays). No live code writes that record since wave 6
    (the member states keep their device copies), so this finds none; its
    three callers (providers/python/member_xdecomp_boundary_door.mojo) are
    the family's to remove."""
    var mods = NativeModules()
    prepared_drop(mods, _DK_RESIDENT_SLOT, owner)


def _decomp_key(entries: PythonObject) raises -> EntryRef:
    """The dispatch of a connected x_decomp entries dict, keyed by the
    bridge's `x_decomp_native_key` read at the boundary and resolved once per
    operation (lane entry-table-zero-alloc)."""
    var key = py_get(entries, "x_decomp_native_key")
    if key is None:
        raise Error("ImportError: mojolearn: the x_decomp binding publishes no native entry table")
    return decomp_ref(LinearEntryKey(Int(py=key[0]), Int(py=key[1])))


def decomp_entries_ref(entries: PythonObject) raises -> EntryRef:
    """The operations entry of the image a connected entries dict names (the
    estimator's, from `decomp_entries_routed`), resolved once per operation at
    UNPACK for a door that calls typed table operations outside a kit
    (core/decomp_factor_api.mojo)."""
    return _decomp_key(entries)


# TOMBSTONE-NOTE (lane typed-core-L5, wave 5, the dead-door sweep): `_decomp_dev` (the pool calls of
# `decomp_resident_adopt` outside a kit) went with its last caller; recoverable at the parent of the sweep commit.


def decomp_resident_binding(entries: PythonObject) raises -> Bool:
    """A GPU x_decomp binding's entries dict: the pool entries a resident
    operand is held through (`DecompKit.resident` reads the same marker)."""
    return (py_get(entries, "x_decomp_dev_ew") is not None and py_get(entries, "x_decomp_dev_alloc") is not None
            and py_get(entries, "x_decomp_dev_upload") is not None and py_get(entries, "x_decomp_dev_free") is not None)


# TOMBSTONE-NOTE (lane typed-core-L5, wave 5, the dead-door sweep): `decomp_resident_adopt` had no caller left (the
# fitting doors that kept a fit's device buffer now run on the member, which keeps it in its state); recoverable at the
# parent of the sweep commit.


# ---------------------------------------------------------------------------
# The typed kit's door half (lane entangled-decompkit, 2026-11-12). A public
# operation of a decomposition owner is UNPACK (read the Python arrays,
# options and the image into a `DKit` and plain words), RUN
# (bindings/<estimator>_run.mojo over the `DKit`, the GIL released, no
# Python) and PACK (fresh public Arrays through the kit's typed copy,
# `DKit.copy_out`). `DecompDoor` is what UNPACK and PACK hold that the RUN
# must not: the connected entries dict, the output context, and every
# Python owner a borrowed matrix reads, kept alive until the door is
# dropped (after RUN and `kit.close()`).
# ---------------------------------------------------------------------------


struct DecompDoor(Movable):
    var entries: PythonObject
    var output: PythonObject    # the NumPy-free output context: every buffer is an Array
    # (`owner`, the query model the door-side resident record was keyed on, went with that record: wave 6 FW-MISC.)
    var keeps: List[PythonObject]

    def __init__(out self, entries: PythonObject, output: PythonObject):
        self.entries = entries
        self.output = output
        self.keeps = List[PythonObject]()

    def keep(mut self, value: PythonObject):
        self.keeps.append(value)

    def keep_alive(self):
        """A named use after RUN and `kit.close()`: Mojo frees a local at its
        last use, and the kit reads the kept owners' words by address."""
        pass


def decomp_kit_unpack(entries: PythonObject) raises -> DKit:
    """UNPACK: the typed kit over a connected x_decomp entries dict: its image
    dispatch (`x_decomp_native_key`, resolved once), whether it is resident
    (`x_decomp_dev_ew`) and which optional entries it exports."""
    var key = py_get(entries, "x_decomp_native_key")
    var entry = entry_ref_unresolved()
    var keyed = key is not None
    if keyed:
        entry = decomp_ref(LinearEntryKey(Int(py=key[0]), Int(py=key[1])))
    var present = 0
    if py_get(entries, "x_decomp_dev_svd") is not None:
        present |= DK_HAS_DEV_SVD
    if py_get(entries, "x_decomp_dev_lu") is not None:
        present |= DK_HAS_DEV_LU
    if py_get(entries, "x_decomp_dev_code_rows") is not None:
        present |= DK_HAS_DEV_CODE_ROWS
    if py_get(entries, "x_decomp_dev_eigh_to") is not None:
        present |= DK_HAS_DEV_EIGH_TO
    if py_get(entries, "x_decomp_s_flags") is not None:
        present |= DK_HAS_S_FLAGS
    if py_get(entries, "x_decomp_qfix_flags") is not None:
        present |= DK_HAS_QFIX_FLAGS
    if py_get(entries, "x_decomp_idn_flags") is not None:
        present |= DK_HAS_IDN_FLAGS
    return DKit(entry, keyed, py_get(entries, "x_decomp_dev_ew") is not None, present)


def decomp_door_borrow(mut door: DecompDoor, mut kit: DKit, array: PythonObject, rows: Int, cols: Int) raises -> Int:
    """UNPACK `kit.input`: a C-order float32 Array the door converted
    (decomp_input), read in place; the door keeps it alive."""
    door.keep(array)
    return kit.borrow(Int(py=classical_address(array)), rows, cols)


def decomp_door_input(mut door: DecompDoor, mut kit: DKit, source: PythonObject, name: String,
                      context: PythonObject) raises -> Int:
    """UNPACK `_M.from_input` into the kit: decomp_input, then borrowed."""
    var array = decomp_input(source, name, context)
    return decomp_door_borrow(door, kit, array, Int(py=array.shape[0]), Int(py=array.shape[1]))


def decomp_door_snapshot(mut door: DecompDoor, mut kit: DKit, snapshot: ArrayMetadata, pin: ArrayPin, rows: Int,
                         cols: Int) raises -> Int:
    """UNPACK `input_snapshot`: the provider's admitted address (the typed
    view), the pin's storage owners kept by the door for the call."""
    door.keep(pin.owner)
    door.keep(pin.keep)
    return kit.borrow(snapshot.source.addr, rows, cols)


def decomp_door_tested(mut door: DecompDoor, mut kit: DKit, snapshot: ArrayMetadata, pin: ArrayPin, rows: Int,
                       cols: Int, est: String) raises -> Int:
    """UNPACK `input_tested`: `decomp_door_snapshot` of an X admitted with
    `defer_finite`, tested on its upload (the GIL released, as before)."""
    door.keep(pin.owner)
    door.keep(pin.keep)
    var index = -1
    var py = Python()
    with GILReleased(py):
        index = kit.borrow_tested(snapshot.source.addr, rows, cols, est)
    return index


def decomp_kit_out_shape(mut door: DecompDoor, mut kit: DKit, a: Int, shape: PythonObject) raises -> PythonObject:
    """PACK `_M.out(shape)`: a fresh float32 Array of matrix a's words (a
    device matrix comes down once, the GIL released)."""
    var n = kit.size(a)
    # fb12-rows (2026-11-17): both branches below write all n words (one
    # download, or one memcpy) before the result is returned, so it takes
    # the unfilled store; classical_typed zero-filled the n words first (an
    # extra write pass over every public decomp output, per call). Same
    # object type and slots; no bit moves.
    var result = classical_wrap_layout(native_array_unfilled(String("f"), n),
                                       NativeArrayLayout(native_shape_unpack(shape), 4), "<f4", door.output)
    if n:
        var dst = Int(py=classical_address(result))
        # The words go into the fresh store through the kit's own Python-free
        # copy (bindings/decomp_kit_run.mojo `DKit.copy_out`: a device-only
        # matrix comes down once straight into it, else one memcpy), with the
        # GIL released around the whole copy (wave 6 FW-MISC: it was held
        # for the host memcpy; nothing there touches Python).
        var py = Python()
        with GILReleased(py):
            kit.copy_out(a, dst)
        _ = result  # keep the Python object alive through the copy above
    return result


def decomp_kit_publish(mut door: DecompDoor, mut kit: DKit, a: Int) raises -> PythonObject:
    """PACK `_M.out()`: a fresh (rows, cols) float32 Array of matrix a."""
    return decomp_kit_out_shape(door, kit, a, Python.tuple(kit.nrows(a), kit.ncols(a)))
