# SPDX-License-Identifier: Apache-2.0
# UNPACK pieces shared by the kernel SVM doors (SVC and SVR;
# bindings/svc_kernel_native_door.mojo sequences them): the admission of a
# fit X and of a query X with their owners (a host buffer, or a
# model-selection fold that stays on the device), the refusals of the status
# words a device entry returns, and the int32 packing of a support index
# sequence.
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family_meta, admit_family_fold_meta
from bindings.py_balanced import py_call, py_item
from providers.python.borrowed_buffer_pyapi_unpack import admit_native_buffer_exporter
from bindings.classical_arrays_door import classical_address, classical_is_array, classical_wrap_array
from bindings.family_common_pack import family_call
from bindings.svc_common_unpack import svc_builtins, svc_field, svc_has, svc_int
from bindings.device_rows_door import door_is_device_rows, door_rows_refuse
from bindings.device_rows_door_run import DoorRowsStore
from bindings.admitted_input_unpack import admit_x_unrecorded, admitted_finite_refuse, admit_rows_host_unchecked
from core.host_finite_scan import host_all_finite_f32_strided
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin
from bindings.svm_keys_unpack import svm_keys
from bindings.svm_fp_kernel_door import svm_fp_cross_width

# `svc_pair_epilogue` modes (svm/impl/svc_rows.mojo), `_svm_impl._EPI_*` and `_GLUE_*`.
comptime _EPI_OVO = 0
comptime _EPI_OVR = 1
comptime _EPI_VOTES = 2
comptime _EPI_PROBA = 3
comptime _EPI_LOG_PROBA = 4
comptime _EPI_BINARY = 5


def _addr(value: PythonObject) raises -> Int:
    return Int(py=classical_address(value))


# The prepared-owner slots of the kernel SVMs' device-resident fitted state
# (lane ne1-a-gp-svm).
comptime _SVC_RESIDENT_SLOT = "svc_resident_fitted_v1"
comptime _SVR_RESIDENT_SLOT = "svr_resident_fitted_v1"


# ---------------------------------------------------------------- support indices


def _i32_array(values: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_svm_impl._i32`: an int32 Array as is, a sequence of ints packed."""
    if classical_is_array(values, context) and String(values.dtype) == "<i4":
        return values
    var b = svc_builtins()
    var store = PythonObject(None)
    var nk = svm_keys()
    try:
        store = py_call(py_item(context, nk[].k_array_type), PythonObject("i"), values)
    except:
        store = family_call(py_item(context, nk[].k_array_type), PythonObject("i"), family_call(b.map, b.int, values))
    return classical_wrap_array(store, Python.tuple(PythonObject(len(store))), "<i4", "C", context)


def _native_exporter(value: PythonObject) -> Bool:
    """True for an exact native buffer exporter (ndarray, array.array,
    bytes, ...): identity reads only, never a buffer hook."""
    try:
        admit_native_buffer_exporter(value)
        return True
    except:
        return False


def _svm_fit_refuse(finite_word: Int, range_word: Int, fold: DoorRowsStore, est: String) raises:
    """The refusal of a fit X the device entry flagged (lane a8a), in
    admit_x's wording: a fold through `door_rows_refuse` (an index out of
    range or a NaN / infinity), host words through `admitted_finite_refuse`."""
    if fold.active():
        door_rows_refuse(finite_word, range_word, est, fold.base_rows)
    else:
        admitted_finite_refuse(finite_word, est)


def _svm_fit_admit(source: PythonObject, est: String, entry: Bool, context: PythonObject,
                   mut fold: DoorRowsStore, mut pin: ArrayPin) raises -> ArrayMetadata:
    """The fit X of a kernel SVM (lane a8a). With the device-X entry
    (`entry`) a model-selection fold stays on the device (admit_x
    `device_x`: `fold` receives its store ids, the record has no host
    words) and a host X is admitted untested (the entry tests the words it
    copies). Otherwise the float32 C-order host words, untested here (the
    door tests them with `_svm_x_scan` once the route is known)."""
    fold = DoorRowsStore.none()
    if entry and door_is_device_rows(source, context):
        var fx = admit_x_unrecorded(source, est, context, device_x=True, finite=False)
        if fx.store.active():
            fold = fx.store
            return admit_family_fold_meta(fx.rows, fx.cols)
        return admit_family_meta(fx.array, 2, "X", context, pin, True)
    return admit_family_meta(source, 2, "X", context, pin, True)


def _svm_fit_host_rows(source: PythonObject, context: PythonObject, mut pin: ArrayPin) raises -> ArrayMetadata:
    """A fold's host rows for a fit route that reads host words (one-vs-one,
    Platt, kernel='precomputed'), gathered in parallel out of model
    selection's host base; untested (the door tests them)."""
    return admit_family_meta(admit_rows_host_unchecked(source, context), 2, "X", context, pin, True)


def _svm_x_scan(x_meta: ArrayMetadata, est: String) raises:
    """The finite test of a fit X whose entry returns no status word (the
    host column, the descriptor route, the one-vs-one, Platt and
    precomputed routes): one parallel host pass over the admitted float32
    words, admit_x's wording (lane a8a)."""
    var src = x_meta.source
    if src.rows > 0 and src.cols > 0 and not host_all_finite_f32_strided(src.addr, src.s0, src.s1, src.rows, src.cols):
        admitted_finite_refuse(1, est)



struct _SvmQuery(Movable):
    """The admitted query X of a kernel SVM's decision (lane a7a): host
    float32 C-order words (`keep` owns them, `address` the first word), or a
    cross-validation fold the resident entry gathers on the device
    (`store.active()`, `address` 0). No host pass tests X: the entry tests
    the words it uploads or gathers and returns the status words."""
    var keep: PythonObject
    var owner: PythonObject
    var address: Int
    var rows: Int
    var cols: Int
    var store: DoorRowsStore

    def __init__(out self, keep: PythonObject, owner: PythonObject, address: Int, rows: Int, cols: Int,
                 store: DoorRowsStore):
        self.keep = keep
        self.owner = owner
        self.address = address
        self.rows = rows
        self.cols = cols
        self.store = store


def _svm_query(source: PythonObject, est: String, context: PythonObject, entry_tests: Bool) raises -> _SvmQuery:
    """The query X. `entry_tests` (the resident entry runs a computed
    kernel on support rows, and returns the finite word of the words it
    uploads or gathers): a model-selection fold stays on the device
    (admit_x `device_x`: no host gather, no download), and a host X takes
    no host finite pass (a borrowed float32 C-order X is read in place).
    Otherwise (the host column, the host-list route of an empty machine or
    kernel='precomputed', the descriptor route) the admission tests X, one
    parallel pass or the cast's own verdict, so every route refuses in the
    one wording 'Input X contains NaN or infinity (<est>).'"""
    if entry_tests and door_is_device_rows(source, context):
        var x = admit_x_unrecorded(source, est, context, device_x=True, finite=False)
        return _SvmQuery(x.array, x.source, x.address, x.rows, x.cols, x.store)
    var q_pin = ArrayPin()
    var q = admit_family_meta(source, 2, "X", context, q_pin, True, finite=not entry_tests,
                              refusal="Input X contains NaN or infinity (" + est + ").")
    # _SvmQuery is the door's record: it takes over the pin's two owners.
    return _SvmQuery(q_pin.keep, q_pin.owner, q.source.addr, q.shape[0], q.shape[1], DoorRowsStore.none())


def _svm_query_refuse(finite: Int, range_word: Int, q: _SvmQuery, est: String) raises:
    if q.store.active():
        door_rows_refuse(finite, range_word, est, q.store.base_rows)
    else:
        admitted_finite_refuse(finite, est)


def svm_device_ok(resident: Bool, kernel: Int, n_supports: List[Int]) -> Bool:
    """The resident entry runs (and tests the query of) every machine: a
    computed kernel (precomputed reads the cross-kernel's columns on the
    host) and support rows in every machine (an empty machine takes the
    host-list route). Then a fold may stay on the device."""
    if not resident or kernel == 4 or len(n_supports) == 0:
        return False
    for n in n_supports:  # small-loop(one word per fitted machine)
        if n <= 0:
            return False
    return True


def _query(fields: PythonObject, source: PythonObject, context: PythonObject, entry_tests: Bool) raises -> _SvmQuery:
    """`SVC._query`."""
    var nk = svm_keys()
    if not svc_has(fields, nk[].k_dual_coef_):
        raise Error("mojolearn SVC: call fit() first")
    var q = _svm_query(source, "SVC", context, entry_tests)
    var d = svc_int(svc_field(fields, nk[].k_n_features_in_, "n_features_in_"))
    # lane chem-graph-3: a fingerprint fit's cross-kernel is n_train wide; read only in the refusal branch
    if q.cols != d and not svm_fp_cross_width(fields, q.cols):
        raise Error("mojolearn SVC: X has " + String(q.cols) + " features, fit saw " + String(d))
    return q^
