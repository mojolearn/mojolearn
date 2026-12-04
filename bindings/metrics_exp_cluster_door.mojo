# SPDX-License-Identifier: Apache-2.0
# The clustering metrics of python/mojolearn/_expansion_metrics.py, one
# native call each: contingency_matrix, pair_confusion_matrix,
# normalized_mutual_info_score, adjusted_mutual_info_score,
# calinski_harabasz_score and davies_bouldin_score.
#
# This owner is the Python `_clusterings` / `_contingency` and
# `_cluster_inputs` / `_cluster_score`: the same refusals, then the same
# x_metrics PROGRAM (arena layout, stage records, parameter words, order),
# run by the shared program runner, and the same binary64 epilogue
# (`_generalized_average`, the AMI guards) in the same order. The codes of
# each clustering into its own sorted classes are the encoder's codes
# themselves (the Python `_codes(a, ca)` gathered the identity table). Same
# kernels: the bits do not move.
#
# contingency_matrix, pair_confusion_matrix, normalized_mutual_info_score and
# adjusted_mutual_info_score are UNPACK -> entry -> PACK (lane typed-core-L8,
# wave 4b): the entry core/metrics_cluster_entry.mojo builds and runs the
# contingency program and the NMI / AMI finish; calinski_harabasz_score and
# davies_bouldin_score still build their program here (the next wave's).
from bindings.operation_names_mexp import (
    MEXP_OPN_FAMILY_MEXP_CLUSTER_AMI,
    MEXP_OPN_FAMILY_MEXP_CLUSTER_CALINSKI_HARABASZ,
    MEXP_OPN_FAMILY_MEXP_CLUSTER_CONTINGENCY,
    MEXP_OPN_FAMILY_MEXP_CLUSTER_DAVIES_BOULDIN,
    MEXP_OPN_FAMILY_MEXP_CLUSTER_NMI,
    MEXP_OPN_FAMILY_MEXP_CLUSTER_PAIR_CONFUSION,
)
from bindings.metrics_exp_common_run import (
    contingency_dtype_code, CLU_CONTINGENCY, CLU_PAIR, CLU_NMI, CLU_AMI, CLU_MAX_CELLS,
)
from core.metrics_cluster_entry import (
    metrics_cluster_entry_v1, METRICS_CLUSTER_OP_ADMITTED, METRICS_CLUSTER_ADDRESSES, METRICS_CLUSTER_INTS,
    METRICS_CLUSTER_FLOATS, METRICS_CLUSTER_FLAG_RANGES, METRICS_CLUSTER_FLAG_OUTPUT_RANGES, METRICS_CLUSTER_FLAG_STORE,
    METRICS_CLUSTER_FLAG_CODES_ADMITTED,
)
from core.entry_table import EntryRef
from bindings.arena_prog_native_door import metric_entry_run
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.py_balanced import py_call
from bindings.family_common_unpack import FAMILY_F32P, FAMILY_I64P
from bindings.family_common_pack import family_array
from bindings.classical_arrays_door import classical_address
from core.host_finite_scan import host_all_finite_f32
from core.metrics_exp_impl import mexp_cast_i64
from bindings.metrics_exp_common_run import MX_NONE
from bindings.metrics_program_door import (
    MetricDoorProg, metric_door_run, metric_entry_open, MetricRowsSlot, metric_door_rows_slot, metric_slot_first_nonfinite,
    metric_slot_release,
)
from bindings.arena_prog_run import MetricArenaOwner
from bindings.metric_resident_labels_door import MetricResidentLabels, metric_resident_labels
from bindings.metrics_exp_resident_labels_door import mx_resident_lab
from bindings.metrics_exp_common_unpack import (
    MxLab, mx_b, mx_len, mx_truthy, mx_is_str, mx_float, mx_refuse_multilabel,
)

comptime _CL_CENT = 0
comptime _CL_CH_ROW = 1
comptime _CL_CH_FIN = 2
comptime _CL_DB_DIST = 3
comptime _CL_DB_FIN = 4


struct _Clusterings(Movable):
    """The encoded pair and each side's device encode (lane vdf-xm-wire4): a
    side resident on the GPU metrics image inside `resident()` is encoded
    there (`metric_resident_labels`), its codes slot read by the program in
    place (`pin_resident`, its label vector the owner); a host side keeps the
    host codes. Kept until after the run; `close` frees the slots."""
    var a: MxLab
    var b: MxLab
    var da: MetricResidentLabels
    var db: MetricResidentLabels
    var oa: PythonObject
    var ob: PythonObject

    def __init__(out self, var a: MxLab, var b: MxLab, var da: MetricResidentLabels, var db: MetricResidentLabels,
                 oa: PythonObject, ob: PythonObject):
        self.a = a^
        self.b = b^
        self.da = da^
        self.db = db^
        self.oa = oa
        self.ob = ob

    def pin(self, mut prog: MetricDoorProg):
        """Pin the codes A, B in that order: a device slot in place, else the
        host codes as this call's temporary (never kept resident, lane
        vdf-xm-wire2)."""
        if self.da.live():
            prog.pin_resident(self.oa, self.da.codes)
        else:
            prog.pin(self.a.codes, False)
        if self.db.live():
            prog.pin_resident(self.ob, self.db.codes)
        else:
            prog.pin(self.b.codes, False)

    def close(mut self) raises:
        self.da.close()
        self.db.close()


def _clusterings(labels_true: PythonObject, labels_pred: PythonObject, mode: PythonObject, caller: String,
                 context: PythonObject) raises -> _Clusterings:
    var da = metric_resident_labels(labels_true, mode, caller, context)
    if not da.live():
        mx_refuse_multilabel(labels_true, "labels_true", caller, context)
    var db = metric_resident_labels(labels_pred, mode, caller, context)
    if not db.live():
        mx_refuse_multilabel(labels_pred, "labels_pred", caller, context)
    var a = mx_resident_lab(da, labels_true, "labels_true", context)
    var b = mx_resident_lab(db, labels_pred, "labels_pred", context)
    if a.n != b.n:
        raise Error("mojolearn " + caller + ": labels_true and labels_pred must have the same length")
    return _Clusterings(a^, b^, da^, db^, labels_true, labels_pred)


# TOMBSTONE: `_Cont` and `_contingency` (the door's contingency program and its `metric_door_run`) deleted
# 2026-12-04 by lane typed-core-L8 (wave 4b): the entry core/metrics_cluster_entry.mojo builds and runs the same
# `contingency_stages` program (bindings/metrics_exp_common_run.mojo `cluster_request_run`); code recoverable at
# the lane's merge base f2ed0dbf1e.


def _cluster_run(program: Int, mut c: _Clusterings, mode: PythonObject, has_eps: Bool, eps: Float64, method: Int,
                 context: PythonObject, value: Int, array: Int) raises:
    """UNPACK of the route and the pinned codes (A, B in that order, as
    `_contingency` pinned them), one entry call with the GIL released, the
    slots released, then the device codes freed. The cell cap of
    `contingency_stages` is refused first, before any input is opened (it was
    raised while the program was built, before the run's uploads)."""
    var ka = mx_len(c.a.classes)
    var kb = mx_len(c.b.classes)
    if ka * kb > CLU_MAX_CELLS:
        raise Error("mojolearn metrics: the contingency matrix exceeds 2^24 cells")
    var prog = MetricDoorProg()
    c.pin(prog)
    var pin = metric_entry_open(prog, mode, context)
    var call = pin.route.route.program
    var words = METRICS_CLUSTER_FLAG_CODES_ADMITTED  # the encoders' codes: no second range scan
    if pin.route.route.ranges:
        words |= METRICS_CLUSTER_FLAG_RANGES
    if pin.route.route.output_ranges:
        words |= METRICS_CLUSTER_FLAG_OUTPUT_RANGES
    if pin.route.route.store:
        words |= METRICS_CLUSTER_FLAG_STORE
    var any_slot = len(pin.inputs.slots) > 0
    var a: Array[Int, METRICS_CLUSTER_ADDRESSES] = [
        pin.inputs.addresses[0], pin.inputs.addresses[1], value, Int(MutPointer(to=call)), array,
    ]
    var q: Array[Int, METRICS_CLUSTER_INTS] = [
        c.a.n, ka, kb, 1 if has_eps else 0, method, words,
        pin.inputs.slots[0] if any_slot else -1, pin.inputs.slots[1] if any_slot else -1,
    ]
    var f: Array[Float64, METRICS_CLUSTER_FLOATS] = [eps]
    _ = metric_entry_run(pin.inputs, EntryRef(metrics_cluster_entry_v1, 0), program + METRICS_CLUSTER_OP_ADMITTED,
                         Int(a.unsafe_ptr()), METRICS_CLUSTER_ADDRESSES, Int(q.unsafe_ptr()), METRICS_CLUSTER_INTS,
                         Int(f.unsafe_ptr()), METRICS_CLUSTER_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = call
    _ = pin^
    c.close()  # the device codes outlive the run above


def _cluster_score_of(program: Int, mut c: _Clusterings, mode: PythonObject, method: Int,
                      context: PythonObject) raises -> PythonObject:
    """NMI / AMI: the entry's score as a float."""
    var score: Array[Float64, 1] = [0.0]
    _cluster_run(program, c, mode, False, 0.0, method, context, Int(score.unsafe_ptr()), 0)
    var value = score[0]
    _ = score
    return PythonObject(value)


def _contingency_matrix(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (labels_true, labels_pred, eps, sparse, dtype, mode)."""
    var b = mx_b()
    var eps = args[2]
    var sparse = mx_truthy(args[3])
    if eps is not None and sparse:
        raise Error("Cannot set 'eps' when sparse=True")
    if sparse:
        raise Error("NotImplementedError: mojolearn contingency_matrix: sparse=True is NOT IMPLEMENTED; this "
                    + "package has no sparse matrix type (metrics/NOT_IMPLEMENTED.tsv)")
    var c = _clusterings(args[0], args[1], args[5], "contingency_matrix", context)
    var has_eps = eps is not None
    var eps_value = 0.0
    if has_eps:
        eps_value = mx_float(eps, context)
    var ka = mx_len(c.a.classes)
    var kb = mx_len(c.b.classes)
    var shape = Python.tuple(PythonObject(ka), PythonObject(kb))
    var cells = ka * kb
    if cells > CLU_MAX_CELLS:
        # contingency_stages' cap, before the matrix is allocated or any input opened
        raise Error("mojolearn metrics: the contingency matrix exceeds 2^24 cells")
    # The matrix the entry writes in place (was copied out of the arena after the run).
    var counts = family_array(shape, "<f8" if has_eps else "<i8", context)
    _cluster_run(CLU_CONTINGENCY, c, args[5], has_eps, eps_value, 0, context, 0, Int(py=classical_address(counts)))
    if has_eps:
        return counts
    # the dtype's name: a string, or a type's __name__, or its str()
    var dtype = args[4]
    var name: String
    if mx_is_str(dtype):
        name = String(py=dtype)
    else:
        name = String(py=py_call(b.getattr, dtype, PythonObject("__name__"), py_call(b.str, dtype)))
    var code = contingency_dtype_code(name)
    if code < 0:
        return counts
    var typestr = String("<i4") if code == 0 else (String("<f8") if code == 1 else String("<f4"))
    var out = family_array(shape, typestr, context)
    mexp_cast_i64(FAMILY_I64P(unsafe_from_address=Int(py=classical_address(counts))), cells,
                  Int(py=classical_address(out)), code)
    _ = counts  # keep the Python object alive through the native call above
    _ = out  # keep the Python object alive through the native call above
    _ = counts^
    return out


def _pair_confusion(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (labels_true, labels_pred, mode)."""
    var c = _clusterings(args[0], args[1], args[2], "pair_confusion_matrix", context)
    var matrix = family_array(Python.tuple(PythonObject(2), PythonObject(2)), "<i8", context)
    _cluster_run(CLU_PAIR, c, args[2], False, 0.0, 0, context, 0, Int(py=classical_address(matrix)))
    return matrix


def _average_method(method: PythonObject) raises -> Int:
    """`_generalized_average`'s method check: 0 min, 1 geometric, 2 arithmetic, 3 max."""
    if mx_is_str(method):
        var m = String(py=method)
        if m == "min":
            return 0
        if m == "geometric":
            return 1
        if m == "arithmetic":
            return 2
        if m == "max":
            return 3
    raise Error("'average_method' must be 'min', 'geometric', 'arithmetic', or 'max'")


def _nmi(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (labels_true, labels_pred, average_method, mode)."""
    var method = _average_method(args[2])
    var c = _clusterings(args[0], args[1], args[3], "normalized_mutual_info_score", context)
    var ka = mx_len(c.a.classes)
    var kb = mx_len(c.b.classes)
    if (ka == kb and kb == 1) or (ka == kb and kb == 0):
        return PythonObject(1.0)
    return _cluster_score_of(CLU_NMI, c, args[3], method, context)


def _ami(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (labels_true, labels_pred, average_method, mode)."""
    var method = _average_method(args[2])
    var c = _clusterings(args[0], args[1], args[3], "adjusted_mutual_info_score", context)
    var ka = mx_len(c.a.classes)
    var kb = mx_len(c.b.classes)
    if (ka == kb and kb == 1) or (ka == kb and kb == 0):
        return PythonObject(1.0)
    if ka == 1 or kb == 1:
        return PythonObject(0.0)
    return _cluster_score_of(CLU_AMI, c, args[3], method, context)


def _cluster_score(args: PythonObject, caller: String, db: Bool, context: PythonObject) raises -> PythonObject:
    """calinski_harabasz_score (db False) or davies_bouldin_score (db True);
    args = (X, labels, mode).

    A DeviceRows X on a GPU image (lane vdf-xm-transport, 2026-11-24) is
    gathered on the device (`metric_door_rows_slot`), its finiteness scanned
    there (`metric_slot_first_nonfinite`, the same refusal words) and read by
    the program from the slot: its rows never come to the host. Every other
    X is admitted on the host as before."""
    var owned = List[Int]()
    var rx = metric_door_rows_slot(args[0], args[2], context, owned)
    var result = 0.0
    try:
        result = _cluster_score_run(args, caller, db, rx, context)
    except error:
        var cleanup = metric_slot_release(rx, owned)
        if cleanup.byte_length() > 0:
            raise Error(String(error) + "; cleanup also failed: " + cleanup)
        raise error
    var cleanup = metric_slot_release(rx, owned)
    if cleanup.byte_length() > 0:
        raise Error("RuntimeError: x_metrics slot cleanup failed: " + cleanup)
    return PythonObject(result)


def _cluster_score_run(args: PythonObject, caller: String, db: Bool, rx: MetricRowsSlot,
                       context: PythonObject) raises -> Float64:
    # `_cluster_inputs`
    var Xa = PythonObject(None)
    var n = rx.rows
    var d = rx.cols
    if rx.slot >= 0:
        if metric_slot_first_nonfinite(rx) >= 0:
            raise Error("mojolearn " + caller + ": X contains NaN or infinity")
    else:
        Xa = admit_family(args[0], 2, "X", context).array
        n = Int(py=Xa.shape[0])
        d = Int(py=Xa.shape[1])
        if not host_all_finite_f32(FAMILY_F32P(unsafe_from_address=Int(py=classical_address(Xa))), n * d):
            raise Error("mojolearn " + caller + ": X contains NaN or infinity")
        _ = Xa  # keep the Python object alive through the native calls above
    # labels resident on the GPU metrics image are encoded there and read in
    # place (lane vdf-xm-wire4); a host vector keeps the host encode
    var dev = metric_resident_labels(args[1], args[2], caller, context)
    var lab = mx_resident_lab(dev, args[1], "labels", context)
    if lab.n != n:
        raise Error("mojolearn " + caller + ": X and labels have different numbers of rows")
    var k = mx_len(lab.classes)
    if not (1 < k and k < n):
        raise Error("Number of labels is " + String(k) + ". Valid values are 2 to n_samples - 1 (inclusive)")
    var prog = MetricDoorProg()
    var X0 = -1
    if rx.slot >= 0:
        X0 = prog.put_resident(args[0], n * d, rx.slot)
    else:
        X0 = prog.put_arg(Xa, args, 0)
    var L = -1
    if dev.live():
        L = prog.put_resident(args[1], n, dev.codes)
    else:
        L = prog.put_temp(lab.codes)  # this call's codes: never kept resident (lane vdf-xm-wire2)
    var g = prog.group(L, n, k, X0, d, MX_NONE, d)
    var off = g[0]
    var sums = g[1]
    var C32 = prog.scratch(k * d)
    var CB = prog.scratch(2 * k * d)
    prog.stage("cl_epi", k * d, [_CL_CENT, off, sums, k, d, C32, CB])
    var dist = prog.scratch(n)
    prog.stage("row_centroid_dist", n, [X0, d, L, C32, dist, 1 if db else 0])
    var per = prog.group(L, n, k, dist, 1, MX_NONE, 1)[1]
    var res = prog.want(prog.alloc(2), 2)
    if db:
        var D = prog.scratch(2 * k * k)
        prog.stage("cl_epi", k * k, [_CL_DB_DIST, CB, k, d, D])
        prog.stage("cl_epi", 1, [_CL_DB_FIN, off, per, D, k, res])
    else:
        var zero = prog.scratch(n)
        prog.stage("pair_key", n, [0, 0, zero, 1, 2])
        var gsum = prog.group(zero, n, 1, X0, d, MX_NONE, d)[1]
        var inner = prog.scratch(2 * k)
        prog.stage("cl_epi", k, [_CL_CH_ROW, CB, gsum, n, d, k, inner])
        prog.stage("cl_epi", 1, [_CL_CH_FIN, off, inner, per, n, k, res])
    var arena = metric_door_run(prog, args[2], context)
    dev.close()  # the device codes outlive the run above
    return arena.f64(res)


def metrics_exp_cluster_operation(operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The clustering metrics (argument orders: see python/mojolearn/_expansion_metrics.py)."""
    if operation == MEXP_OPN_FAMILY_MEXP_CLUSTER_CONTINGENCY:
        return _contingency_matrix(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLUSTER_PAIR_CONFUSION:
        return _pair_confusion(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLUSTER_NMI:
        return _nmi(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLUSTER_AMI:
        return _ami(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLUSTER_CALINSKI_HARABASZ:
        return _cluster_score(args, "calinski_harabasz_score", False, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLUSTER_DAVIES_BOULDIN:
        return _cluster_score(args, "davies_bouldin_score", True, context)
    raise Error("RuntimeError: unknown clustering metric " + String(operation))
