# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`SVC` / `SVR` with kernel='tanimoto' or kernel='minmax' (lane chem-graph-3,
2026-11-29): the fingerprint kernels inside the SMO solver.

HOW THE KERNEL REACHES THE SOLVER, AND WHY THIS FORM. The kernel rows are
computed by the fingerprint kernel (x_neighbors/fp_items.mojo through
neighbors/fp_run.mojo `fp_pairs_run`, one launch for every cell, the same
bits on every column): once per fit, the training Gram matrix K(X, X); once
per query, the cross-kernel K(Q, X). The solver then runs on its existing
kernel='precomputed' rows (svm/impl/kernelcache.mojo `gather_cols_kernel`,
`slice_cols_kernel`), selected once per fit by the kernel table
(python/mojolearn/_svm_impl.py maps both names to the precomputed code).
This is what scikit-learn's SVC does for a kernel given as a callable (it
evaluates the whole Gram matrix once). Computing the rows on demand inside
the working-set loop would put a kernel test into `kernel_op` /
`KernelCache` on every solver iteration of every existing kernel, which
Care forbids; this form adds nothing inside any loop of the existing
kernels. Its cost is the n x n float32 Gram matrix, paid by these kernels
only.

WHERE IT RUNS (lane typed-core-L2, wave 5b): the Gram matrix and each
query's cross-kernel are made by the SVM MEMBER (svm/kernel_svm_member.mojo
KSVM_FIT_FP_*, `fp_pairs_run` / `fp_pairs_fitted_run` through the x_neighbors
table in its route's fourth slot, the same kernel and words as this door ran),
so no Python adapter is needed to fit these kernels. This file keeps the
UNPACK and PACK of the public SVC / SVR door
(providers/python/kernel_svm_member_public_door.mojo):
  * fit (`svm_fp_fit_rows`): asked only when the settings say precomputed (one
    Bool per fit for every other kernel); a 'precomputed' fit pays one
    string compare.
  * publish (`svm_fp_publish`): one compare per fit; a fit on any other
    kernel releases a previous fingerprint fit's rows (one dictionary read).
  * query (`svm_fp_fitted`, `svm_fp_query_rows`): asked only by a
    precomputed model; a 'precomputed' model pays one dictionary read per call.
  * the x_neighbors table (`svm_fp_xn_connection`): once per estimator route.

UNPACK / RUN / PACK: the rows are admitted by
bindings/fingerprint_input_unpack.mojo (packed integer words or boolean
rows kept as given; MinMax counts as float32); RUN is the member's, with
the GIL released; PACK is the fitted fields below.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.py_balanced import py_get, py_setitem
from bindings.family_common_pack import family_array
from bindings.classical_arrays_door import classical_address, classical_is_array
from bindings.classical_pandas_door import classical_admit_value
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.lof_provider_unpack import LofConnection
from bindings.fingerprint_input_unpack import FpInput, fp_input
from bindings.admitted_input_unpack import AdmittedBuf
from providers.python.estimator_binding_pyapi_door import estimator_arguments
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit_arguments
from neighbors.fp_run import fp_fitted_width_check
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count
from x_neighbors.fp_cells import FP_TANIMOTO, FP_MINMAX


def svm_fp_kernel_metric(name: String) -> Int:
    """The fingerprint metric word of a validated kernel name, -1 for every
    other kernel."""
    if name == "tanimoto":
        return FP_TANIMOTO
    if name == "minmax":
        return FP_MINMAX
    return -1


struct SvmFpFit(Movable):
    """A fingerprint fit's state, published only after the solve succeeded:
    the admitted rows' owner (`keep`; None for every other kernel), the
    metric word (-1: not a fingerprint kernel), the packed byte or feature
    width, the public column count and the row count."""
    var keep: PythonObject
    # lane typed-core-L2 wave 5b: the admitted rows' first byte (the address the member reads and borrows)
    var address: Int
    var metric: Int
    var width: Int
    var columns: Int
    var rows: Int
    # lane chem-graph-4: the admitted rows' dtype, for support_vectors_
    var typestr: String

    def __init__(out self):
        self.keep = PythonObject(None)
        self.address = 0
        self.metric = -1
        self.width = 0
        self.columns = 0
        self.rows = 0
        self.typestr = String()


def _svm_xn_binding(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """The x_neighbors binding of the estimator's device and numeric mode,
    admitted as every x_neighbors operation takes it (the k-NN estimators'
    `_fp_xn_binding`, restated here so the SVM binding does not import the
    k-NN door)."""
    var admitted = xn_admit_arguments(
        estimator_arguments(model, "_mojolearn_x_neighbors", Python.tuple(PythonObject(None)), context), context)
    var selected = admitted[0]
    return selected


def svm_fp_xn_connection(model: PythonObject, context: PythonObject) raises -> LofConnection:
    """The x_neighbors table of the estimator's device and numeric mode (the
    fingerprint kernels' own entries), connected once per estimator route by
    the public SVM door (the old door connected it per fit and per query)."""
    return LofConnection(_svm_xn_binding(model, context))


def svm_fp_fit_rows(fields: PythonObject, source: PythonObject, caller: String, context: PythonObject,
                    mut fp: SvmFpFit) raises -> FpInput:
    """UNPACK of a precomputed-coded fit (lane typed-core-L2 wave 5b: the
    Gram matrix is no longer made here): for kernel='precomputed' an empty
    record and `fp.metric` -1 (the caller's X is the kernel matrix); for
    kernel='tanimoto' / 'minmax' the admitted fingerprint rows (the caller
    keeps the record, and so their admission pin, alive through the fit, as
    this door kept it through its Gram launch), with `fp` filled (their
    owner, first byte, metric, width, public column count, row count and
    dtype). The SVM member makes the n x n Gram matrix from them by the
    x_neighbors family's kernel (svm/kernel_svm_member.mojo KSVM_FIT_FP_*,
    `fp_pairs_run`, as this door did) and borrows them for every query.
    Called after validation set `_hp_kernel`."""
    var name = String(py_get(fields, "_hp_kernel"))
    var metric = svm_fp_kernel_metric(name)
    if metric < 0:
        return FpInput(AdmittedBuf(PythonObject(None), 0, List[Int]()), 0, 0)
    var x = fp_input(source, metric, caller, "X", context)
    fp.keep = x.buf.keep
    fp.address = x.buf.addr
    fp.metric = metric
    fp.width = x.width
    fp.columns = x.buf.shape[1]
    fp.rows = x.rows
    fp.typestr = x.typestr.copy()
    return x^


def _svm_fp_sv_typestr(typestr: String) -> String:
    """The dtype of a fingerprint fit's support_vectors_: the admitted rows'
    own where an Array holds it ('<f4' counts, '<u1' packed bytes or boolean
    rows as 0/1, '<u2' / '<u4' / '<i1' / '<i4' / '<i8' words); 8-byte unsigned
    and 2-byte signed words, which an Array does not hold, as their bytes."""
    if (typestr == "<f4" or typestr == "<u1" or typestr == "<u2" or typestr == "<u4" or typestr == "<i1"
            or typestr == "<i4" or typestr == "<i8"):
        return typestr.copy()
    return String("<u1")


def _svm_fp_support_vectors(fields: PythonObject, fp: SvmFpFit, context: PythonObject) raises -> PythonObject:
    """support_vectors_ of a fingerprint fit (lane chem-graph-4): the fitted
    rows at `support_` (PACK's int32 indices into the training rows), X's
    rows as scikit-learn's built-in kernels give them, gathered once per fit
    from the admitted rows (one memcpy a support row, the rows across the
    cores). PACK's support_vectors_ for a precomputed-coded fit held the
    support rows of the Gram matrix; no query reads them (a precomputed
    predict gathers the cross-kernel at `support_`)."""
    var support = py_get(fields, "support_")
    var n_sv = Int(py=support.shape[0])
    var row_bytes = fp.width * 4 if fp.metric == FP_MINMAX else fp.width
    var typestr = _svm_fp_sv_typestr(fp.typestr) if fp.metric != FP_MINMAX else String("<f4")
    var item = 4 if typestr == "<f4" or typestr == "<u4" or typestr == "<i4" else (
        8 if typestr == "<i8" else (2 if typestr == "<u2" else 1))
    var cols = row_bytes // item
    var out = family_array(Python.tuple(PythonObject(n_sv), PythonObject(cols)), typestr, context)
    if n_sv == 0 or row_bytes == 0:
        return out
    var src = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(py=classical_address(fp.keep)))
    var dst = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(py=classical_address(out)))
    var sp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(py=classical_address(support)))
    var tasks = host_predict_task_count(n_sv)
    var chunk = host_predict_chunk(n_sv, tasks)
    # the indices are the solver's own (PACK wrote them this call), each in [0, n)
    def rows(c: Int) {imm src, imm dst, imm sp, imm chunk, imm n_sv, imm row_bytes}:
        var lo = c * chunk
        var hi = min(lo + chunk, n_sv)
        for r in range(lo, hi):
            var at = Int(sp.unsafe_load(r))
            unsafe_memcpy(dest=dst + r * row_bytes, src=src + at * row_bytes, count=row_bytes)
    try:
        with GILReleased(Python()):
            if tasks == 1:
                rows(0)
            else:
                host_parallelize(rows, tasks)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = support
        _ = out
        raise released_error^
    _ = support
    return out


def svm_fp_publish(fields: PythonObject, fp: SvmFpFit, context: PythonObject) raises:
    """After a successful fit's PACK: a fingerprint fit's rows and words,
    `support_vectors_` as the fingerprint rows of the support vectors
    (lane chem-graph-4) and `n_features_in_` as the fingerprint column count
    (scikit-learn's attribute for a kernel given as a callable; PACK wrote
    the Gram matrix's width); any other fit releases a previous fingerprint
    fit's rows."""
    if fp.metric < 0:
        if py_get(fields, "_fp_kernel_rows") is not None:
            py_setitem(fields, "_fp_kernel_rows", PythonObject(None))
        return
    py_setitem(fields, "support_vectors_", _svm_fp_support_vectors(fields, fp, context))
    py_setitem(fields, "_fp_kernel_rows", fp.keep)
    py_setitem(fields, "_fp_kernel_metric", PythonObject(fp.metric))
    py_setitem(fields, "_fp_kernel_width", PythonObject(fp.width))
    py_setitem(fields, "_fp_kernel_n", PythonObject(fp.rows))
    py_setitem(fields, "n_features_in_", PythonObject(fp.columns))


struct SvmFpFitted(Movable):
    """A fitted model's fingerprint state as its query reads it (`owner` None
    and `metric` -1: not a fingerprint fit): the fitted rows' owner and first
    byte, the metric word, the width and the fitted row count."""
    var owner: PythonObject
    var address: Int
    var metric: Int
    var width: Int
    var n: Int

    def __init__(out self):
        self.owner = PythonObject(None)
        self.address = 0
        self.metric = -1
        self.width = 0
        self.n = 0


def svm_fp_fitted(fields: PythonObject, context: PythonObject) raises -> SvmFpFitted:
    """UNPACK of a precomputed-coded model's fingerprint state, the reads
    and refusals the old query door made per call (`svm_fp_query_x`, lane
    typed-core-L2 wave 5b: the cross-kernel is now the SVM member's,
    `fp_pairs_fitted_run`): `_fp_kernel_rows` (None: a 'precomputed' model,
    nothing more read), its three native scalars, the rows admitted as this
    fit's own Array before their address is read."""
    var fitted = SvmFpFitted()
    var rows_owner = py_get(fields, "_fp_kernel_rows")
    if rows_owner is None:
        return fitted^
    host_inference_scalar(py_get(fields, "_fp_kernel_metric"), context)
    host_inference_scalar(py_get(fields, "_fp_kernel_width"), context)
    host_inference_scalar(py_get(fields, "_fp_kernel_n"), context)
    fitted.metric = Int(py=py_get(fields, "_fp_kernel_metric"))
    fitted.width = Int(py=py_get(fields, "_fp_kernel_width"))
    fitted.n = Int(py=py_get(fields, "_fp_kernel_n"))
    # the fitted rows are this fit's own Array; a replaced attribute is refused before its address is read
    classical_admit_value(rows_owner, context)
    if not classical_is_array(rows_owner, context):
        raise Error("TypeError: fitted fingerprint rows require native array storage; call fit again")
    fitted.owner = rows_owner
    fitted.address = Int(py=classical_address(rows_owner))
    return fitted^


def svm_fp_query_rows(fitted: SvmFpFitted, source: PythonObject, caller: String,
                      context: PythonObject) raises -> FpInput:
    """UNPACK of a fingerprint model's query rows (the old query door's
    admission and width check, same words): the SVM member makes their
    cross-kernel against the fitted rows."""
    var q = fp_input(source, fitted.metric, caller, "X", context)
    fp_fitted_width_check(caller, q.width, fitted.width, fitted.metric)
    return q^


def svm_fp_cross_width(fields: PythonObject, cols: Int) raises -> Bool:
    """True when a query's admitted width `cols` is a fingerprint fit's
    cross-kernel width (its training row count). Read only inside the
    refusal branch of the query's feature check."""
    if py_get(fields, "_fp_kernel_rows") is None:
        return False
    return Int(py=py_get(fields, "_fp_kernel_n")) == cols


def svm_fp_member_refuse(fields: PythonObject) raises:
    """A kernel SVM member under a fingerprint kernel is refused: the member
    takes float32 rows (or a precomputed kernel), not fingerprint rows. Asked
    only for a precomputed-coded member."""
    var name = String(py_get(fields, "_hp_kernel"))
    if svm_fp_kernel_metric(name) >= 0:
        raise Error("ValueError: mojolearn: an SVC / SVR with kernel='" + name + "' is not available as a native "
                    "member (it reads fingerprint rows); fit the estimator itself, or pass kernel='precomputed' "
                    "with mojolearn.tanimoto_similarity / minmax_similarity")
