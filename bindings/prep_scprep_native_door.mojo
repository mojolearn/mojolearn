# SPDX-License-Identifier: Apache-2.0
"""The door of the count-data transformers (lane sc-prep-1, 2026-11-28), reached from
bindings/prep_stateless_native_door.mojo for the kinds that start with "sc_":

  sc_rowtotal  TotalCountNormalizer   each row divided by its total over a column subset, times target_sum
  sc_log       Log1pTransformer       log(1 + x), optionally in another base
  sc_scale     ClippedStandardScaler  (x - mean) / std with ddof 1, clipped at max_value
  sc_hvg       HighlyVariableGenes    the seurat / cell_ranger / seurat_v3 variable-column recipes
  sc_regress   RegressOut             the residuals of a least-squares fit of every column on covariates
  sc_asinh     ArcsinhTransformer     asinh(x / cofactor) and its inverse, cofactor * sinh(y) (lane sc-cyto-1)

UNPACK: X as dense float32 rows (`xprep_values`) or as the caller's CSR buffers (`indptr`, `indices`, `data`, read
as they are: no SciPy call, no import), the parameter
words, the fitted vectors (`prep_fitted_vector`). RUN: the x_prep programs of bindings/prep_scprep_run.mojo (units
x_prep/sc_prep.mojo), each one call of the program runner with the GIL released. PACK: the fitted attributes and the
result, a CSR input giving a CSR result where the arithmetic keeps zeros at zero (the row normalizer, the log, the
uncentred scale, the column selection); a CSR input is never densified without saying so: the operations whose
result is dense by its arithmetic (the centred scale refuses, the regression returns its dense residuals as
documented).
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
from bindings.classical_arrays_door import classical_address, classical_dtype_str, classical_typed, classical_c_order
from bindings.prep_encode_prog_run import enc_input
from core.preprocessing_program import prep_program_stage
from core.csr_structure_check import csr_structure_code, csr_structure_words, CSR_STRUCTURE_OK
from core.column_subset import column_mask_excl, column_indices_narrow
from bindings.admitted_input_unpack import classical_view
from bindings.family_common_pack import family_array
from bindings.scaler_door_unpack import _ptr
from bindings.x_prep_native_owner_door import xprep_values
from bindings.p3_prep_fitted_unpack import prep_fitted_vector
from bindings.classical_labels_door import classical_encode_labels
from bindings.prep_classify_common_door import is_sparse, _i32_vector
from bindings.admitted_input_unpack import admit_x
from bindings.prep_encode_native_door import EncProg, _take1, _take2
# Lane pyout-w5-L6 (wave 5b): the CSR result PACK leaf, and the public adapter of Log1pTransformer /
# ArcsinhTransformer over the Prep member kind 13.
from bindings.prep_scprep_pack import _i32_out, _copy_i32, _csr_matrix
from providers.python.prep_sc_pointwise_public_door import sc_pointwise_public_fit, sc_pointwise_public_apply
from core.prep_member import PREP_SC_LOG1P, PREP_SC_ASINH
from bindings.prep_stateless_route_unpack import stateless_entries
from bindings.prep_scprep_run import (
    SpInput, RowTotalFit, RowTotalApply, HvgDispersion, HvgV3Loess, HvgV3Select, ScaleApply,
    RegressFit, RegressApply, rowtotal_fit_stage, rowtotal_apply_stage, gene_blocks_begin,
    rowtotal_fit_transform_stage, scale_apply_at,
    col_moments_stage, col_clipped_stage, hvg_dispersion_stage, hvg_v3_loess_stage, hvg_v3_select_stage, keep_stage, select_dense_stage,
    select_csr_stage, scale_apply_stage, regress_fit_stage, regress_apply_stage, SP_DEFAULT_BINS,
)
# Lane pyout-w5-L6 (wave 5b): `log1p_stage` / `asinh_stage` run in the Prep member (kind 13) now.
from x_prep.sc_prep import SP_PRE_NONE, SP_PRE_EXPM1, SP_SEURAT, SP_CELL_RANGER, SP_SEURAT_V3
from std.python._cpython import GILReleased
from bindings.arena_scope_door import arena_scope_object, arena_scope_publish, arena_scope_word, arena_unpin_all
from bindings.arena_cache_run import ArenaCacheReleased, arena_scope_new, arena_scope_close
from bindings.arena_owner_door import ARENA_OWNER_SCOPE, arena_owner_new
from core.entry_table import entry_ref_unresolved
# lane sc-scrublet-1: the doublet detector (kind "sc_scrublet", the last row of the fit dispatch)
from std.math import sqrt
from core.neighbors_entry_table import NeighborsEntryKey
from x_prep.scrublet import db_round_half_even, db_check, DB_THRESHOLD_OK
from bindings.prep_scrublet_run import (
    ScrubletRequest, ScrubletOutputs, scrublet_run, scrublet_mask_genes, scrublet_every_gene,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


# ---------------------------------------------------------------- UNPACK helpers


# `b` in the helpers below is the builtins module the public call admitted once (scprep_dispatch, or the caller
# of `_SpX` / `scprep_csr_like`), passed by reference: no helper admits a module itself (tools/check_admitted_call.py).


def _name(model: PythonObject) raises -> String:
    return String(py_type(model).__name__)


def _repr(value: PythonObject, b: PythonObject) raises -> String:
    return String(py_call(b.repr, value))


def _is_none(value: PythonObject) -> Bool:
    return value is None


def _float(value: PythonObject, what: String, b: PythonObject) raises -> Float64:
    if py_type(value) is b.bool or py_type(value) is b.str:
        raise Error("TypeError: " + what + " must be a real number, got " + _repr(value, b))
    return Float64(py=py_call(b.float, value))


def _int(value: PythonObject, what: String, b: PythonObject) raises -> Int:
    if py_type(value) is b.bool or py_type(value) is b.float or py_type(value) is b.str:
        raise Error("TypeError: " + what + " must be an integer, got " + _repr(value, b))
    return Int(py=py_call(b.int, value))


def _truth(value: PythonObject, b: PythonObject) raises -> Bool:
    return Bool(py=py_call(b.bool, value))


def _text(value: PythonObject, what: String, b: PythonObject) raises -> String:
    if py_type(value) is not b.str:
        raise Error("ValueError: " + what + " must be a string, got " + _repr(value, b))
    return String(value)


def _not_fitted(model: PythonObject, fields: PythonObject) raises:
    if not py_contains(fields, "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + _name(model) + " instance is not fitted yet")


def _region(entries: PythonObject) raises -> Bool:
    return py_get(entries, "x_prep_run_out") is not None


def _mode(context: PythonObject) raises -> PythonObject:
    return context["backend_fields"]["_DEFAULT_MODE"]


def scprep_csr_like(source: PythonObject, b: PythonObject) raises -> Bool:
    """A sparse X in CSR form: a scipy.sparse container (by its defining module), or any object exposing a
    CSR form (`shape`, `indptr`, `indices`, `data`, and `format == "csr"` when it names a format), read as
    buffers only. An object without `format` is CSR by its four buffers: rank_genes_groups' documented input
    ("any object with indptr, indices, data and shape") and the form its identity lane passes, which the door's
    own admission took before it shared this one."""
    if is_sparse(source):
        return True
    if Bool(py=py_call(b.hasattr, source, PythonObject("format"))):
        var fmt = py_call(b.getattr, source, PythonObject("format"))
        if py_type(fmt) is not b.str or String(fmt) != "csr":
            # another sparse layout with index buffers (a CSC-form object) is refused here, never read as dense
            if Bool(py=py_call(b.hasattr, source, PythonObject("indptr"))):
                raise Error("ValueError: a sparse X must be in CSR form; convert it with .tocsr() first")
            return False
    return (Bool(py=py_call(b.hasattr, source, PythonObject("indptr")))
            and Bool(py=py_call(b.hasattr, source, PythonObject("indices")))
            and Bool(py=py_call(b.hasattr, source, PythonObject("data")))
            and Bool(py=py_call(b.hasattr, source, PythonObject("shape"))))


struct _SpX(Movable):
    """X of one call, held for its programs: dense (`values`, `xprep_values`' tuple) or CSR (`indptr`, `indices`,
    `data`, `csr_input`'s int32 / float32 vectors)."""
    var csr: Bool
    var cls: PythonObject
    var n: Int
    var d: Int
    var nnz: Int
    var values: PythonObject
    var indptr: PythonObject
    var indices: PythonObject
    var data: PythonObject
    # the selection X was read under (`stateless_entries`), kept so a fit_transform runs its transform on the
    # one it already resolved (lane sc-hotpath-fix-1: it resolved the selection a second time)
    var entries: PythonObject

    def __init__(out self, source: PythonObject, entries: PythonObject, b: PythonObject,
                 context: PythonObject) raises:
        self.csr = scprep_csr_like(source, b)
        self.entries = entries
        self.cls = py_type(source)
        self.values = PythonObject(None)
        self.indptr = PythonObject(None)
        self.indices = PythonObject(None)
        self.data = PythonObject(None)
        self.nnz = 0
        if self.csr:
            # UNPACK of the caller's CSR buffers only (no SciPy call): a sparse X must already be in CSR form
            if (Bool(py=py_call(b.hasattr, source, PythonObject("format")))
                    and String(py_call(b.str, py_call(b.getattr, source, PythonObject("format")))) != "csr"):
                raise Error("TypeError: " + String(self.cls.__name__) + " input must be in CSR form (csr_matrix or "
                            "csr_array); convert it with .tocsr() first")
            var shape = py_call(b.getattr, source, PythonObject("shape"))
            self.n = Int(py=py_call(b.int, shape[0]))
            self.d = Int(py=py_call(b.int, shape[1]))
            self.indptr = _i32_vector(py_call(b.getattr, source, PythonObject("indptr")), "indptr", context)
            self.indices = _i32_vector(py_call(b.getattr, source, PythonObject("indices")), "indices", context)
            if Int(py=self.indptr.size) != self.n + 1:
                raise Error("ValueError: the CSR indptr must hold n_samples + 1 offsets")
            self.nnz = Int(py=self.indices.size)
            var data = py_call(b.getattr, source, PythonObject("data"))
            self.data = (admit_x(data, 1, "data", context) if self.nnz > 0
                         else classical_typed(Python.tuple(1), "<f4", context["output_context"]))
            # the kernels read DATA at every index position: a shorter data buffer is refused here (the check
            # rank_genes_groups' own admission made before it shared this one)
            if self.nnz > 0 and Int(py=py_call(b.len, self.data)) != self.nnz:
                raise Error("ValueError: a CSR input's data and indices differ in length")
            # THE STRUCTURE, ONCE, HERE (lane sc-hotpath-fix-1; core/csr_structure_check.mojo, split across the
            # host cores): the offsets start at 0, end at nnz and never decrease, and every column is in
            # [0, n_features). The kernels index DATA and the columns by these words and do not test them.
            var indices_address = Int(py=classical_address(self.indices)) if self.nnz > 0 else 0
            var structure = csr_structure_code(Int(py=classical_address(self.indptr)), indices_address, self.n,
                                               self.d, self.nnz)
            if structure != CSR_STRUCTURE_OK:
                raise Error("ValueError: " + csr_structure_words(structure, self.n, self.d, self.nnz))
        else:
            self.values = xprep_values(source, entries, context)
            self.n = Int(py=self.values[3])
            self.d = Int(py=self.values[4])

    def own(self, mut p: EncProg) raises -> SpInput:
        """The owners of X in program `p` (one program, one EncProg)."""
        if self.csr:
            var ip = p.own(self.indptr, self.n + 1)
            var ix = p.own(self.indices, self.nnz)
            var dv = p.own(self.data, self.nnz)
            return SpInput(self.n, self.d, True, -1, ip, ix, dv, self.nnz)
        var xo = p.own_x(self.values)
        return SpInput(self.n, self.d, False, xo, -1, -1, -1, 0)


def _check_width(model: PythonObject, fields: PythonObject, x: _SpX, b: PythonObject) raises:
    var fitted = fields["n_features_in_"]
    if py_type(fitted) is not b.int or Int(py=fitted) != x.d:
        raise Error("ValueError: mojolearn: X has " + String(x.d) + " features, " + _name(model)
                    + " was fitted with " + String(py_call(b.str, fitted)))


def _arena(ran: PythonObject) raises -> Int:
    """The address of a run's host arena."""
    return Int(py=ran[0][1])


def _word(ran: PythonObject, offset: Int) raises -> Float32:
    return _F32P(unsafe_from_address=_arena(ran))[offset]


def _iword(ran: PythonObject, offset: Int) raises -> Int:
    return Int(_I32P(unsafe_from_address=_arena(ran))[offset])


# Lane pyout-w5-L6 (wave 5b): `_i32_out`, `_copy_i32` and `_csr_matrix` moved unchanged to
# bindings/prep_scprep_pack.mojo (imported back): the pointwise pair's public adapter builds a CSR result with them.


def _take_i32(ran: PythonObject, offset: Int, count: Int, context: PythonObject) raises -> PythonObject:
    """`count` int words of a run's host arena as an int32 Array."""
    var result = _i32_out(count, context)
    if count > 0:
        var dest = _I32P(unsafe_from_address=Int(py=classical_address(result)))
        unsafe_memcpy(dest=dest, src=_I32P(unsafe_from_address=_arena(ran)) + offset, count=count)
    _ = ran
    return result


def _csr_same_structure(x: _SpX, ran: PythonObject, values_at: Int, context: PythonObject) raises -> PythonObject:
    """A CSR result with X's structure and the program's `values_at` values."""
    var data = _take1(ran, values_at, x.nnz, context) if x.nnz > 0 else classical_typed(Python.tuple(0), "<f4",
                                                                                         context["output_context"])
    return _csr_matrix(x.cls, data, _copy_i32(x.indices, x.nnz, context), _copy_i32(x.indptr, x.n + 1, context),
                       x.n, x.d)


def _dense_or_csr(x: _SpX, ran: PythonObject, at: Int, context: PythonObject) raises -> PythonObject:
    if x.csr:
        return _csr_same_structure(x, ran, at, context)
    return _take2(ran, at, x.n, x.d, context)


# ---------------------------------------------------------------- TotalCountNormalizer


def _column_indices(value: PythonObject, d: Int, context: PythonObject) raises -> PythonObject:
    """UNPACK of `columns`, each form converted by ONE native pass split across the host cores
    (core/column_subset.mojo; before, two passes over the mask and one over the indices on one thread). Returns
    (Array, count): column indices as an int32 Array of `count` words, as given; or, for a boolean mask of length
    n_features, the float32 EXCL words themselves (1.0: the column is left out of the totals) with count -1."""
    var view = classical_view(value, context, "columns")
    if Int(py=view.ndim) != 1:
        raise Error("ValueError: columns must be a 1-D boolean mask or a 1-D list of column indices")
    var count = Int(py=view.shape[0])
    var typestr = classical_dtype_str(view, context)
    if not classical_c_order(view, context):
        raise Error("ValueError: columns must be a contiguous 1-D array or a list")
    var address = Int(py=classical_address(view))
    if typestr == "|b1":
        if count != d:
            raise Error("ValueError: a boolean columns mask must have one entry per feature (" + String(d)
                        + "), got " + String(count))
        var words = classical_typed(Python.tuple(max(d, 1)), "<f4", context["output_context"])
        column_mask_excl(address, d, Int(py=classical_address(words)))
        _ = view
        return Python.tuple(words, -1)
    if typestr != "<i8" and typestr != "<i4":
        raise Error("TypeError: columns must be a boolean mask or integer column indices, got dtype " + typestr)
    var wide = typestr == "<i8"
    var out = _i32_out(max(count, 1), context)
    var bad = column_indices_narrow(address, wide, count, d, Int(py=classical_address(out)))
    if bad >= 0:
        # the refusal's words name the first index out of range (one read, error path only)
        var c: Int
        if wide:
            c = Int(_I64P(unsafe_from_address=address)[bad])
        else:
            c = Int(_I32P(unsafe_from_address=address)[bad])
        raise Error("ValueError: column index " + String(c) + " is out of range for " + String(d) + " features")
    _ = view
    return Python.tuple(out, count)


struct _Fit(Movable):
    """A fit's X (kept for the transform of a fit_transform) and, when the fit chained the transform into its own
    program (`chained`: X went to the device once, the transform's stages ran on the words the fit left there),
    that transform's result."""
    var x: _SpX
    var result: PythonObject
    var chained: Bool

    def __init__(out self, var x: _SpX, result: PythonObject, chained: Bool):
        self.x = x^
        self.result = result
        self.chained = chained


def _rowtotal_fit(model: PythonObject, args: PythonObject, chain: Bool, b: PythonObject,
                  context: PythonObject) raises -> _Fit:
    """The fit; with `chain` (fit_transform) the transform's stages follow the fit's in the same program
    (bindings/prep_scprep_run.mojo `rowtotal_fit_transform_stage`)."""
    var fields = py_fields(model)
    var mode = _mode(context)
    var entries = stateless_entries(model, mode, context)
    var target = fields["target_sum"]
    var median = target is None
    var target_value = 0.0
    if not median:
        target_value = _float(target, "target_sum", b)
        if not (target_value > 0.0):
            raise Error("ValueError: target_sum must be above zero or None, got " + _repr(target, b))
    var rule = _truth(fields["exclude_highly_expressed"], b)
    var frac = _float(fields["max_fraction"], "max_fraction", b)
    if rule and not (frac > 0.0 and frac <= 1.0):
        raise Error("ValueError: max_fraction must be in (0, 1], got " + _repr(fields["max_fraction"], b))
    var x = _SpX(args[0], entries, b, context)
    var columns = fields["columns"]
    var idx = PythonObject(None)
    var n_idx = 0
    if columns is not None:
        var unpacked = _column_indices(columns, x.d, context)
        idx = unpacked[0]
        n_idx = Int(py=unpacked[1])
    var p = EncProg()
    var xin = x.own(p)
    # n_idx -1: `idx` is the mask's d EXCL words (`_column_indices`), else n_idx column indices
    var owner = p.own(idx, max(x.d if n_idx < 0 else n_idx, 1)) if columns is not None else -1
    var request = RowTotalFit(xin^, owner, n_idx, rule, frac, median)
    var excl_at = 0
    var median_at = 0
    var out_at = 0
    if chain:
        var both = rowtotal_fit_transform_stage(p.prog, request, target_value, _region(entries))
        excl_at = both.excl
        median_at = both.median
        out_at = both.out
    else:
        var plan = rowtotal_fit_stage(p.prog, request)
        excl_at = plan.excl
        median_at = plan.median
    var ran = p.run(entries, context, model)
    var excl = _take1(ran, excl_at, x.d, context)
    if median:
        var med = _word(ran, median_at)
        if med != med:
            raise Error("ValueError: target_sum=None takes the median of the positive row totals, and every row "
                        "total is zero")
        target_value = Float64(med)
    py_setitem(fields, "target_sum_", target_value)
    py_setitem(fields, "excluded_", excl)
    py_setitem(fields, "n_features_in_", x.d)
    py_setitem(fields, "numeric_mode_", mode)
    var result = PythonObject(None)
    if chain:
        result = _dense_or_csr(x, ran, out_at, context)
    _ = ran
    _ = p^
    _ = idx
    return _Fit(x^, result, chain)


def _rowtotal_transform(model: PythonObject, x: _SpX, entries: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var excl = prep_fitted_vector(fields["excluded_"], context)
    if Int(py=excl.size) != x.d:
        raise Error("RuntimeError: excluded_ does not match n_features_in_")
    var target = _float(fields["target_sum_"], "target_sum_", b)
    var p = EncProg()
    var xin = x.own(p)
    var eo = p.own(excl, x.d)
    var o = rowtotal_apply_stage(p.prog, RowTotalApply(xin^, eo, target, _region(entries)))
    var ran = p.run(entries, context, model)
    var result = _dense_or_csr(x, ran, o, context)
    _ = excl
    _ = p^
    return result


# ---------------------------------------------------------------- Log1pTransformer


def _log_base(fields: PythonObject, b: PythonObject) raises -> Tuple[Bool, Float64]:
    var base = fields["base"]
    if base is None:
        return (False, 0.0)
    var v = _float(base, "base", b)
    if not (v > 0.0) or v == 1.0:
        raise Error("ValueError: base must be above zero and not 1, or None, got " + _repr(base, b))
    return (True, v)


def _log_transform(model: PythonObject, x: _SpX, entries: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    # Lane pyout-w5-L6 (wave 5b): the base read and checked here per call, as before; the program is the Prep
    # member's (kind 13) through the public adapter (providers/python/prep_sc_pointwise_public_door.mojo).
    var base = _log_base(py_fields(model), b)
    return sc_pointwise_public_apply(model, PREP_SC_LOG1P, base[0], base[1], x.csr, x.n, x.d, x.nnz, x.values,
                                     x.indptr, x.indices, x.data, x.cls, entries, False, context)


# ---------------------------------------------------------------- ArcsinhTransformer (lane sc-cyto-1)


def _asinh_cofactor(fields: PythonObject, b: PythonObject) raises -> Float64:
    var cofactor = fields["cofactor"]
    var v = _float(cofactor, "cofactor", b)
    # `v > 0` is False for NaN; the cofactor is one float32 word that the units read flushed, so it must be a
    # normal float32: finite and not below the smallest normal
    if not (v >= 1.1754943508222875e-38) or v > 3.4028234663852886e38:
        raise Error("ValueError: cofactor must be a finite number above zero, got " + _repr(cofactor, b))
    return v


def _asinh_apply(model: PythonObject, x: _SpX, entries: PythonObject, inverse: Bool, b: PythonObject,
                 context: PythonObject) raises -> PythonObject:
    """transform (asinh(x / cofactor)) or inverse_transform (sinh(x) * cofactor): one program of one stage. Lane
    pyout-w5-L6 (wave 5b): the cofactor read and checked here per call, as before; the program is the Prep member's
    (kind 13) through the public adapter."""
    var cofactor = _asinh_cofactor(py_fields(model), b)
    return sc_pointwise_public_apply(model, PREP_SC_ASINH, False, cofactor, x.csr, x.n, x.d, x.nnz, x.values,
                                     x.indptr, x.indices, x.data, x.cls, entries, inverse, context)


# ---------------------------------------------------------------- the column statistics


# ONE PROGRAM PER FIT (lane sc-kernels-fix-1, 2026-11-28). The column statistics were one program per block of
# genes (`_block_programs`, recoverable at this lane's parent sha): X and the codes went to the device once per
# block, each block's results came back and were copied segment by segment into whole-gene host arrays, and those
# went up again for the stages that follow. A fit now builds ONE program: X and the codes once
# (`gene_blocks_begin`), the gene blocks as its stages (`col_moments_stage`, one reused device block), and the
# stages that read the moments chained after them on the device (bindings/prep_scprep_run.mojo, ONE PROGRAM PER
# CALL). The door reads back only the fitted attributes.


# ---------------------------------------------------------------- ClippedStandardScaler


def _scale_options(fields: PythonObject, b: PythonObject) raises -> Tuple[Bool, Bool, Float64]:
    var zc = _truth(fields["zero_center"], b)
    var mv = fields["max_value"]
    if mv is None:
        return (zc, False, 0.0)
    var v = _float(mv, "max_value", b)
    if not (v > 0.0):
        raise Error("ValueError: max_value must be above zero or None, got " + _repr(mv, b))
    return (zc, True, v)


def _scale_fit(model: PythonObject, args: PythonObject, chain: Bool, b: PythonObject,
               context: PythonObject) raises -> _Fit:
    """The fit; with `chain` (fit_transform) the transform's stage follows in the same program, on X and on the
    means and deviations the fit's stages wrote (bindings/prep_scprep_run.mojo `scale_apply_at`)."""
    var fields = py_fields(model)
    var mode = _mode(context)
    var entries = stateless_entries(model, mode, context)
    var opts = _scale_options(fields, b)
    var x = _SpX(args[0], entries, b, context)
    if x.n < 2:
        raise Error("ValueError: ClippedStandardScaler needs at least two rows (the variance has ddof 1)")
    if chain and x.csr and opts[0]:
        # the transform's refusal (`_scale_transform`), before the one program that would run both
        raise Error("ValueError: zero_center=True makes a sparse X dense (every zero becomes -mean / std); pass "
                    "zero_center=False to keep it sparse, or a dense X")
    # one program: X once, the moments of every gene block, then scale_ = sqrt(var_) (a zero deviation counting
    # as one) from the variances where they are
    var p = EncProg()
    var xin = x.own(p)
    var blk = gene_blocks_begin(p.prog, xin, -1, 1)
    var mo = col_moments_stage(p.prog, blk, SP_PRE_NONE, False)
    var sc = _scale_of(p, mo + x.d, x.d)
    var out_at = 0
    if chain:
        out_at = scale_apply_at(p.prog, blk.x, blk.at, mo, sc,
                                ScaleApply(blk.x.copy(), -1, -1, opts[0], opts[1], opts[2], _region(entries)))
    var ran = p.run(entries, context, model)
    py_setitem(fields, "mean_", _take1(ran, mo, x.d, context))
    py_setitem(fields, "var_", _take1(ran, mo + x.d, x.d, context))
    var scale = _take1(ran, sc, x.d, context)
    py_setitem(fields, "scale_", scale)
    # Scanpy's var['std'] (the same words: sqrt(var_ with ddof 1), a zero deviation as one)
    py_setitem(fields, "std_", scale)
    py_setitem(fields, "n_samples_seen_", x.n)
    py_setitem(fields, "n_features_in_", x.d)
    py_setitem(fields, "numeric_mode_", mode)
    var result = PythonObject(None)
    if chain:
        result = _dense_or_csr(x, ran, out_at, context)
    _ = p^
    return _Fit(x^, result, chain)


def _scale_of(mut p: EncProg, variances: Int, d: Int) raises -> Int:
    """x_prep op 102 `std_scale` (StandardScaler's own: zero -> one, else sqrt) over the d variances at the arena
    offset `variances` of this program."""
    var sc = p.prog.alloc(d)
    prep_program_stage(p.prog.program, 102, d, variances, sc)
    return sc


def _scale_transform(model: PythonObject, x: _SpX, entries: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var opts = _scale_options(fields, b)
    if x.csr and opts[0]:
        raise Error("ValueError: zero_center=True makes a sparse X dense (every zero becomes -mean / std); pass "
                    "zero_center=False to keep it sparse, or a dense X")
    var mean = prep_fitted_vector(fields["mean_"], context)
    var std = prep_fitted_vector(fields["scale_"], context)
    var p = EncProg()
    var xin = x.own(p)
    var mo = p.own(mean, x.d)
    var so = p.own(std, x.d)
    var o = scale_apply_stage(p.prog, ScaleApply(xin^, mo, so, opts[0], opts[1], opts[2], _region(entries)))
    var ran = p.run(entries, context, model)
    var result = _dense_or_csr(x, ran, o, context)
    _ = mean
    _ = std
    _ = p^
    return result


# ---------------------------------------------------------------- HighlyVariableGenes


def _flavor(fields: PythonObject, b: PythonObject) raises -> Int:
    var name = _text(fields["flavor"], "flavor", b)
    if name == "seurat":
        return SP_SEURAT
    if name == "cell_ranger":
        return SP_CELL_RANGER
    if name == "seurat_v3":
        return SP_SEURAT_V3
    if name == "seurat_v3_paper":
        # api-gaps-sc: Scanpy's fourth flavor (preprocessing/_highly_variable_genes.py:266-268, the batch count
        # sorted before the median rank), refused by name
        raise Error("ValueError: flavor='seurat_v3_paper' is not supported; use 'seurat_v3' (the median rank "
                    "sorted before the batch count)")
    raise Error("ValueError: flavor must be 'seurat', 'cell_ranger' or 'seurat_v3', got '" + name + "'")


def _x_scope_open(x: _SpX, mut mods: NativeModules, context: PythonObject) raises -> PythonObject:
    """HighlyVariableGenes.fit_transform's own `resident()` scope, opened natively (as CategoricalNB's two
    programs share theirs, bindings/prep_classify_native_door.mojo `resident_enter_min`; lane sc-leftovers-2): X's
    buffers (every input of at least X's size: dense n x d, or the smaller of the CSR's indptr and nnz) keep ONE
    device copy across the fit program and the transform program, so X goes up once. The transform's size (the
    kept-column count) is the fit's result, so the two stay two programs; nothing in the transport changes and no
    other estimator's run reads anything new (the run already resolves the thread's scope once). Inside an
    enclosing `resident()` block that block already keeps X: None, and nothing is opened or closed here. On the
    host column the run keeps nothing resident (no device store) and the scope stays empty."""
    var local_type = mods.module("_thread")._local
    var builtins = mods.module("builtins")
    if arena_scope_object(context["arena_local"], local_type, builtins.str) is not None:
        return PythonObject(None)
    var floor = x.n * x.d
    if x.csr:
        floor = min(x.n + 1, x.nnz) if x.nnz > 0 else x.n + 1
    var scope = py_call(builtins.object.__new__, context["arena_scope_class"])
    var owner = arena_owner_new(ARENA_OWNER_SCOPE, arena_scope_new(max(floor, 1)), entry_ref_unresolved())
    _ = py_call(context["arena_scope_owner_set"], scope, owner)
    arena_scope_publish(context["arena_local"], local_type, builtins.str, scope)
    return scope


def _x_scope_close(scope: PythonObject, mut mods: NativeModules, context: PythonObject) raises:
    """Unpublish and close the scope `_x_scope_open` opened (`resident.__exit__`'s native steps,
    bindings/arena_cache_release_door.mojo `_scope_exit`): every device copy it kept is freed, the sources are
    unpinned last, and a failed free raises the store's own text. Nothing for None."""
    if scope is None:
        return
    mods.released()  # the programs ran in GIL windows: admit the modules again
    var builtins = mods.module("builtins")
    arena_scope_publish(context["arena_local"], mods.module("_thread")._local, builtins.str, PythonObject(None))
    var word = arena_scope_word(scope, context["arena_scope_owner"], context["arena_scope_class"])
    var released = ArenaCacheReleased()
    with GILReleased(Python()):
        released = arena_scope_close(word)
    arena_unpin_all(released.pins)
    if released.failure.byte_length() > 0:
        raise Error(released.failure)


def _hvg_fit_transform(model: PythonObject, args: PythonObject, mut mods: NativeModules, b: PythonObject,
                       context: PythonObject) raises -> PythonObject:
    """fit_transform: the fit program, then the transform program on the device copy of X the fit left in this
    call's scope (`_x_scope_open`): X goes up once. The scope is closed on every path; a failed close after a
    failed operation is reported with the operation's own error first."""
    var scope = PythonObject(None)
    var result = PythonObject(None)
    try:
        var x = _hvg_fit(model, args, True, scope, mods, b, context)
        var entries = x.entries  # the selection the fit resolved (same model, same mode, same context)
        result = _hvg_transform(model, x, entries, context)
        _ = x^
    except error:
        try:
            _x_scope_close(scope, mods, context)
        except close_error:
            raise Error(String(error) + "; and closing its resident scope failed: " + String(close_error))
        raise error^
    _x_scope_close(scope, mods, context)
    return result


def _hvg_fit(model: PythonObject, args: PythonObject, keep_x: Bool, mut scope: PythonObject,
             mut mods: NativeModules, b: PythonObject, context: PythonObject) raises -> _SpX:
    """The fit; with `keep_x` (fit_transform) X's device copy is kept for the transform (`_x_scope_open`, the
    scope returned in `scope` for the caller to close)."""
    var fields = py_fields(model)
    var mode = _mode(context)
    var entries = stateless_entries(model, mode, context)
    var flavor = _flavor(fields, b)
    var n_top = -1
    if fields["n_top_genes"] is not None:
        n_top = _int(fields["n_top_genes"], "n_top_genes", b)
        if n_top < 1:
            raise Error("ValueError: n_top_genes must be a positive integer or None")
    if flavor == SP_SEURAT_V3 and n_top < 0:
        # api-gaps-sc (2026-11-29): Scanpy's seurat_v3 takes n_top_genes None as its default 2000 (scanpy
        # preprocessing/_highly_variable_genes.py:796-799, :122; was a refusal)
        n_top = 2000
    var n_bins = _int(fields["n_bins"], "n_bins", b)
    if n_bins < 1:
        raise Error("ValueError: n_bins must be a positive integer")
    var span = _float(fields["span"], "span", b)
    if not (span > 0.0 and span <= 1.0):
        raise Error("ValueError: span must be in (0, 1], got " + _repr(fields["span"], b))
    var cuts: List[Float64] = [_float(fields["min_mean"], "min_mean", b), _float(fields["max_mean"], "max_mean", b),
                               _float(fields["min_disp"], "min_disp", b), _float(fields["max_disp"], "max_disp", b)]
    var x = _SpX(args[0], entries, b, context)
    if x.n < 2:
        raise Error("ValueError: HighlyVariableGenes needs at least two rows (the variance has ddof 1)")
    if keep_x:
        scope = _x_scope_open(x, mods, context)
    # the batches (Scanpy's batch_key): y's labels, encoded as f_classif's classes
    var codes = PythonObject(None)
    var batches = 1
    var y = args[1]
    if y is not None:
        var labels = classical_encode_labels(y, context)
        if labels.n != x.n:
            raise Error("ValueError: X has " + String(x.n) + " rows but y (the batches) has " + String(labels.n))
        codes = labels.codes
        batches = Int(py=py_call(b.len, labels.classes))
    var d = x.d
    var out_context = context["output_context"]
    if flavor != SP_SEURAT_V3:
        var pre = SP_PRE_EXPM1 if flavor == SP_SEURAT else SP_PRE_NONE
        # one program: X and the batch codes once, the moments of every gene block, the dispersion stages on them
        var p = EncProg()
        var xin = x.own(p)
        var co = p.own(codes, x.n) if codes is not None else -1
        var blk = gene_blocks_begin(p.prog, xin, co, batches)
        var mo = col_moments_stage(p.prog, blk, pre, False)
        var plan = hvg_dispersion_stage(p.prog, HvgDispersion(d, batches, flavor,
                                                              n_bins if flavor == SP_SEURAT else 20, mo,
                                                              mo + batches * d, n_top, cuts^))
        var keep = keep_stage(p.prog, d, plan.hv)
        var ran = p.run(entries, context, model)
        py_setitem(fields, "means_", _take1(ran, plan.means, d, context))
        py_setitem(fields, "dispersions_", _take1(ran, plan.disp, d, context))
        py_setitem(fields, "dispersions_norm_", _take1(ran, plan.disp_norm, d, context))
        py_setitem(fields, "highly_variable_", _take_i32(ran, plan.hv, d, context))
        py_setitem(fields, "highly_variable_nbatches_",
                   _take_i32(ran, plan.nbatches, d, context) if plan.nbatches >= 0 else PythonObject(None))
        _keep_fields(fields, ran, keep.idx, keep.inv, keep.count, d, context)
        _ = p^
    else:
        # one program: X and the batch codes once; the moments (the batches, then the whole-data segment), the
        # loess and the clip values, the clipped sums of every gene block, the selection
        var p = EncProg()
        var xin = x.own(p)
        var co = p.own(codes, x.n) if codes is not None else -1
        var blk = gene_blocks_begin(p.prog, xin, co, batches)
        var segments = batches + 1
        var mo = col_moments_stage(p.prog, blk, SP_PRE_NONE, True)
        var vo = mo + segments * d
        var lp = hvg_v3_loess_stage(p.prog, HvgV3Loess(d, batches, mo, vo, blk.start, span))
        var so = col_clipped_stage(p.prog, blk, lp.clip)
        var sel = hvg_v3_select_stage(p.prog, HvgV3Select(d, batches, mo, lp.regstd, so, so + batches * d,
                                                          lp.ncnt, n_top))
        var keep = keep_stage(p.prog, d, sel.hv)
        var ran2 = p.run(entries, context, model)
        # the whole-data moments (the segment after the batches)
        py_setitem(fields, "means_", _take1(ran2, mo + batches * d, d, context))
        py_setitem(fields, "variances_", _take1(ran2, vo + batches * d, d, context))
        py_setitem(fields, "variances_norm_", _take1(ran2, sel.varnorm, d, context))
        py_setitem(fields, "highly_variable_rank_", _take1(ran2, sel.rank, d, context))
        py_setitem(fields, "highly_variable_nbatches_", _take_i32(ran2, sel.nbatches, d, context))
        py_setitem(fields, "highly_variable_", _take_i32(ran2, sel.hv, d, context))
        _keep_fields(fields, ran2, keep.idx, keep.inv, keep.count, d, context)
        _ = p^
    py_setitem(fields, "n_features_in_", d)
    py_setitem(fields, "numeric_mode_", mode)
    return x^


def _keep_fields(fields: PythonObject, ran: PythonObject, idx: Int, inv: Int, count: Int, d: Int,
                 context: PythonObject) raises:
    var k = _iword(ran, count)
    py_setitem(fields, "n_highly_variable_", k)
    py_setitem(fields, "_keep_idx", _take_i32(ran, idx, max(k, 1), context))
    py_setitem(fields, "_keep_inv", _take_i32(ran, inv, d, context))


def _hvg_transform(model: PythonObject, x: _SpX, entries: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var k = Int(py=fields["n_highly_variable_"])
    var p = EncProg()
    var xin = x.own(p)
    if x.csr:
        var io = p.own(fields["_keep_inv"], x.d)
        var plan = select_csr_stage(p.prog, xin, io)
        var ran = p.run(entries, context, model)
        var nnz = _iword(ran, plan.indptr + x.n)
        var data = _take1(ran, plan.data, nnz, context) if nnz > 0 else classical_typed(Python.tuple(0), "<f4",
                                                                                         context["output_context"])
        var result = _csr_matrix(x.cls, data, _take_i32(ran, plan.indices, nnz, context),
                                 _take_i32(ran, plan.indptr, x.n + 1, context), x.n, k)
        _ = p^
        return result
    var io = p.own(fields["_keep_idx"], max(k, 1))
    var o = select_dense_stage(p.prog, xin, io, k, _region(entries))
    var ran = p.run(entries, context, model)
    var result = _take2(ran, o, x.n, k, context)
    _ = p^
    return result


# ---------------------------------------------------------------- RegressOut


struct _Cov(Movable):
    var values: PythonObject
    var k: Int

    def __init__(out self, source: PythonObject, n: Int, entries: PythonObject, b: PythonObject,
                 context: PythonObject) raises:
        if source is None:
            raise Error("ValueError: RegressOut needs the covariates of X's rows: pass them as y (n_samples x "
                        "n_covariates)")
        if scprep_csr_like(source, b) or is_sparse(source):
            raise Error("TypeError: RegressOut takes dense covariates (n_samples x n_covariates)")
        self.values = xprep_values(source, entries, context)
        if Int(py=self.values[3]) != n:
            raise Error("ValueError: X has " + String(n) + " rows but the covariates have "
                        + String(Int(py=self.values[3])))
        self.k = Int(py=self.values[4])
        if self.k < 1:
            raise Error("ValueError: RegressOut needs at least one covariate column")


def _regress_fit(model: PythonObject, args: PythonObject, residuals: Bool, b: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var mode = _mode(context)
    var entries = stateless_entries(model, mode, context)
    var x = _SpX(args[0], entries, b, context)
    var cov = _Cov(args[1], x.n, entries, b, context)
    var p = EncProg()
    var xin = x.own(p)
    var co = p.own_x(cov.values)
    var plan = regress_fit_stage(p.prog, RegressFit(xin^, co, cov.k, residuals, _region(entries)))
    var ran = p.run(entries, context, model)
    py_setitem(fields, "covariate_mean_", _take1(ran, plan.cmean, cov.k, context))
    py_setitem(fields, "covariate_scale_", _take1(ran, plan.cstd, cov.k, context))
    py_setitem(fields, "mean_", _take1(ran, plan.xmean, x.d, context))
    py_setitem(fields, "coef_", _take2(ran, plan.coef, cov.k, x.d, context))
    py_setitem(fields, "_coef", _take1(ran, plan.coef, cov.k * x.d, context))
    py_setitem(fields, "n_covariates_", cov.k)
    py_setitem(fields, "n_features_in_", x.d)
    py_setitem(fields, "numeric_mode_", mode)
    var result = model
    if residuals:
        result = _take2(ran, plan.out, x.n, x.d, context)
    _ = cov^
    _ = x^
    _ = p^
    return result


def _regress_transform(model: PythonObject, args: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    var entries = stateless_entries(model, fields["numeric_mode_"], context)
    var x = _SpX(args[0], entries, b, context)
    _check_width(model, fields, x, b)
    var y = args[1] if len(args) > 1 else PythonObject(None)
    var cov = _Cov(y, x.n, entries, b, context)
    var k = Int(py=fields["n_covariates_"])
    if cov.k != k:
        raise Error("ValueError: the covariates have " + String(cov.k) + " columns, RegressOut was fitted with "
                    + String(k))
    var cm = prep_fitted_vector(fields["covariate_mean_"], context)
    var cs = prep_fitted_vector(fields["covariate_scale_"], context)
    var xm = prep_fitted_vector(fields["mean_"], context)
    var coef = prep_fitted_vector(fields["_coef"], context)
    if Int(py=cm.size) != k or Int(py=cs.size) != k or Int(py=xm.size) != x.d or Int(py=coef.size) != k * x.d:
        raise Error("RuntimeError: RegressOut's fitted arrays do not match n_covariates_ and n_features_in_")
    var p = EncProg()
    var xin = x.own(p)
    var co = p.own_x(cov.values)
    var cmo = p.own(cm, k)
    var cso = p.own(cs, k)
    var xmo = p.own(xm, x.d)
    var cfo = p.own(coef, k * x.d)
    var request = RegressApply(xin^, co, k, cmo, cso, xmo, cfo, _region(entries))
    var o = regress_apply_stage(p.prog, request)
    var ran = p.run(entries, context, model)
    var result = _take2(ran, o, x.n, x.d, context)
    _ = cm
    _ = cs
    _ = xm
    _ = coef
    _ = cov^
    _ = p^
    return result


# ---------------------------------------------------------------- Scrublet (lane sc-scrublet-1)


def _scrublet_key(entries: PythonObject, b: PythonObject) raises -> NeighborsEntryKey:
    """The `(mode, vendor)` the estimator's x_prep image recorded when it published the Scrublet table
    (`x_prep_scrublet_native_key`): one exact dictionary read of the module's namespace. The PCA and k-NN tables
    are read with the same key."""
    var module = entries["arena_binding"]
    var key = py_get(py_fields(module), "x_prep_scrublet_native_key")
    if (key is None or py_type(key) is not b.tuple or len(key) != 2 or py_type(key[0]) is not b.int
            or py_type(key[1]) is not b.int):
        raise Error("ImportError: mojolearn Scrublet: this x_prep binding publishes no Scrublet table; rebuild it")
    return NeighborsEntryKey(Int(py=key[0]), Int(py=key[1]))


def _scrublet_unit(value: PythonObject, what: String, b: PythonObject) raises -> Float64:
    """A real number strictly between 0 and 1."""
    var v = _float(value, what, b)
    if not (v > 0.0 and v < 1.0):
        raise Error("ValueError: mojolearn Scrublet: " + what + " must be in (0, 1), got " + _repr(value, b))
    return v


def _scrublet_genes(value: PythonObject, genes_all: Int, context: PythonObject) raises -> PythonObject:
    """UNPACK of `gene_mask` into (int32 Array of the selected genes ascending, count): None selects every gene;
    a 1-D boolean mask of length n_features, converted by one native pass split across the host cores
    (bindings/prep_scrublet_run.mojo `scrublet_mask_genes`)."""
    var out = _i32_out(max(genes_all, 1), context)
    var dst = Int(py=classical_address(out))
    if value is None:
        scrublet_every_gene(dst, genes_all)
        return Python.tuple(out, genes_all)
    var view = classical_view(value, context, "gene_mask")
    if Int(py=view.ndim) != 1 or classical_dtype_str(view, context) != "|b1":
        raise Error("TypeError: mojolearn Scrublet: gene_mask must be None or a 1-D boolean mask")
    if Int(py=view.shape[0]) != genes_all:
        raise Error("ValueError: mojolearn Scrublet: gene_mask must have one entry per gene (" + String(genes_all)
                    + "), got " + String(Int(py=view.shape[0])))
    if not classical_c_order(view, context):
        raise Error("ValueError: mojolearn Scrublet: gene_mask must be a contiguous 1-D array or a list")
    var count = scrublet_mask_genes(Int(py=classical_address(view)), genes_all, dst)
    _ = view
    return Python.tuple(out, count)


def _scrublet_fit(model: PythonObject, args: PythonObject, predict: Bool, b: PythonObject,
                  context: PythonObject) raises -> PythonObject:
    """`Scrublet.fit(X)` (`predict`: `fit_predict`, returning `predicted_doublets_`). UNPACK: X (dense float32
    rows or the caller's CSR buffers, `_SpX`), the parameters, the gene mask; RUN: bindings/prep_scrublet_run.mojo
    with the GIL released; PACK: the fitted attributes."""
    var fields = py_fields(model)
    var mode = _mode(context)
    var entries = stateless_entries(model, mode, context)
    var key = _scrublet_key(entries, b)
    var ratio = _float(fields["sim_doublet_ratio"], "sim_doublet_ratio", b)
    if not (ratio > 0.0):
        raise Error("ValueError: mojolearn Scrublet: sim_doublet_ratio must be > 0, got "
                    + _repr(fields["sim_doublet_ratio"], b))
    var rho = _scrublet_unit(fields["expected_doublet_rate"], "expected_doublet_rate", b)
    var se_rho = _float(fields["stdev_doublet_rate"], "stdev_doublet_rate", b)
    if not (se_rho > 0.0 and se_rho - se_rho == 0.0):
        raise Error("ValueError: mojolearn Scrublet: stdev_doublet_rate must be a positive finite number, got "
                    + _repr(fields["stdev_doublet_rate"], b))
    var comps = _int(fields["n_prin_comps"], "n_prin_comps", b)
    var log_transform = _truth(fields["log_transform"], b)
    var seed_value = fields["random_state"]
    var seed = _int(seed_value, "random_state", b)
    if seed < 0:
        raise Error("ValueError: mojolearn Scrublet: random_state must be a non-negative int, got "
                    + _repr(seed_value, b))
    var thr_value = fields["threshold"]
    var automatic = thr_value is None
    var thr_given = Float64(0.0)
    if not automatic:
        thr_given = _float(thr_value, "threshold", b)
        if not (thr_given - thr_given == 0.0):
            raise Error("ValueError: mojolearn Scrublet: threshold must be None or a finite number, got "
                        + _repr(thr_value, b))
    var x = _SpX(args[0], entries, b, context)
    if not x.csr and Int(py=x.values[0]) != 0:
        raise Error("TypeError: mojolearn Scrublet: X must be an array or a CSR matrix, not a row selection")
    var n = x.n
    var genes_all = x.d
    var genes = _scrublet_genes(fields["gene_mask"], genes_all, context)
    var g = Int(py=genes[1])
    var m = Int(Float64(n) * ratio)
    var k_value = fields["n_neighbors"]
    var k: Int
    if k_value is None:
        k = db_round_half_even(0.5 * sqrt(Float64(n)))
    else:
        k = _int(k_value, "n_neighbors", b)
    var k_adj = db_round_half_even(Float64(k) * (1.0 + Float64(m) / Float64(max(n, 1))))
    db_check(n, genes_all, g, m, k, k_adj, comps)
    var out = context["output_context"]
    var cells = n + m
    var scores = family_array(Python.tuple(cells), "<f4", out)
    var errors = family_array(Python.tuple(cells), "<f4", out)
    var zvals = family_array(Python.tuple(n), "<f4", out)
    var pairs = family_array(Python.tuple(m, 2), "<i4", out)
    var predicted = family_array(Python.tuple(n), "<u1", out)
    var thr_word = List[Float32](length=1, fill=Float32(thr_given))
    var above = List[Int32](length=2, fill=Int32(0))
    var x_at = 0
    var ip_at = 0
    var ix_at = 0
    if x.csr:
        x_at = Int(py=classical_address(x.data)) if x.nnz > 0 else 0
        ip_at = Int(py=classical_address(x.indptr))
        ix_at = Int(py=classical_address(x.indices)) if x.nnz > 0 else 0
    else:
        x_at = Int(py=classical_address(x.values[1]))
    var request = ScrubletRequest(x_at, ip_at, ix_at, Int(py=classical_address(genes[0])), n, genes_all, x.nnz,
                                  x.csr, g, m, seed, log_transform, comps, k, k_adj, rho, se_rho, automatic)
    var outputs = ScrubletOutputs(Int(py=classical_address(scores)), Int(py=classical_address(errors)),
                                  Int(py=classical_address(zvals)), Int(py=classical_address(pairs)),
                                  Int(thr_word.unsafe_ptr()), Int(above.unsafe_ptr()),
                                  Int(py=classical_address(predicted)))
    var status = DB_THRESHOLD_OK
    with GILReleased(Python()):
        status = scrublet_run(key, request, outputs)
    _ = x^  # X's buffers outlive the native calls above
    _ = genes
    if status != DB_THRESHOLD_OK:
        raise Error("RuntimeError: mojolearn Scrublet: the automatic threshold found no two modes in the simulated "
                    "doublets' score histogram; pass threshold= explicitly")
    # PACK: the observed and simulated halves of the scores and errors (two copies of the native words)
    var scores_obs = family_array(Python.tuple(n), "<f4", out)
    var scores_sim = family_array(Python.tuple(m), "<f4", out)
    var errors_obs = family_array(Python.tuple(n), "<f4", out)
    var errors_sim = family_array(Python.tuple(m), "<f4", out)
    var sp = _F32P(unsafe_from_address=Int(py=classical_address(scores)))
    var ep = _F32P(unsafe_from_address=Int(py=classical_address(errors)))
    unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(scores_obs))), src=sp, count=n)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(scores_sim))), src=sp + n, count=m)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(errors_obs))), src=ep, count=n)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(py=classical_address(errors_sim))), src=ep + n, count=m)
    _ = scores
    _ = errors
    var threshold = Float64(thr_word[0])
    var detected = Float64(Int(above[0])) / Float64(n)
    var detectable = Float64(Int(above[1])) / Float64(m)
    var overall = PythonObject(None)
    if Int(above[1]) > 0:
        overall = PythonObject(detected / detectable)
    py_setitem(fields, "doublet_scores_", scores_obs)
    py_setitem(fields, "doublet_errors_", errors_obs)
    py_setitem(fields, "doublet_scores_sim_", scores_sim)
    py_setitem(fields, "doublet_errors_sim_", errors_sim)
    py_setitem(fields, "z_scores_", zvals)
    py_setitem(fields, "predicted_doublets_", predicted)
    py_setitem(fields, "doublet_parents_", pairs)
    py_setitem(fields, "threshold_", PythonObject(threshold))
    py_setitem(fields, "detected_doublet_rate_", PythonObject(detected))
    py_setitem(fields, "detectable_doublet_fraction_", PythonObject(detectable))
    py_setitem(fields, "overall_doublet_rate_", overall)
    py_setitem(fields, "n_neighbors_", PythonObject(k))
    py_setitem(fields, "n_features_in_", PythonObject(genes_all))
    py_setitem(fields, "numeric_mode_", mode)
    _ = thr_word^
    _ = above^
    if predict:
        return predicted
    return model


# ---------------------------------------------------------------- dispatch


def scprep_dispatch(model: PythonObject, kind: String, operation: String, args: PythonObject,
                    admitted_builtins: PythonObject, context: PythonObject) raises -> PythonObject:
    """One public operation of a count-data transformer: fit, transform or fit_transform. `admitted_builtins`:
    the builtins module the calling door (bindings/prep_stateless_native_door.mojo) admitted for this call."""
    var fields = py_fields(model)
    # The one builtins admission of the call, the door's, passed to every helper (lane perf-fix-12a,
    # perf-audit-11 A11 / B: it was a NativeModules built here per call, a Dict, whose first request admitted
    # builtins again). Only the variable-gene fit, whose scope reads more modules across GIL windows, makes its
    # own NativeModules below.
    var b = admitted_builtins
    if kind == "sc_regress":
        if operation == "fit":
            return _regress_fit(model, args, False, b, context)
        if operation == "fit_transform":
            return _regress_fit(model, args, True, b, context)
        if operation == "transform":
            _not_fitted(model, fields)
            return _regress_transform(model, args, b, context)
        raise Error("unknown native count-data operation")
    if operation == "fit" or operation == "fit_transform":
        # fit_transform: the row normalizer and the scaler run the transform's stages in the fit's own program
        # (`_Fit.chained`: X goes to the device once). The log transform's fit runs no program. The variable-gene
        # fit cannot chain (its transform's size is the kept-column count, which only the fit's result holds): its
        # fit_transform keeps X's device copy across its two programs (`_hvg_fit_transform`).
        var chain = operation == "fit_transform"
        var fit: _Fit
        if kind == "sc_rowtotal":
            fit = _rowtotal_fit(model, args, chain, b, context)
        elif kind == "sc_scale":
            fit = _scale_fit(model, args, chain, b, context)
        elif kind == "sc_hvg":
            var mods = NativeModules()
            if chain:
                return _hvg_fit_transform(model, args, mods, b, context)
            var no_scope = PythonObject(None)
            fit = _Fit(_hvg_fit(model, args, False, no_scope, mods, b, context), PythonObject(None), False)
        elif kind == "sc_log":
            var mode = _mode(context)
            var base = _log_base(fields, b)
            var seen = _SpX(args[0], stateless_entries(model, mode, context), b, context)
            # Lane pyout-w5-L6 (wave 5b): the Prep member (kind 13) records the width and holds the state.
            sc_pointwise_public_fit(model, PREP_SC_LOG1P, base[0], base[1], seen.d, seen.entries, context)
            py_setitem(fields, "n_features_in_", seen.d)
            py_setitem(fields, "numeric_mode_", mode)
            fit = _Fit(seen^, PythonObject(None), False)
        elif kind == "sc_scrublet":
            # lane sc-scrublet-1: the last row, reached only by the kind that fails every row above (Scrublet's
            # `fit_predict` is this door's fit_transform: the fitting operation that returns a result)
            return _scrublet_fit(model, args, chain, b, context)
        elif kind == "sc_asinh":
            # lane sc-cyto-1: after every older kind. Stateless like the log transform: the fit checks the
            # cofactor and records the width and the mode, and runs no program.
            var mode = _mode(context)
            var cofactor = _asinh_cofactor(fields, b)
            var seen = _SpX(args[0], stateless_entries(model, mode, context), b, context)
            # Lane pyout-w5-L6 (wave 5b): the Prep member (kind 13) records the width and holds the state.
            sc_pointwise_public_fit(model, PREP_SC_ASINH, False, cofactor, seen.d, seen.entries, context)
            py_setitem(fields, "n_features_in_", seen.d)
            py_setitem(fields, "numeric_mode_", mode)
            fit = _Fit(seen^, PythonObject(None), False)
        else:
            raise Error("unknown native count-data transformer")
        if operation == "fit":
            _ = fit^
            return model
        if fit.chained:
            var chained = fit.result
            _ = fit^
            return chained
        var entries = fit.x.entries  # the selection the fit resolved (same model, same mode, same context)
        # the fit above ran its programs (a GIL window): re-check on this request (a fresh handle's first
        # request is the check `mods.released()` then `mods.module("builtins")` made)
        var again = NativeModules()
        b = again.module("builtins")
        var result = _transform(model, kind, fit.x, entries, b, context)
        _ = fit^
        return result
    if operation == "transform":
        _not_fitted(model, fields)
        var entries = stateless_entries(model, fields["numeric_mode_"], context)
        var x = _SpX(args[0], entries, b, context)
        _check_width(model, fields, x, b)
        var result = _transform(model, kind, x, entries, b, context)
        _ = x^
        return result
    if operation == "inverse_transform" and kind == "sc_asinh":
        # lane sc-cyto-1: tested after every older operation (only ArcsinhTransformer has an inverse here)
        _not_fitted(model, fields)
        var entries = stateless_entries(model, fields["numeric_mode_"], context)
        var x = _SpX(args[0], entries, b, context)
        _check_width(model, fields, x, b)
        var result = _asinh_apply(model, x, entries, True, b, context)
        _ = x^
        return result
    raise Error("unknown native count-data operation")


def _transform(model: PythonObject, kind: String, x: _SpX, entries: PythonObject, b: PythonObject, context: PythonObject) raises -> PythonObject:
    if kind == "sc_rowtotal":
        return _rowtotal_transform(model, x, entries, b, context)
    if kind == "sc_log":
        return _log_transform(model, x, entries, b, context)
    if kind == "sc_scale":
        return _scale_transform(model, x, entries, b, context)
    if kind == "sc_hvg":
        return _hvg_transform(model, x, entries, context)
    if kind == "sc_asinh":
        # lane sc-cyto-1: after every older kind
        return _asinh_apply(model, x, entries, False, b, context)
    raise Error("unknown native count-data transformer")
