# SPDX-License-Identifier: Apache-2.0
# The native owner of the stateless x_prep transformers: Binarizer, Normalizer
# and PolynomialFeatures. Each public fit, transform and fit_transform is one
# call into prep_stateless_c, which checks the parameters, records the fitted
# metadata, builds the x_prep program (the same stages, operands and order the
# Python `_Prog` built) and runs it through the shared transport
# (bindings/x_prep_native_owner.mojo `xprep_run`). fit_transform converts X once
# and runs the one transform program.
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.native_loaded_module_door import native_loaded_module
from bindings.prep_context_native_door import prep_operation_context
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_contains
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_typed
from bindings.scaler_door_unpack import _ptr
# Lane pyout-w4f-L6: the word helpers and the F-order output builder moved unchanged to a leaf (the Prep member
# admission leaf and the PolynomialFeatures adapter import them without a module cycle). Lane pyout-w5-L6: `_repr` and
# `_fam` are no longer read here (their last readers moved into the members); `_support_columns` stays, re-exported
# to the select door.
from bindings.prep_stateless_words_unpack import _support_columns
from core.preprocessing_program import prep_program_stage as _stage
from x_prep.prep_stateless_native_run import OP_GATHER_COLS
from bindings.scaler_lifecycle_native_door import _entries
from bindings.x_prep_native_owner_door import xprep_storage, xprep_take, xprep_values, xprep_run_caps
from bindings.x_prep_native_owner_run import XprepCaps
from bindings.prep_stateless_route_unpack import stateless_route_context, stateless_entries
from bindings.prep_owner_route_unpack import prep_context_vendor_used, prep_context_numeric_mode_used
from core.entry_table import entry_ref_unresolved
from bindings.prep_support_native_pack import prep_support
from bindings.prep_normalizer_lifecycle_pack import normalizer_transform
from bindings.prep_normalizer_fit_pack import normalizer_fit
from bindings.public_lifecycle_owner_door import lifecycle_begin, lifecycle_end, lifecycle_complete, lifecycle_result
# lane sc-prep-1 (2026-11-28): the count-data transformers, kinds "sc_*" (dense and CSR X)
from bindings.prep_scprep_native_door import scprep_dispatch, scprep_csr_like
from providers.python.prep_binarizer_public_door import binarizer_public_fit, binarizer_public_transform
from providers.python.prep_poly_public_door import poly_public_fit, poly_public_transform
from providers.python.prep_quantile_public_door import quantile_public_fit, quantile_public_transform
from providers.python.prep_power_public_door import power_public_fit, power_public_transform
from providers.python.select_public_door import variance_public_fit, select_public_transform
from core.select_member import SELECT_KIND_VARIANCE, SELECT_KIND_KBEST
from bindings.py_error_raise import native_error_raise, ERR_ATTRIBUTE, ERR_IMPORT, ERR_PENDING, ERR_RUNTIME, ERR_TYPE
from bindings.py_scalars import builtin_types



def _kind(model: PythonObject, context: PythonObject) raises -> String:
    # The admitted class this model is (or subclasses), by its MRO.
    var b = builtin_types()
    var cls = py_type(model)
    if py_type(cls) is not b[].t_type:
        raise Error("TypeError: native preprocessing refuses Python metaclass hooks")
    var kinds = context["prep_stateless_kinds"]
    # An exact admitted class is the MRO's first row: one lookup, no MRO read
    # (pass2-prep-metrics; the same as `_kind_of` in prep_classify_native).
    var own = py_get(kinds, cls)
    if own is not None:
        return String(own)
    var mro = py_call(b[].t_type.__dict__["__mro__"].__get__, cls)
    for k in range(len(mro)):  # driver-loop: over the model class's MRO
        var kind = py_get(kinds, mro[k])
        if kind is not None:
            return String(kind)
    raise Error("TypeError: the native prep owner does not serve this class")


def _name(model: PythonObject) raises -> String:
    return String(py_type(model).__name__)


def _words(values: List[Int], context: PythonObject) raises -> PythonObject:
    # Index words as the float32 values `_Prog.put_list` packed (exact).
    var count = max(len(values), 1)
    var out = classical_typed(Python.tuple(count), "<f4", context["output_context"])
    var dest = _ptr(out)
    _ = out  # keep the Python object alive through the native call above
    for i in range(len(values)):  # driver-loop: over polynomial term table words
        dest[i] = Float32(values[i])
        _ = out  # keep the Python object alive through the native call above
    return out


# PolynomialFeatures' `_fit` and `_transform` (the term table, its program and the order='F' transpose) moved into the
# Prep member (core/prep_member.mojo kind 4, lane pyout-w4f-L6): its public door is
# providers/python/prep_poly_public_door.mojo. No other kind reached them (Binarizer and Normalizer moved before).


# Lane pyout-w5-L6: VarianceThreshold's fit (`_variance_fit`, with `_f64_input`) moved into the Select member
# (core/select_member.mojo `_fit_variance`, the same program and words); its public door is
# providers/python/select_public_door.mojo. `_col_stats` had no caller (deleted with them).


# Lane pyout-w4i-L6: `_support_columns` moved unchanged to bindings/prep_stateless_words_unpack.mojo (imported
# back), for the selector adapter.


def _select_keep(model: PythonObject, fields: PythonObject, values: PythonObject) raises -> List[Int]:
    """The fitted checks of a selector's transform and its kept columns."""
    if not py_contains(fields, "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + _name(model) + " instance is not fitted yet")
    var d = Int(py=values[4])
    var fitted = fields["n_features_in_"]
    if py_type(fitted) is not builtin_types()[].t_int or Int(py=fitted) != d:
        raise Error("mojolearn: X has " + String(d) + " features, " + _name(model) + " was fitted with " + String(py_call(builtin_types()[].t_str, fitted)))
    var keep = _support_columns(fields["_mask"])
    if len(keep) == 0:
        raise Error("mojolearn: no features were selected")
    return keep^


def _select_transform(model: PythonObject, values: PythonObject, context: PythonObject) raises -> PythonObject:
    """_SelectorMixin.transform: the fitted support's columns of X, by one
    gather_cols stage. The form of the other prep doors (their own context,
    no stateless route): the selection is made per call, as before."""
    var fields = py_fields(model)
    var keep = _select_keep(model, fields, values)
    return _select_gather(fields, values, _words(keep, context), len(keep), context)


def _select_gather(fields: PythonObject, values: PythonObject, columns: PythonObject, k: Int,
                   context: PythonObject) raises -> PythonObject:
    """The gather of `_select_transform` with the kept columns given as
    index words (`_words`): RFE passes the words it stored at fit
    (`_support_words_`), so a predict reads no support mask. The form of a
    caller that holds no estimator: the selection and the image's
    capabilities are read here, per call."""
    return _select_gather_run(_entries(fields["numeric_mode_"], context),
                              XprepCaps(False, entry_ref_unresolved(), False, False, False, False),
                              values, columns, k, context)


def _select_gather_run(entries: PythonObject, caps: XprepCaps, values: PythonObject, columns: PythonObject, k: Int,
                       context: PythonObject) raises -> PythonObject:
    """One gather_cols stage over `entries`, with the image's capabilities
    from the caller's route (`caps.held`) or read by the run."""
    var n = Int(py=values[3])
    var d = Int(py=values[4])
    var ko = n * d
    var out = ko + k
    var host = out + n * k
    if host > 2147483647:
        raise Error("ValueError: x_prep: the program exceeds the native Int32 indexing bound")
    var program = List[Int32]()
    _stage(program, OP_GATHER_COLS, n * k, 0, n, d, ko, k, out)
    var inputs = Python.list(Python.tuple(0, values), Python.tuple(ko, Python.tuple(0, columns, PythonObject(None), k, 1)))
    var arena = xprep_storage(host, context)
    xprep_run_caps(arena, host, 0, PythonObject(None), 0, program^, inputs, entries, context, caps)
    var result = xprep_take(arena[0], out, n, k, context["output_context"])
    _ = columns  # keep the Python object alive through the native call above
    _ = arena^
    return result


def _stateless_kinds(model: PythonObject, kind: String, operation: String, args: PythonObject, b: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    # `b`: the builtins the public door admitted for this call (read only by the count-data row at the end)
    var result = PythonObject(None)
    if operation == "get_support" and (kind == "variance_threshold" or kind == "selector"):
        result = prep_support(model, args[0], context)
    elif operation == "transform" and kind == "normalizer":
        result = normalizer_transform(model, args[0], context)
    elif (operation == "fit" or operation == "fit_transform") and kind == "normalizer":
        result = normalizer_fit(model, args[0], args[1], operation == "fit_transform", context)
    elif kind == "quantile" and (operation == "fit" or operation == "fit_transform" or operation == "transform"
                                 or operation == "inverse_transform"):
        # Lane pyout-w4g-L6: the public adapter over the Prep member (kind 5) on the view hold
        # (providers/python/prep_quantile_public_door.mojo); the door's quantile programs moved into the member.
        if operation == "transform" or operation == "inverse_transform":
            result = quantile_public_transform(model, args[0], context, operation == "inverse_transform")
        else:
            result = quantile_public_fit(model, args[0], context, operation == "fit_transform")
    elif kind == "power" and (operation == "fit" or operation == "fit_transform" or operation == "transform"
                              or operation == "inverse_transform"):
        # Lane pyout-w4g-L6: the public adapter over the Prep member (kind 6) on the view hold
        # (providers/python/prep_power_public_door.mojo); the door's power programs moved into the member.
        if operation == "transform" or operation == "inverse_transform":
            result = power_public_transform(model, args[0], context, operation == "inverse_transform")
        else:
            result = power_public_fit(model, args[0], context, operation == "fit_transform")
    elif kind == "binarizer" and (operation == "fit" or operation == "fit_transform" or operation == "transform"):
        # Lane pyout-w4d-L6: the public adapter over the Prep member (kind 2) on the view hold
        # (providers/python/prep_binarizer_public_door.mojo); the door's binarizer program moved into the member.
        if operation == "transform":
            result = binarizer_public_transform(model, args[0], context)
        else:
            result = binarizer_public_fit(model, args[0], context, operation == "fit_transform")
    elif kind == "polynomial" and (operation == "fit" or operation == "fit_transform" or operation == "transform"):
        # Lane pyout-w4f-L6: the public adapter over the Prep member (kind 4) on the view hold
        # (providers/python/prep_poly_public_door.mojo); the door's term table and program moved into the member.
        if operation == "transform":
            result = poly_public_transform(model, args[0], context)
        else:
            result = poly_public_fit(model, args[0], context, operation == "fit_transform")
    elif operation == "fit" or operation == "fit_transform" or operation == "transform":
        var mode = context["backend_fields"]["_DEFAULT_MODE"]
        if operation == "transform":
            var fields = py_fields(model)
            if not py_contains(fields, "n_features_in_"):
                raise Error("RuntimeError: mojolearn: this " + _name(model) + " instance is not fitted yet")
            mode = fields["numeric_mode_"]
        var entries = stateless_entries(model, mode, context)
        var values = xprep_values(args[0], entries, context)
        var selector = kind == "variance_threshold" or kind == "selector"
        # Lane pyout-w5-L6: the selectors' public adapter over the Select member (core/select_member.mojo) on the
        # view hold (providers/python/select_public_door.mojo); the door's `_variance_fit` and routed gather moved
        # into the member. The selection `entries` is the one X was admitted on (the door selected it twice).
        if operation == "transform":
            if not selector:
                raise Error("unknown native stateless prep operation")
            result = select_public_transform(model, SELECT_KIND_VARIANCE if kind == "variance_threshold"
                                             else SELECT_KIND_KBEST, values, entries, context)
        elif kind == "selector":
            raise Error("TypeError: this selector's fit is not a native stateless operation")
        else:
            if kind != "variance_threshold":
                raise Error("unknown native stateless prep operation")
            # fit_transform: the X converted for the fit is the transform's input.
            result = variance_public_fit(model, values, entries, context, operation == "fit_transform")
        _ = values^
        _ = entries
    elif operation == "numeric_mode_used":
        # `numeric_mode_used()` (lane mode-readback-2): the tier word of the
        # x_prep image of this estimator's device route (`context`, the
        # route's template the door resolved), the image `vendor_used` reads.
        # Every operation the Python classes send matches a branch above, and
        # the count-data kinds' public operations never reach this chain (the
        # door sends them to scprep_dispatch directly), so no existing
        # operation pays this test.
        result = prep_context_numeric_mode_used(model, context, b.str)
    elif kind.startswith("sc_"):
        # The count-data transformers' (kinds "sc_*", lane sc-prep-1) operations off the public data path, tested
        # after every operation of the kinds this door always had (lane perf-fix-12a, perf-audit-11 A3), so those
        # pay no "sc_" test. Equivalent to the former test in front of this chain: an "sc_*" kind matches none of
        # the branches above here (each names an operation of the public lifecycle, which sends an "sc_*" kind to
        # scprep_dispatch directly, or a kind of its own: variance_threshold, selector, normalizer, quantile, power).
        return scprep_dispatch(model, kind, operation, args, b, context)
    else:
        raise Error("unknown native stateless prep operation")
    return result


def prep_stateless_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = PythonObject(from_borrowed=args_ptr)
        var b = native_loaded_module("builtins")
        if py_type(call) is not b.tuple or len(call) != 4 or py_type(call[1]) is not b.str or py_type(call[2]) is not b.tuple:
            raise Error("TypeError: preprocessing requires its native operation argument envelope")
        var model = call[0]
        var operation = String(call[1])
        var args = call[2]
        # The template of the estimator's device route (resolved once per
        # estimator; a hit is one record read and one pointer compare). The
        # door reads no device and no process vendor.
        # get_support reads fitted metadata only: it runs on the
        # installation's template and reads no route, as before.
        var context = (prep_operation_context(call[3], False) if operation == "get_support"
                       else stateless_route_context(model, call[3], b))
        classical_connect_numpy(context)
        var kind = _kind(model, context)
        # Every public method except Normalizer's (its own lifecycle,
        # bindings/prep_normalizer_lifecycle.mojo) and get_support runs the
        # former `_mode` wrappers' lifecycle here (bindings/public_lifecycle_owner.mojo).
        var public = kind != "normalizer" and (operation == "fit" or operation == "fit_transform"
                                               or operation == "transform" or operation == "inverse_transform")
        if not public:
            if operation == "vendor_used":
                # `vendor_used()`: the image of this estimator's device
                # route, read back (metadata, no input, no lifecycle step;
                # tested only off the public data path).
                return prep_context_vendor_used(model, context, b.str).steal_data()
            return _stateless_kinds(model, kind, operation, args, b, context).steal_data()
        # the count-data transformers (kinds "sc_*") take a CSR X natively; their door checks a CSR X's shape
        # itself (the dense checks read a table)
        var count_data = kind.startswith("sc_")
        var x_checks = not (count_data and scprep_csr_like(args[0], b))
        var depth = lifecycle_begin(model, operation, args[0], x_checks, count_data, True, context)
        var result = PythonObject(None)
        try:
            # one "sc_" test per call (count_data above), not a second one inside the dispatch
            if count_data:
                result = scprep_dispatch(model, kind, operation, args, b, context)
            else:
                result = _stateless_kinds(model, kind, operation, args, b, context)
        finally:
            lifecycle_end(model, operation, depth)
        lifecycle_complete(model, operation, args[0], False, context)
        return lifecycle_result(model, operation, result, "", context).steal_data()
    except error:
        return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME)
