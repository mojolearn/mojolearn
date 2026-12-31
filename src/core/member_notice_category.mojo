# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WARNING CATEGORIES AND THE TEXTS NO NOTICE CODE CARRIES (lane w755, 2026-12-23; moved unchanged out of
core/member_notice_text.mojo): the category numbers a RESULT or a state's notice names, each category's Python class,
and the four texts an entry raises itself. A leaf: it imports nothing.

Why its own module: core/member_notice_text.mojo renders every notice CODE, so each new code edits it. The function
entries (optimize/, x_prep/, x_decomp/) and the archive entry want a category's number or one of these texts, never
the renderer; importing it for them put every library that holds one of them behind every new notice.

The header constants MOJOLEARN_NOTICE_CATEGORY_<NAME> are generated from this file by tools/ops/gen_member_schema.py
(`notice_lines`, `notice_category_words`) into capi/mojolearn_estimators.h. No state."""

#: A warning's Python class (`member_notice_category_name`): builtins.UserWarning, builtins.RuntimeWarning, and
#: scikit-learn's sklearn.exceptions.UndefinedMetricWarning (a UserWarning subclass in scikit-learn).
comptime MEMBER_NOTICE_CATEGORY_USER = 1
comptime MEMBER_NOTICE_CATEGORY_RUNTIME = 2
comptime MEMBER_NOTICE_CATEGORY_UNDEFINED_METRIC = 3
#: lane old-python-core r2 F1: scikit-learn's sklearn.exceptions.DataConversionWarning (a UserWarning subclass there;
#: the Python runtime's own class of that name without scikit-learn): a column-vector y raveled for a fit whose y is a
#: vector (core/member_state_ops.mojo `member_state_fit`; the old package's bindings/mojolearn/_sk_validate.py:447-455)
comptime MEMBER_NOTICE_CATEGORY_DATA_CONVERSION = 4
#: lane old-python-core r2 F1: builtins.DeprecationWarning (a `.npy` header's invalid escape sequence, the old
#: package's bindings/classical_archive_output_door.mojo:24-43; KernelDensity's size-1 array bandwidth)
comptime MEMBER_NOTICE_CATEGORY_DEPRECATION = 5
#: lane old-python-core r2 F9: numpy's ComplexWarning (numpy.exceptions.ComplexWarning, a RuntimeWarning subclass;
#: the Python runtime's own class of that name without it): complex values cast to real, the imaginary part discarded
#: (Prophet's complex ds / y: sequence/prophet_member_form.mojo; the old bindings/mojolearn/_x_sequence_prophet.py:243)
comptime MEMBER_NOTICE_CATEGORY_COMPLEX = 6
#: lane old-python-core r2 F9: the old package's mojolearn.NumericProfileSpeedWarning (a UserWarning subclass; the
#: Python runtime's class of that name): MEMBER_NOTICE_NUMERIC_SPEED (bindings/mojolearn/_numeric_profile.py:258)
comptime MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED = 7
#: lane deleted-api-audit: scikit-learn's sklearn.exceptions.FitFailedWarning (a RuntimeWarning subclass there; Python
#: raises scikit-learn's class when it is imported, else RuntimeWarning, as the old package's
#: bindings/msel_common_door.mojo:125-135 `msel_fit_failed_warn` did at e8b04101e1^; every other adapter names it
#: "FitFailedWarning"): a search or cross-validation whose numeric error_score kept going past failed fits
#: (model_selection/meta_admit_search.mojo `msel_some_fits_failed_words`'s warning)
comptime MEMBER_NOTICE_CATEGORY_FIT_FAILED = 8
#: lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): SciPy's scipy.optimize.OptimizeWarning (a
#: UserWarning subclass there; the adapter's own class of that name): minimize's unknown solver options and an initial
#: guess outside the bounds (scipy/optimize/_optimize.py:176-182 `_check_unknown_options`, :785 and :3553)
comptime MEMBER_NOTICE_CATEGORY_OPTIMIZE = 9
#: audit w656a (T9 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): SciPy's scipy.stats.ConstantInputWarning (a
#: RuntimeWarning subclass there, through DegenerateDataWarning: scipy/stats/_warnings_errors.py:4-18; SciPy's own
#: class when scipy.stats is imported, else the adapter's class of that name): pearsonr of a constant input
#: (scipy/stats/_stats_py.py:4712-4727; x_prep/stats_measures_entry.mojo `_pearsonr`, which writes the 10 itself)
comptime MEMBER_NOTICE_CATEGORY_CONSTANT_INPUT = 10
#: lane w805: SciPy's NearConstantInputWarning (the same base): pearsonr of an input whose deviations are lost in its mean's
#: rounding (x_prep/stats_measures_entry.mojo `_pearsonr`)
comptime MEMBER_NOTICE_CATEGORY_NEAR_CONSTANT_INPUT = 11
#: lane w805: SciPy's DegenerateDataWarning itself, the base of the two: stats.bootstrap's interval that cannot be calculated
#: (resample/fn_entry.mojo `_bootstrap`, by a bit of its result word)
comptime MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA = 12
#: lane w845: scikit-learn's sklearn.exceptions.EfficiencyWarning (a UserWarning subclass there; the adapter's own class of
#: that name without scikit-learn): neighbors.sort_graph_by_row_values of a graph not sorted by row values
comptime MEMBER_NOTICE_CATEGORY_EFFICIENCY = 13
#: lane w1048: builtins.FutureWarning (Python's own class; every other adapter names it "FutureWarning"): a parameter
#: value scikit-learn deprecates and still serves (criterion='friedman_mse' of the tree and forest regressors,
#: sklearn/tree/_classes.py DecisionTreeRegressor.__init__, scikit-learn 1.9.1)
comptime MEMBER_NOTICE_CATEGORY_FUTURE = 14
#: lane w1305: SciPy's scipy.sparse.linalg.MatrixRankWarning (a UserWarning subclass there; the adapter's own class of that name
#: without it): spsolve of a singular matrix (decomposition/sparse_direct_fn_entry.mojo)
comptime MEMBER_NOTICE_CATEGORY_MATRIX_RANK = 15
#: lane w1305, four more of SciPy's own, likewise: scipy.integrate.IntegrationWarning (quad, dblquad, tplquad and nquad whose error is
#: not what was asked: optimize/quad_fn_entry.mojo), scipy.integrate.ODEintWarning (odeint that stopped before the last time:
#: optimize/ivp_fn_entry.mojo), scipy.signal.BadCoefficients (signal/filters_fn_entry.mojo `_bad`) and
#: scipy.io.matlab.MatWriteWarning (savemat leaves a variable out: formats/io_entry.mojo); and scipy.io.wavfile.WavFileWarning (a
#: chunk that is not understood, a file that ends early: formats/io_wave.mojo)
comptime MEMBER_NOTICE_CATEGORY_INTEGRATION = 16
comptime MEMBER_NOTICE_CATEGORY_ODEINT = 17
comptime MEMBER_NOTICE_CATEGORY_BAD_COEFFICIENTS = 18
comptime MEMBER_NOTICE_CATEGORY_MAT_WRITE = 19
comptime MEMBER_NOTICE_CATEGORY_WAV_FILE = 20
#: lane w1332, two more, likewise: scipy.linalg.LinAlgWarning (a RuntimeWarning subclass there: solve and inv of an
#: ill-conditioned matrix, lu_factor's pivot of 0: x_decomp/fn_entry.mojo) and scipy.cluster.hierarchy.ClusterWarning (a
#: UserWarning subclass there: linkage of a square distance matrix taken for observations: hierarchy/linkage_fn_entry.mojo)
comptime MEMBER_NOTICE_CATEGORY_LINALG = 21
comptime MEMBER_NOTICE_CATEGORY_CLUSTER = 22
#: lane w1336: scikit-learn's sklearn.exceptions.ConvergenceWarning (a UserWarning subclass there; the adapter's own class of that
#: name without scikit-learn): a solver that max_iter ended
comptime MEMBER_NOTICE_CATEGORY_CONVERGENCE = 23

#: numpy's words when a complex array is cast to a real dtype (numpy/_core/src/multiarray/convert_datatype.c; the old
#: door bindings/prophet_buffers_pyapi_door.mojo:158 raised them through numpy's own astype), raised as
#: MEMBER_NOTICE_CATEGORY_COMPLEX
comptime MEMBER_NOTICE_COMPLEX_TEXT: StaticString = "Casting complex values to real discards the imaginary part"
#: lane old-python-core r2 F9: numpy's words for float() of a size-1 array of ndim > 0 (NumPy 1.25's deprecation; the
#: old bindings/host_kde_bandwidth_native_unpack.mojo:101), raised as MEMBER_NOTICE_CATEGORY_DEPRECATION by a fit whose
#: "scalar_from_size1" param was given one (core/member_state_ops.mojo `_size1_notices`)
comptime MEMBER_NOTICE_SIZE1_SCALAR_TEXT: StaticString = "Conversion of an array with ndim > 0 to a scalar is deprecated, and will error in future. Ensure you extract a single element from your array before performing this operation. (Deprecated NumPy 1.25.)"

#: scikit-learn's `column_or_1d(y, warn=True)` words (sklearn/utils/validation.py; the old package's
#: bindings/classical_warnings_unpack.mojo:11 COLUMN_WARNING), raised as MEMBER_NOTICE_CATEGORY_DATA_CONVERSION
comptime MEMBER_NOTICE_COLUMN_Y_TEXT: StaticString = "A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples, ), for example using ravel()."


def member_notice_category_name(category: Int) -> String:
    """The Python class name of a category ("" for an unknown one)."""
    if category == MEMBER_NOTICE_CATEGORY_USER:
        return String("UserWarning")
    if category == MEMBER_NOTICE_CATEGORY_RUNTIME:
        return String("RuntimeWarning")
    if category == MEMBER_NOTICE_CATEGORY_UNDEFINED_METRIC:
        return String("UndefinedMetricWarning")
    if category == MEMBER_NOTICE_CATEGORY_DATA_CONVERSION:
        return String("DataConversionWarning")
    if category == MEMBER_NOTICE_CATEGORY_DEPRECATION:
        return String("DeprecationWarning")
    if category == MEMBER_NOTICE_CATEGORY_COMPLEX:
        return String("ComplexWarning")
    if category == MEMBER_NOTICE_CATEGORY_NUMERIC_SPEED:
        return String("NumericProfileSpeedWarning")
    if category == MEMBER_NOTICE_CATEGORY_FIT_FAILED:
        return String("FitFailedWarning")
    if category == MEMBER_NOTICE_CATEGORY_OPTIMIZE:
        return String("OptimizeWarning")
    if category == MEMBER_NOTICE_CATEGORY_CONSTANT_INPUT:
        return String("ConstantInputWarning")
    if category == MEMBER_NOTICE_CATEGORY_NEAR_CONSTANT_INPUT:
        return String("NearConstantInputWarning")
    if category == MEMBER_NOTICE_CATEGORY_DEGENERATE_DATA:
        return String("DegenerateDataWarning")
    if category == MEMBER_NOTICE_CATEGORY_EFFICIENCY:
        return String("EfficiencyWarning")
    if category == MEMBER_NOTICE_CATEGORY_FUTURE:
        return String("FutureWarning")
    if category == MEMBER_NOTICE_CATEGORY_MATRIX_RANK:
        return String("MatrixRankWarning")
    if category == MEMBER_NOTICE_CATEGORY_INTEGRATION:
        return String("IntegrationWarning")
    if category == MEMBER_NOTICE_CATEGORY_ODEINT:
        return String("ODEintWarning")
    if category == MEMBER_NOTICE_CATEGORY_BAD_COEFFICIENTS:
        return String("BadCoefficients")
    if category == MEMBER_NOTICE_CATEGORY_MAT_WRITE:
        return String("MatWriteWarning")
    if category == MEMBER_NOTICE_CATEGORY_WAV_FILE:
        return String("WavFileWarning")
    if category == MEMBER_NOTICE_CATEGORY_LINALG:
        return String("LinAlgWarning")
    if category == MEMBER_NOTICE_CATEGORY_CLUSTER:
        return String("ClusterWarning")
    if category == MEMBER_NOTICE_CATEGORY_CONVERGENCE:
        return String("ConvergenceWarning")
    return String("")


def member_npy_escape_text(kind: Int, value: Int) -> String:
    """The DeprecationWarning of a `.npy` header literal's invalid escape (core/native_archive_unicode.mojo
    `warning_kind` / `warning_value`), in Python's words as the old door built them
    (bindings/classical_archive_output_door.mojo `archive_warning_pack`): kind 2 an octal escape above 0o377 (its three
    digits), else the escaped character. Once per warning of a load."""
    var message = String("invalid escape sequence '\\")
    if kind == 2:
        message = String("invalid octal escape sequence '\\")
        message += chr(48 + ((value >> 6) & 7))
        message += chr(48 + ((value >> 3) & 7))
        message += chr(48 + (value & 7))
    else:
        message += chr(value)
    message += "'"
    return message^
