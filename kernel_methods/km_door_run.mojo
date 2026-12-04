# SPDX-License-Identifier: Apache-2.0
"""RUN of the kernel methods (KernelRidge, Nystroem, RBFSampler): every decision of the public door as typed Mojo
(docs/plans/TYPED_CORE.md; lane typed-core-L5, 2026-12-04). Imports no Python.

The door (bindings/kernel_methods_native_door.mojo, UNPACK bindings/kernel_methods_boundary_unpack.mojo and
providers/python/kernel_public_lifecycle_pyapi_{unpack,pack}.mojo) reads the Python objects and calls these with
typed words; the native members (kernel_methods/kernel_ridge_member.mojo, kernel_methods/kernel_approx_member.mojo)
and the device fold checks (kernel_methods/estimator.mojo `krr_chi2_fold_check`, `nys_chi2_fold_check`) call the SAME
functions, where each wrote its own copy before. Every body is the expression the old sites wrote, so no value, route
or wording changes.

    km_op_fitting / km_op_method / km_op_krr_query / km_op_krr_device_x / km_op_rbf / km_op_ignored_target
                                            what an operation code of bindings/operation_names_km.mojo is
    km_feature_check(depth, precomputed)    whether the public envelope checks the feature names
    km_kernel_code(name, where, precomputed) the kernel name's code, or the refusal
    km_is_chi2(kernel)                      the chi2 kernels (x >= 0 input)
    km_gamma_default(kernel, n_features)    gamma=None
    km_gamma_is_scale(word)                 RBFSampler's gamma='scale'
    km_chi2_scan(kernel, count)             whether X's minimum is read for the chi2 refusal
    km_check_nonnegative(minimum, where)    the chi2 refusal of a negative minimum
    km_chi2_refuse(where)                   its words (kernel_methods/km_chi2_refusal.mojo, imported by the device
                                            fold checks, which find the negative on the device)
    km_check_precomputed(kernel, n, d, where) kernel='precomputed' needs a square X
    km_check_target_rank(rank, where)       y is 1-D or 2-D
    km_check_targets(rows, n, targets_ok, where) y's rows match X's
    km_check_features(d, fitted, where)     the fitted feature count
    km_check_components(q, where)           n_components is positive
    km_components_clamp(q, n)               n_components above the rows becomes the rows
    km_check_scale_gamma(flags, cells)      gamma='scale': the module computes the exact limbs, X has a cell
    km_check_scale_cells(cells)             X has a cell
    km_krr_fit_gather / km_krr_predict_gather a device fold this route cannot take: the door gathers host rows
    km_krr_fit_scan / km_krr_predict_scan   whether the door tests X's finite words (the entry answers no status word)
    km_pointer_operation(described, pointer, flags) whether the KernelRidge request is the pointer operation
    km_krr_predict_operation(pointer_operation) its operation code
    km_nys_joint_described(transform, flags) the provider's one fit-and-transform Nystroem entry
    km_nys_fit_operation(joint, described, flags) the Nystroem fit's operation code
    km_refusal_device / km_refusal_native_kind / km_refusal_input_nonfinite / km_refusal_message
                                            the public envelope's rewrite of a refused operation's text
"""
from bindings.operation_names_km import (
    KM_OPN_FAMILY_KM_KRR_FIT, KM_OPN_FAMILY_KM_KRR_PREDICT, KM_OPN_FAMILY_KM_KRR_SCORE, KM_OPN_FAMILY_KM_NYS_FIT,
    KM_OPN_FAMILY_KM_NYS_FIT_TRANSFORM, KM_OPN_FAMILY_KM_RBF_FIT, KM_OPN_FAMILY_KM_RBF_FIT_TRANSFORM,
    KM_OPN_FAMILY_KM_RBF_TRANSFORM,
)
from kernel_methods.km_chi2_refusal import km_chi2_refuse
from kernel_methods.native_call_run import (
    KM_OP_KRR_PREDICT, KM_OP_KRR_PREDICT_PTR, KM_OP_NYS_FIT, KM_OP_NYS_FIT_PTR, KM_OP_NYS_FIT_TRANSFORM_PTR,
)

#: The kernel codes the door and the members read (kernel_methods/checks/kernel_matrix.mojo `KM_KERNEL_*`: the same
#: numbers; that file imports the device modules, so the door side keeps its own names here).
comptime KM_KERNEL_PRECOMPUTED = 4
comptime KM_KERNEL_CHI2 = 7
comptime KM_KERNEL_ADDITIVE_CHI2 = 8
#: The provider's flag word (kernel_method_metadata(native, 14)): the KernelRidge pointer entries; the Nystroem
#: pointer fit; the Nystroem fit-and-transform entry (with the pointer fit); RBFSampler's resident
#: fit-and-transform (operation 17, KM_FAST_RBF_RESIDENT builds only; lane typed-core-L2, wave 4b).
comptime KM_FLAG_KRR_POINTER = 1
comptime KM_FLAG_NYS_POINTER = 2
comptime KM_FLAG_NYS_JOINT = 6
comptime KM_FLAG_RBF_JOINT = 8
#: The py2mojo linear flags' scale_gamma_limbs bit.
comptime KM_FLAG_SCALE_GAMMA = 1

#: A pending Python exception's class, as the envelope's UNPACK names it (`km_refusal_message`).
comptime KM_PENDING_NONE = 0
comptime KM_PENDING_EXCEPTION = 1
comptime KM_PENDING_VALUE = 2
comptime KM_PENDING_ZERO_DIVISION = 3
comptime KM_PENDING_OTHER = 4


# ---------------------------------------------------------------- operations


@always_inline
def km_op_fitting(operation: Int) -> Bool:
    return (operation == KM_OPN_FAMILY_KM_KRR_FIT or operation == KM_OPN_FAMILY_KM_NYS_FIT
            or operation == KM_OPN_FAMILY_KM_RBF_FIT or operation == KM_OPN_FAMILY_KM_NYS_FIT_TRANSFORM
            or operation == KM_OPN_FAMILY_KM_RBF_FIT_TRANSFORM)


def km_op_method(operation: Int) -> String:
    """The public method an operation serves, for the not-fitted text (a static literal)."""
    if operation == KM_OPN_FAMILY_KM_NYS_FIT_TRANSFORM or operation == KM_OPN_FAMILY_KM_RBF_FIT_TRANSFORM:
        return "fit_transform"
    if (operation == KM_OPN_FAMILY_KM_KRR_FIT or operation == KM_OPN_FAMILY_KM_NYS_FIT
            or operation == KM_OPN_FAMILY_KM_RBF_FIT):
        return "fit"
    if operation == KM_OPN_FAMILY_KM_KRR_PREDICT:
        return "predict"
    if operation == KM_OPN_FAMILY_KM_KRR_SCORE:
        return "score"
    return "transform"


@always_inline
def km_op_krr_query(operation: Int) -> Bool:
    return operation == KM_OPN_FAMILY_KM_KRR_PREDICT or operation == KM_OPN_FAMILY_KM_KRR_SCORE


@always_inline
def km_op_krr_device_x(operation: Int) -> Bool:
    """KernelRidge fit, predict and score take a device-rows X (a cross-validation fold)."""
    return km_op_krr_query(operation) or operation == KM_OPN_FAMILY_KM_KRR_FIT


@always_inline
def km_op_rbf(operation: Int) -> Bool:
    return operation >= KM_OPN_FAMILY_KM_RBF_FIT and operation <= KM_OPN_FAMILY_KM_RBF_TRANSFORM


@always_inline
def km_op_ignored_target(operation: Int) -> Bool:
    """A fit that takes no y (Nystroem, RBFSampler) still checks the y it is given."""
    return km_op_fitting(operation) and not (operation >= KM_OPN_FAMILY_KM_KRR_FIT
                                             and operation <= KM_OPN_FAMILY_KM_KRR_SCORE)


@always_inline
def km_feature_check(depth: Int, precomputed: Bool) -> Bool:
    """The outermost call of a model whose kernel is not 'precomputed' checks X's feature names."""
    return depth == 0 and not precomputed


# ---------------------------------------------------------------- parameters


def km_kernel_code(name: String, where: String, precomputed: Bool) raises -> Int:
    """The code of a kernel name; 'precomputed' only where the estimator takes it (KernelRidge)."""
    if name == "precomputed":
        if precomputed:
            return KM_KERNEL_PRECOMPUTED
        raise Error("mojolearn " + where + ": kernel='precomputed' is refused by name; the "
                    + "lane forms the kernel matrix on the device and takes no matrix "
                    + "from the caller (kernel_methods/NOT_IMPLEMENTED.tsv)")
    if name == "linear":
        return 0
    if name == "poly" or name == "polynomial":
        return 1
    if name == "rbf":
        return 2
    if name == "sigmoid":
        return 3
    if name == "laplacian":
        return 5
    if name == "cosine":
        return 6
    if name == "chi2":
        return 7
    if name == "additive_chi2":
        return 8
    raise Error("mojolearn " + where + ": kernel must be a supported kernel name, got " + name)


@always_inline
def km_is_chi2(kernel: Int) -> Bool:
    return kernel == KM_KERNEL_CHI2 or kernel == KM_KERNEL_ADDITIVE_CHI2


@always_inline
def km_gamma_default(kernel: Int, n_features: Int) -> Float64:
    """`kernel_methods._gamma_for`: gamma=None is 1 / n_features (1.0 for chi2)."""
    return 1.0 if kernel == KM_KERNEL_CHI2 else 1.0 / Float64(n_features)


@always_inline
def km_gamma_is_scale(word: String) -> Bool:
    return word == "scale"


@always_inline
def km_chi2_scan(kernel: Int, count: Int) -> Bool:
    """scikit-learn's chi2 kernels refuse negative input: X's minimum is read for a chi2 kernel and a non-empty X."""
    return km_is_chi2(kernel) and count > 0


def km_check_nonnegative(minimum: Float64, where: String) raises:
    if minimum < 0.0:
        km_chi2_refuse(where)


def km_check_precomputed(kernel: Int, n: Int, d: Int, where: String) raises:
    if kernel == KM_KERNEL_PRECOMPUTED and d != n:
        raise Error("mojolearn " + where + ": kernel='precomputed' needs the square "
                    + "n x n kernel matrix as X, got " + String(n) + " x " + String(d))


def km_check_target_rank(rank: Int, where: String) raises:
    if rank != 1 and rank != 2:
        raise Error("mojolearn " + where + ": y must be 1-D or 2-D, got " + String(rank) + "-D")


def km_check_targets(rows: Int, n: Int, targets_ok: Bool, where: String) raises:
    if rows != n or not targets_ok:
        raise Error("mojolearn " + where + ": y has " + String(rows) + " rows, X has " + String(n))


def km_check_features(d: Int, fitted: Int, where: String) raises:
    if d != fitted:
        raise Error("mojolearn " + where + ": X has " + String(d) + " features, the fit had " + String(fitted))


def km_check_components(q: Int, where: String) raises:
    if q < 1:
        raise Error("mojolearn " + where + ": n_components must be positive, got " + String(q))


@always_inline
def km_components_clamp(q: Int, n: Int) -> Int:
    """scikit-learn's rule: n_components above the rows becomes the rows (the caller warns when it changed)."""
    return n if q > n else q


def km_check_scale_cells(cells: Int) raises:
    if cells == 0:
        raise Error("gamma='scale' needs at least one cell of X")


def km_check_scale_gamma(flags: Int, cells: Int) raises:
    """gamma='scale' before any buffer: the module must compute the exact limbs, and X must hold at least one cell."""
    if (flags & KM_FLAG_SCALE_GAMMA) == 0:
        raise Error("RuntimeError: mojolearn: this binding has no scale_gamma_limbs (an older binary or a "
                    + "-D MOJOLEARN_PY2MOJO_linear_OFF build); rebuild it")
    km_check_scale_cells(cells)


# ---------------------------------------------------------------- routes


@always_inline
def km_krr_fit_gather(fold_active: Bool, kernel: Int, pointer: Bool) -> Bool:
    """A device fold the KernelRidge fit cannot take on this route (a chi2 kernel, whose sign test reads host words;
    kernel='precomputed'; a route without the pointer entry): the door gathers the fold's host rows."""
    return fold_active and (km_is_chi2(kernel) or kernel == KM_KERNEL_PRECOMPUTED or not pointer)


@always_inline
def km_krr_predict_gather(kernel: Int, pointer: Bool) -> Bool:
    """The predict's `km_krr_fit_gather` (read only for a device fold)."""
    return km_is_chi2(kernel) or not pointer


@always_inline
def km_krr_fit_scan(pointer: Bool) -> Bool:
    """The list entry and the provider route return no status word: the door tests X."""
    return not pointer


@always_inline
def km_krr_predict_scan(described: Bool, pointer: Bool) -> Bool:
    return described or not pointer


@always_inline
def km_pointer_operation(described: Bool, pointer: Bool, flags: Int) -> Bool:
    """The provider route's flag word names the KernelRidge pointer operations; a module without the provider
    takes them where it registers the pointer entry."""
    if described:
        return (flags & KM_FLAG_KRR_POINTER) != 0
    return pointer


@always_inline
def km_krr_predict_operation(pointer_operation: Bool) -> Int:
    return KM_OP_KRR_PREDICT_PTR if pointer_operation else KM_OP_KRR_PREDICT


@always_inline
def km_nys_joint_described(transform: Bool, flags: Int) -> Bool:
    return transform and (flags & KM_FLAG_NYS_JOINT) == KM_FLAG_NYS_JOINT


@always_inline
def km_nys_fit_operation(joint: Bool, described: Bool, flags: Int) -> Int:
    if joint:
        return KM_OP_NYS_FIT_TRANSFORM_PTR
    if described and (flags & KM_FLAG_NYS_POINTER) != 0:
        return KM_OP_NYS_FIT_PTR
    return KM_OP_NYS_FIT


# ---------------------------------------------------------------- the envelope's refusal text (error path only)


def km_refusal_device(text: String) -> Bool:
    """A device error keeps its own text."""
    for fault in ["device_context", "CUDA", "HIP", "hipError", "Metal", "MTL"]:  # small-loop(fixed prior device-error spellings)
        if text.find(fault) >= 0:
            return True
    return False


def km_refusal_native_kind(text: String) -> String:
    """The class prefix a native refusal carries ("" for none)."""
    for label in ["ValueError", "TypeError", "ZeroDivisionError", "OverflowError", "NotImplementedError", "ImportError", "IndexError", "AttributeError", "RuntimeError", "InterruptedError", "NotFittedError", "DataConversionWarning", "HostInferenceWarning"]:  # small-loop(native boundary exception prefixes)
        if text.startswith(label + ":"):
            return label
    return ""


@always_inline
def km_refusal_input_nonfinite(text: String) -> Bool:
    return text.startswith("Input ") and text.find(" contains NaN or infinity (") >= 0


def km_refusal_message(text: String, pending_kind: Int, native_kind: String, fitting: Bool, nested: Bool, rows: Int,
                       columns: Int, name: String) -> String:
    """The scikit-learn wording of a refused fit or apply ("" keeps the error as it is): a non-finite input, or a fit
    on one sample or one feature. `pending_kind` names the pending Python exception's class (KM_PENDING_*; NONE for a
    native refusal, whose class prefix is `native_kind`)."""
    var pending = pending_kind != KM_PENDING_NONE
    var native_untyped = not pending and native_kind.byte_length() == 0
    var message = String("")
    if not nested and (pending_kind == KM_PENDING_EXCEPTION or native_untyped):
        for spelling in ["NaN", "infinity", "Infinity", "infinite", "Infinite", "nonfinite", "non-finite", "not finite", "requires finite", "must be finite"]:  # small-loop(fixed prior nonfinite spellings)
            if text.find(spelling) >= 0:
                message = (String("Input") if fitting else String("Input X")) + " contains NaN or infinity (" + name + ": " + text + ")"
                break
    if message.byte_length() == 0 and fitting and not nested:
        var value_error = pending_kind == KM_PENDING_VALUE or native_untyped or native_kind == "ValueError"
        if rows == 1 and (value_error or pending_kind == KM_PENDING_EXCEPTION or pending_kind == KM_PENDING_ZERO_DIVISION
                          or native_kind == "ZeroDivisionError"):
            message = name + " cannot be fit on n_samples=1: " + text
        elif columns == 1 and value_error:
            message = name + " cannot be fit on n_features=1: " + text
    return message
