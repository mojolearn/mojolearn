# SPDX-License-Identifier: Apache-2.0
# The native owner of the dictionary-learning family of
# python/mojolearn/_expansion_decomp.py: DictionaryLearning,
# MiniBatchDictionaryLearning, SparseCoder, SparsePCA, MiniBatchSparsePCA
# (fit, fit_transform, transform, inverse_transform) and the public
# `sparse_encode`. Each public operation is one call into dict_learning_c,
# which checks the parameters, converts the inputs once and runs the steps
# the Python shells ran (`_dict_learning`, `_sparse_encode`, the mini-batch
# loop, the SparsePCA ridge projection) over the typed kit (bindings/dict_learning_run.mojo):
# the same x_decomp entries with the same words in the same order, so the
# bits are unchanged. fit_transform keeps X (host and device copies) and the
# fitted matrices between its fit and transform steps: X is converted and
# uploaded once, and the dictionary, mean and components are not downloaded
# and re-uploaded between the two.
# The PACK half of the former `bindings/dict_learning_native.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/dict_learning_native_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr
from bindings.py_c_entry import c_entry_args
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_ATTRIBUTE, ERR_IMPORT, ERR_RUNTIME,
)
from std.memory import unsafe_memcpy
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_typed, classical_address
from bindings.decomp_public_lifecycle_unpack import decomp_public_begin, decomp_coder_width
from bindings.decomp_public_lifecycle_pack import decomp_public_finish
from x_decomp.decomp_public_lifecycle_run import decomp_public_method
from bindings.public_lifecycle_owner_door import lifecycle_end
from bindings.decomp_kit_native_door import (
    DecompDoor, DecompF32, decomp_int, decomp_float, decomp_seed, decomp_seed_word, decomp_mode,
    decomp_entries, decomp_entries_routed, decomp_kit_device_operation, decomp_kit_numeric_mode_used, decomp_input, decomp_shape, XD_SPARSE_ALGOS, decomp_kit_unpack, decomp_kit_publish,
    decomp_kit_out_shape, decomp_door_borrow, decomp_door_input, decomp_door_resident_hit,
    decomp_door_resident_input, decomp_door_resident_derived, decomp_door_resident_keep,
)
from bindings.dict_learning_run import (
    EncodeWords, Gram, DictWords, DictFit, MiniBatchWords, SpcaFit, dl_split_sign, dl_sparse_encode, dl_encode_run,
    dl_inverse_run, dl_dict_learning, dl_minibatch_fit, dl_spca_project, dl_spca_inverse, dl_spca_fit_run,
    dl_fit_components, dl_fit_split, dl_minibatch_iters, dl_coder_check_width,
)
from bindings.py_lists import py_list_f64
from std.python._cpython import GILReleased
from providers.python.member_xdecomp_boundary_door import dl_public_fit, dl_public_query, coder_public_fit, coder_public_query
from core.xdecomp_member import XDECOMP_KIND_DL, XDECOMP_KIND_MBDL, XDECOMP_KIND_SPCA
from bindings.dict_keys_unpack import (
    dict_keys,
    DICT_OPN_DL_FIT,
    DICT_OPN_DL_FIT_TRANSFORM,
    DICT_OPN_MBDL_FIT,
    DICT_OPN_MBDL_FIT_TRANSFORM,
    DICT_OPN_CODING_TRANSFORM,
    DICT_OPN_CODING_INVERSE,
    DICT_OPN_CODER_FIT,
    DICT_OPN_CODER_TRANSFORM,
    DICT_OPN_CODER_FIT_TRANSFORM,
    DICT_OPN_CODER_INVERSE,
    DICT_OPN_SPCA_FIT,
    DICT_OPN_SPCA_FIT_TRANSFORM,
    DICT_OPN_SPCA_TRANSFORM,
    DICT_OPN_SPCA_INVERSE,
    DICT_OPN_SPARSE_ENCODE,
    DICT_OPN_DEVICE_SET,
    DICT_OPN_VENDOR_USED, DICT_OPN_NUMERIC_MODE_USED,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item


from bindings.dict_learning_native_unpack import (
    DL_CALLBACK_WORDS,
    _check_algos,
    _dict_words,
    _encode_words,
    _fit_index,
    _is_a,
    _is_str,
    _matrix,
    sparse_encode_call,
)

#: The classes dict_learning_c's ladder raised before the B3 conversion (bindings/py_error_raise.mojo): a pending
#: caller exception restored; these; else ValueError.
comptime _DICT_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_ATTRIBUTE | ERR_IMPORT | ERR_RUNTIME


# ------------------------------------------------------------ the estimators
# TOMBSTONE-NOTE (lane typed-core-L5, wave 4g): `dictionary_learning_fit` and `minibatch_dictionary_fit` are gone:
# DictionaryLearning / MiniBatchDictionaryLearning fit and fit_transform are the public door's `dl_public_fit`
# over the decomposition member (providers/python/member_xdecomp_boundary_door.mojo); recoverable at e027d87d4c.


# TOMBSTONE-NOTE (lane typed-core-L5, wave 4h): `sparse_coder` (and its `_copy_out`) is gone: SparseCoder fit is
# `coder_public_fit`, transform / fit_transform / inverse_transform `coder_public_query` over the decomposition
# member with the dictionary lent in place (providers/python/member_xdecomp_boundary_door.mojo); recoverable at
# cfff2e2677.


# TOMBSTONE-NOTE (lane typed-core-L5, wave 4g): `sparse_pca_fit` is gone: SparsePCA / MiniBatchSparsePCA fit and
# fit_transform are `dl_public_fit` (XDECOMP_KIND_SPCA: the class picks the kind); recoverable at e027d87d4c.


def _dict_learning_dispatch(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var result = PythonObject(None)
    if operation == DICT_OPN_DL_FIT or operation == DICT_OPN_DL_FIT_TRANSFORM:
        result = dl_public_fit(model, args[0], XDECOMP_KIND_DL, operation == DICT_OPN_DL_FIT_TRANSFORM, context)
    elif operation == DICT_OPN_MBDL_FIT or operation == DICT_OPN_MBDL_FIT_TRANSFORM:
        result = dl_public_fit(model, args[0], XDECOMP_KIND_MBDL, operation == DICT_OPN_MBDL_FIT_TRANSFORM, context)
    elif operation == DICT_OPN_CODING_TRANSFORM or operation == DICT_OPN_CODING_INVERSE:
        result = dl_public_query(model, args[0], False, operation == DICT_OPN_CODING_INVERSE, context)
    elif operation == DICT_OPN_CODER_FIT or operation == DICT_OPN_CODER_TRANSFORM or operation == DICT_OPN_CODER_FIT_TRANSFORM or operation == DICT_OPN_CODER_INVERSE:
        if operation == DICT_OPN_CODER_FIT:
            result = coder_public_fit(model, args[0], context)
        else:
            result = coder_public_query(model, args[0], operation == DICT_OPN_CODER_INVERSE, context)
    elif operation == DICT_OPN_SPCA_FIT or operation == DICT_OPN_SPCA_FIT_TRANSFORM:
        result = dl_public_fit(model, args[0], XDECOMP_KIND_SPCA, operation == DICT_OPN_SPCA_FIT_TRANSFORM, context)
    elif operation == DICT_OPN_SPCA_TRANSFORM or operation == DICT_OPN_SPCA_INVERSE:
        result = dl_public_query(model, args[0], True, operation == DICT_OPN_SPCA_INVERSE, context)
    elif operation == DICT_OPN_SPARSE_ENCODE:
        result = sparse_encode_call(args, context)
    else:
        raise Error("unknown native dictionary learning operation")
    return result


def dict_learning_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(
            args_ptr, 4, "TypeError: dict_learning_native_call requires model, operation, arguments and connected context")
        var b = builtin_types()
        if py_type(call[1]) is not b[].t_str or py_type(call[2]) is not b[].t_tuple or py_type(call[3]) is not b[].t_dict:
            raise Error("TypeError: native dictionary learning requires an operation, an argument tuple and its context")
        var model = call[0]
        var nk = dict_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        classical_connect_numpy(context)
        if operation == DICT_OPN_CODER_TRANSFORM or operation == DICT_OPN_CODER_FIT_TRANSFORM:
            decomp_coder_width(model, args, context)
        # The public method's name comes from the decomposition table, which
        # still reads the name (the decomp family's own conversion owns it).
        var method = decomp_public_method(String(py=call[1]))
        var coder = (operation == DICT_OPN_CODER_FIT or operation == DICT_OPN_CODER_TRANSFORM
                     or operation == DICT_OPN_CODER_FIT_TRANSFORM or operation == DICT_OPN_CODER_INVERSE)
        var depth = decomp_public_begin(model, method, args, True, not coder, context)
        var result = PythonObject(None)
        try:
            if operation >= DICT_OPN_DEVICE_SET:
                # device_set, vendor_used and (lane mode-readback-2)
                # numeric_mode_used are the three highest codes: one compare
                # for every other operation (it was two).
                if operation == DICT_OPN_NUMERIC_MODE_USED:
                    result = decomp_kit_numeric_mode_used(model, context)
                else:
                    result = decomp_kit_device_operation(model, operation == DICT_OPN_DEVICE_SET, args, context)
            else:
                result = _dict_learning_dispatch(model, operation, args, context)
        finally:
            lifecycle_end(model, method, depth)
        result = decomp_public_finish(model, method, args, result, "", context)
        return result.steal_data()
    except error:
        return native_error_raise(error, _DICT_ERRORS)
