# SPDX-License-Identifier: Apache-2.0
"""THE PYTHON ADAPTER'S RUNTIME over libmojolearn_core (capi/mojolearn_core.h, ABI 11; lanes A-PYTHON, A3-PYTHON,
W2-GEN, 2026-12-06).

The only hand-written Python of `mojolearn_capi` besides __init__.py. Nothing here names an estimator, a parameter, a
default, a choice or an attribute's storage: estimators are made BY NAME from named values
(mojolearn_estimator_new_with_handles: the core's defaults, checks, refusal texts and stages), fitted and called by the
operation words the core gives for each method (read once at import), and their attributes read BY NAME. The classes
and functions that call this file are generated from capi/mojolearn_api.json
(tools/ops/adapter_templates/python_template.py). ctypes only: no compiled extension, no NumPy required (NumPy is used
when it is importable, for zero-copy outputs and the conversions below), no SciPy.

THE RUNTIME'S DUTIES (capi/README.md "ADDING A LANGUAGE"):
  1. load and check: `_load` opens the Mojo runtime libraries, then the core library of the chosen column, declares
     every C entry ONCE (argtypes / restype resolved at import, never per call) and refuses a library of another C API
     version or estimator schema in words;
  2. values: a Python value becomes one named value (`_pack`), packed once per call;
  3. arrays in and out BY POINTER (`_matrix_in`, `_vector_in`, `_empty`): the copy rule is stated there;
  4. errors: a nonzero return raises the Python exception the core's class word names, with the core's text;
  5. lifetime: the core owns the state; an estimator holds its handle, freed once by its finalizer or by close().

Cost per public call (the hot path is this glue; nothing here loops over rows or elements):
  fit             member_fit (+ member_outputs before it for fit_predict / fit_transform, asked with
                  MOJOLEARN_SIZE_FIT_OUTPUT; + the notice reads when the kind has MOJOLEARN_CAN_NOTICES; + 2 reads of
                  classes_ after a fit on TEXT labels; when a parameter was set as an attribute since the last fit:
                  one estimator_set_params + capabilities on the same state, and only where the core cannot carry a
                  fitted state into the values, before a full fit, a new state instead (new_with_handles +
                  capabilities twice, the old one freed))
  set_params      estimator_set_params + capabilities; on a fitted state whose fit the core cannot carry into the
                  values (or a grid value): one scratch state made from the values and freed (new_with_handles +
                  capabilities + free), so a bad value is raised now
  predict / transform / predict_proba / any rows method: member_outputs, then member_call (member_call_named when a
                  keyword is given)
  score           member_call
  a method whose output is a RESULT (get_feature_names_out, split, get_n_splits, radius_neighbors, a grid's
                  iteration): member_call_named, then per output field result_shape + 2 result_get, then result_free
                  (+ the notice reads when the kind has MOJOLEARN_CAN_NOTICES)
  a fitted attribute: 2 calls (size, copy) at its first read after a fit (+ attribute_shape for an attribute whose
                  rank a setting decides); later reads are a plain instance-dict hit
  numeric_mode_used / vendor_used: member_used; save: model_save twice (size, copy); load: model_load + capabilities
                  + estimator_class twice (the file's class, checked)
  a handle-valued attribute (best_estimator_, kernel_, estimators_): estimator_result + result_get per field + result
                  free, then per handle estimator_class twice + capabilities, at its first read after a fit
  a method that answers a result object (STL's fit: DecomposeResult): its call, then one attribute read per field
Parameters are sent at construction (mojolearn_estimator_new_with_handles) and by set_params, never re-sent per fit:
the header keeps them with the state.
"""

import builtins
import collections
import collections.abc
import ctypes
import datetime as _datetime
import json as _json
import os
import re
import struct as _struct
import sys
import threading
import warnings
import weakref
from ctypes import POINTER, byref, c_char_p, c_double, c_int64, c_void_p

from . import _generated_constants as _K

try:  # optional: zero-copy outputs as numpy arrays and one-copy conversions of foreign inputs
    import numpy as _np
except ImportError:  # pragma: no cover - exercised by the no-numpy tests through monkeypatching
    _np = None

# ---- the header's words this runtime uses (capi/mojolearn_core.h). The ABI version check at import refuses a library
# of any other layout, so these cannot drift silently; the words the manifest carries (value kinds, inputs, outputs,
# roles, list words) are generated into _generated_constants.py.

DTYPE_F32, DTYPE_F64, DTYPE_I32, DTYPE_I64, DTYPE_U8, DTYPE_TEXT = 0, 1, 2, 3, 4, 5
# ABI 11 (lane W2-CAPI; THE ONE dtype table of audit-p3-n-prophet): 8 is reserved and never used
DTYPE_BF16, DTYPE_U32, DTYPE_I8, DTYPE_C64, DTYPE_C128 = 7, 9, 10, 11, 12
DTYPE_ESTIMATOR, DTYPE_NONE, DTYPE_DATETIME_NS = 13, 14, 15
#: the C API version this hand-written runtime speaks (capi/mojolearn_core.h MOJOLEARN_CORE_ABI_VERSION): it declares
#: the ABI 11 entries (mojolearn_estimator_class) and words (the LENT flag, the new dtypes), so a package generated
#: from an older manifest or a library of another version is refused at import, in words. ABI 12 (lane CORE-VERIFY):
#: the core verify's entries (mojolearn_verify_run / _coverage, read by the generated `verify()`)
#: ABI 13 (lane wire-core, wave 1): the array block, the dst block and new-state outputs of
#: mojolearn_member_call_named (signature unchanged), MOJOLEARN_VALUE_TENSORS 10 taken, MOJOLEARN_VALUE_BYTES 15
#: ABI 14 (lane wire5-gen, docs/plans/WIRE_MOVE_CONTRACT.md): the move lanes' entries (state blob, one-call
#: construction, presented forms, device word, param names, method for flags) and words (strided arrays, y as given,
#: the TREE value); this runtime lays values out and calls them, and decides nothing they decide
RUNTIME_ABI = 14
#: ABI 13 (wire-core contract A3.1): or-ed into an array's dtype word: the core writes it in place
ARRAY_INOUT = 512
# ABI 14: the move lanes' header words, as the manifest carries them (capi/mojolearn_api.json "core_words")
_W = dict({"CLASSES_GIVEN": -2, "LAYOUT_Y_MATRIX": 4096, "LAYOUT_STRIDED": 2048, "DTYPE_F16": 6, "DTYPE_BOOL": 16,
           "DTYPE_I16": 17, "DTYPE_U16": 18, "DTYPE_U64": 19, "DTYPE_DATETIME": 20, "STRIDED_SWAP": 1,
           "VALUE_STRIDED": 64, "VALUE_TREE": 16, "TREE_LIST": 20, "TREE_TUPLE": 21, "TREE_DICT": 22, "TREE_ARRAY": 23,
           "CALL_FORM_DST": 0, "CALL_FORM_RESULT": 1, "PRESENT_ARRAY": 0, "PRESENT_SCALAR": 1, "PRESENT_TEXTS": 2,
           "PRESENT_BOOL": 3, "PRESENT_LIST": 4, "PRESENT_NONE": 5, "PRESENT_STATE": 6, "PRESENT_STATES": 7,
           "PRESENT_OPTIONAL": 8, "RESULT_FORM_VALUE": 0, "RESULT_FORM_FIELDS": 1, "RESULT_FORM_STATE": 2,
           "RESULT_FORM_STATES": 3, "RESULT_FORM_NAMED_STATES": 4, "NESTING_LIST": 1, "NESTING_TUPLE": 2,
           "NONE_NAN_BITS": 0x7FF800004E4F4E45}, **getattr(_K, "CORE_WORDS", {}))
CLASSES_GIVEN = _W["CLASSES_GIVEN"]
LAYOUT_Y_MATRIX = _W["LAYOUT_Y_MATRIX"]
LAYOUT_STRIDED = _W["LAYOUT_STRIDED"]
VALUE_STRIDED = _W["VALUE_STRIDED"]
#: leftovers3 W-LO9: a None inside NUMBERS / a DICT number is this NaN (a caller's own NaN stays a plain NaN)
_NONE_NAN = _struct.unpack("<d", _struct.pack("<Q", _W["NONE_NAN_BITS"]))[0]
LAYOUT_COLUMN_MAJOR = 256
LAYOUT_SPARSE = 1024
SPARSE_CSR, SPARSE_CSC, SPARSE_COO = 1, 2, 3
SPARSE_CANONICAL = 2
CLASSES_LABELS = -1
OP_FIT = 3
OP_SCORE = 7
OP_TRANSFORM = 9
OP_PARTIAL_FIT = 11
# ABI 10 (decision (e)): or-ed into mojolearn_member_outputs' flags for a fit output's sizing ask
SIZE_FIT_OUTPUT = 281474976710656
BLOCK_BY_INDEX = 1
IMPORT_DONE = 2
CAN_EXPORT = 1024
CAN_NOTICES = 134217728
GIL_FREE = 268435456
OUTPUT_KIND_SCALAR = 0
OUTPUT_KIND_ARRAY = 1
RANK_MAX = 8
DEVICE_GPU = 0
DEVICE_CPU = 1
DEVICE_DEFAULT = 2
MODE_FAST = 0
_VENDORS = ("cpu", "metal", "cuda", "hip")

_VALUE = _K.VALUE_KINDS
_IN = _K.INPUTS
_OUT = _K.OUTPUTS
_ROLE = _K.ROLES
# ABI 11 value kinds and the LENT flag (read with their header numbers as defaults, so an older manifest still loads
# far enough to be refused in words by the version check)
_DATETIMES_KIND = _VALUE.get("datetimes", 13)
_CALLABLE_KIND = _VALUE.get("callable", 14)
# ABI 13 (wire-core contract A3.3): a list of session tensor ids (integers[i] the count, handles[i] the ids) and a list
# of byte strings that may hold NUL bytes (integers[i] the count, texts[i] the bytes back to back, handles[i] their
# int64 lengths)
_TENSORS_KIND = _VALUE.get("tensors", 10)
_BYTES_KIND = _VALUE.get("bytes", 15)
VALUE_LENT = getattr(_K, "VALUE_FLAGS", {}).get("lent", 256)
# capi/mojolearn_core.h MOJOLEARN_LENT_MIN_ELEMENTS (core/member_lent.mojo LENT_MIN_ELEMENTS): the smallest array the
# core takes as a view; a smaller one is copied
LENT_MIN_ELEMENTS = 64

# element size and the numpy / buffer forms of each dtype word. BF16 has no numpy dtype: its elements travel as their
# raw 16-bit words (uint16), never converted here (a conversion would be computation)
_ITEM = {DTYPE_F32: 4, DTYPE_F64: 8, DTYPE_I32: 4, DTYPE_I64: 8, DTYPE_U8: 1, DTYPE_BF16: 2, DTYPE_U32: 4, DTYPE_I8: 1,
         DTYPE_C64: 8, DTYPE_C128: 16, DTYPE_DATETIME_NS: 8}
_TYPESTR = {DTYPE_F32: "<f4", DTYPE_F64: "<f8", DTYPE_I32: "<i4", DTYPE_I64: "<i8", DTYPE_U8: "|u1", DTYPE_BF16: "<u2",
            DTYPE_U32: "<u4", DTYPE_I8: "|i1", DTYPE_C64: "<c8", DTYPE_C128: "<c16"}
# (no memoryview format for the complex words: without numpy a complex output is its (re, im) pairs, `_empty`)
_FORMAT = {DTYPE_F32: "f", DTYPE_F64: "d", DTYPE_I32: "i", DTYPE_I64: "q", DTYPE_U8: "B", DTYPE_BF16: "H",
           DTYPE_U32: "I", DTYPE_I8: "b"}
# an __array_interface__ typestr (native little-endian forms) -> the core's dtype word: the four core reals (the X /
# y / weights rule), and every dtype a function array, an output dst or a given X may carry
_TYPECODE = {"<f4": DTYPE_F32, "<f8": DTYPE_F64, "<i4": DTYPE_I32, "<i8": DTYPE_I64}
_ANY_TYPECODE = dict(_TYPECODE, **{"|u1": DTYPE_U8, "<u4": DTYPE_U32, "|i1": DTYPE_I8, "<c8": DTYPE_C64,
                                   "<c16": DTYPE_C128})
if sys.byteorder == "big":  # pragma: no cover - the core's buffers are host order; numpy writes ">" on such a host
    _TYPECODE = {k.replace("<", ">"): v for k, v in _TYPECODE.items()}
    _ANY_TYPECODE = {k.replace("<", ">"): v for k, v in _ANY_TYPECODE.items()}
    _TYPESTR = {k: v.replace("<", ">") for k, v in _TYPESTR.items()}
# a buffer-protocol format (struct syntax, native) -> the core's dtype word; checked against the item size
_BUFFER_CODE = {"f": DTYPE_F32, "d": DTYPE_F64, "i": DTYPE_I32, "l": None, "q": DTYPE_I64, "B": DTYPE_U8,
                "I": DTYPE_U32, "b": DTYPE_I8, "Zf": DTYPE_C64, "Zd": DTYPE_C128}

# ---- library loading


class LibraryError(ImportError):
    """The core library could not be loaded, or is not the one this package was generated for."""


def _load_error(why):
    return LibraryError(
        "mojolearn_capi: %s. Set MOJOLEARN_LIB_DIR (the directory of libmojolearn_core; default: the package's lib/ "
        "directory), MOJOLEARN_RUNTIME_LIB_DIR (the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, "
        "<repo>/.pixi/envs/default/lib; default: MOJOLEARN_LIB_DIR) and, for a GPU column or the fast mode, "
        "MOJOLEARN_LIB_NAME (mojolearn_core_<target>_<identical|fast>); see python_capi/README.md" % why)


_LIB_NAME = re.compile(r"^mojolearn_core(_(metal|sm_[0-9]+|gfx[0-9]+)_(identical|fast))?$")


def _ext():
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform.startswith("win"):
        return ".dll"
    return ".so"


# RTLD_NOW | RTLD_LOCAL: the flags the known-good loaders use for the same libraries (R's dyn.load with local = TRUE,
# now = TRUE; the Julia adapter). Not GLOBAL: the core's symbols are reached only through this handle.
_MODE = getattr(os, "RTLD_NOW", 2) | getattr(os, "RTLD_LOCAL", 0)


def _open(path):
    try:
        return ctypes.CDLL(path, mode=_MODE)
    except OSError as e:
        raise _load_error("cannot open %s: %s" % (path, e)) from None


def _load():
    """The core library of the chosen column, its two Mojo runtime libraries opened FIRST by full path (the core names
    them as @rpath / DT_NEEDED entries, which then match the images already loaded, as the Julia adapter does)."""
    here = os.path.dirname(os.path.abspath(__file__))
    libdir = os.environ.get("MOJOLEARN_LIB_DIR") or os.path.join(here, "lib")
    rtdir_given = os.environ.get("MOJOLEARN_RUNTIME_LIB_DIR")
    rtdir = rtdir_given or libdir
    name = os.environ.get("MOJOLEARN_LIB_NAME", "mojolearn_core")
    if not _LIB_NAME.match(name):
        raise _load_error("MOJOLEARN_LIB_NAME %r is not a core library name (mojolearn_core, or "
                          "mojolearn_core_<target>_<identical|fast>)" % name)
    runtime = []
    for rt in ("libKGENCompilerRTShared", "libAsyncRTMojoBindings"):
        path = os.path.join(rtdir, rt + _ext())
        if os.path.isfile(path):
            runtime.append(_open(path))
        elif rtdir_given:
            raise _load_error("no %s%s in MOJOLEARN_RUNTIME_LIB_DIR (%s)" % (rt, _ext(), rtdir))
        # else: not beside the core library either; the core library's own rpath must find it
    path = os.path.join(libdir, "lib" + name + _ext())
    if not os.path.isfile(path):
        raise _load_error("no lib%s%s in %s" % (name, _ext(), libdir))
    return _open(path), runtime, name


_LIB, _RUNTIME_LIBS, LIBRARY_NAME = _load()

# ---- the C entries: declared ONCE here (argtypes / restype); every call goes through these function objects.
#
# Argument conventions: `const char *` c_char_p (bytes); a data pointer (`void *`, and every pointer ARRAY: `const
# double *const *`, `const int64_t *const *`, `void *const *`) c_void_p, passed as an int address; `int64_t *` / `const
# int64_t *` POINTER(c_int64) (a byref or a c_int64 array); `double *` POINTER(c_double); `const char *const *`
# POINTER(c_char_p) (a c_char_p array).

_I, _V, _S = c_int64, c_void_p, c_char_p
_PI, _PD, _PS = POINTER(c_int64), POINTER(c_double), POINTER(c_char_p)

_SIGNATURES = {
    "mojolearn_core_abi_version": (),
    "mojolearn_core_schema_hash": (),
    "mojolearn_core_last_error": (_V, _I),
    "mojolearn_core_column": (_PI, _PI, _PI),
    "mojolearn_member_free": (_I, _I),
    "mojolearn_member_capabilities": (_I, _I, _PI, _PI, _PI),
    "mojolearn_member_digest": (_I, _I, _V, _I, _PI),
    "mojolearn_member_training_digest": (_I, _I, _V, _I, _PI),
    # ABI 10 (lane W1C-CAPI): the version text, what a state runs on, model files, clone, a setting-shaped attribute's
    # shape, handle-valued attributes, a value's elements, explicit folds, a RESULT's field names
    "mojolearn_core_version": (_V, _I, _PI),
    "mojolearn_member_used": (_I, _I, _PI, _PI, _PI),
    "mojolearn_model_save": (_I, _I, _V, _I, _PI),
    "mojolearn_model_load": (_V, _I, _I, _PI, _PI),
    "mojolearn_model_format": (_V, _I, _V, _I, _PI),
    "mojolearn_estimator_attribute_shape": (_S, _I, _S, _PI, _PI),
    "mojolearn_estimator_result": (_I, _S, _PI),
    "mojolearn_estimator_clone": (_I, _PI, _PI),
    "mojolearn_estimator_get_param_items": (_I, _S, _PD, _I, _PI, _I, _V, _I, _PI, _PI),
    "mojolearn_estimator_folds": (_I, _I, _PI, _I, _PI, _I),
    "mojolearn_result_count": (_I, _PI),
    "mojolearn_result_name": (_I, _I, _V, _I, _PI),
    # ABI 11 (lane W2-CAPI, decision (m)): the Python class name of a state (made by name, loaded, cloned, or minted
    # as a handle-valued attribute), the text buffer protocol
    "mojolearn_estimator_class": (_I, _V, _I, _PI),
    # ABI 11 (lane W2-CAPI, THE ONE LIST row 2): the warnings a function's or a method's RESULT carries; *category
    # BEFORE buf (capi/mojolearn_core.h: result, index, category, buf, cap, length)
    "mojolearn_result_notice": (_I, _I, _PI, _V, _I, _PI),
    # ABI 11 (decision (m)): the model file format a class saves ("" none), the text buffer protocol
    "mojolearn_estimator_model_format": (_S, _V, _I, _PI),
    "mojolearn_member_fit": (_I, _I, _V, _I, _I, _I, _V, _I, _I, _I, _V, _I, _I, _I, _I, _I, _V, _I, _I, _I,
                             _I, _PS, _PI, _PD, _PI, _PS, _V),
    "mojolearn_member_call": (_I, _I, _I, _V, _I, _I, _I, _V, _I, _I, _I, _V, _I, _I, _V, _I, _I, _I, _I, _PD),
    "mojolearn_member_outputs": (_I, _I, _I, _I, _I, _I, _I, _PI, _PI, _PI),
    "mojolearn_member_export": (_I, _I, _I, _I, _V, _I, _PI, _PI, _PI, _PI, _PI),
    "mojolearn_member_import": (_I, _I, _I, _I, _V, _I, _I, _I, _I),
    "mojolearn_member_labels_restore": (_I, _I, _V, _I, _I),
    "mojolearn_member_shape": (_I, _I, _PI, _PI, _PI),
    "mojolearn_member_call_named": (_I, _I, _I, _V, _I, _I, _I, _V, _I, _I, _I, _V, _I, _I,
                                    _I, _PS, _PI, _PD, _PI, _PS, _V, _V,
                                    _I, _PS, _V, _PI, _V, _PI,
                                    _I, _V, _PI, _V, _PI,
                                    _I, _PD, _PI),
    "mojolearn_estimator_count": (),
    "mojolearn_estimator_name": (_I, _V, _I, _PI),
    "mojolearn_estimator_method": (_S, _S, _I, _V, _I, _PI, _PI, _PI, _PI, _PI, _PI, _PI, _PI),
    "mojolearn_estimator_attribute_info": (_S, _S, _I, _V, _I, _PI, _PI, _PI),
    "mojolearn_estimator_attribute": (_S, _I, _S, _V, _I, _I, _PI, _PI, _PI),
    "mojolearn_estimator_attribute_items": (_S, _I, _S, _PI),
    "mojolearn_estimator_attribute_item": (_S, _I, _S, _I, _V, _I, _I, _PI, _PI, _PI),
    "mojolearn_estimator_new_with_handles": (_S, _I, _PS, _PI, _PD, _PI, _PS, _V, _V, _PI, _PI),
    "mojolearn_estimator_set_params": (_I, _I, _PS, _PI, _PD, _PI, _PS, _V, _V),
    "mojolearn_estimator_get_param": (_I, _S, _PI, _PD, _PI, _V, _I, _PI, _PI),
    "mojolearn_estimator_grid": (_I, _I, _S, _I, _PI, _PD, _PI, _PS, _V, _V),
    "mojolearn_estimator_notice": (_I, _I, _I, _V, _I, _PI, _PI, _PI),
    "mojolearn_function_find": (_S, _PI),
    "mojolearn_function_describe": (_I, _PI, _PI, _PI, _PI, _PI, _PI),
    "mojolearn_function_output": (_I, _I, _V, _I, _PI, _PI, _PI, _PI),
    "mojolearn_function_outputs": (_I, _I, _PS, _PI, _PD, _PI, _PS, _V, _V, _I, _PS, _PI, _V, _PI, _PI, _PI),
    "mojolearn_function_call": (_I, _I, _PS, _PI, _PD, _PI, _PS, _V, _V, _I, _PS, _V, _PI, _V, _PI, _I, _V, _PI, _V,
                                _PI, _PD, _I, _PI),
    "mojolearn_result_get": (_I, _S, _V, _I, _I, _PI, _PI, _PI),
    "mojolearn_result_shape": (_I, _S, _PI, _PI),
    "mojolearn_result_free": (_I,),
    # ABI 12 (lane CORE-VERIFY): the verify inside the core (its report and coverage are RESULT handles)
    "mojolearn_verify_run": (_I, _I, _PI),
    "mojolearn_verify_coverage": (_PI,),
    # ABI 14 (lane wire5-gen, WIRE_MOVE_CONTRACT.md A1): the move lanes' entries
    "mojolearn_estimator_new_with_block": (_S, _I, _PS, _PI, _PD, _PI, _PS, _V, _V, _I, _PS, _V, _PI, _V, _PI,
                                           _V, _I, _I, _I, _PI, _PI),
    "mojolearn_state_save": (_I, _I, _V, _I, _PI),
    "mojolearn_state_load": (_V, _I, _I, _S, _PI, _PI),
    "mojolearn_model_load_as": (_V, _I, _I, _S, _PI, _PI),
    "mojolearn_device_word": (_S, _I, _PI),
    "mojolearn_member_output_form": (_I, _I, _I, _I, _I, _I, _I, _I, _PI),
    "mojolearn_estimator_attribute_form": (_S, _I, _S, _PI),
    "mojolearn_estimator_param_names": (_I, _I, _V, _I, _PI, _PI),
    "mojolearn_estimator_new_framework": (_S, _S, _S, _I, _PS, _PI, _PD, _PI, _PS, _V, _V, _PI, _PI),
    "mojolearn_estimator_method_for": (_I, _I, _I, _PS, _PI, _PD, _PI, _PS, _V, _V, _PI),
}


def _library_abi(lib):
    """The C API version the loaded library reports (mojolearn_core_abi_version, which every version has), read
    BEFORE any other entry is looked up: a library of another version is refused naming both versions, never by the
    first entry it happens to lack (round two of 2026-12-06: an ABI 9 library was refused as "no
    mojolearn_member_training_digest")."""
    try:
        fn = lib.mojolearn_core_abi_version
    except AttributeError:
        raise _load_error("lib%s has no mojolearn_core_abi_version: it is not a Mojolearn core library"
                          % LIBRARY_NAME) from None
    fn.argtypes = ()
    fn.restype = c_int64
    abi = fn()
    if _K.ABI_VERSION != RUNTIME_ABI:
        # ABI 11 (lane W2-GEN, feature 13): the generated files come from a manifest of another version than this
        # runtime speaks: the package itself is inconsistent, whatever library is loaded
        raise _load_error("this package's generated files are for C API version %d but its runtime speaks version %d: "
                          "regenerate them (python3 tools/ops/gen_member_schema.py && python3 tools/ops/gen_adapters.py "
                          "--lang python)" % (_K.ABI_VERSION, RUNTIME_ABI))
    if abi != _K.ABI_VERSION:
        raise _load_error("lib%s has C API version %d but this package needs version %d (it was generated for it): "
                          "regenerate it (python3 tools/ops/gen_adapters.py --lang python) from the checkout the "
                          "library was built from, or load a version %d library" % (LIBRARY_NAME, abi, _K.ABI_VERSION,
                                                                                   _K.ABI_VERSION))
    return abi


def _declare(lib, abi):
    found = {}
    for name, argtypes in _SIGNATURES.items():
        try:
            fn = getattr(lib, name)
        except AttributeError:
            raise _load_error("lib%s reports C API version %d but has no %s, which version %d declares (this package "
                              "needs it): the library was built from another checkout; rebuild it"
                              % (LIBRARY_NAME, abi, name, _K.ABI_VERSION)) from None
        fn.argtypes = argtypes
        fn.restype = c_int64
        found[name] = fn
    return found


_C = _declare(_LIB, _library_abi(_LIB))
_abi_version = _C["mojolearn_core_abi_version"]
_schema_hash = _C["mojolearn_core_schema_hash"]
_core_version = _C["mojolearn_core_version"]
_member_used = _C["mojolearn_member_used"]
_model_save = _C["mojolearn_model_save"]
_model_load = _C["mojolearn_model_load"]
_model_format = _C["mojolearn_model_format"]
_attribute_shape = _C["mojolearn_estimator_attribute_shape"]
_estimator_result = _C["mojolearn_estimator_result"]
_estimator_clone = _C["mojolearn_estimator_clone"]
_get_param_items = _C["mojolearn_estimator_get_param_items"]
_folds = _C["mojolearn_estimator_folds"]
_result_count = _C["mojolearn_result_count"]
_result_name = _C["mojolearn_result_name"]
_estimator_class = _C["mojolearn_estimator_class"]
_last_error = _C["mojolearn_core_last_error"]
_core_column = _C["mojolearn_core_column"]
_member_free = _C["mojolearn_member_free"]
_member_capabilities = _C["mojolearn_member_capabilities"]
_member_digest = _C["mojolearn_member_digest"]
_member_training_digest = _C["mojolearn_member_training_digest"]
_member_fit = _C["mojolearn_member_fit"]
_member_call = _C["mojolearn_member_call"]
_member_outputs = _C["mojolearn_member_outputs"]
_member_export = _C["mojolearn_member_export"]
_member_import = _C["mojolearn_member_import"]
_member_labels_restore = _C["mojolearn_member_labels_restore"]
_member_shape = _C["mojolearn_member_shape"]
_member_call_named = _C["mojolearn_member_call_named"]
_estimator_count = _C["mojolearn_estimator_count"]
_estimator_name = _C["mojolearn_estimator_name"]
_estimator_method = _C["mojolearn_estimator_method"]
_attribute_info = _C["mojolearn_estimator_attribute_info"]
_attribute = _C["mojolearn_estimator_attribute"]
_attribute_items = _C["mojolearn_estimator_attribute_items"]
_attribute_item = _C["mojolearn_estimator_attribute_item"]
_new_with_handles = _C["mojolearn_estimator_new_with_handles"]
_set_params = _C["mojolearn_estimator_set_params"]
_get_param = _C["mojolearn_estimator_get_param"]
_grid = _C["mojolearn_estimator_grid"]
_notice = _C["mojolearn_estimator_notice"]
_function_find = _C["mojolearn_function_find"]
_function_describe = _C["mojolearn_function_describe"]
_function_output = _C["mojolearn_function_output"]
_function_outputs = _C["mojolearn_function_outputs"]
# (lane wire-gen: named apart from the Python-level `_function_call` below, which used to rebind this name and so
# call itself with the C argument list: every generated function raised TypeError)
_c_function_call = _C["mojolearn_function_call"]
_result_get = _C["mojolearn_result_get"]
_result_shape = _C["mojolearn_result_shape"]
_result_free = _C["mojolearn_result_free"]
_result_notice = _C["mojolearn_result_notice"]
_estimator_model_format = _C["mojolearn_estimator_model_format"]
_verify_run = _C["mojolearn_verify_run"]
_verify_coverage = _C["mojolearn_verify_coverage"]
_new_with_block = _C["mojolearn_estimator_new_with_block"]
_state_save = _C["mojolearn_state_save"]
_state_load = _C["mojolearn_state_load"]
_model_load_as = _C["mojolearn_model_load_as"]
_device_word_c = _C["mojolearn_device_word"]
_output_form = _C["mojolearn_member_output_form"]
_attribute_form = _C["mojolearn_estimator_attribute_form"]
_param_names = _C["mojolearn_estimator_param_names"]
_new_framework = _C["mojolearn_estimator_new_framework"]
_method_for = _C["mojolearn_estimator_method_for"]


def _check_library():
    """The estimator schema (the C API version was checked before any entry was declared: `_library_abi`)."""
    digest = _schema_hash()
    if digest != _K.SCHEMA_HASH:
        raise _load_error("lib%s was built from estimator schema %d but this package was generated from schema %d: "
                          "rebuild the library and regenerate the package from one checkout"
                          % (LIBRARY_NAME, digest, _K.SCHEMA_HASH))


_check_library()

# ---- errors


class NotFittedError(ValueError, AttributeError):
    """Raised when an estimator is used before it is fitted.

    It subclasses both ``ValueError`` and ``AttributeError``, as scikit-learn's ``NotFittedError`` does. When
    scikit-learn is imported, the error raised is also an instance of ``sklearn.exceptions.NotFittedError``.
    """


class UndefinedMetricWarning(UserWarning):
    """A metric is ill-defined for the given data (scikit-learn's warning of the same name)."""


class MojolearnError(RuntimeError):
    """A refusal of the Mojolearn core whose class word is not a Python exception class. `kind` is the word, `text`
    the core's full text."""

    def __init__(self, text, kind="Error"):
        super().__init__(text)
        self.kind = kind
        self.text = text


class UnsupportedModel(ValueError):
    """A model configuration field the blocks cannot honour, refused by name (the core's `UnsupportedModel` refusals:
    models.plan_for, CausalLM.load, import_model). The old package's `mojolearn.models.UnsupportedModel`."""


class GradcheckError(RuntimeError):
    """Raised by `ops.gradcheck` when a backward rule disagrees (the core's `GradcheckError` refusal). `mismatches`:
    one dict per input that disagrees when the core gives them, else an empty list."""

    def __init__(self, message, mismatches=None):
        super().__init__(message)
        self.mismatches = list(mismatches) if mismatches is not None else []


#: lane parity: the core refusal words that name a class of this package (not a Python builtin), and the public
#: modules each class is laid out in besides the package itself (python_capi/mojolearn_capi/__init__.py); the parity
#: tool reads this table (tools/ops/python_adapter_parity.py `runtime_exception_modules`)
class CrossVendorMismatch(RuntimeError):
    """Two workers disagree, or the group is not a valid split of one step (the core's `CrossVendorMismatch`
    refusal; parity-par W-PAR4)."""


EXCEPTION_MODULES = {"UnsupportedModel": ("models", "importers"), "GradcheckError": ("ops",),
                     "CrossVendorMismatch": ("cross_vendor",)}
_EXCEPTION_CLASSES = {"UnsupportedModel": UnsupportedModel, "GradcheckError": GradcheckError,
                      "CrossVendorMismatch": CrossVendorMismatch}


class _CoreKeyError(KeyError):
    """KeyError with the core's text as it is (Python's KeyError prints the repr of its argument)."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


_CoreKeyError.__name__ = "KeyError"
_CoreKeyError.__qualname__ = "KeyError"

_BRIDGES = {}


def _not_fitted_class():
    """NotFittedError, or (when scikit-learn is already imported) its subclass that is also scikit-learn's: never
    imports scikit-learn."""
    module = sys.modules.get("sklearn.exceptions")
    base = getattr(module, "NotFittedError", None)
    if base is None or issubclass(NotFittedError, base):
        return NotFittedError
    bridge = _BRIDGES.get(base)
    if bridge is None:
        bridge = type("NotFittedError", (NotFittedError, base), {"__module__": __name__})
        _BRIDGES[base] = bridge
    return bridge


_WORD = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*): ")


def _exception(text):
    """The Python exception of one core refusal: the class its word names (`ValueError: ...` raises ValueError), its
    message the core's text after the word, unchanged, so that `f"{type(e).__name__}: {e}"` is the core's text. The
    full text is also `e.mojolearn_text`."""
    found = _WORD.match(text)
    word = found.group(1) if found else None
    message = text[found.end():] if found else text
    if word == "NotFittedError":
        cls = _not_fitted_class()
    elif word == "KeyError":
        cls = _CoreKeyError
    elif word in _EXCEPTION_CLASSES:
        cls = _EXCEPTION_CLASSES[word]  # lane parity: UnsupportedModel, GradcheckError
    else:
        cls = getattr(builtins, word, None) if word else None
        if not (isinstance(cls, type) and issubclass(cls, Exception)):
            cls = None
    try:
        e = cls(message) if cls is not None else MojolearnError(text, word or "Error")
    except TypeError:  # a class whose constructor takes other arguments (UnicodeDecodeError, ...)
        e = MojolearnError(text, word)
    e.mojolearn_text = text
    return e


def core_text(e):
    """The core's full text of an exception this package raised (its class word and message)."""
    return getattr(e, "mojolearn_text", None) or "%s: %s" % (type(e).__name__, e)


def _text_of_error(what, rc):
    """The calling thread's refusal text (the C library keeps it per thread: read right after the failing call, on
    the same thread)."""
    n = _last_error(None, 0)
    if n <= 0:
        return "RuntimeError: mojolearn core: %s failed (code %d) with no error text" % (what, rc)
    buf = ctypes.create_string_buffer(n + 1)
    _last_error(ctypes.addressof(buf), n + 1)
    return buf.raw[:n].decode("utf-8", "replace")


def _raise(what, rc):
    raise _exception(_text_of_error(what, rc))


# ---- the column (ABI 7)


def _read_column():
    d, v, m = c_int64(), c_int64(), c_int64()
    rc = _core_column(byref(d), byref(v), byref(m))
    if rc:
        _raise("core_column", rc)
    vendor = _VENDORS[v.value] if 0 <= v.value < len(_VENDORS) else "unknown"
    return {"device": "gpu" if d.value == DEVICE_GPU else "cpu", "vendor": vendor,
            "numeric_mode": "fast" if m.value == MODE_FAST else "identical", "library": LIBRARY_NAME}


_COLUMN = _read_column()


def column():
    """The column every estimator of this process runs on: the loaded core library's `device` ('cpu' or 'gpu'),
    `vendor` ('cpu', 'metal', 'cuda' or 'hip'), `numeric_mode` ('identical' or 'fast') and the library's name. The
    library is chosen at import by MOJOLEARN_LIB_NAME (default: the CPU column, identical)."""
    return dict(_COLUMN)


def core_version():
    """The version of the package the loaded core library was generated with (mojolearn_core_version)."""
    length = c_int64(0)
    rc = _core_version(None, 0, byref(length))
    if rc:
        _raise("core_version", rc)
    buf = ctypes.create_string_buffer(length.value + 1)
    rc = _core_version(ctypes.addressof(buf), length.value + 1, byref(length))
    if rc:
        _raise("core_version", rc)
    return buf.raw[:length.value].decode("utf-8")


# ---- THREADS (capi/mojolearn_core.h "THREADS", ABI 10 decision (b)). ctypes releases the GIL around every C call.
# Construction and free need no lock (the core's state table locks itself); clone and model load of a kind without
# MOJOLEARN_GIL_FREE take the process lock below. ONE STATE IS USED FROM ONE THREAD AT A TIME: the caller's to prevent,
# so every estimator holds a lock taken once per public call. A kind WITHOUT MOJOLEARN_GIL_FREE is called under ONE
# PROCESS-WIDE lock, whatever its family (the core's registries such a kind touches are process-wide), which also
# covers the one-state rule. Functions: the same process-wide lock unless mojolearn_function_describe answers
# MOJOLEARN_GIL_FREE.

_PROCESS_LOCK = threading.RLock()
_FUNCTION_LOCK = _PROCESS_LOCK


def _lock_for(mask):
    """The lock of one state: its own for a MOJOLEARN_GIL_FREE kind, else the one process-wide lock."""
    return threading.RLock() if mask & GIL_FREE else _PROCESS_LOCK


# ---- arrays (THE COPY RULE)
#
# X (and a function's matrix) is passed BY POINTER, never copied here, when it exposes `__array_interface__` (a numpy
# array, a mojolearn_capi.Array, any array library that publishes it) or the buffer protocol, with a dtype the core
# reads (float32, float64, int32, int64, native byte order) and dense memory: C order as it is, Fortran order with
# MOJOLEARN_LAYOUT_COLUMN_MAJOR (the core casts both once into the float32 rows its members read: capi/mojolearn_core.h
# "FLOAT64, INTEGER AND COLUMN-MAJOR X"). ANY OTHER array (ABI 14, lane wire5-gen: core-admission rows 1-3) is
# DESCRIBED, never copied or converted here: a mojolearn_strided of its address, dtype, rank, extents and byte strides
# (`_strided_in`), passed with MOJOLEARN_LAYOUT_STRIDED; the core refuses a rank in its words and converts once (bool,
# float16, int16, uint16, uint64, datetime64 of any unit, a strided view, the other byte order). A Python list is laid
# out by numpy.asarray (a list has no memory: that is its layout). A vector (y, weights, labels) follows the same rule.


class _BufferHold:
    """The address of an object's buffer (the buffer protocol, through the C API), held until this object is
    released: for inputs without __array_interface__ (array.array, memoryview, bytes, ...)."""

    __slots__ = ("view", "held")

    class _PyBuffer(ctypes.Structure):
        _fields_ = [("buf", c_void_p), ("obj", c_void_p), ("len", ctypes.c_ssize_t), ("itemsize", ctypes.c_ssize_t),
                    ("readonly", ctypes.c_int), ("ndim", ctypes.c_int), ("format", c_char_p),
                    ("shape", POINTER(ctypes.c_ssize_t)), ("strides", POINTER(ctypes.c_ssize_t)),
                    ("suboffsets", POINTER(ctypes.c_ssize_t)), ("internal", c_void_p)]

    _get = ctypes.pythonapi.PyObject_GetBuffer
    _get.argtypes = (ctypes.py_object, POINTER(_PyBuffer), ctypes.c_int)
    _get.restype = ctypes.c_int
    _release = ctypes.pythonapi.PyBuffer_Release
    _release.argtypes = (POINTER(_PyBuffer),)
    _release.restype = None
    _RECORDS_RO = 0x001C  # PyBUF_STRIDES | PyBUF_FORMAT, read-only allowed

    def __init__(self, obj):
        self.view = self._PyBuffer()
        self.held = False
        self._get(obj, byref(self.view), self._RECORDS_RO)
        self.held = True

    @property
    def address(self):
        return self.view.buf or 0

    def __del__(self):
        if self.held:
            self.held = False
            self._release(byref(self.view))


def _contiguity(shape, strides, item):
    """'C', 'F' or None for a 1- or 2-axis array of this shape and byte strides (None: dense C)."""
    if strides is None:
        return "C"
    if len(shape) == 1:
        return "C" if shape[0] <= 1 or strides[0] == item else None
    rows, cols = shape
    c_dense = (cols <= 1 or strides[1] == item) and (rows <= 1 or strides[0] == cols * item)
    if c_dense:
        return "C"
    f_dense = (rows <= 1 or strides[0] == item) and (cols <= 1 or strides[1] == rows * item)
    return "F" if f_dense else None


class _In:
    """One array argument as the core takes it: address, rows, cols, the dtype word (with the layout bit), the
    objects kept alive through the call, and whether this runtime copied it."""

    __slots__ = ("addr", "rows", "cols", "dtype", "keep", "copied", "ndim", "steps")

    def __init__(self, addr, rows, cols, dtype, keep, copied, ndim, steps=0):
        self.addr, self.rows, self.cols, self.dtype = addr, rows, cols, dtype
        self.keep, self.copied, self.ndim = keep, copied, ndim
        # X of rank 3 (n x t x f, passed as n rows of t * f columns): t, the call's MOJOLEARN_X_STEPS(t); 0 a matrix
        self.steps = steps


_NO_IN = _In(None, 0, 0, DTYPE_F32, None, False, 0)


def _interface_in(obj, ai, accept, ndims, arg):
    """An object with __array_interface__ by pointer, or None when it must be copied."""
    shape = tuple(ai["shape"])
    if len(shape) not in ndims:
        return None  # ABI 14: described (strided); the core refuses the rank in its words
    code = _ANY_TYPECODE.get(ai["typestr"])
    data = ai.get("data")
    if code is None or code not in accept or not isinstance(data, tuple) or ai.get("mask") is not None:
        return None
    if ai.get("offset", 0):
        return None
    order = _contiguity(shape, ai.get("strides"), _ITEM[code])
    if order is None:
        return None
    rows = shape[0]
    cols = shape[1] if len(shape) == 2 else 1
    word = code | (LAYOUT_COLUMN_MAJOR if order == "F" and len(shape) == 2 else 0)
    return _In(data[0], rows, cols, word, obj, False, len(shape))


def _dst_in(buf, arg):
    """parity-par W-PAR3 (lane parity): a caller's `into=` buffer as a dst the core writes in place: by pointer only
    (a numpy array or a buffer-protocol object, contiguous, writable, float32 / float64 / int32 / int64, rank 1 or 2);
    anything that would need a copy is refused here, the one check the core cannot make (it sees an address, not
    whether Python lets it be written). The core then checks its dtype and length in the door's words."""
    accept = (DTYPE_F32, DTYPE_F64, DTYPE_I32, DTYPE_I64)
    ai = getattr(buf, "__array_interface__", None)
    if ai is not None:
        found = _interface_in(buf, ai, accept, (1, 2), arg)
        readonly = bool(isinstance(ai.get("data"), tuple) and ai["data"][1])
    else:
        found = _buffer_in(buf, accept, (1, 2), arg)
        readonly = memoryview(buf).readonly
    if found is None or readonly:
        raise ValueError("%s must be a writable contiguous array (float32, float64, int32 or int64) the core writes in "
                         "place; this one would need a copy" % arg)
    return found


def _buffer_in(obj, accept, ndims, arg):
    """An object with the buffer protocol by its dense pointer, or None (ABI 14: then described, `_strided_in`)."""
    try:
        mv = memoryview(obj)
    except TypeError:
        return None
    if mv.ndim not in ndims:
        return None
    fmt = mv.format
    if fmt[:1] in ("@", "=") or fmt[:1] == ("<" if sys.byteorder == "little" else ">"):
        fmt = fmt[1:]
    code = _BUFFER_CODE.get(fmt, -1)
    if fmt == "l":
        code = DTYPE_I64 if mv.itemsize == 8 else DTYPE_I32
    if code is None or code < 0 or code not in accept or mv.itemsize != _ITEM[code]:
        return None
    order = "C" if mv.c_contiguous else ("F" if mv.f_contiguous else None)
    if order is None:
        return None
    hold = _BufferHold(mv)
    rows = mv.shape[0] if mv.ndim else 1
    cols = mv.shape[1] if mv.ndim == 2 else 1
    word = code | (LAYOUT_COLUMN_MAJOR if order == "F" and mv.ndim == 2 and not mv.c_contiguous else 0)
    return _In(hold.address, rows, cols, word, (mv, hold), False, mv.ndim)


_CORE_REALS = (DTYPE_F32, DTYPE_F64, DTYPE_I32, DTYPE_I64)
_FLOATS = (DTYPE_F32, DTYPE_F64)
#: a function array's manifest dtype names -> the header's dtype words (ABI 11 adds U8, BF16, U32, I8, C64, C128 and
#: TEXT arrays); an array of no stated dtypes takes the four core reals, as before
_DTYPE_NAMES = {"F32": DTYPE_F32, "F64": DTYPE_F64, "I32": DTYPE_I32, "I64": DTYPE_I64, "U8": DTYPE_U8,
                "BF16": DTYPE_BF16, "U32": DTYPE_U32, "I8": DTYPE_I8, "C64": DTYPE_C64, "C128": DTYPE_C128}


# ---- ABI 14 (lane wire5-gen; core-admission rows 1-3, WIRE_MOVE_CONTRACT.md A2): THE STRIDED DESCRIPTOR. An array the
# core does not take by its dense pointer (another dtype: bool, float16, int16, uint16, uint64, datetime64 of any unit;
# a strided view, negative strides, the other byte order, a rank the argument does not take) is DESCRIBED, never
# converted or copied here: its address, dtype word, rank, extents and byte strides in one mojolearn_strided, passed
# where the dense pointer goes with MOJOLEARN_LAYOUT_STRIDED in its dtype word. The core refuses a rank in its words and
# converts once. (Deleted with it: _target_dtype, _to_numpy, _shape_refusal and the datetime / column-major copies.)


class _Strided(ctypes.Structure):
    _fields_ = [("data", c_void_p), ("dtype", c_int64), ("rank", c_int64), ("unit", c_int64), ("flags", c_int64),
                ("count", c_int64), ("extents", c_int64 * 8), ("strides", c_int64 * 8)]


#: (numpy kind, item size) of an __array_interface__ typestr -> the core's dtype word
_STRIDED_CODES = {("f", 4): DTYPE_F32, ("f", 8): DTYPE_F64, ("i", 4): DTYPE_I32, ("i", 8): DTYPE_I64,
                  ("u", 1): DTYPE_U8, ("u", 4): DTYPE_U32, ("i", 1): DTYPE_I8, ("c", 8): DTYPE_C64,
                  ("c", 16): DTYPE_C128, ("f", 2): _W["DTYPE_F16"], ("b", 1): _W["DTYPE_BOOL"],
                  ("i", 2): _W["DTYPE_I16"], ("u", 2): _W["DTYPE_U16"], ("u", 8): _W["DTYPE_U64"],
                  ("M", 8): _W["DTYPE_DATETIME"]}
#: a buffer-protocol format -> the same (kind, size) key
_BUFFER_KINDS = {"f": ("f", 4), "d": ("f", 8), "e": ("f", 2), "?": ("b", 1), "b": ("i", 1), "B": ("u", 1),
                 "h": ("i", 2), "H": ("u", 2), "i": ("i", 4), "I": ("u", 4), "q": ("i", 8), "Q": ("u", 8),
                 "Zf": ("c", 8), "Zd": ("c", 16)}
#: numpy's datetime64 unit texts -> NPY_DATETIMEUNIT numbers (the descriptor's `unit`)
_DATETIME_UNITS = {"Y": 0, "M": 1, "W": 2, "D": 4, "h": 5, "m": 6, "s": 7, "ms": 8, "us": 9, "ns": 10, "ps": 11,
                   "fs": 12, "as": 13}
_NATIVE_ORDER = "<" if sys.byteorder == "little" else ">"
_DATETIME_RE = re.compile(r"^(\d+)\[(\d*)([A-Za-z]+)\]$")


def _describe(holder, addr, typestr, shape, strides, arg):
    """One mojolearn_strided of an array: `typestr` numpy's ('<f8', '|b1', '<M8[ns]'), `strides` in bytes (None: C
    order). An element type the core has no word for (an object array) is refused here: the core sees only bytes."""
    order, kind, rest = typestr[0], typestr[1], typestr[2:]
    unit, count = -1, 0
    found = _DATETIME_RE.match(rest) if kind == "M" else None
    if found is not None:
        rest = found.group(1)
        count = int(found.group(2) or 1)
        unit = _DATETIME_UNITS.get(found.group(3), -1)
    code = _STRIDED_CODES.get((kind, int(rest) if rest.isdigit() else 0))
    if code is None or (kind == "M" and unit < 0):
        raise TypeError("%s holds elements of type %s, which the core does not read (numbers, bools or datetimes)"
                        % (arg, typestr))
    rank = len(shape)
    if rank > 8:
        raise ValueError("%s has %d dimensions; an array has at most 8" % (arg, rank))
    item = int(rest)
    if strides is None:
        strides, step = [], item
        for e in reversed(shape):
            strides.insert(0, step)
            step *= max(int(e), 1)
    d = _Strided(addr, code, rank, unit, _W["STRIDED_SWAP"] if order in "<>" and order != _NATIVE_ORDER else 0,
                 count, (c_int64 * 8)(*[int(e) for e in shape]), (c_int64 * 8)(*[int(s) for s in strides]))
    rows = int(shape[0]) if rank else 1
    cols = int(shape[1]) if rank >= 2 else 1
    steps = 0
    if rank == 3:
        cols, steps = int(shape[1]) * int(shape[2]), int(shape[1])  # (rank 3: the X_STEPS form's rows / steps)
    return _In(ctypes.addressof(d), rows, cols, LAYOUT_STRIDED, (d, holder), False, rank, steps)


def _strided_in(obj, arg):
    """Any array as the core's strided descriptor (no copy): an object with __array_interface__ or the buffer
    protocol; a Python sequence laid out once by numpy.asarray (a list has no memory of its own: that is its layout,
    not a conversion; a list of datetime / date objects as datetime64 of numpy's own unit)."""
    ai = getattr(obj, "__array_interface__", None)
    if ai is not None:
        data = ai.get("data")
        if not isinstance(data, tuple) or ai.get("mask") is not None:
            raise TypeError("%s publishes no data pointer (a masked or object-backed array)" % arg)
        return _describe(obj, data[0] + ai.get("offset", 0), ai["typestr"], tuple(ai["shape"]), ai.get("strides"),
                         arg)
    if _has_buffer(obj):
        mv = memoryview(obj)
        fmt = mv.format.lstrip("@=<>!")
        key = _BUFFER_KINDS.get(fmt)
        if fmt in ("l", "L"):
            key = ("i" if fmt == "l" else "u", mv.itemsize)
        if key is None or key[1] != mv.itemsize:
            raise TypeError("%s holds elements of format %r, which the core does not read" % (arg, mv.format))
        hold = _BufferHold(mv)
        order = ">" if mv.format[:1] in (">", "!") else ("<" if mv.format[:1] == "<" else _NATIVE_ORDER)
        return _describe((mv, hold), hold.address, order + key[0] + str(key[1]), tuple(mv.shape),
                         tuple(mv.strides) if mv.ndim else (), arg)
    if _np is None:
        raise TypeError("%s must be an array: an object with __array_interface__ or the buffer protocol (a numpy "
                        "array, array.array, memoryview); install numpy to pass a list or another sequence" % arg)
    arr = _np.asarray(obj)
    if arr.dtype.kind == "O" and arr.size and isinstance(arr.flat[0], _datetime.date):
        arr = _np.asarray(obj, dtype="datetime64")  # Python's datetime / date objects laid out as numpy's datetime64
    found = _strided_in(arr, arg)
    found.keep = (found.keep, arr, obj)
    found.copied = arr is not obj
    return found


def _array_in(obj, accept, ndims, arg, integer_to=False):
    """An array argument: by its dense pointer when the core reads it as it is (`_interface_in` / `_buffer_in`: an
    accepted dtype, native order, C or Fortran order, a rank of `ndims`), else its strided descriptor (ABI 14: the
    core converts once, refuses a rank in its words). `integer_to` is kept for the callers' signature: the core
    decides every conversion now."""
    ai = getattr(obj, "__array_interface__", None)
    if ai is not None:
        found = _interface_in(obj, ai, accept, ndims, arg)
        if found is not None:
            return found
    elif _has_buffer(obj):
        found = _buffer_in(obj, accept, ndims, arg)
        if found is not None:
            return found
    return _strided_in(obj, arg)


def _has_buffer(obj):
    try:
        memoryview(obj)
        return True
    except TypeError:
        return False


def _matrix_in(X, arg="X"):
    """X: a matrix (rows = samples, columns = features) by pointer, or copied once (THE COPY RULE)."""
    return _array_in(X, _CORE_REALS, (2,), arg)


def _vector_in(v, arg, accept, integer_to=False):
    return _array_in(v, accept, (1,), arg, integer_to)


# ---- SPARSE X (ABI 10, decision (g); capi/mojolearn_core.h `mojolearn_sparse`). An OPTIONAL integration by duck typing:
# an object with `format` 'csr' / 'csc' / 'coo', `shape`, `nnz`, `data` and its index arrays (a scipy.sparse matrix or
# array, or anything with the same attributes) is passed as ONE borrowed descriptor of its own arrays, by pointer.
# SciPy is never imported or called; no dense copy is made. The core takes it where a method's X may be sparse
# (MOJOLEARN_INPUT_SPARSE) and refuses it in words elsewhere.


class _Sparse(ctypes.Structure):
    _fields_ = [("layout", c_int64), ("rows", c_int64), ("cols", c_int64), ("nnz", c_int64), ("data", c_void_p),
                ("data_dtype", c_int64), ("indices", c_void_p), ("index_dtype", c_int64), ("pointers", c_void_p),
                ("pointer_dtype", c_int64), ("flags", c_int64), ("reserved", c_int64)]


_SPARSE_LAYOUTS = {"csr": SPARSE_CSR, "csc": SPARSE_CSC, "coo": SPARSE_COO}
_INDEX_DTYPES = (DTYPE_I32, DTYPE_I64)


def _sparse_layout(X):
    fmt = getattr(X, "format", None)
    return _SPARSE_LAYOUTS.get(fmt) if isinstance(fmt, str) and hasattr(X, "nnz") else None


def _sparse_in(X, layout, arg="X"):
    """One sparse matrix as the core's descriptor: its data (float32 / float64 / int32 / int64 by pointer, another
    dtype copied once into float64), its index arrays (int32 / int64 by pointer) and its shape."""
    rows, cols = (int(s) for s in X.shape)
    data = _vector_in(X.data, arg + ".data", _CORE_REALS)
    if layout == SPARSE_COO:
        coords = getattr(X, "coords", None)
        row, col = (coords[0], coords[1]) if coords is not None else (X.row, X.col)
        minor = _vector_in(col, arg + ".col", _INDEX_DTYPES, integer_to=True)
        major = _vector_in(row, arg + ".row", _INDEX_DTYPES, integer_to=True)
    else:
        minor = _vector_in(X.indices, arg + ".indices", _INDEX_DTYPES, integer_to=True)
        major = _vector_in(X.indptr, arg + ".indptr", _INDEX_DTYPES, integer_to=True)
    d = _Sparse(layout, rows, cols, int(X.nnz), data.addr, data.dtype, minor.addr, minor.dtype, major.addr,
                major.dtype, SPARSE_CANONICAL if getattr(X, "has_canonical_format", False) else 0, 0)
    return _In(ctypes.addressof(d), rows, cols, LAYOUT_SPARSE, (d, data.keep, minor.keep, major.keep, X),
               data.copied or minor.copied or major.copied, 2)


#: the dtypes a "given" X travels in as it is (the manifest's input dtype "given": the member reads the caller's dtype)
_GIVEN_CODES = (DTYPE_F32, DTYPE_F64, DTYPE_I32, DTYPE_I64, DTYPE_U8, DTYPE_U32, DTYPE_I8, DTYPE_C64, DTYPE_C128)


def _x_given_in(X, arg="X"):
    """X of a method whose X dtype is "given" (ABI 11, audit-p3-n-prophet X4): the caller's array in ITS dtype, by
    pointer, as a vector or a matrix. ABI 14 (core-admission row 3): a datetime array of any unit (numpy datetime64, a
    pandas datetime column, a list of datetime / date) is DESCRIBED with its unit (`_strided_in`); the core converts it
    to nanoseconds once. An int64 array is NEVER read as nanoseconds: it is int64."""
    return _array_in(X, _GIVEN_CODES, (1, 2), arg)


def _x_in(X, arg="X", x3=False, xdtype=None):
    """X of a fit or a call: a sparse matrix as its descriptor; for a method that takes X of rank 3 (`x3`: the
    method's MOJOLEARN_INPUT_X3), a rank-3 array as n rows of t * f columns with its step count t; an X the manifest
    gives as "given" (`_x_given_in`) or "C64" (complex64, converted once when it is not); else a dense matrix (THE
    COPY RULE)."""
    layout = _sparse_layout(X)
    if layout is not None:
        return _sparse_in(X, layout, arg)
    if xdtype == "given":
        if x3 and _np is not None and getattr(_np.asarray(X), "ndim", 0) == 3:
            # parity-nn W-NN17 (lane parity): a "given" X of rank 3 (train_steps' ids (n_steps, batch, length + 1))
            # in ITS dtype, as the F32 rank-3 path passes it: n rows of t * f columns, t its MOJOLEARN_X_STEPS (a view
            # of C-order memory; ABI 14: any other layout described, never copied here)
            arr = _np.asarray(X)
            if not arr.flags.c_contiguous:
                return _strided_in(arr, arg)
            found = _array_in(arr.reshape(arr.shape[0], -1), _GIVEN_CODES, (2,), arg)
            found.steps = arr.shape[1]
            found.keep = (found.keep, arr, X)
            return found
        return _x_given_in(X, arg)
    if xdtype == "C64":
        return _array_in(X, (DTYPE_C64,), (2,), arg)
    if x3:
        found = _x3_in(X, arg)
        if found is not None:
            return found
    return _matrix_in(X, arg)


X_STEPS_SHIFT = 16


def _x3_in(X, arg="X"):
    """X of rank 3 (samples x steps x features) by pointer as the core takes it (capi/mojolearn_core.h
    MOJOLEARN_X_STEPS: n rows of t * f columns, row-major), with t in `steps`; ABI 14: described (strided, rank 3) when
    it is not dense C order of a dtype the core reads (the core converts once). None when X is not of rank 3."""
    if _np is not None:
        arr = _np.asarray(X)
        if arr.ndim != 3:
            if arr is X or not hasattr(X, "__len__") or hasattr(X, "__array_interface__"):
                return None
            # a list (or another sequence) numpy has laid out once already: never a second time by the matrix rule
            found = _matrix_in(arr, arg)
            found.copied = found.copied or arr.base is None  # a DataFrame's block is a view: not a copy
            return found
        code = _TYPECODE.get(arr.dtype.str)
        copied = arr is not X and arr.base is None
        if code is None or not arr.flags.c_contiguous:
            found = _strided_in(arr, arg)
            found.keep = (found.keep, X)
            return found
        n, t, f = arr.shape
        flat = arr.reshape(n, t * f)  # a view of the C-ordered rows
        found = _interface_in(flat, flat.__array_interface__, _CORE_REALS, (2,), arg)
        found.keep, found.copied, found.steps = (flat, arr, X), copied, t
        return found
    try:
        mv = memoryview(X)
    except TypeError:
        return None
    if mv.ndim != 3:
        return None
    if not mv.c_contiguous:
        return _strided_in(mv, arg)  # ABI 14: described; the core converts once
    n, t, f = mv.shape
    fmt = mv.format[1:] if mv.format[:1] in ("@", "=") else mv.format
    found = _buffer_in(mv.cast("B").cast(fmt, (n, t * f)), _CORE_REALS, (2,), arg)
    if found is None:
        return _strided_in(mv, arg)
    found.steps = t
    return found


def _pack_classes(named, classes):
    """partial_fit's `classes` as its keyword (capi/mojolearn_core.h ABI 10, core/member_partial_classes.mojo): text
    labels a TEXTS list, integer labels an exact INTEGERS array, other numbers an ARRAY."""
    key = b"classes"
    if isinstance(classes, (list, tuple)) and classes and all(isinstance(c, str) for c in classes):
        _texts_value(named, key, list(classes))
    elif _is_text_labels(classes):
        _pack(named, key, classes, "list")
    elif _is_integer_array(classes) or (isinstance(classes, (list, tuple)) and classes
                                        and all(_is_int(c) and not _is_bool(c) for c in classes)):
        _integers_value(named, key, classes if not isinstance(classes, (list, tuple)) else _int64_buffer(classes))
    else:
        _pack(named, key, classes, "array")


def _int64_buffer(values, arg="classes"):
    """A list of Python ints as an int64 buffer (array.array: no numpy needed), refused in words outside int64."""
    import array
    try:
        return array.array("q", values)
    except OverflowError:
        raise OverflowError("%s holds a value outside int64" % arg) from None
    except TypeError:
        raise TypeError("%s holds a value that is not an int" % arg) from None


def _target_in(y):
    """A regressor's y: a vector, or a matrix of one column per target (float32 / float64 by pointer; an integer y
    would be read as class codes, so it is copied once into float64)."""
    found = _array_in(y, _FLOATS, (1, 2), "y")
    return found, found.ndim == 2


def _weights_in(w):
    return _vector_in(w, "sample_weight", _FLOATS)


# THE LABELS RULE (capi/mojolearn_core.h `classes`; no adapter encodes labels): a classifier's y goes to the core as
# the caller's labels with classes = MOJOLEARN_CLASSES_LABELS. NUMERIC labels (float32 / float64 / int32 / int64 by
# pointer; any other numeric dtype copied once into int64 or float64) come back from predict as labels. TEXT labels
# (str: a list or tuple of str, a numpy array of str or object) are packed ONCE into one buffer of NUL-ended UTF-8
# values (the join and the encode are single C-level passes); predict writes each row's class INDEX and the runtime maps
# it through classes_, read once after the fit (one numpy take; a list lookup without numpy).

LABELS_TEXT = "text"


def _is_text_labels(y):
    if isinstance(y, (list, tuple)):
        return len(y) > 0 and isinstance(y[0], str)
    dtype = getattr(y, "dtype", None)
    kind = getattr(dtype, "kind", None)
    if kind in ("U", "S"):
        return True
    if kind == "O":  # the first value decides (a pandas Series is indexed by label: iterate, never y[0])
        return isinstance(next(iter(y), None), str)
    return False


def _text_buffer(values, arg="y"):
    """values (a sequence of str) as ONE buffer of NUL-ended UTF-8 values: (bytes, count)."""
    if not isinstance(values, (list, tuple)):
        values = values.tolist()
    n = len(values)
    if n == 0:
        return b"", 0  # no labels: the core refuses the empty y in its words (not a NUL refusal here)
    joined = "\0".join(values)  # TypeError in Python's words when a value is not a str
    if joined.count("\0") != n - 1:
        raise ValueError("%s holds a label with a NUL character, which the core's text labels cannot carry" % arg)
    return (joined + "\0").encode("utf-8"), n


def _labels_in(y):
    """(an _In of the labels, the label kind: LABELS_TEXT or the numeric dtype word)."""
    if _is_text_labels(y):
        if getattr(getattr(y, "dtype", None), "kind", None) == "S":
            values = [v.decode("utf-8") for v in y.tolist()]  # bytes labels: once, as text
        else:
            values = y
        buf, n = _text_buffer(values)
        addr = ctypes.cast(c_char_p(buf), c_void_p).value
        return _In(addr, n, 1, DTYPE_TEXT, buf, True, 1), LABELS_TEXT
    if isinstance(y, (list, tuple)) and _np is None:
        import array
        try:
            packed = array.array("q", y)
        except TypeError:
            packed = array.array("d", y)
        found = _vector_in(packed, "y", _CORE_REALS)
        found.copied = True
        return found, found.dtype
    found = _vector_in(y, "y", _CORE_REALS, integer_to=True)
    return found, found.dtype


# ---- outputs


class Array:
    """A dense array the core wrote, returned when numpy is not installed: a buffer with `__array_interface__`
    (`numpy.asarray(a)` is a view, no copy), `shape`, `dtype`, `tolist()`, `tobytes()`, indexing through its
    memoryview, and (Python 3.12+) the buffer protocol."""

    __slots__ = ("_buf", "_c", "_view", "shape", "typestr", "__weakref__")

    def __init__(self, buf, typestr, shape):
        # buf: a bytearray of at least the array's bytes (one byte for an empty array); _c: a ctypes view of the same
        # memory, whose address the core writes to
        self._buf = buf
        self._c = (ctypes.c_char * len(buf)).from_buffer(buf)
        self.typestr = typestr
        self.shape = tuple(shape)
        code = _CODE_OF_TYPESTR[typestr]
        n = _ITEM[code]
        for s in self.shape:
            n *= s
        self._view = memoryview(buf)[:n].cast(_FORMAT[code], self.shape)

    @property
    def address(self):
        return ctypes.addressof(self._c)

    @property
    def __array_interface__(self):
        return {"version": 3, "shape": self.shape, "typestr": self.typestr, "data": (self.address, False),
                "strides": None}

    def __buffer__(self, flags):  # PEP 688 (Python 3.12+)
        return self._view

    @property
    def dtype(self):
        return self.typestr

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        n = 1
        for s in self.shape:
            n *= s
        return n

    def __len__(self):
        return self.shape[0] if self.shape else 0

    def __getitem__(self, index):
        return self._view[index]

    def tolist(self):
        return self._view.tolist()

    def tobytes(self):
        return self._view.tobytes()

    def __eq__(self, other):
        if isinstance(other, Array):
            return self.typestr == other.typestr and self.shape == other.shape and self.tobytes() == other.tobytes()
        return NotImplemented

    __hash__ = None

    def __reduce__(self):
        return (_array_from_bytes, (self.tobytes(), self.typestr, self.shape))

    def __repr__(self):
        return "Array(%r, dtype=%r, shape=%r)" % (self.tolist(), self.typestr, self.shape)


_CODE_OF_TYPESTR = {v: k for k, v in _TYPESTR.items()}


def _array_from_bytes(data, typestr, shape):
    return Array(bytearray(data) if data else bytearray(1), typestr, shape)


def _empty(code, shape):
    """(the language array, its address): numpy.empty when numpy is importable (no fill), else an Array over a
    bytearray (zero-filled by Python)."""
    if code == DTYPE_DATETIME_NS:
        code = DTYPE_I64  # nanoseconds as int64 words (numpy: viewed as datetime64[ns] by the caller of _empty)
    if code == DTYPE_TEXT or code not in _TYPESTR:
        code = DTYPE_F64
    if _np is not None:
        out = _np.empty(shape, dtype=_TYPESTR[code])
        return out, out.__array_interface__["data"][0]
    n = _ITEM[code]
    for s in shape:
        n *= s
    if code in (DTYPE_C64, DTYPE_C128):
        # no complex memoryview format: the (re, im) parts as a last axis of 2 (the same bytes)
        out = Array(bytearray(max(n, 1)), _TYPESTR[DTYPE_F32 if code == DTYPE_C64 else DTYPE_F64], tuple(shape) + (2,))
        return out, out.address
    out = Array(bytearray(max(n, 1)), _TYPESTR[code], shape)
    return out, out.address


def _texts_of(buf):
    """NUL-ended UTF-8 values -> a list of str (one split)."""
    return buf.decode("utf-8").split("\0")[:-1]


def _as_language(values):
    """A list of str as numpy's str array (scikit-learn's classes_ form) when numpy is importable."""
    return _np.asarray(values) if _np is not None else list(values)


# ---- values: Python values -> the core's named values (capi/mojolearn_core.h "named parameter values")


class _Named:
    """The named values of one call: built once per call, their C arrays made by `c()` for the call only."""

    __slots__ = ("keys", "kinds", "numbers", "integers", "texts", "tuples", "handles", "keep")

    def __init__(self):
        self.keys, self.kinds, self.numbers, self.integers = [], [], [], []
        self.texts, self.tuples, self.handles, self.keep = [], [], [], []

    def push(self, key, kind, number=0.0, integer=0, text=None, tuple_addr=None, handles_addr=None):
        self.keys.append(key)
        self.kinds.append(kind)
        self.numbers.append(number)
        self.integers.append(integer)
        self.texts.append(text)
        self.tuples.append(tuple_addr)
        self.handles.append(handles_addr)

    def lend(self, always=()):
        """Mark every ARRAY / INTEGERS / DATETIMES value LENT (ABI 11, decision (q): MOJOLEARN_VALUE_LENT or-ed into its
        kind): the core may keep the pointer for the state's life instead of copying. Only for a constructor's or
        set_params' values, whose buffers the estimator then holds beside its handle (`_held`, `_adopt`). `always`
        (lane wire-gen2, contract A10.4): the params marked "keep": false (manifest "lent"), lent whatever their size
        (the record keeps no copy of them)."""
        if always:
            array = _VALUE["array"]
            names = {n.encode("utf-8") if isinstance(n, str) else n for n in always}
            self.kinds = [k | VALUE_LENT if k == array and key in names else k
                          for k, key in zip(self.kinds, self.keys)]
        # THE LENT RULE (wiring-contracts "## LENT" (1)): only an ARRAY of at least LENT_MIN_ELEMENTS float64 elements,
        # whose address is CONTIGUOUS C-ORDER float64 memory (`_pack_array`: the caller's array by pointer, else its
        # one converted copy, both kept in `held`); a smaller ARRAY, INTEGERS and DATETIMES go without the flag (the
        # core copies them: the flag would mean a copy there anyway)
        array = _VALUE["array"]
        self.kinds = [k | VALUE_LENT if k == array and n >= LENT_MIN_ELEMENTS else k
                      for k, n in zip(self.kinds, self.integers)]

    def c(self):
        """(n, keys, kinds, numbers, integers, texts, tuples address, handles address, keep-alive)."""
        n = len(self.keys)
        if n == 0:
            return 0, None, None, None, None, None, None, None, None
        tuples = (c_void_p * n)(*self.tuples)
        handles = (c_void_p * n)(*self.handles)
        keep = (tuples, handles, self.keep)
        return (n, (c_char_p * n)(*self.keys), (c_int64 * n)(*self.kinds), (c_double * n)(*self.numbers),
                (c_int64 * n)(*self.integers), (c_char_p * n)(*self.texts), ctypes.addressof(tuples),
                ctypes.addressof(handles), keep)


_INT64_MIN, _INT64_MAX = -(2 ** 63), 2 ** 63 - 1
_STR_KIND = _VALUE["str"]
# the value kinds get_param answers by their elements (mojolearn_estimator_get_param_items), and those whose elements
# are doubles
_ITEM_KINDS = frozenset((_VALUE["tuple"], _VALUE["array"], _VALUE["dict"], _VALUE["estimator_list"],
                         _VALUE["integers"], _VALUE["texts"]))
_NUMBER_ITEM_KINDS = frozenset((_VALUE["tuple"], _VALUE["array"], _VALUE["dict"]))


def _lent_now(est):
    """The buffers an estimator's state holds lent right now (its `_lent` values, a snapshot: a set_params replacing
    one releases it from the estimator, not from a state the core cloned from it)."""
    lent = est.__dict__.get("_lent")
    return tuple(lent.values()) if lent else ()


def _pack_held(named, key, value, vtype, held, name):
    """`_pack` of one constructor / set_params value, recording in `held[name]` the objects whose buffers it lends to
    the state (the caller's array itself when it is passed by pointer, else the one converted copy): the estimator
    keeps them beside its handle until the state is freed or the value replaced (ABI 11, decision (q))."""
    start = len(named.keep)
    _pack(named, key, value, vtype)
    held[name] = named.keep[start:]


def _is_bool(x):
    return x is True or x is False or (_np is not None and isinstance(x, _np.bool_))


def _is_int(x):
    if isinstance(x, int):
        return True
    return _np is not None and isinstance(x, _np.integer)


def _is_real(x):
    if isinstance(x, float):
        return True
    return _np is not None and isinstance(x, _np.floating)


def _doubles(named, values):
    """values (a sequence of numbers) as a float64 C array kept alive in `named`: its address."""
    arr = (c_double * len(values))(*values)
    named.keep.append(arr)
    return ctypes.addressof(arr)


def _estimator_list(x):
    """(items, names or None) when x is a list / tuple of estimators (plain, or (name, estimator) pairs; 'drop' /
    'passthrough' where the parameter takes them), else None. It counts as estimators only when one item IS one."""
    if not isinstance(x, (list, tuple)) or not x:
        return None
    named = all(isinstance(e, tuple) and len(e) == 2 and isinstance(e[0], str) for e in x)
    items = [e[1] for e in x] if named else list(x)
    if not any(isinstance(e, _Estimator) for e in items):
        return None
    if not all(isinstance(e, _Estimator) or e in ("drop", "passthrough") for e in items):
        return None
    return items, ("\x1f".join(e[0] for e in x) if named else None)


def _explicit_folds(x):
    """True when x is a list of (train, test) pairs of row-number arrays (a `cv` given as explicit folds)."""
    if not isinstance(x, (list, tuple)) or not x:
        return False
    return all(isinstance(f, (list, tuple)) and len(f) == 2 and not _is_real(f[0]) and not _is_int(f[0])
               for f in x)


def _texts_value(named, key, items):
    """A TEXTS value (ABI 10): the items' UTF-8 bytes, each followed by a NUL, back to back in one buffer."""
    if any("\0" in s for s in items):
        raise ValueError("%s holds a text with a NUL character, which the core's text values cannot carry"
                         % key.decode())
    buf = ("\0".join(items) + "\0").encode("utf-8")
    named.keep.append(buf)
    named.push(key, _VALUE["texts"], integer=len(items), text=buf)


def _integers_value(named, key, a):
    """An INTEGERS value (ABI 10): exact int64 elements by pointer (a vector, or a matrix row-major: its column
    count in `number`), from an integer array (copied once when it is not int64 C order)."""
    _push_array_value(named, key, _VALUE["integers"], _array_in(a, (DTYPE_I64,), (1, 2), key.decode()))


def _push_array_value(named, key, kind, found):
    """One INTEGERS / DATETIMES / ARRAY value of an `_In`: dense row-major int64 / float64 by pointer, or (ABI 14,
    core-admission W-ADM3) any other array as its strided descriptor with MOJOLEARN_VALUE_STRIDED or-ed into the kind
    (a column-major, strided or other-dtype array: the core converts once; nothing is copied here)."""
    named.keep.append(found.keep)
    if found.dtype & (LAYOUT_COLUMN_MAJOR | LAYOUT_STRIDED):
        if found.dtype & LAYOUT_COLUMN_MAJOR:
            src = found.keep[0] if isinstance(found.keep, tuple) else found.keep
            found = _strided_in(src, key.decode())  # a Fortran-order array: described (no copy)
            named.keep.append(found.keep)
        kind |= VALUE_STRIDED
    vector = found.ndim == 1
    named.push(key, kind, number=0.0 if vector else float(found.cols), integer=found.rows * (1 if vector else found.cols),
               tuple_addr=found.addr)


def _datetimes_value(named, key, x):
    """A DATETIMES value (ABI 11, MOJOLEARN_VALUE_DATETIMES 13). ABI 14 (core-admission row 3): a datetime array of
    any unit DESCRIBED with its unit (MOJOLEARN_VALUE_STRIDED); the core converts it to nanoseconds once."""
    _push_array_value(named, key, _DATETIMES_KIND, _strided_in(x, key.decode()))


def _is_integer_array(x):
    dtype = getattr(x, "dtype", None)
    return getattr(dtype, "kind", None) in ("i", "u") and hasattr(x, "__array_interface__")


def _pack(named, key, x, vtype):
    """One Python value as the core's named value `key` (bytes). `vtype`: the parameter's manifest value type where
    it matters (array / tuple / list / dict), else ""."""
    if isinstance(x, (bytes, bytearray)) and "bytes" in str(vtype).split("|"):
        # lane integ2 (lm2b GEN 4): one byte string a parameter takes as bytes (from_checkpoint_bytes' encoded): ONE
        # BYTES value of one item, its bytes as they are
        return _pack_bytes(named, key, [x])
    if x is None:
        named.push(key, _VALUE["None"])
    elif _is_bool(x):
        named.push(key, _VALUE["bool"], number=1.0 if x else 0.0, integer=1 if x else 0)
    elif _is_int(x):
        i = int(x)
        if not _INT64_MIN <= i <= _INT64_MAX:
            # a 64-bit seed in [2**63, 2**64): its decimal text, read exactly by the core where a parameter takes it
            # (the seeds), refused in the parameter's own words elsewhere (lane AUDIT-P3-N-RAND A-1)
            named.push(key, _STR_KIND, text=str(i).encode("ascii"))
        else:
            named.push(key, _VALUE["int"], number=float(i), integer=i)  # exact: the core reads `integers`
    elif _is_real(x):
        named.push(key, _VALUE["float"], number=float(x))
    elif isinstance(x, str):
        if "\0" in x:
            raise ValueError("%s holds a NUL character" % key.decode())
        named.push(key, _STR_KIND, text=x.encode("utf-8"))
    elif isinstance(x, _Estimator):
        # the nested estimator AND the buffers it lent its state NOW (ABI 11, decision (q)): the core's clone borrows
        # them for the clone's life, which a later set_params or close() of the nested estimator does not end
        named.keep.append((x, _lent_now(x)))
        named.push(key, _VALUE["estimator"], integer=x._live())  # the core clones its settings at once
    elif isinstance(x, dict):
        _pack_dict(named, key, x)
    else:
        found = _estimator_list(x)
        if found is not None:
            items, names = found
            if names is not None:
                _check_joined(key, [e[0] for e in x], "the name")
            words = _K.LIST_WORDS
            handles = (c_int64 * len(items))(*[e._live() if isinstance(e, _Estimator) else words[e] for e in items])
            named.keep.append(handles)
            named.keep.append((items, [_lent_now(e) for e in items if isinstance(e, _Estimator)]))
            named.push(key, _VALUE["estimator_list"], integer=len(items),
                       text=names.encode("utf-8") if names is not None else None,
                       handles_addr=ctypes.addressof(handles))
        elif isinstance(x, (tuple, list)) and x and all(isinstance(e, str) for e in x):
            # ABI 10: a list of texts (a categories list, Harmony's reference values, partial_fit's text classes)
            _texts_value(named, key, list(x))
        elif (isinstance(x, tuple) and x and any(e is None for e in x) and "tuple" in str(vtype).split("|")
              and all(e is None or _is_real(e) or (_is_int(e) and not _is_bool(e)) for e in x)):
            # parity-nn W-NN6 (lane parity): a tuple of numbers with None items (Adafactor's eps=(None, 1e-3)) as
            # NUMBERS with NaN for each None; the parameter's core hook reads NaN as None (or refuses it in its words)
            named.push(key, _VALUE["tuple"], number=0.0, integer=len(x),
                       tuple_addr=_doubles(named, [float("nan") if e is None else float(e) for e in x]))
        elif isinstance(x, (tuple, list)) and all(_is_real(e) or (_is_int(e) and not _is_bool(e)) for e in x):
            # a tuple / list of numbers (MinMaxScaler's feature_range, hidden_layer_sizes); an ARRAY where the
            # parameter takes one and not a list
            kind = _VALUE["array"] if _array_only(vtype) else _VALUE["tuple"]
            named.push(key, kind, number=0.0, integer=len(x), tuple_addr=_doubles(named, [float(e) for e in x]))
        elif _is_integer_array(x) and "array" not in (vtype.split("|") if vtype else ()):
            # ABI 10: an integer array where the parameter takes a list (or a method keyword of no stated type):
            # INTEGERS, exact (classes above 2**53, index lists); an "array" parameter keeps its float64 ARRAY form
            _integers_value(named, key, x)
        elif _is_text_labels(x) and not isinstance(x, (list, tuple)):
            # a numpy array of str (or object holding str): TEXTS, once
            values = [v.decode("utf-8") for v in x.tolist()] if x.dtype.kind == "S" else [str(v) for v in x.tolist()]
            _texts_value(named, key, values)
        elif getattr(getattr(x, "dtype", None), "kind", None) == "M" and _np is not None:
            # ABI 11: a datetime array as DATETIMES (int64 nanoseconds, laid out as INTEGERS), converted once
            _datetimes_value(named, key, x)
        elif hasattr(x, "__array_interface__") or (_np is None and _has_buffer(x)):
            _pack_array(named, key, x, vtype)
        elif callable(x):
            # ABI 11 (decision (s)): a Python callable is never called; it travels as CALLABLE with its repr, and the
            # core refuses it in the parameter's own words (never this adapter)
            text = repr(x).replace("\0", "")
            named.keep.append(text)
            named.push(key, _CALLABLE_KIND, text=text.encode("utf-8", "replace"))
        else:
            raise TypeError("%s: a %s is not a value the core takes (a number, a str, a bool, None, a tuple or list "
                            "of numbers or of str, an array, a dict of numbers, an estimator, or a list of "
                            "estimators)" % (key.decode(), type(x).__name__))
    return named


def _array_only(vtype):
    parts = vtype.split("|") if vtype else ()
    return "array" in parts and "tuple" not in parts and "list" not in parts


def _pack_array(named, key, x, vtype):
    """An ARRAY value (a float64 matrix or vector, row-major: its elements, its column count; 0 for a vector), or a
    list of numbers when the parameter takes a list and not an array. One float64 copy at most, once per call. An
    array of rank 3 or more travels in the X_STEPS form (rows its leading axis, cols the rest flattened: a per-filter
    (n_filters, n, n) state-space model array; audit-p3-n-seqss SN5)."""
    a = _array_in(x, (DTYPE_F64,), (1, 2), key.decode())
    vector = a.ndim == 1
    parts = vtype.split("|") if vtype else ()
    if a.dtype & (LAYOUT_COLUMN_MAJOR | LAYOUT_STRIDED) or a.ndim >= 3:
        # ABI 14 (core-admission W-ADM3): another dtype, a Fortran-order or strided array, a rank of 3 or more (the
        # X_STEPS form's per-filter arrays): its descriptor, MOJOLEARN_VALUE_STRIDED; the core converts once
        _push_array_value(named, key, _VALUE["array"], a)
        return
    named.keep.append(a.keep)
    kind = _VALUE["array"] if (not vector or "array" in parts or not parts) else _VALUE["tuple"]
    named.push(key, kind, number=0.0 if vector else float(a.cols), integer=a.rows * (1 if vector else a.cols),
               tuple_addr=a.addr)


def _pack_dict(named, key, x):
    """A DICT (class_weight={0: 1.0, 1: 2.0}, or text keys): text keys joined by the unit separator with their values;
    numeric keys: the keys, then the values."""
    ks = list(x.keys())
    vals = list(x.values())
    if not all(_is_real(v) or _is_int(v) for v in vals):
        raise TypeError("%s: a dict parameter maps keys to numbers" % key.decode())
    if all(isinstance(k, str) for k in ks):
        _check_joined(key, ks, "a key of the dict")
        named.push(key, _VALUE["dict"], integer=len(ks), text="\x1f".join(ks).encode("utf-8"),
                   tuple_addr=_doubles(named, [float(v) for v in vals]))
    elif all(_is_real(k) or _is_int(k) for k in ks):
        named.push(key, _VALUE["dict"], integer=len(ks),
                   tuple_addr=_doubles(named, [float(k) for k in ks] + [float(v) for v in vals]))
    else:
        raise TypeError("%s: a dict parameter's keys are all str or all numbers" % key.decode())


def _check_joined(key, names, what):
    """The names the core takes joined by the unit separator in one NUL-ended text (a DICT's text keys, an
    ESTIMATOR_LIST's names): a name holding a NUL (the core would stop there) or a unit separator (it would split
    there) cannot be carried, refused here in words, the one check the core cannot make (capi/mojolearn_core.h
    MOJOLEARN_VALUE_DICT / _ESTIMATOR_LIST)."""
    for n in names:
        if "\0" in n or "\x1f" in n:
            raise ValueError("%s: %s %r holds a NUL or unit-separator character, which the core's named values cannot "
                             "carry" % (key.decode(), what, n))


def _keywords(given):
    """The named values of a method's keywords given (a tuple of (key bytes, value, vtype)), or None."""
    if not given:
        return None
    named = _Named()
    for key, value, vtype in given:
        _pack(named, key, value, vtype)
    return named


def _with_inputs(named, inputs):
    """A method's ARRAY-VALUED INPUTS passed as its named values (ABI 11, W2 decision (m); the manifest inputs
    offer.KEYWORD_INPUTS): `inputs` a tuple of (name, value), None not given. partial_fit's / any method's `classes`
    by `_pack_classes` (TEXTS, exact INTEGERS or an ARRAY); `lengths` exact INTEGERS; any other (a forecaster's
    `exog`) an ARRAY, a rank-3 one in the X_STEPS form. Returns the named values (a new `_Named` when there were
    none; `named` is never the shared empty one)."""
    for key, value in inputs:
        if value is None:
            continue
        if named is None:
            named = _Named()
        if key == "classes":
            _pack_classes(named, value)
        elif key == "lengths":
            if isinstance(value, (list, tuple)):
                value = _int64_buffer(value, "lengths")
            _integers_value(named, b"lengths", value)
        else:
            if not hasattr(value, "__array_interface__") and _np is not None and not _is_bool(value):
                value = _np.asarray(value, dtype=_np.float64)  # a list / DataFrame: converted once
            _pack_array(named, key.encode("utf-8"), value, "array")
    return named


def _columns(columns, names):
    """X given as its columns one by one (the manifest's "input_names": NonlinearMixedEffects.fit(ID, TIME, DV)):
    one float64 C-order matrix of them, copied ONCE per call (the old package's own stacking); every column None:
    no X."""
    if all(c is None for c in columns):
        return None
    if any(c is None for c in columns):
        raise TypeError("%s are given together" % names.replace("/", ", "))
    if _np is None:
        raise TypeError("%s given column by column need numpy (or pass X with them as its columns)"
                        % names.replace("/", ", "))
    return _np.column_stack([_np.asarray(c, dtype=_np.float64).reshape(-1) for c in columns])


def _given(defaults, values, specs):
    """The keywords of a call that are not their default object (identity: a keyword not passed is its default)."""
    out = None
    for d, v, spec in zip(defaults, values, specs):
        if v is not d:
            if out is None:
                out = []
            out.append((spec[0], v, spec[1]))
    return out


# ---- lane wire-gen (ABI 13, docs/plans/WIRE_WAVE1_CONTRACT.md): values of the neural / language-model surface


def _pack_tensors(named, key, ids):
    """A list of session tensor ids (C52 "list": true) as ONE TENSORS value: integers[i] the count, handles[i] the
    address of the int64 ids (each id given as Python gives it: an int)."""
    ids = list(ids)
    if not all(_is_int(i) and not _is_bool(i) for i in ids):
        # (the core refuses a non-integer id in the parameter's words: an INTEGERS-free list goes as the plain value)
        return _pack(named, key, ids, "")
    arr = (c_int64 * max(len(ids), 1))(*[int(i) for i in ids])
    named.keep.append(arr)
    named.push(key, _TENSORS_KIND, integer=len(ids), handles_addr=ctypes.addressof(arr))
    return named


def _pack_bytes(named, key, items):
    """A list of byte strings that may hold NUL bytes (lm1: TrainedBpeVocabulary(tokens=), from_token_bytes) as ONE
    BYTES value (ABI 13, MOJOLEARN_VALUE_BYTES): integers[i] the count, texts[i] the bytes back to back, handles[i] the
    address of their int64 lengths. One join; nothing decoded."""
    items = [bytes(b) for b in items]
    buf = b"".join(items) or b"\0"
    lengths = (c_int64 * max(len(items), 1))(*[len(b) for b in items])
    named.keep.append((buf, lengths))
    named.push(key, _BYTES_KIND, integer=len(items), text=buf, handles_addr=ctypes.addressof(lengths))
    return named


def _is_bytes_list(x):
    return isinstance(x, (list, tuple)) and bool(x) and all(isinstance(b, (bytes, bytearray)) for b in x)


_DIGEST_ARRAY_DTYPES = ("float32", "float64", "int32", "int64")


def _digest_parts(value):
    """digest(value) through C (lane misc-b2 W-DIGEST, wired by lane integ2): (structure text, items, array). A numeric
    numpy array goes as `value` itself (None, None, value); any other value as the structure text of
    core/runtime_digest_value.mojo's grammar and the arrays inside it as `items` (text, items, None). The one encoder
    of this adapter: it reads the value's structure only, computes nothing."""
    np_ = _np
    arrays = (np_.ndarray, np_.generic) if np_ is not None else ()
    if np_ is not None and isinstance(value, np_.ndarray) and value.dtype.name in _DIGEST_ARRAY_DTYPES:
        return None, None, value
    items = []
    out = []

    def hexs(b):
        return bytes(b).hex()

    def node(v):
        if v is None:
            out.append("N")
        elif isinstance(v, bool):  # (bool before int; a numpy scalar that is no bool / int / float subclass is an item)
            out.append("T" if v else "F")
        elif isinstance(v, int):
            out.append("i%d;" % int(v))
        elif isinstance(v, float):
            out.append("f" + _struct.pack(">d", float(v)).hex())
        elif isinstance(v, str):
            out.append("s%s;" % hexs(v.encode("utf-8", "surrogatepass")))
        elif isinstance(v, (bytes, bytearray)):
            out.append("b%s;" % hexs(v))
        elif isinstance(v, (list, tuple)):
            out.append("l%d;" % len(v))
            for x in v:
                node(x)
        elif arrays and isinstance(v, arrays):
            a = np_.ascontiguousarray(v)
            if a.dtype == np_.bool_:
                # (W-LO1, genfix round 8: a BOOL array is `B<k>;`, lent as its uint8 bytes 0 / 1;
                # core/runtime_digest_value.mojo reads it as "|b1")
                out.append("B%d;" % len(items))
                items.append(a.view(np_.uint8))
            else:
                out.append("a%d;" % len(items))
                items.append(a)
        elif isinstance(v, dict) and type(v) is dict:
            out.append("d%d;" % len(v))
            for k, x in v.items():
                node(k)
                node(x)
        elif isinstance(v, dict) or hasattr(v, "__dict__"):
            fields = [(k, x) for k, x in (v.items() if isinstance(v, dict) else vars(v).items())
                      if isinstance(k, str) and not k.startswith("_")]
            out.append("d%d;" % (len(fields) + 1))
            node("__class__")
            node(type(v).__name__)
            for k, x in fields:
                node(k)
                node(x)
        else:
            out.append("o%s;" % hexs(type(v).__name__.encode("utf-8")))

    node(value)
    return "".join(out), items, None


# ---- lane adapt2 (2026-12-07): the Python idioms of the second wave (tools/ops/adapter_templates/offer.py) ----------


def _lift_dicts(value, cls_name):
    """python_dict_lift (nn2b2 W2): each dict of a list made the class's own object (ParamGroup(**d)); any other item,
    and any value that is no list, as given (the core refuses what it does not take, in its words)."""
    if not isinstance(value, (list, tuple)):
        return value
    cls = _class_for(cls_name)
    return [cls(**v) if isinstance(v, dict) and cls is not None else v for v in value]


def _held_groups(value, cls_name):
    """An optimizer's params (nn2b2 W1 held arrays; W2 its groups): a list of dicts {'params': [arrays], **options} is
    its arrays flattened in group order and one `cls_name` object per dict (ParamGroup(params=<its array count>,
    **options), torch's form); any other value the arrays as given. Returns (held arrays, groups or None)."""
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    if cls_name and items and all(isinstance(g, dict) for g in items):
        cls = _class_for(cls_name)
        held, groups = [], []
        for g in items:  # driver-loop: over the groups (a few, once at construction)
            arrays = g.get("params", [])
            arrays = list(arrays) if isinstance(arrays, (list, tuple)) else [arrays]
            held += arrays
            groups.append(cls(params=len(arrays), **{k: v for k, v in g.items() if k != "params"}))
        return held, groups
    return items, None


def _nest_flat(fields):
    """python_result "flat_dict" (nn2b2 W2): the RESULT fields' dotted names as Python's nested dict (a digit segment
    an int key: torch's state['state'][0]['exp_avg']); a rank-1 field a list, a one-element field its number. Layout
    only: no value is computed."""
    out = {}
    for name, v in fields.items():  # driver-loop: over the RESULT's fields (once per call)
        node = out
        parts = name.split(".")
        for p in parts[:-1]:
            node = node.setdefault(int(p) if p.isdigit() else p, {})
        leaf = parts[-1]
        if hasattr(v, "ndim") and v.ndim == 1 and getattr(v, "size", 0) != 1:
            v = v.tolist()
        elif hasattr(v, "size") and v.size == 1:
            v = v.reshape(()).item() if hasattr(v, "reshape") else v
        node[int(leaf) if leaf.isdigit() else leaf] = v
    return out


def _list_of_items(fields, count):
    """parity-nn W-NN8 (lane parity; manifest attribute "list_of" with a "method": Adafactor.state): the method's named
    RESULT fields "<i>.<name>" as Python's list of `count` dicts (item i's {name: array}; an item the core gave no field
    an empty dict). Arrays stay arrays. Layout only."""
    out = [{} for _ in range(count)]
    for key, v in (fields or {}).items():  # driver-loop: over the RESULT's fields (once per read)
        head, _, leaf = key.partition(".")
        if head.isdigit() and int(head) < count and leaf:
            out[int(head)][leaf] = v
    return out


def _flatten_dict(value):
    """python_dict_flatten (nn2b2 W2): a nested dict argument (an optimizer's state_dict) split into the named array
    block (its arrays by dotted name) and a DICT of its numeric leaves (bools, ints, floats; a tuple / list of numbers
    as numbered leaves): the inverse layout of `_nest_flat`. Returns (arrays by name, numeric leaves by name)."""
    arrays, numbers = {}, {}

    def walk(prefix, v):
        if isinstance(v, dict):
            for k, x in v.items():
                walk("%s.%s" % (prefix, k) if prefix else str(k), x)
        elif isinstance(v, (bool, int, float)):
            numbers[prefix] = float(v)
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (bool, int, float)) for x in v):
            for i, x in enumerate(v):
                numbers["%s.%d" % (prefix, i)] = float(x)
        elif v is None:
            pass  # (an absent value: nothing sent, the core's own)
        else:
            arrays[prefix] = v
    walk("", value)
    return arrays, numbers


def _names_dict(fields, names_field):
    """python_result "names_dict" (lm3c 5: GenerationStream.state_dict): the RESULT's fields as Python's dict, in the
    order its TEXT field `names_field` lists them (that field itself left out)."""
    names = fields.get(names_field)
    names = list(names) if names is not None else [n for n in fields if n != names_field]
    return {n: fields[n] for n in names if n in fields}


def _is_tensor_id(x):
    """A session tensor (C52) as Python gives it: an int id (not a bool), or a list of them; device-tensor dispatch
    (nn-graph2 W3) sends such an argument to the method's tensor form."""
    if isinstance(x, (list, tuple)):
        return bool(x) and all(isinstance(i, int) and not isinstance(i, bool) for i in x)
    return isinstance(x, int) and not isinstance(x, bool)


def _tuple_items(value, defaults):
    """genfix (round 8, manifest "python_tuple_keyword"): Python's ONE tuple argument as the C form's keywords, in order:
    None keeps every default; a tuple / list gives its items (a missing one keeps its default); any other value is
    the first item alone (a GRU's state is h, an LSTM's (h, c)). Layout only."""
    if value is None:
        return tuple(defaults)
    items = tuple(value) if isinstance(value, (tuple, list)) else (value,)
    return tuple(items[k] if k < len(items) else d for k, d in enumerate(defaults))


def _dict_given(given, mapping):
    """genfix (round 8, manifest "dict_keywords" + "python_dict_keyword"): Python's ONE dict argument whose entries
    ARE the call's keywords (a state dict: one array per name), beside the method's own given keywords; the core
    checks every name and shape in its own words. Layout only."""
    out = list(given or [])
    for k, v in dict(mapping).items():
        out.append((str(k).encode("utf-8"), v, "array"))
    return out


def _is_mapping(x):
    """lane parity29: whether a Python argument that is a path OR a mapping of names to arrays (Session.load_weights'
    `path`: a module's state_dict, an OrderedDict) is the mapping. Selection only."""
    return isinstance(x, collections.abc.Mapping)


def _is_bytes_like(x):
    """lane parity29: whether a Python text argument is given as its bytes (bytes, bytearray, memoryview, or an
    array: models.Tokenizer.encode's `text` "str ... or bytes-like"), the method's U8 array form. Selection only."""
    return isinstance(x, (bytes, bytearray, memoryview)) or hasattr(x, "__array_interface__")


def _dict_entry(mapping, key, default):
    """lane parity29 (manifest "dict_keywords" + "python_dict_keyword" on a method with an array block or an
    admission: SCVI.set_state(state)): entry `key` of Python's ONE dict argument, or `default` (the value's default
    object: nothing sent, the core refuses a missing entry in its own words). Layout only."""
    if not isinstance(mapping, dict):
        raise TypeError("the state must be a dict (the one get_state / state_dict returns), got %s"
                        % type(mapping).__name__)
    return mapping.get(key, default)


def _with_arrays(given, pairs):
    """A fit's keywords with its keyword ARRAYS beside them (sparse W.5: UMAP's graph=, a sparse matrix as its
    descriptor; `_fit_keyword_arrays` sends them in the array block): those given (not None) added by name.
    (lane parity29: `given` is `_given`'s list of (key bytes, value, vtype), and so is the answer; genfix round 8's
    `_dict_given` insert had cut this def's line, and its old body read `given` as a dict, which `_given` never makes.)"""
    out = list(given or [])
    for key, v in pairs:
        if v is not None:
            out.append((key.encode("utf-8"), v, "array"))
    return out or None


def _given_value(kw, name):
    """The value of keyword `name` among a call's given keywords (`_given`'s (key bytes, value, vtype)), or None."""
    key = name.encode("utf-8")
    for k, v, _vtype in kw or ():
        if k == key:
            return v
    return None


def _keyword_array_block(slot, kw):
    """lane parity29: a non-fit method's keyword ARRAYS (`slot.array_kw`: Sequential.predict's lengths, graph,
    graph_weight) taken out of its given keywords (`_given`'s (key bytes, value, vtype)) into mojolearn_member_call_named's
    array block under their names (the core matches the names to the declared order, `_array_block`); None not sent.
    Returns (the other keywords, (n, keys, arrays, ranks, shapes, dtypes, keep)). Once per call, over the call's few
    keywords; the arrays are passed by pointer in their own dtype (the core casts once)."""
    pairs, rest = [], []
    for key_b, v, vtype in kw:
        key = key_b.decode("utf-8") if isinstance(key_b, bytes) else key_b
        if key not in slot.array_kw:
            rest.append((key_b, v, vtype))
        elif v is not None:
            pairs.append((key, v))
    specs = tuple((key, 0, (), False, False) for key, _ in pairs)
    na, _k, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(specs, tuple(a for _, a in pairs))
    akeys = (c_char_p * na)(*[key.encode("utf-8") for key, _ in pairs]) if na else None
    return rest, (na, akeys, aaddr, aranks, ashapes, adtypes, (akeep, akeys))


def _rebuild_from_state(cls, params, state):
    """Pickling of a class with no model file (nn2b2: an optimizer, a schedule): a new object of `cls` from its
    get_params(), then its state_dict() loaded back."""
    obj = cls(**params)
    obj.load_state_dict(state)
    return obj


def _pack_value(named, key, x, vtype, reading=None):
    """`_pack` with the readings of the wave-1 surface (the manifest's param "reading" / "path"): a tensor list as
    TENSORS, a path-like object as its text (os.fspath, C58), a list of byte strings as BYTES; anything else `_pack`."""
    if reading == "tensor" and isinstance(x, (list, tuple)):
        return _pack_tensors(named, key, x)
    if reading == "json_text" and x is not None and not isinstance(x, (str, bytes)) and not hasattr(x, "__fspath__"):
        # parity-par W-PAR2 (lane parity): a value the core reads as JSON text, encoded once (lane parity29: a path-like
        # value of a param that takes a dict OR a file is its path, below)
        x = _json.dumps(x)
    if reading == "tuple_texts" and isinstance(x, (list, tuple)):
        # lane integ2 (nn1b W4, "tuple_items": [item types]): a list of tuples as TEXTS, each item the tuple's fields
        # joined by "\x1f" (ints in decimal); the core splits them (load_weights' names)
        x = ["\x1f".join(str(int(f)) if isinstance(f, int) and not isinstance(f, bool) else str(f) for f in t)
             if isinstance(t, (list, tuple)) else t for t in x]
    if hasattr(x, "__fspath__") or (reading == "path" and isinstance(x, bytes)):
        x = os.fspath(x)
        if isinstance(x, bytes):
            x = os.fsdecode(x)
    if _is_bytes_list(x):
        return _pack_bytes(named, key, x)
    return _pack(named, key, x, vtype)


def _x_items(x, form):
    """X of a method whose manifest "x_dtype" is U8 (a text is its UTF-8 bytes, bytes as they are) or I64 (token
    ids), as a 1 x n array in that dtype: the encoding of the text is Python's own str.encode, nothing computed."""
    if form == "U8":
        if isinstance(x, str):
            x = x.encode("utf-8")
        if isinstance(x, (bytes, bytearray, memoryview)):
            data = bytes(x)
            if _np is not None:
                return _np.frombuffer(data, dtype=_np.uint8).reshape(1, len(data)) if data else \
                    _np.zeros((1, 0), dtype=_np.uint8)
            return _array_from_bytes(data, "|u1", (1, len(data)))
        return x
    if form == "I64" and isinstance(x, (list, tuple)):
        if _np is not None:
            return _np.asarray(x, dtype=_np.int64).reshape(1, len(x))
        return _int64_buffer(x, "X")
    return x


def _ragged(items, form):
    """lm1 G4 (manifest "ragged": {"X": "y"}): a list of items as (X, y): X every item back to back (1 x total, each
    item as `_x_items` makes it), y their lengths (int64, d x 1). One join."""
    parts = []
    for it in items:
        if form == "U8":
            parts.append(it.encode("utf-8") if isinstance(it, str) else bytes(it))
        else:
            parts.append([int(v) for v in it])
    lengths = [len(p) for p in parts]
    if form == "U8":
        x = _x_items(b"".join(parts), "U8")
    else:
        flat = [v for p in parts for v in p]
        x = _x_items(flat, "I64")
    if _np is not None:
        y = _np.asarray(lengths, dtype=_np.int64).reshape(len(lengths), 1)
    else:
        y = _int64_buffer(lengths, "lengths")
    return x, y


def _ragged_labels(items):
    """lane parity (manifest "python_ragged": {"y": {"counts": "X", "values": "y"}}, MultiLabelBinarizer.fit(y)):
    Python's iterable of label collections laid out as the C form's two arrays: each collection's label count (float32,
    n x 1) and every label one row after the other (a list, admitted as labels by the runtime). Layout only: no
    arithmetic on the labels, no encoding (the core encodes them). One pass over the collections."""
    counts, values = [], []
    for it in items:
        row = list(it)
        counts.append(len(row))
        values.extend(row)
    if _np is not None:
        return _np.asarray(counts, dtype=_np.float32).reshape(len(counts), 1), values
    import array
    return _array_from_bytes(array.array("f", counts).tobytes(), "<f4", (len(counts), 1)), values


#: a C54 array's role words (wire-core contract A4): input 0, output 1, inout 2
_ARRAY_INOUT_ROLE = 2


def _block_arrays(specs, given, named_keys=None):
    """THE ARRAY BLOCK of mojolearn_member_call_named (C54; wire-core contract A3.1): `specs` the method's declared
    arrays ((name, role, dtype names, optional, variadic), ...); `given` the caller's values in that order (a variadic
    array's value a sequence of arrays, last); `named_keys` the caller's names when the method's arrays are named by
    the caller ("arrays_named": `given` is then a dict). Each array is passed by pointer in its own dtype where the
    method takes that dtype (else converted once, `_function_array`); an INOUT array is passed as it is (the core
    refuses one that is not float32 row-major, in words) with MOJOLEARN_ARRAY_INOUT. Returns (n, keys, arrays,
    ranks, shapes, dtypes, keep); keys NULL when the declared order is used."""
    items = []
    keys = []
    if named_keys is not None:
        spec_of = {s[0]: s for s in specs}
        for name, a in given.items():
            s = spec_of.get(name, (name, 0, (), False, False))
            items.append((name, s, a))
            keys.append(name)
    else:
        for s, a in zip(specs, given):
            if s[4]:
                for item in (a or ()):
                    items.append((s[0], s, item))
            else:
                items.append((s[0], s, a))
    n = len(items)
    if n == 0:
        return 0, None, None, None, None, None, ()
    addrs = (c_void_p * n)()
    ranks = (c_int64 * n)()
    dtypes = (c_int64 * n)()
    shapes = (c_void_p * n)()
    keep = [addrs, ranks, dtypes, shapes]
    for k, (name, s, a) in enumerate(items):
        if a is None:
            ranks[k], dtypes[k] = 0, DTYPE_F32  # an absent optional array: NULL (Python's None)
            continue
        inout = s[1] == _ARRAY_INOUT_ROLE
        accept = tuple(_ANY_TYPECODE.values()) if inout else (_accept_of(s[2]) if s[2] else _CORE_REALS)
        found, rank, shape = _function_array(a, name, accept)
        ext = (c_int64 * max(len(shape), 1))(*shape)
        keep.append((found, ext))
        addrs[k] = found.addr
        ranks[k] = rank
        dtypes[k] = found.dtype | (ARRAY_INOUT if inout else 0)
        shapes[k] = ctypes.addressof(ext)
    c_keys = (c_char_p * n)(*[x.encode("utf-8") for x in keys]) if keys else None
    if c_keys is not None:
        keep.append(c_keys)
    return (n, c_keys, ctypes.addressof(addrs), ranks, ctypes.addressof(shapes), dtypes, keep)


class _Record(dict):
    """A Python result class made from a RESULT (the manifest's "result_class": scipy's OptimizeResult, osqp's results,
    statsmodels' result objects): its fields are the outputs the class names, each readable as an attribute and as a
    key (scipy's form); a "part" (osqp's results.info) is a nested record. Made once per class name (`_record_class`);
    nothing is computed."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value

    def __dir__(self):
        return list(self.keys())

    def __repr__(self):
        return "%s(%s)" % (type(self).__name__, ", ".join("%s=%r" % kv for kv in self.items()))

    def check(self, X, *, method=None, fit=None):
        """The estimator check, as the old package's result objects inherit it (OptimizeResult, QPResult, QPInfo,
        OverlapResult: bindings/mojolearn/_mode.py CheckMixin.check -> bindings/mojolearn/_check_both.py
        `check_estimator`). A result object answers from no fitted model and has none of predict, transform or
        forward, so nothing is compared: the answer is that check's report with ``ran`` False and its reason, in its
        words. No computation.

        Returns
        -------
        dict
            ``format``, ``ran`` (False), ``estimator`` (this class's name), ``method``, ``form`` and ``reason``.
        """
        # (lane parity29: the old check refuses first, in fast mode, with its fast-mode reason; this package exposes
        # no process mode to the adapter, so that branch is not distinguished here)
        name = type(self).__name__
        reason = ("%s has no method %r" % (name, method) if method else
                  "%s has none of predict, transform, forward; name the method to check" % name)
        return {"format": "mojolearn.check-both.v1", "ran": False, "estimator": name, "method": method,
                "form": "fitted-model", "reason": reason}


_RECORD_CLASSES = {}


def _record_class(name, doc=""):
    """The result class `name` (one per name in the process: linprog and minimize answer the same OptimizeResult)."""
    cls = _RECORD_CLASSES.get(name)
    if cls is None:
        cls = type(name, (_Record,), {"__doc__": doc or "The result object %s." % name, "__module__": __name__})
        _RECORD_CLASSES[name] = cls
    return cls


def _make_record(spec, outputs):
    """A record of class spec[0] from `outputs` ({output name: value}): spec = (class name, fields or None (every
    output), ((attribute, part class, {python name: output name}), ...))."""
    name, fields, parts = spec
    cls = _record_class(name)
    rec = cls((f, outputs.get(f)) for f in (fields if fields is not None else outputs))
    for attribute, part, mapping in parts:
        rec[attribute] = _record_class(part)((py, outputs.get(out)) for py, out in mapping)
    return rec


def _decode_text(value, form):
    """An output the manifest marks "text": "json" (the Python value it encodes), "utf8" (a str), "bool" (Python's bool
    for one value, a bool view of the U8 array otherwise), "uint8" (the U8 array as it is). Decoding, never computing."""
    if value is None or form is None or form == "uint8":
        return value
    if form == "bool":
        # (lane wire-gen2, lack-b2 W2: get_support(indices=True) answers int64 positions in the same field: only a U8
        # field is the bool form)
        dt = getattr(value, "dtype", None)
        if dt is not None and getattr(dt, "itemsize", 1) != 1:
            return value
        if isinstance(value, int) or getattr(value, "ndim", 1) == 0:
            return bool(value)
        if _np is not None and hasattr(value, "astype"):
            return value.astype(bool)
        return [bool(v) for v in (value.tolist() if hasattr(value, "tolist") else value)]
    kind = getattr(getattr(value, "dtype", None), "kind", None)
    if isinstance(value, str):
        texts = [value]
    elif kind in ("O", "U", "S") or (isinstance(value, (list, tuple)) and value and isinstance(value[0], str)):
        # a TEXT field (NUL-ended values): its values as str
        texts = [v.decode("utf-8") if isinstance(v, bytes) else str(v)
                 for v in (value.tolist() if hasattr(value, "tolist") else value)]
    else:
        # a U8 field: its bytes as stored (one value; a trailing NUL is the core's end mark)
        raw = value.tobytes() if hasattr(value, "tobytes") else bytes(value)
        texts = [raw[:-1].decode("utf-8") if raw.endswith(b"\0") else raw.decode("utf-8")]
    if form == "json":
        values = [_json.loads(t) for t in texts]
    else:
        values = texts
    return values[0] if len(values) == 1 else values


# ---- the method slots (generated, one per offered method; the core's words read ONCE at import)


class _Method:
    """One offered method of one estimator: its core words (mojolearn_estimator_method), read once at import.
    `shape`: its rows output's form: 1 a vector, 2 a matrix, 3 a vector when one target column and the fit's y was a
    vector ("[n,t]"), 0 no rows output."""

    __slots__ = ("estimator", "name", "shape", "op", "fit_output", "inputs", "output", "output_dtype", "role",
                 "query", "flags", "refused", "takes_y", "outputs", "protocol", "output_key", "x_optional",
                 "result_type", "read_all", "nested", "result_object", "xdtype",
                 # lane wire-gen (ABI 13): the admit call form (C59), the array block (C54), the C55 outputs, decoded
                 # texts and wrapped states, the rank-3 rows output
                 "admit", "arrays", "arrays_named", "out_specs", "texts", "states", "rank3", "sparse_out",
                 # lane wire-gen2 (lack-a2 W10): {fit keyword: its tuple's item count, 0 one array} of the keywords
                 # whose values travel in the array block; nn3b (2): the outputs a RESULT may leave out
                 "array_kw", "absent",
                 # parity-classic W4 (lane parity): {list keyword: the schema's refusal when it holds not one tuple}
                 "array_one")

    def __init__(self, estimator, name, shape, outputs=(), protocol=None, output_key=None, x_optional=False,
                 read_all=False, nested=None, result_object=None, xdtype=None, admit=False, arrays=(),
                 arrays_named=False, out_specs=(), texts=None, states=None, rank3=False, sparse_out=False,
                 array_kw=None, absent=(), array_one=None):
        """`outputs`: the names of a RESULT method's output fields, in the manifest's order; `protocol`: 'len',
        'iter', 'getitem' or 'call' for a method offered as Python's protocol; `output_key`: the key the old surface
        returns the output under (a dict of one entry); `x_optional`: X may be left out (a splitter's split).
        ABI 11 (lane W2-GEN): `read_all` every field of the RESULT is read, by the names the RESULT gives (a rows
        method answered in a RESULT, offer.call_form "result", whose manifest names no output fields); `nested` the
        separator of a nested result ("__": result[a][b] from field "a__b"); `result_object` (class name, ((attribute,
        rank, dtype wanted), ...)): the method answers an object holding those fitted attributes (STL's fit:
        DecomposeResult); `xdtype` "given" or "C64" (the manifest's X dtype that is not a core real)."""
        self.estimator = estimator.encode("utf-8")
        self.name = name.encode("utf-8")
        self.shape = shape
        self.op = self.fit_output = self.inputs = self.output = self.role = self.flags = 0
        self.output_dtype = self.query = -1
        self.takes_y = False
        self.outputs = tuple(outputs)
        self.protocol = protocol
        self.output_key = output_key
        self.x_optional = x_optional
        self.read_all = read_all
        self.nested = nested
        self.xdtype = xdtype
        # lane wire-gen (ABI 13; docs/plans/WIRE_WAVE1_CONTRACT.md G2): `admit` the method is a typed core admission
        # (C59: its values in its params' order, keywords NULL); `arrays` its declared array block ((name, role, dtype
        # names, optional, variadic), ...), `arrays_named` the caller names them (a dict); `out_specs` its C55
        # outputs ((name, kind, text form, class name, per_output), ...); `texts` {output: "json" | "utf8" | "bool" |
        # "uint8"}; `states` {output: class name} of a state output answered in a RESULT; `rank3` a rows output of X's
        # rank-3 shape (n, t, f), written by the core as n x (t * f)
        self.admit = admit
        self.arrays = tuple(arrays)
        self.arrays_named = arrays_named
        self.out_specs = tuple(out_specs)
        self.texts = dict(texts or {})
        self.states = dict(states or {})
        self.rank3 = rank3
        # sparse W.4: a sparse X answers in its own sparse form (the manifest's method "sparse" "output" not dense)
        self.sparse_out = sparse_out
        self.array_kw = dict(array_kw or {})
        self.array_one = dict(array_one or {})
        self.absent = frozenset(absent)
        # several outputs come back as one named tuple (tuple unpacking and attribute access), made once here
        self.result_type = (collections.namedtuple("%s_%s_result" % (estimator, name.strip("_")), self.outputs,
                                                   rename=True) if len(self.outputs) > 1 else None)
        # the result object's class, made once here (attribute access only, as statsmodels' DecomposeResult)
        self.result_object = None
        if result_object is not None:
            cls_name, fields = result_object
            names = tuple(f[0] for f in fields)
            self.result_object = (type(cls_name, (_ResultObject,), {"__slots__": names, "__module__": __name__}),
                                  tuple((f[0], f[0].encode("utf-8"), f[1], f[2]) for f in fields))
        self.refused = "RuntimeError: mojolearn_capi: the package is not loaded"

    def resolve(self):
        op, fo, inputs, output, od, role, query = (c_int64() for _ in range(7))
        rc = _estimator_method(self.estimator, self.name, 0, None, 0, None, byref(op), byref(fo), byref(inputs),
                               byref(output), byref(od), byref(role), byref(query))
        if rc:
            self.refused = _text_of_error("estimator_method", rc)
            return self
        self.op, self.fit_output, self.inputs, self.output = op.value, fo.value, inputs.value, output.value
        self.output_dtype, self.role, self.query = od.value, role.value, query.value
        self.flags = self.query + 1 if self.query >= 0 else 0
        self.takes_y = bool(self.inputs & _IN["y"])
        self.refused = None
        return self


class _ResultObject:
    """The base of a method's result object (the manifest's "result_object": STL's fit answers statsmodels'
    DecomposeResult): its fields are the fitted attributes it names, read once when the method returns."""

    __slots__ = ()

    def __init__(self, **fields):
        for k, v in fields.items():
            object.__setattr__(self, k, v)

    def __repr__(self):
        return "%s(%s)" % (type(self).__name__, ", ".join(self.__slots__))


def _usable(slot):
    if slot.refused is not None:
        raise _exception(slot.refused)


# ---- the estimator


_REQUIRED = object()
_FREED = 0
#: {the core's estimator name: its generated class} (filled once at import by `_Estimator.__init_subclass__`; a name
#: the package offers no class for gets a plain holder class once, `_class_for`)
_CLASSES = {}


def _free(family, handle, lent=None):
    """FREE once (weakref.finalize calls it at most once; close() calls the same finalizer). Construction and free may
    run on any thread (the core's state table locks itself). `lent`: the buffers the state was lent (ABI 11, decision
    (q)), held by the finalizer itself so they outlive the state whatever order the collector takes."""
    _member_free(family, handle)


def _class_name(state):
    """The Python class name of a state (ABI 11 mojolearn_estimator_class, the text buffer protocol: the length
    first)."""
    length = c_int64(0)
    rc = _estimator_class(state, None, 0, byref(length))
    if rc:
        _raise("estimator_class", rc)
    buf = ctypes.create_string_buffer(length.value + 1)
    rc = _estimator_class(state, ctypes.addressof(buf), length.value + 1, byref(length))
    if rc:
        _raise("estimator_class", rc)
    return buf.raw[:length.value].decode("utf-8")


def _class_for(name):
    """The generated class of a core estimator name; for a name this package offers no class for (an estimator the
    Python rule leaves out), a plain holder class made once: it holds and frees the state, answers get_params
    empty and refuses nothing the core does not."""
    cls = _CLASSES.get(name)
    if cls is None:
        cls = type(name, (_Estimator,), {"_NAME": name, "_PARAMS": (), "__module__": __name__,
                                         "__doc__": "A %s state this package offers no class for." % name})
    return cls


def _wrap_state(family, state, cls=None, fitted=True, lent=None):
    """A state the core minted for this process (a model load, a handle-valued attribute) as an estimator of ITS
    class (`cls`, or the class `_class_name` names), its parameters read once as the state holds them. The state is
    freed (never leaked) when the wrapping fails. `lent`: the buffers the minting state was lent (a handle-valued
    attribute's states are clones that borrow them: ABI 11 decision (q)), held until this state is freed."""
    try:
        if cls is None:
            cls = _class_for(_class_name(state))
    except BaseException:
        _member_free(family, state)
        raise
    obj = cls.__new__(cls)
    d = obj.__dict__
    d["_handle"] = 0
    try:
        obj._adopt(family, state, fitted=fitted, lent=lent)
    except BaseException:
        _release_adopted(obj, family, state)
        raise
    d["_extra"] = None
    for name, dflt in zip(cls._PARAMS, cls._DEFAULTS):
        try:
            d[name] = obj._core_param(name)
        except Exception:  # noqa: BLE001 - a parameter the core keeps no value for keeps its default
            d[name] = None if dflt is _REQUIRED else dflt
    if fitted:
        obj._restore_labels()
    return obj


class _Attribute:
    """A fitted attribute of a generated class, read BY NAME from the core at its first read after a fit (a
    non-data descriptor: the value is then kept in the instance dict, so later reads cost a dict hit; a fit clears
    it). rank: 0 a scalar, 1 a vector, 2 a matrix, -1 a list attribute; want: the dtype word it is presented in, -1
    as stored."""

    def __init__(self, name, rank, want, doc=""):
        self.name = name
        self.key = name.encode("utf-8")
        self.rank = rank
        self.want = want
        self.__doc__ = doc

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        value = obj._read_attribute(self.key, self.rank, self.want)
        d = obj.__dict__
        d[self.name] = value
        d["_cached"].append(self.name)
        return value


class _LiveAttribute:
    """parity-nn W-NN9 (lane parity): an attribute named like a parameter whose value the core reads (a state's h
    after forward, a session's state): a DATA descriptor over the attribute's own descriptor `inner`, so a read answers
    the core's current value, never the construction value the instance dict keeps (get_params reads that one). Each
    read asks the core (the value changes between calls); an assignment sets the parameter's value, as before."""

    def __init__(self, name, inner):
        self.name = name
        self.inner = inner
        self.__doc__ = getattr(inner, "__doc__", None)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        d = obj.__dict__
        missing = object()
        kept = d.get(self.name, missing)
        try:
            return self.inner.__get__(obj, cls)
        finally:
            # the inner descriptor caches its read in the instance dict: the construction value goes back there
            if kept is missing:
                d.pop(self.name, None)
            else:
                d[self.name] = kept
            cached = d.get("_cached")
            if cached and cached[-1] == self.name:
                cached.pop()

    def __set__(self, obj, value):
        obj.__dict__[self.name] = value


class _StateAttribute(_Attribute):
    """A HANDLE-VALUED fitted attribute (the manifest's "state": a search's best_estimator_, a GP's kernel_, a
    meta-estimator's estimators_): read through mojolearn_estimator_result at its first read after a fit, each handle
    wrapped in ITS class (mojolearn_estimator_class; ABI 11), a list attribute as a list. Each wrapped estimator owns
    its new state and frees it."""

    def __init__(self, name, doc=""):
        super().__init__(name, 0, -1, doc)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        value = obj._read_state(self.key)
        d = obj.__dict__
        d[self.name] = value
        d["_cached"].append(self.name)
        return value


class _ResultAttribute(_Attribute):
    """A meta-estimator's RESULT attribute (ABI 11, audit-p3-e0b SHARED NEED B: a search's cv_results_, best_params_,
    best_index_, best_score_; named_estimators_, ...): read through mojolearn_estimator_result at its first read after a
    fit (`_read_result`), then kept as any fitted attribute."""

    def __init__(self, name, doc=""):
        super().__init__(name, 0, -1, doc)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        value = obj._read_result(self.key)
        d = obj.__dict__
        d[self.name] = value
        d["_cached"].append(self.name)
        return value


class _NoneAttribute:
    """A fitted attribute that is always Python's None (the manifest's "none": true): no C call."""

    def __init__(self, name, doc=""):
        self.name = name
        self.__doc__ = doc

    def __get__(self, obj, cls=None):
        return self if obj is None else None


class _SelfAttribute:
    """An attribute that is the estimator itself (the manifest's "self": statsmodels' Results.model of a fitted
    UnobservedComponents): no C call."""

    def __init__(self, name, doc=""):
        self.name = name
        self.__doc__ = doc

    def __get__(self, obj, cls=None):
        return self if obj is None else obj


class _MethodAttribute(_Attribute):
    """A fitted attribute Python spells as a zero-argument METHOD (the manifest's "python_method": CNNClassifier's
    weights()): the same by-name read, through a call."""

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        key, rank, want = self.key, self.rank, self.want
        return lambda: obj._read_attribute(key, rank, want)


class _PropertySetter:
    """A Python property whose assignment is a method of the C form (nn-graph W5: GCNConv's `layer.cached = v` is
    set_cached(v)); reading it reads the fitted attribute of the same name when the class has one, else the value
    last assigned. The adapter forwards; the core checks and stores."""

    def __init__(self, name, method):
        self.name = name
        self.method = method
        self.key = "_set_" + name

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        if self.key in obj.__dict__:
            return obj.__dict__[self.key]
        raise AttributeError(self.name)

    def __set__(self, obj, value):
        getattr(obj, self.method)(value)
        obj.__dict__[self.key] = value


class _DictAttribute(_Attribute):
    """A float64 block the manifest marks "dict_keys" (lack-b3 W-DICT: RadiusNeighbors' effective_metric_params_):
    Python's dict of those keys over the values read, in order (0 values: {}). Decoding, never computing."""

    def __init__(self, name, keys, doc=""):
        super().__init__(name, 1, -1, doc)
        self.keys = tuple(keys)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        values = obj._read_attribute(self.key, 1, -1)
        flat = values.ravel().tolist() if hasattr(values, "ravel") else list(values or ())
        return dict(zip(self.keys, flat))


class _ParamAttribute:
    """An attribute that IS a construction value (nn2b2 W2, the manifest's attribute "param": an optimizer's momentum,
    a schedule's device): the instance's own parameter attribute answers it where the constructor set one (it shadows
    this non-data descriptor); a state the core made (a load, a handle-valued attribute) answers get_params()[name]."""

    def __init__(self, name, doc=""):
        self.name = name
        self.__doc__ = doc

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        return obj.get_params(deep=False)[self.name]


class _SentinelAttribute(_Attribute):
    """An integer attribute whose `sentinel` entries are Python's None (lack-b2 W9: OneHotEncoder.drop_idx_, -1 a
    column with nothing dropped) and whose empty array is None (drop=None): an object array then, as scikit-learn's."""

    def __init__(self, name, rank, want, sentinel, doc=""):
        super().__init__(name, rank, want, doc)
        self.sentinel = sentinel

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        value = obj._read_attribute(self.key, self.rank, self.want)
        items = value.tolist() if hasattr(value, "tolist") else value
        if not isinstance(items, list):
            return None if items == self.sentinel else items
        if not items:
            return None
        if self.sentinel not in items:
            return value
        out = [None if v == self.sentinel else v for v in items]
        return _np.asarray(out, dtype=object) if _np is not None else out


class _TextAttribute(_Attribute):
    """A U8 / TEXT fitted attribute the manifest marks "text": "json" (its JSON document as the Python value) or
    "utf8" (a str), decoded once at its first read after a fit (lm1 G2)."""

    def __init__(self, name, form, doc=""):
        super().__init__(name, -1, -1, doc)
        self.form = form

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        dtype, rows, cols, data = obj._attribute_bytes(self.key)
        if dtype == DTYPE_TEXT:
            value = _decode_text(_texts_of(data), self.form)
        else:
            value = _decode_text(data, self.form)
        d = obj.__dict__
        d[self.name] = value
        d["_cached"].append(self.name)
        return value


class _RaggedAttribute(_Attribute):
    """A list of byte strings (lm1 G5, the manifest's "ragged_lengths": TrainedBpeVocabulary.tokens): the core splits
    the U8 block by its lengths block and serves it as a list attribute; each item read as its bytes."""

    def __init__(self, name, doc=""):
        super().__init__(name, -1, -1, doc)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        items = obj._read_attribute(self.key, -1, -1)
        value = [bytes(it.tobytes() if hasattr(it, "tobytes") else it) for it in items]
        d = obj.__dict__
        d[self.name] = value
        d["_cached"].append(self.name)
        return value


class _Compose:
    """An attribute that is one object made of other fitted attributes and parameters (the manifest's "compose":
    hmmlearn's monitor_ as a ConvergenceMonitor of history / iter / converged and tol / n_iter / verbose): a
    types.SimpleNamespace of the attribute reads (each read once, by name) and the parameter values."""

    def __init__(self, name, fields, params, doc="", cls_name=None):
        # fields: ((python name, attribute name, rank, dtype wanted), ...); params: ((python name, parameter), ...);
        # cls_name (lane wire-gen, misc-b W5): the object's Python class (seqmc.ConvergenceMonitor), made once by name
        self.name = name
        self.fields = tuple((f[0], f[1].encode("utf-8"), f[2], f[3]) for f in fields)
        self.params = tuple(params)
        self.cls = _record_class(cls_name) if cls_name else None
        self.__doc__ = doc

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        import types
        values = {py: obj._read_attribute(key, rank, want) for py, key, rank, want in self.fields}
        values.update((py, obj.__dict__.get(param)) for py, param in self.params)
        value = self.cls(values) if self.cls is not None else types.SimpleNamespace(**values)
        d = obj.__dict__
        d[self.name] = value
        d["_cached"].append(self.name)
        return value


class _Unavailable:
    """A runtime method the class does not offer (the manifest's "model_file": false: the core writes no model file
    for this class, so save / load are not this class's): reading it raises AttributeError with the reason, so
    hasattr() answers False (scikit-learn's available_if form)."""

    def __init__(self, reason):
        self.reason = reason

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, cls=None):
        raise AttributeError("%s has no %s: %s" % ((cls or type(obj)).__name__, getattr(self, "name", "method"),
                                                   self.reason))


class _Estimator:
    """The base of every generated estimator class: scikit-learn's surface over one core state.

    The state is made at construction (the constructor's checks run then, in the core's words) and freed once: by
    `close()` or when the estimator is collected. Parameters are the constructor's keyword arguments, kept as
    attributes (scikit-learn's convention, read by get_params and clone); a parameter not passed keeps the core's
    default and is not sent. Fitted attributes are read from the core by name.
    """

    _NAME = ""
    _NAME_B = b""
    _PARAMS = ()
    _PARAM_KEYS = ()
    _PARAM_SET = frozenset()
    _DEFAULTS = ()
    _VALUE_TYPES = {}
    _GRID_PARAMS = frozenset()
    # the parameters that may take explicit (train, test) folds (the manifest's "reading": "folds"; none yet)
    _FOLD_PARAMS = frozenset()
    # the constructor takes **kwargs (another library's spelling of a parameter: the manifest's "kwargs")
    _KWARGS = False
    # a user subclass's own constructor parameters (set by __init_subclass__; never sent to the core)
    _OWN_PARAMS = ()
    # a user subclass's own constructor signature (None: the generated class's, _PARAMS)
    _SIGNATURE = None
    _ATTRIBUTE_NAMES = ()
    _FIT = None
    _estimator_type = None
    # ABI 11 (the manifest's "construct_input": "data"): the constructor takes the data first and fits (no fit is
    # offered: WaveletPacket(data, ...)); None for every other class
    _CONSTRUCT_INPUT = None
    # lane wire-gen (nn3 "construct_with"): the constructor parameters of reading "named_arrays", handed to a method's
    # named array block after the construction (`_construct_with`), never sent as a value of the construction
    _DELIVERED = frozenset()
    #: parity-par W-PAR2: the parameters the core reads as JSON text (the manifest's "json_text")
    _JSON_TEXT_PARAMS = frozenset()
    # the manifest's "model_file" (None: the manifest predates the key; the core decides) and "model_format" tag
    _MODEL_FILE = None
    _MODEL_FORMAT = None

    def __init_subclass__(cls, **kwargs):
        """Once per generated class: the parameter keys encoded, and the default objects of its constructor (a
        parameter whose value IS its default object was not passed, and is not sent); the class registered under its
        name (a loaded model or a handle-valued attribute is wrapped in ITS class: `_class_for`)."""
        super().__init_subclass__(**kwargs)
        if "_PARAMS" not in cls.__dict__:
            # a user's subclass of a generated class keeps its base's tables; the parameters its own __init__ adds
            # (scikit-learn reads a subclass's signature) are its own: get_params, clone and pickling carry them,
            # the core never sees them. Read once, at class creation.
            init = cls.__dict__.get("__init__")
            if init is not None:
                import inspect
                names = [p.name for p in inspect.signature(init).parameters.values()
                         if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
                cls._OWN_PARAMS = tuple(n for n in names if n not in cls._PARAM_SET)
                cls._SIGNATURE = tuple(names)  # what get_params answers and clone / pickling construct with
            return
        cls._NAME_B = cls._NAME.encode("utf-8")
        cls._PARAM_KEYS = tuple(p.encode("utf-8") for p in cls._PARAMS)
        cls._PARAM_SET = frozenset(cls._PARAMS)
        _CLASSES.setdefault(cls._NAME, cls)
        init = cls.__dict__.get("__init__")
        if init is None:
            return
        code = init.__code__
        names = code.co_varnames[1:code.co_argcount + code.co_kwonlyargcount]
        if cls._CONSTRUCT_INPUT is not None and names[:1] == (cls._CONSTRUCT_INPUT,):
            names = names[1:]  # the data the constructor fits on: not a parameter
        if tuple(names) != tuple(cls._PARAMS):
            raise TypeError("mojolearn_capi: %s.__init__ takes %s, its parameter table %s"
                            % (cls.__name__, names, cls._PARAMS))
        positional = code.co_varnames[1:code.co_argcount]
        defaults = dict(zip(positional[len(positional) - len(init.__defaults__ or ()):], init.__defaults__ or ()))
        defaults.update(init.__kwdefaults__ or {})
        cls._DEFAULTS = tuple(defaults.get(p, _REQUIRED) for p in cls._PARAMS)

    # ---- construction and lifetime

    def _construct(self, values, extra=None):
        """`extra`: the alias keywords of a class whose constructor takes **kwargs (the manifest's "kwargs": another
        library's spelling of a parameter, which the core maps onto the class's own: GradientBoosting)."""
        d = self.__dict__
        d["_handle"] = 0
        for name, v in zip(self._PARAMS, values):
            d[name] = v
        d["_extra"] = dict(extra) if extra else None
        self._make(values)

    def _make(self, values):
        """A new state from the given values (those that are not their default object)."""
        cls = type(self)
        named = _Named()
        grids = []
        held = {}
        for key, name, v, dflt in zip(cls._PARAM_KEYS, cls._PARAMS, values, cls._DEFAULTS):
            if v is dflt or name in cls._DELIVERED:
                continue
            if name in cls._GRID_PARAMS:
                grids.append((name, v))  # handed to the core entry by entry after the construction
            elif name in cls._FOLD_PARAMS and _explicit_folds(v):
                grids.append((name, v))  # explicit (train, test) folds: handed fold by fold after the construction
            else:
                if name in cls._JSON_TEXT_PARAMS and v is not None and not isinstance(v, str):
                    # parity-par W-PAR2 (lane parity): a parameter the core reads as JSON text (Worker's address pair,
                    # expected_commits), encoded once per construction, as a function's json_text params
                    v = _json.dumps(v)
                _pack_held(named, key, v, cls._VALUE_TYPES.get(name, ""), held, name)
        extra = self.__dict__.get("_extra")
        if extra:
            for k, v in extra.items():
                _pack_held(named, k.encode("utf-8"), v, "", held, k)
        named.lend(getattr(cls, "_LENT_PARAMS", ()))  # ABI 11: every ARRAY / INTEGERS value is lent (held beside the handle)
        family, state = c_int64(-1), c_int64(0)
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        rc = _new_with_handles(cls._NAME_B, n, keys, kinds, numbers, integers, texts, tuples, handles, byref(family),
                               byref(state))
        if rc:
            _raise("estimator_new", rc)
        self._adopt(family.value, state.value, lent=held)
        for name, g in grids:
            if name in cls._GRID_PARAMS:
                self._grids(name, g)
            else:
                self._give_folds(g)

    def _adopt(self, family, state, fitted=False, lent=None):
        """Hold a state the core minted (a construction, a clone, a model load): its finalizer, its capabilities and
        its lock (the process-wide one unless its kind is MOJOLEARN_GIL_FREE). `lent` ({parameter: the objects whose
        buffers its value lends}, ABI 11 decision (q)): held beside the handle (and by the finalizer) until the state
        is freed; set_params replaces a parameter's entry in place when the core took its new value."""
        d = self.__dict__
        for name in d.get("_cached", ()):  # a state made again (a grid parameter set after a fit): its fitted values go
            d.pop(name, None)
        lent = {} if lent is None else lent
        fin = weakref.finalize(self, _free, family, state, lent)
        fin.atexit = False  # at exit the process takes the core's table with it; no C call into a closing runtime
        d.update(_handle=state, _family=family, _finalizer=fin, _fitted=fitted, _labels=None, _classes=None,
                 _y_matrix=False, _pending=None, _cached=[], _grid_entries=None, _lent=lent)
        mask = c_int64(0)
        rc = _member_capabilities(family, state, byref(mask), None, None)
        if rc:
            _raise("member_capabilities", rc)
        d["_mask"] = mask.value
        d["_lock"] = _lock_for(mask.value)

    def _grids(self, key, grid):
        """A search's param_grid / param_distributions, or a ParameterGrid's (one dict of candidate lists, or a list
        of them): each (dict, key) entry to the core (mojolearn_estimator_grid), which checks the candidates in its
        words. The entries are kept in the order given (a grid's candidates come back as positions into them)."""
        nested = next((v for v in (self.__dict__[p] for p in self._PARAMS) if isinstance(v, _Estimator)), None)
        types = type(nested)._VALUE_TYPES if nested is not None else {}
        dicts = (grid,) if isinstance(grid, dict) else grid
        entries = []
        for i, entry in enumerate(dicts):
            if not isinstance(entry, dict):
                raise TypeError("%s: a grid is a dict of candidate lists, or a list of them" % key)
            for k, candidates in entry.items():
                if isinstance(candidates, str) or not hasattr(candidates, "__len__"):
                    raise TypeError("%s: the candidates of %s are a list or a tuple" % (key, k))
                named = _Named()
                kb = k.encode("utf-8")
                for c in candidates:
                    _pack(named, kb, c, types.get(k, ""))
                n, _keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
                with self._lock:
                    rc = _grid(self._handle, i, kb, n, kinds, numbers, integers, texts, tuples, handles)
                if rc:
                    _raise("estimator_grid", rc)
                entries.append((k, candidates))
        self.__dict__["_grid_entries"] = entries

    def _give_folds(self, folds):
        """Explicit folds of a `cv` parameter (a list of (train, test) row-number arrays): each to the core in order
        (mojolearn_estimator_folds), as int64 row numbers by pointer (copied once when they are another dtype)."""
        with self._lock:
            h = self._live()
            for i, (train, test) in enumerate(folds):  # driver-loop: over the folds (a few, once per construction)
                tr = _vector_in(train, "cv train rows", (DTYPE_I64,))
                te = _vector_in(test, "cv test rows", (DTYPE_I64,))
                if (tr.dtype | te.dtype) & LAYOUT_STRIDED:
                    # (mojolearn_estimator_folds takes int64 row numbers by pointer and no strided descriptor: nothing
                    # is converted here; WIRE_MOVE_CONTRACT.md B lists the descriptor form as owed)
                    raise TypeError("cv folds are int64 row numbers: a list of ints or a contiguous int64 array")
                rc = _folds(h, i, ctypes.cast(tr.addr, _PI) if tr.addr else None, tr.rows,
                            ctypes.cast(te.addr, _PI) if te.addr else None, te.rows)
                if rc:
                    _raise("estimator_folds", rc)

    def _live(self):
        h = self.__dict__.get("_handle", 0)
        if h == _FREED:
            raise ValueError("this %s was closed (close()): make it again" % self._NAME)
        return h

    def close(self):
        """Free the estimator's native state now (it is freed when the estimator is collected otherwise). Safe to call
        twice; a closed estimator refuses every later call."""
        d = self.__dict__
        fin = d.get("_finalizer")
        if fin is not None and d.get("_handle", 0):
            with d["_lock"]:
                d["_handle"] = _FREED
                fin()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- scikit-learn's parameter surface

    def __setattr__(self, name, value):
        """Setting a parameter attribute (scikit-learn allows `est.alpha = 2.0`) takes effect at the next fit, as in
        scikit-learn: it is sent to the core then."""
        d = self.__dict__
        if name in self._PARAM_SET and "_handle" in d:
            d[name] = value
            pending = d["_pending"]
            if pending is None:
                d["_pending"] = {name}
            else:
                pending.add(name)
            return
        object.__setattr__(self, name, value)

    @classmethod
    def _get_param_names(cls):
        return sorted(cls._SIGNATURE if cls._SIGNATURE is not None else cls._PARAMS)

    def get_params(self, deep=True):
        """The estimator's parameters, by name: the values it was made with (scikit-learn's get_params). With
        deep=True a nested estimator's parameters are included as `name__key`."""
        d = self.__dict__
        out = {}
        names = self._SIGNATURE if self._SIGNATURE is not None else self._PARAMS
        for name in names:
            value = d[name] if name in self._PARAM_SET else getattr(self, name, None)
            out[name] = value
            if deep and hasattr(value, "get_params") and not isinstance(value, type):
                for k, v in value.get_params(deep=True).items():
                    out["%s__%s" % (name, k)] = v
        if deep:
            # the named members of a list parameter (scikit-learn's _BaseComposition: VotingClassifier's
            # estimators=[('lr', ...)] answers 'lr' and 'lr__C'), so a search's grid can name them
            for member, (_param, est) in self._list_members().items():
                if member in out:
                    continue
                out[member] = est
                if hasattr(est, "get_params") and not isinstance(est, type):
                    for k, v in est.get_params(deep=True).items():
                        out["%s__%s" % (member, k)] = v
        return out

    def _list_members(self):
        """{name: (parameter, estimator)} of every list parameter given as (name, estimator) pairs (a
        meta-estimator's `estimators`): the names scikit-learn's get_params(deep=True) and set_params read. Empty for
        an estimator with no such value (one pass over its parameters)."""
        d = self.__dict__
        found = {}
        for name in self._PARAMS:
            value = d[name]
            if isinstance(value, (list, tuple)) and value and all(
                    isinstance(e, tuple) and len(e) == 2 and isinstance(e[0], str)
                    and (isinstance(e[1], _Estimator) or isinstance(e[1], str)) for e in value) and any(
                    isinstance(e[1], _Estimator) for e in value):
                for member, est in value:
                    found.setdefault(member, (name, est))
        return found

    def set_params(self, **params):
        """Set the estimator's parameters (scikit-learn's set_params).

        Each value is checked now and a bad one raises (the constructor's checks), leaving the estimator as it was. A
        fitted estimator keeps its fit, as in scikit-learn: its fitted attributes and predictions stay those of the
        last fit until the next fit, which uses the new values (a ``warm_start`` fit or a ``partial_fit`` continues
        the fit where the estimator supports it). ``name__key`` sets ``key`` on the nested estimator ``name`` (also a
        named member of a list such as ``estimators=[('lr', ...)]``). Returns the estimator."""
        if not params:
            return self
        d = self.__dict__
        nested = {}
        plain = {}
        member_of = self._list_members()
        for key, value in params.items():
            head, sep, rest = key.partition("__")
            if sep and (head in self._PARAM_SET or head in member_of):
                nested.setdefault(head, {})[rest] = value
            elif not sep and key in member_of and key not in self._PARAM_SET:
                # a named member replaced whole (scikit-learn's set_params(lr=LogisticRegression(C=2)), or 'drop')
                param, _ = member_of[key]
                plain[param] = [(n, value if n == key else e) for n, e in plain.get(param, d[param])]
            elif key in self._PARAM_SET:
                plain[key] = value
            elif key in self._OWN_PARAMS:
                object.__setattr__(self, key, value)  # a user subclass's own parameter: the core never sees it
            elif self._KWARGS:
                # a **kwargs class (the manifest's "kwargs"): another library's spelling, which the core maps onto
                # the class's own parameter or refuses in its words
                named, held = _Named(), {}
                _pack_held(named, key.encode("utf-8"), value, "", held, key)
                named.lend(getattr(type(self), "_LENT_PARAMS", ()))
                n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
                with d["_lock"]:
                    rc = _set_params(self._live(), n, keys, kinds, numbers, integers, texts, tuples, handles)
                    if rc:
                        _raise("estimator_set_params", rc)
                    d["_lent"].update(held)  # the value the core took: its buffer held, the old one released
                extra = d.get("_extra") or {}
                extra[key] = value
                d["_extra"] = extra
            else:
                # not a parameter: the core refuses it as scikit-learn does, in its words (the key is what is
                # refused; its value is sent as None so that a value the runtime cannot pack does not raise first)
                named = _pack(_Named(), key.encode("utf-8"), None, "")
                n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
                with d["_lock"]:
                    rc = _set_params(self._live(), n, keys, kinds, numbers, integers, texts, tuples, handles)
                if rc:
                    _raise("estimator_set_params", rc)
                raise ValueError("Invalid parameter %r for estimator %r" % (key, self))  # pragma: no cover
        for head, sub in nested.items():
            if head not in self._PARAM_SET:
                # a named member of a list parameter (VotingClassifier's estimators=[('lr', ...)]: `lr__C`), as
                # scikit-learn's _BaseComposition sets it: on that member, then the list is sent again
                param, member = member_of[head]
                member.set_params(**sub)
                plain.setdefault(param, d[param])
            else:
                d[head].set_params(**sub)
                plain.setdefault(head, d[head])
        if not d["_fitted"]:
            self._send_params(plain)  # checked by the core now, in its words
            return self
        if not set(plain) & (self._GRID_PARAMS | self._FOLD_PARAMS):
            try:
                # ABI 10: a fitted state keeps its fit under the new values (predict answers from it; a partial_fit
                # or a warm start continues it)
                self._send_params(plain)
                return self
            except Exception:  # noqa: BLE001 - told apart below, never swallowed
                pass
        # The core cannot carry this fit into these values (they change what its blocks mean), or a grid / explicit
        # folds value (a state takes those only when it is made): scikit-learn keeps the fit (its attributes and
        # predictions) until the next fit. Every value is checked NOW, by a state made from all of them and freed at
        # once (the construct-stage checks, in the core's words): a bad value is raised here, as the old package's
        # set_params raised it, never hidden until the next fit. The values then take effect at the next fit.
        self._check_values(plain)
        for key, value in plain.items():
            setattr(self, key, value)
        return self

    def _check_values(self, plain):
        """Raise the core's refusal of these values (with the estimator's others) by making a state of them, which is
        freed at once: the construct-stage checks of scikit-learn's constructor, without touching this state. Paid only
        by a set_params whose fit the core cannot carry (once per such call)."""
        d = self.__dict__
        values = {p: plain.get(p, d[p]) for p in self._PARAMS}
        probe = type(self).__new__(type(self))
        probe.__dict__["_handle"] = 0
        try:
            probe._construct(tuple(values[p] for p in self._PARAMS), d.get("_extra"))
        finally:
            probe.close()

    def _send_params(self, plain):
        """{name: value} to the core's set_params (ABI 10: a fitted state keeps its fit), then kept as the
        estimator's attributes. A grid or explicit-folds parameter is handed entry by entry to a NEW state made from
        every value instead (mojolearn_estimator_grid / _folds have no set_params form)."""
        d = self.__dict__
        if set(plain) & (self._GRID_PARAMS | self._FOLD_PARAMS):
            self._replace_state(tuple(plain.get(p, d[p]) for p in self._PARAMS))
            for key, value in plain.items():
                d[key] = value
            return
        named = _Named()
        held = {}
        for key, value in plain.items():
            if key in self._JSON_TEXT_PARAMS and value is not None and not isinstance(value, str):
                value = _json.dumps(value)  # parity-par W-PAR2: as at construction
            _pack_held(named, key.encode("utf-8"), value, self._VALUE_TYPES.get(key, ""), held, key)
        named.lend(getattr(type(self), "_LENT_PARAMS", ()))  # ABI 11: lent until the next set_params of it
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        with d["_lock"]:
            rc = _set_params(self._live(), n, keys, kinds, numbers, integers, texts, tuples, handles)
            if rc:
                _raise("estimator_set_params", rc)
            d["_lent"].update(held)  # in place: the finalizer holds the same dict
            for key, value in plain.items():
                d[key] = value
            pending = d["_pending"]
            if pending:
                pending.difference_update(plain)
            for name in d["_cached"]:  # a fitted attribute may read a setting (scikit-learn reads them at fit)
                d.pop(name, None)
            d["_cached"] = []
            if d["_labels"] == LABELS_TEXT and d["_fitted"]:
                self._read_text_classes()
        # the state's kind may change with a setting (its thread word with it): read once per set_params
        d["_lock"] = _lock_for(self._read_mask())

    def _read_mask(self):
        mask = c_int64(0)
        rc = _member_capabilities(self._family, self._live(), byref(mask), None, None)
        if rc:
            _raise("member_capabilities", rc)
        self.__dict__["_mask"] = mask.value
        return mask.value

    def _restore_settings(self, settings):
        """lane parity29 (manifest "python_dict_settings"): the constructor settings a saved state names (SCVI
        get_state's init_params) set on the estimator before its state is restored, as the old set_state merged them;
        they take effect now (the restore replaces the fit), so the core checks the state against them. None or {}:
        the estimator's own settings. Once per restore."""
        if settings is None:
            return
        if not isinstance(settings, dict):
            raise TypeError("init_params must be a dict")
        self.set_params(**settings)
        if self.__dict__["_pending"]:
            self._apply_pending(carry=False)

    def _apply_pending(self, carry=True):
        """Parameters set as attributes (scikit-learn's `est.alpha = 2.0`), or by set_params on a fitted estimator
        whose fit the core cannot carry, take effect at the next fit, on the SAME state where the core takes them
        (mojolearn_estimator_set_params; ABI 10 carries a fit into them, so a warm_start fit continues it, as
        scikit-learn's does). Before a partial_fit (`carry`), or on an unfitted state, the core's refusal is raised
        in its words. Before a full fit of a fitted state whose fit the core cannot carry into the values: a new
        state made from every value (made FIRST: a value the core refuses raises its words and leaves the estimator
        as it was, its names still pending, so the next fit refuses again, as scikit-learn's does)."""
        d = self.__dict__
        plain = {name: d[name] for name in d["_pending"]}
        if carry or not d["_fitted"]:
            self._send_params(plain)
            return
        try:
            self._send_params(plain)
            return
        except Exception:  # noqa: BLE001 - the full fit replaces the fit: a state made from every value instead
            pass
        self._replace_state(tuple(d[p] for p in self._PARAMS))

    def _replace_state(self, values):
        """This estimator's state replaced by a new one made from `values` (the old one freed). The new state is
        made on a scratch object FIRST, its grid entries and folds included: a refusal raises the core's words and
        leaves this estimator and its state exactly as they were. One construction and one capabilities read, once
        per replacement (a fit after a change the core cannot carry, a grid parameter set)."""
        d = self.__dict__
        cls = type(self)
        fresh = cls.__new__(cls)
        fresh.__dict__["_handle"] = 0
        try:
            fresh._construct(values, d.get("_extra"))
        except BaseException:
            fresh.close()
            raise
        fd = fresh.__dict__
        family, state, entries, lent = fd["_family"], fd["_handle"], fd["_grid_entries"], fd["_lent"]
        fd["_finalizer"].detach()  # the new state is this estimator's now: freed by its finalizer, never the scratch's
        fd["_handle"] = _FREED
        old = d["_finalizer"]
        with d["_lock"]:
            try:
                self._adopt(family, state, lent=lent)  # the new state's lent buffers move with it
            except BaseException:
                _release_adopted(self, family, state)
                raise
            d["_grid_entries"] = entries
            old()

    def _core_param(self, key):
        """get_params()[key] as the core keeps it (mojolearn_estimator_get_param, and for a value with elements
        mojolearn_estimator_get_param_items): an int, float, bool, str or None; a tuple of floats (NUMBERS); a list
        (a vector ARRAY) or a list of rows (a matrix ARRAY); a dict (DICT); a tuple of ints (INTEGERS); a list of
        str (TEXTS); a list of (name, handle) pairs or of handles (ESTIMATOR_LIST); an ESTIMATOR's handle. For tests
        and diagnosis: get_params answers the Python values the estimator holds."""
        kind, number, integer, length, handle = c_int64(), c_double(), c_int64(), c_int64(), c_int64()
        kb = key.encode("utf-8")
        with self._lock:
            h = self._live()
            rc = _get_param(h, kb, byref(kind), byref(number), byref(integer), None, 0, byref(length), byref(handle))
            if rc:
                _raise("estimator_get_param", rc)
            k = kind.value
            if k == _STR_KIND:
                buf = ctypes.create_string_buffer(length.value + 1)
                rc = _get_param(h, kb, byref(kind), byref(number), byref(integer), ctypes.addressof(buf),
                                length.value + 1, byref(length), byref(handle))
                if rc:
                    _raise("estimator_get_param", rc)
                return buf.raw[:length.value].decode("utf-8")
            if k in _ITEM_KINDS:
                return self._core_param_items(h, kb, k, number.value, integer.value)
        if k == _VALUE["int"]:
            return integer.value
        if k == _VALUE["float"]:
            return number.value
        if k == _VALUE["bool"]:
            return number.value != 0
        if k == _VALUE["None"]:
            return None
        if k == _VALUE["estimator"]:
            return handle.value
        return integer.value

    def _core_param_items(self, h, kb, kind, number, count):
        """The elements of a list / array / dict value (mojolearn_estimator_get_param_items: the counts first, then
        one call with buffers of those sizes). Called under the estimator's lock."""
        n, tl = c_int64(0), c_int64(0)
        rc = _get_param_items(h, kb, None, 0, None, 0, None, 0, byref(n), byref(tl))
        if rc:
            _raise("estimator_get_param_items", rc)
        count = n.value
        dict_numeric = kind == _VALUE["dict"] and tl.value == 0
        n_numbers = 2 * count if dict_numeric else (count if kind in _NUMBER_ITEM_KINDS else 0)
        n_ints = count if kind in (_VALUE["estimator_list"], _VALUE["integers"]) else 0
        numbers = (c_double * max(n_numbers, 1))()
        ints = (c_int64 * max(n_ints, 1))()
        texts = ctypes.create_string_buffer(tl.value + 1)
        rc = _get_param_items(h, kb, numbers if n_numbers else None, n_numbers, ints if n_ints else None, n_ints,
                              ctypes.addressof(texts), tl.value + 1, byref(n), byref(tl))
        if rc:
            _raise("estimator_get_param_items", rc)
        words = texts.raw[:tl.value].decode("utf-8").split("\x1f") if tl.value else []
        if kind == _VALUE["tuple"]:
            return tuple(numbers[:count])
        if kind == _VALUE["array"]:
            cols = int(number)
            flat = list(numbers[:count])
            return flat if cols <= 0 else [flat[i:i + cols] for i in range(0, count, cols)]
        if kind == _VALUE["dict"]:
            if dict_numeric:
                return dict(zip(numbers[:count], numbers[count:2 * count]))
            return dict(zip(words, numbers[:count]))
        if kind == _VALUE["integers"]:
            return tuple(ints[:count])
        if kind == _VALUE["texts"]:
            return words
        # an ESTIMATOR_LIST: its handles, with their names when the list was of (name, estimator) pairs
        handles = list(ints[:count])
        return list(zip(words, handles)) if words else handles

    def __repr__(self):
        shown = []
        d = self.__dict__
        for name, dflt in zip(self._PARAMS, self._DEFAULTS):
            v = d.get(name, dflt)
            if v is dflt or _same(v, dflt):
                continue
            shown.append("%s=%r" % (name, v))
        return "%s(%s)" % (self._NAME, ", ".join(shown))

    def __sklearn_is_fitted__(self):
        return bool(self.__dict__.get("_fitted"))

    def __sklearn_tags__(self):
        """scikit-learn's tag protocol (1.6+), read only by scikit-learn (imported here, when it asks)."""
        from sklearn.utils import (ClassifierTags, InputTags, RegressorTags, Tags, TargetTags,
                                   TransformerTags)
        kind = self._estimator_type
        tags = Tags(estimator_type=kind, target_tags=TargetTags(required=kind in ("classifier", "regressor")),
                    input_tags=InputTags(), classifier_tags=ClassifierTags() if kind == "classifier" else None,
                    regressor_tags=RegressorTags() if kind == "regressor" else None)
        if callable(getattr(type(self), "transform", None)):
            tags.transformer_tags = TransformerTags()
        return tags

    # ---- pickling, copy and deepcopy: through the core's export / import (a new state, never a shared handle)

    def __reduce__(self):
        saved = self._save() if self.__dict__.get("_fitted") else None
        params = self.get_params(deep=False)
        extra = self.__dict__.get("_extra")
        if extra:
            params.update(extra)  # a **kwargs class's alias keywords (the manifest's "kwargs")
        return (_restore, (type(self), params, saved))

    def _save(self):
        """Every fitted block of the state (mojolearn_member_export by index) and the labels the core keeps; for a kind
        without MOJOLEARN_CAN_EXPORT (no blocks to export), its model file (mojolearn_model_save), which the core
        refuses in words for a format it does not serve."""
        d = self.__dict__
        if not d["_mask"] & CAN_EXPORT:
            # (the base's save_bytes, never the class's: a class without a model file has `save_bytes` unavailable,
            # and the core then refuses the pickle in its words)
            return {"abi": _K.ABI_VERSION, "schema_hash": _K.SCHEMA_HASH, "model_file": _Estimator.save_bytes(self),
                    "y_matrix": d["_y_matrix"]}
        blocks = []
        classes = c_int64(0)
        with d["_lock"]:
            h = self._live()
            f, o = c_int64(), c_int64()
            rc = _member_shape(d["_family"], h, byref(f), byref(o), byref(classes))
            if rc:
                _raise("member_shape", rc)
            i, count = 0, c_int64(1)
            while i < count.value:
                rows, cols, dtype, name = c_int64(), c_int64(), c_int64(), c_int64()
                rc = _member_export(d["_family"], h, i, BLOCK_BY_INDEX, None, 0, byref(rows), byref(cols),
                                    byref(dtype), byref(name), byref(count))
                if rc:
                    _raise("member_export", rc)
                if count.value == 0:
                    break
                buf = ctypes.create_string_buffer(max(rows.value * cols.value * _ITEM.get(dtype.value, 8), 1))
                rc = _member_export(d["_family"], h, i, BLOCK_BY_INDEX, ctypes.addressof(buf), len(buf), byref(rows),
                                    byref(cols), byref(dtype), byref(name), byref(count))
                if rc:
                    _raise("member_export", rc)
                blocks.append((name.value, rows.value, cols.value, dtype.value,
                               buf.raw[:rows.value * cols.value * _ITEM.get(dtype.value, 8)]))
                i += 1
            labels = None
            if d["_labels"] is not None:
                labels = self._attribute_bytes(b"classes_")
        return {"abi": _K.ABI_VERSION, "schema_hash": _K.SCHEMA_HASH, "classes": classes.value, "blocks": blocks,
                "labels": labels, "label_kind": d["_labels"], "y_matrix": d["_y_matrix"]}

    def _attribute_bytes(self, key):
        """(the stored dtype word, rows, cols, bytes) of an attribute, as stored (dst_dtype -1)."""
        rows, cols, dtype = c_int64(), c_int64(), c_int64()
        h = self._live()
        rc = _attribute(self._NAME_B, h, key, None, 0, -1, byref(rows), byref(cols), byref(dtype))
        if rc:
            _raise("attribute", rc)
        n = rows.value * cols.value * (1 if dtype.value == DTYPE_TEXT else _ITEM.get(dtype.value, 8))
        buf = ctypes.create_string_buffer(max(n, 1))
        if n:
            rc = _attribute(self._NAME_B, h, key, ctypes.addressof(buf), n, -1, byref(rows), byref(cols),
                            byref(dtype))
            if rc:
                _raise("attribute", rc)
        return dtype.value, rows.value, cols.value, buf.raw[:n]

    def _restore_from(self, saved):
        if saved["abi"] != _K.ABI_VERSION or saved["schema_hash"] != _K.SCHEMA_HASH:
            raise ValueError("this %s was saved with C API version %d and schema %d; the loaded library has version %d "
                             "and schema %d: fit it again" % (self._NAME, saved["abi"], saved["schema_hash"],
                                                              _K.ABI_VERSION, _K.SCHEMA_HASH))
        d = self.__dict__
        if "model_file" in saved:
            # the model file of a kind without exported blocks: a loaded state replaces the one made from the
            # parameters (freed), as load_bytes makes it
            data = saved["model_file"]
            family, state = c_int64(-1), c_int64(0)
            src = ctypes.create_string_buffer(data, max(len(data), 1))
            with _PROCESS_LOCK:
                rc = _model_load(ctypes.addressof(src) if len(data) else None, len(data),
                                 _device_word(d.get("device")), byref(family), byref(state))
            if rc:
                _raise("model_load", rc)
            old = d["_finalizer"]
            try:
                self._adopt(family.value, state.value, fitted=True)
            except BaseException:
                _release_adopted(self, family.value, state.value)
                raise
            old()
            d["_y_matrix"] = saved["y_matrix"]
            self._restore_labels()
            return self
        with d["_lock"]:
            h = self._live()
            last = len(saved["blocks"]) - 1
            for i, (name, rows, cols, dtype, data) in enumerate(saved["blocks"]):
                src = ctypes.create_string_buffer(data, max(len(data), 1))
                rc = _member_import(d["_family"], h, name, IMPORT_DONE if i == last else 0, ctypes.addressof(src),
                                    rows, cols, dtype, saved["classes"])
                if rc:
                    _raise("member_import", rc)
            labels = saved["labels"]
            if labels is not None:
                dtype, rows, cols, data = labels
                src = ctypes.create_string_buffer(data, max(len(data), 1))
                count = saved["classes"]
                rc = _member_labels_restore(d["_family"], h, ctypes.addressof(src), count, dtype)
                if rc:
                    _raise("member_labels_restore", rc)
        d.update(_fitted=True, _labels=saved["label_kind"], _y_matrix=saved["y_matrix"])
        if saved["label_kind"] == LABELS_TEXT:
            self._read_text_classes()
        return self

    # ---- fit and calls

    def _fit(self, slot, X, y, w, kw, inputs=None):
        """FIT by slot (fit, fit_predict, fit_transform, partial_fit): X (None for a method without X: a forecaster's
        fit of y; an X-less, y-less fit passes neither), the y the method takes (labels, targets, or a raw y the
        member reads as given), the weights, the fit keywords, and the array-valued inputs (`inputs`: partial_fit's
        `classes`, a forecaster's `exog`, a sequence model's `lengths`, sent as named values: `_with_inputs`); the
        training rows' output of fit_predict / fit_transform from the same call (sized first by
        mojolearn_member_outputs with MOJOLEARN_SIZE_FIT_OUTPUT: from the settings and THIS input, never the last
        fit). A fit method whose outputs are a RESULT is `_named`'s."""
        _usable(slot)
        d = self.__dict__
        if slot.array_kw and kw and any(_given_value(kw, k) is not None for k in slot.array_kw):
            # lane wire-gen2 (lack-a2 W10, contract A3.1 (b)): fit keywords whose values are ARRAYS (GradientBoosting's
            # eval_set, group_id, pairs, ...) travel in the call's array block, the rest as keywords
            return self._fit_keyword_arrays(slot, X, y, w, kw)
        if d["_pending"]:
            self._apply_pending(carry=slot.op == OP_PARTIAL_FIT)  # a full fit replaces the fit: a new state
        x = _NO_IN if (X is None and not slot.inputs & _IN["X"]) else _x_in(X, x3=slot.inputs & _IN["x3"],
                                                                             xdtype=slot.xdtype)
        ya = _NO_IN
        classes = 0
        label_kind = None
        y_matrix = False
        if y is not None and slot.takes_y:
            if slot.inputs & _IN["y_raw"]:
                ya = _array_in(y, _CORE_REALS, (1, 2), "y")  # handed to the member as given (Harmony's batch)
                y_matrix = ya.ndim == 2
            elif slot.inputs & _IN["y_codes"]:
                if not slot.inputs & _IN["y_labels"]:
                    raise NotImplementedError("%s.%s takes class codes, not labels, through the C library"
                                              % (self._NAME, slot.name.decode()))
                ya, label_kind = _labels_in(y)
                classes = CLASSES_LABELS
            else:
                ya, y_matrix = _target_in(y)
        wa = _NO_IN if w is None else _weights_in(w)
        named = _keywords(kw)
        if inputs:
            named = _with_inputs(named, inputs)
        named = named or _EMPTY
        n, keys, kinds, numbers, integers, texts, tuples, _h, keep = named.c()
        steps = x.steps << X_STEPS_SHIFT  # MOJOLEARN_X_STEPS(t) for X of rank 3, 0 for a matrix
        flags = (OP_PARTIAL_FIT if slot.op == OP_PARTIAL_FIT else 0) | steps
        out = None
        dst, dst_rows, dst_cols, dst_dtype = None, 0, 0, 0
        with d["_lock"]:
            h = self._live()
            if slot.fit_output:
                o_rows, o_cols, o_dtype = c_int64(), c_int64(), c_int64(-1)
                rc = _member_outputs(d["_family"], h, slot.fit_output, SIZE_FIT_OUTPUT | steps, x.rows, x.cols,
                                     ya.cols if ya.addr else 0, byref(o_rows), byref(o_cols), byref(o_dtype))
                if rc:
                    _raise("member_outputs", rc)
                code = o_dtype.value if o_dtype.value >= 0 else (slot.output_dtype if slot.output_dtype >= 0
                                                                 else DTYPE_F32)
                if label_kind is not None and label_kind != LABELS_TEXT and slot.role == _ROLE["class_codes"]:
                    code = label_kind  # numeric labels come back in the dtype the fit gave them
                dst_rows = o_rows.value if o_rows.value > 0 else x.rows
                dst_cols = o_cols.value
                vector = slot.shape == 1 or (slot.shape == 3 and dst_cols == 1 and not y_matrix)
                out, dst = _empty(code, (dst_rows,) if vector else (dst_rows, dst_cols))
                dst_dtype = code
            rc = _member_fit(d["_family"], h, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows, ya.cols, ya.dtype,
                             wa.addr, wa.rows, wa.dtype, classes, flags, slot.fit_output, dst, dst_rows, dst_cols,
                             dst_dtype, n, keys, kinds, numbers, integers, texts, tuples)
            if rc:
                _raise("fit", rc)
            if slot.op != OP_PARTIAL_FIT or ya.addr is not None:
                d["_labels"], d["_y_matrix"] = label_kind, y_matrix
            d["_fitted"] = True
            for name in d["_cached"]:
                d.pop(name, None)
            d["_cached"] = []
            d["_classes"] = None
            if label_kind == LABELS_TEXT:
                self._read_text_classes()
            if d["_mask"] & CAN_NOTICES:
                found = self._notices(h)
        if d["_mask"] & CAN_NOTICES:
            for text, category in found:
                warnings.warn(text, category, stacklevel=3)
        if out is None:
            return self
        if label_kind == LABELS_TEXT and slot.role == _ROLE["class_codes"]:
            return self._map_classes(out)
        return out

    def _read_text_classes(self):
        """classes_ of a fit on TEXT labels, read once (its whole TEXT attribute) and kept for predict's mapping; only
        for an estimator that HAS classes_ (lane W1C-GEN, audit-a2-r SN 2: HighlyVariableGenes takes text batches and
        has no classes_, so the read would refuse its fit and its restore)."""
        d = self.__dict__
        if "classes_" not in getattr(type(self), "_ATTRIBUTE_NAMES", ("classes_",)):
            d["_classes"] = None
            return
        dtype, rows, cols, data = self._attribute_bytes(b"classes_")
        values = _as_language(_texts_of(data))
        d["_classes"] = values
        d["classes_"] = values
        d["_cached"].append("classes_")

    def _ragged_out(self, result, values, counts):
        """parity-classic W3 (lane parity; manifest "python_ragged_output": MultiLabelBinarizer.inverse_transform):
        the RESULT's flat class codes `values` cut by its per-row `counts` into Python's list of tuples, each code read
        through classes_ (an index lookup, not an encoding). One pass over the codes."""
        codes = getattr(result, values)
        sizes = getattr(result, counts)
        classes = self.classes_
        codes = codes.tolist() if hasattr(codes, "tolist") else list(codes)
        sizes = sizes.tolist() if hasattr(sizes, "tolist") else list(sizes)
        items = classes.tolist() if hasattr(classes, "tolist") else list(classes)
        out, at = [], 0
        for size in sizes:
            out.append(tuple(items[c] for c in codes[at:at + size]))
            at += size
        return out

    def _map_classes(self, index):
        """The class index of each row through classes_ (an index lookup, not an encoding)."""
        classes = self.__dict__["_classes"]
        if _np is not None:
            return classes.take(_np.asarray(index))
        return [classes[i] for i in index.tolist()]  # without numpy: one lookup per row, no numpy take to call

    def _notices(self, h):
        """The warnings a fit left (mojolearn_estimator_notice) with their Python warning class, in Python's order."""
        d = self.__dict__
        count = c_int64(0)
        rc = _notice(d["_family"], h, -1, None, 0, None, None, byref(count))
        if rc:
            _raise("estimator_notice", rc)
        found = []
        for i in range(count.value):
            length, category = c_int64(), c_int64()
            rc = _notice(d["_family"], h, i, None, 0, byref(length), byref(category), None)
            if rc:
                _raise("estimator_notice", rc)
            buf = ctypes.create_string_buffer(length.value + 1)
            rc = _notice(d["_family"], h, i, ctypes.addressof(buf), length.value + 1, byref(length), byref(category),
                         None)
            if rc:
                _raise("estimator_notice", rc)
            found.append((buf.raw[:length.value].decode("utf-8"), _warning_class(category.value)))
        return found

    def _score_y(self, slot, y):
        if slot.inputs & _IN["y_codes"] and not slot.inputs & _IN["y_labels"]:
            # lack-b W10: a SCORE whose y is the codes predict returns (EllipticEnvelope's +-1), passed as int32 as
            # given: no encoding (the core compares codes with codes)
            return _vector_in(y, "y", (DTYPE_I32,), integer_to=True)
        if slot.inputs & _IN["y_codes"]:
            return _labels_in(y)[0]
        return _target_in(y)[0]

    def _call_y(self, slot, y):
        """The y of a non-fit call: SCORE's (labels or targets), or a TRANSFORM's labels (ABI 10: a label
        transformer's transform, a stratified splitter's split: TEXT labels as a TEXT y, numbers as they are)."""
        if y is None or not slot.takes_y:
            return _NO_IN
        if slot.op == OP_SCORE:
            return self._score_y(slot, y)
        if _is_text_labels(y):
            return _labels_in(y)[0]
        return _array_in(y, _CORE_REALS, (1, 2), "y")

    def _call_x(self, slot, X):
        """X of a call: absent for a method without X (or an optional X not given), else by the copy rule."""
        if X is None and (not slot.inputs & _IN["X"] or slot.x_optional):
            return _NO_IN
        return _x_in(X, x3=slot.inputs & _IN["x3"], xdtype=slot.xdtype)

    def _apply(self, slot, X, y, w, kw, inputs=None):
        """One call of a fitted estimator by slot: a rows output sized by mojolearn_member_outputs and written by
        the core into the array returned, or SCORE's one number. `inputs`: the array-valued inputs sent as named
        values (`_with_inputs`)."""
        _usable(slot)
        d = self.__dict__
        if slot.sparse_out and _sparse_layout(X) is not None:
            return self._sparse_call(slot, X, kw)
        x = self._call_x(slot, X)
        ya = self._call_y(slot, y)
        block = None
        if slot.array_kw and kw and any(_given_value(kw, k) is not None for k in slot.array_kw):
            # lane parity29: a rows method's keyword ARRAYS (Sequential.predict's lengths, graph) go in the call's
            # array block by name beside X; the other keywords stay named values
            kw, block = _keyword_array_block(slot, kw)
        named = _keywords(kw)
        if inputs:
            named = _with_inputs(named, inputs)
        if slot.output == _OUT["scalar"]:
            wa = _NO_IN if w is None else _weights_in(w)
            value = c_double(0.0)
            with d["_lock"]:
                self._call(slot, self._live(), x, ya, wa, named, None, 0, 0, 0, byref(value), block=block)
            return value.value
        text_labels = d["_labels"] == LABELS_TEXT and slot.role == _ROLE["class_codes"]
        with d["_lock"]:
            h = self._live()
            o_rows, o_cols, o_dtype = c_int64(), c_int64(), c_int64(-1)
            rows_in = x.rows if x.addr is not None else ya.rows  # a method of y only (a label transformer)
            rc = _member_outputs(d["_family"], h, slot.op, slot.flags | (x.steps << X_STEPS_SHIFT), rows_in, x.cols,
                                 ya.cols if ya.addr else 0,
                                 byref(o_rows), byref(o_cols), byref(o_dtype))
            if rc:
                _raise("member_outputs", rc)
            code = o_dtype.value if o_dtype.value >= 0 else (slot.output_dtype if slot.output_dtype >= 0
                                                             else DTYPE_F32)
            labels = d["_labels"]
            if labels == LABELS_TEXT and o_dtype.value == DTYPE_TEXT:
                # a label transformer's inverse on TEXT labels answers the labels' TEXT dtype, which no dst holds:
                # the class index, mapped through classes_ below, as predict's (an index lookup, not an encoding)
                text_labels = True
            if labels is not None and labels != LABELS_TEXT and slot.role == _ROLE["class_codes"]:
                code = labels  # numeric labels come back in the dtype the fit gave them (the core converts once)
            elif text_labels:
                code = DTYPE_I32  # the class index, mapped through classes_ below (the core writes no TEXT dst)
            rows = o_rows.value if o_rows.value > 0 else rows_in
            cols = o_cols.value
            vector = slot.shape == 1 or (slot.shape == 3 and cols == 1 and not d["_y_matrix"])
            if slot.rank3 and x.steps and cols % x.steps == 0:
                # ABI 13 (wire-core contract A3.2): a rank-3 output (n, t, f) of a rank-3 X, which the core writes as
                # n x (t * f) row-major: the same bytes, the caller's shape
                out, dst = _empty(code, (rows, x.steps, cols // x.steps))
            else:
                out, dst = _empty(code, (rows,) if vector else (rows, cols))
            self._call(slot, h, x, ya, _NO_IN, named, dst, rows, cols, code, None, vector, block=block)
        if text_labels:
            return self._map_classes(out)
        return out

    def _named(self, slot, X, y, w, kw, inputs=None):
        """A method whose outputs are a RESULT (capi/mojolearn_core.h OUTPUT_RESULT: get_feature_names_out, split,
        get_n_splits, radius_neighbors, a grid's iteration, a fit method whose width is known only after it; ABI 11:
        offer.call_form "result", every rows method with several outputs, a data-sized output or no X: kneighbors,
        sample, a forecaster's predict(h)): mojolearn_member_call_named with no dst and a RESULT asked (n_dst 0,
        result != NULL), each output field read by name from the RESULT (every field it holds for a `read_all` slot),
        which is then freed. A fit method's (op FIT: the flags' query field is its fit_output) leaves the estimator
        fitted."""
        _usable(slot)
        d = self.__dict__
        fit = slot.op == OP_FIT
        if fit and d["_pending"]:
            self._apply_pending(carry=False)
        x = self._call_x(slot, X)
        if y is None or not slot.takes_y:
            ya = _NO_IN
        elif not fit and _is_text_labels(y):
            ya = _labels_in(y)[0]  # a splitter's text labels (TEXT y: SCORE's and TRANSFORM's)
        else:
            ya = _array_in(y, _CORE_REALS, (1, 2), "y")  # labels or targets as given; the member reads them
        wa = _NO_IN if w is None else _weights_in(w)
        named = _keywords(kw)
        if inputs:
            named = _with_inputs(named, inputs)
        if named is None:
            n, keys, kinds, numbers, integers, texts, tuples, handles, keep = 0, None, None, None, None, None, None, \
                None, None
        else:
            n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        value = c_double(0.0)
        result = c_int64(0)
        found = None
        with d["_lock"]:
            h = self._live()
            rc = _member_call_named(d["_family"], h, slot.op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows,
                                    ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers, integers,
                                    texts, tuples, handles, 0, None, None, None, None, None, 0, None, None, None,
                                    None, (slot.fit_output if fit else slot.flags) | (x.steps << X_STEPS_SHIFT),
                                    byref(value), byref(result))
            text = _text_of_error("call_named", rc) if rc else None  # read before any other call on this thread
            notes = ()
            try:
                if text is not None:
                    raise _exception(text)
                if result.value:
                    # ABI 11: a method's warnings ride on its RESULT (mojolearn_result_notice); read before the free
                    notes = _result_warnings(result.value)
                if not result.value:
                    fields = {}
                elif slot.read_all or slot.nested:
                    # the names the RESULT gives (mojolearn_result_count / _name), in its order
                    fields = {name: _result_field(result.value, name) for name in _result_names(result.value)}
                elif slot.absent:
                    # nn3b (2) (lane wire-gen2): an output the core leaves out when it is empty (state_dict's absent
                    # tensors, session_info's counters) is not read; Python's form omits it (or answers None)
                    present = set(_result_names(result.value))
                    fields = {name: _result_field(result.value, name) for name in slot.outputs
                              if name not in slot.absent or name in present}
                else:
                    fields = {name: _result_field(result.value, name) for name in slot.outputs}
            finally:
                if result.value:
                    _result_free(result.value)
            if fit:
                d["_fitted"] = True
                for name in d["_cached"]:
                    d.pop(name, None)
                d["_cached"] = []
                d["_labels"], d["_classes"] = None, None
            if d["_mask"] & CAN_NOTICES:
                found = self._notices(h)
        for message, category in notes:
            warnings.warn(message, category, stacklevel=3)
        if found:
            for message, category in found:
                warnings.warn(message, category, stacklevel=3)
        if slot.states or slot.texts:
            # lane wire-gen (lm1 G2 / G3, wire-core contract A3.5): a state output's (family, handle) wrapped as an
            # object of its class; a "text" output decoded into the Python value it encodes
            for name, cls_name in slot.states.items():
                pair = fields.get(name)
                if pair is not None:
                    pair = pair.tolist() if hasattr(pair, "tolist") else list(pair)
                    fields[name] = _wrap_state(int(pair[0]), int(pair[1]),
                                               _class_for(cls_name) if cls_name else None, fitted=False)
            for name, form in slot.texts.items():
                if name in fields:
                    fields[name] = _decode_text(fields[name], form)
        return self._shape_result(slot, fields, value.value)

    # ---- lane wire-gen (ABI 13; wire-core contract A3): the admit form, array blocks, state outputs

    def _admit(self, slot, values, defaults, specs, arrays=(), into=None):
        """A method run by a typed core admission (C59; the manifest's "call": "admit"): mojolearn_member_call_named
        with no X, the method's VALUES in its params' order (keywords NULL: values after the last one given are left
        out, so the core's default holds for them), its ARRAY BLOCK (`arrays`: the caller's values in the declared
        order, or a dict for named arrays), one dst per tensor / int output (one int64) and state output (two int64:
        family, handle), a RESULT for data / tensors outputs and the call's `*value` for a scalar. `specs`: each
        param's (key bytes, value type, reading). Returns the method's outputs as Python's: one itself, several a
        tuple, none the estimator ("self") or None."""
        _usable(slot)
        d = self.__dict__
        last = -1
        for k, (v, dflt) in enumerate(zip(values, defaults)):
            if v is not dflt:
                last = k
        named = _Named()
        for k in range(last + 1):
            key, vtype, reading = specs[k]
            _pack_value(named, key, values[k], vtype, reading)
        n, _keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        return self._block_call(slot, n, kinds, numbers, integers, texts, tuples, handles, arrays, keep, into=into)

    def _block_call(self, slot, n, kinds, numbers, integers, texts, tuples, handles, arrays, keep, x=None,
                    keywords=None, into=None):
        """One mojolearn_member_call_named with the array block and the dst block of the method's C55 outputs
        (`_admit`, and a method with declared arrays that is no admission: `keywords` its named keys then)."""
        d = self.__dict__
        x = _NO_IN if x is None else x
        if slot.arrays_named:
            given = arrays if isinstance(arrays, dict) else dict(arrays or {})
            na, akeys, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(slot.arrays, given, named_keys=True)
        else:
            na, akeys, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(slot.arrays, tuple(arrays or ()))
        specs = slot.out_specs
        dst_kinds = ("tensor", "int", "state")
        cells = {}
        # parity-par W-PAR3 (lane parity): `into=` given, each output the manifest marks "dst" (out_specs item 7) is
        # the caller's buffer, written in place by the core and absent from the RESULT; the call then returns `into`
        given_dst = [k for k, s in enumerate(specs) if len(s) > 7 and s[7]] if into is not None else []
        nd = len(specs) if (any(s[1] in dst_kinds for s in specs) or given_dst) else 0
        if nd:
            d_addr = (c_void_p * nd)()
            d_ranks = (c_int64 * nd)()
            d_dtypes = (c_int64 * nd)(*([DTYPE_I64] * nd))
            d_shapes = (c_void_p * nd)()
            two = (c_int64 * 1)(2)
            for k, s in enumerate(specs):
                if s[1] in dst_kinds:
                    cell = (c_int64 * (2 if s[1] == "state" else 1))()
                    cells[k] = cell
                    d_addr[k] = ctypes.addressof(cell)
                    if s[1] == "state":
                        d_ranks[k] = 1
                        d_shapes[k] = ctypes.addressof(two)
            for k in given_dst:
                one = len(given_dst) == 1
                buf = into if one else into[specs[k][0]]
                a = _dst_in(buf, "into" if one else "into[%r]" % specs[k][0])
                length = (c_int64 * 1)(a.rows * a.cols)
                cells[k] = (a, length)
                d_addr[k] = a.addr
                d_ranks[k] = 1
                d_shapes[k] = ctypes.addressof(length)
                d_dtypes[k] = a.dtype & 255
            dst_args = (nd, ctypes.addressof(d_addr), d_ranks, ctypes.addressof(d_shapes), d_dtypes)
            dkeep = (d_addr, d_ranks, d_dtypes, d_shapes, two, cells)
        else:
            dst_args = (0, None, None, None, None)
            dkeep = ()
        value = c_double(0.0)
        result = c_int64(0)
        found = None
        with d["_lock"]:
            h = self._live()
            rc = _member_call_named(d["_family"], h, slot.op, x.addr, x.rows, x.cols, x.dtype, None, 0, 0, 0, None, 0,
                                    0, n, keywords, kinds, numbers, integers, texts, tuples, handles, na, akeys, aaddr,
                                    aranks, ashapes, adtypes, *dst_args,
                                    slot.flags | (x.steps << X_STEPS_SHIFT), byref(value), byref(result))
            text = _text_of_error("call_named", rc) if rc else None  # read before any other call on this thread
            notes = ()
            fields = {}
            try:
                if text is not None:
                    raise _exception(text)
                if result.value:
                    notes = _result_warnings(result.value)
                    present = set(_result_names(result.value))
                    declared = {s[0] for s in specs}
                    for k, s in enumerate(specs):
                        name, kind = s[0], s[1]
                        if s[4]:
                            fields[name] = _list_fields(result.value, "output")
                        elif (len(s) > 5 and s[5]) or (len(s) > 6 and s[6] == "names_dict"):
                            # lane wire-gen2 (nn-cnn W3): the member names the fields (a state_dict): every field
                            # the RESULT gives that is no other declared output and no notice, in the RESULT's order
                            # (lane adapt2, "names_dict": every field, its TEXT field `name` the order)
                            fields[name] = {n: _result_field(result.value, n) for n in _result_names(result.value)
                                            if n not in declared or n == name}
                        elif kind in ("data", "tensors", "state") and name in present:
                            fields[name] = _result_field(result.value, name)
            finally:
                if result.value:
                    _result_free(result.value)
            if d["_mask"] & CAN_NOTICES:
                found = self._notices(h)
        del keep, akeep, dkeep
        for message, category in notes:
            warnings.warn(message, category, stacklevel=4)
        for message, category in (found or ()):
            warnings.warn(message, category, stacklevel=4)
        out = []
        returns_self = False
        for k, s in enumerate(specs):
            name, kind, form, cls_name = s[0], s[1], s[2], s[3]
            if k in given_dst:
                continue  # parity-par W-PAR3: written into the caller's buffer
            if kind == "self":
                returns_self = True
                continue
            if kind == "none":
                continue
            if kind in ("tensor", "int"):
                out.append(int(cells[k][0]))
            elif kind == "scalar":
                out.append(value.value)
            elif kind == "state":
                if k in cells and cells[k][1]:
                    fam, handle = int(cells[k][0]), int(cells[k][1])
                elif fields.get(name) is not None:
                    pair = fields[name]
                    pair = pair.tolist() if hasattr(pair, "tolist") else list(pair)
                    fam, handle = int(pair[0]), int(pair[1])
                else:
                    out.append(None)
                    continue
                out.append(_wrap_state(fam, handle, _class_for(cls_name) if cls_name else None, fitted=False))
            elif kind == "tensors":
                v = fields.get(name)
                out.append(None if v is None else [int(i) for i in (v.tolist() if hasattr(v, "tolist") else v)])
            elif len(s) > 6 and s[6] == "names_dict":
                # (lane adapt2, lm3c 5: GenerationStream.state_dict: the fields as a dict in its names' order)
                out.append(_names_dict(fields.get(name) or {}, name))
            elif len(s) > 5 and s[5]:
                # (lane wire-gen2: a member-named output as Python's form: a dict, or an iterator of its values / items;
                # lane adapt2: "flat_dict", the dotted names nested as Python's dict, nn2b2 W2)
                v = fields.get(name) or {}
                out.append(iter(v.values()) if s[6] == "iter_values" else iter(v.items()) if s[6] == "iter_items"
                           else _nest_flat(v) if s[6] == "flat_dict" else v)
            else:
                out.append(_decode_text(fields.get(name), form))
        if given_dst:
            return into  # Python's: the dict (export_raw) or the buffer (export_gradients, fold_export) it was given
        if not out:
            return self if returns_self else None
        return out[0] if len(out) == 1 else tuple(out)

    def _arrays_call(self, slot, arrays, kw=None):
        """A method with a declared array block that is no admission (nn3's load_state_dict; the constructor's named
        arrays, `construct_with`): its keywords by name, its arrays as the block."""
        _usable(slot)
        named = _keywords(kw)
        if named is None:
            n, keys, kinds, numbers, integers, texts, tuples, handles, keep = 0, None, None, None, None, None, None, \
                None, None
        else:
            n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        return self._block_call(slot, n, kinds, numbers, integers, texts, tuples, handles, arrays, keep,
                                keywords=keys)

    def _fit_keyword_arrays(self, slot, X, y, w, kw):
        """lane wire-gen2 (lack-a2 W10; wire-core contract A3.1 (b), lack-a2 W9): a FIT whose keyword ARRAYS travel in
        mojolearn_member_call_named's array block under their keyword (a tuple keyword's items in order under the
        repeated key: eval_set=[(X_val, y_val)] or (X_val, y_val, w_val)); the other keywords as named values; no
        RESULT (the plain fit). The arrays are passed by pointer in their own dtype (the core casts once)."""
        d = self.__dict__
        if d["_pending"]:
            self._apply_pending(carry=slot.op == OP_PARTIAL_FIT)
        # (lane parity29: kw is `_given`'s list of (key bytes, value, vtype); the keywords that are not arrays go on as
        # that list, `_keywords`' form)
        pairs, rest = [], []
        for key_b, v, vtype in kw:
            key = key_b.decode("utf-8") if isinstance(key_b, bytes) else key_b
            items = slot.array_kw.get(key, -1)
            if items == -1:
                rest.append((key_b, v, vtype))
            elif v is None:
                continue
            elif items:
                # a tuple keyword (its item count `items`), or a list of such tuples (Python's eval_set)
                if key in slot.array_one and isinstance(v, list) and len(v) != 1:
                    raise _exception(slot.array_one[key])  # parity-classic W4: the schema's words
                seq = v if isinstance(v, list) and v and isinstance(v[0], (tuple, list)) else [v]
                for t in seq:
                    for a in t:
                        pairs.append((key, a))
            else:
                pairs.append((key, v))
        specs = tuple((key, 0, (), False, False) for key, _ in pairs)
        na, _k, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(specs, tuple(a for _, a in pairs))
        akeys = (c_char_p * na)(*[key.encode("utf-8") for key, _ in pairs]) if na else None
        x = _NO_IN if (X is None and not slot.inputs & _IN["X"]) else _x_in(X, x3=slot.inputs & _IN["x3"],
                                                                             xdtype=slot.xdtype)
        ya, label_kind, y_matrix = _NO_IN, None, False
        if y is not None and slot.takes_y:
            if slot.inputs & _IN["y_codes"]:
                ya, label_kind = _labels_in(y)
            else:
                ya, y_matrix = _target_in(y)
        wa = _NO_IN if w is None else _weights_in(w)
        named = _keywords(rest) or _EMPTY
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        steps = x.steps << X_STEPS_SHIFT
        with d["_lock"]:
            h = self._live()
            rc = _member_call_named(d["_family"], h, slot.op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows,
                                    ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers, integers,
                                    texts, tuples, handles, na, akeys, aaddr, aranks, ashapes, adtypes, 0, None,
                                    None, None, None, (OP_PARTIAL_FIT if slot.op == OP_PARTIAL_FIT else 0) | steps,
                                    None, None)
            text = _text_of_error("call_named", rc) if rc else None
            if text is not None:
                raise _exception(text)
            d["_labels"], d["_y_matrix"] = label_kind, y_matrix
            d["_fitted"] = True
            for name in d["_cached"]:
                d.pop(name, None)
            d["_cached"] = []
            d["_classes"] = None
            if label_kind == LABELS_TEXT:
                self._read_text_classes()
        del akeep, keep
        return self

    def _fit_arrays(self, slot, arrays):
        """A fit whose data is the method's array block (wire-core contract A3.1 (b): a fit method that declares
        "arrays", BatchFeed's `batches`): mojolearn_member_call_named with op FIT and the block; the state is fitted."""
        _usable(slot)
        d = self.__dict__
        na, akeys, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(slot.arrays, tuple(arrays))
        result = c_int64(0)
        with d["_lock"]:
            h = self._live()
            rc = _member_call_named(d["_family"], h, slot.op, None, 0, 0, 0, None, 0, 0, 0, None, 0, 0, 0, None, None,
                                    None, None, None, None, None, na, akeys, aaddr, aranks, ashapes, adtypes, 0, None,
                                    None, None, None, slot.fit_output, None, byref(result))
            text = _text_of_error("call_named", rc) if rc else None
            if result.value:
                _result_free(result.value)
            if text is not None:
                raise _exception(text)
            d["_fitted"] = True
            for name in d["_cached"]:
                d.pop(name, None)
            d["_cached"] = []
        del akeep
        return self

    def _construct_with(self, slot, arrays):
        """nn3's "construct_with": the constructor's named arrays (the param of reading "named_arrays") handed to the
        named method as its named array block right after the state is made by name; a refusal of that call frees the
        new state (close) and raises the core's words."""
        if arrays is None:
            return
        try:
            self._arrays_call(slot, arrays)
        except BaseException:
            self.close()
            raise

    @classmethod
    def _construct_named(cls, entry, values, defaults, specs):
        """A named constructor (C56: the manifest's "constructs" entry "<Class>.<method>", or a module-level maker of
        another class: UNet makes a Sequential): the state made by the ENTRY's name from the values given (those that
        are not their default object), wrapped as `cls`. The constructor's checks are the core's."""
        named = _Named()
        for (key, vtype, reading), v, dflt in zip(specs, values, defaults):
            if v is not dflt:
                _pack_value(named, key, v, vtype, reading)
        family, state = c_int64(-1), c_int64(0)
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        rc = _new_with_handles(entry, n, keys, kinds, numbers, integers, texts, tuples, handles, byref(family),
                               byref(state))
        if rc:
            _raise("estimator_new", rc)
        return _wrap_state(family.value, state.value, cls, fitted=True)

    def check(self, X, *, method=None, fit=None, fit_both=False, max_rows=None, library=None):
        """Run one method of this fitted estimator on this library's column and on the other column's library and
        compare the two answers bit for bit (the core's check: the package's top-level `check` with this estimator).
        Returns the core's verdict as a dict."""
        from ._generated_functions import FUNCTIONS  # the generated top-level check (imported once, here)
        fn = FUNCTIONS.get("", {}).get("check")
        if fn is None:
            raise NotImplementedError("check: the loaded package offers no top-level check (its C path is not served)")
        verdict = fn(self, X, method=method, fit=fit, fit_both=fit_both, max_rows=max_rows, library=library)
        return _json.loads(verdict) if isinstance(verdict, (str, bytes, bytearray)) else verdict

    def _sparse_call(self, slot, X, kw):
        """sparse W.4 / wire-core contract A3.6: a method whose result keeps a sparse X's form (the manifest's method
        "sparse" "output" "same" / "csr": ClippedStandardScaler, HighlyVariableGenes.transform of a sparse X): the
        call kept in a RESULT, its fields data / indices / indptr / shape (absent structure fields: X's own, the
        result shares X's structure), returned as X's own sparse class (duck typed: no SciPy import), else a
        SparseOutput."""
        x = _x_in(X)
        named = _keywords(kw)
        if named is None:
            n, keys, kinds, numbers, integers, texts, tuples, handles, keep = 0, None, None, None, None, None, None, \
                None, None
        else:
            n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        d = self.__dict__
        value = c_double(0.0)
        result = c_int64(0)
        with d["_lock"]:
            rc = _member_call_named(d["_family"], self._live(), slot.op, x.addr, x.rows, x.cols, x.dtype, None, 0, 0,
                                    0, None, 0, 0, n, keys, kinds, numbers, integers, texts, tuples, handles, 0, None,
                                    None, None, None, None, 0, None, None, None, None, slot.flags, byref(value),
                                    byref(result))
            text = _text_of_error("call_named", rc) if rc else None
            fields = {}
            try:
                if text is not None:
                    raise _exception(text)
                if result.value:
                    present = set(_result_names(result.value))
                    for name in ("data", "indices", "indptr", "shape"):
                        if name in present:
                            fields[name] = _result_field(result.value, name)
            finally:
                if result.value:
                    _result_free(result.value)
        data = fields.get("data")
        indices = fields.get("indices", getattr(X, "indices", None))
        indptr = fields.get("indptr", getattr(X, "indptr", None))
        shape = fields.get("shape")
        shape = tuple(int(s) for s in (shape.tolist() if hasattr(shape, "tolist") else shape)) if shape is not None \
            else tuple(getattr(X, "shape", ()))
        try:
            return type(X)((data, indices, indptr), shape=shape)
        except Exception:  # noqa: BLE001 - X's class takes no (data, indices, indptr) form: the parts themselves
            return SparseOutput(data, indices, indptr, shape)

    def _flag(self, value, names):
        """A python_flags call's answer in Python's tuple order (lack-a W2): `value` the flag method's outputs (a
        named tuple, attribute access by output name), `names` the order Python returns them in."""
        return tuple(getattr(value, n) for n in names)

    def _shape_result(self, slot, fields, value):
        """The Python form of a RESULT: a grid's candidates as dicts of the caller's own values, a splitter's folds as
        (train, test) pairs, one output as itself, several as a named tuple (attribute and position access)."""
        if slot.protocol in ("iter", "getitem"):
            dicts = self._grid_candidates(fields)
            return dicts[0] if slot.protocol == "getitem" else iter(dicts)
        if slot.outputs == _FOLD_FIELDS:
            return _folds_of(fields)
        if slot.nested:
            # result[a][b] from field "a__b" (the manifest's "nested_result"; audit-p3-n-mixbayes R2-J)
            out = {}
            for name, v in fields.items():
                parts = name.split(slot.nested)
                node = out
                for p in parts[:-1]:
                    node = node.setdefault(p, {})
                node[parts[-1]] = v
            return {slot.output_key: out} if slot.output_key else out
        if slot.read_all and not slot.outputs:
            # a rows method answered in a RESULT (ABI 11): one field itself, several a tuple in the RESULT's order
            values = tuple(fields.values())
            if not values:
                return value
            out = values[0] if len(values) == 1 else values
            return {slot.output_key: out} if slot.output_key else out
        if not slot.outputs:
            return value
        if slot.absent and not any(name in fields for name in slot.outputs):
            return None  # nn3b (2): every output left out (session_info with no prefill session: Python's None)
        if len(slot.outputs) == 1:
            out = fields.get(slot.outputs[0])
        else:
            out = slot.result_type(*(fields.get(name) for name in slot.outputs))
        return {slot.output_key: out} if slot.output_key else out

    def _grid_candidates(self, fields):
        """Each candidate of a grid as {key: value} (scikit-learn's ParameterGrid form, keys sorted): the core answers
        positions (its dict, and per grid entry the position of its value, -1 for another dict's entry), mapped here
        onto the candidate lists the caller gave (an index lookup per entry; the values stay the caller's)."""
        entries = self.__dict__.get("_grid_entries") or []
        choices = fields.get("choices")
        rows = choices.tolist() if choices is not None else []
        if rows and not isinstance(rows[0], list):
            rows = [rows]
        out = []
        for row in rows:
            pairs = [(entries[j][0], entries[j][1][p]) for j, p in enumerate(row) if p >= 0 and j < len(entries)]
            pairs.sort(key=lambda kv: kv[0])
            out.append(dict(pairs))
        return out

    def _call(self, slot, h, x, ya, wa, named, dst, rows, cols, code, value, vector=False, block=None):
        """mojolearn_member_call, or mojolearn_member_call_named when a keyword is given (the core checks it and
        refuses an unknown one in Python's words). Called under the estimator's lock. `block` (lane parity29): the
        call's keyword arrays, `_keyword_array_block`'s (n, keys, arrays, ranks, shapes, dtypes, keep), or None."""
        family = self.__dict__["_family"]
        na, akeys, aaddr, aranks, ashapes, adtypes = (0, None, None, None, None, None) if block is None else block[:6]
        if named is None and block is None:
            rc = _member_call(family, h, slot.op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows, ya.cols,
                              ya.dtype, wa.addr, wa.rows, wa.dtype, dst, rows, cols, code,
                              slot.flags | (x.steps << X_STEPS_SHIFT), value)
            if rc:
                _raise("call", rc)
            return
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = (_EMPTY if named is None else named).c()
        result = c_int64(0)
        if dst is None:
            n_dst, dsts, ranks, shapes, dtypes, keep2 = 0, None, None, None, None, None
        else:
            shape = (c_int64 * 2)(rows, cols)
            dst_arr = (c_void_p * 1)(dst)
            shape_arr = (c_void_p * 1)(ctypes.addressof(shape))
            n_dst, dsts, ranks, shapes, dtypes = (1, ctypes.addressof(dst_arr), (c_int64 * 1)(1 if vector else 2),
                                                  ctypes.addressof(shape_arr), (c_int64 * 1)(code))
            keep2 = (shape, dst_arr, shape_arr)
        rc = _member_call_named(family, h, slot.op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows, ya.cols,
                                ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers, integers, texts, tuples,
                                handles, na, akeys, aaddr, aranks, ashapes, adtypes, n_dst, dsts, ranks, shapes, dtypes,
                                slot.flags | (x.steps << X_STEPS_SHIFT), value, byref(result))
        del block  # (the arrays' words were read through the block's pointers during the call)
        # the refusal text is read BEFORE any other call on this thread (capi/mojolearn_core.h THREADS: "read
        # mojolearn_core_last_error ... before that thread's next call that may refuse")
        text = _text_of_error("call_named", rc) if rc else None
        notes = ()
        if result.value:
            try:
                if text is None:
                    notes = _result_warnings(result.value)  # ABI 11: its warnings, read before the free
            finally:
                _result_free(result.value)  # an offered method writes its one output into dst; a RESULT kept is freed
        if text is not None:
            raise _exception(text)
        for message, category in notes:
            warnings.warn(message, category, stacklevel=4)  # the user's line: _call <- _apply <- the method

    # ---- attributes by name

    def _read_attribute(self, key, rank, want):
        """One fitted attribute: a Python number (a scalar), a vector or matrix in the dtype the core keeps (or the
        attribute's presented dtype), a list of str (a TEXT attribute), a bool array (a byte attribute), or a list of
        arrays (a list attribute)."""
        d = self.__dict__
        labels = d["_labels"]
        if key == b"classes_" and labels is not None and labels != LABELS_TEXT:
            want = labels  # classes_ in the dtype the fit's labels had (the core converts once)
        with d["_lock"]:
            h = self._live()
            if rank == -1:
                items = c_int64(-1)
                rc = _attribute_items(self._NAME_B, h, key, byref(items))
                if rc:
                    _raise("attribute", rc)
                if items.value >= 0:
                    return [self._read_one(h, key, i, -1, want) for i in range(items.value)]
            extents = None
            if rank == -2 or rank >= 3:
                # ABI 10 (decision (f)): the state's own rank and extents (GaussianMixture's covariances_ by
                # covariance_type; a rank-3 attribute): one call more at the first read after a fit
                r = c_int64(0)
                ext = (c_int64 * 3)()
                rc = _attribute_shape(self._NAME_B, h, key, byref(r), ext)
                if rc:
                    _raise("attribute_shape", rc)
                rank = r.value
                extents = tuple(ext[j] for j in range(rank))
            return self._read_one(h, key, -1, rank, want, extents)

    def _read_one(self, h, key, item, rank, want, extents=None):
        rows, cols, dtype = c_int64(), c_int64(), c_int64()
        self._attribute_copy(h, key, item, None, 0, -1, rows, cols, dtype)
        r, c, code = rows.value, cols.value, dtype.value
        if code == DTYPE_NONE:
            # ABI 11 (audit-p3-n-rand N-1): an attribute whose value is Python's None (rows 0, cols 0): no copy
            return None
        if extents is not None and rank != 2 and code not in (DTYPE_TEXT, DTYPE_U8) and (rank != 0 or r * c != 1):
            # a shape the state decides: the row-major words copied once into that shape
            if want >= 0:
                code = want
            out, addr = _empty(code, extents if rank else (r * c,))
            if r * c:
                self._attribute_copy(h, key, item, addr, r * c * _ITEM[code], code, rows, cols, dtype)
            return out
        if code in (DTYPE_TEXT, DTYPE_U8):
            n = r * c
            buf = ctypes.create_string_buffer(max(n, 1))
            if n:
                self._attribute_copy(h, key, item, ctypes.addressof(buf), n, -1, rows, cols, dtype)
            if code == DTYPE_TEXT:
                return _as_language(_texts_of(buf.raw[:n]))
            data = buf.raw[:n]
            if _np is not None:
                flat = _np.frombuffer(data, dtype=_np.uint8).astype(bool)
                return flat.reshape(r, c) if (rank == 2 or (rank < 0 and r > 1)) else (
                    bool(flat[0]) if rank == 0 and n == 1 else flat)
            if rank == 0 and n == 1:
                return data[0] != 0  # a bool scalar, as with numpy
            return [b != 0 for b in data]
        if want >= 0:
            code = want
        if rank == 0 and r * c == 1:
            cell = c_int64() if code in (DTYPE_I32, DTYPE_I64) else c_double()
            ask = DTYPE_I64 if code in (DTYPE_I32, DTYPE_I64) else DTYPE_F64
            self._attribute_copy(h, key, item, ctypes.addressof(cell), 8, ask, rows, cols, dtype)
            return cell.value
        matrix = rank == 2 or (rank < 0 and r != 1)
        out, addr = _empty(code, (r, c) if matrix else (r * c,))
        if r * c:
            self._attribute_copy(h, key, item, addr, r * c * _ITEM[code], code, rows, cols, dtype)
        return out

    def _read_state(self, key):
        """A HANDLE-VALUED attribute (ABI 10 mojolearn_estimator_result; ABI 11 mojolearn_estimator_class): each
        state handle the RESULT gives (field `key`: rank 0 one handle, rank 1 one per item; field "family" each
        state's family) wrapped in ITS class; the RESULT freed. Every handle is a new state: one the wrapping did not
        take is freed here, never leaked."""
        d = self.__dict__
        result = c_int64(0)
        with d["_lock"]:
            rc = _estimator_result(self._live(), key, byref(result))
            text = _text_of_error("estimator_result", rc) if rc else None
        if text is not None:
            raise _exception(text)
        try:
            rank, handles = _result_int64s(result.value, key)
            _r, families = _result_int64s(result.value, b"family")
        finally:
            _result_free(result.value)
        out = []
        # the minted states are clones of this state's nested estimators: they borrow what this state was lent
        lent = d["_lent"]
        try:
            for i, (h, fam) in enumerate(zip(handles, families)):
                out.append(_wrap_state(fam, h, lent=dict(lent) if lent else None))
        except BaseException:
            for h, fam in list(zip(handles, families))[len(out) + 1:]:
                _member_free(fam, h)  # the handles not wrapped yet (the failing one was freed by _wrap_state)
            raise
        return out if rank else (out[0] if out else None)

    def _read_result(self, key):
        """A meta-estimator's RESULT attribute (ABI 11 mojolearn_estimator_result): its fields read by name, the
        RESULT freed. One field named as the attribute: its value (best_score_, best_index_); state handles beside a
        "family" field: each wrapped in its class (a list, or a dict by the RESULT's TEXT names: named_estimators_);
        else a dict {field: value} (cv_results_, best_params_). Every handle is a new state: one the wrapping did not
        take is freed here, never leaked."""
        d = self.__dict__
        result = c_int64(0)
        with d["_lock"]:
            rc = _estimator_result(self._live(), key, byref(result))
            text = _text_of_error("estimator_result", rc) if rc else None
        if text is not None:
            raise _exception(text)
        handles = families = label_values = None
        rank = 0
        try:
            names = _result_names(result.value)
            hkey = None
            if "family" in names:
                # the state handles: the attribute's own field, else the one int64 field beside "family"
                handle_fields = [n for n in names if n != "family"
                                 and _result_dtype(result.value, n) in (DTYPE_I64, DTYPE_ESTIMATOR)]
                name = key.decode("utf-8")
                hkey = name if name in handle_fields else (handle_fields[0] if len(handle_fields) == 1 else None)
            if hkey is not None:
                rank, handles = _result_int64s(result.value, hkey.encode("utf-8"))
                _r, families = _result_int64s(result.value, b"family")
                labels = [n for n in names if n not in (hkey, "family")
                          and _result_dtype(result.value, n) == DTYPE_TEXT]
                label_values = _result_field(result.value, labels[0]) if len(labels) == 1 else None
                fields = None
            else:
                fields = {n: _result_field(result.value, n) for n in names}
        except BaseException:
            if handles is not None and families is not None:
                for h, fam in zip(handles, families):
                    _member_free(fam, h)  # read, never wrapped: freed here
            raise
        finally:
            _result_free(result.value)
        if fields is not None:
            name = key.decode("utf-8")
            return fields[name] if list(fields) == [name] else fields
        lent = d["_lent"]
        out = []
        try:
            for h, fam in zip(handles, families):
                out.append(_wrap_state(fam, h, lent=dict(lent) if lent else None))
        except BaseException:
            for h, fam in list(zip(handles, families))[len(out) + 1:]:
                _member_free(fam, h)
            raise
        if label_values is not None and len(label_values) == len(out):
            return dict(zip([str(v) for v in label_values], out))
        return out if rank else (out[0] if out else None)

    def _result_object(self, slot, returned):
        """The result object of a method that answers one (the manifest's "result_object": STL's fit returns
        DecomposeResult): its fields are the named fitted attributes, each read once by name now; `returned` (what
        the call answered: the estimator for a fit) is not part of it."""
        cls, fields = slot.result_object
        return cls(**{name: self._read_attribute(key, rank, want) for name, key, rank, want in fields})

    def _attribute_copy(self, h, key, item, dst, nbytes, dst_dtype, rows, cols, dtype):
        if item < 0:
            rc = _attribute(self._NAME_B, h, key, dst, nbytes, dst_dtype, byref(rows), byref(cols), byref(dtype))
        else:
            rc = _attribute_item(self._NAME_B, h, key, item, dst, nbytes, dst_dtype, byref(rows), byref(cols),
                                 byref(dtype))
        if rc:
            _raise("attribute", rc)

    # ---- the identity digest (ABI 7)

    def _digest_of(self, entry, what):
        d = self.__dict__
        buf = ctypes.create_string_buffer(65)
        length = c_int64(0)
        with d["_lock"]:
            rc = entry(d["_family"], self._live(), ctypes.addressof(buf), 65, byref(length))
        if rc:
            _raise(what, rc)
        return buf.raw[:length.value].decode("ascii")

    def fitted_digest(self):
        """The identity digest of the fitted estimator: 64 lowercase hex digits over the fitted attributes that
        decide its answers and its settings. In `identical` mode, Mojolearn returns the same bits on Apple, NVIDIA
        and AMD GPUs, so the same fit gives the same digest on the CPU and on every GPU. An estimator of a `fast`
        library has none (refused in words)."""
        return self._digest_of(_member_digest, "member_digest")

    def fitted_training_digest(self):
        """The digest of how the estimator was trained: 64 lowercase hex digits over its training records
        (iteration counts, losses, convergence records). The same fit gives the same value on every column."""
        return self._digest_of(_member_training_digest, "member_training_digest")

    @property
    def digest_(self):
        """The identity digest of the fitted estimator (fitted_digest())."""
        return self.fitted_digest()

    @property
    def training_digest_(self):
        """The digest of the fitted estimator's training records (fitted_training_digest())."""
        return self.fitted_training_digest()

    # ---- what the estimator runs on (ABI 10, mojolearn_member_used)

    def _used(self):
        d = self.__dict__
        vendor, mode = c_int64(-1), c_int64(-1)
        with d["_lock"]:
            rc = _member_used(d["_family"], self._live(), None, byref(vendor), byref(mode))
        if rc:
            _raise("member_used", rc)
        return vendor.value, mode.value

    def numeric_mode_used(self):
        """The numeric mode this estimator runs in: ``'identical'`` or ``'fast'``, read from the library it runs on,
        not from the argument it was given. Needs no fit."""
        return "fast" if self._used()[1] == MODE_FAST else "identical"

    def vendor_used(self):
        """The backend this estimator runs on: ``'cpu'``, ``'metal'``, ``'cuda'`` or ``'hip'``, read from the
        library it runs on. Needs no fit."""
        v = self._used()[0]
        return _VENDORS[v] if 0 <= v < len(_VENDORS) else "unknown"

    # ---- model files (ABI 10, lane S1): the bytes the Python package's `save` writes, built and read by the core

    def save_bytes(self):
        """The fitted estimator as the bytes of its model file (what `save` writes)."""
        d = self.__dict__
        length = c_int64(0)
        with d["_lock"]:  # the two calls are one operation of the state (capi/mojolearn_core.h THREADS)
            h = self._live()
            rc = _model_save(d["_family"], h, None, 0, byref(length))
            if rc:
                _raise("model_save", rc)
            buf = ctypes.create_string_buffer(max(length.value, 1))
            rc = _model_save(d["_family"], h, ctypes.addressof(buf), length.value, byref(length))
            if rc:
                _raise("model_save", rc)
        return buf.raw[:length.value]

    def save(self, path):
        """Save the fitted estimator to ``path``: the model file the core writes, which ``load`` (of this class, in
        any language of Mojolearn) restores and which predicts what this estimator predicts.

        Parameters
        ----------
        path : str or path-like
            Destination file.
        """
        data = self.save_bytes()
        with open(os.fspath(path), "wb") as f:
            f.write(data)

    @classmethod
    def load(cls, path, *, device=None):
        """Load an estimator written by ``save``.

        Parameters
        ----------
        path : str or path-like
            File written by ``save``.
        device : {None, 'gpu', 'cpu'}, default None
            Where the loaded model runs, as the constructor's `device`: None the loaded library's column.

        Returns
        -------
        estimator
            The restored, fitted estimator.
        """
        with open(os.fspath(path), "rb") as f:
            data = f.read()
        return cls.load_bytes(data, device=device)

    @classmethod
    def load_bytes(cls, data, *, device=None):
        """An estimator from the bytes of its model file (``load`` reads them from a path). The file's class is
        checked: a file of another class is refused in words (``mojolearn_capi.load_model`` loads any file as its
        own class)."""
        family, state = _model_load_state(data, device)
        try:
            name = _class_name(state)  # ABI 11: the class the file holds
        except BaseException:
            _member_free(family, state)
            raise
        if cls is not _Estimator and name != cls._NAME:
            _member_free(family, state)
            raise TypeError("the model file holds a %s, not a %s: load it with %s.load or mojolearn_capi.load_model"
                            % (name, cls._NAME, name))
        # the parameters as the file holds them (scikit-learn's get_params of the loaded model): read once
        return _wrap_state(family, state, cls if cls is not _Estimator else None)

    def _restore_labels(self):
        """After a load: the labels' kind of a classifier fitted on labels (classes_ read once: TEXT labels are
        mapped by predict, numeric ones come back in their dtype)."""
        d = self.__dict__
        if "classes_" not in self._ATTRIBUTE_NAMES:
            return
        try:
            dtype, rows, cols, data = self._attribute_bytes(b"classes_")
        except Exception:  # noqa: BLE001 - a model with no labels kept (class codes): nothing to map
            return
        if dtype == DTYPE_TEXT:
            d["_labels"] = LABELS_TEXT
            values = _as_language(_texts_of(data))
            d["_classes"] = values
            d["classes_"] = values
            d["_cached"].append("classes_")
        elif dtype in (DTYPE_F64, DTYPE_I64):
            d["_labels"] = dtype

    # ---- scikit-learn's clone (ABI 10, mojolearn_estimator_clone)

    def __sklearn_clone__(self):
        """scikit-learn's clone: a new UNFITTED estimator with the same parameters, made by the core from this
        state's own named values (mojolearn_estimator_clone; nested estimators cloned as scikit-learn clones them).
        A meta-estimator, whose clone the core makes through its META path, is made again from its parameters."""
        d = self.__dict__
        if d["_pending"] or self._GRID_PARAMS or self._FOLD_PARAMS:
            # a parameter set as an attribute and not yet sent (the state still holds the old value), or a grid /
            # explicit folds (they travel entry by entry, not as named values the core's clone carries): made from
            # the parameters, as scikit-learn's own clone makes it
            params = {k: (v.__sklearn_clone__() if isinstance(v, _Estimator) else v)
                      for k, v in self.get_params(deep=False).items()}
            return type(self)(**params, **(d.get("_extra") or {}))
        family, state = c_int64(-1), c_int64(0)
        with d["_lock"]:
            rc = _estimator_clone(self._live(), byref(family), byref(state))
            text = _text_of_error("estimator_clone", rc) if rc else None
        if text is not None:
            if text.startswith("NotImplementedError:"):
                # a META state (core/member_host_door.mojo member_host_clone refuses it in words): scikit-learn's
                # own clone, the constructor from the parameters (nested estimators cloned first)
                params = {k: (v.__sklearn_clone__() if isinstance(v, _Estimator) else v)
                          for k, v in self.get_params(deep=False).items()}
                return type(self)(**params)
            raise _exception(text)
        # type(self) IS the state's class (a generated class, or a user's subclass of it, which scikit-learn's clone
        # keeps): no mojolearn_estimator_class read is needed for a clone
        cls = type(self)
        obj = cls.__new__(cls)
        od = obj.__dict__
        od["_handle"] = 0
        try:
            # the clone's state may keep the same lent buffers (ABI 11): it holds them too
            obj._adopt(family.value, state.value, lent=dict(d["_lent"]))
        except BaseException:
            _release_adopted(obj, family.value, state.value)
            raise
        for name in cls._PARAMS:
            v = d[name]
            od[name] = v.__sklearn_clone__() if isinstance(v, _Estimator) else v
        for name in cls._OWN_PARAMS:  # a user subclass's own parameters, as scikit-learn's clone copies them
            if name in d:
                od[name] = d[name]
        od["_extra"] = dict(d["_extra"]) if d.get("_extra") else None
        return obj


_EMPTY = _Named()


def _same(a, b):
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:  # an array compares element-wise
        return False


def _release_adopted(obj, family, state):
    """A state minted for `obj` whose adoption failed: freed once (by its finalizer when `_adopt` made one, which then
    never runs again; else directly)."""
    fin = obj.__dict__.get("_finalizer")
    obj.__dict__["_handle"] = _FREED
    if fin is not None:
        fin()
    else:
        _member_free(family, state)


_DEVICE_WORDS = {None: DEVICE_DEFAULT, "gpu": DEVICE_GPU, "cpu": DEVICE_CPU}


def _device_word(device):
    """A `device` argument as the core's device word (capi/mojolearn_core.h MOJOLEARN_DEVICE_*): the C entry takes
    the word, so a value with no word is refused here, in the constructor's words."""
    try:
        return _DEVICE_WORDS[device]
    except (KeyError, TypeError):
        raise ValueError("device must be None, 'gpu' or 'cpu', got %r" % (device,)) from None


def _model_load_state(data, device):
    """(family, state) of a model file's bytes (mojolearn_model_load; the core refuses a file it does not read, in
    words)."""
    word = _device_word(device)
    family, state = c_int64(-1), c_int64(0)
    data = bytes(data)
    src = ctypes.create_string_buffer(data, max(len(data), 1))
    with _PROCESS_LOCK:  # a load runs the member's NEW and IMPORT: the process lock covers every kind
        rc = _model_load(ctypes.addressof(src) if len(data) else None, len(data), word, byref(family), byref(state))
    if rc:
        _raise("model_load", rc)
    return family.value, state.value


def load_model(source, *, device=None):
    """Load any model file written by an estimator's ``save`` (in any language of Mojolearn) as an estimator of ITS
    class, whatever it is.

    Parameters
    ----------
    source : str, path-like, or bytes
        The file's path, or its bytes.
    device : {None, 'gpu', 'cpu'}, default None
        Where the loaded model runs, as the constructor's `device`: None the loaded library's column.

    Returns
    -------
    estimator
        The restored, fitted estimator.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = source
    else:
        with open(os.fspath(source), "rb") as f:
            data = f.read()
    return _Estimator.load_bytes(data, device=device)


def _restore(cls, params, saved):
    if cls._CONSTRUCT_INPUT is not None:
        # a class whose constructor takes the data and fits (the manifest's "construct_input"): made from its
        # parameters without the data, then given its fitted state from the saved one
        obj = cls.__new__(cls)
        obj.__dict__["_handle"] = 0
        obj._construct(tuple(params.get(p, d) for p, d in zip(cls._PARAMS, cls._DEFAULTS)))
    else:
        obj = cls(**params)
    if saved is not None:
        obj._restore_from(saved)
    return obj


def _warning_class(category):
    if category == 2:
        return RuntimeWarning
    if category == 3:
        module = sys.modules.get("sklearn.exceptions")
        return getattr(module, "UndefinedMetricWarning", UndefinedMetricWarning)
    return UserWarning


def _construct_by_name(name, **params):
    """A state of estimator `name` made by name with no Python class (the core refuses a name the C path does not
    serve in its words): for the conformance replay of c_pending and unrouted estimators."""
    named = _Named()
    for k, v in params.items():
        _pack(named, k.encode("utf-8"), v, "")
    family, state = c_int64(-1), c_int64(0)
    n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
    rc = _new_with_handles(name.encode("utf-8"), n, keys, kinds, numbers, integers, texts, tuples, handles,
                           byref(family), byref(state))
    if rc:
        _raise("estimator_new", rc)
    _member_free(family.value, state.value)
    return state.value


def estimator_names():
    """Every estimator name the loaded library describes (mojolearn_estimator_count / _name)."""
    out = []
    for i in range(_estimator_count()):
        length = c_int64(0)
        _estimator_name(i, None, 0, byref(length))
        buf = ctypes.create_string_buffer(length.value + 1)
        rc = _estimator_name(i, ctypes.addressof(buf), length.value + 1, byref(length))
        if rc:
            _raise("estimator_name", rc)
        out.append(buf.raw[:length.value].decode("utf-8"))
    return out


# ---- the public functions (ABI 9; generated wrappers in _generated_functions.py)


class _Function:
    """One public function: its id, found ONCE at import (a call by id looks nothing up), its visible outputs' names
    and kinds, and its thread word."""

    __slots__ = ("path", "types", "id", "out_names", "out_kinds", "lock", "refused", "result_object", "result_type",
                 "json_outputs", "accept", "lists", "list_outputs", "sparse_outputs", "star",
                 # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G2): the result class, decoded texts, json_text
                 # params, state outputs
                 "result_class", "texts", "json_text", "states")

    def __init__(self, path, types, result_object=False, json_outputs=(), dtypes=None, lists=None,
                 list_outputs=None, sparse_outputs=(), star=None, result_class=None, texts=None, json_text=(),
                 states=None):
        """ABI 11 (lane W2-GEN): `dtypes` {array: its manifest dtype names} (the dtypes passed by pointer as they are;
        an array not named takes the four core reals); `lists` {array: "list" | "named"} (an ARRAY LIST: the caller
        gives a sequence of arrays, or a dict of them for "named"; the key is repeated once per item, or
        "<array>.<name>"); `list_outputs` {output: the prefix of its fields} (a "list" output's "<name>_<i>" fields, a
        "per_item" output's "<list>_<output>_<i>"); `sparse_outputs` the outputs answered as CSR parts (fields
        NAME.indptr / .indices / .data / .shape)."""
        self.path = path
        self.types = types
        self.result_object = result_object
        # the outputs whose U8 bytes are a JSON document (the manifest's output "text": "json"): returned decoded
        self.json_outputs = frozenset(json_outputs)
        self.accept = {k: _accept_of(names) for k, names in (dtypes or {}).items()}
        self.lists = dict(lists or {})
        self.list_outputs = dict(list_outputs or {})
        self.sparse_outputs = frozenset(sparse_outputs)
        # the ARRAY LIST the Python function takes as *args (train_test_split(*arrays), resample(*arrays)): its
        # per-item outputs are returned item by item, as scikit-learn returns them (None: no such list)
        self.star = star
        # lane wire-gen: `result_class` (class name, fields or None, ((attribute, part class, ((python name, output),
        # ...)), ...)): the RESULT as that Python result class (the manifest's "result_class"); `texts` {output: "utf8" |
        # "bool" | "uint8"} decoded as such; `json_text` the params an adapter json-encodes from a dict / list / bool
        # (misc-b W4); `states` {output: class name}: a new state (family, handle) wrapped as an object of its class
        self.result_class = result_class
        self.texts = dict(texts or {})
        self.json_text = frozenset(json_text)
        self.states = dict(states or {})
        self.result_type = None
        self.id = -1
        self.out_names = ()
        self.out_kinds = ()
        self.lock = _FUNCTION_LOCK
        self.refused = "RuntimeError: mojolearn_capi: the package is not loaded"

    def resolve(self):
        fid = c_int64(-1)
        rc = _function_find(self.path.encode("utf-8"), byref(fid))
        if rc:
            self.refused = _text_of_error("function_find", rc)
            return self
        np_, na, no, dev, mo, flags = (c_int64() for _ in range(6))
        rc = _function_describe(fid.value, byref(np_), byref(na), byref(no), byref(dev), byref(mo), byref(flags))
        if rc:
            self.refused = _text_of_error("function_describe", rc)
            return self
        names, kinds = [], []
        for k in range(no.value):
            length, kind, dtype, rank = c_int64(), c_int64(), c_int64(), c_int64()
            _function_output(fid.value, k, None, 0, byref(length), byref(kind), byref(dtype), byref(rank))
            buf = ctypes.create_string_buffer(length.value + 1)
            rc = _function_output(fid.value, k, ctypes.addressof(buf), length.value + 1, byref(length), byref(kind),
                                  byref(dtype), byref(rank))
            if rc:
                self.refused = _text_of_error("function_output", rc)
                return self
            names.append(buf.raw[:length.value].decode("utf-8"))
            kinds.append(kind.value)
        self.id, self.out_names, self.out_kinds = fid.value, tuple(names), tuple(kinds)
        if self.result_object and names:
            # the Python function returns one result object: its outputs as attributes (made once here)
            self.result_type = collections.namedtuple(re.sub(r"\W", "_", self.path) + "_result", names, rename=True)
        self.lock = None if flags.value & GIL_FREE else _FUNCTION_LOCK
        self.refused = None
        return self


def _accept_of(names):
    """The dtype words a function array is passed in as it is, from its manifest dtype names: an array that takes a
    core real takes all four by pointer, as before ABI 11 (the core reads them), plus the new dtypes it names; an
    array of new dtypes only (a complex-only argument) takes those, so a real input is converted once into them."""
    codes = tuple(_DTYPE_NAMES[n] for n in names if n in _DTYPE_NAMES)
    if not codes or any(c in _CORE_REALS for c in codes):
        return _CORE_REALS + tuple(c for c in codes if c not in _CORE_REALS)
    return codes


def _function_array(a, key, accept=_CORE_REALS):
    """One array of a function as the core takes it: (_In, rank, shape). A number is rank 0, a vector rank 1, a
    matrix rank 2 by the copy rule; an array of rank above 2 is row-major (C order) by pointer, else copied once.
    `accept`: the dtype words passed as they are (the array's manifest dtypes; another is converted once). A
    bfloat16 array (ml_dtypes' dtype, which numpy has not) is passed by pointer as BF16 where the array takes it."""
    if DTYPE_BF16 in accept and getattr(getattr(a, "dtype", None), "name", None) == "bfloat16" \
            and hasattr(a, "__array_interface__"):
        if not a.flags.c_contiguous:
            raise ValueError("%s: a bfloat16 array is passed by pointer in C order (not converted here)" % key)
        return (_In(a.__array_interface__["data"][0], a.shape[0] if a.ndim else 1, 1, DTYPE_BF16, a, False, a.ndim),
                a.ndim, tuple(a.shape))
    if _is_int(a) or _is_real(a) or _is_bool(a):
        code = DTYPE_I64 if (_is_int(a) and not _is_bool(a)) else DTYPE_F64
        cell = (c_int64 if code == DTYPE_I64 else c_double)(a)
        return _In(ctypes.addressof(cell), 1, 1, code, cell, True, 0), 0, ()
    if _is_text_labels(a):
        # ABI 10 (decision (c)): an array of str labels (a metric's y_true / y_pred) as TEXT, rank 1: the values'
        # UTF-8 bytes, each followed by a NUL, in one buffer (one join, one encode)
        found, _kind = _labels_in(a)
        return found, 1, (found.rows,)
    layout = _sparse_layout(a)
    if layout is not None:
        found = _sparse_in(a, layout, key)  # ABI 10: a sparse matrix as its descriptor (rank 2)
        return found, 2, (found.rows, found.cols)
    ai = getattr(a, "__array_interface__", None)
    ndim = len(ai["shape"]) if ai is not None else (getattr(a, "ndim", None) if hasattr(a, "ndim") else None)
    if ndim is None:
        if _np is not None:
            a = _np.asarray(a)
            ndim = a.ndim
        else:
            ndim = memoryview(a).ndim
    if ndim <= 2:
        # ABI 11: the array's own dtypes by pointer (U8, U32, I8, C64, C128 where the manifest names them)
        found = _array_in(a, accept, (1, 2), key, integer_to=True)
        return found, found.ndim, (found.rows,) if found.ndim == 1 else (found.rows, found.cols)
    if _np is None:
        mv = memoryview(a)
        found = _buffer_in(mv.cast("B").cast(mv.format, (mv.nbytes // mv.itemsize,)), accept, (1,), key) \
            if mv.c_contiguous else None
        if found is None:
            found = _strided_in(mv, key)  # ABI 14: described; the core converts once
        return found, ndim, tuple(mv.shape)
    arr = _np.asarray(a)
    code = _ANY_TYPECODE.get(arr.dtype.str)
    if code is None or code not in accept or not arr.flags.c_contiguous:
        # ABI 14 (core-admission W-ADM3): another dtype or layout is described, never converted here
        found = _strided_in(arr, key)
        found.keep = (found.keep, a)
        return found, ndim, tuple(arr.shape)
    addr = arr.__array_interface__["data"][0]
    return _In(addr, arr.shape[0], 1, code, arr, arr is not a, ndim), ndim, tuple(arr.shape)


def _out_buffer(obj, key):
    """The caller's array given for an output (a parameter with "dst_of": matmul's `out`): written in place, by
    pointer, in its own dtype and shape (the core checks both against the output, in Python's words). It must be
    dense C order and writable: nothing is copied back."""
    ai = getattr(obj, "__array_interface__", None)
    if ai is None:
        raise TypeError("%s must be an array (an object with __array_interface__: a numpy array, a mojolearn_capi "
                        "Array)" % key)
    data = ai.get("data")
    shape = tuple(ai["shape"])
    code = _ANY_TYPECODE.get(ai["typestr"])  # ABI 11: a complex / U8 / U32 / I8 output's dst too
    strides = ai.get("strides")
    usable = isinstance(data, tuple) and not data[1] and not ai.get("offset", 0) and code is not None \
        and len(shape) <= RANK_MAX
    if usable:
        if len(shape) <= 2:
            usable = _contiguity(shape, strides, _ITEM[code]) == "C"
        else:
            usable = strides is None  # numpy publishes strides None for a C-contiguous array
    if not usable:
        raise ValueError("%s must be a writable, C-contiguous array of a dtype the core writes (float32, float64, "
                         "int32, int64, uint8, uint32, int8, complex64, complex128): the core writes it in place" % key)
    return data[0], len(shape), (c_int64 * max(len(shape), 1))(*shape), code


def _function_call(f, arrays, values, outs=()):
    """ONE CALL of a function: its arrays (a tuple of (key, value); None: an absent optional one), its values (a
    tuple of (key, value, default): a value that is its default object is not sent), and `outs` ((output name, the
    caller's array or None) for each parameter that names an output's dst: written in place and returned). Returns
    its outputs as the Python function does: one output itself; several, those present for these values (a
    conditional output absent is left out) as a tuple; a function whose result is an object (the manifest's
    "result_object") one object with every output as an attribute (None when absent)."""
    if f.refused is not None:
        raise _exception(f.refused)
    given = {name: obj for name, obj in outs if obj is not None}
    named = _Named()
    for key, v, dflt in values:
        if v is not dflt:
            if key in f.json_text and v is not None and not isinstance(v, str):
                v = _json.dumps(v)  # misc-b W4: the value's JSON text, once per call (the core parses it)
            _pack_value(named, key.encode("utf-8"), v, f.types.get(key, ""))
    akeys, ins, ranks, shapes = [], [], [], []
    for key, a in arrays:
        if a is None:
            continue
        accept = f.accept.get(key, _CORE_REALS)
        form = f.lists.get(key)
        if form is None:
            items = ((key, a),)
        elif form == "named":
            # an ARRAY LIST of named items: {name: array}, each keyed "<list>.<name>" (ABI 11, audit-p3-f6a N6')
            if not isinstance(a, dict):
                raise TypeError("%s is a dict of named arrays ({name: array})" % key)
            items = tuple(("%s.%s" % (key, name), item) for name, item in a.items())
        else:
            # an ARRAY LIST: a sequence of arrays, the key repeated once per item, in order (audit-p3-f3a L1)
            if hasattr(a, "__array_interface__") or not isinstance(a, (list, tuple)):
                raise TypeError("%s is a list or tuple of arrays" % key)
            items = tuple((key, item) for item in a)
        for item_key, item in items:
            found, rank, shape = _function_array(item, item_key, accept)
            akeys.append(item_key.encode("utf-8"))
            ins.append(found)
            ranks.append(rank)
            shapes.append((c_int64 * max(len(shape), 1))(*shape))
    na = len(akeys)
    no = len(f.out_names)
    n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
    c_akeys = (c_char_p * na)(*akeys) if na else None
    c_arrays = (c_void_p * max(na, 1))(*[i.addr for i in ins])
    c_ranks = (c_int64 * max(na, 1))(*ranks)
    c_dtypes = (c_int64 * max(na, 1))(*[i.dtype for i in ins])
    c_shapes = (c_void_p * max(na, 1))(*[ctypes.addressof(s) for s in shapes])
    s_ranks = (c_int64 * max(no, 1))()
    s_dtypes = (c_int64 * max(no, 1))()
    s_shapes = (c_int64 * (max(no, 1) * RANK_MAX))()
    values_out = (c_double * max(no, 1))()
    result = c_int64(0)
    outputs = [None] * no
    lock = f.lock or _NO_LOCK
    with lock:
        rc = _function_outputs(f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, na, c_akeys, c_ranks,
                               ctypes.addressof(c_shapes), s_ranks, s_shapes, s_dtypes)
        if rc:
            _raise("function_outputs", rc)
        # an ARRAY output whose size is known now: written by the core into its language array (row-major)
        dsts = [None] * no
        d_addr = (c_void_p * max(no, 1))()
        d_ranks = (c_int64 * max(no, 1))()
        d_dtypes = (c_int64 * max(no, 1))()
        d_shapes = (c_void_p * max(no, 1))()
        held = []
        for k in range(no):
            rank = s_ranks[k]
            ext = tuple(s_shapes[k * RANK_MAX + j] for j in range(rank))
            d_shapes[k] = ctypes.addressof(s_shapes) + k * RANK_MAX * 8
            mine = given.get(f.out_names[k])
            if mine is not None:
                # the caller's own array (S-DST-OF): its address, rank, shape and dtype as they are; the core refuses
                # one that is not the output's in Python's words
                addr, r, shape_arr, code = _out_buffer(mine, f.out_names[k])
                held.append(shape_arr)
                dsts[k] = mine
                d_addr[k] = addr
                d_ranks[k] = r
                d_dtypes[k] = code
                d_shapes[k] = ctypes.addressof(shape_arr)
            elif f.out_kinds[k] == OUTPUT_KIND_ARRAY and s_dtypes[k] in _DST_CODES and all(e >= 0 for e in ext) \
                    and f.out_names[k] not in f.json_outputs and f.out_names[k] not in f.list_outputs \
                    and f.out_names[k] not in f.sparse_outputs and f.out_names[k] not in f.states:
                # ABI 11: a complex / U8 / U32 / I8 / BF16 output too, in its own dtype (BF16 as its raw words)
                out, addr = _empty(s_dtypes[k], ext if rank else (1,))
                dsts[k] = out
                d_addr[k] = addr
                d_ranks[k] = rank
                d_dtypes[k] = s_dtypes[k]
        rc = _c_function_call(f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, na, c_akeys,
                            ctypes.addressof(c_arrays), c_ranks, ctypes.addressof(c_shapes), c_dtypes, no,
                            ctypes.addressof(d_addr), d_ranks, ctypes.addressof(d_shapes), d_dtypes, values_out, no,
                            byref(result))
        if rc:
            text = _text_of_error("function_call", rc)  # read before any other call on this thread
            if result.value:
                _result_free(result.value)
            raise _exception(text)
        notes = ()
        try:
            if result.value:
                # ABI 11: the function's warnings ride on its RESULT (mojolearn_result_notice); read before the free
                notes = _result_warnings(result.value)
            scalar = 0
            for k in range(no):
                if f.out_kinds[k] == OUTPUT_KIND_SCALAR:
                    if s_dtypes[k] >= 0:
                        outputs[k] = values_out[scalar]
                    scalar += 1
                elif dsts[k] is not None:
                    outputs[k] = dsts[k] if (s_ranks[k] or f.out_names[k] in given) else dsts[k][0]
                elif f.out_names[k] in f.list_outputs and result.value:
                    # ABI 11: a "list" / "per_item" output: its fields "<prefix><i>" (or a named item's name) in order
                    outputs[k] = _list_fields(result.value, f.list_outputs[f.out_names[k]])
                elif f.out_names[k] in f.sparse_outputs and result.value:
                    outputs[k] = _sparse_fields(result.value, f.out_names[k])
                elif s_dtypes[k] >= 0 and result.value:
                    if f.out_names[k] in f.json_outputs:
                        outputs[k] = _json.loads(_result_bytes(result.value, f.out_names[k]).decode("utf-8"))
                    else:
                        outputs[k] = _result_field(result.value, f.out_names[k])
        finally:
            if result.value:
                _result_free(result.value)
    del keep, ins, held
    for message, category in notes:
        warnings.warn(message, category, stacklevel=3)
    if f.states or f.texts:
        # lane wire-gen: a new state output (nn2b D3, lm1 G3: wire-core contract A5) as an object of its class; a "text"
        # output decoded (lack-b W4: bool / uint8; utf8)
        for k in range(no):
            name = f.out_names[k]
            if name in f.states and outputs[k] is not None:
                pair = outputs[k].tolist() if hasattr(outputs[k], "tolist") else list(outputs[k])
                cls = _class_for(f.states[name]) if f.states[name] else None
                outputs[k] = _wrap_state(int(pair[0]), int(pair[1]), cls, fitted=False)
            elif name in f.texts:
                outputs[k] = _decode_text(outputs[k], f.texts[name])
    if f.result_class is not None:
        return _make_record(f.result_class, {f.out_names[k]: outputs[k] for k in range(no)})
    if f.result_type is not None:
        return f.result_type(*outputs)
    if f.star is not None:
        # *arrays (scikit-learn's train_test_split / resample form): the per-item outputs item by item (train_0,
        # test_0, train_1, test_1, ...); one per-item output of one array: that array itself (resample)
        per = [outputs[k] for k in range(no) if f.out_names[k] in f.list_outputs and outputs[k] is not None]
        flat = [o[i] for i in range(min((len(o) for o in per), default=0)) for o in per]
        return flat[0] if len(per) == 1 and len(flat) == 1 else flat
    if no == 1:
        return outputs[0]
    present = tuple(o for k, o in enumerate(outputs) if not (o is None and s_dtypes[k] < 0))
    return present[0] if len(present) == 1 else present


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_LOCK = _NoLock()


def _result_bytes(result, name):
    """A U8 field of a RESULT as its bytes, copied once as stored (dst_dtype -1)."""
    key = name.encode("utf-8")
    rows, cols, dtype = c_int64(), c_int64(), c_int64()
    rc = _result_get(result, key, None, 0, -1, byref(rows), byref(cols), byref(dtype))
    if rc:
        _raise("result_get", rc)
    n = rows.value * max(cols.value, 1) * _ITEM.get(dtype.value, 1)
    buf = ctypes.create_string_buffer(max(n, 1))
    if n:
        rc = _result_get(result, key, ctypes.addressof(buf), n, -1, byref(rows), byref(cols), byref(dtype))
        if rc:
            _raise("result_get", rc)
    return buf.raw[:n]


def _result_field(result, name):
    """A field kept in a RESULT, copied once into its language array (row-major, the extents result_shape gives);
    a rank-0 field as a Python number; a TEXT field (ABI 10: get_feature_names_out's names) as an array of str
    (scikit-learn's object array; a list without numpy)."""
    key = name.encode("utf-8")
    rows, cols, dtype = c_int64(), c_int64(), c_int64()
    rc = _result_get(result, key, None, 0, -1, byref(rows), byref(cols), byref(dtype))
    if rc:
        _raise("result_get", rc)
    if dtype.value == DTYPE_TEXT:
        n = cols.value  # its byte count, every NUL included
        buf = ctypes.create_string_buffer(max(n, 1))
        if n:
            rc = _result_get(result, key, ctypes.addressof(buf), n, -1, byref(rows), byref(cols), byref(dtype))
            if rc:
                _raise("result_get", rc)
        values = _texts_of(buf.raw[:n])
        return _np.asarray(values, dtype=object) if _np is not None else values
    if dtype.value == DTYPE_NONE:
        return None  # ABI 11: a field whose value is Python's None
    rank = c_int64(0)
    shape = (c_int64 * RANK_MAX)()
    rc = _result_shape(result, key, byref(rank), shape)
    if rc:
        _raise("result_shape", rc)
    # ABI 11: every dtype in its own form (a C64 field into numpy complex64, U8 / U32 / I8 as such, BF16 as its raw
    # 16-bit words, DATETIME_NS as datetime64[ns]); another stored dtype into float64
    code = dtype.value if dtype.value in _DST_CODES or dtype.value == DTYPE_DATETIME_NS else DTYPE_F64
    r = rank.value
    ext = tuple(shape[j] for j in range(r)) if r else (1,)
    out, addr = _empty(code, ext)
    n = _ITEM[code]
    for e in ext:
        n *= e
    if n:
        # a dtype kept as stored is copied with dst_dtype -1 (no conversion asked); float64 for the others
        ask = -1 if code == dtype.value else code
        rc = _result_get(result, key, addr, n, ask, byref(rows), byref(cols), byref(dtype))
        if rc:
            _raise("result_get", rc)
    if code == DTYPE_DATETIME_NS and _np is not None:
        out = out.view("datetime64[ns]")
    if r == 0:
        if code in (DTYPE_C64, DTYPE_C128):
            if _np is not None:
                return complex(out[0])
            re_im = out.tolist()[0]  # without numpy: the (re, im) pair
            return complex(re_im[0], re_im[1])
        v = out[0]
        if code == DTYPE_DATETIME_NS:
            return v
        return int(v) if code in (DTYPE_I32, DTYPE_I64, DTYPE_U8, DTYPE_U32, DTYPE_I8, DTYPE_BF16) else float(v)
    return out


#: the dtypes an output is written / read in as they are (the four core reals and ABI 11's U8, BF16 (raw words),
#: U32, I8, C64, C128)
_DST_CODES = frozenset((DTYPE_F32, DTYPE_F64, DTYPE_I32, DTYPE_I64, DTYPE_U8, DTYPE_BF16, DTYPE_U32, DTYPE_I8,
                        DTYPE_C64, DTYPE_C128))
#: the RESULT fields the core reserves for notices (W2-CAPI mojolearn_result_notice): never an output
_RESERVED_FIELDS = frozenset(("notices", "notice_categories"))


def _result_warnings(result):
    """The warnings a RESULT carries (ABI 11 mojolearn_result_notice), as [(text, warning class)] in Python's order:
    notice 0, 1, ... until *category is -1 (past the end). One call when there is none; two per warning (the length,
    then the text). Read before the RESULT is freed; raised by the caller after its lock is released."""
    found = []
    i = 0
    while True:
        length, category = c_int64(0), c_int64(-1)
        rc = _result_notice(result, i, byref(category), None, 0, byref(length))
        if rc:
            _raise("result_notice", rc)
        if category.value < 0:
            return found
        buf = ctypes.create_string_buffer(length.value + 1)
        rc = _result_notice(result, i, byref(category), ctypes.addressof(buf), length.value + 1, byref(length))
        if rc:
            _raise("result_notice", rc)
        found.append((buf.raw[:length.value].decode("utf-8"), _warning_class(category.value)))
        i += 1


def _result_dtype(result, name):
    """The stored dtype of a RESULT field (one sizing read, nothing copied)."""
    rows, cols, dtype = c_int64(), c_int64(), c_int64()
    rc = _result_get(result, name.encode("utf-8"), None, 0, -1, byref(rows), byref(cols), byref(dtype))
    if rc:
        _raise("result_get", rc)
    return dtype.value


def _result_names(result):
    """Every field name of a RESULT, in its order (mojolearn_result_count / _name), the reserved notice fields left
    out."""
    count = c_int64(0)
    rc = _result_count(result, byref(count))
    if rc:
        _raise("result_count", rc)
    names = []
    for i in range(count.value):
        length = c_int64(0)
        rc = _result_name(result, i, None, 0, byref(length))
        if rc:
            _raise("result_name", rc)
        buf = ctypes.create_string_buffer(length.value + 1)
        rc = _result_name(result, i, ctypes.addressof(buf), length.value + 1, byref(length))
        if rc:
            _raise("result_name", rc)
        name = buf.raw[:length.value].decode("utf-8")
        if name not in _RESERVED_FIELDS:
            names.append(name)
    return names


def _verify_columns(coverage, flags, fields):
    """THE CORE VERIFY (ABI 12, lane CORE-VERIFY): mojolearn_verify_run over every lane (MOJOLEARN_VERIFY_ALL, `flags`)
    or, with `coverage`, mojolearn_verify_coverage; the RESULT's `fields` (the manifest's "verify_report" /
    "verify_coverage" names, passed by the generated `verify()`) read once each into {name: list}, the RESULT freed.
    Under the process-wide lock: the verify makes, fits and frees states of kinds without MOJOLEARN_GIL_FREE and calls
    functions (capi/mojolearn_core.h THREADS). The core compares and hashes; this reads."""
    result = c_int64(0)
    with _PROCESS_LOCK:
        rc = _verify_coverage(byref(result)) if coverage else _verify_run(-1, flags, byref(result))
    if rc:
        _raise("verify_coverage" if coverage else "verify_run", rc)
    try:
        return {name: list(_result_field(result.value, name)) for name in fields}
    finally:
        _result_free(result.value)


def _result_int64s(result, key):
    """(rank, the int64 elements) of a RESULT field (a handle-valued attribute's handles and families)."""
    rank = c_int64(0)
    shape = (c_int64 * RANK_MAX)()
    rc = _result_shape(result, key, byref(rank), shape)
    if rc:
        _raise("result_shape", rc)
    n = 1
    for j in range(rank.value):
        n *= shape[j]
    buf = (c_int64 * max(n, 1))()
    rows, cols, dtype = c_int64(), c_int64(), c_int64()
    if n:
        rc = _result_get(result, key, ctypes.addressof(buf), n * 8, DTYPE_I64, byref(rows), byref(cols),
                         byref(dtype))
        if rc:
            _raise("result_get", rc)
    return rank.value, list(buf[:n])


def _list_fields(result, prefix):
    """A "list" / "per_item" output (ABI 11): its fields "<prefix><i>" in index order, as a list; a named list's
    per-item fields ("<prefix><item name>") as a dict {name: value} in the RESULT's order."""
    indexed, named = [], {}
    for name in _result_names(result):
        if not name.startswith(prefix):
            continue
        rest = name[len(prefix):]
        if rest.isdigit():
            indexed.append((int(rest), name))
        else:
            named[rest] = _result_field(result, name)
    if named and not indexed:
        return named
    return [_result_field(result, name) for _i, name in sorted(indexed)]


#: a sparse output's parts (CSR), field NAME.<part>
SparseOutput = collections.namedtuple("SparseOutput", ("data", "indices", "indptr", "shape"))


def _item(value, k):
    """Item k of a Python pair / tuple argument whose items are C arrays (lane wire-gen2: weight_bounds=(0, 1),
    eval_set=(X_eval, y_eval)); None when the argument or that item is not given. Selection, never computing."""
    if value is None:
        return None
    items = tuple(value)
    return items[k] if k < len(items) else None


def _field(value, name):
    """A named field of a method's answer: a dict's key, a record's / named tuple's attribute."""
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _state_dict_out(value, text, arrays):
    """parity-nn W-NN16 (lane parity; manifest "python_state_dict": {"text", "arrays"}): Python's ONE state dict from
    the answer's JSON text field `text` (decoded) with the arrays `arrays` added under their names. A change of form
    only."""
    raw = _field(value, text)
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).decode("utf-8")
    elif raw is not None and not isinstance(raw, (str, dict)) and hasattr(raw, "tobytes"):
        raw = raw.tobytes().decode("utf-8")
    out = dict(raw) if isinstance(raw, dict) else (_json.loads(raw) if raw else {})
    for name in arrays:
        out[name] = _field(value, name)
    return out


def _state_dict_in(state, arrays):
    """parity-nn W-NN16: Python's ONE state dict split into (the arrays `arrays` in that order, None when absent; the
    JSON text of every other key), the inverse of `_state_dict_out`."""
    if not isinstance(state, dict):
        raise TypeError("state must be a dict (the one export_state / state_dict returns), got %s"
                        % type(state).__name__)
    rest = {k: v for k, v in state.items() if k not in arrays}
    return tuple(state.get(a) for a in arrays), _json.dumps(rest)


def _item_or(value, k, default):
    """Item k of a Python tuple argument whose items are C values (parity-classic W8: optimize.minimize's args), or
    the value's default object when the tuple does not hold it (then nothing is sent). Selection, never computing."""
    if value is None:
        return default
    items = tuple(value)
    return items[k] if k < len(items) else default


def _sparse_fields(result, name):
    """A "sparse" output (ABI 11): its CSR parts NAME.data / .indices / .indptr / .shape, each read once, as one
    SparseOutput (no SciPy: scipy.sparse.csr_matrix((data, indices, indptr), shape=shape) makes it one)."""
    shape = _result_field(result, name + ".shape")
    shape = tuple(int(s) for s in (shape.tolist() if hasattr(shape, "tolist") else shape))
    return SparseOutput(_result_field(result, name + ".data"), _result_field(result, name + ".indices"),
                        _result_field(result, name + ".indptr"), shape)


# a splitter's split (core/split_member.mojo TRANSFORM): every fold's rows back to back, with each fold's end
_FOLD_FIELDS = ("train", "train_ends", "test", "test_ends")


def _folds_of(fields):
    """The (train, test) row-number arrays of each fold, from the four fields (views of the two arrays: no copy)."""
    train, train_ends, test, test_ends = (fields[k] for k in _FOLD_FIELDS)
    t_ends = train_ends.tolist() if hasattr(train_ends, "tolist") else list(train_ends)
    s_ends = test_ends.tolist() if hasattr(test_ends, "tolist") else list(test_ends)
    if _np is None:
        train, test = train.tolist(), test.tolist()

    def gen():
        a = b = 0
        for te, se in zip(t_ends, s_ends):
            yield train[a:te], test[b:se]
            a, b = te, se
    return gen()


def _resolve_all(methods, functions):
    """Every method's operation words and every function's id, read ONCE at import (each call then looks nothing
    up)."""
    for m in methods:
        m.resolve()
    for f in functions:
        f.resolve()
