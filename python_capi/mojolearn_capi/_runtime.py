# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
  3. arrays in as their strided descriptors, out BY POINTER (`_array_in`, `_empty`): the copy rule is stated there;
  4. errors: a nonzero return raises the Python exception the core's class word names, with the core's text;
  5. lifetime: the core owns the state; an estimator holds its handle, freed once by its finalizer or by close().

Cost per public call (the hot path is this glue; nothing here loops over rows or elements):
  (lane adopt-py, 2026-12-10: every fit and call is ONE member_call_named, its output's form ONE member_call_form;
  a refusal is read by ONE core_last_error_result; get_params' nested keys and a wrapped state's parameters are ONE
  estimator_get_params; a composed or keyed attribute ONE estimator_present; a function's outputs ONE
  function_call_form. Each RESULT is then read by the one nested reader: per field its name, size and copy)
  fit             member_call_named (+ member_call_form before it for fit_predict / fit_transform; + the notice
                  reads when the kind has MOJOLEARN_CAN_NOTICES; + 2 reads of
                  classes_ after a fit on TEXT labels; when a parameter was set as an attribute since the last fit:
                  one estimator_set_params + capabilities on the same state, and only where the core cannot carry a
                  fitted state into the values, before a full fit, a new state instead (new_with_handles +
                  capabilities twice, the old one freed))
  set_params      estimator_set_params + capabilities; on a fitted state whose fit the core cannot carry into the
                  values (or a grid value): one scratch state made from the values and freed (new_with_handles +
                  capabilities + free), so a bad value is raised now
  predict / transform / predict_proba / any rows method: member_call_form, then member_call_named
  score           member_call_named
  a method whose output is a RESULT (get_feature_names_out, split, get_n_splits, radius_neighbors, a grid's
                  iteration): member_call_named, then per output field result_shape + 2 result_get, then result_free
                  (+ the notice reads when the kind has MOJOLEARN_CAN_NOTICES)
  a fitted attribute: 2 calls (size, copy) at its first read after a fit (+ attribute_shape for an attribute whose
                  rank a setting decides); later reads are a plain instance-dict hit
  numeric_mode_used / vendor_used: member_used; save: model_save twice (size, copy); load: model_load + capabilities
                  + estimator_class twice (the file's class, checked)
  a handle-valued attribute (best_estimator_, kernel_, estimators_): estimator_result + result_get per field + result
                  free, then per handle estimator_class twice + capabilities, at its first read after a fit
  a method that answers a result object (STL's fit: DecomposeResult): its call, the object's fields in its RESULT
Parameters are sent at construction (mojolearn_estimator_new_with_handles) and by set_params, never re-sent per fit:
the header keeps them with the state.
"""

import abc
import array as _array_mod
import builtins
import collections
import collections.abc
import ctypes
import datetime as _datetime
import functools
import inspect
import itertools
import json as _json
import math
import os
import re
import struct as _struct
import sys
import threading
import types
import warnings
import weakref
from ctypes import POINTER, byref, c_char_p, c_double, c_int64, c_void_p
from pathlib import PurePath as _PurePath  # (lane thin6-core, item 3: the one path-like type whose __fspath__ is read)

from . import _generated_constants as _K
from . import _packed  # THE PACKED SETS: a GPU library's set unpacked at its first use (_load)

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
#: ABI 15 (wave 3, lane parity-wiring): mojolearn_estimator_get_param_times (not called here: Python keeps datetime64[ns]
#: as the core's nanoseconds); a block's bool array taken as MOJOLEARN_DTYPE_BOOL
#: ABI 16 (lane w663, task L2): MOJOLEARN_VALUE_TEXT_COLUMN 19, the one form a list of str is sent in (`_texts_value`)
#: ABI 17 (lanes w683, w687, w691): the direct DLPack form (LAYOUT_DLPACK), a run's outputs as RESULT fields on the
#: device, the sizing call given the arrays' addresses
RUNTIME_ABI = 17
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
           "NONE_NAN_BITS": 0x7FF800004E4F4E45,
           # adapters3 (wire6 W6-2): the per-call notice channel (capi/mojolearn_core.h MOJOLEARN_CALL_NOTICES, bit 61,
           # or-ed into a call's flags; rc MOJOLEARN_NOTICED: success, the call left warnings to read)
           "CALL_NOTICES": 1 << 61, "NOTICED": 3,
           # lane forms-c: a caller's device array (capi MOJOLEARN_LAYOUT_DEVICE, MOJOLEARN_DEVICE_ARRAY_WORDS)
           "LAYOUT_DEVICE": 16384, "DEVICE_ARRAY_WORDS": 22,
           # lane w687 (ABI 17): THE DIRECT DLPACK FORM (capi MOJOLEARN_LAYOUT_DLPACK: the managed tensor's address
           # where the array goes, described by the core)
           "LAYOUT_DLPACK": 32768}, **getattr(_K, "CORE_WORDS", {}))
# (Deleted, lane adopt-py (behind-c-a E1): CLASSES_GIVEN, mojolearn_member_fit's "y as given" word; every fit is
# mojolearn_member_call_named, which takes y as held)
#: adapters4 (genfix4 G4-4 / genfix5 G5-2): a float16 model's outputs, attributes and RESULT fields in their own dtype
DTYPE_F16 = _W["DTYPE_F16"]
CALL_NOTICES = _W["CALL_NOTICES"]
#: capi MOJOLEARN_CALL_CHECK_DST (bit 60, behind-c-a E1): mojolearn_member_call_named checks a dst's extents in its words
CALL_CHECK_DST = _W.get("CALL_CHECK_DST", 1 << 60)
CALL_KEEP_FORM = 1 << 59
#: capi MOJOLEARN_CALL_DST_ORDER: a matrix answer of order='F' is presented with LAYOUT_COLUMN_MAJOR in its dtype word,
#: and allocated and passed so (`_empty`)
CALL_DST_ORDER = _W.get("CALL_DST_ORDER", 1 << 62)
NOTICED = _W["NOTICED"]
FORM_STALE = _W.get("FORM_STALE", 4)
#: lane w14-core item 1 (capi MOJOLEARN_TEXT_OBJECTS / _TEXT_FIXED): a fit's TEXT y given as objects (the y word flag);
#: a label answer's TEXT form word (a RESULT field's unit word, a PRESENT_TEXTS form's word 3): a fixed-width text array
TEXT_OBJECTS = _W.get("TEXT_OBJECTS", 32768)
TEXT_FIXED = _W.get("TEXT_FIXED", 1)
#: lane w14-core item 3 (capi MOJOLEARN_FIELD_BYTES): a U8 RESULT field's unit word: one byte string (bytes)
FIELD_BYTES = _W.get("FIELD_BYTES", 2)
#: adapters3 (wire6 W6-1, audit-move-a W1): the reserved TEXTS keyword of the caller's column names (old
#: `_sk_validate._column_names`); the core keeps them at fit, compares them at every later call and raises the old
#: package's ValueError / warnings (core/admission_feature_names.mojo)
_FEATURE_NAMES_IN = b"feature_names_in"
LAYOUT_Y_MATRIX = _W["LAYOUT_Y_MATRIX"]
LAYOUT_STRIDED = _W["LAYOUT_STRIDED"]
VALUE_STRIDED = _W["VALUE_STRIDED"]
# (Deleted, lane adopt-py (core-forms B5): VALUE_BOOLS, the INTEGERS flag this adapter set on a boolean mask; the core
# reads a mask from the UNTYPED value, `_bools_mask_value`)
#: leftovers3 W-LO9: a None inside NUMBERS / a DICT number is this NaN (a caller's own NaN stays a plain NaN)
_NONE_NAN = _struct.unpack("<d", _struct.pack("<Q", _W["NONE_NAN_BITS"]))[0]
LAYOUT_COLUMN_MAJOR = 256
LAYOUT_SPARSE = 1024
SPARSE_CSR, SPARSE_CSC, SPARSE_COO = 1, 2, 3
SPARSE_CANONICAL = 2
#: core12 (capi/mojolearn_core.h MOJOLEARN_SPARSE_STRIDED_PARTS): the descriptor's parts are rank-1 strided descriptors
#: (replaces this adapter's SPARSE_COUNTED 8: the core counts the parts from their extents)
SPARSE_STRIDED_PARTS = 16
OP_FIT = 3
OP_TRANSFORM = 9
OP_PARTIAL_FIT = 11
# THE KEPT FORMS (lane predict-cache, Andrew 2026-12-11; the model is Go's `presentedForm`, audit adopt-go-cpp): a PLAIN
# call (an op that changes no state: capi MOJOLEARN_OP_PREDICT 4, _PREDICT_PROBA 5, _DECISION 6, _SCORE 7, _TRANSFORM 9,
# _INVERSE_TRANSFORM 10, _PREDICT_STD 12, _SCORE_SAMPLES 13, _NAMES 64; no query word) keeps its presented form on the
# estimator (`Estimator._kept_form`) while no call that may change its state has run since. AUDIT predict-cache, THE
# RULE: the estimator's OWN call that may change its state (a fit, a partial step, any other op, any call with a query
# word, set_params, set_attribute) drops ITS kept forms (`_own_changed`, under its lock); `_FORM_GEN`, which every kept
# form must also match, is bumped only by a function call (which may fit the estimators it is given). Nothing else
# reaches a state through another estimator: a meta-estimator CLONES the nested estimators it is given when it is made
# (capi/mojolearn_core.h MOJOLEARN_VALUE_ESTIMATOR) and the states an attribute hands back are new states. (Was bumped,
# under a lock, by every fit of any estimator: a serving loop lost its forms whenever another estimator fitted.)
# Every method that changes its state outside a fit carries a query word (a decode session's step / decode / forward /
# sync_state / close, a layer verb: core/schema/*.json), so a plain call never changes its own form.
_PLAIN_OPS = _K.OPS_KEEP_STATE  # (the manifest's ops_keep_state; was a fixed list here)
_QUERY_MASK = 0xFFFF
_FORM_SLOTS = 8  # the forms an estimator keeps (its few plain methods at their few X shapes)
_FORM_GEN = [0]  # (a list: read without the lock, bumped under it)
_FORM_GEN_LOCK = threading.Lock()


def _state_may_change():
    """Marks every kept presented form stale (`_FORM_GEN`). Once per call that may change a state."""
    with _FORM_GEN_LOCK:
        _FORM_GEN[0] += 1

# (Deleted, lane adopt-py (behind-c-a E2): SIZE_FIT_OUTPUT, the fit-output ask's flag this adapter or-ed in; the core's
# mojolearn_member_call_form makes the ask from the fit's own op and flags)
CAN_NOTICES = 134217728
OUTPUT_KIND_SCALAR = 0
OUTPUT_KIND_ARRAY = 1
RANK_MAX = 8
DEVICE_GPU = 0
DEVICE_DEFAULT = 2
MODE_FAST = 0
#: vendor code -> word (the manifest's vendor_codes; was a fixed table here)
_VENDOR_WORDS = {code: word for word, code in _K.VENDOR_CODES.items()}

_VALUE = _K.VALUE_KINDS
_IN = _K.INPUTS
_OUT = _K.OUTPUTS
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
#: capi MOJOLEARN_VALUE_UNTYPED (ABI 15, core-forms B5): a value the core reads by the parameter's stated type
VALUE_UNTYPED = getattr(_K, "VALUE_FLAGS", {}).get("untyped", 1024)
# (lane adapters-thin: LENT_MIN_ELEMENTS deleted; the core alone decides view or copy)

# element size and the numpy / buffer forms of each dtype word. BF16 has no numpy dtype: its elements travel as their
# raw 16-bit words (uint16), never converted here (a conversion would be computation)
_ITEM = {DTYPE_F32: 4, DTYPE_F64: 8, DTYPE_I32: 4, DTYPE_I64: 8, DTYPE_U8: 1, DTYPE_BF16: 2, DTYPE_U32: 4, DTYPE_I8: 1,
         DTYPE_C64: 8, DTYPE_C128: 16, DTYPE_DATETIME_NS: 8, DTYPE_F16: 2,
         # lane doors-data D1: a classifier's classes_ / predict in its labels' dtype (the core decides and writes it)
         _W["DTYPE_BOOL"]: 1, _W["DTYPE_I16"]: 2, _W["DTYPE_U16"]: 2, _W["DTYPE_U64"]: 8}
# (adapters4, G4-4 / G5-2: float16 as numpy's float16, "<f2"; before, a float16 answer was given a float64 buffer)
# (uint16 has no entry of its own: its "<u2" is BF16's, which `_empty` lays it out as)
_TYPESTR = {DTYPE_F32: "<f4", DTYPE_F64: "<f8", DTYPE_I32: "<i4", DTYPE_I64: "<i8", DTYPE_U8: "|u1", DTYPE_BF16: "<u2",
            DTYPE_U32: "<u4", DTYPE_I8: "|i1", DTYPE_C64: "<c8", DTYPE_C128: "<c16", DTYPE_F16: "<f2",
            _W["DTYPE_BOOL"]: "|b1", _W["DTYPE_I16"]: "<i2", _W["DTYPE_U64"]: "<u8"}
# (no memoryview format for the complex words: without numpy a complex output is its (re, im) pairs, `_empty`)
_FORMAT = {DTYPE_F32: "f", DTYPE_F64: "d", DTYPE_I32: "i", DTYPE_I64: "q", DTYPE_U8: "B", DTYPE_BF16: "H",
           DTYPE_U32: "I", DTYPE_I8: "b", DTYPE_F16: "e", _W["DTYPE_BOOL"]: "?", _W["DTYPE_I16"]: "h",
           _W["DTYPE_U64"]: "Q"}
# an __array_interface__ typestr (native little-endian forms) -> the core's dtype word: the four core reals (the X /
# y / weights rule), and every dtype a function array, an output dst or a given X may carry
_TYPECODE = {"<f4": DTYPE_F32, "<f8": DTYPE_F64, "<i4": DTYPE_I32, "<i8": DTYPE_I64}
_ANY_TYPECODE = dict(_TYPECODE, **{"|u1": DTYPE_U8, "<u4": DTYPE_U32, "|i1": DTYPE_I8, "<c8": DTYPE_C64,
                                   "<c16": DTYPE_C128, "<f2": DTYPE_F16})
if sys.byteorder == "big":  # pragma: no cover - the core's buffers are host order; numpy writes ">" on such a host
    _TYPECODE = {k.replace("<", ">"): v for k, v in _TYPECODE.items()}
    _ANY_TYPECODE = {k.replace("<", ">"): v for k, v in _ANY_TYPECODE.items()}
    _TYPESTR = {k: v.replace("<", ">") for k, v in _TYPESTR.items()}
# a buffer-protocol format (struct syntax, native) -> the core's dtype word; checked against the item size
_BUFFER_CODE = {"f": DTYPE_F32, "d": DTYPE_F64, "i": DTYPE_I32, "l": None, "q": DTYPE_I64, "B": DTYPE_U8,
                "I": DTYPE_U32, "b": DTYPE_I8, "Zf": DTYPE_C64, "Zd": DTYPE_C128}

# ---- library loading


class LibraryError(ImportError):
    """The core library could not be loaded, or is not the one this package was generated for.

    `code` is "LIBRARY_NOT_FOUND"; `details` is the dict every Mojolearn error has, with the directory that was
    searched as `searched`."""
    code = "LIBRARY_NOT_FOUND"  # (the core's identifier, src/core/error_identifiers.mojo: no core is loaded to say it)

    @property
    def details(self):
        # (written out: raised while this module still loads, before `_DETAILS`)
        return {"error": self.code, "operation": None, "argument": None, "reason": str(self), "supported": None,
                "see": None, "given": None, "nearest": None, "instead": None, "searched": os.environ.get("MOJOLEARN_LIB_DIR") or os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "lib")}


def _load_error(why):
    return LibraryError(
        "mojolearn: %s. Set MOJOLEARN_LIB_DIR (the directory of libmojolearn_core; default: the package's lib/ "
        "directory), MOJOLEARN_RUNTIME_LIB_DIR (the directory of libKGENCompilerRTShared and libAsyncRTMojoBindings, "
        "<repo>/.pixi/envs/default/lib; default: MOJOLEARN_LIB_DIR) and, to choose a column or the fast mode yourself, "
        "MOJOLEARN_LIB_NAME (mojolearn_core_<target>_<identical|fast>); see python_capi/README.md" % why)


# (the MOJOLEARN_LIB_NAME pattern `_LIB_NAME` is deleted: the selector refuses a name that is no installed library,
# naming the installed ones, adapters/select/mojolearn_select.c `sel_choose` rule 1)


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


# ---- the host check (x86-64-v3) and the ROCm single-runtime step are the selector's (adapters/select/mojolearn_select.c,
# lane core10 mechanism 1): it runs both before it answers, for every language. Python keeps only its own version test.
# (lane py-thin: `_X86_64_V3`, `_host_check`'s CPU part, `_ROCM_RUNTIME_NAMES`, `_ROCM_ENV_SWITCH`, `_rocm_stem`,
# `_rocm_loaded_copies`, `_rocm_conf_dirs`, `_rocm_locate` and `_rocm_single_runtime` deleted; last at 5108d95848)


def _python_check():
    if sys.version_info[:2] < (3, 10):
        raise ImportError("Mojolearn needs Python 3.10 or newer; this is %d.%d" % sys.version_info[:2])


class RocmRuntimeConflict(LibraryError):
    """torch (or another library) loaded a HIP runtime that the Mojo runtime would not reuse, so the first device use
    would map a second copy (the selector's rc 2)."""


def _choose(libdir, explicit):
    """WHICH LIBRARY: adapters/select/mojolearn_select.c, the one place the rule lives for every adapter (an explicit
    name wins; else the installed identical GPU library whose device is present; else the CPU library; else an error),
    reached through libmojolearn_select beside the core libraries. The selector also refuses a Linux x86-64 CPU without
    x86-64-v3 (rc 1) and, for an AMD column, runs the ROCm single-runtime step (rc 2 when a loaded copy would be
    duplicated) before it answers. Called once, at import. A directory without the selector (hand-made) gets neither
    check."""
    path = os.path.join(libdir, "libmojolearn_select" + _ext())
    if not os.path.isfile(path):
        # a directory without the selector (a hand-made one): only an explicit choice or the CPU library is possible
        return explicit or "mojolearn_core"
    sel = _open(path)
    fn = sel.mojolearn_select_library
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int64]
    fn.restype = ctypes.c_int64
    out = ctypes.create_string_buffer(4096)
    rc = fn(libdir.encode(), (explicit or "").encode(), out, len(out))
    text = out.value.decode(errors="replace")
    if rc == 2:
        raise RocmRuntimeConflict(text)
    if rc != 0:
        raise LibraryError(text)
    # the message of a fall-back to the CPU library (a Mac whose Metal cannot run the installed Metal library), as a
    # Python warning: a notebook or an IDE shows it, where the C library's standard error is not shown
    note = sel.mojolearn_select_note
    note.argtypes = [ctypes.c_char_p, ctypes.c_int64]
    note.restype = ctypes.c_int64
    if note(out, len(out)):
        warnings.warn(out.value.decode(errors="replace"), RuntimeWarning, stacklevel=2)
    return text


def _load():
    """The core library of the chosen column, its two Mojo runtime libraries opened FIRST by full path (the core names
    them as @rpath / DT_NEEDED entries, which then match the images already loaded, as the Julia adapter does)."""
    _python_check()
    here = os.path.dirname(os.path.abspath(__file__))
    libdir = os.environ.get("MOJOLEARN_LIB_DIR") or os.path.join(here, "lib")
    rtdir_given = os.environ.get("MOJOLEARN_RUNTIME_LIB_DIR")
    rtdir = rtdir_given or libdir
    explicit = os.environ.get("MOJOLEARN_LIB_NAME", "")
    name = _choose(libdir, explicit)
    runtime = []
    for rt in ("libKGENCompilerRTShared", "libAsyncRTMojoBindings"):
        path = os.path.join(rtdir, rt + _ext())
        if os.path.isfile(path):
            runtime.append(_open(path))
        elif rtdir_given:
            raise _load_error("no %s%s in MOJOLEARN_RUNTIME_LIB_DIR (%s)" % (rt, _ext(), rtdir))
        # else: not beside the core library either; the core library's own rpath must find it
    # THE PACKED SETS (_packed.py): a GPU library travels in its vendor's archive and its set is unpacked at its first
    # use, where the library finds its units and neighbours beside itself; the CPU library, and any library of a
    # directory with no archive, is opened from libdir. Resolved here, once per process; no call looks it up again
    try:
        where = _packed.place_of(libdir, name)
    except _packed.PackedLibraryError as e:
        raise LibraryError(str(e)) from None
    path = os.path.join(where, "lib" + name + _ext())
    if not os.path.isfile(path):
        raise _load_error("no lib%s%s in %s" % (name, _ext(), where))
    # THE PACKAGED VERIFY MODELS (audit w526a): the package's own models/ (mojolearn/models, beside mojolearn/lib, in the
    # wheel that carries the package's files: mojolearn-core on Linux, mojolearn on macOS) handed to the core by name,
    # unless you named a directory yourself. The core would otherwise look beside the library it was loaded from
    # (<lib>/../models, src/core/verify_scratch.mojo `verify_models_path`), which is wrong for a GPU set unpacked into the
    # per-user cache, the temporary directory or MOJOLEARN_UNPACK_DIR (_packed.py, WHERE 1, 3 and 4). Once per process,
    # at import; set even when the directory is missing, so the core's refusal names the package's own directory.
    os.environ.setdefault("MOJOLEARN_MODELS_DIR", os.path.join(here, "models"))
    return _open(path), runtime, name


_LIB, _RUNTIME_LIBS, LIBRARY_NAME = _load()

# ---- the C entries: declared ONCE here (argtypes / restype); every call goes through these function objects.
#
# Argument conventions: `const char *` c_char_p (bytes); a data pointer (`void *`, and every pointer ARRAY: `const
# double *const *`, `const int64_t *const *`, `void *const *`) c_void_p, passed as an int address; `int64_t *` / `const
# int64_t *` POINTER(c_int64) (a byref or a c_int64 array); `double *` POINTER(c_double); `const char *const *`
# POINTER(c_char_p) (a c_char_p array).

_PI, _PD, _PS = POINTER(c_int64), POINTER(c_double), POINTER(c_char_p)

# lane thin6-core (item 5): the table is GENERATED from src/capi/mojolearn_core.h (_generated_constants.C_SIGNATURES,
# tools/ops/adapter_templates/python_template.py `c_signatures`): one kind word per argument by the convention above.
# The hand-written table and its checker tools/ops/check_python_signatures.py are deleted.
_KINDS = {"I": c_int64, "D": c_double, "S": c_char_p, "PS": _PS, "PI": _PI, "PD": _PD, "V": c_void_p}
_SIGNATURES = {name: tuple(_KINDS[k] for k in kinds) for name, kinds in _K.C_SIGNATURES.items()}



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
# (lane py-thin: the entries nothing here calls are not bound: core_abi_version (read by `_library_abi`), model_load,
# estimator_attribute_info, estimator_model_format; `_C` keeps them declared; estimator_new_framework is bound beside
# `from_framework`, lane final-adapt)
_schema_hash = _C["mojolearn_core_schema_hash"]
_core_version = _C["mojolearn_core_version"]
_member_used = _C["mojolearn_member_used"]
_model_save = _C["mojolearn_model_save"]
_model_format = _C["mojolearn_model_format"]
_estimator_result = _C["mojolearn_estimator_result"]
_estimator_clone = _C["mojolearn_estimator_clone"]
_array_contiguous = _C["mojolearn_array_contiguous"]  # thin-core audit
_array_nested = _C["mojolearn_array_nested"]  # lane w711: a nested list's shape and numbers
_text_values = _C["mojolearn_text_values"]  # lane w711: NumPy's fixed-width texts as TEXT elements
_estimator_class = _C["mojolearn_estimator_class"]
_estimator_closed_text = _C["mojolearn_estimator_closed_text"]  # core12: a class's words after close
_last_error = _C["mojolearn_core_last_error"]
_last_error_result = _C["mojolearn_core_last_error_result"]  # lane adopt-py (core-forms B8): a refusal's parts
_notice_details_c = _C["mojolearn_notice_details"]  # (what a warning is, for a program)
_core_column = _C["mojolearn_core_column"]
_member_free = _C["mojolearn_member_free"]
_member_capabilities = _C["mojolearn_member_capabilities"]
_member_digest = _C["mojolearn_member_digest"]
_member_training_digest = _C["mojolearn_member_training_digest"]
_member_call_named = _C["mojolearn_member_call_named"]
_estimator_count = _C["mojolearn_estimator_count"]
_estimator_name = _C["mojolearn_estimator_name"]
_estimator_method = _C["mojolearn_estimator_method"]
_attribute = _C["mojolearn_estimator_attribute"]
_attribute_item = _C["mojolearn_estimator_attribute_item"]
_set_attribute = _C["mojolearn_estimator_set_attribute"]  # lane thin7-core (item 2)
_attribute_item_shaped = _C["mojolearn_estimator_attribute_item_shaped"]  # lane thin7-core (item 1)
_new_with_handles = _C["mojolearn_estimator_new_with_handles"]
_set_params = _C["mojolearn_estimator_set_params"]
_get_param = _C["mojolearn_estimator_get_param"]
# lane fields-form: each of the two with its RESULT's read, ONE call
_get_params_read_c = _C["mojolearn_estimator_get_params_read"]
_present_read_c = _C["mojolearn_estimator_present_read"]
_notice = _C["mojolearn_estimator_notice"]
_function_find = _C["mojolearn_function_find"]
_function_describe = _C["mojolearn_function_describe"]
_function_output = _C["mojolearn_function_output"]
# lane adopt-py (behind-c-a E4): a function's outputs sized AND formed in one call (was mojolearn_function_outputs and,
# for a "follows" function, mojolearn_function_output_dtypes); its per-output forms (capi MOJOLEARN_CALL_FORM_DST 0,
# _NONE 4; _RESULT 1 and _SCALAR 5 take no dst either)
_function_call_form = _C["mojolearn_function_call_form"]
_FORM_DST = _W.get("CALL_FORM_DST", 0)
_FORM_NONE = _W.get("CALL_FORM_NONE", 4)
# (lane wire-gen: named apart from the Python-level `_function_call` below, which used to rebind this name and so
# call itself with the C argument list: every generated function raised TypeError)
_c_function_call = _C["mojolearn_function_call"]
_result_get = _C["mojolearn_result_get"]
_result_shape = _C["mojolearn_result_shape"]
_result_free = _C["mojolearn_result_free"]
_result_notice = _C["mojolearn_result_notice"]
_verify_run = _C["mojolearn_verify_run"]
_verify_find = _C["mojolearn_verify_find"]  # (one verify test by name: the generated verify()'s optional argument)
_verify_coverage = _C["mojolearn_verify_coverage"]
_new_with_block = _C["mojolearn_estimator_new_with_block"]
_state_save = _C["mojolearn_state_save"]
_state_load = _C["mojolearn_state_load"]
_model_load_as = _C["mojolearn_model_load_as"]
_device_word_c = _C["mojolearn_device_word"]
# (Deleted, lane core-asks item 1: `_output_form`, the binding of mojolearn_member_output_form; its last caller,
# `_columns_form`, went: the Python runtime asks every form with mojolearn_member_call_form / _named. The entry stays
# for C callers.)
_member_call_form = _C["mojolearn_member_call_form"]  # lane adopt-py (behind-c-a E2): the form of the coming call
# lane core-asks (item 1): the same, asked with the call's named values (an input given as its columns)
_member_call_form_named = _C["mojolearn_member_call_form_named"]
_attribute_form = _C["mojolearn_estimator_attribute_form"]
_attribute_shape_n = _C["mojolearn_estimator_attribute_shape_n"]
_param_names = _C["mojolearn_estimator_param_names"]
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


class DataConversionWarning(UserWarning):
    """The input was converted to the form the method takes, for example a column-vector y raveled (scikit-learn's
    warning of the same name)."""


class EfficiencyWarning(UserWarning):
    """A computation is made on data in a form that costs more than it needs to: a precomputed sparse graph not sorted
    by row values (scikit-learn's warning of the same name, raised as its own class when it is imported)."""


class ConvergenceWarning(UserWarning):
    """A solver ran all its iterations and may not have converged (scikit-learn's warning of the same name, raised as its
    own class when it is imported)."""


class SparseWarning(Warning):
    """The base class of the warnings about sparse matrices (SciPy's warning of the same name). No function here raises it: a
    filter written for SciPy finds the name."""


class SparseEfficiencyWarning(SparseWarning):
    """A sparse matrix is in a format that makes an operation slow (SciPy's warning of the same name). No function here raises
    it: a filter written for SciPy finds the name."""


class ComplexWarning(RuntimeWarning):
    """Complex values were cast to real and their imaginary part discarded (NumPy's warning of the same name, raised
    as NumPy's own class when NumPy has it)."""


class NumericProfileSpeedWarning(UserWarning):
    """The selected numeric profile was measured to take longer than fp32_v1 on this vendor. The bits are the
    profile's either way."""


class OptimizeWarning(UserWarning):
    """A notice of `optimize.minimize`: an unknown solver option, or an initial guess outside the bounds (SciPy's
    warning of the same name)."""


class MatrixRankWarning(UserWarning):
    """The matrix is exactly singular, and the solution is NaN: `sparse.linalg.spsolve` (SciPy's warning of the same name, raised
    as SciPy's own class when scipy.sparse.linalg is imported, as with the five below)."""


class IntegrationWarning(UserWarning):
    """An integral's error is not what was asked: `integrate.quad`, `dblquad`, `tplquad` and `nquad` (SciPy's warning of the same
    name)."""


class ODEintWarning(UserWarning):
    """`integrate.odeint` stopped before the last time (SciPy's warning of the same name)."""


class BadCoefficients(UserWarning):
    """The leading coefficients of a filter are nearly 0, so its other forms may be meaningless: `signal` (SciPy's warning of the
    same name)."""


class MatWriteWarning(UserWarning):
    """`io.savemat` left a variable out of the file (SciPy's warning of the same name)."""


class WavFileWarning(UserWarning):
    """A part of a WAV file is not understood, or the file ends early: `io.wavfile.read` (SciPy's warning of the same name)."""


class LinAlgWarning(RuntimeWarning):
    """A matrix is ill-conditioned or exactly singular, and the answer may not be accurate: `linalg.solve`, `linalg.inv`,
    `linalg.lu_factor` (SciPy's warning of the same name, raised as SciPy's own class when scipy.linalg is imported)."""


class ClusterWarning(UserWarning):
    """The observations given to `cluster.hierarchy.linkage` look like a distance matrix that was not condensed (SciPy's
    warning of the same name, raised as SciPy's own class when scipy.cluster.hierarchy is imported)."""


class DegenerateDataWarning(RuntimeWarning):
    """The data are degenerate and a result may not be reliable: `stats.bootstrap`'s interval that cannot be calculated, and
    the base of the two below (SciPy's warning of the same name, raised as SciPy's own class when scipy.stats is
    imported)."""


class ConstantInputWarning(DegenerateDataWarning):
    """An input array is constant, so the statistic is not defined: `stats.pearsonr` (SciPy's warning of the same
    name, raised as SciPy's own class when scipy.stats is imported)."""


class NearConstantInputWarning(DegenerateDataWarning):
    """An input array is nearly constant, so the statistic may be inaccurate: `stats.pearsonr` (SciPy's warning of the
    same name, raised as SciPy's own class when scipy.stats is imported)."""


class FitError(RuntimeError):
    """A distribution's `fit` ended without parameters it allows (SciPy's error of the same name; when scipy.stats is
    imported, the error raised is also an instance of SciPy's class)."""


class UNURANError(RuntimeError):
    """A sampler of `stats.sampling` cannot be made of the density given, for example one that is not T-concave (SciPy's
    error of the same name; when scipy.stats.sampling is imported, the error raised is also an instance of SciPy's class)."""


class OdrError(Exception):
    """`odr.ODR.restart` was called before `run` (SciPy's error of the same name; when scipy.odr is imported, the error
    raised is also an instance of SciPy's class)."""


class FortranFormattingError(TypeError, OSError, ValueError):
    """The file ends inside a record: `io.FortranFile` (SciPy's error of the same name; when scipy.io is imported, the error
    raised is also an instance of SciPy's class, as with the four below)."""


class MatReadError(ValueError):
    """A file that cannot be read as a MATLAB file: `io.loadmat`, `io.whosmat` (SciPy's error of the same name)."""


class MatWriteError(ValueError):
    """An array that a MATLAB file cannot hold: `io.savemat` (SciPy's error of the same name)."""


class ArffError(OSError, ValueError):
    """The base of the errors of `io.arff` (SciPy's error of the same name)."""


class ParseArffError(ArffError):
    """A line of an ARFF file that cannot be read: `io.arff.loadarff` (SciPy's error of the same name)."""


class ArpackError(RuntimeError):
    """The base of the errors of `sparse.linalg`'s eigenvalue iterations (SciPy's error of the same name; when the module that has it
    is imported, the error raised is also an instance of SciPy's class, as with the four below)."""


class ArpackNoConvergence(ArpackError):
    """The iteration of `sparse.linalg.eigsh`, `eigs` or `svds` ended before the wanted pairs were found. Its `eigenvalues` and
    `eigenvectors` are empty: the pairs are judged together, so none is known to have converged (SciPy's error of the same name)."""

    def __init__(self, message, eigenvalues=(), eigenvectors=()):
        RuntimeError.__init__(self, message)
        self.eigenvalues, self.eigenvectors = eigenvalues, eigenvectors


class ClusterError(RuntimeError):
    """A cluster without an observation: `cluster.vq.kmeans2` with missing='raise' (SciPy's error of the same name)."""


class NegativeCycleError(ValueError):
    """A graph with a cycle of negative weight has no shortest paths: `sparse.csgraph` (SciPy's error of the same name)."""


class NoConvergence(RuntimeError):
    """`optimize.broyden1` and the solvers like it ended before the tolerance was reached (SciPy's error of the same name)."""


class QhullError(RuntimeError):
    """Points that span no hull, or an interior point that is not inside: `spatial` (SciPy's error of the same name)."""


class MojolearnError(RuntimeError):
    """A refusal of the Mojolearn core whose class word is not a Python exception class. `kind` is the word, `text`
    the core's full text."""

    def __init__(self, text, kind="Error"):
        super().__init__(text)
        self.kind = kind
        self.text = text


class UnsupportedModel(ValueError):
    """A model configuration field the blocks cannot honour, refused by name (the core's `UnsupportedModel` refusals:
    models.plan_for, CausalLM.load, import_model). The old package's `mojolearn.models.UnsupportedModel`.

    `problems`: for an import the core refused construct by construct (its text "N nodes of <file> cannot be
    imported:" then one line per construct, autograd/import_refusal.mojo), every one in graph order as
    `(node_or_value_name, op_or_None, reason)`, as the old importers.UnsupportedModel had them; else empty.
    `source`: the path of the refused file when the core names it (its refusal's "@source" field), else None."""

    def __init__(self, message, problems=None, source=None):
        super().__init__(message)
        self.source = source
        # a tuple of tuples, as the old importers.UnsupportedModel held them (its door built `tuple(output)`,
        # e8b04101e1^ bindings/autograd_import_metadata_pyapi_door.mojo `_unsupported`); lane parity-tests restored it
        # from the ported import test, which compares it with a tuple
        # (lane py-thin: the core answers each construct as a "@problem" field line, autograd/import_refusal.mojo
        # `import_problem_fields`, collected by `_exception`; `_import_problems`, the message-line parser, deleted)
        self.problems = tuple(problems if problems is not None else ())


class GradcheckError(RuntimeError):
    """Raised by `ops.gradcheck` when a backward rule disagrees (the core's `GradcheckError` refusal). `mismatches`:
    one dict per input that disagrees when the core gives them, else an empty list."""

    def __init__(self, message, mismatches=None):
        super().__init__(message)
        self.mismatches = list(mismatches) if mismatches is not None else []

    @property
    def report(self):
        """The core's report of the check (its refusal field "report", the JSON gradcheck answers as `report`)."""
        return self.__dict__.get("_report")

    @report.setter
    def report(self, value):
        # (w10-python: the refusal's "report" field, set by `_exception` as the field's text, is the JSON report; its
        # "mismatches" are this exception's, one dict per disagreeing input. Refusal path only, layout only)
        if type(value) is str:
            try:
                value = _json.loads(value)
            except ValueError:
                pass
        self.__dict__["_report"] = value
        if isinstance(value, dict):
            self.mismatches = list(value.get("mismatches") or ())


class CrossVendorMismatch(RuntimeError):
    """Two workers disagree, or the group is not a valid split of one step (the core's `CrossVendorMismatch`
    refusal; parity-par W-PAR4)."""


if _np is not None:
    # lane w641a (T14 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): the core's class word "LinAlgError" (linalg's
    # refusals in SciPy's words) is numpy.linalg.LinAlgError, the class scipy.linalg.LinAlgError also is
    # (scipy/linalg/_misc.py:2), so `except np.linalg.LinAlgError:` written for SciPy catches it
    LinAlgError = _np.linalg.LinAlgError
else:  # pragma: no cover - exercised by the no-numpy tests through monkeypatching
    class LinAlgError(ValueError):
        """A linear-algebra refusal (a singular or not positive-definite matrix, a shape linalg refuses): NumPy's and
        SciPy's LinAlgError, a ValueError there too, when NumPy is not installed."""


#: lane parity: the core refusal words that name a class of this package (not a Python builtin), and the public
#: modules each class is laid out in besides the package itself (python_capi/mojolearn_capi/__init__.py); the parity
#: tool reads this table (tools/ops/python_adapter_parity.py `runtime_exception_modules`)
# (lane deleted-api-audit: models.config held UnsupportedModel too, bindings/mojolearn/models/config.py __all__ at
# e8b04101e1^; the module exists by then, laid out from the manifest's HFConfig / ModelPlan "modules")
EXCEPTION_MODULES = {"UnsupportedModel": ("models", "importers", "models.config"), "GradcheckError": ("ops",),
                     "CrossVendorMismatch": ("cross_vendor",), "LinAlgError": ("linalg",), "FitError": ("stats",),
                     "UNURANError": ("stats.sampling",), "OdrError": ("odr",),
                     "FortranFormattingError": ("io",), "MatReadError": ("io",), "MatWriteError": ("io",),
                     "ArffError": ("io.arff",), "ParseArffError": ("io.arff",),
                     "ArpackError": ("sparse.linalg",), "ArpackNoConvergence": ("sparse.linalg",),
                     "ClusterError": ("cluster.vq",), "NegativeCycleError": ("sparse.csgraph",),
                     "NoConvergence": ("optimize",), "QhullError": ("spatial",)}
_EXCEPTION_CLASSES = {"UnsupportedModel": UnsupportedModel, "GradcheckError": GradcheckError,
                      "CrossVendorMismatch": CrossVendorMismatch, "LinAlgError": LinAlgError, "FitError": FitError,
                      "UNURANError": UNURANError, "OdrError": OdrError, "FortranFormattingError": FortranFormattingError,
                      "MatReadError": MatReadError, "MatWriteError": MatWriteError, "ArffError": ArffError,
                      "ParseArffError": ParseArffError, "ArpackError": ArpackError,
                      "ArpackNoConvergence": ArpackNoConvergence, "ClusterError": ClusterError,
                      "NegativeCycleError": NegativeCycleError, "NoConvergence": NoConvergence, "QhullError": QhullError}
#: the classes that SciPy has under the same name, and where: an error raised is SciPy's too once that module is imported
_SCIPY_HOMES = {"FitError": "scipy.stats", "UNURANError": "scipy.stats.sampling", "OdrError": "scipy.odr",
                "FortranFormattingError": "scipy.io", "MatReadError": "scipy.io.matlab", "MatWriteError": "scipy.io.matlab",
                "ParseArffError": "scipy.io.arff", "ArpackNoConvergence": "scipy.sparse.linalg",
                "ClusterError": "scipy.cluster.vq", "NegativeCycleError": "scipy.sparse.csgraph",
                "NoConvergence": "scipy.optimize", "QhullError": "scipy.spatial"}


class _CoreKeyError(KeyError):
    """KeyError with the core's text as it is (Python's KeyError prints the repr of its argument)."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


_CoreKeyError.__name__ = "KeyError"
_CoreKeyError.__qualname__ = "KeyError"

_BRIDGES = {}


def _bridged(own, home):
    """The class `own`, or (when the package `home` that has a class of its name is already imported) its subclass that is
    also that package's: never imports it (scikit-learn's NotFittedError; lane w805: scipy.stats' FitError)."""
    base = getattr(sys.modules.get(home), own.__name__, None)
    if base is None or issubclass(own, base):
        return own
    bridge = _BRIDGES.get(base)
    if bridge is None:
        bridge = type(own.__name__, (own, base), {"__module__": __name__})
        _BRIDGES[base] = bridge
    return bridge


_WORD = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*): ")


class _Refusal:
    """ONE REFUSAL in its parts (lane adopt-py, core-forms B8: the core's, read once by
    mojolearn_core_last_error_result, `_text_of_error`): `kind` its class word ("Error" when it names none), `message`
    the words after "<kind>: " up to its first field line, `body` the core's message whole (the class word kept), `text`
    the whole text, `fields` its "@<name>" lines ({name: value}: UnsupportedModel's source), `problems` its
    "@problem" lines as (name, op or None, why), `details` what it is for a program (`_DETAILS`, the core's answer; None
    for words of this adapter's own). Nothing here parses a core text."""
    __slots__ = ("kind", "message", "body", "text", "fields", "problems", "details")

    def __init__(self, kind, message, body, text, fields=None, problems=(), details=None):
        self.kind, self.message, self.body, self.text = kind, message, body, text
        self.fields = dict(fields or {})
        self.problems = tuple(problems)
        self.details = details


#: lane w1212: the fields of a refusal that say what it is (src/core/error_identifiers.mojo), in the order `details` has
_DETAILS = ("error", "operation", "argument", "reason", "supported", "see", "given", "nearest", "instead")


def _own_details(kinds, message):
    """`details` of a refusal the core did not word: the identifier of the first class name of `kinds` that has one (the
    core's own table, generated: _K.ERROR_KINDS) and the words."""
    found = next((_K.ERROR_KINDS[k] for k in kinds if k in _K.ERROR_KINDS), "INTERNAL")
    return dict(dict.fromkeys(_DETAILS), error=found, reason=message)


def _coded(cls, message):
    """An exception of the built-in class `cls` that this adapter words itself (an argument no core call is made with),
    with the `code` and `details` of its class, as a refusal of the core carries them."""
    e = cls(message)
    e.details = _own_details((cls.__name__,), message)
    e.code = e.details["error"]
    return e


def _type_error(message):
    return _coded(TypeError, message)


def _value_error(message):
    return _coded(ValueError, message)


class _NoAttribute(AttributeError):
    """A lookup of what an object does not have: Python's AttributeError, by name too, with the `code` and `details` every
    refusal carries. Both are the class's own, `details` worked out when read: hasattr() raises one and throws it away."""
    code = _K.ERROR_KINDS["AttributeError"]
    details = property(lambda self: _own_details(("AttributeError",), str(self)))

    def __reduce__(self):
        return AttributeError, self.args


_NoAttribute.__name__ = _NoAttribute.__qualname__ = "AttributeError"
_NoAttribute.__module__ = "builtins"


def _python_words(text):
    """A refusal this ADAPTER words itself ("<Class>: <message>": the package not loaded, a manifest's refusal words an
    adapter raises): its class word and message. No core text comes here (a core refusal is `_text_of_error`'s
    RESULT); no field lines are read."""
    found = _WORD.match(text)
    return _Refusal(found.group(1) if found else "Error", text[found.end():] if found else text, text, text)


def _exception(refusal):
    """The Python exception of one refusal (`_Refusal`; a text is this adapter's own words, `_python_words`): the
    class its word names (`ValueError: ...` raises ValueError), its message the core's words after the class word,
    unchanged, so that `f"{type(e).__name__}: {e}"` is the core's text. The full text is also `e.mojolearn_text`. The
    refusal's FIELDS (core/refusal_fields.mojo: UnsupportedModel's `source`) are set on the exception by their names
    and its problems as `e.problems`. Lane adopt-py (core-forms B8): the parts are the core's
    (mojolearn_core_last_error_result); the field-line and class-word parse of the core's text is deleted. Lane w1212:
    `e.code` is the refusal's stable identifier ("INVALID_ARGUMENT", "NOT_FITTED", ...) and `e.details` the dict {error,
    operation, argument, reason, supported, see, given, nearest, instead}, None for what the refusal does not state."""
    if type(refusal) is str:
        refusal = _python_words(refusal)
    word = refusal.kind
    message = refusal.message
    if word == "NotFittedError":
        cls = _bridged(NotFittedError, "sklearn.exceptions")
    elif word in _SCIPY_HOMES:
        cls = _bridged(_EXCEPTION_CLASSES[word], _SCIPY_HOMES[word])
    elif word == "KeyError":
        cls = _CoreKeyError
    elif word in _EXCEPTION_CLASSES:
        cls = _EXCEPTION_CLASSES[word]  # lane parity: UnsupportedModel (the core's own word), GradcheckError
    else:
        cls = getattr(builtins, word, None) if word else None
        if not (isinstance(cls, type) and issubclass(cls, Exception)):
            cls = None
    try:
        e = cls(message) if cls is not None else MojolearnError(refusal.body, word or "Error")
    except TypeError:  # a class whose constructor takes other arguments (UnicodeDecodeError, ...)
        e = MojolearnError(refusal.body, word)
    e.details = refusal.details if refusal.details is not None else _own_details((word,), message)
    e.code = e.details["error"]
    for name, value in refusal.fields.items():  # driver-loop: over the refusal's fields (a few)
        setattr(e, name, value)
    if refusal.problems:
        e.problems = refusal.problems
    e.mojolearn_text = refusal.text
    return e


def core_text(e):
    """The core's full text of an exception this package raised (its class word and message)."""
    return getattr(e, "mojolearn_text", None) or "%s: %s" % (type(e).__name__, e)


def error_details(e):
    """What an exception is, for a program: its `details` (the dict `_exception` states: `_DETAILS`) when
    Mojolearn's core refused the call, else the same dict with the identifier of its class and its words (the command
    line's `--json`)."""
    found = getattr(e, "details", None)
    if type(found) is dict and "error" in found:
        return dict(found)
    return _own_details([c.__name__ for c in type(e).__mro__], str(e))


def _text_of_error(what, rc):
    """The calling thread's refusal (the C library keeps it per thread: read right after the failing call, on the same
    thread) as a `_Refusal`: lane adopt-py (core-forms B8), ONE mojolearn_core_last_error_result, its RESULT read by
    the one nested reader and freed ("kind", "message", "text", one field per "@<name>" line, "problems" a list of
    (name, op, why) tuples). Was: the text read (mojolearn_core_last_error twice) and parsed in `_exception`. Refusal
    path only."""
    result = c_int64(0)
    if _last_error_result(byref(result)) or not result.value:
        words = "mojolearn core: %s failed (code %d) with no error text" % (what, rc)
        return _Refusal("RuntimeError", words, "RuntimeError: " + words, "RuntimeError: " + words)
    try:
        # (the reader is defined further down this module: a refusal while the module itself loads, the column read,
        # comes before it and is answered by its whole text, unparsed, as an Error)
        reader = globals().get("_result_value")
        if reader is None:
            n = _last_error(None, 0)
            buf = ctypes.create_string_buffer(max(n, 0) + 1)
            _last_error(ctypes.addressof(buf), max(n, 0) + 1)
            whole = buf.raw[:max(n, 0)].decode("utf-8", "replace")
            return _Refusal("RuntimeError", whole, whole, whole)
        parts = reader(result.value)
    finally:
        _result_free(result.value)
    parts = dict(parts) if isinstance(parts, dict) else {}
    kind = parts.pop("kind", None) or "Error"
    body = parts.pop("message", "") or ""
    text = parts.pop("text", body)
    problems = parts.pop("problems", None) or ()
    details = {name: parts.pop(name, None) or None for name in _DETAILS} if "error" in parts else None
    head = kind + ": "
    message = body[len(head):] if body.startswith(head) else body
    return _Refusal(kind, message, body, text, parts, (tuple(p) for p in problems), details)


def _raise(what, rc):
    raise _exception(_text_of_error(what, rc))


def _notice_details(message, operation):
    """What a warning is, for a program: the core's answer (mojolearn_notice_details), the dict an exception's `details`
    is; its "error" None for a warning about none of the identifiers' conditions. Once per warning raised."""
    result = c_int64(0)
    if _notice_details_c(message.encode("utf-8", "replace"), operation.encode("utf-8"), byref(result)):
        return dict(dict.fromkeys(_DETAILS), operation=operation, reason=message)
    try:
        parts = _result_value(result.value)
    finally:
        _result_free(result.value)
    return {name: parts.get(name) or None for name in _DETAILS}


def _warn(found, stacklevel, operation):
    """Each (message, Python warning class) the core left, raised as Python's warning at the user's line (`stacklevel`
    counted from the caller of this function), with the `code` ("NOT_CONVERGED", None) and the `details` an exception
    has; `operation` the class or function that was called. (lane py-thin: one loop for the nine copies of it.)"""
    for message, category in found or ():  # driver-loop: over the call's notices (a few)
        warning = category(message)
        warning.details = _notice_details(message, operation)
        warning.code = warning.details["error"]
        warnings.warn(warning, stacklevel=stacklevel + 1)


# ---- the column (ABI 7)


def _read_column():
    d, v, m = c_int64(), c_int64(), c_int64()
    rc = _core_column(byref(d), byref(v), byref(m))
    if rc:
        _raise("core_column", rc)
    vendor = _VENDOR_WORDS.get(v.value, "unknown")
    return {"device": "gpu" if d.value == DEVICE_GPU else "cpu", "vendor": vendor,
            "numeric_mode": "fast" if m.value == MODE_FAST else "identical", "library": LIBRARY_NAME}


_COLUMN = _read_column()


def column():
    """The column every estimator of this process runs on: the loaded core library's `device` ('cpu' or 'gpu'),
    `vendor` ('cpu', 'metal', 'cuda' or 'hip'), `numeric_mode` ('identical' or 'fast') and the library's name. The
    library is chosen at import: MOJOLEARN_LIB_NAME when set, else the installed `identical` GPU library whose device
    is present, else the CPU column."""
    return dict(_COLUMN)


def core_version():
    """The version of the package the loaded core library was generated with (mojolearn_core_version)."""
    return _text_answer(_core_version, "core_version")


def _text_answer(fn, what, lead=(), tail=(), decode=True):
    """THE ANSWER of an entry of the length-first protocol (capi/mojolearn_core.h: a NULL buffer answers the length,
    then the bytes are copied): fn(*lead, buffer, capacity, &length, *tail) twice, a refusal raised in the core's
    words; the UTF-8 text, or the bytes as they are (`decode` False: a state blob, a model file). Once per read.
    (lane py-thin: one reader for the nine copies of this protocol.)"""
    length = c_int64(0)
    rc = fn(*lead, None, 0, byref(length), *tail)
    if rc:
        _raise(what, rc)
    buf = ctypes.create_string_buffer(length.value + 1)
    rc = fn(*lead, ctypes.addressof(buf), length.value + 1, byref(length), *tail)
    if rc:
        _raise(what, rc)
    return buf.raw[:length.value].decode("utf-8") if decode else buf.raw[:length.value]


# ---- THREADS (capi/mojolearn_core.h "THREADS"). ctypes releases the GIL around every C call. The core takes the
# process-wide lock itself (core/process_lock.mojo; decided item 5): this adapter takes none. ONE STATE IS USED FROM ONE
# THREAD AT A TIME: the caller's to prevent, so each estimator keeps its own RLock, taken once per public call.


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


#: lane w675a (capi/mojolearn_core.h: "a given array of zero elements uses any non-NULL address"; NULL is an absent
#: one): an empty array's data pointer may be 0 (a buffer of no bytes, numpy's size-0 views in some versions), so a
#: given array whose address is 0 points at these eight zero bytes, which the core never reads. The ONE rule of the packers
#: (`_In`, `_describe`); one compare per array per call.
_EMPTY_GIVEN = ctypes.c_uint64(0)  # (eight aligned bytes, as Go's emptyGiven)
_EMPTY_GIVEN_ADDRESS = ctypes.addressof(_EMPTY_GIVEN)


class _In:
    """One array argument as the core takes it: address, rows, cols, the dtype word (with the layout bit), the
    objects kept alive through the call, and whether this runtime copied it."""

    __slots__ = ("addr", "rows", "cols", "dtype", "keep", "copied", "ndim", "input_shape")

    def __init__(self, addr, rows, cols, dtype, keep, copied, ndim, input_shape=None):
        # (lane w675a: a GIVEN array's address 0 is the module's `_EMPTY_GIVEN`; None stays the absent one)
        self.addr = _EMPTY_GIVEN_ADDRESS if addr == 0 else addr
        self.rows, self.cols, self.dtype = rows, cols, dtype
        self.keep, self.copied, self.ndim, self.input_shape = keep, copied, ndim, input_shape
        # (lane py-thin, core10 M3: the "steps" slot deleted: a rank-3 X's steps are its descriptor's second extent,
        # read by the core, capi `_strided_in` / mojolearn_member_output_form_x)


_NO_IN = _In(None, 0, 0, DTYPE_F32, None, False, 0)


def _dense_in(obj, accept, ndims, arg):
    """An array by its DENSE POINTER (an accepted dtype, native order, C or Fortran order, a rank of `ndims`), or None.
    Only for the one reader that takes no strided descriptor: a dst the core writes in place (`_dst_in`). (lane
    last-py, core11 R2 / R3: a method's array block, its label sets and a "given" X are strided descriptors now;
    core12: a sparse matrix's parts too, `_sparse_in`.)"""
    ai = getattr(obj, "__array_interface__", None)
    if ai is not None:
        return _interface_in(obj, ai, accept, ndims, arg)
    return _buffer_in(obj, accept, ndims, arg)


def _interface_in(obj, ai, accept, ndims, arg):
    """An object with __array_interface__ by its dense pointer, or None."""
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
    found = _dense_in(buf, _CORE_REALS, (1, 2), arg)
    if found is None or not _writable(buf):
        raise _value_error("%s must be a writable contiguous array (float32, float64, int32 or int64) the core writes in "
                         "place; this one would need a copy" % arg)
    return found


def _writable(obj):
    """Whether Python lets the memory of `obj` (an __array_interface__ or buffer-protocol object) be written: a layout
    fact the core cannot see (it sees an address). Read by `_dst_in` and by `_call` (audit doors-data F: an X handed by
    pointer is marked MOJOLEARN_ARRAY_INOUT when writable; the core decides whether to write it). A described buffer's
    holder (memoryview, hold) is read through its memoryview."""
    if type(obj) is tuple:
        obj = obj[0]
    if type(obj) is _DLPackHeld:
        return obj.writable  # audit interchange: a DLPack input (`_dlpack_in`); one type compare otherwise
    ai = getattr(obj, "__array_interface__", None)
    if ai is not None:
        return not (isinstance(ai.get("data"), tuple) and ai["data"][1])
    try:
        return not memoryview(obj).readonly
    except TypeError:
        return False


def _inplace_writable(obj, path, key):
    """lane w682b: an array the core WRITES (a function's "inplace" array: nn.init's tensor, clip_grad_norm_'s grads, an
    out=) must be memory Python lets be written: a read-only NumPy array (flags.writeable False, a broadcast view) is
    refused here in words, as NumPy refuses a write to it ("assignment destination is read-only"), never lent to be
    written; a list or a number is no array the call can write into; a read-only buffer likewise; a framework's tensor
    its library never lets be written is refused (`_framework_writable`, lane w701); a `dlpack_lend` tensor goes to the
    core, which refuses one lent from a read-only array (lane w701a). Once per in-place array per call; the core then writes any layout (lane w682c: a strided, Fortran-order
    or byte-swapped array through its copy, written back after the call) and refuses a broadcast or overlapping view in
    its words (core/admission_array.mojo `admission_writable_refusal`). Answers None, or (lane w701a) for a PyTorch /
    CuPy / MAX tensor on a device the packed array itself, `_function_array`'s triple: the tensor in the direct DLPack
    form after its library finished its queued work on it, so the core writes it where it lies (a "device_write" array of
    the schema) or refuses it in its words (the CPU library), never a host copy."""
    if type(obj) is tuple or _is_seq(obj) or _is_int(obj) or _is_real(obj) or _is_bool(obj):
        raise _type_error("mojolearn.%s: %s is written in place: give an array, not a %s" % (
            path, key, type(obj).__name__))
    ai = getattr(obj, "__array_interface__", None)
    if ai is None:
        root = _framework_writable(obj, "mojolearn.%s: %s" % (path, key), True)
        if root is not None:
            _DEVICE_WRITES[root](obj)
            return _dlpack_in(obj, key, root, True, False), 0, ()  # (rank and shape unread: the tensor states them)
        read_only = _has_buffer(obj) and not _writable(obj)
    else:
        read_only = isinstance(ai.get("data"), tuple) and ai["data"][1]
    if read_only:
        raise _value_error("mojolearn.%s: %s is written in place, and this array is read-only (assignment destination "
                         "is read-only)" % (path, key))
    return None


#: lane w701: the libraries whose tensors may be written through their DLPack export (`_dlpack_in`'s holder: PyTorch, MAX,
#: CuPy); a JAX or TensorFlow array is immutable
_FRAMEWORK_WRITES = frozenset(("torch", "max", "cupy"))


def _torch_finish(tensor):
    """PyTorch's queued work on `tensor` finished (its device's current stream), before the core writes the tensor: a
    function call takes no `stream` keyword, so the caller's stream is synchronized (capi "THE CALLER'S STREAM", 0)."""
    if tensor.device.type == "cuda":
        sys.modules["torch"].cuda.current_stream(tensor.device).synchronize()


def _cupy_finish(array):
    """CuPy's queued work on `array`'s device finished (its current stream there), as `_torch_finish`."""
    with array.device:
        sys.modules["cupy"].cuda.get_current_stream().synchronize()


#: lane w701a: {library: the one call that finishes its queued work on a tensor of it}, for the libraries whose DEVICE
#: tensor a function may write in place; MAX's is registered by mojolearn.adapters.max
_DEVICE_WRITES = {"torch": _torch_finish, "cupy": _cupy_finish}


def _framework_writable(obj, what, device=False):
    """Lane w701 (the join of the in-place arrays with the direct DLPack form): a framework's own tensor given where the
    core WRITES must be memory that library lets be written: a JAX or TensorFlow array is immutable, and would be written
    as the host copy its library makes (`_HOST_FORMS`), the array left as it was without a word. Refused here in words;
    any other object passes (None). `device` (lane w701a, a function's in-place array; lane w701b, an optimizer's
    parameters): a device tensor of a library in `_DEVICE_WRITES` answers its library's name, the tensor then going to
    the core as itself; without it (parameter groups given as one value) a device tensor is refused too. Once per
    written array: one type lookup, and the class's own `__dlpack_device__` (library code) for a framework's tensor
    only."""
    root = _device_framework(type(obj))
    if root is None:
        return None
    probe = _type_lookup(type(obj), "__dlpack_device__")
    if root in _FRAMEWORK_WRITES and probe is not None:
        if int(probe(obj)[0]) in _DL_HOST:
            return None
        if device and root in _DEVICE_WRITES:
            return root
    raise _type_error("%s is written in place, and this array of %s cannot be: it is on a device or its library never "
                    "lets it be written (a host copy would be written instead); give a writable host array and copy "
                    "it back" % (what, root))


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
# (core12 last-py N3: `_DTYPE_NAMES` and `_accept_of` deleted: every function array is described; the core admits
# the dtypes each array takes)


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
                  ("M", 8): _W["DTYPE_DATETIME"],
                  # lane w8-core: timedelta64 of any unit (MOJOLEARN_DTYPE_TIMEDELTA): its ticks and unit as given
                  ("m", 8): _W.get("DTYPE_TIMEDELTA", 23),
                  # core12 (last-py N3): bfloat16, ml_dtypes' 2-byte void typestr (`_strided_in` admits the void kind
                  # only for a dtype named bfloat16) and this package's own Array of bfloat16 words
                  ("V", 2): DTYPE_BF16}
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
    found = _DATETIME_RE.match(rest) if kind in "Mm" else None
    if found is not None:
        rest = found.group(1)
        count = int(found.group(2) or 1)
        unit = _DATETIME_UNITS.get(found.group(3), -1)
    code = _STRIDED_CODES.get((kind, int(rest) if rest.isdigit() else 0))
    if code is None or (kind in "Mm" and unit < 0):
        raise _type_error("%s holds elements of type %s, which the core does not read (numbers, bools or datetimes)"
                        % (arg, typestr))
    rank = len(shape)
    if rank > 8:
        raise _value_error("%s has %d dimensions; an array has at most 8" % (arg, rank))
    item = int(rest)
    if strides is None:
        strides, step = [], item
        for e in reversed(shape):
            strides.insert(0, step)
            step *= max(int(e), 1)
    # (lane w675a: a described array's data address 0, an empty buffer's, is the module's one byte: `_EMPTY_GIVEN`)
    d = _Strided(addr or _EMPTY_GIVEN_ADDRESS, code, rank, unit,
                 _W["STRIDED_SWAP"] if order in "<>" and order != _NATIVE_ORDER else 0,
                 count, (c_int64 * 8)(*[int(e) for e in shape]), (c_int64 * 8)(*[int(s) for s in strides]))
    rows = int(shape[0]) if rank else 1
    cols = int(shape[1]) if rank >= 2 else 1
    return _In(ctypes.addressof(d), rows, cols, LAYOUT_STRIDED, (d, holder), False, rank, shape)


def _descriptor(found):
    """The mojolearn_strided of a described argument: the first of the objects it keeps (`_describe`'s (d, holder),
    nested once per layout step). Read once per call where a word of it is needed (its rank, extents, dtype)."""
    held = found.keep
    while isinstance(held, tuple):
        held = held[0]
    return held


# (Deleted, lane interchange: `_device_of`, the device probe of a refusal (`__cuda_array_interface__`,
# `__dlpack_device__`). An admitted library's array goes through its DLPack export, described by the core, which
# refuses a device array in words where host arrays are read: `_dlpack_in`.)


def _strided_in(obj, arg, direct=False):
    """Any array as the core's strided descriptor (no copy): an object with __array_interface__ or the buffer
    protocol; a Python sequence laid out once by numpy.asarray (a list has no memory of its own: that is its layout,
    not a conversion; a list of datetime / date objects as datetime64 of numpy's own unit). Lane w691 (ABI 17):
    `direct`, the argument goes where the core takes a DLPack tensor as itself (X, y, sample_weight, an array block, a
    function's array: `_array_in`): an admitted array library's host tensor then goes in the direct form
    (`_dlpack_in`); elsewhere (a named value, an assigned attribute, a part of another array) it is laid out once by
    numpy as before, its library's own conversion."""
    ai = getattr(obj, "__array_interface__", None)
    if ai is not None:
        data = ai.get("data")
        if not isinstance(data, tuple) or ai.get("mask") is not None:
            raise _type_error("%s publishes no data pointer (a masked or object-backed array)" % arg)
        typestr = ai["typestr"]
        if typestr[1] == "V":
            # core12 (last-py N3): a void element is read only as bfloat16 (ml_dtypes' dtype); any other record type
            # is refused in `_describe`'s words. One compare per array argument.
            if getattr(getattr(obj, "dtype", None), "name", None) != "bfloat16":
                raise _type_error("%s holds elements of type %s, which the core does not read (numbers, bools or "
                                "datetimes)" % (arg, typestr))
        elif type(obj) is Array and obj._bf16:
            # this package's own Array of bfloat16 words; an Array made as uint16 ("<u2" too: a uint16 answer, or
            # Array.from_buffer of an "H" buffer) is described as uint16 (lane final-adapt: was every "<u2" Array BF16)
            typestr = "|V2"
        return _describe(obj, data[0] + ai.get("offset", 0), typestr, tuple(ai["shape"]), ai.get("strides"), arg)
    if _has_buffer(obj):
        mv = memoryview(obj)
        fmt = mv.format.lstrip("@=<>!")
        key = _BUFFER_KINDS.get(fmt)
        if fmt in ("l", "L"):
            key = ("i" if fmt == "l" else "u", mv.itemsize)
        if key is None or key[1] != mv.itemsize:
            raise _type_error("%s holds elements of format %r, which the core does not read" % (arg, mv.format))
        hold = _BufferHold(mv)
        order = ">" if mv.format[:1] in (">", "!") else ("<" if mv.format[:1] == "<" else _NATIVE_ORDER)
        return _describe((mv, hold), hold.address, order + key[0] + str(key[1]), tuple(mv.shape),
                         tuple(mv.strides) if mv.ndim else (), arg)
    root = _device_framework(type(obj))
    if root is not None and (root == "tensorflow" or type(obj) in _DLPACK_SOURCES
                             or _type_lookup(type(obj), "__dlpack__") is not None):
        # lane interchange: a PyTorch / CuPy / JAX / TensorFlow / registered MAX array (exact type identity) through
        # its own DLPack export, described by the core (`_dlpack_in`): a host tensor by pointer; a device one served
        # through the ONE host copy its own library makes (`_HOST_FORMS`: JAX, TensorFlow, MAX, and since lane
        # adopt-py PyTorch CUDA / ROCm and CuPy, which were refused in words). Was: PyTorch's
        # `.detach().numpy()` view, JAX / TensorFlow laid out by numpy.asarray, a PyTorch / CuPy device array refused
        # here (`_device_of`, deleted). (audit interchange: only a class with a DLPack export takes it; another class
        # of these libraries, e.g. torch.Size, is laid out by numpy.asarray below as before.) Reached only by an
        # object with no __array_interface__ and no buffer: a numpy array never pays it. Lane w691: in the direct form
        # (the tensor itself, the core describes it) where the core takes one (`direct`), else laid out below
        return _dlpack_in(obj, arg, root, direct)
    if type(obj) is DLPackTensor:
        # lane w691a: a DLPack tensor this package owns (`dlpack_lend`, the lend every language has), given as itself
        # where the core takes one. One type compare, only for an object with no __array_interface__ and no buffer
        return obj._given(arg, direct)
    if _np is None:
        raise _type_error("%s must be an array: an object with __array_interface__ or the buffer protocol (a numpy "
                        "array, array.array, memoryview); install numpy to pass a list or another sequence" % arg)
    return _laid_in(obj, _laid_out(obj, arg), arg)


def _laid_in(obj, arr, arg):
    """`obj`'s descriptor from `arr`, its one numpy layout (`_laid_out`): a list of datetime / date objects as
    datetime64 of numpy's own unit; `obj` and `arr` kept with the call. (audit cxb: split out of `_strided_in` so that
    `_y_in` reads the kind of a list y's one layout without laying it out twice.)"""
    if arr.dtype.kind == "O" and arr.size and isinstance(arr.flat[0], _datetime.date):
        arr = _np.asarray(obj, dtype="datetime64")  # Python's datetime / date objects laid out as numpy's datetime64
    found = _strided_in(arr, arg)
    found.keep = (found.keep, arr, obj)
    found.copied = arr is not obj
    return found


#: lane thin6-core (item 3; AGENTS.md "No calls back into Python": refuse callback or protocol objects BEFORE invoking
#: them, exact-type admission; the old package's doors never called a caller's __array__ / __len__ / __iter__ /
#: __bool__): the array libraries whose OWN conversion numpy may call (library code, never the caller's). An object of
#: any other type that has no __array_interface__ and no buffer is laid out only when it is exactly a list, a tuple or
#: a range, or one Python number / date; anything else is refused in words, its hooks never run.
_ARRAY_LIBRARIES = frozenset(("numpy", "pandas", "polars", "pyarrow", "xarray", "jax", "jaxlib", "dask", "torch",
                              "cupy", "tensorflow", "mojolearn_capi"))
_LAID_OUT_EXACT = (list, tuple, range, int, float, bool, complex, _datetime.date, _datetime.datetime,
                   _datetime.timedelta)


def _laid_out(obj, arg, dtype=None):
    """`obj` laid out once by numpy.asarray (layout: a list has no memory of its own) when its type is one numpy may
    read without calling a caller's Python hook (`_ARRAY_LIBRARIES`, `_LAID_OUT_EXACT`, an object publishing
    __array_interface__ or a buffer); else TypeError naming the native alternative. One type test per argument."""
    t = type(obj)
    # (lane owed-py, audit fix-py: an array library's class by EXACT TYPE IDENTITY, `_library_of`; was the class's
    # declared `__module__` read through getattr, so a caller's class posing as "pandas" was laid out by numpy, which
    # called its `__array__`)
    if t in _LAID_OUT_EXACT or _library_of(t) is not None or hasattr(obj, "__array_interface__") or _has_buffer(obj):
        return _np.asarray(obj) if dtype is None else _np.asarray(obj, dtype=dtype)
    if id(t) in _TENSOR_IDS:
        # lane w885: a tensor of an ops Session is no array of the caller's: a function runs in its session
        # (`_function_call`), an estimator is told how to read it. After every array this reads: only what would be
        # refused below pays the test (`_library_of` answers None for a tensor class: where _TENSOR_IDS is filled)
        raise _TensorGiven(arg, obj._session)
    if issubclass(t, str):
        # One str where an array is taken (a list of texts: molecular_descriptors' names=["TPSA"]) is refused, never
        # read as its characters (scikit-learn refuses a bare str where it takes a list, for the same reason). Only
        # the refusal pays this test. str.__str__ is str's own slot: a subclass's Python hooks do not run.
        text = str.__str__(obj)
        raise _type_error("%s takes an array or a list of texts, not one str: give a list, [%r]"
                        % (arg, text if len(text) <= 40 else text[:40] + "..."))
    raise _type_error("%s: an object of type %s is not read through its Python hooks (__array__, __len__, __iter__, "
                    "__bool__, __dlpack__, __dlpack_device__, __cuda_array_interface__); pass a numpy array "
                    "(numpy.asarray(obj)), an object with __array_interface__ or the buffer protocol, a list, or an "
                    "array of NumPy, pandas, Polars, PyArrow, PyTorch, JAX, TensorFlow or CuPy"
                    % (arg, _TYPE_NAME(t)))


def _array_in(obj, arg, direct=True):
    """Every array argument as its strided descriptor (lane py-thin, core10 M3): the core admits a dense array of an
    accepted dtype BY POINTER from it, converts once otherwise and refuses a rank in its words. (lane last-py, core11
    R2 / R3: the `dense` argument deleted; its last readers, a "given" X and a method's array block, are described.)
    Lane w691: an admitted library's DLPack tensor in the direct form (`_strided_in`'s `direct`), unless `direct` is
    False (a named value, an assigned attribute: entries that take no tensor)."""
    # glue (doors-device-audit): inside `with resident():` every array argument of the block is kept referenced until
    # the block ends (the old block's pin), so its address is never reused for other words while the scope may hold a
    # device copy of it; one thread-local read per array argument outside a block
    pins = getattr(_RESIDENT_LOCAL, "pins", None)
    if pins is not None:
        pins.append(obj)
    return _strided_in(obj, arg, direct)


def _has_buffer(obj):
    """Whether `obj` exports a buffer IN C (bytes, array.array, memoryview, NumPy, ...). A class whose buffer is a
    Python `__buffer__` method (Python 3.12+) is not asked: memoryview() would run the caller's Python (lane fix-py,
    AGENTS.md "No calls back into Python"; round5 test_the_tokenizer_refuses_an_input_with_protocol_hooks). One
    class attribute read per probe. (fix-py audit: read from the class's namespaces, `_type_lookup`, never getattr(),
    which runs a metaclass hook; any `__buffer__` that is not C's slot wrapper is Python's, whatever object it is: a
    function, a staticmethod, a callable instance.)"""
    t = type(obj)
    found = _type_lookup(t, "__buffer__")
    if (found is not None and type(found) is not types.WrapperDescriptorType
            and found is not Array.__dict__.get("__buffer__")):
        return False  # (this package's own Array exports its memoryview through a Python __buffer__: it is read)
    try:
        memoryview(obj)
        return True
    except TypeError:
        return False


# ---- SPARSE X (ABI 10, decision (g); capi/mojolearn_core.h `mojolearn_sparse`). An OPTIONAL integration by duck typing:
# an object with `format` 'csr' / 'csc' / 'coo', `shape`, `nnz`, `data` and its index arrays (a scipy.sparse matrix or
# array, or anything with the same attributes) is passed as ONE borrowed descriptor of its own arrays, by pointer.
# SciPy is never imported or called; no dense copy is made. The core takes it where a method's X may be sparse
# (MOJOLEARN_INPUT_SPARSE) and refuses it in words elsewhere.


class _Sparse(ctypes.Structure):
    _fields_ = [("layout", c_int64), ("rows", c_int64), ("cols", c_int64), ("nnz", c_int64), ("data", c_void_p),
                ("data_dtype", c_int64), ("indices", c_void_p), ("index_dtype", c_int64), ("pointers", c_void_p),
                ("pointer_dtype", c_int64), ("flags", c_int64), ("reserved", c_int64)]
    # (core12: twelve words; the three COUNTED words went with SPARSE_STRIDED_PARTS, whose parts carry their extents)


_SPARSE_LAYOUTS = {"csr": SPARSE_CSR, "csc": SPARSE_CSC, "coo": SPARSE_COO}


#: UNPACK only (old-python-core r2 F14): the sparse formats the descriptor has no layout for, BSR, DIA, DOK and LIL, which
#: the old door read (bindings/host_sparse_native_door.mojo :207, :479-554). Such an object is laid out ONCE per call as
#: CSR by its OWN conversion method (`tocsr()`, the user's library's; no SciPy import, no arithmetic here), then handed
#: to the descriptor as any CSR is. Only callers who pass these formats pay it; every other sparse X pays one compare.
_SPARSE_CONVERTED = frozenset(("bsr", "dia", "dok", "lil"))


def _sparse_layout(X):
    fmt = getattr(X, "format", None)
    if not isinstance(fmt, str) or not hasattr(X, "nnz"):
        return None
    return _SPARSE_LAYOUTS.get(fmt) or (SPARSE_CSR if fmt in _SPARSE_CONVERTED else None)


def _sparse_native(X):
    """X itself when the descriptor takes its format; a BSR / DIA / DOK / LIL matrix as the CSR its own `tocsr()`
    makes (once per call)."""
    fmt = getattr(X, "format", None)
    if not isinstance(fmt, str) or fmt not in _SPARSE_CONVERTED:
        return X
    if not hasattr(X, "tocsr"):
        # (audit w1000a: a SparseMatrix of this library, which is its arrays: a dia one is spdiags' table and diagonals)
        if fmt == "dia":
            return _function_named("spdiags")(X.data, X.offsets, tuple(int(n) for n in X.shape), format="csr")
        raise _type_error("a sparse %s matrix without tocsr() is not taken here: make it with format='csr'" % fmt)
    native = X.tocsr()
    if getattr(native, "format", None) != "csr":
        raise _type_error("a sparse %s matrix's tocsr() returned format %r, not 'csr'" % (fmt, getattr(native, "format",
                                                                                                    None)))
    return native


def _sparse_in(X, layout, arg="X"):
    """One sparse matrix as the core's descriptor: its three parts (data, minor indices, major pointers / COO rows)
    each as its rank-1 strided descriptor, with MOJOLEARN_SPARSE_STRIDED_PARTS (core12, last-py N2;
    core/sparse_strided_parts.mojo): the core admits each part once (by pointer when dense in a dtype it reads, else
    converted there) and counts it from its extent, so no part is refused or copied here. A BSR / DIA / DOK / LIL
    matrix comes in as the CSR of its own `tocsr()` (`_sparse_native`; `layout` is then SPARSE_CSR); the descriptor
    keeps that CSR alive with the call."""
    X = _sparse_native(X)
    # (the `with resident():` pin of `_array_in`, once for the matrix the core reads: its parts are its own arrays)
    pins = getattr(_RESIDENT_LOCAL, "pins", None)
    if pins is not None:
        pins.append(X)
    rows, cols = (int(s) for s in X.shape)
    data = _strided_in(X.data, arg + ".data")
    if layout == SPARSE_COO:
        coords = getattr(X, "coords", None)
        row, col = (coords[0], coords[1]) if coords is not None else (X.row, X.col)
        minor = _strided_in(col, arg + ".col")
        major = _strided_in(row, arg + ".row")
    else:
        minor = _strided_in(X.indices, arg + ".indices")
        major = _strided_in(X.indptr, arg + ".indptr")
    # (core12: the dtype words are unread with STRIDED_PARTS; the parts' counts are their extents, so SPARSE_COUNTED and
    # the three count words are no longer sent)
    d = _Sparse(layout, rows, cols, int(X.nnz), data.addr, 0, minor.addr, 0, major.addr, 0,
                (SPARSE_CANONICAL if getattr(X, "has_canonical_format", False) else 0) | SPARSE_STRIDED_PARTS, 0)
    return _In(ctypes.addressof(d), rows, cols, LAYOUT_SPARSE, (d, data.keep, minor.keep, major.keep, X),
               data.copied or minor.copied or major.copied, 2)


def _pattern_in(X, arg="X"):
    """Python's unweighted graph (indptr, indices, n) as the CSR descriptor with NULL data: the core's pattern form,
    every edge weight 1 (core/member_csr_input.mojo `member_csr_admit` `pattern`; a NULL part stays NULL in
    core/sparse_strided_parts.mojo). Louvain, Leiden and PageRank's fit(A). Lane w481, from w480 (row G). The two
    parts are described by pointer (`_strided_in`), never copied here; the core refuses a bad part in its words."""
    indptr, indices, n = X
    n = int(n)
    minor = _strided_in(indices, arg + ".indices")
    major = _strided_in(indptr, arg + ".indptr")
    d = _Sparse(SPARSE_CSR, n, n, int(len(indices)), None, 0, minor.addr, 0, major.addr, 0,
                SPARSE_STRIDED_PARTS, 0)
    return _In(ctypes.addressof(d), n, n, LAYOUT_SPARSE, (d, minor.keep, major.keep, X),
               minor.copied or major.copied, 2)


def _is_scalar(x):
    """One value, not an array (audit w481a, `_x_in`'s graph-tuple test): an int or real of Python or numpy, a bool, a
    complex number or a text, by its exact type (no hook of the object runs)."""
    return _is_int(x) or _is_real(x) or type(x) in (bool, complex, str, bytes)


def _x_in(X, arg="X", xdtype=None):
    """X of a fit or a call: a sparse matrix as its descriptor; THE TABLE X; else its strided descriptor of any rank
    (a rank-3 X: the core reads its steps from the second extent; a CNN's rank-4 images: the core lays them out as n
    rows of c * h * w; a complex64 X: the core converts once when it is not). An X the manifest gives as "given" (ABI
    11: the caller's dtype, a datetime of any unit described with its unit, an int64 never read as nanoseconds) is its
    descriptor too, never a table: the core admits it by pointer, a rank-1 X as one column n x 1
    (core/admission_array.mojo `admission_x_ranks`). (lane py-thin, core10 M3: `_x3_in`, the `x3` argument and the C64
    branch deleted; lane last-py, core11 R2: `_x_given_in`, its dense-pointer path and `_GIVEN_CODES` deleted.)"""
    if (type(X) is tuple and len(X) == 3 and _is_int(X[2]) and not _is_scalar(X[0]) and not _is_scalar(X[1])):
        # (audit w481a: any scalar first or second item, a bool, complex or text one too, keeps a tuple a row of values)
        # lane w481 (w480 row G): Python's unweighted graph (indptr, indices, n), Louvain / Leiden / PageRank's fit(A),
        # as the core's pattern form (`_pattern_in`); it was laid out by numpy ("inhomogeneous shape"). One type test
        # for every other X
        return _pattern_in(X, arg)
    layout = _sparse_layout(X)
    if layout is not None:
        return _sparse_in(X, layout, arg)
    if xdtype == "given":
        return _array_in(X, arg)
    # lane old-python-core r2 F8: an X whose columns are not all numbers is THE TABLE X (`_table_in`); a numeric one
    # keeps the array path below (a list of rows, of any rank, is laid out by numpy once there)
    found = _texts_in(X)
    if found is None:
        found = _table_in(X, arg)
    if found is not None:
        return found
    return _array_in(X, arg)


# ---- lane old-python-core r2 F8: THE TABLE X (capi/mojolearn_core.h MOJOLEARN_X_TABLE, mojolearn_table /
# mojolearn_column; core/admission_table.mojo). An X with text, Python cells, fixed-width text, Arrow string or
# categorical columns travels as ONE table of column pieces: numbers by their strided descriptor, a numpy U / S column
# by its cells' address, an Arrow chunk by its C data interface structs (the PyCapsule interface), a pandas
# Categorical by its codes and its categories, and Python cells (an object column, list rows, a pandas object or Python
# string column) laid out once as tag + value word + UTF-8 text per row. UNPACK only: nothing is encoded, sorted,
# hashed, parsed or checked here; the core keys the values, keeps the category map (GradientBoosting's cat_features)
# and refuses in the old package's words. Taken only for such an X: a numeric X never reaches this code beyond one
# type test (a DataFrame: one look at its dtypes).

# (the manifest's core words, capi/mojolearn_core.h's values: tools/ops/gen_member_schema.py CORE_WORDS)
X_TABLE = _W["X_TABLE"]
_COLUMN_NUMBERS, _COLUMN_CELLS, _COLUMN_FIXED_TEXT, _COLUMN_ARROW, _COLUMN_CODES = (
    _W["COLUMN_NUMBERS"], _W["COLUMN_CELLS"], _W["COLUMN_FIXED_TEXT"], _W["COLUMN_ARROW"], _W["COLUMN_CODES"])
_FIXED_UCS4, _FIXED_SWAPPED = _W["FIXED_UCS4"], _W["FIXED_SWAPPED"]
#: the two forms of a TEXT_COLUMN the core lays out itself (lane w711): the values' byte lengths; fixed-width cells
_TEXT_LENGTHS, _TEXT_FIXED_CELLS = _W["TEXT_COLUMN_LENGTHS"], _W["TEXT_COLUMN_FIXED"]
(_CELL_NONE, _CELL_INTEGER, _CELL_REAL, _CELL_TEXT, _CELL_NA, _CELL_WIDE, _CELL_OVERFLOW, _CELL_BAD_TEXT,
 _CELL_OTHER) = (_W["CELL_NONE"], _W["CELL_INTEGER"], _W["CELL_REAL"], _W["CELL_TEXT"], _W["CELL_NA"],
                 _W["CELL_WIDE"], _W["CELL_OVERFLOW"], _W["CELL_BAD_TEXT"], _W["CELL_OTHER"])
_INT64_LOW, _INT64_END = -(1 << 63), 1 << 63


class _Column(ctypes.Structure):
    _fields_ = [("kind", c_int64), ("feature", c_int64), ("rows", c_int64), ("flags", c_int64), ("data", c_void_p),
                ("aux", c_void_p), ("text", c_void_p), ("offsets", c_void_p), ("itemsize", c_int64),
                ("stride", c_int64), ("count", c_int64), ("reserved", c_int64)]


class _Table(ctypes.Structure):
    _fields_ = [("rows", c_int64), ("cols", c_int64), ("n_pieces", c_int64), ("pieces", c_void_p),
                ("flags", c_int64), ("reserved", c_int64)]


#: CPython's PyCapsule_GetPointer as a private prototype (the Arrow PyCapsule interface's two capsules)
_CAPSULE_POINTER = ctypes.PYFUNCTYPE(c_void_p, ctypes.py_object, c_char_p)(("PyCapsule_GetPointer", ctypes.pythonapi))
#: numpy's exact scalar classes -> how a cell of that class is laid out (built at the first table)
_NP_CELL_KINDS = None


def _np_cell_kinds():
    global _NP_CELL_KINDS
    if _NP_CELL_KINDS is None:
        kinds = {}
        if _np is not None:
            for names, kind in ((("int8", "int16", "int32", "int64", "intc", "longlong"), "i"),
                                (("uint8", "uint16", "uint32", "uint64", "uintc", "ulonglong"), "u"),
                                (("float32", "float64"), "f"), (("bool_",), "i"), (("str_",), "s"),
                                (("bytes_",), "y")):
                for name in names:
                    cls = getattr(_np, name, None)
                    if cls is not None:
                        kinds[cls] = kind
        _NP_CELL_KINDS = kinds
    return _NP_CELL_KINDS


def _cells_piece(cells, n, feature, keep):
    """One CELLS piece of `n` Python cells: each cell's EXACT kind as its tag (the old door admitted a cell by its exact
    class: int, float, bool, str, bytes, None, pandas.NA, numpy's integer / bool / float32 / float64 / str_ / bytes_
    scalars), its value word (an integer's value, a real's float64 bits) and its text as UTF-8 (bytes as they are).
    Serial by nature: Python objects are read one at a time under the interpreter."""
    size = max(n, 1)
    tags = (ctypes.c_uint8 * size)()
    words = (c_int64 * size)()
    reals = (c_double * size).from_buffer(words)
    offsets = (c_int64 * (n + 1))()
    chunks = []
    pos = 0
    npk = _np_cell_kinds()
    for r, v in enumerate(cells):
        t = type(v)
        tag = _CELL_OTHER
        text = None
        if t is str:
            try:
                text = v.encode("utf-8")
                tag = _CELL_TEXT
            except UnicodeEncodeError:
                tag = _CELL_BAD_TEXT
        elif t is float:
            reals[r] = v
            tag = _CELL_REAL
        elif t is int or t is bool:
            if _INT64_LOW <= v < _INT64_END:
                words[r] = int(v)
                tag = _CELL_INTEGER
            else:
                tag = _CELL_OVERFLOW
        elif v is None:
            tag = _CELL_NONE
        elif t is bytes:
            text, tag = v, _CELL_TEXT
        else:
            kind = npk.get(t)
            if kind == "s":
                try:
                    text = str.encode(v, "utf-8")
                    tag = _CELL_TEXT
                except UnicodeEncodeError:
                    tag = _CELL_BAD_TEXT
            elif kind == "y":
                text, tag = bytes(v), _CELL_TEXT
            elif kind == "f":
                reals[r] = float(v)
                tag = _CELL_REAL
            elif kind == "i":
                words[r] = int(v)
                tag = _CELL_INTEGER
            elif kind == "u":
                whole = int(v)
                if whole < _INT64_END:
                    words[r] = whole
                    tag = _CELL_INTEGER
                else:
                    # its own uint64 bits (capi MOJOLEARN_CELL_WIDE): the core rounds it to float64 (was float() here)
                    words[r] = whole - _INT64_END * 2
                    tag = _CELL_WIDE
            elif _library_of(t) == "pandas" and _TYPE_QUALNAME(t) == "NAType":
                # (audit owed-py: pandas' own NAType by exact type identity, read through type's slots; was its
                # declared names read through the class, which a caller's metaclass answers. One cached lookup per
                # cell of a type numpy does not know, as before)
                tag = _CELL_NA
        if text is not None:
            chunks.append(text)
            pos += len(text)
        tags[r] = tag
        offsets[r + 1] = pos
    blob = b"".join(chunks) or b"\0"
    address = ctypes.cast(ctypes.c_char_p(blob), c_void_p).value
    keep.extend((tags, words, reals, offsets, blob))
    return _Column(_COLUMN_CELLS, feature, n, 0, ctypes.addressof(tags), ctypes.addressof(words), address,
                   ctypes.addressof(offsets), 0, 0, 0, 0)


def _numbers_piece(arr, feature, keep):
    """One NUMBERS piece: a 1-D array by its strided descriptor (no copy; the core converts once)."""
    found = _strided_in(arr, "X column %d" % feature)
    keep.append(found.keep)
    return _Column(_COLUMN_NUMBERS, feature, int(arr.shape[0]), 0, found.addr, None, None, None, 0, 0, 0, 0)


def _fixed_piece(arr, feature, keep):
    """One FIXED_TEXT piece: a 1-D numpy unicode (U, UCS4) or bytes (S) column by its cells' address (any stride)."""
    ai = arr.__array_interface__
    flags = _FIXED_UCS4 if arr.dtype.kind == "U" else 0
    if arr.dtype.kind == "U" and not arr.dtype.isnative:
        flags |= _FIXED_SWAPPED
    keep.append(arr)
    return _Column(_COLUMN_FIXED_TEXT, feature, int(arr.shape[0]), flags, ai["data"][0] + ai.get("offset", 0), None,
                   None, None, int(arr.dtype.itemsize), int(arr.strides[0]), 0, 0)


def _arrow_pieces(arr, feature, keep, pieces):
    """An Arrow array or chunked array: one ARROW piece per chunk, its ArrowArray / ArrowSchema from the chunk's own
    `__arrow_c_array__` (the capsules kept alive through the call: their destructors release the structs)."""
    for chunk in (arr.chunks if hasattr(arr, "chunks") else [arr]):
        schema, array = chunk.__arrow_c_array__()
        keep.extend((chunk, schema, array))
        pieces.append(_Column(_COLUMN_ARROW, feature, len(chunk), 0, _CAPSULE_POINTER(array, b"arrow_array"),
                              _CAPSULE_POINTER(schema, b"arrow_schema"), None, None, 0, 0, 0, 0))


# ---- lane caps2-adapt (item 1): THE ARROW C STREAM. A Polars Series / DataFrame hands its columns through its own
# `__arrow_c_stream__` (the Arrow C stream interface; library code, never a caller's hook): the stream's schema and
# each batch it yields are read into the C structs below and passed BY POINTER as ARROW pieces (a DataFrame's batch is
# a struct array: one piece per child column, the child schema beside it). Nothing is converted, copied or read from
# the data here: the core admits the pieces (core/admission_table.mojo for X, core/arrow_table_plan.mojo
# `table_numeric_array` for any other array). The structs this runtime received are released once each when the
# call's keep goes (`_ArrowExports`); the stream's capsule releases the stream.


class _ArrowSchemaC(ctypes.Structure):
    _fields_ = [("format", c_void_p), ("name", c_void_p), ("metadata", c_void_p), ("flags", c_int64),
                ("n_children", c_int64), ("children", c_void_p), ("dictionary", c_void_p), ("release", c_void_p),
                ("private_data", c_void_p)]


class _ArrowArrayC(ctypes.Structure):
    _fields_ = [("length", c_int64), ("null_count", c_int64), ("offset", c_int64), ("n_buffers", c_int64),
                ("n_children", c_int64), ("buffers", c_void_p), ("children", c_void_p), ("dictionary", c_void_p),
                ("release", c_void_p), ("private_data", c_void_p)]


class _ArrowStreamC(ctypes.Structure):
    _fields_ = [("get_schema", c_void_p), ("get_next", c_void_p), ("get_last_error", c_void_p), ("release", c_void_p),
                ("private_data", c_void_p)]


_ARROW_GET = ctypes.CFUNCTYPE(ctypes.c_int, c_void_p, c_void_p)
_ARROW_LAST_ERROR = ctypes.CFUNCTYPE(c_char_p, c_void_p)
_ARROW_RELEASE = ctypes.CFUNCTYPE(None, c_void_p)
_POINTER_BYTES = ctypes.sizeof(c_void_p)


class _ArrowExports:
    """The ArrowSchema / ArrowArray structs a stream gave this runtime: each released once (its producer's release
    callback, which sets it to NULL) when the call's keep is dropped, on every path."""

    __slots__ = ("structs",)

    def __init__(self):
        self.structs = []

    def __del__(self):
        structs, self.structs = self.structs, []
        for s in structs:
            if s.release:
                _ARROW_RELEASE(s.release)(ctypes.addressof(s))


def _arrow_stream_failed(stream, rc, arg, what):
    message = None
    if stream.get_last_error:
        message = _ARROW_LAST_ERROR(stream.get_last_error)(ctypes.addressof(stream))
    return ValueError("%s: its Arrow stream failed to give its %s (error %d)%s"
                      % (arg, what, rc, (": " + message.decode("utf-8", "replace")) if message else ""))


def _arrow_stream_pieces(obj, arg, keep, pieces):
    """An object's Arrow C stream (`__arrow_c_stream__`) as ARROW pieces: one per batch, or one per child column of
    each batch when the stream's schema is a struct (a frame). Answers (rows, cols). Driver loop over the stream's
    batches (and a frame's columns): no value is read."""
    capsule = obj.__arrow_c_stream__()
    held = _ArrowExports()
    keep.extend((capsule, held))
    stream = _ArrowStreamC.from_address(_CAPSULE_POINTER(capsule, b"arrow_array_stream"))
    schema = _ArrowSchemaC()
    rc = _ARROW_GET(stream.get_schema)(ctypes.addressof(stream), ctypes.addressof(schema))
    if rc:
        raise _arrow_stream_failed(stream, rc, arg, "schema")
    held.structs.append(schema)
    nested = bool(schema.format) and ctypes.string_at(schema.format) == b"+s"
    if nested:
        cols = int(schema.n_children)
        column_schemas = [c_void_p.from_address(schema.children + j * _POINTER_BYTES).value for j in range(cols)]
    else:
        cols = 1
        column_schemas = [ctypes.addressof(schema)]
    rows = 0
    while True:  # driver-loop: over the stream's batches
        batch = _ArrowArrayC()
        rc = _ARROW_GET(stream.get_next)(ctypes.addressof(stream), ctypes.addressof(batch))
        if rc:
            raise _arrow_stream_failed(stream, rc, arg, "next batch")
        if not batch.release:
            break  # the end of the stream
        held.structs.append(batch)
        if nested:
            if batch.offset:
                # a struct batch's offset shifts every child; a piece carries its child's own offset only
                raise _value_error("%s: an Arrow stream batch with offset %d; give the frame rechunked (offset 0)"
                                 % (arg, batch.offset))
            for j in range(cols):  # driver-loop: over a frame's columns
                child = c_void_p.from_address(batch.children + j * _POINTER_BYTES).value
                pieces.append(_Column(_COLUMN_ARROW, j, int(batch.length), 0, child, column_schemas[j], None, None,
                                      0, 0, 0, 0))
        else:
            pieces.append(_Column(_COLUMN_ARROW, 0, int(batch.length), 0, ctypes.addressof(batch), column_schemas[0],
                                  None, None, 0, 0, 0, 0))
        rows += int(batch.length)
    return rows, cols


def _arrow_table_pieces(obj, arg, keep, pieces):
    """A pyarrow Table / RecordBatch / Array / ChunkedArray or a Polars Series / DataFrame as ARROW pieces (pyarrow:
    each chunk's own `__arrow_c_array__`; Polars: its `__arrow_c_stream__`): (rows, cols), or None for any other object
    (one module test). Only these libraries' own methods are called (exact-library admission: no caller's hook)."""
    module = _library_of(type(obj)) or ""  # (lane owed-py: the library by exact type identity, not a module string)
    if module.startswith("pyarrow"):
        if hasattr(obj, "num_columns") and hasattr(obj, "column"):
            rows, cols = int(obj.num_rows), int(obj.num_columns)
            for j in range(cols):  # driver-loop: over the table's columns
                _arrow_pieces(obj.column(j), j, keep, pieces)
            return rows, cols
        if hasattr(obj, "chunks") or hasattr(obj, "__arrow_c_array__"):
            _arrow_pieces(obj, 0, keep, pieces)
            return len(obj), 1
        return None
    if module.startswith("polars") and hasattr(obj, "__arrow_c_stream__"):
        return _arrow_stream_pieces(obj, arg, keep, pieces)
    return None


#: mojolearn_table.flags: the one column was given as a one-dimensional list (core/admission_table.mojo TABLE_LIST)
_TABLE_LIST = 1


def _table_of(rows, cols, pieces, keep, flags=0):
    """The mojolearn_table over `pieces` (MOJOLEARN_X_TABLE in the dtype word), kept alive with the call."""
    block = (_Column * max(len(pieces), 1))(*pieces)
    table = _Table(rows, cols, len(pieces), ctypes.addressof(block), flags, 0)
    return _In(ctypes.addressof(table), rows, cols, X_TABLE, (table, block, keep), True, 2 if cols > 1 else 1)


def _arrow_in(obj, arg):
    """lane caps2-adapt (item 1): a y, a sample_weight or a function's / method's array given as a pyarrow Array /
    ChunkedArray / Table / RecordBatch or a Polars Series / DataFrame: ONE mojolearn_table of its ARROW pieces with
    MOJOLEARN_X_TABLE in the dtype word (the core admits it by pointer: core/arrow_table_plan.mojo
    `table_numeric_array`; no to_numpy, no copy here). None for any other object: one module test per array."""
    module = _library_of(type(obj)) or ""  # (lane owed-py: the library by exact type identity, not a module string)
    if not (module.startswith("pyarrow") or module.startswith("polars")):
        return None
    keep = [obj]
    pieces = []
    shape = _arrow_table_pieces(obj, arg, keep, pieces)
    if shape is None:
        return None
    # inside `with resident():` the object is pinned for the block as every array argument is (`_array_in`)
    pins = getattr(_RESIDENT_LOCAL, "pins", None)
    if pins is not None:
        pins.append(obj)
    return _table_of(shape[0], shape[1], pieces, keep)


def _array_pieces(arr, feature, keep, pieces):
    """A 1-D numpy column by its kind: numbers, fixed-width text, or Python cells (an object column)."""
    kind = arr.dtype.kind
    if kind in "US":
        pieces.append(_fixed_piece(arr, feature, keep))
    elif kind == "O":
        pieces.append(_cells_piece(arr, len(arr), feature, keep))
    else:
        pieces.append(_numbers_piece(arr, feature, keep))


def _index_pieces(index, feature, keep):
    """A pandas Index (a Categorical's categories) as pieces: Arrow-backed by its chunks, else by its numpy values."""
    pieces = []
    storage = getattr(getattr(index, "array", None), "_pa_array", None)
    if storage is not None:
        _arrow_pieces(storage, feature, keep, pieces)
    else:
        _array_pieces(index.to_numpy(), feature, keep, pieces)
    return pieces


def _pandas_pieces(column, feature, keep, pieces):
    """One pandas column (a Series): Arrow-backed storage by its chunks, a Categorical by its codes and categories,
    anything else by the numpy array pandas gives (numbers, or the object cells of an object or Python string
    column)."""
    values = column.array
    storage = getattr(values, "_pa_array", None)
    if storage is not None:
        _arrow_pieces(storage, feature, keep, pieces)
        return
    categories = getattr(column.dtype, "categories", None)
    if categories is not None and hasattr(values, "codes"):
        codes = _np.asarray(values.codes)
        cats = _index_pieces(categories, feature, keep)
        block = (_Column * max(len(cats), 1))(*cats)
        described = _strided_in(codes, "X column %d codes" % feature)
        keep.extend((block, described.keep, codes))
        pieces.append(_Column(_COLUMN_CODES, feature, len(codes), 0, described.addr, ctypes.addressof(block), None,
                              None, 0, 0, len(cats), 0))
        return
    _array_pieces(column.to_numpy(), feature, keep, pieces)


def _pandas_numeric(dtype):
    """Whether a pandas column keeps the matrix path (numpy lays the frame out, as before): a plain numeric dtype.
    Arrow-backed, string, object and category columns are the table's (lane caps2-adapt, item 2: a Categorical of
    numbers too, as its codes and categories: the core reads a category column whose categories are numbers as those
    numbers for every family, core/admission_table.mojo; was laid out here through numpy's asarray of the frame)."""
    if getattr(dtype, "pyarrow_dtype", None) is not None or getattr(dtype, "storage", None) is not None:
        return False
    if getattr(dtype, "categories", None) is not None:
        return False
    return getattr(dtype, "kind", "O") not in "OUS"


def _texts_in(X):
    """A LIST OF DOCUMENTS (audit w1095a), what a Pipeline that starts with a text vectorizer is fitted on: a list or a
    tuple whose first item is a str or bytes, a 1-D numpy array of texts, or a pandas Series of texts, as the table of one
    column it is, marked as given in one dimension (an estimator that reads a matrix refuses it for that). None for every
    other X: a few type tests a call. The core checks every item."""
    keep = [X]
    pieces = []
    if type(X) in (list, tuple):
        if len(X) == 0 or not isinstance(X[0], (str, bytes)):
            return None
        pieces.append(_cells_piece(X, len(X), 0, keep))
    elif _np is not None and type(X) is _np.ndarray:
        if X.ndim != 1 or X.shape[0] == 0 or not (
                X.dtype.kind in "US" or (X.dtype.kind == "O" and isinstance(X[0], (str, bytes)))):
            return None
        _array_pieces(X, 0, keep, pieces)
    elif ((_library_of(type(X)) or "").startswith("pandas") and getattr(X, "ndim", 0) == 1 and hasattr(X, "array")
          and hasattr(X, "iloc") and len(X) > 0 and not _pandas_numeric(X.dtype)):
        _pandas_pieces(X, 0, keep, pieces)
    else:
        return None
    found = _table_of(len(X), 1, pieces, keep, _TABLE_LIST)
    found.ndim = 2
    return found


def _table_in(X, arg="X"):
    """THE TABLE X of a fit or a call, or None for an X of numbers (the matrix path): a pandas DataFrame with a text,
    category or Arrow-backed column, a pyarrow Table / RecordBatch / Array / ChunkedArray or a Polars DataFrame /
    Series (numeric or not: ARROW pieces by pointer), a 2-D numpy object / unicode / bytes array, or a
    list of rows that numpy lays out as anything but numbers (a row of a str, bytes or None cell). A list of number
    rows is answered by the matrix path from the one numpy layout made here."""
    module = _library_of(type(X)) or ""  # (lane owed-py: the library by exact type identity, not a module string)
    rows = cols = 0
    keep = [X]
    pieces = []
    if module.startswith("pandas") and getattr(X, "ndim", 0) == 2 and hasattr(X, "dtypes") and hasattr(X, "iloc"):
        if all(_pandas_numeric(dtype) for dtype in X.dtypes):
            return None
        rows, cols = (int(s) for s in X.shape)
        for j in range(cols):
            _pandas_pieces(X.iloc[:, j], j, keep, pieces)
    elif module.startswith("pyarrow") or module.startswith("polars"):
        # lane caps2-adapt (item 1): every column of a pyarrow Table / RecordBatch / Array / ChunkedArray or a Polars
        # DataFrame / Series is an ARROW piece by pointer (the core reads numeric Arrow X columns for every family,
        # core/admission_table.mojo `_arrow_numbers`; was `chunk.to_numpy()` per numeric chunk here, and a Polars
        # frame was laid out by numpy)
        shape = _arrow_table_pieces(X, arg, keep, pieces)
        if shape is None:
            return None
        rows, cols = shape
    elif _np is not None and type(X) is _np.ndarray:
        if X.ndim != 2 or X.dtype.kind not in "OUS":
            return None
        rows, cols = (int(s) for s in X.shape)
        for j in range(cols):
            _array_pieces(X[:, j], j, keep, pieces)
    elif _np is not None and isinstance(X, (list, tuple)) and len(X) and isinstance(X[0], (list, tuple)):
        arr = _np.asarray(X)
        dated = arr.dtype.kind == "O" and arr.size and isinstance(arr.flat[0], _datetime.date)
        if arr.ndim != 2 or arr.dtype.kind not in "OUS" or dated:
            if dated:
                return _array_in(X, arg)  # a list of datetime rows keeps its datetime64 layout (`_strided_in`)
            found = _array_in(arr, arg)
            found.keep, found.copied = (found.keep, arr, X), True
            return found
        rows, cols = (int(s) for s in arr.shape)
        for j in range(cols):
            pieces.append(_cells_piece([row[j] for row in X], rows, j, keep))
    else:
        return None
    found = _table_of(rows, cols, pieces, keep)
    found.ndim = 2  # an X table is rank 2 (a one-column frame is n x 1)
    return found


def _int64_buffer(values, arg="classes"):
    """A list of Python ints as an int64 buffer (array.array: no numpy needed), refused in words outside int64."""
    import array
    try:
        return array.array("q", values)
    except OverflowError:
        raise _coded(OverflowError, "%s holds a value outside int64" % arg) from None
    except TypeError:
        raise _type_error("%s holds a value that is not an int" % arg) from None


def _w_in(w):
    """sample_weight as its descriptor (rank 0 a weight for every row, the core's), a pyarrow / Polars column as the
    table of its ARROW pieces (`_arrow_in`), or no weights."""
    if w is None:
        return _NO_IN
    return _arrow_in(w, "sample_weight") or _array_in(w, "sample_weight")


# THE LABELS RULE (capi/mojolearn_core.h `classes`; ABI 14, core-labels-out rows 4-7: no adapter encodes, maps or
# types labels): a y goes to the core as the caller holds it with classes = MOJOLEARN_CLASSES_GIVEN. NUMERIC labels by
# pointer (or described); TEXT labels (str: a list or tuple of str, a numpy array of str or object) are packed ONCE
# into one buffer of NUL-ended UTF-8 values (the join and the encode are single C-level passes: layout). predict on
# TEXT labels answers the LABELS in a RESULT field (mojolearn_member_output_form: MOJOLEARN_CALL_FORM_RESULT), numeric
# labels in the fit's dtype; the runtime keeps no classes_ and maps nothing.


def _is_text_labels(y):
    """Whether an ARRAY y (not a list: `_y_in` reads a list by its one layout) is text labels: numpy's str or bytes
    kind; a one-dimensional array of numpy's OBJECT dtype (an ndarray, a pandas object Series) whatever its values
    (adapters-a-owed: a value that is no str travels as MOJOLEARN_TEXT_MIXED and the core refuses it in np.unique's
    words; was: its first value decided, and an object array starting with a number met `_describe`'s own TypeError);
    a two-dimensional one (the labels of several outputs) by its first value, as scikit-learn's type_of_target reads
    it; another object dtype (a pandas Categorical) by its first value. Types are read with type(), never isinstance(),
    which reads a caller's `__class__` hook (audit cxb)."""
    dtype = getattr(y, "dtype", None)
    kind = getattr(dtype, "kind", None)
    if kind in ("U", "S"):
        return True
    if kind == "O":
        if _np is not None and issubclass(type(dtype), _np.dtype):
            ndim = getattr(y, "ndim", 1)
            return ndim == 1 or (ndim == 2 and y.size > 0 and issubclass(type(y.flat[0]), str))
        return issubclass(type(next(iter(y), None)), str)  # (indexed by label: iterate, never y[0])
    return False


#: capi/mojolearn_core.h MOJOLEARN_TEXT_NA (255: the missing label) and MOJOLEARN_TEXT_MIXED (254: a value that is no
#: str, its type's name after it) as the lone surrogates the "surrogateescape" encode writes as those single bytes
_TEXT_NA, _TEXT_MIXED = "\udcff", "\udcfe"


def _fixed_text_in(arr, what):
    """A NumPy array of fixed-width texts (dtype kind U or S) as the core's TEXT elements, by one core call over its own
    cells (mojolearn_text_values: the encode, the padding, a NUL inside a value and text that is no UTF-8 are the core's;
    lane w711: was one Python str per value, their join and its encode). A 2-D array goes as its rows x cols values in
    C order, rank 2 (the labels of several outputs, a recurrent classifier's one label a step), DESCRIBED as `_text_in`'s
    is: a plain TEXT array of rank 2 is [values, bytes] to a function. The buffer is not zeroed first."""
    flat = arr.reshape(-1)  # (row by row; a copy only for an array that is not C order)
    n, held = int(flat.shape[0]), []
    buf = _np.empty(n * (int(flat.dtype.itemsize) + 1), dtype=_np.uint8)
    address = buf.__array_interface__["data"][0]
    d = _Strided() if arr.ndim == 2 else None
    written = c_int64(0)
    rc = _text_values(ctypes.addressof(_fixed_piece(flat, 0, held)), what.encode("utf-8"), address, buf.nbytes,
                      None if d is None else ctypes.byref(written))
    if rc:
        _raise("mojolearn_text_values", rc)
    if d is not None:
        d.data, d.dtype, d.count = address, DTYPE_TEXT, written.value
        d.rank, d.extents[0], d.extents[1] = 2, int(arr.shape[0]), int(arr.shape[1])
        return _In(ctypes.addressof(d), int(arr.shape[0]), int(arr.shape[1]), LAYOUT_STRIDED | DTYPE_TEXT, (d, buf), True, 2)
    return _In(address, n, 1, DTYPE_TEXT, buf, True, 1)


def _text_in(values, joined=None, what="y"):
    """TEXT labels as the core's ONE buffer of NUL-ended UTF-8 values (DTYPE_TEXT, rank 1), held by the descriptor.
    `values` a list / tuple, or an array (NumPy's fixed-width texts by `_fixed_text_in`, any other listed once);
    `joined` their plain join when the caller made it. Where the plain join fails (a value that is no str), each such
    value is written as the core's word for it: None the missing label (MOJOLEARN_TEXT_NA), any other value
    MOJOLEARN_TEXT_MIXED and its type's name; the core refuses the fit or score in np.unique's words. Only on that
    path: str labels pay one join. (adapters-a-owed: one function for `_text_buffer` and `_text_in`; every value that
    is no str was the missing label, so the core's words named NoneType for an int.) A 2-D array of text labels (a
    recurrent classifier's one label a step, (n, T)) goes as its rows x cols values in C order, rank 2; its tolist()
    was a list of rows, each sent as a value that is no str."""
    rows = cols = None
    if not isinstance(values, (list, tuple)):
        if (_np is not None and issubclass(type(values), _np.ndarray) and values.dtype.kind in "US"
                and (type(values) is _NDARRAY or not issubclass(type(values), _np.ma.MaskedArray))):
            # (a masked array's labels are listed below: a masked one is None, missing)
            return _fixed_text_in(_np.asarray(values), what)
        if getattr(values, "ndim", 1) == 2:
            rows, cols = (int(s) for s in values.shape)
            values = values.reshape(-1)  # C order: row by row (a copy only for a Fortran-ordered array)
        values = values.tolist()
    n = len(values)
    if joined is None and n:
        try:
            joined = "\0".join(values)
        except TypeError:
            joined = "\0".join(v if issubclass(type(v), str) else _TEXT_NA if v is None
                               else _TEXT_MIXED + _TYPE_NAME(type(v)) for v in values)
    # (no labels: an empty buffer; the core refuses the empty y in its words)
    buf = (joined + "\0").encode("utf-8", "surrogateescape") if n else b""
    # DESCRIBED TEXTS (capi/mojolearn_core.h, lane w712): the buffer with its byte count, by which the core refuses a text
    # holding a NUL, for every language in one set of words (lane w711: the count of the NULs here is deleted)
    d = _Strided()
    d.data = ctypes.cast(c_char_p(buf), c_void_p).value
    d.dtype, d.count = DTYPE_TEXT, len(buf)
    word = LAYOUT_STRIDED | DTYPE_TEXT
    if rows is not None:
        d.rank, d.extents[0], d.extents[1] = 2, rows, cols
        return _In(ctypes.addressof(d), rows, cols, word, (d, buf), True, 2)
    d.rank, d.extents[0] = 1, n
    return _In(ctypes.addressof(d), n, 1, word, (d, buf), True, 1)


def _is_text_in(found):
    """Whether an argument's dtype word says texts: `_text_in`'s described ones or `_fixed_text_in`'s plain buffer."""
    return found.dtype & 255 == DTYPE_TEXT


def _frame_texts(y):
    """A pandas DataFrame of text columns (the labels of several outputs) as the one object array pandas lays it out as,
    or None for anything else."""
    if (_library_of(type(y)) or "").startswith("pandas") and getattr(y, "ndim", 0) == 2 and not all(
            _pandas_numeric(dtype) for dtype in y.dtypes):
        arr = y.to_numpy(dtype=object)
        if _is_text_labels(arr):
            return arr
    return None


def _y_in(y, what="y"):
    """ABI 14 (core-labels-out row 4): y AS THE CALLER HOLDS IT (passed with MOJOLEARN_CLASSES_GIVEN to a fit; a
    function's label array, `_function_array`): text labels as one TEXT buffer (`_text_in`), any other array its
    strided descriptor; the core decides labels / targets / as-given and every cast. (lane py-thin: `_labels_in`, its
    unread label-kind answer and LABELS_TEXT merged into this one reader.)

    A LIST or tuple (adapters-a-owed, decided: as scikit-learn reads it, through numpy's one layout): str labels by one
    join (the common path: no layout); any other list by its one numpy layout: a list numpy lays out as text (labels of
    mixed types, [1, "a"] -> '1' and 'a') is those text labels; one it lays out as objects ([None, 1]) goes value by
    value, the core refusing a value that is no str; a list of numbers is described. Without numpy the list is packed
    by array.array, and a list holding a str is text with its numbers written as numpy writes them (str())."""
    if isinstance(y, (list, tuple)):
        if y and issubclass(type(y[0]), str):
            try:
                return _text_in(y, "\0".join(y), what)  # str labels: one join
            except TypeError:
                pass  # (a value that is no str: the list's layout decides, below)
        if _np is None:
            import array
            try:
                packed = array.array("q", y)
            except TypeError:
                try:
                    packed = array.array("d", y)
                except TypeError:
                    # (reached only after both packings failed: a list of numbers pays nothing)
                    if not any(issubclass(type(v), str) for v in y):
                        raise
                    return _text_in([str(v) if id(type(v)) in _NUMBER_IDS else v for v in y], what=what)
            found = _array_in(packed, "y")
            found.copied = True
            return found
        # the list's one numpy layout, as `_array_in` makes it (its `with resident():` pin too)
        arr = _laid_out(y, "y")
        kind = arr.dtype.kind
        if arr.ndim == 1 and (kind in ("U", "S") or (kind == "O" and not (arr.size and isinstance(arr.flat[0],
                                                                                                _datetime.date)))):
            # (a list of dates is described below, as datetime64)
            return _text_in(y if kind == "O" else arr, what=what)
        if arr.ndim == 2 and kind in ("U", "S"):
            # rows of text labels (one label a step): rank 2, as a '<U' array of that shape goes
            return _text_in(arr, what=what)
        pins = getattr(_RESIDENT_LOCAL, "pins", None)
        if pins is not None:
            pins.append(y)
        return _laid_in(y, arr, "y")
    if _is_text_labels(y):
        return _text_in(y, what=what)
    arr = _frame_texts(y)
    if arr is not None:
        return _text_in(arr, what=what)
    # lane caps2-adapt (item 1): a pyarrow / Polars y as the table of its ARROW pieces (the core admits it)
    return _arrow_in(y, "y") or _array_in(y, "y")


# ---- outputs


# memoryview.cast cannot describe a zero extent. CPython copies the dimensions
# from a Py_buffer. Keep its empty storage and format strings alive for exported views.
_empty_array_byte = ctypes.c_char()
_empty_array_formats = {code: fmt.encode("ascii") for code, fmt in _FORMAT.items()}
_memoryview_from_buffer = ctypes.pythonapi.PyMemoryView_FromBuffer
_memoryview_from_buffer.argtypes = (POINTER(_BufferHold._PyBuffer),)
_memoryview_from_buffer.restype = ctypes.py_object


def _empty_array_view(code, shape):
    dimensions = (ctypes.c_ssize_t * len(shape))(*shape)
    descriptor = _BufferHold._PyBuffer(buf=ctypes.addressof(_empty_array_byte), itemsize=_ITEM[code],
                                       ndim=len(shape), format=_empty_array_formats[code], shape=dimensions)
    return _memoryview_from_buffer(byref(descriptor))


class Array:
    """A dense array the core wrote, returned when numpy is not installed: a buffer with `__array_interface__`
    (`numpy.asarray(a)` is a view, no copy), `shape`, `dtype`, `tolist()`, `tobytes()`, indexing through its
    memoryview, and (Python 3.12+) the buffer protocol.

    ``Array`` is a container, not a NumPy replacement: it has no arithmetic operators, no broadcasting and no fancy
    indexing. It is not an array-API namespace (it has no ``__array_namespace__``); it hands its memory, without a copy,
    to any library that reads DLPack (``torch.from_dlpack(a)``, ``numpy.from_dlpack(a)``) or Arrow (``pyarrow.array(a)``). :meth:`from_buffer`, :meth:`from_list`, :meth:`copy`, :meth:`astype`, :meth:`reshape`, :meth:`ravel`,
    the reductions :meth:`min`, :meth:`max`, :meth:`sum` and :meth:`argmax`, and :attr:`real` / :attr:`imag` let you
    build and inspect arrays without NumPy. Without NumPy a complex result is its (real, imaginary) pairs on a last
    axis of 2.

    Examples
    --------
    >>> from mojolearn import Array
    >>> a = Array.from_list([[1.0, 2.0], [3.0, 4.0]], "<f4")
    >>> a.shape, a.sum()
    ((2, 2), 10.0)
    """

    __slots__ = ("_buf", "_c", "_view", "shape", "typestr", "_bf16", "__weakref__")

    def __init__(self, buf, typestr="<f4", shape=None, _bf16=False):
        # lane final-adapt (del-py doubt): `_bf16` True only for an Array of the core's bfloat16 words (`_empty` of a
        # BF16 answer, and the copies / views / pickles of one); its typestr "<u2" is uint16's too, so the flag, not
        # the typestr, decides how `_strided_in` describes it: BF16 when set, uint16 (U16) otherwise
        self._bf16 = bool(_bf16)
        # buf: a bytearray of at least the array's bytes (one byte for an empty array), or (from_buffer / reshape) any
        # writable C-contiguous buffer it views; _c: a ctypes view of the same memory, whose address the core writes to
        if shape is None:
            # lane api-fix (api-parity2-a row 2): the old public form Array(shape, dtype="<f4"), a new zero-filled
            # C-order array of that shape (an int or a tuple of ints); the three-argument form above is the internal one
            shape = (buf,) if isinstance(buf, int) else tuple(buf)
            typestr = _array_typestr(typestr)
            if not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape):
                raise _value_error("Array: shape must be non-negative integers, got %r" % (shape,))
            buf = bytearray(max(_ITEM[_CODE_OF_TYPESTR[typestr]] * math.prod(shape), 1))
        raw = buf if type(buf) is bytearray else memoryview(buf).cast("B")
        self._buf = buf
        self._c = (ctypes.c_char * len(raw)).from_buffer(raw)
        self.typestr = typestr
        self.shape = tuple(shape)
        code = _CODE_OF_TYPESTR[typestr]
        count = math.prod(self.shape)
        self._view = (memoryview(raw)[:_ITEM[code] * count].cast(_FORMAT[code], self.shape) if count else
                      _empty_array_view(code, self.shape))

    # ---- construction and inspection without numpy (lane old-python-core r2 F3; the old package's
    # bindings/mojolearn/_array.py:175). Layout and small reductions over a returned array, for callers without numpy:
    # presentation of an array the core already wrote. Layout (copy, astype, reshape) is glue over the memoryview; the
    # reductions min / max / sum / argmax are the core's `array_reduce` (lane doors-device, P11).

    @classmethod
    def from_buffer(cls, obj):
        """An Array of a buffer-protocol object: a zero-copy view of a writable, C-contiguous buffer, else a C-order
        copy of it.

        A view keeps ``obj`` alive but does not own it; writes through the result reach ``obj``. A read-only,
        column-major or otherwise strided buffer is copied once into a new C-order Array (writes do not reach ``obj``).

        Parameters
        ----------
        obj : buffer-protocol object
            For example a NumPy array, ``array.array``, ``bytearray``, ``bytes`` or ``memoryview``.

        Returns
        -------
        Array

        Raises
        ------
        TypeError
            For an unsupported buffer format.
        """
        mv = memoryview(obj)
        fmt = mv.format.lstrip("@=<")
        typestr = _TYPESTR_OF_FORMAT.get((fmt, mv.itemsize))
        if typestr is None:
            raise _type_error("Array.from_buffer: unsupported buffer format %r (item size %d)" % (mv.format, mv.itemsize))
        if mv.nbytes == 0:
            return cls(bytearray(1), typestr, mv.shape)
        if mv.c_contiguous and not mv.readonly:
            return cls(obj, typestr, mv.shape)
        # thin-core audit (adapters-thin remainder 4): any other buffer is DESCRIBED (`_strided_in`) and copied once into
        # C order by the core (mojolearn_array_contiguous, core/array_contiguous.mojo); no stride is walked here
        desc = _strided_in(obj, "Array.from_buffer")
        buf = bytearray(mv.nbytes)
        dst = (ctypes.c_char * mv.nbytes).from_buffer(buf)
        rc = _array_contiguous(desc.addr, ctypes.addressof(dst), mv.nbytes)
        del desc, dst  # (the descriptor and its buffer hold kept alive through the call)
        if rc:
            _raise("array_contiguous", rc)
        return cls(buf, typestr, mv.shape)

    @classmethod
    def from_list(cls, nested, dtype="<f8"):
        """A new C-order Array from a (nested) list of Python numbers.

        The shape is inferred and must be rectangular. Floats converted to ``"<f4"`` round to nearest even. Floats are
        not converted to integer dtypes (an error is raised instead of truncating), and integers too large for the
        dtype raise an error rather than wrap.

        Parameters
        ----------
        nested : list
            Nested lists of numbers. A nested ``Array``, NumPy array or other integer / float buffer is taken as
            its row, with the same dtype rules.
        dtype : str, default "<f8"
            Element type: ``"<f4"``, ``"<f8"``, ``"<f2"``, ``"<i4"``, ``"<i8"``, ``"|i1"``, ``"<u4"``, ``"|u1"``.

        Returns
        -------
        Array
        """
        typestr = _array_typestr(dtype)
        counts, flat = _nest_levels(nested)
        # the leaves as C numbers, exact: int64 (or uint64) where every one is an int that fits it, else float64 (lane
        # w711: the shape, its refusal and the conversion to `typestr`, float16 included, are the core's one call)
        try:
            values, given = _array_mod.array("q", flat), DTYPE_I64
        except TypeError:
            values, given = _array_mod.array("d", flat), DTYPE_F64
        except OverflowError:  # (an int outside int64)
            try:
                values, given = _array_mod.array("Q", flat), _W["DTYPE_U64"]
            except (TypeError, OverflowError):
                if typestr[1] in "iu":
                    raise  # (Python's own refusal of an int no C integer holds, as NumPy's)
                values, given = _array_mod.array("d", flat), DTYPE_F64
        code = _CODE_OF_TYPESTR[typestr]
        n, depth = len(values), len(counts)
        buf = bytearray(max(n * _ITEM[code], 1))
        levels = (c_void_p * max(depth, 1))(*[c.buffer_info()[0] for c in counts])
        widths = (c_int64 * max(depth, 1))(*[len(c) for c in counts])
        shape = (c_int64 * max(depth, 1))()
        rc = _array_nested(depth, levels, widths, values.buffer_info()[0], n, given, code,
                           ctypes.addressof(ctypes.c_char.from_buffer(buf)), len(buf), shape)
        if rc:
            _raise("Array.from_list", rc)
        return cls(buf, typestr, tuple(shape[:depth]))

    def _flat_view(self):
        """The elements as a 1-D memoryview in storage (C) order, no copy."""
        return self._view.cast("B").cast(self._view.format)

    def copy(self):
        """A new Array with the same dtype, shape and values."""
        data = self._view.tobytes()
        return type(self)(bytearray(data) if data else bytearray(1), self.typestr, self.shape, self._bf16)

    def astype(self, dtype):
        """A converted copy (always a copy, even for the same dtype).

        Float to ``"<f4"`` rounds to nearest even; float to ``"<f8"`` and integers up to 2**53 to float are exact.
        Float to integer truncates toward zero, like NumPy; a value out of the integer dtype's range raises.

        Parameters
        ----------
        dtype : str
            Target element type.

        Returns
        -------
        Array
        """
        typestr = _array_typestr(dtype)
        if typestr == self.typestr:
            return self.copy()
        # glue (lane thin4-core, D1 h): the conversion is the core's `array_astype` (core/array_reduce.mojo
        # `array_astype_into`, the old method's semantics, across the host's cores); its answer is the new elements'
        # bytes, held here as the Array of the new dtype in this shape (no copy). Was this method's element loop.
        from ._generated_functions import _array_astype as array_astype
        raw = array_astype(self.ravel(), typestr)
        buf = raw._buf if isinstance(raw, Array) else raw
        return type(self)(buf if len(raw) else bytearray(1), typestr, self.shape)

    def reshape(self, *shape):
        """A view of the same memory with a new shape (one dimension may be ``-1``).

        Parameters
        ----------
        shape : int or tuple of int

        Returns
        -------
        Array
        """
        if len(shape) == 1 and not isinstance(shape[0], int):
            shape = tuple(shape[0])
        size = self.size
        known = 1
        free = [i for i, s in enumerate(shape) if s == -1]  # driver-loop: over the new shape's dimensions
        if len(free) > 1:
            raise _value_error("reshape: only one dimension may be -1")
        for i, s in enumerate(shape):  # driver-loop: over the new shape's dimensions
            if s != -1:
                if s < 0:
                    raise _value_error("reshape: negative dimension %d" % s)
                known *= s
        if free:
            if known == 0 or size % known:
                raise _value_error("reshape: cannot reshape an array of size %d into shape %r" % (size, shape))
            shape = shape[:free[0]] + (size // known,) + shape[free[0] + 1:]
        elif known != size:
            raise _value_error("reshape: cannot reshape an array of size %d into shape %r" % (size, shape))
        return type(self)(self._buf, self.typestr, shape, self._bf16)

    def ravel(self):
        """A 1-D view, same as ``reshape(-1)``."""
        return self.reshape(-1)

    # glue (lane doors-device, P11): the four reductions are the core's `array_reduce` (core/array_reduce.mojo), one
    # call each; nothing is computed here
    def min(self):
        """Smallest element, in storage order (the first of equal values); ValueError for an empty Array."""
        return _array_reduce(self, "min")

    def max(self):
        """Largest element, in storage order (the first of equal values); ValueError for an empty Array."""
        return _array_reduce(self, "max")

    def sum(self):
        """Sum of all elements: an exact ``int`` for integer dtypes, a float64 sum for float dtypes (blocks of 65536
        elements each summed in order, then the blocks in order)."""
        return _array_reduce(self, "sum")

    def argmax(self):
        """Flat (C-order) index of the first maximum; ValueError for an empty Array."""
        return _array_reduce(self, "argmax")

    @property
    def real(self):
        """The real parts: for a real Array, the Array itself."""
        return self

    @property
    def imag(self):
        """The imaginary parts: for a real Array, zeros of its dtype and shape."""
        # (the bfloat16 flag goes with the dtype: zeros of a bfloat16 Array are bfloat16 words, not uint16)
        return type(self)(bytearray(max(self._view.nbytes, 1)), self.typestr, self.shape, self._bf16)

    @property
    def address(self):
        return ctypes.addressof(self._c)

    @property
    def __array_interface__(self):
        return {"version": 3, "shape": self.shape, "typestr": self.typestr, "data": (self.address, False),
                "strides": None}

    def __buffer__(self, flags):  # PEP 688 (Python 3.12+)
        return self._view

    # lane interchange (capi mojolearn_dlpack_lend / mojolearn_arrow_lend): the Array handed to another library through
    # the standard protocols, over its own bytes (no copy): `torch.from_dlpack(a)`, `numpy.from_dlpack(a)`,
    # `jax.dlpack.from_dlpack(a)`, `pyarrow.array(a)`, `polars.Series(a)`. The core makes the managed tensor or the
    # Arrow structs (`_lent_capsule`); this Array is kept alive until the consumer releases them. Mojolearn is a
    # consumer of the array API standard, not a namespace provider: an Array has no `__array_namespace__`.

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        """This array as a DLPack capsule over its own memory (host memory: `stream` must be None)."""
        if stream is not None:
            raise _coded(BufferError, "an Array is host memory: stream must be None, got %r" % (stream,))
        if dl_device is not None and tuple(dl_device) != (1, 0):
            raise _coded(BufferError, "an Array is host memory (kDLCPU, 0); it is not exported to device %r" % (dl_device,))
        if copy:
            raise _coded(BufferError, "an Array is exported without a copy (copy=True is not served: copy it first)")
        versioned = max_version is not None and int(max_version[0]) >= 1
        return _lent_capsule(self, "dlpack", versioned)

    def __dlpack_device__(self):
        return (1, 0)  # kDLCPU, device 0

    def __arrow_c_array__(self, requested_schema=None):
        """(ArrowSchema capsule, ArrowArray capsule) over this array's memory: a primitive array (rank 0 / 1) or a
        fixed-size list of its rows (rank 2). `requested_schema` is not cast to (the consumer casts)."""
        return _lent_capsule(self, "arrow", False)

    def __arrow_c_schema__(self):
        return _lent_capsule(self, "arrow", False)[0]

    @property
    def dtype(self):
        return self.typestr

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        return math.prod(self.shape)

    # lane api-fix (api-parity2-a rows 3-6; the old _array.py:215-217, :533): the layout attributes an Array had. An
    # Array is always C order (the core writes C order; from_buffer copies any other into it)
    @property
    def itemsize(self):
        """Bytes per element."""
        return self._view.itemsize

    @property
    def nbytes(self):
        """Bytes of the elements (size * itemsize)."""
        return self.size * self._view.itemsize

    @property
    def strides(self):
        """Bytes to step in each dimension (C order)."""
        step = self._view.itemsize
        out = []
        for s in reversed(self.shape):  # driver-loop: over the dimensions
            out.append(step)
            step *= s
        return tuple(reversed(out))

    @property
    def order(self):
        """The memory order: always "C"."""
        return "C"

    @property
    def flags(self):
        """numpy's flags of the layout: C_CONTIGUOUS, F_CONTIGUOUS (also true when at most one dimension exceeds 1)
        and WRITEABLE."""
        return {"C_CONTIGUOUS": True, "F_CONTIGUOUS": sum(1 for s in self.shape if s > 1) <= 1,
                "WRITEABLE": not self._view.readonly}

    def __len__(self):
        return self.shape[0] if self.shape else 0

    def __bool__(self):
        """The truth of a one-element Array's element; any other size is ambiguous (ValueError), as the old Array's
        (lane api-fix, api-parity2-a row 7: old bindings/array_native_door.mojo `_bool`; without it Python took
        len() != 0, so Array([0.0]) was True)."""
        if self.size != 1:
            raise _value_error("mojolearn: the truth value of an Array with more than one element is ambiguous")
        return bool(self._flat_view()[0])

    def __getitem__(self, index):
        return self._view[index]

    def tolist(self):
        return self._view.tolist()

    def tobytes(self):
        return self._view.tobytes()

    def __eq__(self, other):
        if isinstance(other, Array):
            return (self.typestr == other.typestr and self._bf16 == other._bf16 and self.shape == other.shape
                    and self.tobytes() == other.tobytes())
        return NotImplemented

    __hash__ = None

    def __reduce__(self):
        return (_array_from_bytes, (self.tobytes(), self.typestr, self.shape, self._bf16))

    def __repr__(self):
        return "Array(%r, dtype=%r, shape=%r)" % (self.tolist(), self.typestr, self.shape)


_CODE_OF_TYPESTR = {v: k for k, v in _TYPESTR.items()}
# (buffer format, item size) -> typestr, for Array.from_buffer ('l' is 4 or 8 bytes by platform)
_TYPESTR_OF_FORMAT = {(_FORMAT[c], _ITEM[c]): _TYPESTR[c] for c in _FORMAT}
_TYPESTR_OF_FORMAT.update({("l", 8): _TYPESTR[DTYPE_I64], ("l", 4): _TYPESTR[DTYPE_I32]})
# the dtype spellings Array.from_list / astype take: a typestr, numpy's name, or its short code
_ARRAY_DTYPES = {"float32": "<f4", "float64": "<f8", "float16": "<f2", "int32": "<i4", "int64": "<i8", "int8": "|i1",
                 "uint32": "<u4", "uint8": "|u1", "f4": "<f4", "f8": "<f8", "f2": "<f2", "i4": "<i4", "i8": "<i8",
                 "i1": "|i1", "u4": "<u4", "u1": "|u1", "<i1": "|i1", "<u1": "|u1"}


class resident:
    """``with mojolearn.resident():`` keeps the large inputs (X, y, sample weights) of this thread's GPU calls on
    the device for the block: each input array is uploaded once and read there by every later call of the block.
    Do not write into an array you have already passed inside the block (as with the earlier package's block);
    every array passed in the block is kept referenced until the block ends. Nested blocks share the outermost one.
    On the CPU library it keeps nothing.

    Parameters
    ----------
    min_words : int, default=65536
        Inputs smaller than this many 4-byte elements are not kept on the device.
    """

    # glue (lane doors-device, P1): the core's resident_open / resident_close / resident_stats
    # (core/resident_scope.mojo), the old package's `mojolearn._arena_io.resident` as a Python context manager.
    # doors-device-audit: the outermost block of a thread holds the references of every array argument of the block
    # (`_array_in`: the old block's pin, core/resident_scope.mojo THE IDENTITY RULE) and drops them after the close
    __slots__ = ("min_words", "_scope", "_outer")

    def __init__(self, min_words=65536):
        self.min_words = min_words
        self._scope = None
        self._outer = False

    def __enter__(self):
        from ._generated_functions import _resident_open as resident_open
        self._scope = resident_open(self.min_words)
        if getattr(_RESIDENT_LOCAL, "pins", None) is None:
            _RESIDENT_LOCAL.pins = []
            self._outer = True
        return self

    def __exit__(self, *exc):
        from ._generated_functions import _resident_close as resident_close
        scope, self._scope = self._scope, None
        try:
            if scope is not None:
                resident_close(scope)
        finally:
            if self._outer:
                self._outer = False
                _RESIDENT_LOCAL.pins = None
        return False

    def stats(self):
        """{family: [uploads, hits]} of this block's scope (or of this thread's open scope), or None."""
        from ._generated_functions import resident_stats
        return resident_stats(-1 if self._scope is None else self._scope)


#: the calling thread's `resident()` pins (a list while the thread's outermost block is open, else unset / None)
_RESIDENT_LOCAL = threading.local()


def _array_reduce(a, what):
    # glue (lane doors-device, P11): the generated `array_reduce` (core/schema/functions/runtime.json), imported at the
    # first reduction (the generated functions import this module)
    from ._generated_functions import _array_reduce as array_reduce
    return array_reduce(a, what)


def _array_typestr(dtype):
    """A dtype spelling -> the Array typestr (refused in words when it is not one Array stores)."""
    typestr = _ARRAY_DTYPES.get(dtype, dtype) if isinstance(dtype, str) else getattr(dtype, "str", None)
    code = _CODE_OF_TYPESTR.get(typestr)
    if code is None or code not in _FORMAT or code == DTYPE_BF16:
        raise _type_error("Array: unsupported dtype %r (one of '<f4', '<f8', '<f2', '<i4', '<i8', '|i1', '<u4', '|u1')"
                        % (dtype,))
    return typestr


def _as_row(v):
    """A nested item of `Array.from_list` as Python's values: an Array, a NumPy array, a memoryview, an
    array.array or bytes (any integer / float buffer) is its list (`tolist`, exact Python numbers, so the core's
    rules still refuse a float for an integer dtype and an integer out of range); a list, a tuple or a number stays
    as it is (2026-12-16, lane w407a: `Array.from_list([tok.encode(text)], "<i4")`)."""
    if isinstance(v, (list, tuple, int, float, str)):
        return v
    if isinstance(v, (bytes, bytearray)):
        return list(v)
    tolist = getattr(v, "tolist", None)
    return tolist() if tolist is not None else v


def _is_row_type(t):
    """Whether a nested item of type `t` is a row (a list, a tuple, or what `_as_row` reads as one), not a number."""
    return issubclass(t, (list, tuple, bytes, bytearray)) or (
        hasattr(t, "tolist") and not (_np is not None and issubclass(t, _np.generic)))


def _nest_levels(nested):
    """A nest of lists / tuples / arrays read out for mojolearn_array_nested: (per nesting level, the item count of
    every list there as int64, -1 for a value that is no list among lists; the leaves in reading order). Reading
    Python's objects only: the shape, whether it is rectangular and every conversion are the core's (lane w711; was
    `_nested_shape` and `_pack_values`). Each level is told rows from numbers by the set of its types (one C-level
    pass), so a level of numbers costs no Python frame per number."""
    counts = []
    level = [nested]
    while any(map(_is_row_type, set(map(type, level)))):  # driver-loop: over the nesting depth
        rows = [_as_row(v) for v in level]
        sizes = _array_mod.array("q", [len(v) if isinstance(v, (list, tuple)) else -1 for v in rows])
        if max(sizes) < 0:
            return counts, rows  # (0-d arrays: each its number)
        counts.append(sizes)
        level = list(itertools.chain.from_iterable(v for v in rows if isinstance(v, (list, tuple))))
    return counts, level


def _array_from_bytes(data, typestr, shape, bf16=False):
    return Array(bytearray(data) if data else bytearray(1), typestr, shape, bf16)


def _rows_part(a, at, count):
    """Rows [at, at + count) of an answer array, a view (numpy's slice, or an Array over the same bytes)."""
    if not isinstance(a, Array):
        return a[at:at + count]
    row = a._view.nbytes // a.shape[0] if a.shape and a.shape[0] else 0
    part = memoryview(a._buf).cast("B")[at * row:(at + count) * row]
    return Array(part if part.nbytes else bytearray(1), a.typestr, (count,) + a.shape[1:], a._bf16)


def _steps_answer(chunk, start, count, depth, index_at, values_at):
    """python_answer "steps" (lane old-python-core r2 F3; the old package's TokenBatches.prefetch,
    bindings/mojolearn/lm_corpus.py:271 and bindings/lm_corpus_public_native_door.mojo `_prefetch`): Python's lazy
    iterator of (step, item) over the core's answer. `chunk(start, n)` is the method's own call for n steps (the core
    makes and checks them); the arguments are refused here, at the call (one call for no steps), and each later batch
    is made when the consumer reaches it, `depth` steps per core call."""
    chunk(start, 0)
    return _steps_iter(chunk, start, count, depth, index_at, values_at)


def _steps_iter(chunk, start, count, depth, index_at, values_at):
    at, stop = start, start + count
    while at < stop:  # driver-loop: over the chunks of `depth` steps the consumer reaches
        n = min(depth, stop - at)
        try:
            answer = chunk(at, n)
        except Exception:
            if n == 1:
                raise
            answer = None
        if answer is None:
            # a refused chunk is made again one step at a time, so every earlier step is yielded and the error is
            # raised at its own step, before any later one is made (the failure path only)
            for s in range(at, at + n):  # driver-loop: over the refused chunk's steps
                one = chunk(s, 1)
                yield int(one[index_at][0]), one[values_at]
        else:
            steps_out, items = answer[index_at], answer[values_at]
            rows = len(items) // n
            for k in range(n):  # driver-loop: over the chunk's steps
                yield int(steps_out[k]), _rows_part(items, k * rows, rows)
        at += n


def _empty(code, shape):
    """(the language array, its address): numpy.empty when numpy is importable (no fill), else an Array over a
    bytearray (zero-filled by Python). A code with MOJOLEARN_LAYOUT_COLUMN_MAJOR (order='F', asked with NumPy only) is a
    column-major array of its dtype."""
    order = "C"
    if code & LAYOUT_COLUMN_MAJOR and code > 0:
        order = "F"
        code -= LAYOUT_COLUMN_MAJOR
    if code == DTYPE_DATETIME_NS:
        code = DTYPE_I64  # nanoseconds as int64 words (numpy: viewed as datetime64[ns] by the caller of _empty)
    bf16 = code == DTYPE_BF16  # (the Array's own dtype word: bfloat16 words, never a uint16 answer)
    if code == _W["DTYPE_U16"]:
        code = DTYPE_BF16  # uint16 labels (lane doors-data D1): the same "<u2" words
    if code == DTYPE_TEXT or code not in _TYPESTR:
        code = DTYPE_F64
    if _np is not None:
        out = _np.empty(shape, dtype=_TYPESTR[code], order=order)
        return out, out.__array_interface__["data"][0]
    n = _ITEM[code] * math.prod(shape)
    if code in (DTYPE_C64, DTYPE_C128):
        # no complex memoryview format: the (re, im) parts as a last axis of 2 (the same bytes)
        out = Array(bytearray(max(n, 1)), _TYPESTR[DTYPE_F32 if code == DTYPE_C64 else DTYPE_F64], tuple(shape) + (2,))
        return out, out.address
    out = Array(bytearray(max(n, 1)), _TYPESTR[code], shape, bf16)
    return out, out.address


def _texts_of(buf):
    """NUL-ended UTF-8 values -> a list of str (one split). A missing text (capi/mojolearn_core.h MOJOLEARN_TEXT_NA, the
    lone byte 255: an encoder's missing category) is None; the strict decode of every other answer finds none."""
    try:
        return buf.decode("utf-8").split("\0")[:-1]
    except UnicodeDecodeError:
        return [None if v == b"\xff" else v.decode("utf-8") for v in buf.split(b"\0")[:-1]]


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

    def lend(self):
        """Mark every ARRAY value LENT (ABI 11, decision (q): MOJOLEARN_VALUE_LENT or-ed into its kind), a dense one and a
        DESCRIBED one (MOJOLEARN_VALUE_STRIDED) alike. Only for a constructor's or set_params' values, whose buffers the
        estimator then holds beside its handle (`_held`, `_adopt`). Lane adapters-thin (row 9): THE CORE ALONE DECIDES
        view or copy (its size rule, its "keep": false params, a float32 NN-block state read in place): no size test and
        no list of lent params here (capi/mojolearn_core.h beside MOJOLEARN_VALUE_LENT)."""
        array = _VALUE["array"]
        strided = array | VALUE_STRIDED
        self.kinds = [k | VALUE_LENT if k == array or k == strided else k for k in self.kinds]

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
# (Deleted, lane adopt-py (core-forms B4): `_ITEM_KINDS`, the value kinds get_param answered by their elements; read
# only by `_core_param`'s per-kind decode, which the get_params RESULT replaced), and `_NUMBER_ITEM_KINDS`, the kinds
# whose elements were doubles (read only by `_core_param_items`, deleted)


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


# EXACT-TYPE ADMISSION (AGENTS.md "No calls back into Python": exact-type admission at the boundary; lane fix-py,
# round5 test_boundary_parameter_admission / test_boundary_hooks_refused: 100 failures). A scalar value is admitted by
# the IDENTITY of its type, read with type(), never isinstance(): isinstance() falls back to the object's `__class__`
# (a Python property a caller may define), and a subclass of int / float / str carries Python hooks (__int__,
# __index__, __float__, __eq__, __hash__, ...) the core's conversion would never run but the adapter's would. The
# admitted types are Python's own and NumPy's scalar types; their ids are read once at import, and one membership
# test of an int id (no hash or comparison of a caller's type) decides. A subclass is refused in words
# (`_refuse_type`). (Was isinstance() here, which admitted int / float / str subclasses and read `__class__`.)
def _type_ids(*types):
    return frozenset(id(t) for t in types if t is not None)


def _np_types(*names):
    return tuple(getattr(_np, n, None) for n in names) if _np is not None else ()


_BOOL_IDS = _type_ids(bool, *_np_types("bool_"))
_INT_IDS = _type_ids(int, *_np_types("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
                                     "intc", "uintc", "intp", "uintp", "longlong", "ulonglong", "byte", "ubyte",
                                     "short", "ushort"))
_REAL_IDS = _type_ids(float, *_np_types("float16", "float32", "float64", "longdouble"))
_COMPLEX_IDS = _type_ids(complex, *_np_types("complex64", "complex128"))
_STR_IDS = _type_ids(str, *_np_types("str_"))
#: audit adopt-py: NumPy's bytes_ scalar, a plain value read as the text its bytes hold (`_pack`)
_NP_BYTES_IDS = _type_ids(*_np_types("bytes_"))
#: fix-py audit: the items an object array of texts may hold, each written as the text it was before by C's own str()
#: (a str, a number, a bool, None); an item of any other type is a caller's object whose __str__ is never run
_PLAIN_TEXT_IDS = _STR_IDS | _INT_IDS | _REAL_IDS | _BOOL_IDS | _type_ids(type(None))
#: adapters-a-owed: the numbers numpy writes as text in a list of mixed types (`_y_in` without numpy writes them so)
_NUMBER_IDS = _INT_IDS | _REAL_IDS | _BOOL_IDS
#: Exact built-in mappings and iterables admitted as arrays without calling user iteration hooks.
_COLLECTIONS = __import__("collections")
_DICT_IDS = _type_ids(dict, _COLLECTIONS.OrderedDict, _COLLECTIONS.defaultdict)
_LISTED_IDS = _DICT_IDS | _type_ids(range, type(iter([])), type(iter(())), type(iter(range(0))), type(reversed([])))
_NDARRAY = _np.ndarray if _np is not None else None
_ARRAY_ARRAY = __import__("array").array  # (fix-py audit: `_tree_lists` reads an array.array by its exact type)
#: the type's own name, read through type's slot (a metaclass property `__name__` is a Python hook: never run)
_TYPE_NAME = type.__dict__["__name__"].__get__
#: fix-py audit (EXACT-TYPE ADMISSION, every branch of `_pack`): a class's MRO and its own namespace read through
#: type's slots, so a lookup on a caller's class never runs a metaclass `__getattr__` / property
_TYPE_MRO = type.__dict__["__mro__"].__get__
_TYPE_DICT = type.__dict__["__dict__"].__get__


def _type_lookup(t, name):
    """The attribute `name` as class `t` defines or inherits it (its MRO's namespaces, read through type's slots), or
    None. Nothing of the class runs: no metaclass hook, no descriptor `__get__`."""
    for c in _TYPE_MRO(t):  # small-loop(the classes of one value's MRO)
        d = _TYPE_DICT(c)
        if name in d:
            return d[name]
    return None


_TYPE_MODULE = type.__dict__["__module__"].__get__


_TYPE_QUALNAME = type.__dict__["__qualname__"].__get__
#: a module's namespace read through the module type's own slot (audit w481a): a module subclass's __getattribute__
#: never runs
_MODULE_DICT = types.ModuleType.__dict__["__dict__"].__get__
#: lane owed-py: {class: the array library it IS one of the own classes of, or None}, decided once per class
_LIBRARY_OF = {}


def _library_of(t):
    """The array library (`_ARRAY_LIBRARIES`' root name) whose OWN class `t` is, else None. Lane owed-py (audit fix-py:
    a class's declared module was trusted, so a caller's class posing as "pandas" had its `__array__` run by numpy):
    EXACT TYPE IDENTITY: the class its declared module (already imported: `sys.modules`, never imported here) holds
    under its declared qualified name must BE `t`. The module, the name and the namespaces are read through type's and
    the module's own slots (no metaclass or module hook of the caller's runs). Decided once per class (a dict lookup
    after the first object of a class)."""
    found = _LIBRARY_OF.get(t, _NO_LIBRARY)
    if found is not _NO_LIBRARY:
        return found
    root = None
    m = _TYPE_MODULE(t)
    q = _TYPE_QUALNAME(t)
    if type(m) is str and type(q) is str and m.split(".")[0] in _ARRAY_LIBRARIES:
        modules = sys.modules
        holder = modules.get(m) if type(modules) is dict else None
        # (audit w481a: a module SUBCLASS is read too, through the module type's own __dict__ slot (`_MODULE_DICT`),
        # so no __getattribute__ of the subclass runs; was refused outright (w481), which left a library whose module
        # sys.modules holds as a subclass (importlib's _LazyModule before its first read, a wrapper module) with its
        # arrays unrecognised. A plain module answers exactly as before.)
        plain = type(holder) is types.ModuleType
        if not plain and not issubclass(type(holder), types.ModuleType):
            # lane w481 (w482's edit B): a missing module is undecided and NOT cached, so the library's own class is
            # recognised once its module is there; was a cached None for the real class. Only such a class pays (a few
            # dict reads per call)
            return None
        for part in q.split("."):  # small-loop(the parts of one class's qualified name)
            th = type(holder)
            if th is types.ModuleType or issubclass(th, types.ModuleType):
                found_dict = _MODULE_DICT(holder)
                holder = found_dict.get(part) if type(found_dict) is dict else None
            elif issubclass(th, type):  # (type(holder): never the object's own __class__ hook)
                holder = _TYPE_DICT(holder).get(part)
            else:
                holder = None
        if holder is t:
            root = m.split(".")[0]
        elif not plain:
            # a module subclass that does not hold `t` (a replaced namespace): undecided, NOT cached (w482's edit B),
            # so the real class is recognised once the library's own module is back
            return None
    _LIBRARY_OF[t] = root
    return root


_NO_LIBRARY = object()


def _library_array(t):
    """fix-py audit: whether class `t` is one of an array library's own classes other than NumPy's and this package's
    (`_ARRAY_LIBRARIES`: pandas, polars, pyarrow, torch, ...), by exact type identity (`_library_of`, lane owed-py; was
    its declared module string). False without NumPy (nothing would lay it out)."""
    if _np is None:
        return False
    root = _library_of(t)
    return root is not None and root != "numpy" and root != "mojolearn_capi"


def _as_base_array(x, t):
    """fix-py audit: a NumPy ndarray SUBCLASS (a matrix, a masked array, a caller's subclass) as the base ndarray it
    holds, by ndarray's own C view (no subclass hook runs: `__array_finalize__`, a `dtype` / `__array_interface__`
    override); any other value as it is. One subclass test per value."""
    if _NDARRAY is not None and t is not _NDARRAY and issubclass(t, _NDARRAY):
        return _NDARRAY.view(x, _NDARRAY), _NDARRAY
    return x, t


def _is_bool(x):
    return id(type(x)) in _BOOL_IDS


def _is_int(x):
    return id(type(x)) in _INT_IDS


def _is_real(x):
    return id(type(x)) in _REAL_IDS


def _is_str(x):
    return id(type(x)) in _STR_IDS


def _is_seq(x):
    """A list or tuple by its type (a subclass too: its items are read through list's / tuple's own slots by
    `_plain_seq`, never its Python __iter__ / __len__ / __getitem__)."""
    return issubclass(type(x), (list, tuple))


def _plain_seq(x):
    """`x` (a list or tuple, `_is_seq`) as the plain list / tuple of its items, read through the base type's own
    iterator (a subclass's Python hooks are never run); the object itself when it is already plain."""
    t = type(x)
    if t is list or t is tuple:
        return x
    return list(list.__iter__(x)) if issubclass(t, list) else tuple(tuple.__iter__(x))


#: lane fix-py (capi/mojolearn_core.h MOJOLEARN_VALUE_OBJECT): an object that is no value the core reads
_OBJECT_KIND = _K.VALUE_KINDS.get("object", 18)


def _type_words(t):
    """The description of an object's type for MOJOLEARN_VALUE_OBJECT ("<Seed object, a subclass of int>"): its name
    read through type's own slot, never the object's repr or a metaclass property."""
    for base in (bool, int, float, str, bytes):
        if t is not base and issubclass(t, base):
            return "<%s object, a subclass of %s>" % (_TYPE_NAME(t), _TYPE_NAME(base))
    return "<%s object>" % _TYPE_NAME(t)


def _push_object(named, key, t):
    """An object of no type the core reads, sent as MOJOLEARN_VALUE_OBJECT with its type's description: the core
    refuses it at the parameter's own stage, in order with every other refusal (an unknown name first, an earlier
    stage's refusal first), as a TypeError naming the parameter. None of its Python code runs. Lane fix-py (round5
    test_kmeans_an_earlier_refusal_precedes_a_later_hooked_parameter 9, test_parameters' unknown name first)."""
    text = _type_words(t).replace("\0", "").encode("utf-8", "replace")
    named.keep.append(text)
    named.push(key, _OBJECT_KIND, text=text)


def _refuse_type(key, t):
    """The refusal of a value whose type is a subclass of a type the core takes (its Python hooks never run), where no
    named value can carry it (a node of a nested value)."""
    for base, plain in ((bool, "bool"), (int, "int"), (float, "float"), (str, "str"), (bytes, "bytes")):
        if t is not base and issubclass(t, base):
            raise _type_error("%s: a value of type %s (a subclass of %s) is not read: the core takes a plain %s, and a "
                            "subclass's Python hooks are never run; pass %s(value)"
                            % (key, _TYPE_NAME(t), plain, plain, plain))
    raise _type_error("%s: a %s is not a value the core takes (a number, a str, a bool, None, a tuple or list of numbers "
                    "or of str, an array, a dict of numbers, an estimator, or a list of estimators)"
                    % (key, _TYPE_NAME(t)))


def _doubles(named, values):
    """values (a sequence of numbers) as a float64 C array kept alive in `named`: its address."""
    arr = (c_double * len(values))(*values)
    named.keep.append(arr)
    return ctypes.addressof(arr)


def _estimator_list(x):
    """(items, names or None) when x is a list / tuple of estimators (plain, or (name, estimator) pairs; 'drop' /
    'passthrough' where the parameter takes them), else None. A plain list counts as estimators only when one item IS
    one; (name, item) pairs count whenever every item is an estimator or one of those words, all 'drop' included
    (scikit-learn's Voting / Stacking answer their own "All estimators are dropped" words for that, the core's too)."""
    # (lane fix-py: every test by type(), EXACT-TYPE ADMISSION: an item's `__class__` / `__eq__` never runs)
    if not _is_seq(x) or not x:
        return None
    named = all(type(e) is tuple and len(e) == 2 and type(e[0]) is str for e in x)
    items = [e[1] for e in x] if named else list(x)
    if not named and not any(issubclass(type(e), _Estimator) for e in items):
        return None
    if not all(issubclass(type(e), _Estimator) or (type(e) is str and e in ("drop", "passthrough")) for e in items):
        return None
    return items, ([e[0] for e in x] if named else None)


def _column_value(named, key, data, offsets, width, count, keep):
    """ONE TEXT COLUMN value (ABI 16, MOJOLEARN_VALUE_TEXT_COLUMN; lane w663, task L2): `data` the address (or bytes) of
    the values' UTF-8 bytes back to back, `offsets` the address of their count + 1 offsets of `width` bytes (4 / 8),
    `keep` what holds both alive for the call. Layout only: the core admits it (offsets, UTF-8) and reads it."""
    named.keep.append(keep)
    named.push(key, _VALUE["text_column"], number=float(width), integer=count, text=data, tuple_addr=offsets)


def _str_join(items):
    """`items` joined when every one is a str (a str subclass and NumPy's str_ included: join reads each item's own
    characters and runs none of its methods), else None. THE TYPE TEST OF A LIST OF TEXTS (lane w663a; was a Python
    generator over every item, `all(id(type(e)) in _STR_IDS ...)`, then a list comprehension making each an exact str):
    str.join checks each item's type in C as it sizes the result and raises TypeError at the first item that is not a
    str, so a list of numbers fails at its first item and a list of str pays the join `_texts_value` needs anyway."""
    try:
        return "".join(items)
    except TypeError:
        return None


def _texts_value(named, key, items, joined=None):
    """A list of str as ONE TEXT COLUMN (lane w663, task L2; was MOJOLEARN_VALUE_TEXTS, each item NUL-ended, after a scan
    of every item for a NUL, and a list holding one sent as a TREE): the items' UTF-8 bytes back to back and each one's
    byte length (MOJOLEARN_TEXT_COLUMN_LENGTHS: the offsets are the core's one running sum, lane w711; was
    `itertools.accumulate` here), read out of Python's str objects in C-level passes with no Python frame per item: an
    all-ASCII list is ONE join (`joined`, when the caller's type test `_str_join` made it) and one encode; any other list
    one `map(str.encode, ...)` and one join of the bytes. A NUL is an ordinary byte. Cost per list: two C passes over its
    bytes, two allocations (the bytes and the lengths) plus, for a non-ASCII list, one bytes object per item (Python's
    own encode)."""
    if joined is None:
        joined = "".join(items)
    if joined.isascii():
        data = joined.encode("ascii")
        lengths = map(str.__len__, items)  # (str's own length, never a subclass's __len__: nothing of a caller runs)
    else:
        encoded = list(map(str.encode, items))
        data = b"".join(encoded)
        lengths = map(len, encoded)
    lengths = _array_mod.array("q", lengths)
    _column_value(named, key, data, lengths.buffer_info()[0], _TEXT_LENGTHS, len(items), (data, lengths))


def _numpy_texts_value(named, key, x):
    """A NumPy array of str (U, S or NumPy 2's StringDType, T) as ONE TEXT COLUMN (lane w663, task L2: was `.tolist()`
    into a list of str, one Python object per value). U and S are DESCRIBED, their own cells by address
    (MOJOLEARN_TEXT_COLUMN_FIXED: the core encodes them and makes the offsets in one call, lane w711; was four NumPy
    passes here, encode, lengths, running sum and gather, with padded temporaries). T (StringDType) has no fixed width
    and no public layout: `.tolist()` (one str per value, made in C) and `_texts_value` (lane w663a)."""
    flat = x.reshape(-1)
    if flat.dtype.kind == "T":
        _texts_value(named, key, flat.tolist())
        return
    held = []
    cells = _fixed_piece(flat, 0, held)
    _column_value(named, key, None, ctypes.addressof(cells), _TEXT_FIXED_CELLS, int(flat.shape[0]), (cells, held))


def _arrow_texts_value(named, key, x):
    """A pyarrow string / large_string array (or a ChunkedArray of them) with no null as ONE TEXT COLUMN, ZERO COPY
    (lane w663, task L2): Arrow's layout IS the column's (its int32 / int64 offsets, its bytes), so its own two buffers
    are lent by address, the array's slice offset applied to the offsets' address (a sliced array's first offset is
    not 0; the core takes any first offset). A ChunkedArray of one chunk lends that chunk; of several, pyarrow's own
    `combine_chunks` makes ONE array first (one copy of the bytes, in C: the column is one block). pyarrow is never
    imported here (no dependency): the array is recognised by its exact type in the pyarrow module already loaded. A
    null is no text and the column has no validity bitmap: such an array is not sent as a column (False), so it reaches
    the core as the object it is and is refused there, naming the parameter. True when sent; False when `x` is no such
    array (the caller's other branches read it)."""
    pa = sys.modules.get("pyarrow")
    if pa is None:
        return False
    t = type(x)
    held = x
    if t is pa.ChunkedArray:
        if x.num_chunks == 1:
            x = x.chunk(0)
        elif pa.types.is_string(x.type) or pa.types.is_large_string(x.type):
            x = x.combine_chunks()  # (lane w663a: several chunks, one copy into one block; was refused as an object)
        else:
            return False
        t = type(x)
    if t is pa.StringArray:
        width = 4
    elif t is pa.LargeStringArray:
        width = 8
    else:
        return False
    if x.null_count:
        return False
    count = len(x)
    if count == 0:
        _texts_value(named, key, ())  # (an empty array may have no buffers at all: the empty column, one offset)
        return True
    buffers = x.buffers()
    offsets, data = buffers[1], buffers[2]
    # (an array of empty values may have no data buffer: any real address, no byte of it is read)
    _column_value(named, key, data.address if data is not None else offsets.address,
                  offsets.address + width * x.offset, width, count, (held, x, offsets, data))
    return True


def _array_value(named, key, kind, x):
    """THE ONE ARRAY VALUE: an INTEGERS (exact int64; | MOJOLEARN_VALUE_BOOLS a boolean mask), DATETIMES (any unit) or
    ARRAY (float64, any rank) value as its strided descriptor with MOJOLEARN_VALUE_STRIDED: the core admits it in the
    kind and converts once (a vector where the param takes a list). Nothing is copied here. (lane py-thin, core10 M3:
    `_integers_value`, `_push_array_value`, `_datetimes_value` and `_pack_array`'s dense branch merged into this.)"""
    found = _array_in(x, key.decode(), False)  # (lane w691: a named value takes no DLPack tensor: laid out)
    named.keep.append(found.keep)
    vector = found.ndim == 1
    named.push(key, kind | VALUE_STRIDED, number=0.0 if vector else float(found.cols),
               integer=found.rows * (1 if vector else found.cols), tuple_addr=found.addr)


def _bools_mask_value(named, key, x):
    """Lane wiring-rows (the manifest's "bools_mask": TotalCountNormalizer's columns, a boolean mask or integer column
    indices): a bool array or list of bools as INTEGERS | MOJOLEARN_VALUE_BOOLS, an integer array or list of ints as
    INTEGERS (exact). The core reads which it is and refuses any other in its words (a float array stays the ARRAY it
    is). True when sent here. One NumPy conversion of the value, nothing per element in Python."""
    # (fix-py audit, EXACT-TYPE ADMISSION: an ndarray (`_pack` made a subclass its base), or a list / tuple whose items
    # are all exact bools / ints, read through the base type's slots; numpy.asarray of a caller's object or of a list
    # holding one ran its `__array__` / `__len__` / `__index__`. Was hasattr(__array_interface__) / isinstance())
    if _np is None:
        return False
    if type(x) is not _NDARRAY:
        if not _is_seq(x):
            return False
        x = _plain_seq(x)
        if not x or not all(id(type(e)) in _BOOL_IDS or id(type(e)) in _INT_IDS for e in x):  # small-loop(a mask)
            return False
    # lane adopt-py (core-forms B5): the array goes as it is, DESCRIBED and UNTYPED (MOJOLEARN_VALUE_NUMBERS |
    # _STRIDED | _UNTYPED): the core reads it by the parameter's stated type (a bool array a mask, INTEGERS | BOOLS; an
    # integer array indices, INTEGERS; a real array stays the ARRAY its hook refuses in the old package's words). Was
    # this adapter's choice by the array's dtype kind (bool / integer / other)
    _array_value(named, key, _VALUE["tuple"] | VALUE_UNTYPED, _np.asarray(x))
    return True


def _pack(named, key, x, vtype):
    """Lay out one Python value for its parameter. Admission metadata controls materialization at the boundary:
    an array library may copy or transfer a column; listing an iterator consumes it; a mapping passed as an array
    needs only its keys. Mask lists retain exact integers via a described array, while ordinary numeric lists
    retain their NUMBERS layout. The core decodes the admitted value. Use exact types here to avoid caller hooks."""
    t = type(x)
    if t is _Tree:
        # lane adapters-thin (row 6): a TREE already laid out (digest's value, `_digest_tree`), sent as it is
        return _push_tree(named, key, x.words, x.numbers, x.texts)
    if t is bytes or t is bytearray:
        # lane integ2 (lm2b GEN 4): one byte string a parameter takes as bytes (from_checkpoint_bytes' encoded): ONE
        # BYTES value of one item, its bytes as they are. Lane core-asks (item 2 a): sent UNTYPED for EVERY parameter
        # (was: only where this adapter read "bytes" in the parameter's type; its byte values where it read "array";
        # else the object): the core reads it by the parameter's stated type, the same three readings
        # A single string needs neither a list nor a join. Keep a mutable source's snapshot for this call.
        data = x if t is bytes else bytes(x)
        length = c_int64(len(data))
        named.keep.append((data, length))
        named.push(key, _BYTES_KIND | VALUE_UNTYPED, number=float(t is bytearray), integer=1,
                   text=data or b"\0", handles_addr=ctypes.addressof(length))
        return named
    if t is types.FunctionType and type(x.__module__) is str and x.__module__.split(".")[0] in ("mojolearn",
                                                                                              "mojolearn_capi"):
        # lane parity-wiring (the manifest's "callable_by_name": SelectKBest(f_classif), make_scorer(fn)): one of this
        # package's functions is sent with its NAME, a spelling the core reads; any other callable stays a CALLABLE the
        # core refuses in its words. (fix-py audit: only a plain Python function, whose `__module__` and `__name__` are
        # its own C members; getattr() on any other callable ran its `__getattr__` / property.) Lane core-asks (item 2
        # b): for EVERY parameter, the CALLABLE it is (its repr) UNTYPED with its name; the core takes the name where
        # the parameter is "callable_by_name" (was this adapter's read of the parameter's type)
        return _push_named(named, key, _CALLABLE_KIND, repr(x), types.FunctionType.__dict__["__name__"].__get__(x),
                           False)
    if issubclass(t, type) or (_np is not None and issubclass(t, _np.dtype)):
        # (fix-py audit: a NumPy dtype by its type, never by a class's name: a caller's class named "dtype" had its
        # __str__ run)
        # lane parity-wiring ("type_as_name": contingency_matrix(dtype=np.float32), PhenoGraph partition_type): a class
        # or numpy dtype with the text of its name, as origin/main read it (`__name__`, else str()). (lane fix-py: a
        # class's name is read through type's own slot: a metaclass's `__name__` property never runs.) Lane core-asks
        # (item 2 b): for EVERY parameter, a class as the CALLABLE it is (type's repr) and a dtype as the OBJECT it is
        # (its type words), UNTYPED with the name; the core takes the name where the parameter is "type_as_name"
        if issubclass(t, type):
            return _push_named(named, key, _CALLABLE_KIND, type.__repr__(x), _TYPE_NAME(x), True)
        return _push_named(named, key, _OBJECT_KIND, _type_words(t), str(x), True)
    x, t = _as_base_array(x, t)  # (fix-py audit: an ndarray subclass as its base array, no subclass hook)
    if vtype and t is not _NDARRAY and _library_array(t) and "array" in str(vtype).split("|"):
        # fix-py audit (test_boundary_value_forms test_preference_pandas_forms / _arrow_numeric_encodings: the old door
        # read a pandas / Arrow column given to a parameter that takes an array): an array of a known array library
        # (`_ARRAY_LIBRARIES`: its own conversion is library code, never a caller's hook) is laid out once by
        # numpy.asarray, as X is (`_laid_out`); then read as any ndarray. One module read per such value
        x = _np.asarray(x)
        t = _NDARRAY
    if t is _NDARRAY and x.ndim == 0:
        # lane fix-py (round5 test_boundary_parameter_admission "a zero-dimensional array answers as the plain value",
        # 11; test_boundary_value_forms): a 0-d NumPy array is the container of ONE value: that value, read by NumPy's
        # own item() (a number, a str, a bool; an object array's item is the object itself, admitted below by its
        # type like any value). The old package's admission read np.array(0.5) as 0.5. One ndim read per array value
        # (w10-python, test_kpca_zero_dimensional_text_scalars_convert[S]: a 0-d bytes array is its NumPy bytes_ scalar,
        # read as the text it holds by the bytes_ rule below, as a 0-d str array is its str; item() gave a Python bytes
        # value, which travels as BYTES and was refused "gamma takes no <bytes object>")
        x = x[()] if x.dtype.kind == "S" else x.item()
        t = type(x)
    elif id(t) in _LISTED_IDS:
        # Materialize only an admitted array. Listing mutates a one-shot iterator, and even len(range) can
        # overflow for a range the caller gave to a scalar. Use the normal list layout on the admitted path.
        parts = str(vtype).split("|")
        if id(t) in _DICT_IDS:
            if "array" in parts and "dict" not in parts:
                # This array is the keys. Its values may be unrepresentable or expensive to traverse.
                x = list(dict.__iter__(x))
                t = list
        elif "array" not in parts:
            _push_object(named, key, t)
            return named
        else:
            x = list(x)
            t = list
    elif t is set or t is frozenset:
        # lane fix-py (round5 test_kpca_false_containers_keep_their_truth: kernel_params=set() was "a set is not a
        # value the core takes"): a set is the list of its items (exact builtin type: no caller's hook), which the
        # core reads as any list (an empty one is false), in SORTED order: Python iterates a set of texts in an order
        # that changes from one process to the next, and the same call gives the same list in every one
        try:
            x = sorted(x)
        except TypeError:  # items of kinds that do not compare
            x = sorted(x, key=repr)
        t = list
    tid = id(t)
    if x is None:
        named.push(key, _VALUE["None"])
    elif tid in _BOOL_IDS:
        named.push(key, _VALUE["bool"], number=1.0 if x else 0.0, integer=1 if x else 0)
    elif tid in _INT_IDS:
        # (an exact int or NumPy integer: int() runs no Python code; a subclass is refused below, unread)
        i = int(x)
        if not _INT64_MIN <= i <= _INT64_MAX:
            # capi THE ONE FORM OF AN INTEGER OUTSIDE int64: its decimal spelling only (the core takes the low word)
            named.push(key, _VALUE["int"] | VALUE_UNTYPED, text=str(i).encode("ascii"))
        else:
            named.push(key, _VALUE["int"], number=float(i), integer=i)  # exact: the core reads `integers`
    elif tid in _REAL_IDS:
        named.push(key, _VALUE["float"], number=float(x))
    elif vtype and "complex" in str(vtype).split("|") and (
            tid in _COMPLEX_IDS or _is_seq(x) and any(id(type(e)) in _COMPLEX_IDS for e in _plain_seq(x))):
        # lane w992 (interp1d's fill_value): a complex number, or a pair of numbers of which one is, as the ARRAY of their
        # real and imaginary parts, a row a number: the form every language gives one in. Layout only
        numbers = [x] if tid in _COMPLEX_IDS else _plain_seq(x)
        if not all(id(type(e)) in _COMPLEX_IDS or _is_real(e) or _is_int(e) for e in numbers):
            _push_object(named, key, t)
            return named
        parts = [part for e in numbers for part in (float(e.real), float(e.imag))]
        named.push(key, _VALUE["array"], number=2.0, integer=len(parts), tuple_addr=_doubles(named, parts))
    elif tid in _STR_IDS:
        x = str.__str__(x)  # (NumPy's str_ as the plain str it holds)
        if "\0" in x:
            _pack_tree(named, key, x)  # (one text leaf with its length; the core refuses it where it takes no NUL)
        else:
            named.push(key, _STR_KIND, text=x.encode("utf-8"))
    elif tid in _NP_BYTES_IDS:
        # audit adopt-py (round 8, test_kmeans_scalar_forms...[bytes]: "tol holds elements of type |S6"): a NumPy bytes_
        # SCALAR is a plain value (the fix-py rule for NumPy scalars), the text its bytes hold, read as np.str_ is (the
        # old door read tol / random_state by float() / int(), which take bytes); was read as a one-element array of
        # |S6 through its buffer and refused. Its bytes as they are (UTF-8; a NUL refused as a str's is)
        x = bytes(x)  # (NumPy's own type, exact: no caller's hook)
        if b"\0" in x:
            raise _value_error("%s holds a NUL character" % key.decode())
        named.push(key, _STR_KIND, text=x)
    elif issubclass(t, _Estimator):
        # the nested estimator AND the buffers it lent its state NOW (ABI 11, decision (q)): the core's clone borrows
        # them for the clone's life, which a later set_params or close() of the nested estimator does not end
        named.keep.append((x, _lent_now(x)))
        # w17-python: an object whose construction never ran (`cls.__new__(cls)`: no "_handle" at all) holds no state;
        # it goes as handle 0, which the core refuses in the parameter's own words (Program.fit's "takes a
        # mojolearn.ops.BatchSource"). Only a CLOSED object (close() set "_handle" to 0) is refused here in the closed
        # words, by `_live`. One dict lookup, as `_live` makes
        named.push(key, _VALUE["estimator"], integer=x._live() if "_handle" in x.__dict__ else 0)
    elif issubclass(t, (bool, int, float, str)):
        _push_object(named, key, t)  # a subclass of a scalar type: never read (its hooks); the core refuses it
    elif issubclass(t, dict):
        # every dict is ONE TREE value (class_weight={0: 1.0, 1: 2.0}, text keys, mixed settings, nested values): the
        # core decodes a flat dict root of numbers as the DICT value and refuses what the parameter does not take, in
        # its words (core-audit3 C3; lane final-adapt deleted `_pack_dict`'s DICT-or-TREE choice here). Lane core-asks
        # (item 2 c; was this adapter's read of "array" / "dict" in the parameter's type, then the list of its keys): a
        # builtin dict (dict, OrderedDict, defaultdict: their iteration runs no caller's hook) is sent UNTYPED: the
        # core reads the list of its KEYS where the parameter takes an array and no dict, else the dict
        if id(t) in _DICT_IDS:
            # (lane w709: an array inside the dict, metric_params={'V': V}, goes as the list of its numbers, a matrix as
            # the list of its rows: a named value has no array block, and an ARRAY node of no item was refused. Only a
            # dict with a value that is no plain scalar is walked)
            if not all(id(type(v)) in _PLAIN_TEXT_IDS for v in dict.values(x)):
                x = _tree_lists(x)
            _push_tree(named, key, *_tree_layout(x, key, None, False), kind=_TREE_KIND | VALUE_UNTYPED)
        else:
            _pack_tree(named, key, x)
    elif vtype and "bools_mask" in str(vtype).split("|") and _bools_mask_value(named, key, x):
        pass  # lane wiring-rows: a mask (INTEGERS | BOOLS) or indices (INTEGERS), sent above
    elif _library_of(t) == "pyarrow" and _arrow_texts_value(named, key, x):
        # (lane w703e: the library by exact type identity; was `t.__module__`, which a caller's metaclass answers)
        pass  # lane w663 (task L2): a pyarrow string array, its own offsets + bytes lent as ONE TEXT COLUMN (no copy)
    else:
        seq = _is_seq(x)
        if seq:
            x = _plain_seq(x)  # (a list / tuple subclass read through the base type's own slots)
        # (fix-py audit: the dtype is read of NumPy's ndarray and this package's Array only, by their exact types; any
        # other object's `dtype` / `__array_interface__` attribute is a caller's property, never read)
        arrayish = t is _NDARRAY or t is Array
        kind = x.dtype.kind if t is _NDARRAY else None  # (an Array's dtype is its typestr: no kind, as before)
        found = _estimator_list(x) if seq else None
        if found is not None:
            items, names = found
            # lane w712a: the names as DESCRIBED TEXTS (a label list's one form, `_text_in`): any character but NUL may be
            # in a name, and the core refuses a NUL (was: joined at "\x1f", after this adapter's own refusal of a name
            # holding it)
            described = _text_in(names) if names is not None else None
            words = _K.LIST_WORDS
            handles = (c_int64 * len(items))(*[e._live() if issubclass(type(e), _Estimator) else words[e]
                                               for e in items])
            named.keep.append(handles)
            named.keep.append((items, [_lent_now(e) for e in items if issubclass(type(e), _Estimator)]))
            named.keep.append(described)
            named.push(key, _VALUE["estimator_list"] | (VALUE_STRIDED if described is not None else 0),
                       integer=len(items), tuple_addr=described.addr if described is not None else None,
                       handles_addr=ctypes.addressof(handles))
        elif seq and x and all(type(e) is tuple or type(e) is list for e in x) and any(
                issubclass(type(i), _Estimator) for e in x for i in e):
            # lane w28-compose: (name, transformer, columns) / (transformer, columns) entries (ColumnTransformer,
            # make_column_transformer) as ONE TREE as given, its estimators included; the core makes it the estimator
            # list with its column runs (core/meta_make_names.mojo `meta_columns_value`). Layout only
            _pack_tree(named, key, list(x))
        elif _nested_sequences(x):
            # lane adapters-thin (rows 7, 8): a sequence of sequences of sequences (explicit (train, test) folds among
            # them) travels as ONE TREE of its numbers (arrays as their lists); the core reads explicit folds from it
            # and makes its `_IterableCV` splitter (capi/mojolearn_core.h "EXPLICIT FOLDS AS A TREE"); the folds words
            # and their refusal are the core's
            _pack_tree(named, key, _tree_lists(x))
        elif seq and x and (joined := _str_join(x)) is not None:
            # ABI 10: a list of texts (a categories list, Harmony's reference values, partial_fit's text classes); ABI 16
            # (lane w663a): ONE TEXT COLUMN, typed by the join itself (`_str_join`: a list with any item that is not a
            # str fails it at that item and takes the branches below, as before: numbers, None among numbers, a TREE)
            _texts_value(named, key, x, joined)
        elif (type(x) is tuple and x and any(e is None for e in x)
              and all(e is None or _is_real(e) or _is_int(e) for e in x)):
            # parity-nn W-NN6 (lane parity): a tuple of numbers with None items (Adafactor's eps=(None, 1e-3)): the
            # parameter's core hook reads each None (or refuses it in its words). Lane core-asks (item 2 d; was this
            # adapter's read of "tuple" in the parameter's type, then NUMBERS with the NONE NaN, else a TREE list): ONE
            # UNTYPED TREE whose root is the TUPLE; the core makes it NUMBERS with MOJOLEARN_NONE_NAN_BITS for each
            # None where the parameter takes a tuple, else the TREE list it was
            if _push_untyped_tree(named, key, x) is None:
                _pack_tree(named, key, list(x))
        elif seq and x and all(_is_int(e) and not _is_bool(e) and -(1 << 63) <= e < (1 << 63) for e in x):
            # a tuple / list of Python ints (Sequential's input_shape=(3, 1), kernel_size=(3, 3), hidden_layer_sizes):
            # INTEGERS, exact, the kind that says they are ints. Sent as doubles (the arm below, until 2026-12-17) the
            # neural layers, which tell (3, 1) from (3.0, 1.0) (autograd/sequential_admit.mojo `_items`), refused them
            _array_value(named, key, _VALUE["integers"], _int64_buffer(x, key))
        elif seq and all(_is_real(e) or _is_int(e) for e in x):
            # a tuple / list of numbers (MinMaxScaler's feature_range, hidden_layer_sizes): NUMBERS; the core takes it
            # as an ARRAY where the parameter takes one and not a list (lane thin7-core: core/member_schema.mojo
            # `_kind_phase`; was `_array_only`'s choice here)
            named.push(key, _VALUE["tuple"], number=0.0, integer=len(x),
                       tuple_addr=_doubles(named, [float(e) for e in x]))
        elif kind in ("i", "u"):
            # ABI 10: an integer array is INTEGERS by its TYPE, exact (classes above 2**53, index lists); the core makes
            # it the param's ARRAY or list (lane py-thin, core10 M4: was a choice by the param's "array" type here)
            _array_value(named, key, _VALUE["integers"], x)
        elif kind in ("U", "S", "T"):
            # a numpy array of str (U, S, NumPy 2's StringDType T): ONE TEXT COLUMN, vectorised (lane w663, task L2:
            # was `.tolist()` into a list of str, a Python object per value; S bytes go as they are, UTF-8 by the core's
            # admission)
            _numpy_texts_value(named, key, x)
        elif kind == "O" and t is _NDARRAY and _is_str(next(iter(x), None)):
            # a numpy array of objects holding str (the first value decides, by its type): TEXTS, once. (fix-py audit:
            # each item is read by its exact type, str through str's own slot; an item of any other type was str()-ed,
            # running its __str__ / __repr__: such an array is an object the core refuses at the parameter's stage)
            values = x.tolist()
            joined = _str_join(values)  # (lane w663a: an object array of str, pandas' object Index: no Python loop)
            if joined is not None:
                _texts_value(named, key, values, joined)
            elif all(id(type(v)) in _PLAIN_TEXT_IDS for v in values):  # small-loop(a mixed object array's items)
                _texts_value(named, key, [str.__str__(v) if id(type(v)) in _STR_IDS else str(v) for v in values])
            else:
                _push_object(named, key, t)
        elif kind == "M" and _np is not None:
            # ABI 11: a datetime array as DATETIMES (any unit, described; the core converts it to nanoseconds once)
            _array_value(named, key, _DATETIMES_KIND, x)
        elif arrayish or (not seq and t is not bytes and t is not bytearray and _has_buffer(x)):
            # an ARRAY (any rank, any dtype, described): the core converts it once to its float64 form and takes a
            # vector as a list where the param takes a list (core/member_schema.mojo `_kind_phase`). (lane fix-py: an
            # object with the buffer protocol, array.array / memoryview, is an array with NumPy installed too: was
            # read only without NumPy, else refused; `_strided_in` describes it by its buffer, no copy)
            _array_value(named, key, _VALUE["array"], x)
        elif seq:
            # lane py-thin (core10 M5): a tuple / list that is not all numbers and not all str (a bool or a str among
            # numbers) reaches the core as a TREE, which refuses it in the param's item words (was this TypeError). An
            # array inside it goes as the list of its numbers, as in a dict above: GEE's constraint=(L, R) of two arrays
            _pack_tree(named, key, _tree_lists(list(x)))
        elif callable(x):
            # ABI 11 (decision (s)): a Python callable is never called; it travels as CALLABLE with its repr, and the
            # core refuses it in the parameter's own words (never this adapter). (fix-py audit: the repr is C's own
            # only for a plain function, a builtin and a class (type's repr); a callable object's repr is its Python
            # __repr__, and a bound method's repr runs its instance's: those are described by their type's name)
            if t is types.FunctionType or t is types.BuiltinFunctionType:
                text = repr(x)
            elif issubclass(t, type):
                text = type.__repr__(x)
            else:
                text = "<%s object>" % _TYPE_NAME(t)
            text = text.replace("\0", "")
            named.keep.append(text)
            named.push(key, _CALLABLE_KIND, text=text.encode("utf-8", "replace"))
        elif issubclass(t, _FittedObject) and t._stands_for is not None:
            # lane w835: an object of a function's fit is the array it stands for here too, as in a function's argument
            # (`_object_given`): NonlinearConstraint(hess=BFGS()). Selection only; the core reads the array
            return _pack(named, key, getattr(x, t._stands_for), vtype)
        else:
            _push_object(named, key, t)  # (was this adapter's TypeError: the core refuses it at its stage)
    return named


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
    offer.KEYWORD_INPUTS): `inputs` a tuple of (name, value), None not given. `classes` and `lengths` as `_pack` sends
    any value by its Python type (a list of str TEXTS, a str array TEXTS, an int array INTEGERS, floats an ARRAY; a
    list of Python ints exact INTEGERS, as a function's ints_exact param): the core reads every form (lane py-thin,
    core10 M4: `_pack_classes` and the "lengths" INTEGERS rule deleted). Any other (a forecaster's `exog`) an ARRAY,
    described as the caller holds it. Returns the named values (a new `_Named` when there were none; `named` is never
    the shared empty one)."""
    for key, value in inputs:
        if value is None:
            continue
        if named is None:
            named = _Named()
        k = key.encode("utf-8")
        if key == "classes" or key == "lengths":
            if isinstance(value, (list, tuple)) and value and all(_is_int(e) and not _is_bool(e) for e in value):
                _array_value(named, k, _VALUE["integers"], _int64_buffer(value, key))  # exact above 2**53
            else:
                _pack(named, k, value, "")
        else:
            _array_value(named, k, _VALUE["array"], value)
    return named


def _column_names(X):
    """adapters3 (wire6 W6-1): the column names of a DataFrame-like X when all are str, else None (the old package's
    `_sk_validate._column_names`, the same test). Layout only: the names are read, never compared here."""
    columns = getattr(X, "columns", None)
    if columns is None or not hasattr(X, "iloc"):
        return None
    names = list(columns)  # (once per call, as the old package read them)
    if not names or not all(isinstance(n, str) for n in names):
        return None
    return names


def _with_feature_names(named, X):
    """adapters3 (wire6 W6-1): a call's named values with the reserved TEXTS keyword "feature_names_in" (X's column
    names) added when X has them; the core keeps them at fit and checks them at every later call, raising the old
    ValueError and warnings itself. Returns the named values (a new `_Named` when there were none; never the shared
    empty one)."""
    names = _column_names(X)
    if names is None:
        return named
    if named is None or named is _EMPTY:
        named = _Named()
    _texts_value(named, _FEATURE_NAMES_IN, names)
    return named


class _Columns(tuple):
    """An input given as its columns one by one (audit runtime-decisions): each column goes to the core as it is held,
    the named ARRAY "<input>.<k>" (`_with_columns`), and the core stacks them once and refuses a missing one in its
    words (core/member_call_forms.mojo `member_call_columns`). A None item is not sent. Was `_columns`' NumPy
    column_stack and its refusal."""


def _columns(columns, names):
    """X given as its columns one by one (the manifest's "input_names": NonlinearMixedEffects.fit(ID, TIME, DV)): the
    columns as they are (`_Columns`); every column None: no X. `names` is the manifest's, for the generated call's
    signature only (the core names the columns in its refusal)."""
    if all(c is None for c in columns):
        return None
    return _Columns(columns)


def _with_columns(named, input_name, columns):
    """The columns of an input given one by one (`_Columns`) as the named ARRAY values "<input>.<k>", each by pointer
    described as the caller holds it (`_array_value`: no conversion here). Once per call, over the input's few
    columns. Returns the named values (a new `_Named` when there were none)."""
    for k, column in enumerate(columns):  # over the input's columns (a call's arguments), never data
        if column is None:
            continue
        if named is None:
            named = _Named()
        _array_value(named, ("%s.%d" % (input_name, k)).encode("utf-8"), _VALUE["array"], column)
    return named


def _columns_apart(X, y):
    """X and y given as their columns (`_Columns`) taken apart from the arrays the call passes: (X or None, y or None,
    X's columns or None, y's columns or None). One isinstance test each. Lane core-audit: one helper for the three call
    forms (`_fit`, `_apply`, `_named` each held this copy). Layout only."""
    cols_x = X if isinstance(X, _Columns) else None
    cols_y = y if isinstance(y, _Columns) else None
    return (None if cols_x is not None else X), (None if cols_y is not None else y), cols_x, cols_y


def _call_values(kw, inputs, cols_x, cols_y, X):
    """THE NAMED VALUES OF ONE CALL: the method's keywords (`_keywords`), its array-valued inputs (`_with_inputs`),
    X's and y's columns (`_with_columns`) and X's column names (`_with_feature_names`); None when there is none. Lane
    core-audit: one helper for the three call forms (`_fit`, `_apply`, `_named` each held this copy). Layout only."""
    named = _keywords(kw)
    if inputs:
        named = _with_inputs(named, inputs)
    if cols_x is not None:
        named = _with_columns(named, "X", cols_x)
    if cols_y is not None:
        named = _with_columns(named, "y", cols_y)
    return _with_feature_names(named, X)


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


#: lane w647 (item 0's join of S7 with the Session): the type ids of the generated PyTorch-like tensor classes
#: (ops.Tensor, the manifest's "python_tensor_class"), registered by the generated module at import. Such an object IS
#: a session handle (an int subclass of this package's own); the EXACT-TYPE ADMISSION refuses every other subclass of
#: int unread, so a Tensor given back to a session method is read here by int's own slot (no caller's hook: the class
#: is ours). One set lookup per value of a call.
_TENSOR_IDS = set()


def _register_tensor_class(cls):
    _TENSOR_IDS.add(id(cls))
    _LIBRARY_OF[cls] = None  # (lane w885: a handle, never read as an array of this package: `_laid_out`)


def _plain_handle(x):
    """A generated tensor object as the int handle it is; any other value unchanged."""
    return int.__int__(x) if id(type(x)) in _TENSOR_IDS else x


# ---- lane w885: the library's functions in an ops Session, as their references write them


class _TensorGiven(TypeError):
    """A session's tensor given where a caller's own array goes; `session` its session."""

    def __init__(self, arg, session):
        TypeError.__init__(self, "%s is a tensor of a Session: give its values (session.numpy(tensor))" % arg)
        self.session = session


class SparseTensor(dict):
    """A sparse matrix whose parts are tensors of a Session: what a sparse function answers in a session, and what one is
    given there. ``SparseTensor(data, indices, indptr, shape)`` is a CSR matrix by the names of SciPy's parts; with
    ``format="csc"`` a CSC one; with ``format="coo"`` indices are the columns and indptr the rows. shape is
    (rows, columns), or a tensor holding them.

    Example: ``x = s.sparse.linalg.spsolve(ops.SparseTensor(data, indices, indptr, (3, 3)), b)``.
    """

    # (a mapping of its parts under the core's mark: it travels as any mapping does)
    def __init__(self, data, indices, indptr, shape, format="csr"):
        minor, major = ("col", "row") if format == "coo" else ("indices", "indptr")
        dict.__init__(self, (("@sparse", format), ("data", data), (minor, indices), (major, indptr), ("shape", shape)))

    @property
    def format(self):
        return self["@sparse"]

    @property
    def data(self):
        return self["data"]

    @property
    def indices(self):
        return self["col" if self.format == "coo" else "indices"]

    @property
    def indptr(self):
        return self["row" if self.format == "coo" else "indptr"]

    @property
    def shape(self):
        return self["shape"]

    def __repr__(self):
        return "SparseTensor(data=%r, indices=%r, indptr=%r, shape=%r, format=%r)" % (
            self.data, self.indices, self.indptr, self.shape, self.format)


_SPARSE_PARTS = frozenset(("data", "indices", "indptr", "shape"))
#: the two values of a session's call of a function (`Session._function`): the only TREE values in which an object goes
#: as the array it stands for (`_tree_layout`)
_SESSION_KEYS = frozenset((b"positional", b"arguments"))
#: {(the names an answer unpacks into, any other names): the answer's class}
_ANSWER_CLASSES = {}
#: the end of the name of an answer that is texts: Session.function_value of its tensor answers them
_TEXTS_PART = ".@texts"


def _session_tree(value, key, block, held):
    """The arguments of a session's call as ONE TREE, its arrays appended to the call's array `block` as they are, what
    it names kept in `held` (None: no such argument)."""
    if not value:
        return None
    words, numbers, texts, kept = _tree_layout(value, key, block, False)
    held.append(kept)
    return _Tree(words, numbers, texts)


#: Arrow's names of its number types, as a schema prints them
_ARROW_NUMBERS = ("int", "uint", "float", "double", "halffloat", "bool")


def _frame_given(x):
    """A data frame (pandas, Polars, a pyarrow table) given to an estimator of a session, with its columns' names: a frame of
    numbers as the matrix it is, any other column by column, one that holds no numbers as the list of its cells. Layout only:
    the core keeps the names and reads the columns. A pandas frame whose names are not all text has no names, as for a call
    without a session (scikit-learn's feature_names_in_ is then absent). Any other value as it is."""
    library = _library_of(type(x))
    if library == "pandas" and hasattr(x, "iloc") and getattr(x, "ndim", 0) == 2:
        names = _column_names(x)
        # (a category's and an Arrow-backed column's kind is its values'; a date, "M" or "m", as a call without names)
        kinds = [getattr(getattr(getattr(d, "categories", None), "dtype", d), "kind", "O") for d in x.dtypes]
        plain = [kind in "biuf" for kind in kinds]
        if not plain or (names is None and all(plain)) or "M" in kinds or "m" in kinds:
            return x
        columns = [x.iloc[:, j] for j in range(len(plain))] if not all(plain) else None
        if columns:
            columns = [c.to_numpy() if number else c for c, number in zip(columns, plain)]
        # (a missing text is None, pandas.NA or NaN, by the column's dtype)
        cells = lambda c: [None if _TYPE_QUALNAME(type(v)) == "NAType" or v != v else v for v in c.tolist()]  # noqa: E731
    elif library == "polars" and hasattr(x, "get_columns"):
        names, columns = list(x.columns), x.get_columns()
        plain = [c.dtype.is_numeric() or str(c.dtype) == "Boolean" for c in columns]
        cells = lambda c: c.to_list()  # noqa: E731
    elif library == "pyarrow" and hasattr(x, "column_names"):
        names, columns = list(x.column_names), x.columns
        plain = [str(c.type).startswith(_ARROW_NUMBERS) for c in columns]
        cells = lambda c: c.to_pylist()  # noqa: E731
    else:
        return x
    if not plain:
        return x
    if all(plain):
        return {"@table": names, "@array": x}
    return {"@table": names, "@columns": [c if number else cells(c) for c, number in zip(columns, plain)]}


def _in_session(session, path, args, kwargs, model=None):
    """THE ONE CALL a session makes of a function, a class or a class's member at `path`: the arguments as they were
    written, by position and by name; the core binds them. `model`: the session's estimator it was called on."""
    if model is not None:
        args = [_frame_given(a) for a in args]
        kwargs = {k: _frame_given(v) for k, v in kwargs.items()} if kwargs else None
    block, held = [], []
    positional = _session_tree(list(args or ()), b"positional", block, held)
    named = _session_tree(kwargs, b"arguments", block, held)
    return _function_answer(session, model, *session._function(path, positional, named, None, *block))


def _answer_parts(names, tensors):
    """{output: tensor} of an answer's tensors, the parts of one output ("lap.indptr", "coeffs.0") put together: a sparse
    matrix, a list, or a mapping. Layout only."""
    fields = {}
    for name, tensor in zip(names, tensors):  # driver-loop: over one answer's tensors (a handful)
        whole, _, part = name.partition(".")
        if part:
            fields.setdefault(whole, {})[part] = tensor
        else:
            fields[whole] = tensor
    for name, v in fields.items():
        if type(v) is dict:
            fields[name] = SparseTensor(**v) if v.keys() == _SPARSE_PARTS else (
                list(v.values()) if all(k.isdigit() for k in v) else v)
    return fields


def _function_answer(session, model, tensors, names, leading, classes, state):
    """An answer in a session as Python's function returns it: one output itself, several a tuple with their names (the
    outputs past `leading` as attributes only: a test's df beside its statistic and pvalue). An output the core names a
    class of is an estimator of it; output `state` - 1 is what `model` holds from here on, and `model` itself the answer
    when there is no other (fit)."""
    names = [str(n) for n in names]
    if any(classes):
        tensors = [SessionEstimator(session, str(c), t) if c else t for t, c in zip(tensors, classes)]
    if state:
        model._state = tensors.pop(state - 1)._state
        del names[state - 1]
        if not tensors:
            return model
    for k, name in enumerate(names):  # driver-loop: over one answer's tensors (a handful)
        if name.endswith(_TEXTS_PART):  # lane w907: the tensor stands for texts (feature_names_in_, labels)
            tensors[k], names[k] = session.function_value(tensors[k]), name[:-len(_TEXTS_PART)]
    first = _answer_parts(names[:leading], tensors[:leading])
    more = _answer_parts(names[leading:], tensors[leading:])
    if len(first) == 1 and not more:
        return next(iter(first.values()))
    key = tuple(first)
    cls = _ANSWER_CLASSES.get(key)
    if cls is None:
        cls = _ANSWER_CLASSES[key] = type("FunctionAnswer", (collections.namedtuple("FunctionAnswer", key, rename=True),),
                                          {})
    answer = cls(*first.values())
    answer.__dict__.update(more)
    return answer


class _Functions:
    """The library's functions and estimators on a session's tensors, by their references' names: ``s.signal`` is SciPy's
    signal module, ``s.signal.find_peaks(x, height=0.5)`` the function, ``s.PCA(n_components=3)`` an estimator. The core
    reads the path and binds the arguments."""

    __slots__ = ("_session", "_path", "_method", "_model")

    def __init__(self, session, path, method=None, model=None):
        self._session, self._path, self._method, self._model = session, path, method, model

    def __getattr__(self, name):
        if name.startswith("_"):
            raise _NoAttribute(name)
        return _Functions(self._session, "%s.%s" % (self._path, name))

    def __call__(self, *args, **kwargs):
        if self._method is not None:
            return self._method(*args, **kwargs)
        if self._model is not None:
            args = (self._model,) + args
        return _in_session(self._session, self._path, args, kwargs, self._model)

    def __repr__(self):
        return "<%s of a Session>" % self._path


class SessionEstimator:
    """An estimator of a session: ``pca = s.PCA(n_components=3).fit(x)``, ``z = pca.transform(x)``, ``pca.components_``. Its
    methods take and answer tensors of the session, each call a node of it, and its fitted state is a value of the session:
    a saved program carries it. The class, its methods, its arguments and its fitted attributes are those of the
    estimator of that name; what it cannot do it refuses in the same words."""

    __slots__ = ("_session", "_name", "_state")

    def __init__(self, session, name, state):
        self._session, self._name, self._state = session, name, state

    def __getattr__(self, name):
        if name.startswith("_"):
            raise _NoAttribute(name)
        path = "%s.%s" % (self._name, name)
        if callable(getattr(_CLASSES.get(self._name), name, None)):
            return _Functions(self._session, path, None, self)
        return _in_session(self._session, path, (self,), None, self)  # a fitted attribute, read now

    def __dir__(self):
        return [n for n in dir(_CLASSES.get(self._name)) if not n.startswith("_")]

    def __repr__(self):
        return "<%s of a Session>" % self._name


class _FunctionsAt:
    """``Session.signal``: what the library has under `path`; a method of the class with that name (Session.fft) stays the
    call."""

    __slots__ = ("path", "method")

    def __init__(self, path, method):
        self.path, self.method = path, method

    def __get__(self, session, owner=None):
        if session is None:
            return self if self.method is None else self.method
        return _Functions(session, self.path, None if self.method is None else self.method.__get__(session, owner))


def _functions_of(cls, names):
    """The modules, top-level functions and estimators `names` as attributes of a session class (once, at import)."""
    for name in names:
        setattr(cls, name, _FunctionsAt(name, cls.__dict__.get(name)))


def _session_call(session, path, arrays, values, outs):
    """A module's own function given a session's tensor (``ml.fft.rfft(x)``): the call its session makes of it."""
    if any(v is not None for _, v in outs):
        raise _type_error("%s: a function given a session's tensors answers new tensors: leave out= out" % path)
    arguments = {k: v for k, v in arrays if v is not None}
    arguments.update((k, v) for k, v, default in values if v is not default)
    return _in_session(session, path, None, arguments)


def _pack_tensors(named, key, ids):
    """A list of session tensor ids (C52 "list": true) as ONE TENSORS value: integers[i] the count, handles[i] the
    address of the int64 ids (each id given as Python gives it: an int, or a generated tensor object)."""
    ids = [_plain_handle(i) for i in ids]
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
    named.push(key, _BYTES_KIND, integer=len(items), text=buf,
               handles_addr=ctypes.addressof(lengths))
    return named


_TREE_KIND = _VALUE.get("tree", _W["VALUE_TREE"])


def _pack_tree(named, key, value, arrays=None):
    """ABI 14 (core-params W9; WIRE_MOVE_CONTRACT.md A2): a NESTED value of Python (a param_grid, a (host, port) pair,
    a list of commit dicts, a checkpoint dict, torch's param groups, a state dict's non-array rest) as ONE TREE value,
    laid out pre-order: per node two int64 words (its kind | (its child count << 8); an INT's exact value, an
    ESTIMATOR's handle or an ARRAY's position in the call's array block), one double (a FLOAT's / BOOL's value) and one
    NUL-ended text (a TEXT's). A dict's children are its entries, each a key node then its value node. `arrays` (a list)
    receives the arrays the value holds, in order, for the call's array block; None: an array inside goes as an ARRAY
    node of no item (-1), which the core refuses in its words (the call has no block). The core reads every node: JSON
    text, grid checks and group lifting are the core's. Layout
    only: one walk of the value (`_tree_layout`, the one value-tree packer digest(value) uses too)."""
    return _push_tree(named, key, *_tree_layout(value, key, arrays, False))


def _push_tree(named, key, words, numbers, texts, held=(), kind=None):
    """A laid-out TREE (`_tree_layout`) as the named value `key`: its words, doubles and NUL-ended texts kept alive in
    `named` (with `held`, the estimators and lent buffers it names). `kind` (lane core-asks, item 2): the TREE kind
    with MOJOLEARN_VALUE_UNTYPED or-ed in for a value whose reading the parameter's type decides; None the plain TREE."""
    n = len(numbers)
    w = (c_int64 * (2 * n))(*words)
    dd = (c_double * n)(*numbers)
    buf = b"".join(t + b"\0" for t in texts)
    named.keep.append((w, dd, buf, held))
    named.push(key, _TREE_KIND if kind is None else kind, integer=n, text=buf, tuple_addr=ctypes.addressof(dd),
               handles_addr=ctypes.addressof(w))
    return named


def _push_untyped_tree(named, key, value):
    """Pack a numeric tuple containing None for the core to decode using the parameter's schema."""
    try:
        words, numbers, texts, held = _tree_layout(value, key, None, False)
    except (TypeError, ValueError):
        return None
    return _push_tree(named, key, words, numbers, texts, held, _TREE_KIND | VALUE_UNTYPED)


def _push_named(named, key, kind, shown, name, is_type):
    """Lane core-asks (item 2 b; was `_pack`'s "callable_by_name" / "type_name" reads): a function of this package, a
    class or a NumPy dtype as the CALLABLE / OBJECT it is (`shown` its repr / type words, as before), UNTYPED with its
    NAME (tuples[i] the NUL-ended name; numbers[i] 1 for a type): the core reads the name's TEXT where the parameter
    takes a function's / a type's name, else the value it is."""
    text = shown.replace("\0", "").encode("utf-8", "replace")
    name_buf = ctypes.create_string_buffer(name.replace("\0", "").encode("utf-8", "replace"))
    named.keep.append((text, name_buf))
    named.push(key, kind | VALUE_UNTYPED, number=1.0 if is_type else 0.0, text=text,
               tuple_addr=ctypes.addressof(name_buf))
    return named


def _tree_layout(value, key, arrays, digest):
    """THE ONE VALUE-TREE PACKER (lane thin3-core, B of the third adapter pass: was two walkers, `_pack_tree`'s and
    `_digest_tree`'s): `value` laid out pre-order as (words, numbers, texts, held), per node two int64 words (its kind |
    (its child count << 8); an INT's exact value, an ESTIMATOR's handle, an ARRAY's position in `arrays`, a TEXT's byte
    length + 1), one double (a FLOAT's / BOOL's value) and one text (a TEXT's bytes). A dict's children are its
    entries, each a key node then its value node; a list is TREE_LIST, a tuple TREE_TUPLE (the digest reads both as a
    list). `digest` False: a call's value (numbers of numpy too, an estimator its handle, an array an item of `arrays`
    (None: refused), bytes a TEXT of their bytes; a NUL in a text, any other value refused here in words). `digest`
    True: digest(value)'s leaves by Python's types only (capi/mojolearn_core.h MOJOLEARN_TREE_BYTES .. _OTHER: an int
    beyond int64 BIGINT, bytes BYTES (their hex), a numpy array or scalar an item of `arrays`, a dict subclass or an
    object with fields a RECORD of every field, any other value OTHER); the core writes the structure text
    (core/member_param_tree.mojo `tree_digest_structure`). Layout only: one walk of the value's structure."""
    words, numbers, texts, held = [], [], [], []
    np_items = (_np.ndarray, _np.generic) if (digest and _np is not None) else ()

    def again(j, v):
        """Node j, not yet written, as the value `v`."""
        del words[2 * j:], numbers[j:], texts[j:]
        node(v)

    def node(v):  # driver-loop: over the value's nodes (its structure, never its array elements)
        j = len(numbers)
        words.extend((0, 0))
        numbers.append(0.0)
        texts.append(b"")
        kind, count, exact = _VALUE["None"], 0, 0
        # (lane fix-py, EXACT-TYPE ADMISSION: a call's nodes are tested by type(), never isinstance(); a subclass of a
        # scalar type is refused unread; a list / tuple subclass is read through the base type's own iterator)
        t = type(v)
        if v is None:
            pass
        elif isinstance(v, bool) if digest else _is_bool(v):  # (bool before int)
            kind, numbers[j] = _VALUE["bool"], (1.0 if v else 0.0)
        elif isinstance(v, int) if digest else _is_int(v):
            i = int(v)
            if _INT64_MIN <= i <= _INT64_MAX:
                kind, exact, numbers[j] = _VALUE["int"], i, float(i)
            else:
                # beyond int64: a BIGINT of its digits, for a call and a digest alike (capi THE ONE FORM OF AN INTEGER
                # OUTSIDE int64: the core reads it; was a TEXT node for a call)
                kind, texts[j] = _TREE_BIGINT, str(i).encode("ascii")
        elif isinstance(v, float) if digest else _is_real(v):
            kind, numbers[j] = _VALUE["float"], float(v)
        elif isinstance(v, str) if digest else _is_str(v):
            if not digest:
                v = str.__str__(v)
            kind, texts[j] = _STR_KIND, v.encode("utf-8", "surrogatepass" if digest else "strict")
            # (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH": word 2 the byte length + 1, so a digest's text
            # holding NUL reaches the core whole, and so does a call's; a call's text without one keeps word 2 at 0)
            exact = len(texts[j]) + 1 if digest or b"\0" in texts[j] else 0
        elif not digest and issubclass(t, _Estimator):
            held.append((v, _lent_now(v)))
            kind, exact = _VALUE["estimator"], v._live()
        elif not digest and issubclass(t, (bool, int, float, str)):
            if id(t) not in _TENSOR_IDS:
                _refuse_type(key.decode("utf-8", "replace"), t)
            # (lane w712a: a generated tensor object inside a value, load_weights' (tensor, name): the handle it is; lane
            # w885: marked as a tensor, so a function's argument is never read as the number)
            kind, exact = _TREE_TENSOR, int.__int__(v)
        elif isinstance(v, (list, tuple)) if digest else _is_seq(v):
            if not digest:
                v = _plain_seq(v)
            kind, count = (_W["TREE_TUPLE"] if isinstance(v, tuple) else _W["TREE_LIST"]), len(v)
            for x in v:
                node(x)
        elif (isinstance(v, np_items) if digest else
              (issubclass(t, _NDARRAY) if _NDARRAY is not None else False) or t is Array or _has_buffer(v)):
            # (fix-py audit: a call's array node by its type: NumPy's ndarray (a subclass as its base array, below),
            # this package's Array, a C buffer; a caller's `__array_interface__` property was read by hasattr())
            if not digest:
                v, t = _as_base_array(v, t)
            # (a call's bytes have the buffer protocol: an item here, as before; digest's bytes are no numpy item)
            # every array leaf is an item, passed as it is (a bool array with MOJOLEARN_DTYPE_BOOL; any layout described).
            # core12 (last-g3 5): a call with no block (a function's values) sends the ARRAY node with no item (-1); the
            # core's reader of the value refuses an ARRAY node in its words (was this adapter's TypeError)
            kind = _W["TREE_ARRAY"]
            if arrays is not None:
                exact = len(arrays)
                arrays.append(v)
            else:
                exact = -1
        elif issubclass(t, (bytes, bytearray)):
            # (digest: the RAW bytes with their length, word 2 = count + 1; the core writes their hex: lane thin3-core)
            kind, texts[j] = (_TREE_BYTES, bytes(v)) if digest else (_STR_KIND, bytes(v))
            if digest or b"\0" in texts[j]:
                exact = len(texts[j]) + 1
        elif issubclass(t, dict) and (not digest or t is dict):
            # (fix-py audit: a dict subclass's entries read through dict's own slots: its Python `__len__` / `items`
            # never run)
            kind, count = _W["TREE_DICT"], dict.__len__(v)
            for k, x in dict.items(v):
                node(k)
                node(x)
        elif digest and (isinstance(v, dict) or hasattr(v, "__dict__")):
            fields = list(v.items() if isinstance(v, dict) else vars(v).items())
            kind, count, texts[j] = _TREE_RECORD, len(fields), type(v).__name__.encode("utf-8")
            for k, x in fields:
                node(k)
                node(x)
        elif digest:
            kind, texts[j] = _TREE_OTHER, type(v).__name__.encode("utf-8")
        elif t is slice:
            # lane w28-compose: a slice (a ColumnTransformer entry's columns) as the dict of its three bounds, the
            # core's slice form (core/meta_make_names.mojo `_columns_run`); layout only
            kind, count = _W["TREE_DICT"], 3
            for k, x in (("start", v.start), ("stop", v.stop), ("step", v.step)):
                node(k)
                node(x)
        elif key in _SESSION_KEYS and issubclass(t, _Frozen) and _LAW_OF_FROZEN:
            return again(j, _LAW_OF_FROZEN[-1](v))  # lane w885: a frozen distribution, as a single call takes it
        elif key in _SESSION_KEYS and issubclass(t, _FittedObject) and t._stands_for is not None:
            # lane w885: an object that stands for the array it holds (hess=BFGS()), and what goes with it, which the
            # core puts where the function takes them (autograd/function_bind.mojo "@held")
            return again(j, dict((("@held", getattr(v, t._stands_for)),) + tuple(
                (name, getattr(v, w["held"]) if type(w) is dict else w) for name, w in t._stands_with)))
        elif key in _SESSION_KEYS and t is SessionEstimator:
            return again(j, v._state)  # lane w897: an estimator of the session, the tensor that is its state
        elif key in _SESSION_KEYS and (_library_of(t) is not None or _sparse_layout(v) is not None):
            # lane w897: an array of another library, or a sparse matrix, as a single call takes it: the call's array block
            # describes it (`_function_array`)
            kind, exact = _W["TREE_ARRAY"], len(arrays)
            arrays.append(v)
        else:
            raise _type_error("%s: a %s is not a value the core takes inside a nested value" % (key.decode(),
                                                                                           _TYPE_NAME(t)))
        words[2 * j] = kind | (count << 8)
        words[2 * j + 1] = exact

    node(value)
    return words, numbers, texts, held


def _is_bytes_list(x):
    # (fix-py audit, EXACT-TYPE ADMISSION: by type(); isinstance() ran a caller's `__class__` property and bool() a
    # list subclass's __len__)
    t = type(x)
    return (t is list or t is tuple) and len(x) > 0 and all(type(b) is bytes or type(b) is bytearray for b in x)


_DIGEST_ARRAY_DTYPES = ("float32", "float64", "int32", "int64")


class _Tree:
    """A TREE value already laid out (`_digest_tree`): its nodes' words, doubles and texts; `_pack` sends it as it is."""

    __slots__ = ("words", "numbers", "texts")

    def __init__(self, words, numbers, texts):
        self.words, self.numbers, self.texts = words, numbers, texts


def _digest_tree(value):
    """digest(value) through C (lane adapters-thin, row 6; was `_digest_parts`, this adapter's structure encoder): (the
    value as ONE TREE, items, array). A numeric numpy array goes as `value` itself (None, None, value); any other value
    as one TREE (`_Tree`, the core writes its structure text: core/member_param_tree.mojo `tree_digest_structure`) and
    the arrays inside it as `items` (an ARRAY node's word is its item index). The leaves by Python's types only: None,
    bool (before int), an int (MOJOLEARN_TREE_BIGINT beyond int64), a float, a str (its UTF-8, surrogates passed), bytes
    (MOJOLEARN_TREE_BYTES: their hex), a list / tuple, an array or numpy scalar (an item), a dict (a plain dict a DICT;
    a dict subclass or an object with fields a MOJOLEARN_TREE_RECORD of EVERY field: the core keeps the public ones),
    any other value MOJOLEARN_TREE_OTHER (its type's name; the core refuses it in Python's words). Layout only: the one
    value-tree packer `_tree_layout` (lane thin3-core: this walker's own copy deleted)."""
    if _np is not None and isinstance(value, _np.ndarray) and value.dtype.name in _DIGEST_ARRAY_DTYPES:
        return None, None, value
    if _np is not None and isinstance(value, _np.ndarray) and value.dtype.kind == "U":
        # lane w675 (item 4): numpy's str array goes as the TEXT `value`, the core's text digest (the same 64 digits as
        # the list of its values, numpy's '<U' array of them, and as every other language's list of str); it went as an
        # ARRAY item, which digest's items (numbers) do not take. One axis only: the text digest hashes its count and
        # values, so a 2-D array of str is refused in words, never hashed as a flat list of another shape.
        if value.ndim != 1:
            raise _value_error("digest(): a %d-dimensional array of str is not hashed (a text array is one list of str): "
                             "give value.tolist(), its rows as lists, or value.ravel()" % value.ndim)
        return None, None, value
    items = []
    words, numbers, texts, _held = _tree_layout(value, b"value", items, True)
    return _Tree(words, numbers, texts), items, None


#: capi/mojolearn_core.h MOJOLEARN_TREE_BYTES .. _OTHER (lane adapters-thin, row 6): the leaves of any value
_TREE_BYTES, _TREE_BIGINT, _TREE_RECORD, _TREE_OTHER = 24, 25, 26, 27
#: MOJOLEARN_TREE_TENSOR (lane w885): a session's tensor
_TREE_TENSOR = 28


# ---- lane adapt2 (2026-12-07): the Python idioms of the second wave (tools/ops/adapter_templates/offer.py) ----------


#: lane w600 (S1): the Python forms of a model's own parameters (the manifest's "python_result")
_MODULE_FORMS = frozenset(("module_values", "module_items"))


class _ModuleParameters:
    """What Sequential.parameters() / named_parameters() answer (lane w600, S1; torch's generator of the module's
    Parameters): given to an optimizer (`optim.Adam(model.parameters())`), it names the MODEL, and the optimizer is
    bound to the model's own parameters through the core (the hidden bind_params(module=)): each step updates the
    model in place. Iterated (once, as torch's generator), it yields the arrays the call copied, or (name, array)
    pairs, each marked read-only, so a copy handed to an optimizer as an array is refused rather than stepped
    unseen. Holds the model, as torch's Parameters keep their module's storage. Layout only: nothing computed."""

    __slots__ = ("_module", "_items", "_at")

    def __init__(self, module, fields, items):
        for a in fields.values():  # driver-loop: over the model's parameter tensors (a few, once per call)
            if _np is not None and isinstance(a, _np.ndarray):
                a.flags.writeable = False
        self._module = module
        self._items = tuple(fields.items()) if items else tuple(fields.values())
        self._at = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._at >= len(self._items):
            raise StopIteration
        self._at += 1
        return self._items[self._at - 1]


def _module_of(params, module):
    """(params, module) of an optimizer's construction (lane w600a): the models whose own parameters it steps, as the
    core's `module=` list, the form every language takes (training/module_live_params.mojo; the core holds the models
    and binds the optimizer to their storage). torch's forms name them through `params`: `Adam(model.parameters())`,
    `Adam([a.parameters(), b.parameters()])` (several modules), and param_groups `Adam([{'params': a.parameters(),
    'lr': 0.1}, {'params': b.parameters()}])`, whose dicts are sent with their tensor COUNT as 'params' (the core's
    ParamGroup takes a count; the groups name the models' tensors in order). A model named both ways is refused.
    Layout only: the counts are the copies' number, nothing computed. (Lane w605: `module=model`, one model, is taken by
    the core as the list of it in every language: the wrapping that was here is deleted.)"""
    found = None
    if type(params) is _ModuleParameters:
        found, params = [params._module], None
    elif isinstance(params, (list, tuple)) and params and all(type(p) is _ModuleParameters for p in params):
        found, params = [p._module for p in params], None
    elif (isinstance(params, (list, tuple)) and params and all(isinstance(g, dict) for g in params)
          and all(type(g.get("params")) is _ModuleParameters for g in params)):
        found = [g["params"]._module for g in params]
        params = [dict(g, params=len(g["params"]._items)) for g in params]
    if found is None:
        return params, module
    if module is not None:
        raise _type_error("give the optimizer model.parameters() or module=model, not both")
    return params, found


def _groups_of(params, groups):
    """(params, groups) of an optimizer's construction (lane w667, task O): torch's parameter groups given as `params`,
    a list of dicts `[{'params': [arrays], 'lr': ...}, ...]`, are the construction's `groups` (the form every language
    takes: each group's options and its arrays' COUNT; the core lifts each dict into a ParamGroup) and the arrays in
    group order (the held arrays). A group over a model's tensors already carries its count (`_module_of`); a dict
    without 'params' is sent as given (the core refuses it in torch's words). Any other value as given; groups given
    both ways are refused. Layout only: one walk over the groups, nothing computed."""
    if not (type(params) in (list, tuple) and params and all(id(type(g)) in _DICT_IDS for g in params)):
        return params, groups
    if groups is not None:
        raise _type_error("give the parameter groups as params (a list of dicts) or as groups=, not both")
    arrays, out = [], []
    for g in params:  # driver-loop: over the groups (a few, once at construction)
        if "params" not in g or isinstance(g["params"], int):
            out.append(dict(g))
            continue
        items = list(g["params"]) if type(g["params"]) in (list, tuple) else [g["params"]]
        arrays += items
        out.append(dict(g, params=len(items)))
    return (arrays or None), out


def _group_arrays(group):
    """The arrays of torch's group dict given to add_param_group (its 'params': a list, a tuple or one array; lane
    w667), none for any other value (a ParamGroup object names a count; the core refuses the mismatch in words).
    Selection only; a framework's tensor the steps could not write is refused (`_framework_writable`, lane w701); a
    CUDA / ROCm one is stepped where it lies (lane w701b)."""
    if id(type(group)) not in _DICT_IDS or "params" not in group:
        return []
    p = group["params"]
    arrays = list(p) if type(p) in (list, tuple) else [p]
    for a in arrays:  # driver-loop: over the group's arrays (once per add_param_group)
        _framework_writable(a, "params", True)
    return arrays


def _group_value(group):
    """add_param_group's group value (lane w667): torch's dict as a list of one dict with its arrays' count (ONE
    TREE the core lifts into a ParamGroup), any other value as given. Layout only."""
    if id(type(group)) not in _DICT_IDS:
        return group
    if "params" not in group:
        return [dict(group)]
    return [dict(group, params=len(_group_arrays(group)))]


def _held_block(value, name, lift):
    """ABI 14 (core-state row 28, core-params row 12): an optimizer's params at construction as (the arrays this
    estimator keeps for its later steps, the construction's array block, the TREE params): torch's list of group dicts
    {'params': [arrays], **options} is ONE TREE value of `name` whose arrays are TREE_ARRAY nodes of the block (the core
    lifts each dict into its `lift` class); any other value its arrays, the block as given. (Deleted: the ParamGroup
    lifting and the group counting.) Layout only: one walk over the groups. Lane w600 (S1): a model's own parameters
    (`_ModuleParameters`) keep no arrays and send no block: the construction's `module` (`_module_of`) names the
    model, and the core binds the optimizer to its storage."""
    if value is None or type(value) is _ModuleParameters:
        return (), None, None
    items = list(value) if isinstance(value, (list, tuple)) else [value]
    if lift and items and all(isinstance(g, dict) for g in items):
        held = []
        for g in items:  # driver-loop: over the groups (a few, once at construction)
            arrays = g.get("params", [])
            if isinstance(arrays, int):
                continue  # (lane w600a: a group over a model's tensors, by count: no arrays, `_module_of`)
            held += list(arrays) if isinstance(arrays, (list, tuple)) else [arrays]
        for a in held:  # driver-loop: over the arrays (once at construction)
            _framework_writable(a, name)
        # (lane fix-py: the caller's own list is the TREE value when it is one: no copy of it is laid out)
        return held, None, {name: value if type(value) is list else items}
    for a in items:  # driver-loop: over the arrays (once at construction)
        # lane w701: every step writes these arrays in place; a tensor lent as its library's host copy would never move
        # (lane w701b: a CUDA / ROCm tensor is registered, and stepped, where it lies: it goes as itself)
        _framework_writable(a, name, True)
    finished = set()
    return items, [(None, _device_written(a, finished) or a) for a in items], None


def _held_of(obj):
    """adapters4 (genfix4 G4-2, manifest "held_by"): the arrays ANOTHER estimator keeps (an optimizer's params, its
    `_held`), passed first in a method's block (GradScaler.step(optimizer, ...)); none for an object that keeps none
    (the core then refuses the step in its words). Selection only: the caller's own buffers, nothing copied."""
    return getattr(obj, "__dict__", {}).get("_held", ())


def _delivered_block(value, key):
    """leftovers3 W-LO13 (one construction call, core-state row 28): a "delivered_by" value of a listed form as (the
    DICT sent at NEW naming what follows: each name its element count; an array {key: its length}, the named array
    block); any other value (None, a path) as (itself, no block). A dict's value that is a tuple of two arrays (the codes
    and scales linalg.to_mxfp8 and linalg.to_mxfp4 answer) goes as two arrays under its name, counted by its first.
    Layout only: names and sizes, nothing computed."""
    if isinstance(value, dict):
        counts, block = {}, []
        for k, a in value.items():  # driver-loop: over the named tensors (once at construction)
            pair = isinstance(a, tuple) and len(a) == 2 and all(hasattr(part, "shape") for part in a)
            counts[k] = _count_of(a[0] if pair else a)
            block.extend((str(k), part) for part in (a if pair else (a,)))
        return counts, block
    if hasattr(value, "__array_interface__") or (hasattr(value, "__len__") and _has_buffer(value)):
        return {key: _count_of(value)}, [(key, value)]
    return value, None


def _count_of(a):
    """The element count of one array: the product of its shape (NumPy, this package's Array, a framework's tensor),
    else its length. (lane w703e: was `a.size`, which is a method of a PyTorch tensor, so a dict of tensors raised
    Python's TypeError before the core saw it.)"""
    shape = getattr(a, "shape", None)
    return len(a) if shape is None else math.prod(int(s) for s in shape)


def _new_state(name_b, named, block, x):
    """A new state by name in ONE C call: mojolearn_estimator_new_with_block when the construction carries an array
    block ((key, array) pairs, a None key: the delivering method's declared order) or data to fit on (`x`), else
    mojolearn_estimator_new_with_handles. Answers (family, state); a refusal raised in the core's words. (w23-python:
    the one body of `_Estimator._make` and `_construct_named`, which held two copies of the second call.)"""
    family, state = c_int64(-1), c_int64(0)
    n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
    if block or x is not None:
        block = block or ()
        specs = tuple((k or "", 0, (), False, False) for k, _a in block)
        na, _k, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(specs, tuple(a for _k2, a in block))
        # (keys NULL: the declared order of the delivering method's block; else each array's name)
        akeys = (c_char_p * na)(*[(k or "").encode("utf-8") for k, _a in block]) \
            if na and any(k is not None for k, _a in block) else None
        xa = _NO_IN if x is None else _x_in(x)
        rc = _new_with_block(name_b, n, keys, kinds, numbers, integers, texts, tuples, handles, na, akeys, aaddr,
                             aranks, ashapes, adtypes, xa.addr, xa.rows, xa.cols, xa.dtype, byref(family),
                             byref(state))
        del akeep, akeys, xa
    else:
        rc = _new_with_handles(name_b, n, keys, kinds, numbers, integers, texts, tuples, handles, byref(family),
                               byref(state))
    del keep
    if rc:
        _raise("estimator_new", rc)
    return family.value, state.value


#: capi/mojolearn_core.h MOJOLEARN_NESTING_MAPPING (ABI 15, audit core-forms): an empty mapping at a "@nesting" path
_NESTING_MAPPING = _W.get("NESTING_MAPPING", 3)
#: THE KEY SEGMENTS, decoded by the core (capi/mojolearn_core.h mojolearn_result_key): a key's kind is a value kind
_result_key = _C["mojolearn_result_key"]
_KEY_INT, _KEY_FLOAT, _KEY_BOOL, _KEY_NONE = (_K.VALUE_KINDS["int"], _K.VALUE_KINDS["float"], _K.VALUE_KINDS["bool"],
                                              _K.VALUE_KINDS["None"])


#: how many distinct segments `_segment` keeps decoded (a RESULT's field names, parameter names, labels: the same few
#: hundred come back read after read; a few hundred kilobytes at most)
_SEGMENT_CACHE = 4096


@functools.lru_cache(maxsize=_SEGMENT_CACHE)
def _segment(p):
    """One path segment of a RESULT field name as the Python key it encodes, decoded by the core (capi/mojolearn_core.h
    mojolearn_result_key, THE KEY SEGMENTS): an int or a bool from the key's integer, None, and a text or a float's
    repr from the key's text, which is read only when the decoding changed the segment (a second call). Layout only:
    the grammar is the core's.

    Kept per segment text (the decoding is a function of the segment's bytes alone, and every answer is immutable): a
    segment crosses into the core once per process, then each read is one dictionary lookup, as the old pure-Python
    decoder's membership test was. The reads it serves run once per public call but over every key of the answer
    (_nest_flat: every segment of every field name, the shared prefixes once per field; a shared table's keys; a keyed
    attribute's keys): a get_params of tens of keys, a cv_results_ or a named-outputs answer of hundreds, read again in
    a user's loop over folds or estimators, would otherwise pay one ctypes call per segment per read (AGENTS.md "No
    refactor adds cost on a hot path"). A refusal raises and is not kept."""
    raw = p.encode("utf-8")
    kind, integer, length = c_int64(0), c_int64(0), c_int64(0)
    rc = _result_key(raw, len(raw), byref(kind), byref(integer), None, 0, byref(length))
    if rc:
        _raise("result_key", rc)
    if kind.value == _KEY_INT:
        return integer.value
    if kind.value == _KEY_BOOL:
        return integer.value != 0
    if kind.value == _KEY_NONE:
        return None
    text = p
    if length.value != len(raw):
        buf = ctypes.create_string_buffer(length.value + 1)
        rc = _result_key(raw, len(raw), None, None, ctypes.addressof(buf), length.value + 1, byref(length))
        if rc:
            _raise("result_key", rc)
        text = buf.raw[:length.value].decode("utf-8")
    return float(text) if kind.value == _KEY_FLOAT else text


#: audit w683a: the element type names of io_layout's rows (word 9, MOJOLEARN_DTYPE_*: a program reads and writes
#: float32 or int32 words), as the deleted JSON method io named them
_LAYOUT_DTYPE_NAMES = {DTYPE_F32: "float32", DTYPE_I32: "int32"}


def _layout_attribute(layout, rows, names):
    """python_layout_attributes (audit w683a; the JSON method io deleted, its one description io_layout): an
    ImportedProgram's `inputs` / `outputs` as [(name, shape, dtype name)] in order, from io_layout's I64 (n, 12) rows
    field `rows` (rank, extents 0 .. 7, dtype code, element bytes, byte count) and TEXT field `names`. Layout only: the
    core's words, regrouped into Python's tuples; once per attribute read, a loop over the program's few tensors."""
    table = getattr(layout, rows) if hasattr(layout, rows) else layout[rows]
    labels = getattr(layout, names) if hasattr(layout, names) else layout[names]
    out = []
    for k in range(len(labels)):  # small-loop(the program's declared tensors)
        row = table[k]
        rank = int(row[0])
        out.append((str(labels[k]), tuple(int(row[1 + a]) for a in range(rank)), _LAYOUT_DTYPE_NAMES[int(row[9])]))
    return out


def _nest_flat(fields):
    """python_result "flat_dict" (nn2b2 W2): the RESULT fields' dotted names as Python's nested dict (a digit segment an
    int key: torch's state['state'][0]['exp_avg']), each field as the core shaped it (a rank-0 field a number). ABI 14
    (core-state row 13): the core DECLARES which nodes are lists or tuples and their item counts ("@nesting" paths,
    "@nesting_forms" MOJOLEARN_NESTING_LIST / _TUPLE, "@nesting_counts"); a "" path is the whole value. (Deleted: the
    rank-1-is-a-list and one-element-is-a-number guesses.) Layout only. Lane adopt-py (core-forms AUDIT ADDENDA):
    each segment decoded by THE KEY SEGMENTS (`_segment`: a caller's dict key may hold '.', be negative, a float, a
    bool or None), and MOJOLEARN_NESTING_MAPPING (count 0) an empty dict (was read as a list)."""
    out = {}
    for name, v in fields.items():  # driver-loop: over the RESULT's fields (once per call)
        if name.startswith("@"):
            continue
        node = out
        parts = name.split(".")
        for p in parts[:-1]:
            node = node.setdefault(_segment(p), {})
        node[_segment(parts[-1])] = v
    paths = fields.get("@nesting")
    if paths is None:
        return out
    # (adapters3, W6-3: a field of one item the core declares rank 0 reads as that one item: a list of one here)
    def items(v):
        return [v] if isinstance(v, (str, int, float)) else list(v if v is not None else ())
    paths = [str(p) for p in items(paths)]
    forms = items(fields.get("@nesting_forms"))
    counts = items(fields.get("@nesting_counts"))
    # (the core lists the deepest paths first and the root last; lane w712a, deleted: the sort of them by depth here)
    for path, form, count in zip(paths, forms, counts):
        parent, key = None, None
        node = out
        for p in (path.split(".") if path else ()):  # driver-loop: over the path's segments
            parent, key = node, _segment(p)
            # (setdefault: a container whose only entry is an empty mapping has no field of its own to make it)
            node = node.setdefault(key, {}) if isinstance(node, dict) else node[key]
        if int(form) == _NESTING_MAPPING:
            # an EMPTY mapping at this path (it has no field of its own): Python's {}
            if parent is None:
                out = {}
            else:
                parent[key] = {}
            continue
        if not isinstance(node, dict) and hasattr(node, "tolist"):
            # a LEAF (an array field listed as a list / tuple): its elements as Python numbers, as the grammar states
            # (lane thin6-core: was numpy scalars; Python's own tuple / list of ints / floats, the old `_contain`'s)
            items = node.reshape(-1).tolist()[:int(count)] if hasattr(node, "reshape") else node.tolist()[:int(count)]
        else:
            items = [node.get(i, {}) if isinstance(node, dict) else node[i] for i in range(int(count))]
        made = tuple(items) if int(form) == _W["NESTING_TUPLE"] else items
        if parent is None:
            out = made
        else:
            parent[key] = made
    return out


# (Deleted, lane py-thin (core10 M14): `_list_of_items`, a "list_of" method's RESULT as a list of dicts with a count
# fallback; the core answers "@nesting" "" LIST of len(ranks) for every such RESULT (training/optim_member.mojo
# `_seq_state_items`), read by `_nest_flat`, which the generated property calls.)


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


#: The python_result words whose TEXT output names the RESULT's other fields: the dict (names_dict), its arrays as an
#: iterator (names_values) or its (name, array) pairs as an iterator (names_items). Layout only.
_NAMES_FORMS = frozenset(("names_dict", "names_values", "names_items"))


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


def _keyed(result, output, keys):
    """Lane wiring-core (parity-main G02 W9): `result[output]` (one item per key, in order) as {key: item} over the
    call's own `keys` items (vjp's parameter_gradients by the parameters given). Layout only."""
    if not isinstance(result, dict) or output not in result or keys is None:
        return result
    out = dict(result)
    out[output] = dict(zip(list(keys), list(result[output])))
    return out


_BUNCH_CLASSES = {}


def _bunch_class(name, fields, methods=None, listed=False):
    """Lane wiring-core (G08 W3): the tuple-bunch class of `name` over `fields` (a namedtuple whose instances also
    take other attributes), made once per name. Lane old-python-core r2 F4: `methods` (the python_bunch "methods"
    form) are laid on the class when it is made, each ONE call of a core function (`_bunch_method`). Lane w1362, `listed`
    (the form's "list"): the answer is one list, and the class a list with those methods (TensorLy's TTTensor); a pickle
    or a copy of it is the plain list."""
    cls = _BUNCH_CLASSES.get((name, fields))
    if cls is None and listed:
        body = {method: _bunch_method(method, spec) for method, spec in (methods or {}).items()}
        body["__reduce_ex__"] = lambda self, protocol: (list, (tuple(self),))
        cls = _BUNCH_CLASSES[(name, fields)] = type(name, (list,), body)
    if cls is None:
        base = collections.namedtuple(name, fields)
        # (lanes fix-py and fix-py-conf: no `__slots__` in the body: a subclass of a tuple refuses a nonempty one
        # ("nonempty __slots__ not supported for subtype of 'KstestResult'": every ks_2samp / ttest_* call raised it);
        # a subclass that names none has its instance __dict__, which the other outputs' attributes need)
        body = {}
        for method, spec in (methods or {}).items():
            body[method] = _bunch_method(method, spec)
        cls = type(name, (base,), body)
        _BUNCH_CLASSES[(name, fields)] = cls
    return cls


#: lane owed-py: the default object of a caller's unknown keyword (never a value a caller can give: always sent)
_UNKNOWN_GIVEN = object()


def _unknown_values(kw):
    """Lane owed-py (the manifest's "core_unknown": clip_grad_norm_, cross_entropy): the caller's unknown keywords as
    the function's (key, value, default) triples, each sent as a named value so the core refuses it in its own words
    (the function's "unknown_text"); Python's own TypeError never answers first. Empty for every caller who gives
    none (one dict read)."""
    return tuple((k, v, _UNKNOWN_GIVEN) for k, v in kw.items()) if kw else ()


class _HeldResult:
    """Lane owed-py ("python_kept"): ONE RESULT handle a Python answer owns (lu_factor's pair keeps what lu_solve's
    refinement or device solve reads: the core's RESULT, capi lu_solve "lu_and_piv is lu_factor's RESULT handle"),
    freed once, when the answer dies. Not copied: a pickle or copy of the answer is its plain tuple (`_KeptResult`)."""
    __slots__ = ("handle",)

    def __init__(self, handle):
        self.handle = handle

    def __reduce__(self):  # (lane w1437: a deep copy or a pickle of its owner owns nothing: one handle is freed once)
        return (_HeldResult, (0,))

    def __del__(self):
        handle, self.handle = self.handle, 0
        if handle:
            try:
                _result_free(handle)
            except Exception:  # noqa: BLE001 (interpreter shutdown: the library may be gone; the process frees it)
                pass


def _held_handle(v):
    """Lane w1437 ("python_held"): `v` as the RESULT handle it owns when it is a result object that owns one (splu's SuperLU, by
    exact type); any other value as it is, for the core to refuse or take in its words. An object whose RESULT is not its own (a
    copy, a pickle) is refused here: it holds the fields and no factorization."""
    if not isinstance(v, _Record):
        return v
    held = v.__dict__.get("_held")
    if held is None or not held.handle:
        raise _coded(TypeError, "mojolearn.sparse.linalg.splu_solve: factor is a copy of what splu, spilu or factorized answered; "
                                "give the object itself")
    return held.handle


class _KeptResult(tuple):
    """Lane owed-py: the base of a "python_kept" answer: a tuple of its outputs (lu_factor's (lu, piv), as the old
    package's _LUPair unpacked), the other outputs its attributes, the RESULT owned by `_held`. Given back to the
    function that reads it (lu_solve's lu_and_piv) it is that RESULT handle (runtime `_function_call`). A pickle or a
    copy is the plain tuple of its outputs (the handle is never copied: a plain pair solves without refinement)."""

    def __reduce__(self):
        return (tuple, (tuple(self),))


_KEPT_CLASSES = {}
#: the kept answer classes made so far (an exact type test: a caller's object never runs a hook here)
_KEPT_TYPES = set()


def _kept_class(name, fields):
    """The "python_kept" class of `name` over `fields`, made once per name (its `_fields` name the tuple's items)."""
    cls = _KEPT_CLASSES.get((name, fields))
    if cls is None:
        cls = type(name, (_KeptResult,), {"_fields": fields, "__module__": __name__})
        _KEPT_CLASSES[(name, fields)] = cls
        _KEPT_TYPES.add(cls)
    return cls


def _bunch_method(method, spec):
    """Lane old-python-core r2 F4: a tuple-bunch method that is ONE call of the core function spec["function"] over
    the bunch's own fields spec["arrays"] (lent as its first arrays, in order) and the arguments spec["carry"] the
    call that made the bunch was given (kept as `_<name>`; an argument left at its default is not kept, so the
    function's own default applies): TtestResult.confidence_interval(confidence_level=0.95) is
    ttest_confidence_interval(df, standard_error, estimate, confidence_level, alternative=...), as the old
    bindings/mojolearn/_stats.py:129 answered it. Nothing is computed here; only its caller pays.

    Lane w816, spec["with"] {"param", "place", "array", "of", "carry"}: when the caller gives `param` (by name, or as its
    argument number `place`), the bunch's call's own arrays `of` are lent too, as the list `array`, and its arguments
    `carry` are passed again (PearsonRResult.confidence_interval(method=BootstrapMethod()): data=(x, y), axis, device).
    The bunch holds references to the caller's arrays, as SciPy's result does; no copy. spec["given"]: those of `arrays` the
    answer does not hold are the ones the call was given (sobol_indices' f_A, f_B, f_AB). spec["keeps"] {argument: the
    names down to a part of the method's answer}: the bunch holds its last answer, as SciPy's SobolResult holds its
    `_bootstrap_result`, and lends those parts to the next call (bootstrap() twice: the second's draws join the first's).
    Lane w1362, spec["whole"]: the function's first argument is a "python_pair" of `arrays`, which the bunch itself is
    (CPTensor.to_tensor() is cp_to_tensor((weights, factors)))."""
    keeps = spec.get("keeps") or {}
    arrays = tuple(spec.get("arrays", ()))
    carry = tuple(spec.get("carry", ()))
    more = spec.get("with")
    given = bool(spec.get("given"))
    whole = bool(spec.get("whole"))
    last = "_%s_result" % method

    def call(self, *args, **kwargs):
        kept = {k: self.__dict__["_" + k] for k in carry if "_" + k in self.__dict__}
        if more is not None and kwargs.get(
                more["param"], args[more["place"]] if len(args) > more["place"] else None) is not None:
            kept[more["array"]] = tuple(self.__dict__["_" + k] for k in more["of"])
            kept.update((k, self.__dict__["_" + k]) for k in more["carry"] if "_" + k in self.__dict__)
        for argument, path in keeps.items() if last in self.__dict__ else ():  # small-loop(two at most)
            part = self.__dict__[last]
            for name in path:  # small-loop(the names down to it)
                part = getattr(part, name)
            kept[argument] = part
        kept.update(kwargs)
        if whole:
            answer = _function_named(spec["function"])(self, *args, **kept)
        elif given:
            answer = _function_named(spec["function"])(
                *[getattr(self, a) if hasattr(self, a) else self.__dict__["_" + a] for a in arrays], *args, **kept)
        else:
            answer = _function_named(spec["function"])(*[getattr(self, a) for a in arrays], *args, **kept)
        if keeps:
            self.__dict__[last] = answer
        return answer
    call.__name__ = method
    call.__doc__ = "One call of the core over this result's %s." % ", ".join(arrays)
    return call


# ---- python_answer "torch" (lane old-python-core r2 F4; old bindings/mojolearn/importers/_program.py:62-81,
# ImportedProgram.run_torch, and its door). Presentation only: a method's PyTorch inputs and outputs.

# ---- lane forms-c: A DEVICE ARRAY THE CALLER OWNS (capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE,
# mojolearn_device_array; autograd/session_op_admit.mojo `SessionArrays.device_input`). A framework's array on a GPU
# (a PyTorch CUDA / ROCm tensor, a MAX buffer on its accelerator) is described by its DLPack layout (`__dlpack_device__`,
# `__dlpack__`: device, address, dtype, shape, strides; LAYOUT ONLY, no element is read) and lent to a Program's run as
# a device array; the core reads it device to device, refuses in words any device it cannot read (another ordinal or
# vendor, the CPU library, Metal) and (lane w683) makes the outputs itself on the inputs' device (RESULT device fields,
# `_device_output`). LIFETIME: borrowed for the call; the framework's own stream is synchronized before it (the old door
# synchronized the device), the arrays and their DLPack capsules are kept until the call returns.

LAYOUT_DEVICE = _W["LAYOUT_DEVICE"]
#: DLPack's device types (dlpack.h DLDeviceType): host memory is no device array
_DL_HOST = frozenset((1, 3, 11))  # kDLCPU, kDLCUDAHost, kDLROCMHost (lane interchange: the core's host types)
# (Deleted, lane interchange: `_DL_VENDOR`, `_DL_DTYPE`, `_DLDevice`, `_DLDataType`, `_DLTensor`: the DLPack layout read
# in Python. The core reads it: core/dlpack_in.mojo `dlpack_dtype`, `dlpack_describe`.)


LAYOUT_DLPACK = _W["LAYOUT_DLPACK"]


class _DeviceArray:
    """One caller-owned device array as the core takes it (lane w687, ABI 17: the direct form): the DLPack managed
    tensor's address, its flags word (MOJOLEARN_DLPACK_VERSIONED or 0), and what keeps it alive for the call (the
    framework object and its unconsumed capsule, whose destructor calls the deleter once). The core describes it.
    `device`: DLPack's (device type, id) as the library answered it (`_device_written` waits once per device)."""
    __slots__ = ("managed", "flags", "keep", "device")

    def __init__(self, managed, flags, keep, device):
        self.managed, self.flags, self.keep, self.device = managed, flags, keep, device


#: audit owed-py: the array libraries whose OWN classes may hold device memory (`_library_of`, exact type identity)
_DEVICE_LIBRARIES = frozenset(("torch", "cupy", "jax", "jaxlib", "tensorflow"))
#: audit owed-py: {class: framework} a framework adapter registers for its own exact array class (mojolearn.adapters.max
#: registers max.driver.Buffer as "max" beside its _DEVICE_FRAMEWORKS synchronize); read by `_device_framework`
_DEVICE_CLASSES = {}


def _device_framework(t):
    """The framework whose OWN class `t` is, when it may hold device memory: a class a framework adapter registered
    (`_DEVICE_CLASSES`: MAX's Buffer) or one of `_DEVICE_LIBRARIES`' classes by exact type identity (`_library_of`:
    PyTorch, CuPy, JAX, TensorFlow), else None. Audit owed-py (lane owed-py's open doubt): `_on_device` and
    `_device_array` called ANY object's `__dlpack_device__` (a caller's hook) on run_torch's path; only these classes'
    DLPack methods (library code) are called now, and an object of any other type takes the host route, where it is
    refused in words without its hooks running. Two dict lookups per array per call (`_library_of` decides once per
    class)."""
    framework = _DEVICE_CLASSES.get(t)
    if framework is not None:
        return framework
    root = _library_of(t)
    return root if root in _DEVICE_LIBRARIES else None


def _device_array(obj):
    """`obj` as a _DeviceArray when it lives on a device (DLPack's device is not host memory), else None (a host
    array: the ordinary array path; and any object that is not a device framework's own class, `_device_framework`,
    whose hooks never run). Its DLPack export goes as itself (lane w687, the direct form) and the CORE describes it at
    the call's entry, a Metal or unknown device refused there in words; converts and copies nothing."""
    t = type(obj)
    if _device_framework(t) is None:
        return None
    probe = _type_lookup(t, "__dlpack_device__")  # (the class's own method: library code)
    if probe is None:
        return None
    kind, number = probe(obj)
    kind = int(kind)
    if kind in _DL_HOST:
        return None
    # lane w687 (ABI 17): the managed tensor itself (MOJOLEARN_LAYOUT_DLPACK); the core describes it at the call's entry,
    # refusing in its words any device it cannot read (was: mojolearn_dlpack_describe here, the words passed)
    capsule, managed, flags = _dlpack_capsule(obj)
    return _DeviceArray(managed, flags, (obj, capsule), (kind, int(number)))


def _device_written(obj, finished):
    """`obj` as a _DeviceArray the core writes where it lies (lane w701b: an optimizer's parameters and gradients), its
    library's queued work on its device finished first; None for a host array, for any object that is no array library's
    own class, and for a library that never lets its arrays be written (JAX, TensorFlow). `finished`: this call's set of
    (library, device) whose work is finished already, so a call over a model's tensors waits once per device (lane
    w711: it waited once per tensor). The wait itself is the library's own method on its own stream: a legacy default
    stream has no handle a C caller could wait on (`_torch_stream`). One type lookup for a NumPy array."""
    root = _device_framework(type(obj))
    if root is None or root not in _DEVICE_WRITES:
        return None
    found = _device_array(obj)
    if found is not None:
        where = (root, found.device)
        if where not in finished:
            _DEVICE_WRITES[root](obj)
            finished.add(where)
    return found


# ---- lane interchange (capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE"): DLPACK IN. An admitted array
# library's OWN object (`_device_framework`: PyTorch, CuPy, JAX, TensorFlow, a registered MAX Buffer, by exact type
# identity) hands its memory over through ITS OWN DLPack export (library code; a caller's hook never runs), and the
# managed tensor goes to the core AS ITSELF (lane w691, ABI 17: the direct form, MOJOLEARN_LAYOUT_DLPACK; was described
# first through mojolearn_dlpack_describe, deleted): the receiving C entry describes it, a host tensor into the strided
# descriptor every array path reads (by pointer when the argument takes its dtype; the same bits as the same values
# given as a NumPy array). The capsule is never consumed here: it stays in the call's keep and its own destructor calls
# the tensor's deleter once when the call is over (the DLPack rule for an unconsumed capsule). Per library only: which
# object exports (PyTorch's detached view: its export refuses a tensor that requires grad). TensorFlow's tensors have no
# DLPack methods of their own: they take their host form (`_HOST_FORMS`, numpy.asarray).

_dlpack_free_c = _C["mojolearn_dlpack_free"]
_dlpack_lend_c = _C["mojolearn_dlpack_lend"]
_arrow_lend_c = _C["mojolearn_arrow_lend"]
_arrow_release_c = _C["mojolearn_arrow_release"]
_DLPACK_VERSIONED = 1  # capi MOJOLEARN_DLPACK_VERSIONED
_DLPACK_READ_ONLY = 2  # capi MOJOLEARN_DLPACK_READ_ONLY
#: CPython's capsule calls, as private prototypes (the capsule's address as an int: usable inside a destructor)
_CAPSULE_NAME = ctypes.PYFUNCTYPE(c_char_p, ctypes.py_object)(("PyCapsule_GetName", ctypes.pythonapi))
_CAPSULE_NAME_AT = ctypes.PYFUNCTYPE(c_char_p, c_void_p)(("PyCapsule_GetName", ctypes.pythonapi))
_CAPSULE_POINTER_AT = ctypes.PYFUNCTYPE(c_void_p, c_void_p, c_char_p)(("PyCapsule_GetPointer", ctypes.pythonapi))
_CAPSULE_NEW = ctypes.PYFUNCTYPE(ctypes.py_object, c_void_p, c_char_p, c_void_p)(("PyCapsule_New", ctypes.pythonapi))
_DLTENSOR, _DLTENSOR_VERSIONED = b"dltensor", b"dltensor_versioned"
#: {a framework adapter's registered class: the library call that gives the object holding its memory} (MAX's Tensor:
#: its `driver_tensor`, registered by mojolearn.adapters.max); every other class exports itself
_DLPACK_SOURCES = {}


def _dlpack_source(obj, root):
    """The object whose own DLPack export holds `obj`'s memory: PyTorch's detached view (its export refuses a tensor
    that requires grad), a framework adapter's registered source (`_DLPACK_SOURCES`: MAX's Tensor -> its driver
    buffer), else `obj` itself. Library code only."""
    if root == "torch":
        return obj.detach()
    source = _DLPACK_SOURCES.get(type(obj))
    return source(obj) if source is not None else obj


def _dlpack_capsule(obj, src=None):
    """(capsule, the managed tensor's address, its flags word) of an admitted library object's own DLPack export,
    asked for DLPack 1.x first (a library that does not take `max_version` gives its 0.x capsule). `src`: the object
    that exports it, where the caller holds it (`_lent_source`)."""
    root = _device_framework(type(obj))
    # (lane w691: TensorFlow's `experimental.dlpack.to_dlpack` branch deleted: a TensorFlow tensor has no
    # __dlpack_device__ of its own, so it takes its host form, `_dlpack_in`, and never reaches here)
    if src is None:
        src = _dlpack_source(obj, root)
    export = _type_lookup(type(src), "__dlpack__")  # (the class's own method: library code)
    if export is None:
        raise _type_error("an array of %s has no DLPack export (__dlpack__), so Mojolearn cannot read it; pass "
                        "numpy.asarray(obj)" % root)
    try:
        capsule = export(src, max_version=(1, 0))
    except TypeError:
        capsule = export(src)  # a DLPack 0.x exporter: no max_version keyword
    name = _CAPSULE_NAME(capsule)
    if name not in (_DLTENSOR, _DLTENSOR_VERSIONED):
        raise _type_error("an array of %s exported a capsule named %r, not a DLPack tensor (it was consumed already?)"
                        % (root, name))
    return capsule, _CAPSULE_POINTER(capsule, name), (_DLPACK_VERSIONED if name == _DLTENSOR_VERSIONED else 0)


# (Deleted, lane w691: `_dlpack_described`, the call of the deleted mojolearn_dlpack_describe; the tensor goes to the
# call as itself and the receiving entry describes it, naming the argument in its refusal.)


#: audit interchange (AGENTS.md part 4, _common.md: a request the old package served is served): {library: the ONE call
#: of that library that gives an array's host form}, for the libraries whose DEVICE arrays the old package served
#: through a host copy their own library made: JAX and TensorFlow (numpy.asarray, i.e. their own __array__, the old
#: `_laid_out`) and MAX (`Buffer.to(CPU())`, the old `mojolearn.adapters.max.to_array`; registered by that adapter).
#: Read by `_dlpack_in` for an object of such a library whose own DLPack export refuses (a sharded JAX array, a
#: TensorFlow variable or ragged tensor: numpy.asarray laid them out before), for an array on a device DLPack names that
#: no library of Mojolearn reads (Metal: PyTorch's MPS tensors), and for a device array given where the core takes no
#: tensor (a named value, an attribute, a part of another array, a Program's `run`). No arithmetic, one library call.
#: Lane w1452: an array on a CUDA or ROCm GPU is no longer served so (lane adopt-py's one host copy): it goes to the core
#: as itself (`_lent_source`), which reads it where it lies or brings it home once and counts it.
_HOST_FORMS = {
    "jax": lambda a: _np.asarray(a),
    "jaxlib": lambda a: _np.asarray(a),
    "tensorflow": lambda a: _np.asarray(a),
    "torch": lambda a: a.detach().cpu(),
    "cupy": lambda a: sys.modules["cupy"].asnumpy(a),
}
#: the libraries whose host form is still an object of that library (read through its own DLPack export, never its
#: host form again); every other host form is a NumPy array (`_strided_in`)
_HOST_FORM_SAME_LIBRARY = frozenset(("torch", "max"))

#: lane w1452: DLPack's device types whose memory a library of Mojolearn reads where it lies (kDLCUDA, kDLROCM,
#: kDLCUDAManaged). The core refuses one the loaded library was not built for, in words, before anything is copied
_DL_GPU = frozenset((2, 10, 13))
#: {library: the call that lays an array of it out in C order on its own device; itself when it is}: a tensor is lent in C
#: order (core/device_array_rule.mojo `device_array_layout`), so a transposed or stepped view is laid out by the caller's
#: library there, never brought home for its strides. A library not named gives its arrays as they are
_DEVICE_LAID = {
    "torch": lambda a: a.contiguous(),
    "cupy": lambda a: sys.modules["cupy"].ascontiguousarray(a),
}
#: {library: the call that finishes its queued work on an array of it}, of the libraries whose arrays are never written
#: (`_DEVICE_WRITES` holds the others'): a call takes no stream handle, so the words are complete before it reads them
_DEVICE_READY = {
    "jax": lambda a: a.block_until_ready(),
    "jaxlib": lambda a: a.block_until_ready(),
}


def _lent_source(obj, root):
    """Lane w1452: the object whose DLPack export is lent for a READ on the device: `obj`'s own memory (`_dlpack_source`) in
    C order, its library's queued work finished; None for a library with no call to finish it. Library code only: no
    element is read, and nothing leaves the device."""
    finish = _DEVICE_WRITES.get(root) or _DEVICE_READY.get(root)
    if finish is None:
        return None
    src = _dlpack_source(obj, root)
    laid = _DEVICE_LAID.get(root)
    if laid is not None:
        src = laid(src)
    finish(src)
    return src


def _host_formed(obj):
    """`obj`, an admitted library's array on a device, as the host form its library makes (`_HOST_FORMS`); anything else as
    it is."""
    root = _device_framework(type(obj))
    return _HOST_FORMS[root](obj) if root in _HOST_FORMS and _on_device(obj) else obj


class _DLPackHeld:
    """What keeps a DLPack input alive through the call (the library's object, its unconsumed capsule) and whether the
    core may write it in place (`_writable`: a scaler's copy=False X is marked MOJOLEARN_ARRAY_INOUT; lane w691: the
    core takes a tensor its producer marked READ_ONLY read-only, core/dlpack_in.mojo `_lowered_word`). Audit
    interchange: writable only when the library lends memory it lets be written (PyTorch: `.numpy()`'s view was
    writable before; a MAX host Buffer); a JAX or TensorFlow array was a copy before, never written."""
    __slots__ = ("obj", "capsule", "writable")

    def __init__(self, obj, capsule, writable):
        self.obj, self.capsule, self.writable = obj, capsule, writable


def _dlpack_in(obj, arg, root, direct=True, host_form=True):
    """An admitted library object (`root` its library) as the call's array (`_strided_in`). Lane w691 (ABI 17): a HOST
    tensor where the core takes one (`direct`: X, y, sample_weight, an array block, a function's array) goes AS
    ITSELF, the DIRECT FORM: an `_In` over the managed tensor's address with LAYOUT_DLPACK (| its VERSIONED flag), its
    rank and shape the object's own (`.shape`, library code: unread by the core, which describes the tensor at the
    call's entry), no copy (was: described first through mojolearn_dlpack_describe, deleted). Where the core takes no
    tensor (not `direct`: a named value, an assigned attribute, both copied by the entry at once) it is NumPy's view of
    the same memory (numpy.from_dlpack of its own export, `_dlpack_source`: NumPy's DLPack reader, library code), then
    described as any NumPy array. Lane w1452: a tensor on a CUDA or ROCm GPU goes AS ITSELF too where the core takes one
    (`_lent_source`): the operation reads it where it lies, or the core brings it home once and counts it, or refuses a
    device its library was not built for. An object with no DLPack device of its own (TensorFlow's), one whose own
    export refuses (a sharded JAX array), one on another device (Metal) and, where the core takes no tensor, one on any
    device are served through the one host copy their library makes (`_HOST_FORMS`); any other device
    tensor goes as itself where the core takes one (refused there in its words) and is refused here elsewhere."""
    probe = _type_lookup(type(obj), "__dlpack_device__")  # (the class's own method: library code)
    kind = int(probe(obj)[0]) if probe is not None else -1
    on_host = kind in _DL_HOST
    exported = None
    if direct and (on_host or (host_form and kind in _DL_GPU)):
        src = None if on_host else _lent_source(obj, root)
        if on_host or src is not None:
            try:
                exported = _dlpack_capsule(obj, src)
            except Exception:  # noqa: BLE001 (the library's own export refused it: its host form lays it out)
                exported = None
    if exported is None:
        if on_host and not direct and _np is not None:
            # (a named value or an assigned attribute: NumPy's view of the tensor's memory, described as NumPy's)
            return _laid_in(obj, _np.from_dlpack(_dlpack_source(obj, root)), arg)
        hosted = _HOST_FORMS.get(root) if host_form else None
        if hosted is not None:
            host = hosted(obj)  # the one host copy, made by the caller's own library
            found = (_dlpack_in(host, arg, root, direct, False) if root in _HOST_FORM_SAME_LIBRARY
                     else _strided_in(host, arg, direct))
            found.keep = (found.keep, host, obj)
            found.copied = True
            return found
        if not direct:
            raise _type_error("%s: an array of %s where its value is copied (a named value, an attribute) is read as "
                            "NumPy's view of its host memory: give its host copy, with numpy installed" % (arg, root))
        exported = _dlpack_capsule(obj)  # (no host form: the tensor itself; the core refuses a device it cannot read)
    capsule, managed, flags = exported
    shape = tuple(getattr(obj, "shape", ()))  # (the library's own shape; unread by the core: the tensor states it)
    rank = len(shape)
    rows = int(shape[0]) if rank else 1
    cols = int(shape[1]) if rank >= 2 else 1
    # (a device tensor is lent for a read: a copy=False transform answers a new array, as one of any converted X does)
    held = _DLPackHeld(obj, capsule, on_host and root in _FRAMEWORK_WRITES)
    return _In(managed, rows, cols, LAYOUT_DLPACK | flags, (held, held), False, rank, shape)


# ---- lane interchange: DLPACK AND ARROW OUT of this package's own Array (`Array.__dlpack__`, `__arrow_c_array__`): the
# core makes the managed tensor or the Arrow structs over the Array's bytes (capi mojolearn_dlpack_lend / _arrow_lend)
# and calls `_lend_release(context)` ONCE when the consumer has released the last of them; the Array is held in
# `_LENT` until then. A capsule the consumer never consumed is released by its destructor (`_capsule_destructor`: the
# tensor's deleter, or the Arrow struct's release, called once). Layout and lifetime only.

#: {context: (the Array, its descriptor)} of the exports the core still holds
_LENT = {}
_LENT_KEYS = iter(range(1, 1 << 62))
#: {address: the ctypes ArrowSchema / ArrowArray a capsule points at} until that capsule goes
_ARROW_HELD = {}


@ctypes.CFUNCTYPE(None, c_void_p)
def _lend_release(context):
    """The lend's release, called once by the core (any thread; ctypes takes the GIL)."""
    _LENT.pop(context, None)


@ctypes.CFUNCTYPE(None, c_void_p)
def _capsule_destructor(address):
    """A capsule's destructor: an UNCONSUMED DLPack capsule calls its tensor's deleter once (a consumed one is renamed
    "used_dltensor" and is the consumer's); an Arrow capsule releases its struct when the consumer did not move it
    out (a moved struct's release is NULL: nothing is called) and lets the struct's memory go."""
    name = _CAPSULE_NAME_AT(address)
    if name == _DLTENSOR or name == _DLTENSOR_VERSIONED:
        _dlpack_free_c(_CAPSULE_POINTER_AT(address, name), _DLPACK_VERSIONED if name == _DLTENSOR_VERSIONED else 0)
    elif name == b"arrow_array" or name == b"arrow_schema":
        pointer = _CAPSULE_POINTER_AT(address, name)
        if name == b"arrow_array":
            _arrow_release_c(pointer, None)
        else:
            _arrow_release_c(None, pointer)
        _ARROW_HELD.pop(pointer, None)


_CAPSULE_DESTRUCTOR = ctypes.cast(_capsule_destructor, c_void_p).value
_LEND_RELEASE = ctypes.cast(_lend_release, c_void_p).value


def _lent_capsule(array, kind, versioned):
    """`array` (an Array) as a DLPack capsule (`kind` "dlpack") or an (ArrowSchema, ArrowArray) capsule pair ("arrow")
    over its own bytes, made by the core; the core's refusal (a dtype the form has none of) raised in its words."""
    found = _strided_in(array, "array")
    d = _descriptor(found)
    key = next(_LENT_KEYS)
    _LENT[key] = (array, found.keep)
    if kind == "dlpack":
        managed = c_int64(0)
        flags = (_DLPACK_VERSIONED if versioned else 0) | (_DLPACK_READ_ONLY if array._view.readonly else 0)
        rc = _dlpack_lend_c(ctypes.addressof(d), flags, _LEND_RELEASE, key, byref(managed))
        if rc:
            _LENT.pop(key, None)  # (the core never calls the release of a refused lend)
            _raise("mojolearn_dlpack_lend", rc)
        return _CAPSULE_NEW(managed.value, _DLTENSOR_VERSIONED if versioned else _DLTENSOR, _CAPSULE_DESTRUCTOR)
    schema, arr = _ArrowSchemaC(), _ArrowArrayC()
    rc = _arrow_lend_c(ctypes.addressof(d), _LEND_RELEASE, key, ctypes.addressof(arr), ctypes.addressof(schema))
    if rc:
        _LENT.pop(key, None)
        _raise("mojolearn_arrow_lend", rc)
    _ARROW_HELD[ctypes.addressof(schema)] = schema
    _ARROW_HELD[ctypes.addressof(arr)] = arr
    return (_CAPSULE_NEW(ctypes.addressof(schema), b"arrow_schema", _CAPSULE_DESTRUCTOR),
            _CAPSULE_NEW(ctypes.addressof(arr), b"arrow_array", _CAPSULE_DESTRUCTOR))


# ---- lane w691a (ABI 17; the lend every language has: C mojolearn_dlpack_lend, C++ mojolearn::dlpack_lend, Rust
# DlpackTensor::lend, Go LendDLPack, Julia / R dlpack_lend, Lean DLPackTensor.lend, Mojo dlpack_lend): A CPU DLPACK
# TENSOR made by the core over a host array, owned here and given where an array goes AS ITSELF (the direct form,
# MOJOLEARN_LAYOUT_DLPACK: the receiving entry describes it). Lifetime: the array is held in `_LENT` until the core's
# deleter calls `_lend_release` (the lend's own rule, `_lent_capsule`'s); `close()` or the owner's collection calls the
# deleter once. Layout and lifetime only: the core writes the tensor and reads it.

class DLPackTensor:
    """A DLPack tensor over a host array's memory, made by :func:`dlpack_lend`.

    Give it wherever an array goes (``X``, ``y``, ``sample_weight``, a method's or a function's array): Mojolearn reads
    the tensor itself, with no copy. ``close()`` (or leaving a ``with`` block, or the object's collection) calls the
    tensor's deleter exactly once; a second ``close()`` does nothing. The array it was lent from is kept alive until
    then.

    Example::

        >>> import numpy as np, mojolearn as ml
        >>> with ml.dlpack_lend(np.arange(4.0)) as t:
        ...     ml.integrate.cumulative_trapezoid(t)
    """

    __slots__ = ("_managed", "_versioned", "_shape")

    def __init__(self, *args, **kwargs):
        raise _type_error("a DLPackTensor is made by mojolearn.dlpack_lend(array)")

    @classmethod
    def _own(cls, managed, versioned, shape):
        t = object.__new__(cls)
        t._managed, t._versioned, t._shape = managed, versioned, shape
        return t

    @property
    def shape(self):
        """The lent array's shape."""
        return self._shape

    def close(self):
        """Call the tensor's deleter (once); the array it was lent from is let go."""
        managed, self._managed = self._managed, 0
        if managed:
            _dlpack_free_c(managed, _DLPACK_VERSIONED if self._versioned else 0)

    def __del__(self):
        try:
            self.close()
        except Exception:  # noqa: BLE001 (interpreter shutdown: the library may be gone; nothing to raise into)
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _given(self, arg, direct):
        """This tensor as the call's array (`_strided_in`): the direct form where the core takes a tensor (`direct`),
        refused in words where a value is copied (a named value, an assigned attribute) and once it is closed. The
        call keeps the owner (its `keep`); not writable, so a copy=False call copies (a lent tensor is a read view)."""
        if not direct:
            raise _type_error("%s: a DLPack tensor goes where an array argument goes (X, y, sample_weight, a method's or "
                            "a function's array); give the host array where its value is copied (a named value, an "
                            "attribute)" % arg)
        if not self._managed:
            raise _value_error("%s: a DLPack tensor that was closed" % arg)
        shape = self._shape
        rank = len(shape)
        rows = int(shape[0]) if rank else 1
        cols = int(shape[1]) if rank >= 2 else 1
        word = LAYOUT_DLPACK | (_DLPACK_VERSIONED if self._versioned else 0)
        return _In(self._managed, rows, cols, word, (self, self), False, rank, shape)


def dlpack_lend(array, versioned=False):
    """A DLPack tensor over ``array``'s own memory, made by Mojolearn with no copy.

    Parameters
    ----------
    array : array-like
        A host array: a NumPy array, a buffer, a ``mojolearn.Array``, or a list (laid out once by NumPy).
    versioned : bool, default False
        Make a DLPack 1.x tensor (``DLManagedTensorVersioned``, read-only when the array is) instead of a 0.x one.

    Returns
    -------
    DLPackTensor
        The tensor's owner: give it where an array goes; ``close()`` calls its deleter once. Text, date-time and
        4-byte logical arrays are refused.

    Example::

        >>> import numpy as np, mojolearn as ml
        >>> t = ml.dlpack_lend(np.array([[1.0, 2.0], [3.0, 4.0]]))
        >>> t.shape
        (2, 2)
        >>> t.close()
    """
    found = _strided_in(array, "array")
    d = _descriptor(found)
    key = next(_LENT_KEYS)
    _LENT[key] = (array, found.keep)
    flags = (_DLPACK_VERSIONED if versioned else 0) | (_DLPACK_READ_ONLY if not _writable(array) else 0)
    managed = c_int64(0)
    rc = _dlpack_lend_c(ctypes.addressof(d), flags, _LEND_RELEASE, key, byref(managed))
    if rc:
        _LENT.pop(key, None)  # (the core never calls the release of a refused lend)
        _raise("mojolearn_dlpack_lend", rc)
    return DLPackTensor._own(managed.value, bool(versioned), tuple(int(e) for e in d.extents[:d.rank]))


# ---- lane interchange: SAME TYPE OUT AS IN (scikit-learn's convention for array-API inputs). When a call's FIRST array
# argument (X, else y, of an estimator method; the first of a method's array block; the first array of a function) is
# an admitted library's own array (`_device_framework`, exact type identity), every array the call answers is handed to
# that library through DLPack: the library's own `from_dlpack` over the core's output bytes (a NumPy array or this
# package's Array: no copy). A NumPy input, a list, a pandas / Polars / pyarrow input and every other input are
# answered as before. Mixed inputs: the first array argument's library decides. A scalar, a string, an estimator and
# None are returned as they are; a tuple or list of outputs is walked (its items only). Device (lane w1452): a call
# given an array on a GPU answers arrays on that GPU, those the core left there (`_DeviceOutput`, no copy) and those it
# answered in host memory alike, in every form an answer has (`_DeviceAnswer`).

#: {library: its own from_dlpack} (looked up in sys.modules: the caller's input proves the library is imported)
_FROM_DLPACK = {
    "torch": lambda a: sys.modules["torch"].from_dlpack(a),
    # lane adopt-py: a CuPy array lives only in device memory, so a host answer becomes one by CuPy's own copy
    # (cupy.asarray; its from_dlpack takes no host memory); every other library borrows the host answer
    "cupy": lambda a: sys.modules["cupy"].asarray(a),
    "jax": lambda a: sys.modules["jax"].dlpack.from_dlpack(a),
    "jaxlib": lambda a: sys.modules["jax"].dlpack.from_dlpack(a),
    "tensorflow": lambda a: sys.modules["tensorflow"].experimental.dlpack.from_dlpack(a.__dlpack__()),
}


#: {library: its from_dlpack for an output on the device}, where that is not its `_FROM_DLPACK` (CuPy's above copies a
#: host answer to the device)
_FROM_DEVICE = {"cupy": lambda a: sys.modules["cupy"].from_dlpack(a)}
#: lane w1452: {library: its call that puts its host array on the device of another} (PyTorch's and CuPy's are in
#: `_answer_library`; MAX's is registered by mojolearn.adapters.max)
_TO_DEVICE = {
    "jax": lambda a, like: sys.modules["jax"].device_put(a, next(iter(like.devices()))),
    "jaxlib": lambda a, like: sys.modules["jax"].device_put(a, next(iter(like.devices()))),
}


def _first_array(arrays):
    """The first array of a call's arrays (a sequence, or a dict of named arrays: its first value), skipping None.
    Read once per call."""
    if isinstance(arrays, dict):
        arrays = arrays.values()
    for a in arrays:  # small-loop(the call's array arguments, until the first given one)
        if a is not None:
            return a
    return None


def _answer_library(obj):
    """The library whose arrays the call answers in (`_FROM_DLPACK`'s key), or None (answered as before). One dict
    lookup per call (`_device_framework`: two)."""
    if obj is None:
        return None
    root = _device_framework(type(obj))
    if root not in _FROM_DLPACK:
        return None
    if root == "torch" or root == "cupy":
        # audit adopt-py (item 3): a DEVICE input is
        # answered on ITS device, an answer the core made on the host moved there by its own library (PyTorch
        # `.to(device)`, CuPy `cupy.asarray` under the
        # input's device), as the same-type rule promises; was a host tensor for a CUDA input, and a CuPy answer on
        # the current device. The input's exact type was admitted (`_device_framework`), so reading its `device` runs
        # no caller code. One attribute read per call of these two libraries only
        device = obj.device
        if root == "torch" and device.type != "cpu":
            return _DeviceAnswer(lambda a: sys.modules["torch"].from_dlpack(a).to(device), root)
        if root == "cupy":
            def to_device(a):
                with device:
                    return sys.modules["cupy"].asarray(a)
            return _DeviceAnswer(to_device, root)
    elif _on_device(obj):  # (JAX, MAX: their own from_dlpack takes a host answer and a device one)
        move = _TO_DEVICE.get(root)
        return _DeviceAnswer(_FROM_DLPACK[root] if move is None else (lambda a: move(_FROM_DLPACK[root](a), obj)), root)
    return root


class _DeviceAnswer:
    """`_answer_library`'s answer for a device input (audit adopt-py, item 3): the one library call that puts a host
    answer on the input's device. Read by `_same_type` in place of `_FROM_DLPACK[root]`. Lane w1452: and `adopt`, the one
    that takes an answer the core left on the device (`_DeviceOutput`: its memory, no copy)."""
    __slots__ = ("convert", "adopt")

    def __init__(self, convert, root):
        self.convert, self.adopt = convert, _FROM_DEVICE.get(root) or _FROM_DLPACK[root]


def _device_answer(obj):
    """Lane w1452: `_answer_library` of `obj` when it lies on a device, else None: for the forms of a call whose answer to a
    host tensor is NumPy's (a fit's output, a RESULT method's fields) and stays so. Two dict lookups for a NumPy array."""
    root = _answer_library(obj)
    return root if type(root) is _DeviceAnswer else None


def _device_among(arrays):
    """Lane w1452: `_device_answer` of the first device array among a function's (an array, or a list, tuple or dict of
    them): whose library takes the outputs left on the device when the first array is a host one. Read only after a call
    that left one there (`_DEVICE_LEFT`)."""
    for a in arrays:  # small-loop(the call's array arguments)
        t = type(a)
        found = _device_among(a) if t is list or t is tuple else (
            _device_among(a.values()) if t is dict else _device_answer(a))
        if found is not None:
            return found
    return None


def _answered(value, root):
    """A method's answer in the caller's array library (`_same_type`) when its first array argument chose one, else as
    it is: one compare for every other call."""
    return value if root is None else _same_type(value, root)


def _same_type(value, root):
    """`value` with every NumPy array / Array in it (itself, or the items of a tuple / list of outputs) made the
    caller's library's array by its own from_dlpack (no copy). Driver loop over the call's outputs only. Lane w1452: for a
    device input (`_DeviceAnswer`) every form of an answer is walked, a named tuple, a dict and a record too, and an
    output the core left on the device is adopted where it lies."""
    there = type(root) is _DeviceAnswer
    convert = root.convert if there else _FROM_DLPACK[root]

    def one(a):
        t = type(a)
        if there:
            if t is _DeviceOutput:
                return root.adopt(a)
            if t is SparseOutput:  # (its parts go back in as a sparse matrix's, from host memory: only what lies there)
                return t(*(one(x) if type(x) is _DeviceOutput else x for x in a))  # driver-loop: over its four parts
            if t is not tuple and issubclass(t, tuple) and hasattr(t, "_fields"):
                return t(*(one(x) for x in a))  # driver-loop: over the call's outputs
            if t is dict:
                return {k: one(v) for k, v in a.items()}  # driver-loop: over the call's outputs
            if issubclass(t, _Record):
                for k in list(a):  # driver-loop: over the call's outputs
                    a[k] = one(a[k])
                return a
        if t is Array or (_NDARRAY is not None and t is _NDARRAY):
            # audit interchange: only numbers and booleans have a DLPack form; an answer of strings (a classifier's
            # str classes), objects or date-times stays the array it was before (scikit-learn's array-API rule keeps
            # such classes in NumPy too), and an answer the library cannot borrow (DLPack's own refusal, BufferError:
            # read-only memory under a 0.x consumer, a dtype the library has no type for) is answered as before
            kind = a.typestr[1] if t is Array else a.dtype.kind
            if kind not in "biufc":
                return a
            try:
                return convert(a)
            except BufferError:
                return a
        if t is tuple:
            return tuple(one(x) for x in a)  # driver-loop: over the call's outputs
        if t is list:
            return [one(x) for x in a]  # driver-loop: over the call's outputs
        return a
    return one(value)


# (Deleted, lane interchange: `_dlpack_lent`, the DLTensor read in Python (its dtype, vendor and stride tables). The
# core reads the managed tensor, given as itself since lane w691: `_dlpack_in`.)


# (Deleted, lane w683 (task L3 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md, Design 1): `_program_output_specs`
# (the io JSON parsed for the output shapes and dtypes), `_torch_empty` and MAX's `_max_empty` (the framework allocating
# one output per program output), and the n_in + n_out block. The core allocates each output on the inputs' device and
# answers RESULT device fields (capi MOJOLEARN_LAYOUT_DEVICE in a field's dtype word), so every language gets the same
# outputs from the same C call; this adapter only wraps each one in the input's framework, `_device_output`.)


def _device_run(call, arrays, wrap, stream):
    """A Program's run on device arrays: every array of the run lent as its DLPack tensor (a host one among them is
    passed as it is and the core refuses the mix in words), the call made with the n_in inputs only and the caller's
    stream handle (`call(block, stream)`: the core waits on that stream before it reads, lane w687; 0 when the framework
    gave none and synchronized instead), and each output the core made on the device (a `_DeviceOutput`) wrapped by the
    input's framework (`wrap`: its own from_dlpack, no copy): one, or a tuple. Driver loops over the program's inputs
    and outputs, once per call."""
    block = []
    keep = []
    for a in arrays:  # driver-loop: over the run's input arrays
        lent = _device_array(a)
        block.append(a if lent is None else lent)
        keep.append(lent)
    answer = call(tuple(block), stream)
    del keep
    if type(answer) is tuple:
        return tuple(wrap(o) for o in answer)  # driver-loop: over the program's outputs
    return wrap(answer)


def _torch_stream(first):
    """Lane w687 (ABI 17): the stream handle PyTorch wrote `first` on (its device's current stream,
    torch.cuda.current_stream(device).cuda_stream), which the core waits on itself. PyTorch's legacy default stream has
    the handle 0, which the core reads as "already synchronized": for it alone this stream (not the whole device) is
    synchronized here and 0 passed. Was `_torch_synchronize`, the device-wide synchronize before every run."""
    current = sys.modules["torch"].cuda.current_stream(first.device)
    handle = int(current.cuda_stream)
    if handle == 0:
        current.synchronize()
    return handle


#: THE FRAMEWORKS whose device arrays a run takes: {top-level module: stream_of(first)}: the stream handle the
#: framework wrote the inputs on (the core waits on it), or 0 after the framework synchronized itself (a framework that
#: gives no handle). The outputs are wrapped by its `_FROM_DLPACK` entry. PyTorch's here; MAX's registered by
#: mojolearn.adapters.max when it is imported.
_DEVICE_FRAMEWORKS = {"torch": _torch_stream}


# ---- lane w683 (ABI 17): A RESULT FIELD ON THE DEVICE (capi MOJOLEARN_LAYOUT_DEVICE in its dtype word: a Program's run
# on device arrays, the outputs the core allocated). The core hands it out as a DLPack tensor over its device bytes
# (capi mojolearn_result_dlpack: kDLCUDA / kDLROCM, writable), which holds the RESULT's device bytes until its deleter
# runs; read while the RESULT is live (`_result_field`), so the RESULT's free after the call leaves them to the export.
# `_DeviceOutput` gives the capsule ONCE to the framework that consumes it (PyTorch's, MAX's, CuPy's from_dlpack); a
# capsule never consumed is released by its destructor (`_capsule_destructor`: the deleter, once). Layout only.

_result_dlpack_c = _C["mojolearn_result_dlpack"]
#: lane w1452: how many outputs left on the device this process has read (`_function_call` compares it across its call)
_DEVICE_LEFT = [0]


class _DeviceOutput:
    """One output of a run on device arrays, on the device: a DLPack producer for a framework's from_dlpack. The data
    is complete when it is made (the core synchronized its own queue before the call returned), so `stream` asks for
    nothing to wait on."""
    __slots__ = ("_capsule", "_device")

    def __init__(self, capsule, device):
        self._capsule, self._device = capsule, device

    def __dlpack__(self, *, stream=None, max_version=None, dl_device=None, copy=None):
        if copy:
            raise _coded(BufferError, "a device output is exported without a copy (copy=True is not served)")
        if dl_device is not None and tuple(dl_device) != self._device:
            raise _coded(BufferError, "this output is on device %r; it is not exported to %r" % (self._device, dl_device))
        capsule, self._capsule = self._capsule, None
        if capsule is None:
            raise _coded(BufferError, "this device output was handed to a framework already")
        return capsule

    def __dlpack_device__(self):
        return self._device


def _device_output(result, name):
    """RESULT field `name`, which lives on the device, as a `_DeviceOutput` over the core's DLPack export (DLPack 0.x,
    the "dltensor" capsule every framework consumes). Its device (DLPack's device type and id) is read from the managed
    tensor's DLDevice words. One core call per output."""
    managed = c_int64(0)
    rc = _result_dlpack_c(result, name.encode("utf-8"), 0, byref(managed))
    if rc:
        _raise("mojolearn_result_dlpack", rc)
    _DEVICE_LEFT[0] += 1
    device = (ctypes.c_int32.from_address(managed.value + 8).value,
              ctypes.c_int32.from_address(managed.value + 12).value)
    return _DeviceOutput(_CAPSULE_NEW(managed.value, _DLTENSOR, _CAPSULE_DESTRUCTOR), device)


def _on_device(a):
    """Whether `a` lives on a device (its DLPack device is not host memory): one probe call, made only for a device
    framework's own class (`_device_framework`, audit owed-py: was any object's `__dlpack_device__`)."""
    t = type(a)
    if _device_framework(t) is None:
        return False
    probe = getattr(t, "__dlpack_device__", None)
    return probe is not None and int(probe(a)[0]) not in _DL_HOST


#: Py_TPFLAGS_HEAPTYPE: a type made by a class statement (a user's), not a static extension type
_HEAP_TYPE = 1 << 9


def _native_type(cls, module, name):
    """Whether `cls` is the static extension type `module.name`: its metaclass exactly `type` and not a heap type, so
    no user class and no metaclass hook answers the immutable reads that follow."""
    return (type(cls) is type and not (cls.__flags__ & _HEAP_TYPE)
            and cls.__module__ == module and cls.__name__ == name)


def _torch_admitted():
    """PyTorch's module for run_torch, admitted WITHOUT RUNNING ANY OF ITS HOOKS (lane parity-tests, 2026-12-09:
    the old door's admission, e8b04101e1^ bindings/autograd_torch_program_pyapi_door.mojo:150-275, which the ported
    python_capi/tests/test_torch_program_module_admission.py found missing): `torch` and `torch._C` exact modules
    (never a module subclass, whose __getattribute__ would run), their namespaces read through __dict__ (never a
    module-level __getattr__), the allocator's native function container, and the native dtypes with their own
    float32 / int32. A replaced one is refused by TypeError before any tensor is read or any output allocated. Once per
    run_torch call (a few dictionary reads), outside every loop; a caller of any other method pays nothing."""
    modules = sys.modules
    # the ordinary loaded-module dictionary, as the old door required (`_torch_artifact_base`): a dict subclass's
    # get would be a hook
    if type(modules) is not dict:
        raise _type_error("run_torch requires the ordinary loaded-module dictionary: sys.modules was replaced")
    torch = modules.get("torch")
    if torch is None:
        import torch  # noqa: F401  (a caller of run_torch has PyTorch: its inputs are tensors)
        torch = modules["torch"]
    native = modules.get("torch._C")
    if type(torch) is not types.ModuleType or type(native) is not types.ModuleType:
        raise _type_error("run_torch requires PyTorch's own modules: sys.modules['torch'] or sys.modules['torch._C'] "
                        "was replaced")
    public, fields = vars(torch), vars(native)
    if public.get("_C") is not native:
        raise _type_error("run_torch requires PyTorch's own modules: torch._C was replaced")
    if not _native_type(type(fields.get("_VariableFunctions")), "torch._C", "_VariableFunctionsClass"):
        raise _type_error("run_torch requires PyTorch's native function container: torch._C._VariableFunctions was "
                        "replaced")
    dtype = public.get("dtype")
    if not _native_type(dtype, "torch", "dtype"):
        raise _type_error("run_torch requires PyTorch's native dtype: torch.dtype was replaced")
    f32, i32 = public.get("float32"), public.get("int32")
    if type(f32) is not dtype or type(i32) is not dtype or str(f32) != "torch.float32" or str(i32) != "torch.int32":
        raise _type_error("run_torch requires PyTorch's native dtypes: torch.float32 or torch.int32 was replaced")
    return torch


def _torch_run(est, call, tensors, stream=0):
    """run_torch (lane old-python-core r2 F4; lane forms-c the device route): host tensors are lent through their
    detached views and the outputs answered as host tensors (`_torch_answer`); arrays on a GPU (PyTorch tensors, MAX
    buffers with mojolearn.adapters.max imported) are lent as device arrays and the outputs made by the core on their
    device, each wrapped by the framework's from_dlpack (`_device_run`; audit w683a: was "allocated by their
    framework"). One DLPack device probe per input per call decides which; a caller of any
    other method pays nothing. PyTorch's namespace is admitted first, hook-free (`_torch_admitted`), wherever PyTorch
    answers the call (the host route, the PyTorch device route)."""
    first = next((t for t in tensors if _on_device(t)), None)
    if first is None:
        torch = _torch_admitted()
        return _torch_answer(call(tensors, stream), tensors, torch)
    framework = _device_framework(type(first))  # (audit owed-py: by exact type, never the class's declared module)
    if framework == "torch":
        _torch_admitted()
    stream_of = _DEVICE_FRAMEWORKS.get(framework)
    if stream_of is None:
        raise _type_error("run_torch: a device array of %s cannot be run here: its framework is not admitted for a "
                        "device run (PyTorch tensors, or MAX buffers with mojolearn.adapters.max imported); copy it "
                        "to the host first" % framework)
    # lane w683: the outputs are the core's, on the inputs' device, wrapped by the framework's own from_dlpack. Lane
    # w687: the caller's `stream`, else the framework's current stream (the core waits on it; nothing synchronized here
    # unless the framework gives no handle: `_DEVICE_FRAMEWORKS`)
    return _device_run(call, tensors, _FROM_DLPACK[framework], stream if stream else stream_of(first))


def _torch_answer(value, tensors, torch=None):
    """A torch-form method's answer as PyTorch tensors: each output array by torch.from_numpy (no copy; the array is
    the call's own), a tuple of outputs as a tuple. The outputs are host tensors (the inputs were host tensors: a
    device input takes `_device_run`). `torch`: the module `_torch_admitted` gave (run_torch); else it is admitted
    here."""
    if torch is None:
        torch = _torch_admitted()
    # lane interchange: the one output path of every PyTorch answer (`_same_type`: torch.from_dlpack over the core's
    # output, no copy); was torch.from_numpy(numpy.ascontiguousarray(a)) here, torch.as_tensor without NumPy
    return _same_type(value, "torch")


# (Deleted, lane thin5-core D3: `_per_key`, `_chains`, `_unchain`, the bayes diagnostics' dict of arrays and (chain,
# draw, *shape) layout. The core loops the dict's keys (core/function_call.mojo `_per_key_call`, var_names its
# selection, origin/main's refusal words), folds the parameter axes ("fold_tail") and answers in their shape
# ("tail_of": a number for a (chain, draw) array). `_function_call` sends a dict as named items ("per_key").)


# (Deleted, lane py-thin (core10 M5): `_number_or` and `_numbers_items`; the core refuses a non-number item in the
# param's item words and reads a non-number undefined_returns value as its NaN: SchemaParam.item_text / undefined_any.)


# (Deleted, audit runtime-decisions: `_undefined_as`, the NaN test that returned the caller's object for an undefined
# result. The core answers it as the explicit absent value (metrics FnOut.absent, MOJOLEARN_DTYPE_NONE) and the
# generated wrapper returns the argument the schema's "undefined_returns" names.)


def _arg_form(v, form, text=None):
    """Lane wiring-core: a function argument laid out by the manifest's form (layout only): "name" (a type or a
    numpy dtype as the text of its name: contingency_matrix's dtype), "record" (an object or result's attributes as a
    dict: mpnn's graph), "list_back" (a list / tuple item comes back a list: resample). `text` the refusal words."""
    if form == "name":
        if isinstance(v, type):
            return v.__name__
        if _np is not None and isinstance(v, _np.dtype):
            return v.name
        return v
    if form == "record":
        if v is None or isinstance(v, dict):
            return v
        items = (v._asdict().items() if hasattr(v, "_asdict") else
                 vars(v).items() if hasattr(v, "__dict__") else None)
        if items is None:
            return v
        # (the object's arrays only: a count or a name it also carries is no array of the list)
        return {k: x for k, x in items if not k.startswith("_") and hasattr(x, "shape")}
    raise _value_error("mojolearn:no argument form %r" % (form,))


def _structured_y(y):
    """Lane wiring-core (parity-main G14 W9): a structured y of two fields (event, time), event first (the fields'
    order, as origin/main read them), given as its columns: each field's strided view (`_Columns`, no copy); the core
    stacks them into the n x 2 y (audit runtime-decisions; was NumPy's column_stack here). Any other y as given."""
    names = getattr(getattr(y, "dtype", None), "names", None)
    if names and len(names) == 2:
        return _Columns((y[names[0]], y[names[1]]))
    return y


# (Deleted, lane thin4-core D1 a: the ten rank forms `_is_vector`, `_row_of`, `_scalar_if`, `_rank_of`, `_column_of`,
# `_in_rank`, `_shape_of`, `_flat_column`, `_lead_rows`, `_in_shape`. X goes as the caller holds it (its strided
# descriptor, any rank); the core takes it in the method's form (SchemaMethod.x_vector: capi `_strided_in` /
# `_x_form_rows`) and answers in X's terms: mojolearn_member_output_form_x sizes a dst in X's shape (`_apply`), a
# RESULT answer is laid out by the core (capi `_x_answer_result`).)


# (Deleted, lane runtime-decisions: `_series_of` and `_exog_rows`, the regressors' layout by the series count; the core
# takes exog in the caller's rank and lays it out: core/member_call_forms.mojo `member_call_exog`,
# tsa/forecast_member.mojo `forecast_exog_rows`, for every adapter.)


def _kw_given(given, mapping, vtype=""):
    """A mapping's entries as more keywords of the call, by name, beside the method's own given keywords: Python's
    **fit_params (the manifest's "fit_keywords_of": no type of their own; the core reads them by the nested
    estimator's fit view, which refuses an unknown name in that estimator's words), or Python's ONE dict argument
    whose entries ARE the call's keywords (genfix round 8, "dict_keywords" + "python_dict_keyword": a state dict, one
    array per name, `vtype` "array"; the core checks every name and shape in its own words). Layout only. (lane
    py-thin: `_dict_given` merged into this.)"""
    out = list(given or [])
    for k, v in dict(mapping).items():
        out.append((str(k).encode("utf-8"), v, vtype))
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
        raise _type_error("the state must be a dict (the one get_state / state_dict returns), got %s"
                        % type(mapping).__name__)
    return mapping.get(key, default)


def _dict_of_array(v):
    """adapters3 (leftovers3 W-LO14): whether an entry of a "dict_of" dict (fit_params / predict_params) is an array
    entry, sent in the named array block, rather than a number entry of the DICT (a bool, int, float or None).
    Selection only."""
    return v is not None and not isinstance(v, (bool, int, float))


def _dict_of_block(declared, dicts):
    """adapters3 (leftovers3 W-LO14; the conformal classes' fit(X_train, y_train, fit_params)): the method's named
    array block: its declared arrays under their names, then every array entry of each dict param (fit_params,
    predict_params) under its key (a key both dicts give is one array, the first given). The core's `_keywords` finds
    each entry by key. Layout only, once per call."""
    block = dict(declared)
    for d in dicts:  # driver-loop: over the method's dict params (one or two)
        if not isinstance(d, dict):
            continue  # (None: nothing sent; any other value the core refuses in its words through _dict_of_value)
        for k, v in d.items():  # driver-loop: over the dict's entries (a few)
            if _dict_of_array(v) and str(k) not in block:
                block[str(k)] = v
    return block


def _dict_of_value(d):
    """adapters3 (leftovers3 W-LO14): a "dict_of" dict param's value as the C form takes it: a DICT naming every entry,
    a number entry as its number (None the NONE NaN, W-LO9), an array entry 0.0 (its array is in the block under its
    key, `_dict_of_block`, and the core reads it from there). None and a non-dict value go as they are (the core
    refuses a non-dict in its own words). Layout only."""
    if not isinstance(d, dict):
        return d
    return {str(k): (0.0 if _dict_of_array(v) else (_NONE_NAN if v is None else float(v))) for k, v in d.items()}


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


def _step_items(key, v, vtype):
    """How a fit's keyword that goes to a fit below it (`_kw_given`: a Pipeline's step's, a searched or a selected
    estimator's) travels: 3, a tuple of arrays, its eval_set or validation_data whatever estimator takes it; 0, an array
    that no keyword value carries, a sparse matrix or one of rank 3 (a recurrent network's h_0); -1, a value like any
    other. The core finds the estimator and reads or refuses it."""
    if key.endswith((b"__eval_set", b"__validation_data")):
        return 3
    if vtype != "":  # (the method's own keyword)
        return -1
    if key in (b"eval_set", b"validation_data"):
        return 3
    return 0 if _sparse_layout(v) is not None or len(getattr(v, "shape", ()) or ()) > 2 else -1


def _keyword_array_block(slot, kw):
    """lane parity29: a non-fit method's keyword ARRAYS (`slot.array_kw`: Sequential.predict's lengths, graph,
    graph_weight) taken out of its given keywords (`_given`'s (key bytes, value, vtype)) into mojolearn_member_call_named's
    array block under their names (the core matches the names to the declared order, `_array_block`); None not sent.
    Returns (the other keywords, (n, keys, arrays, ranks, shapes, dtypes, keep)). Once per call, over the call's few
    keywords; the arrays are passed by pointer in their own dtype (the core casts once)."""
    pairs, rest = [], []
    for key_b, v, vtype in kw:
        key = key_b.decode("utf-8") if isinstance(key_b, bytes) else key_b
        items = slot.array_kw[key] if key in slot.array_kw else _step_items(key.encode("utf-8"), v, vtype)
        if items == -1:
            rest.append((key_b, v, vtype))
        elif v is None:
            continue
        elif items:
            # lane wire-gen2 (lack-a2 W10): a fit's tuple keyword (its item count `items`), or a list of such tuples
            # (Python's eval_set), its items in order under the repeated key. (lane py-thin, core10 M6: the core counts
            # the tuples of an "array_one" keyword and refuses in the schema's words, capi `_array_one_refusal`)
            for t in (v if isinstance(v, list) and v and isinstance(v[0], (tuple, list)) else [v]):
                for a in t:
                    pairs.append((key, a))
        else:
            pairs.append((key, v))
    specs = tuple((key, 0, (), False, False) for key, _ in pairs)
    na, _k, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(specs, tuple(a for _, a in pairs))
    akeys = (c_char_p * na)(*[key.encode("utf-8") for key, _ in pairs]) if na else None
    return rest, (na, akeys, aaddr, aranks, ashapes, adtypes, (akeep, akeys))


def _rebuild_from_state(cls, params, state):
    """Pickling of a class with no model file (nn2b2: an optimizer, a schedule): a new object of `cls` from its
    get_params(), then its state_dict() loaded back."""
    obj = cls(**params)
    if state is not None:
        obj.load_state_dict(state)
    return obj


def _reduce_from_state(obj):
    """`__reduce__` of a class with no model file whose state is its state_dict() (the generated classes' form): its
    get_params() and its state_dict(), or None when the core refuses the state_dict of an UNFITTED model (an RNN /
    LSTM / GRU before fit: there is no state to carry, and the copy is the same unfitted model made from its
    parameters, as pickling of every other unfitted estimator gives). Lane fix-py (round5 test_boundary_device
    test_clone_and_pickle_carry_the_device: six recurrent classes raised NotFittedError from pickle.dumps). One
    state_dict call per pickling, as before."""
    try:
        state = obj.state_dict()
    except NotFittedError:
        state = None
    return (_rebuild_from_state, (type(obj), obj.get_params(deep=False), state))


def _fs_path(x, what):
    """A path argument as its text WITHOUT invoking a caller's __fspath__ hook (lane thin6-core, item 3; AGENTS.md
    "No calls back into Python", the old door's admission): a str as it is, bytes decoded by the file system's
    encoding, a pathlib path by the standard library's own method; any other os.PathLike refused in words naming the
    native form. One type test per path argument."""
    t = type(x)  # (fix-py audit: by type(), never isinstance(), which ran a caller's `__class__` property)
    if issubclass(t, str):
        return str.__str__(x)  # (a str subclass as the plain text it holds: its hooks never run)
    if issubclass(t, bytes):
        return os.fsdecode(bytes.__getitem__(x, slice(None)))
    if issubclass(t, _PurePath) and _type_lookup(t, "__fspath__") is _PurePath.__fspath__:
        return os.fspath(x)
    raise _type_error("%s: an object of type %s is not read through its __fspath__ hook; pass the path as str "
                    "(os.fspath(obj)) or a pathlib.Path" % (what, _TYPE_NAME(t)))


def _pack_value(named, key, x, vtype, reading=None):
    """`_pack` with the readings of the wave-1 surface (the manifest's param "reading" / "path"): a tensor list as
    TENSORS, a path-like object as its text (os.fspath, C58), a list of byte strings as BYTES; anything else `_pack`.
    (fix-py audit, EXACT-TYPE ADMISSION: every test by type(): isinstance() ran a caller's `__class__` property; a
    list / tuple subclass is read through the base type's slots, once, here.)"""
    if _is_seq(x):
        x = _plain_seq(x)
    t = type(x)
    if id(t) in _TENSOR_IDS:
        if reading == "argument":
            raise _TensorGiven(key.decode("utf-8", "replace"), x._session)  # lane w885: a function's value
        # lane w647: a generated tensor object (ops.Tensor) is the session handle it holds (`_TENSOR_IDS`)
        x = int.__int__(x)
        t = int
    elif reading == "tensor_or_number" and (id(t) in _INT_IDS or id(t) in _REAL_IDS):
        # lane w647 (manifest "tensor_or_number": torch.pow's exponent, torch.clamp's bounds): a plain Python or NumPy
        # number is the NUMBER (a FLOAT), a tensor object (above) the tensor's id: `s.pow(x, 2)` is x squared, as
        # torch.pow(x, 2). The core reads which by the value's kind
        x = float(x)
        t = float
    if reading == "tensor" and (t is list or t is tuple):
        return _pack_tensors(named, key, x)
    if reading == "json_text" and issubclass(t, _Estimator) and callable(getattr(x, "to_dict", None)):
        # lane leftovers-b (parity-main G03 W8): a state whose class answers its document as a dict (models.HFConfig)
        # goes as that dict, the core's own answer (models.plan_for(HFConfig), as origin/main's config.py took)
        x = x.to_dict()
        t = type(x)
    if reading in ("json_text", "tree") and issubclass(t, (dict, list, tuple)):
        # ABI 14 (core-params row 11): a structured value the core reads as JSON text goes as ONE TREE value; the core
        # writes the JSON (a path-like value of a param that takes a dict OR a file is its path, below). Lane w712a: a
        # list of tuples too ("tuple_items": load_weights' names), as every language sends it (was: each tuple's fields
        # joined at "\x1f" here, for the core to split)
        return _pack_tree(named, key, x)
    if not issubclass(t, (str, bytes)) and _type_lookup(t, "__fspath__") is not None:
        x = _fs_path(x, key.decode("utf-8", "replace"))
    elif reading == "path" and t is bytes:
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
    if form == "I64" and _is_seq(x):
        # lane fix-py (round5 test_the_tokenizer_never_reads_a_subclass_hook; EXACT-TYPE ADMISSION): a list / tuple of
        # token ids is read only when it is a plain list or tuple of plain ints (Python's or NumPy's): a subclass's
        # __iter__ or an int subclass's __index__ / __int__ is never run, the value refused in words
        if (type(x) is not list and type(x) is not tuple) or not all(_is_int(e) for e in x):
            raise _type_error("token ids are a plain list or tuple of ints (or an integer array); got a %s holding "
                            "other values (a subclass's Python hooks are never run)" % _TYPE_NAME(type(x)))
        if _np is not None:
            return _np.asarray(x, dtype=_np.int64).reshape(1, len(x))
        return _int64_buffer(x, "X")
    return x


class _Ragged(tuple):
    """A ragged method's X as its ITEMS (lane thin3-core, row 31; manifest "ragged": {"X": "y"}): each item one vector
    in the method's item dtype, sent as the ARRAY LIST of mojolearn_member_call_named's array block (`_named`); the
    core joins them once and makes y their lengths (core/member_call_forms.mojo `member_call_ragged`). Was `_ragged`,
    this adapter's join and its element loop over every id."""


def _ragged_items(items, form):
    """lm1 G4: Python's list of items (texts / byte strings for U8, id sequences for I64) as `_Ragged`: each item
    converted to its C vector as the caller holds it (a text its UTF-8 bytes, bytes a view of them, ids the array they
    are, a list laid out once). The language's containers to C descriptors only: no join, no length."""
    out = []
    # lane fix-py (round5 test_the_tokenizer_refuses_an_input_with_protocol_hooks_before_running_them; EXACT-TYPE
    # ADMISSION): the items are a plain list or tuple (a NumPy array of them too), read by the base type's iteration;
    # any other object is refused unread (its __iter__ / __len__ never run). One type test per call
    if _is_seq(items):
        items = _plain_seq(items)
    elif type(items) is not _NDARRAY:
        raise _type_error("the items must be a list or tuple (of texts, byte strings or id sequences); got a %s (its "
                        "Python hooks are never run)" % _TYPE_NAME(type(items)))
    for it in items:  # driver-loop: over the call's items (one container conversion each; the join is the core's)
        if form == "U8":
            t = type(it)
            if not (t is str or t is bytes or t is bytearray or t is memoryview or id(t) in _STR_IDS):
                raise _type_error("each item is a str or a byte string; got a %s (its Python hooks are never run)"
                                % _TYPE_NAME(t))
            raw = str.__str__(it).encode("utf-8") if id(t) in _STR_IDS else bytes(it)
            out.append(_np.frombuffer(raw, dtype=_np.uint8) if _np is not None else _array_from_bytes(
                raw, "|u1", (len(raw),)))
        else:
            # (lane w711: in the dtype the ids have; the core casts them and refuses one that is not whole or not an
            # int64: core/member_call_forms.mojo `member_call_ragged`. dtype=int64 here cut 1.5 to 1 without a word)
            out.append(_np.asarray(it) if _np is not None else _int64_buffer(it, "X"))
    made = _Ragged(out)
    made.form = form  # the item dtype's manifest name (the block's declared dtype)
    # every item a str: said to the core with the first item's dtype word, so that a vectorizer's `encoding` is not read for
    # them (core/member_call_forms.mojo RAGGED_ITEMS_TEXT)
    made.texts = form == "U8" and len(out) > 0 and all(id(t) in _STR_IDS for t in set(map(type, items)))
    return made


#: a C54 array's role words (wire-core contract A4): input 0, output 1, inout 2
_ARRAY_INOUT_ROLE = 2

#: THE LABEL SETS' one declared array (`_label_sets`): "y", an input of the core reals, required, variadic (one entry
#: per sample, in the declared order: the core reads no key)
_LABEL_SETS = (("y", 0, (), False, True),)


#: lane w703c: the methods that READ a caller's CUDA / ROCm tensors where they lie though they write none of their arrays
#: (an optimizer's replica gradients, its gradients kept for step_device): the tensors go as themselves, as the arrays
#: another method writes do, never as a host copy. The core takes them (core/member_array_block.mojo
#: `member_array_device_method`)
_DEVICE_READ_METHODS = frozenset((b"step_all_reduce", b"grads_to_device"))


#: lane w1452: a Program's `run` takes host arrays and arrays on a GPU beside each other and answers in host memory, so its
#: device arrays go as the host copy their library makes (`_host_formed`); `run_torch` is the form that runs on the device
_HOST_RUN = b"run"


def _block_arrays(specs, given, named_keys=None, lent=False, at_home=False):
    """THE ARRAY BLOCK of mojolearn_member_call_named (C54; wire-core contract A3.1): `specs` the method's declared
    arrays ((name, role, dtype names, optional, variadic), ...); `given` the caller's values in that order (a variadic
    array's value a sequence of arrays, last); `named_keys` the caller's names when the method's arrays are named by
    the caller ("arrays_named": `given` is then a dict). Each array is passed by pointer in its own dtype where the
    method takes that dtype (else converted once, `_function_array`); an INOUT array is passed as it is (the core
    refuses one that is not float32 row-major, in words) with MOJOLEARN_ARRAY_INOUT. `lent`: a device tensor goes as
    itself even in an array the call only reads (`_DEVICE_READ_METHODS`), its library's work waited for once a device;
    any other device tensor goes as itself too, for the core to read where it lies or bring home once (lane w1452), but
    `at_home` (`_HOST_RUN`) and beside a host array the call writes. Returns (n, keys, arrays,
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
    finished = set()  # the devices whose library's queued work this call has waited for (`_device_written`)
    for k, (name, s, a) in enumerate(items):
        if a is None:
            ranks[k], dtypes[k] = 0, DTYPE_F32  # an absent optional array: NULL (Python's None)
            continue
        inout = s[1] == _ARRAY_INOUT_ROLE
        if at_home and not inout and type(a) is not _NDARRAY:
            a = _host_formed(a)
        if inout or lent:
            # lane w701b: a CUDA / ROCm tensor the call WRITES (an optimizer's parameters and gradients) goes as itself,
            # never as the host copy its library makes, whose values the caller would not see; the arrays the call reads
            # beside it (an optimizer's gradients) go the same way. One type lookup per array for a NumPy array
            on_device = _device_written(a, finished)
            if on_device is not None:
                a, lent = on_device, True
            elif inout:
                at_home = True  # (a step writes a host array: what it reads beside it is its library's host copy)
        if type(a) is _DeviceArray:
            # lane forms-c: a caller's device array (`_device_run`); lane w687 (ABI 17): THE DIRECT FORM, the managed
            # tensor's address with MOJOLEARN_LAYOUT_DLPACK (rank and shape unread: the core describes the tensor);
            # the core refuses it for any method but a Program's run and the optimizers' methods that step or register
            # device tensors (core/member_array_block.mojo `member_array_device_method`; one identity test per array)
            keep.append(a)
            addrs[k], ranks[k], dtypes[k], shapes[k] = a.managed, 0, LAYOUT_DLPACK | a.flags, None
            continue
        # lane old-python-core r2 F8: an array of text or categories is THE TABLE X form; the core decides where a table
        # is taken (eval_set's X; lane caps-behind-c: any entry whose pieces are Arrow number columns, a pyarrow / Polars
        # array or table, `_admit_table`) and refuses it anywhere else by name. (lane py-thin, core10 M17: was the
        # "eval_set" name test here.) A numeric array pays `_table_in`'s few type tests
        found = _table_in(a, name)
        if found is not None and found.dtype == X_TABLE:  # (numbers keep the array path below)
            ext = (c_int64 * 2)(found.rows, found.cols)
            keep.append((found, ext))
            addrs[k], ranks[k], dtypes[k], shapes[k] = found.addr, 2, found.dtype, ctypes.addressof(ext)
            continue
        if inout and _np is not None and type(a) is _np.ndarray and not a.flags.writeable:
            # lane w600 (S1; Python's buffer admission, as a torch in-place write to a read-only tensor raises): an
            # array the call writes in place that Python marks read-only (the copies model.parameters() yields) is
            # refused, never written unseen. One type compare and one flag read per written array of a call
            raise _value_error("%s: this call writes the array in place and it is read-only; the arrays "
                             "model.parameters() yields are copies: give the optimizer model.parameters() itself, "
                             "which steps the model's own parameters" % name)
        # (core12 last-py N3: no accept table; the `block=True` keyword, which `_function_array` no longer took since
        # core11 R3 and would have raised TypeError, goes with it)
        found, rank, shape = _function_array(a, name)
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
            raise _NoAttribute(name) from None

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
        # ABI 14 (core-admission row 23): the core's check answers a result object's report in its words (the check
        # function's result_class); nothing is made up here
        from ._generated_functions import FUNCTIONS  # the generated top-level check (imported once, here)
        verdict = FUNCTIONS.get("", {})["check"](None, None, method=method, result_class=type(self).__name__)
        return _json.loads(verdict) if isinstance(verdict, (str, bytes, bytearray)) else verdict


_RECORD_CLASSES = {}


def _record_class(name, doc=""):
    """The result class `name` (one per name in the process: linprog and minimize answer the same OptimizeResult)."""
    cls = _RECORD_CLASSES.get(name)
    if cls is None:
        cls = type(name, (_Record,), {"__doc__": doc or "The result object %s." % name, "__module__": __name__})
        _RECORD_CLASSES[name] = cls
    return cls


def _record_type(name, make, constants, repr_field, doc=""):
    """lane api-fix (api-parity2-b rows 1-2; the manifest's function key "python_record_class"): the Python CLASS a
    function is spelled as (the old lowbit.BF16Weight / Int8Weight): constructing it is ONE call of the function
    `make` (the core's checks and fields), each output an attribute of the instance; `constants` are class
    attributes (BF16Weight.format), `repr_field` the output that is its repr. Layout only: nothing computed."""

    # (audit fix-py-conf: the maker is named as the class, so Python's own argument errors name the class as the
    # constructor's would: "Int8Weight() got an unexpected keyword argument 'bogus'", the core's words; was
    # "_Int8Weight_make() ...". Once, at import)
    make.__qualname__ = name

    def __init__(self, *args, **kwargs):
        made = make(*args, **kwargs)
        fields = made._asdict() if hasattr(made, "_asdict") else dict(made)
        for key, value in fields.items():  # driver-loop: over the result's few named outputs (once per construction)
            object.__setattr__(self, key, value)

    def __repr__(self):
        value = self.__dict__.get(repr_field) if repr_field else None
        if value is None:
            return object.__repr__(self)
        while isinstance(value, (list, tuple)) or (_np is not None and type(value) is _NDARRAY and value.ndim > 0):
            # (w5-python: the repr output is a TEXT field of ONE value, read as a list of one str: that str;
            # test_lowbit_weights_are_classes got "['BF16Weight(shape=(2, 3))']". w10-python: the field is read as a
            # NumPy array of one str too (the previous test took lists only, so the box still printed the brackets).
            # Once per repr, layout only)
            if len(value) != 1:
                break
            value = value[0]
        return value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else str(value)

    body = {"__init__": __init__, "__repr__": __repr__, "__doc__": doc or "The %s object." % name,
            "__module__": __name__}
    body.update(constants or {})
    cls = type(name, (), body)
    try:
        import inspect
        cls.__signature__ = inspect.signature(make)  # help() and introspection show the function's arguments
    except (TypeError, ValueError):
        pass
    return cls


def _function_named(name):
    """The generated function `name` (any module's, a method's body or a public one), for a result method that is another
    call of the core."""
    from ._generated_functions import FUNCTIONS, METHOD_BODIES  # the generated functions (imported once, here)
    for tables in (METHOD_BODIES, FUNCTIONS):
        for table in tables.values():
            if name in table:
                return table[name]
    raise _NoAttribute("mojolearn:no function %r in this library" % (name,))


def _field_method(field):
    """A record method answering its field (lane wiring-core, G08 W2). Lane wiring-rows (the G08 W2 edge): `field` may
    be {"field", "function", "arrays", "param"}: a value of `param` given (not None) is ALWAYS ONE call of that core
    function over the result's named arrays (conf_int at any alpha: logistic_conf_int(params, bse, alpha), the fit's
    own interval body, so the kept alpha answers the kept interval); None answers the kept field. (lane py-thin,
    core10 M10: the kept-alpha compare and its refusal deleted; a method of no function takes no argument.)"""
    spec = field if isinstance(field, dict) else {"field": field}
    function = spec.get("function")

    def get(self, name):
        return self[name] if hasattr(self, "__getitem__") else getattr(self, name)

    if function is None:
        def method(self):
            return get(self, spec["field"])
        return method

    def method(self, alpha=None):
        if alpha is None:
            return get(self, spec["field"])
        # (the core checks the value, in origin/main's words: its kind, then (0, 1))
        answer = _function_named(function)(*[get(self, a) for a in spec.get("arrays", ())],
                                           **{spec.get("param", "alpha"): alpha})
        return _field(answer, spec["field_of_call"]) if spec.get("field_of_call") else answer
    return method


def _make_record(spec, outputs):
    """A record of class spec[0] from `outputs` ({output name: value}): spec = (class name, fields or None (every
    output), ((attribute, part class, {python name: output name}), ...)). A field is an output's name, or a pair
    (python name, output name) where Python's attribute is named otherwise (MedicalImage's `datasets`, the output
    `files`)."""
    name, fields, parts = spec[:3]
    cls = _record_class(name)
    for method, field in (spec[3] if len(spec) > 3 else ()):
        # lane wiring-core (parity-main G08 W2): a method of the class reading one field (cov_params(),
        # conf_int(alpha=None): the field kept at the call's alpha; another alpha is a new call of the function)
        if not hasattr(cls, method):
            setattr(cls, method, _field_method(field))
    # (was: every field read by its python name, so a renamed one, MedicalImage.datasets, was always None)
    rec = cls(((f, outputs.get(f)) if isinstance(f, str) else (f[0], outputs.get(f[1])))
              for f in (fields if fields is not None else outputs))
    for attribute, part, mapping in parts:
        rec[attribute] = _record_class(part)((py, outputs.get(out)) for py, out in mapping)
    return rec


def _growing(record, f, grows, arrays, values):
    """lane w844 (the manifest's "python_grows"): SciPy's incremental mode on a result object (ConvexHull, Delaunay,
    Voronoi: add_points; HalfspaceIntersection: add_halfspaces). `add` is one call of the same function with the rows the
    record holds and those added; the record takes that answer's fields. The core refuses a call that is not incremental,
    in SciPy's words. Layout only."""
    cls = type(record)
    beside = tuple((k, v) for k, v in arrays if k in grows.get("beside", ()))
    object.__setattr__(record, "_again", (tuple(values), beside, dict(arrays).get(grows["rows"])))
    if record.get(grows["rows"]) is None:
        record.pop(grows["rows"], None)  # (not incremental: the answer does not hold its points)
    if hasattr(cls, grows["method"]):
        return

    def add(self, points, restart=False):
        """Add rows after those the answer was made of, and make it the answer of all of them (restart: SciPy's choice of
        starting over, which here is how it is always made)."""
        kept, others, first = self.__dict__["_again"]
        rows = self.get(grows["rows"])
        fresh = _function_call(f, ((grows["rows"], first if rows is None else rows), (grows["added"], points)) + others, kept)
        self.update(fresh)

    def close(self):
        """Take no further points."""
        kept, others, first = self.__dict__["_again"]
        object.__setattr__(self, "_again", (tuple(v for v in kept if v[0] != "incremental"), others, first))
    add.__name__ = grows["method"]
    setattr(cls, grows["method"], add)
    cls.close = close


def _decode_text(value, form):
    """An output the manifest marks "text": "json" (the Python value it encodes), "utf8" (a str), "bool" (Python's bool
    for one value, a bool view of the U8 array otherwise), "uint8" (the U8 array as it is). Decoding, never computing."""
    if value is None or form is None or form == "uint8" or form == "bool":
        # (lane thin6-core, item 7: a "bool" output is answered by the core as MOJOLEARN_DTYPE_BOOL, a method's by
        # core/member_host_door.mojo `_method_text_forms`, a function's by `_nest_outputs`; `_result_field` reads it as
        # Python's bool or a bool array. Deleted: this decoder's astype(bool) / bool() of a U8 field, and its test of
        # the item size that told get_support(indices=True)'s int64 positions apart)
        return value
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


class _IncompatibleKeys(collections.namedtuple("IncompatibleKeys", ["missing_keys", "unexpected_keys"])):
    """load_state_dict's answer, as PyTorch's (torch/nn/modules/module.py _IncompatibleKeys, its repr included)."""

    __slots__ = ()

    def __repr__(self):
        if not self.missing_keys and not self.unexpected_keys:
            return "<All keys matched successfully>"
        return super().__repr__()

    __str__ = __repr__


class _Bunch(dict):
    """A dict whose keys are attributes too, as scikit-learn's `sklearn.utils.Bunch` (lane w707a: the answer of a method
    the manifest marks "python_result" "bunch")."""

    __slots__ = ()

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise _NoAttribute(name) from None

    def __dir__(self):
        return list(self)


def _python_list(form, fields, outputs):
    """A method the manifest marks "python_result" "list" / "lists" / "bytes_list" answers Python's list, as 0.9.0
    did (2026-12-16, lane w407a: `tok.encode(text) == [1, 2]` and `Array.from_list([tok.encode(text)], "<i4")`):
    "list" its one output as a list of ints; "lists" its first output cut by its second (the counts) into one list
    per item (encode_batch); "bytes_list" its U8 output cut at the RESULT's `offsets` field into a list of bytes
    (pretokenize). A change of form only: the values are the core's, never computed here; one pass per call."""
    first = fields.get(outputs[0]) if outputs else None
    if first is None:
        return None
    if form == "list":
        return first.tolist()
    if form == "bunch":
        # lane w707a: cost_complexity_pruning_path's answer as scikit-learn's Bunch; a change of form only
        return _Bunch((name, fields[name]) for name in outputs)
    if form == "lists":
        flat = first.tolist()
        out = []
        at = 0
        for count in fields.get(outputs[1]).tolist():  # (the items, one slice each: a change of form)
            out.append(flat[at:at + count])
            at += count
        return out
    if form == "incompatible_keys":
        # lane w677 (S6): Sequential.load_state_dict's answer as PyTorch's NamedTuple of its two TEXT outputs, each a
        # list of str (torch/nn/modules/module.py _IncompatibleKeys); a change of form only
        second = fields.get(outputs[1]) if len(outputs) > 1 else None
        return _IncompatibleKeys([str(k) for k in first], [str(k) for k in (second if second is not None else ())])
    raw = first.tobytes() if hasattr(first, "tobytes") else bytes(first)
    if form == "text_list":
        # decode_batch: the U8 output cut by its second (each text's byte count); the core made every piece valid
        # UTF-8 under the error policy, so decoding is a change of form only
        out = []
        at = 0
        for count in fields.get(outputs[1]).tolist():  # (the items, one slice each: a change of form)
            out.append(raw[at:at + count].decode("utf-8"))
            at += count
        return out
    cuts = fields.get("offsets").tolist()
    return [raw[cuts[k]:cuts[k + 1]] for k in range(len(cuts) - 1)]


# ---- the method slots (generated, one per offered method; the core's words read ONCE at import)


class _Method:
    """One offered method of one estimator: its core words (mojolearn_estimator_method), read once at import.
    `shape`: its rows output's form: 1 a vector, 2 a matrix, 3 a vector when one target column and the fit's y was a
    vector ("[n,t]"), 0 no rows output."""

    __slots__ = ("estimator", "name", "shape", "op", "fit_output", "inputs", "output", "output_dtype", "role",
                 "query", "flags", "refused", "takes_y", "outputs", "protocol", "output_key", "x_optional",
                 "result_type", "read_all", "nested", "result_object", "xdtype",
                 # lane wire-gen (ABI 13): the admit call form (C59), the array block (C54), the C55 outputs, decoded
                 # texts and wrapped states (lane core-audit: "rank3", read by nothing, deleted)
                 "admit", "arrays", "arrays_named", "out_specs", "texts", "states", "sparse_out",
                 # lane wire-gen2 (lack-a2 W10): {fit keyword: its tuple's item count, 0 one array} of the keywords
                 # whose values travel in the array block; nn3b (2): the outputs a RESULT may leave out
                 "array_kw", "absent",
                 # adapters3 (wire6 W6-3): a RESULT method of python_result "flat_dict" that is no admission
                 # (Sequential.layers): every field read, the dotted names and @nesting as Python's value (_nest_flat)
                 # (lane py-thin, core10 M3: "xform" deleted: every call given X is sized from its descriptor)
                 "flat",
                 # lane adopt-py (core-forms B3): a grid's __iter__ / __getitem__ (the manifest's "grid_candidates"):
                 # the core answers each candidate's values
                 "grid",
                 # (2026-12-16, lane w407a: the manifest's method "python_result" "list" / "lists" / "bytes_list":
                 # Python's list as 0.9.0 answered it, `_python_list`)
                 "python_list",
                 # lane w481 (from w482's doubt): a program's inputs given in input order where they may be named
                 # (`inputs_either`), and a lone per-output output answered as one array or a tuple (`one_or_tuple`)
                 "inputs_either", "one_or_tuple",
                 # MOJOLEARN_CALL_DST_ORDER, or 0: the form's ask of a transformer that has an `order` parameter
                 "ask_order")

    def __init__(self, estimator, name, shape, outputs=(), protocol=None, output_key=None, x_optional=False,
                 read_all=False, nested=None, result_object=None, xdtype=None, admit=False, arrays=(),
                 arrays_named=False, out_specs=(), texts=None, states=None, sparse_out=False,
                 array_kw=None, absent=(), flat=False, grid=False, python_list=None, dst_order=False):
        """`outputs`: the names of a RESULT method's output fields, in the manifest's order; `protocol`: 'len',
        'iter', 'getitem' or 'call' for a method offered as Python's protocol; `output_key`: the key the old surface
        returns the output under (a dict of one entry); `x_optional`: X may be left out (a splitter's split).
        ABI 11 (lane W2-GEN): `read_all` every field of the RESULT is read, by the names the RESULT gives (a rows
        method answered in a RESULT, offer.call_form "result", whose manifest names no output fields); `nested` the
        separator of a nested result ("__": result[a][b] from field "a__b"); `result_object` (class name, ((attribute,
        rank, dtype wanted), ...)): the method answers an object holding those fitted attributes (STL's fit:
        DecomposeResult); `xdtype` "given" (the manifest's X taken in the caller's dtype: never a table, `_x_in`)."""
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
        # "uint8"}; `states` {output: class name} of a state output answered in a RESULT
        self.admit = admit
        self.arrays = tuple(arrays)
        self.arrays_named = arrays_named
        self.out_specs = tuple(out_specs)
        # lane w481: the program's run (ImportedProgram.run, the manifest's one variadic array "arrays", taken "one per
        # declared input in input order, or named by the declared input names"): its inputs by name (a dict) or in input
        # order (one array, or a list / tuple of them), as the public docs call it (`program.run(images)`)
        self.inputs_either = (arrays_named and len(self.arrays) == 1 and self.arrays[0][4]
                              and self.arrays[0][0] == "arrays")
        # lane w481: a method whose ONE output is per-output (a program's run, run_if, run_torch, Session.run: "the
        # program's outputs ... one per program output") answers one array for a one-output program, else a tuple, as
        # the public docs use it (`logits = model.run(images)`) and as run_torch's device route answers; was the list
        self.one_or_tuple = len(self.out_specs) == 1 and len(self.out_specs[0]) > 4 and bool(self.out_specs[0][4])
        self.texts = dict(texts or {})
        self.states = dict(states or {})
        # sparse W.4: a sparse X answers in its own sparse form (the manifest's method "sparse" "output" not dense)
        self.sparse_out = sparse_out
        self.array_kw = dict(array_kw or {})
        self.absent = frozenset(absent)
        self.flat = flat
        self.grid = grid
        self.python_list = python_list
        # (an Array, without NumPy, is row-major)
        self.ask_order = CALL_DST_ORDER if dst_order and _np is not None else 0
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
        self.refused = "RuntimeError: mojolearn: the package is not loaded"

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


class _Required:
    """The default of a required argument that stands after an optional one (torch's gather(input, dim, index)): never sent,
    so the core refuses a call without it. One object, compared by identity."""
    __slots__ = ()

    def __repr__(self):
        return "<required>"

    def __reduce__(self):
        return "_REQUIRED"


_REQUIRED = _Required()


class _Unset:
    """adapters3 (wire6 W6-5): the default object of a named constructor's keyword whose default is None: a keyword
    left out is not sent (the core's own value stands); a None the caller gives is sent (Python's `**params`)."""

    __slots__ = ()

    def __repr__(self):
        return "None"


_UNSET = _Unset()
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
    return _text_answer(_estimator_class, "estimator_class", (state,))


def _class_for(name):
    """The generated class of a core estimator name; for a name this package offers no class for (an estimator the
    Python rule leaves out), a plain holder class made once: it holds and frees the state, answers get_params
    empty and refuses nothing the core does not."""
    cls = _CLASSES.get(name)
    if cls is None:
        cls = type(name, (_Estimator,), {"_NAME": name, "_PARAMS": (), "__module__": __name__,
                                         "__doc__": "A %s state this package offers no class for." % name})
    return cls


def _as_class(value, name):
    """Lane leftovers-b (parity-main G03 W8, the manifest's "python_class"): a function's JSON answer (a dict) as the
    named estimator class, made by name from the fields that are its parameters (`_PARAMS`); a nested dict / list
    goes as its JSON text, the form those parameters take (models.plan_for answers a ModelPlan, as origin/main's
    config.py did). Layout only: the core computed every field."""
    cls = _CLASSES.get(name)
    if cls is None or not isinstance(value, dict):
        return value
    kwargs = {}
    for k in cls._PARAMS:
        if k in value:
            v = value[k]
            kwargs[k] = _json.dumps(v) if isinstance(v, (dict, list)) else v
    return cls(**kwargs)


def _note_nested(nested, values):
    """{state handle: the Python estimator} of the estimators these values pass (one, a list, (name, estimator)
    pairs, a grid's candidate lists, any nested dict / list / tuple), so a value the core answers as a handle (a
    MOJOLEARN_DTYPE_ESTIMATOR field: get_params, a grid candidate) reads back as the object the caller gave. Layout
    only: a driver loop over the values' structure, never their array elements."""
    # (lane fix-py: by type(), EXACT-TYPE ADMISSION: a value's `__class__` property never runs; was isinstance(),
    # which ran it at every construction before the core refused the value. Lane adopt-py (B3): the walk goes into
    # dicts and nested sequences, so a grid's estimator candidates are noted too; `_grid_entries`, the caller's
    # candidate lists kept to map the core's positions back, is deleted: the core answers the values)
    stack = list(values)
    while stack:  # driver-loop: over the values' containers and leaves (their structure)
        v = stack.pop()
        t = type(v)
        if t is list or t is tuple:
            stack.extend(v)
        elif t is dict:
            stack.extend(dict.values(v))
        elif issubclass(t, _Estimator) and v.__dict__.get("_handle"):
            nested[v.__dict__["_handle"]] = v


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
    # ABI 14 (core-params row 20): the core answers every parameter of every state made by name (its default where
    # none was given): no Python default is substituted here. Lane adopt-py (core-forms B4): ONE get_params RESULT for
    # every parameter (was one get_param, and a tree or items read, per parameter); freed on every path
    if cls._PARAMS:
        try:
            values = obj._core_params(False)
        except BaseException:
            obj.close()
            raise
        for name in cls._PARAMS:
            d[name] = values.get(name)
    return obj


def _state_of(pair, cls_name):
    """A NEW STATE the core answered as its (family, handle) words (a dst cell, a RESULT field): an object of its
    class (`cls_name`, else the class the state names), owning the state, not fitted. (lane py-thin: one copy of the
    three outputs' wrap.)"""
    words = pair.tolist() if hasattr(pair, "tolist") else list(pair)
    return _wrap_state(int(words[0]), int(words[1]), _class_for(cls_name) if cls_name else None, fitted=False)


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
        return self._kept(obj, obj._read_attribute(self.key, self.rank, self.want))

    def _kept(self, obj, value):
        """The read kept in the instance dict (later reads a dict hit; a fit clears it). (lane py-thin: one copy of
        the four subclasses' caching lines.)"""
        d = obj.__dict__
        if type(value) is _NDARRAY:
            # lane fix-py (round5 test_a_fitted_array_is_read_only_and_a_replacement_of_its_values_keeps_the_answers,
            # 4; old checks-a): a fitted array is READ-ONLY, as the old package's were: a write into it would change
            # nothing the model answers (the core holds the fit), so it is refused by NumPy; the attribute is replaced
            # by assignment (the core's set_attribute). One flag write per first read
            value.flags.writeable = False
        d[self.name] = value
        d["_cached"].append(self.name)
        return value


# (lane adapters-thin: VALUE_FOLD_PAIRS deleted; explicit folds travel as a TREE)


def _is_record(v):
    """A RECORD argument (lane parity-wiring round 2, parity-large-a W-b): a dict or an object holding named fields
    (read_smiles' result), never an array, a sequence or a text. (audit w1000a: or a sparse matrix whose format the C
    interface's descriptor has no layout for, dia or bsr: sparse.save_npz takes it by its arrays, their names the matrix'
    own attributes)"""
    if getattr(v, "format", None) in ("dia", "bsr") and hasattr(v, "nnz"):
        return True
    if v is None or isinstance(v, (str, bytes, list, tuple)) or hasattr(v, "__array_interface__") \
            or hasattr(v, "__array__") or hasattr(v, "shape"):
        return False  # (an array-like, a DataFrame: the whole argument itself)
    return isinstance(v, dict) or hasattr(v, "__dict__") or hasattr(v, "_fields")


def _part_of(whole, name):
    """A C-only part of `whole`: the record's field `name` when `whole` is a record, else None (not sent)."""
    if not _is_record(whole):
        return None
    return whole.get(name) if isinstance(whole, dict) else getattr(whole, name, None)


def _is_masked(x):
    """Whether x is a numpy.ma.MaskedArray, by its type."""
    return _np is not None and issubclass(type(x), _np.ma.MaskedArray)


def _unmasked(x):
    """The values of an array argument that has a mask beside it (the manifest's "mask_of"): a numpy.ma.MaskedArray's own
    data, or the argument as given. Of a list or tuple of samples, each item's. Layout only."""
    if _is_masked(x):
        return x.data
    if isinstance(x, (list, tuple)) and any(_is_masked(item) for item in x):
        return [_unmasked(item) for item in x]
    return x


def _mask_given(x, mask, name):
    """The mask sent with array argument x: `mask` as given, or the numpy.ma.MaskedArray x's own (none where it masks
    nothing); of a list or tuple of samples, one each."""
    if _is_masked(x):
        if mask is not None:
            raise _type_error("%s is given twice: the array is a numpy masked array, which has a mask" % name)
        return None if x.mask is _np.ma.nomask else _np.ma.getmaskarray(x)
    if isinstance(x, (list, tuple)) and any(_is_masked(item) for item in x):
        if mask is not None:
            raise _type_error("%s is given twice: a sample is a numpy masked array, which has a mask" % name)
        return [_np.ma.getmaskarray(item) if _is_masked(item) else _np.zeros(_np.shape(item), dtype=bool) for item in x]
    return mask


def _as_masked(values, mask):
    """Two outputs as one numpy.ma.MaskedArray (the manifest's "python_masked"), its mask None where nothing is masked, as
    numpy's own; the values as they are where they are no numpy array (an answer that stayed on a device keeps its mask
    beside it: `_function_call`)."""
    marks = _np.asarray(mask) != 0
    return _np.ma.MaskedArray(values, mask=marks if marks.any() else _np.ma.nomask)


def _as_bytes(x, text=""):
    """An array argument lent as its RAW BYTES (count * itemsize, uint8: the manifest's "as_bytes", pretokenize's
    any-buffer data); a value that is not a buffer refused in the manifest's words. Layout only (a byte view)."""
    if x is None or isinstance(x, str):
        return x
    try:
        view = memoryview(x)
    except TypeError:
        raise _type_error((text or "TypeError: text must be str or bytes-like, got {type}").replace(
            "{type}", type(x).__name__).split(": ", 1)[-1]) from None
    if not view.c_contiguous:
        view = Array.from_buffer(x)._view  # (lane w711: the core's one C-order copy, mojolearn_array_contiguous)
    flat = view.cast("B")
    return _np.frombuffer(flat, dtype=_np.uint8) if _np is not None else bytes(flat)


def _shards_flat(parts, shards_text, tensors_text, none_block=False):
    """lane old-python-core r2 F2 (the manifest's "python_shards": parallel_training.ordered_sum_gradients' parts):
    Python's list of shards, each a list of arrays, as the C form's ARRAY LIST (every shard's arrays, shard after shard)
    and each shard's array count. The outer and each inner value must be exactly a list or tuple (no subclass, no
    iteration protocol), refused in the manifest's words as the old door did (bindings/parallel_mlp_native_door.mojo
    `_ordered_sum_container`). Layout only: one pass over the shards, no arithmetic on the arrays. None (the parameter's
    default) is NO array list, as the C form's absent `parts`: the core refuses it in its words ("ordered reduction needs
    at least one shard"), never this layout's container words (w17-python: was refused here as no list, so
    `ordered_sum_gradients()` answered a TypeError the C library never says)."""
    if parts is None:
        return None, None
    if type(parts) is not list and type(parts) is not tuple:
        kind, _, words = shards_text.partition(": ")
        raise (ValueError if kind == "ValueError" else TypeError)(words or shards_text)
    flat, counts = [], []
    for shard in parts:
        if type(shard) is not list and type(shard) is not tuple:
            kind, _, words = tensors_text.partition(": ")
            raise (ValueError if kind == "ValueError" else TypeError)(words or tensors_text)
        if none_block and _np is not None:
            # (audit w1000a, "none_block": scipy.sparse's None for an empty block, which the core knows by the shape
            # (0, 0); without NumPy a None goes on, and the core names that form)
            flat.extend([_np.zeros((0, 0), dtype=_np.float32) if item is None else item for item in shard])
        else:
            flat.extend(shard)
        counts.append(len(shard))
    return flat, counts


def _whole_of(whole):
    """The whole argument itself, or None when it is a record (its parts are sent instead)."""
    return None if _is_record(whole) else whole


def _nested_sequences(x):
    """A list / tuple of non-empty lists / tuples whose items are sequences (lists, tuples, 1-D arrays): Python's
    layout of a nested value by its types only (it travels as ONE TREE; the core reads explicit folds from it). Lane
    adapters-thin: the folds detection, folds words and their refusal (`_is_fold_pairs`, `_fold_pairs_value`) are the
    core's (core/member_param_tree.mojo `tree_fold_words`)."""
    # (lane fix-py: by type(), EXACT-TYPE ADMISSION: an item's `__class__` property never runs)
    def seq(v):
        t = type(v)
        # (fix-py audit: a 1-d array by its type, ndarray (its subclass's ndim read through ndarray's own slot) or
        # this package's Array; getattr(v, "ndim") ran a caller's property)
        if t is list or t is tuple:
            return True
        if _NDARRAY is not None and issubclass(t, _NDARRAY):
            return _NDARRAY.ndim.__get__(v) == 1
        return t is Array and v.ndim == 1
    return (_is_seq(x) and len(x) > 0
            and all((type(p) is list or type(p) is tuple) and p and all(seq(s) for s in p) for p in x))


def _tree_lists(v):
    """A nested value whose array nodes (anything with `tolist`, a NumPy array) are their Python lists, so the TREE
    holds number nodes only (lane parity-wiring: a JSON-text or "tree_value" param has no array block). Layout only.
    (fix-py audit, EXACT-TYPE ADMISSION: by type(), never isinstance() / hasattr(); a dict / list / tuple subclass is
    read through the base type's slots and only NumPy's ndarray, this package's Array, array.array and memoryview are
    made lists: a caller's `tolist` / `items` / `__iter__` / `__class__` never runs; any other leaf stays as it is and
    `_tree_layout` admits or refuses it by its type.)"""
    t = type(v)
    if issubclass(t, dict):
        return {k: _tree_lists(x) for k, x in dict.items(v)}
    if issubclass(t, (list, tuple)):
        made = [_tree_lists(x) for x in _plain_seq(v)]
        return tuple(made) if issubclass(t, tuple) else made
    if _NDARRAY is not None and issubclass(t, _NDARRAY):
        return _NDARRAY.tolist(v)
    if t is Array or t is memoryview or t is _ARRAY_ARRAY:
        return v.tolist()
    return v


#: the characters that name a row of a generated file's doc table, in front of its line (python_template.py
#: `_DocTable.WIDTH`)
_DOC_NAME = 8


def _doc_reader(lines):
    """DOCS WRITTEN ONCE (lane thin6-core, item 4; tools/ops/adapter_templates/python_template.py `_DocTable`): the
    composer of the generated file's docstrings from its one table of distinct lines: the named rows joined by newlines,
    then the closing quotes' indentation, the characters the docstring literal held (Python 3.12 and before; help() and
    inspect.getdoc give the same text on every Python). Called once per class, method and function at import."""
    table = {line[:_DOC_NAME]: line[_DOC_NAME:] for line in lines}

    def doc(rows, indent):
        return "\n".join([table[i] for i in rows.split()]) + "\n" + " " * indent
    return doc


def _doc_writer(doc):
    """The decorator that gives a generated function its docstring, composed by `doc` (`_doc_reader`) from its rows, once
    at import; the function itself is unchanged."""
    def documented(rows):
        def with_doc(function):
            function.__doc__ = doc(rows, 4)
            return function
        return with_doc
    return documented


def _model_sha256(self):
    """The SHA-256 hex digest of the fitted model: the digest of the bytes its model file holds
        (save writes the same bytes), so it identifies the exact model used for a prediction."""
    return str(self._read_attribute(b'model_sha256')[0])


# (one function, the method of every generated class whose model file the core writes)
_model_sha256.__name__, _model_sha256.__qualname__ = "model_sha256", "_Estimator.model_sha256"


def _set_docs(cls, docs, doc):
    """The docstrings of `cls`'s methods, `docs` ((def name, rows, indent), ...) composed by `doc` (`_doc_reader`),
    set once at import on each function (a property's, staticmethod's or classmethod's function and wrapper alike)."""
    for name, rows, indent in docs:  # driver-loop: over the class's methods, once at import
        obj = cls.__dict__.get(name)
        if obj is None:
            continue
        text = doc(rows, indent)
        inner = getattr(obj, "__func__", None) or getattr(obj, "fget", None)
        for target in ((inner, obj) if inner is not None else (obj,)):
            try:
                target.__doc__ = text
            except (AttributeError, TypeError):
                pass


# (Deleted, lane adopt-py (core-forms B1): `_keyed_states`, Python's dict of two core reads zipped (the states and
# another attribute's keys); the core answers keyed states whole, `_KeyedAttribute`.)


# (Deleted, audit runtime-decisions: a first `_field`, shadowed at import by the `_field` defined later in this module,
# which every caller already reached.)


# (Deleted, lane thin4-core D1 f: `_scalar_dict`; RandomStream.state_dict's outputs are declared "rank": 0, so the core
# answers each as a scalar, and the answer form is "dict_of".)


# (Deleted, lane thin4-core D1 f: `_shaped`, Generator.dropout's (y, key). The core lays the values out by their
# "shape_block", in X's shape (x_lead_rows), and answers the pair (y, {seed, stream, p, scale, offset}) in its nesting
# (schema "answer_pair", core/member_result.mojo `member_result_pair_dict`; the key's outputs "rank": 0).)


# (Deleted, lane runtime-decisions: `_rank3`, the staged answer's (rows, t, o) reshape; the core answers it at rank 3,
# schema "staged_by", core/member_present_entry.mojo `_stages_of`, for every adapter.)


def _masked_answer(style, value):
    """A kriging's execute with style 'masked' in PyKrige's form: its outputs as numpy masked arrays, the cells the mask
    left out (NaN in the core's answer) masked. Another style's answer, or any without numpy, as the core gave it.
    Layout only, once per call."""
    if _np is None or type(style) is not str or style != "masked":
        return value
    return type(value)(*(_np.ma.array(v, mask=_np.isnan(v)) for v in value))


def _answer_form(value, form, *args):
    """Lane wiring-core: a method's answer in a Python container the manifest names (layout only): "dict_of" (the
    RESULT's named fields as a dict), "list" (an array's elements as a list), "namespace" (the fields as a
    SimpleNamespace), "node(s)" (WaveletPacket's node objects). Nothing computed. (Deleted, lane thin4-core D1 c: the
    "scalar" form, a one-element answer's element, is the schema's rank-0 output the core answers; "tuple_of_tuples",
    a flat answer cut by its lengths, is the core's list form, `member_result_list_by`. No schema method names either.)"""
    if value is None:
        return None
    if form == "list":
        return value.tolist() if hasattr(value, "tolist") else list(value)
    if form == "namespace":
        items = value.items() if isinstance(value, dict) else (
            value._asdict().items() if hasattr(value, "_asdict") else vars(value).items())
        return types.SimpleNamespace(**dict(items))
    if form == "dict_of":
        if args and args[0] and not isinstance(value, dict) and not hasattr(value, "_asdict"):
            return {args[0]: value}  # (one output: {its name: its value}, get_reconstruction_error)
        items = value.items() if isinstance(value, dict) else (
            value._asdict().items() if hasattr(value, "_asdict") else vars(value).items())
        return dict(items)
    if form in ("node", "nodes"):
        # lane wiring-rows (parity-main G12 W8): origin/main's `_Node` object(s) (python/mojolearn/_signal_api.py:840):
        # the core's path text(s) and the values output (each row one node's for get_level); node_name and level are
        # the path's last character and its length. Layout only: one object per node
        data, paths = _field(value, args[0]), _field(value, "path")
        # (w10-python, fn683: the path TEXT field is read as a NumPy array of str: wp['ad'].path was "['ad']", the
        # str() of that array. Lane w14-core item 5: a level's data is the core's nodes x coefficients field, schema
        # signal.json get_level "shape" "[n,k]": no reshape here)
        if isinstance(paths, str):
            paths = [paths]
        paths = [str(p) for p in paths]  # (np.str_ items as the plain str they hold)
        if form == "node":
            return _wp_node(paths[0] if paths else "", data)
        return [_wp_node(p, data[r]) for r, p in enumerate(paths)]
    raise _value_error("mojolearn:no answer form %r" % (form,))


class _Node:
    """A node of a WaveletPacket: its path ('a', 'ad', ...), node_name, level and coefficients (origin/main's
    `_Node`)."""

    __slots__ = ("path", "node_name", "level", "data")

    def __repr__(self):
        return f"{self.path}: {getattr(self.data, 'shape', None)}"


def _wp_node(path, data):
    """One `_Node` (lane wiring-rows, G12 W8): the four attributes origin/main's door set."""
    node = _Node()
    node.path = path
    node.node_name = path[-1] if path else ""
    node.level = len(path)
    node.data = data
    return node


# (Deleted, lane thin4-core D1 f: `_ordered_answer`, the schedules' config() keys in Python's order with kind and
# device from the object. The core answers "kind" (the class's constant) and "device" (the construction's value) as
# outputs of the call ("given", core/member_host_door.mojo `_given_field`), every field in its order: "dict_of".)


# (Deleted, lane thin4-core D1 d: `_split_by` and `_SplitFields`, a RESULT attribute's values cut by its lengths
# (MultiOutputClassifier.classes_ by class_counts); the core answers the list, SchemaAttribute.split_values /
# split_lengths, core/member_result.mojo `member_result_cut_by`. Its last other caller, `_answer_form`'s
# "tuple_of_tuples", went in D1 c.)


# (Deleted, lane adapters-thin row 1: `_split_cols`; the core cuts a several-output answer, core/member_host_door.mojo)


# (Deleted, lane leftovers-b: `_SpellingOf`, the "spelling_of" attribute wrapper; the core answers the parameter as
# given: core/member_schema_run.mojo `_given_spelling`, every language alike.)


# (Deleted, lane core-asks item 3: `_contain_more`, the "labels_dict" {label: the read} over classes_, the first label
# left out for two labels; the core writes it, core/member_container_result.mojo `_labels_dict`.)


# (Deleted, lane core-asks item 3: `_Contained`, the wrapper of a "labels_dict" read; the core answers {label: the
# read} itself, core/member_container_result.mojo `_labels_dict`, read by the plain `_Attribute` through
# attribute_form's PRESENT_RESULT. Recoverable at this commit's parent.)


class _KeyedAttribute(_Attribute):
    """States keyed by another attribute's values (plan.keyed_states: SurvivalX's fitters_ by causes_), answered whole by
    the core (lane adopt-py, core-forms B1: mojolearn_estimator_present, the NEW states named by the keys' values,
    RESULT_FORM_NAMED_STATES; each wrapped in its class by `_read_result`), as Python's dict, its keys the numbers the
    core states in "@keys", else the texts (lane w712a, deleted: each key's text read as a number by a type stated
    here). One entry call where two reads were zipped (`_keyed_states`, deleted)."""

    def __init__(self, name, doc=""):
        super().__init__(name, -1, -1, doc)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        return self._kept(obj, obj._read_result(self.key, present=True))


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


class _ResultAttribute(_Attribute):
    """A meta-estimator's RESULT attribute (ABI 11, audit-p3-e0b SHARED NEED B: a search's cv_results_, best_params_,
    best_index_, best_score_; named_estimators_, ...) or a HANDLE-VALUED one (the manifest's "state": best_estimator_,
    kernel_, estimators_: each handle wrapped in ITS class, a list attribute as a list; each wrapped estimator owns its
    new state and frees it): read through mojolearn_estimator_result at its first read after a fit (`_read_result`),
    then kept as any fitted attribute. (lane py-thin: `_StateAttribute`, the same read, merged into this.)"""

    def __init__(self, name, doc=""):
        super().__init__(name, 0, -1, doc)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        return self._kept(obj, obj._read_result(self.key))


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


#: lane thin6-core (item 3): the descriptors of FITTED attributes (the core's state), which `_Estimator.__setattr__`
#: refuses to assign (a parameter-backed `_ParamAttribute`, a `_LiveAttribute` and a `_PropertySetter` keep their own
#: assignment); `_Attribute` covers its subclasses (state, result, method, dict, text, ...)
_FITTED_DESCRIPTORS = (_Attribute, _NoneAttribute, _SelfAttribute)


class _MethodAttribute(_Attribute):
    """A fitted attribute Python spells as a zero-argument METHOD (the manifest's "python_method": CNNClassifier's
    weights()): the same by-name read, through a call. Each list item comes in the shape the core answers
    (mojolearn_estimator_attribute_item_shaped: a CNN's weights in their own shapes; lane thin7-core, was the
    `shapes_from` reshape here)."""

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        key, rank, want = self.key, self.rank, self.want
        return lambda: obj._read_attribute(key, rank, want)


class _PropertySetter:
    """A Python property whose assignment is a method of the C form (nn-graph W5: GCNConv's `layer.cached = v` is
    set_cached(v)); reading it reads the fitted attribute of the same name when the class has one, else the value
    last assigned. The adapter forwards; the core checks and stores.

    lane api-fix (api-parity2-a row 22): `inner` is the class's attribute descriptor of the same name (the generated
    class binds the setter after it); a read goes through it (its cached value first when it caches in the instance
    dict), and an assignment drops that cached value so the next read is the core's."""

    def __init__(self, name, method, inner=None, named=False):
        self.name = name
        self.method = method
        self.key = "_set_" + name
        self.inner = inner
        # (lane api-fix) the method takes a NAMED array block (a sequence optimizer's set_state): a list or tuple given
        # is its items named "<name>.<i>" (the core's state slots, training/optim_member.mojo `_set_state`), as the old
        # `opt.state = buffers` took them; a dict goes as it is. Layout only
        self.named = named
        self.__doc__ = getattr(inner, "__doc__", None)
        # a non-data inner descriptor (_Attribute) caches its read in the instance dict; a data one (_LiveAttribute)
        # answers every read itself (decided once here, not per read)
        self.cached = inner is not None and not hasattr(type(inner), "__set__")

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        d = obj.__dict__
        inner = self.inner
        if inner is None:
            if self.key in d:
                return d[self.key]
            if self.name in d:
                return d[self.name]  # (a parameter of the same name: the construction value the instance holds)
            raise _NoAttribute(self.name)
        if self.cached and self.name in d:
            return d[self.name]
        return inner.__get__(obj, cls)

    def __set__(self, obj, value):
        if self.named and isinstance(value, (list, tuple)):
            # (a list of per-parameter dicts, Adafactor's state [{'row_var': r, 'col_var': c}, ...]: "<i>.<key>", the
            # names its state attribute is read by)
            value = {("%d.%s" % (i, k) if isinstance(item, dict) else "%s.%d" % (self.name, i)): v
                     for i, item in enumerate(value)
                     for k, v in (item.items() if isinstance(item, dict) else ((None, item),))}
        getattr(obj, self.method)(value)
        if self.inner is None:
            obj.__dict__[self.key] = value
        elif self.cached:
            obj.__dict__.pop(self.name, None)  # the cached read is stale: the next read asks the core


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


class _TextAttribute(_Attribute):
    """A U8 / TEXT fitted attribute the manifest marks "text": "json" (its JSON document as the Python value) or
    "utf8" (a str), decoded once at its first read after a fit (lm1 G2)."""

    def __init__(self, name, form, doc=""):
        super().__init__(name, -1, -1, doc)
        self.form = form

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        # lane fields-form: the core's ANSWER of the attribute (mojolearn_estimator_present: one TEXT rank 0 for utf8 /
        # json, trailing NULs cut; a BOOL rank 1 for bool) read by the one reader: present 1 + read 1 = 2 calls, as the
        # two-call bytes read was (`_attribute_bytes`, deleted); decoded here as before
        return self._kept(obj, _decode_text(obj._read_result(self.key, present=True), self.form))


class _RaggedAttribute(_Attribute):
    """A list of byte strings (lm1 G5, the manifest's "ragged_lengths": TrainedBpeVocabulary.tokens): the core splits
    the U8 block by its lengths block and serves it as a list attribute; each item read as its bytes."""

    def __init__(self, name, doc=""):
        super().__init__(name, -1, -1, doc)

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        # lane fields-form: the core's ANSWER (mojolearn_estimator_present: a LIST of U8 rank-1 fields) read by the one
        # reader: present 1 + read 1 (2 for more than 16 items: the sizes, then the whole directory), each item copied
        # once from its stored bytes; was the presented form's call and two calls per item
        # (lane w14-core item 3: each item is the core's byte string field, MOJOLEARN_FIELD_BYTES, read as bytes by
        # `_field_of`; the per-item conversion here went)
        return self._kept(obj, list(obj._read_result(self.key, present=True)))


class _Compose:
    """An attribute that is one object made of other fitted attributes and parameters (the manifest's "compose":
    hmmlearn's monitor_ as a ConvergenceMonitor of history / iter / converged and tol / n_iter / verbose). Lane adopt-py
    (core-forms B1): the core composes it (mojolearn_estimator_present: FIELDS, one per Python field name, each
    attribute as presented and each parameter as get_params writes it), read by the one nested reader in ONE entry
    call; this wraps the fields in the object's Python class. (Deleted: the per-field attribute reads, their ranks and
    dtypes, and the parameter lookups in the instance dict.)"""

    def __init__(self, name, doc="", cls_name=None):
        # cls_name (lane wire-gen, misc-b W5): the object's Python class (seqmc.ConvergenceMonitor), made once by name
        self.name = name
        self.key = name.encode("utf-8")
        self.cls = _record_class(cls_name) if cls_name else None
        self.__doc__ = doc

    def __get__(self, obj, cls=None):
        if obj is None:
            return self
        values = obj._read_result(self.key, present=True)
        values = values if isinstance(values, dict) else {}
        return _Attribute._kept(self, obj, self.cls(values) if self.cls is not None else types.SimpleNamespace(**values))


class _Unavailable:
    """A runtime method the class does not offer (the manifest's "model_file": false: the core writes no model file
    for this class, so save / load are not this class's): reading it raises AttributeError with the reason, so
    hasattr() answers False (scikit-learn's available_if form)."""

    def __init__(self, reason):
        self.reason = reason

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, cls=None):
        raise _NoAttribute("%s has no %s: %s" % ((cls or type(obj)).__name__, getattr(self, "name", "method"),
                                                   self.reason))


#: lane fix-py: a state's mask bit (capi/mojolearn_core.h MOJOLEARN_STATE_NO_SET_PARAMS): its class has no set_params
STATE_NO_SET_PARAMS = _W.get("STATE_NO_SET_PARAMS", 1 << 59)


class _NoSetParams:
    """`_Estimator.set_params` as an attribute the instance has only when its state takes set_params: a state whose
    mask (read once after its construction, `_read_mask`) carries STATE_NO_SET_PARAMS raises AttributeError in
    Python's words, so hasattr() answers False, as the old package's specification classes had no set_params. On the
    class it is the function itself (help(), signatures)."""

    def __init__(self, function):
        self.function = function
        self.__doc__ = function.__doc__

    def __get__(self, obj, cls=None):
        if obj is None:
            return self.function
        if obj.__dict__.get("_mask", 0) & STATE_NO_SET_PARAMS:
            raise _NoAttribute("'%s' object has no attribute 'set_params'" % _TYPE_NAME(type(obj)))
        return self.function.__get__(obj, cls)


# ---- set_output (lane old-python-core r2 F3; the old package's bindings/mojolearn/_frame_output.py:86 and
# bindings/frame_output_pack.mojo). A Python container is presentation for Python alone: the core returns the same
# array, this wraps it. The choice is kept in the instance dictionary (scikit-learn's `_sklearn_output_config`) and as
# instance entries `transform` / `fit_transform` that shadow the class's methods: an estimator that never chose a
# container holds no entry and its methods run exactly as before (not even an attribute check). get_params is
# unaffected (it reads the parameter table only); clone, pickling, copy and deepcopy carry the choice.

_OUTPUT_KINDS = ("default", "pandas", "polars", "arrow")
_OUTPUT_METHODS = ("transform", "fit_transform")
_OUTPUT_LIBRARIES = {}  # kind -> (numpy.asarray, constructor(s)): imported once per process


def _output_library(kind):
    """The container library of `kind`, imported once (a missing one is refused by name at set_output, not later)."""
    held = _OUTPUT_LIBRARIES.get(kind)
    if held is not None:
        return held
    name = "pyarrow" if kind == "arrow" else kind
    try:
        import importlib
        numpy = importlib.import_module("numpy")
        library = importlib.import_module(name)
    except ImportError as e:
        raise ImportError("set_output(transform='%s') needs %s and NumPy installed (pip install %s): %s"
                          % (kind, name, name, e)) from None
    if kind == "arrow":
        held = (numpy.asarray, library.array, library.Table.from_arrays)
    else:
        held = (numpy.asarray, library.DataFrame)
    _OUTPUT_LIBRARIES[kind] = held
    return held


def _output_table(est, data, x, kind):
    """The container around the finished 2-D array `data`, its columns named by get_feature_names_out(); pandas keeps
    a pandas input's row index (scikit-learn's), and wraps the array without a copy."""
    library = _output_library(kind)
    data = library[0](data)
    # lane adapters-thin (runtime-decisions audit: "a second core call per transform"): the column names asked ONCE per
    # fit (cached beside the state; every fit drops the cache), never on every transform
    d = est.__dict__
    names = d.get("_out_names")
    if names is None or len(names) != data.shape[1]:
        names = [str(n) for n in est.get_feature_names_out()]  # driver-loop: over the output's column names
        d["_out_names"] = names
    if kind == "pandas":
        index = getattr(x, "index", None) if _library_of(type(x)) == "pandas" else None  # (lane owed-py: exact type)
        return library[1](data, index=index, columns=names, copy=False)
    if kind == "polars":
        return library[1](data, schema=names, orient="row")  # scikit-learn's Polars container
    # Arrow stores a table by column: one pyarrow array per output column
    arrays = [library[1](data[:, j]) for j in range(data.shape[1])]  # driver-loop: over the output columns
    return library[2](arrays, names=names)


class _OutputMethod:
    """`transform` / `fit_transform` of an estimator configured by set_output: calls the class's method once and
    returns its 2-D array result (or a tuple result's first member, as scikit-learn wraps it) as the chosen container;
    anything else is returned as the method gave it."""

    __slots__ = ("est", "name", "kind")

    def __init__(self, est, name, kind):
        self.est, self.name, self.kind = est, name, kind

    def __call__(self, *args, **kwargs):
        est = self.est
        result = getattr(type(est), self.name)(est, *args, **kwargs)
        first = result
        whole = type(result) is tuple
        if whole:
            if not result:
                return result
            first = result[0]
        if _np is not None and _on_device(first):
            first = _np.asarray(_host_formed(first))  # (lane w1452: the container asked for lives in host memory)
        if getattr(first, "ndim", None) != 2 or not hasattr(first, "__array_interface__"):
            return result
        table = _output_table(est, first, args[0] if args else kwargs.get("X"), self.kind)
        return (table,) + result[1:] if whole else table


def _output_to(est, kind):
    """Record `kind` on `est` (scikit-learn's `_sklearn_output_config`) and install or remove the shadowing entries."""
    d = est.__dict__
    for name in _OUTPUT_METHODS:  # driver-loop: over the two methods set_output configures
        d.pop(name, None)
    if kind == "default":
        d.pop("_sklearn_output_config", None)
        return
    cls = type(est)
    for name in _OUTPUT_METHODS:  # driver-loop: over the two methods set_output configures
        if callable(getattr(cls, name, None)):
            d[name] = _OutputMethod(est, name, kind)
    d["_sklearn_output_config"] = {"transform": kind}


def _output_kind(est):
    """The container `est` was configured with (None: arrays)."""
    config = est.__dict__.get("_sklearn_output_config")
    return config.get("transform") if config else None


def _set_output(self, *, transform=None):
    """Choose the container ``transform`` and ``fit_transform`` return.

    Parameters
    ----------
    transform : {"default", "pandas", "polars", "arrow"} or None, default None
        ``"pandas"``: a ``pandas.DataFrame``; ``"polars"``: a ``polars.DataFrame``; ``"arrow"``: a
        ``pyarrow.Table``. The columns are named by ``get_feature_names_out()``; with ``"pandas"`` the rows keep the
        index of a pandas input. ``"default"`` returns arrays again. ``None`` leaves the setting unchanged. The values
        are the same as the array output's.

    Returns
    -------
    self : estimator
        The estimator.

    Raises
    ------
    ValueError
        If ``transform`` is not one of the values above.
    ImportError
        If the library of the chosen container is not installed.

    Examples
    --------
    >>> import numpy as np
    >>> import mojolearn
    >>> X = np.random.default_rng(0).normal(size=(20, 3)).astype(np.float32)
    >>> scaler = mojolearn.StandardScaler().set_output(transform="pandas")
    >>> list(scaler.fit_transform(X).columns)
    ['x0', 'x1', 'x2']
    """
    if transform is None:
        return self  # scikit-learn: None leaves the configuration unchanged
    if type(transform) is not str or transform not in _OUTPUT_KINDS:
        raise _value_error("set_output: transform must be 'default', 'pandas', 'polars', 'arrow' or None, got %r"
                         % (transform,))
    if transform != "default":
        _output_library(transform)  # a missing library is refused here, before anything is written
    _output_to(self, transform)
    return self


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
    #: lane w667: the construction params the core lifts a list of dicts into (an optimizer's `groups`)
    _LIFT_PARAMS = frozenset()
    _TREE_PARAMS = frozenset()  # lane parity-wiring: the manifest's "tree_value" params (a nested value, one TREE)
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
        # set_output on every class that names its output columns (the old package's PublicOutputsMixin: a class
        # with get_feature_names_out and transform or fit_transform); once, at class creation
        if ("set_output" not in cls.__dict__ and callable(getattr(cls, "get_feature_names_out", None))
                and any(callable(getattr(cls, n, None)) for n in _OUTPUT_METHODS)):
            cls.set_output = _set_output
        init = cls.__dict__.get("__init__")
        if init is None:
            return
        code = init.__code__
        names = code.co_varnames[1:code.co_argcount + code.co_kwonlyargcount]
        if cls._CONSTRUCT_INPUT is not None and names[:1] == (cls._CONSTRUCT_INPUT,):
            names = names[1:]  # the data the constructor fits on: not a parameter
        if tuple(names) != tuple(cls._PARAMS):
            raise _type_error("mojolearn:%s.__init__ takes %s, its parameter table %s"
                            % (cls.__name__, names, cls._PARAMS))
        positional = code.co_varnames[1:code.co_argcount]
        defaults = dict(zip(positional[len(positional) - len(init.__defaults__ or ()):], init.__defaults__ or ()))
        defaults.update(init.__kwdefaults__ or {})
        cls._DEFAULTS = tuple(defaults.get(p, _REQUIRED) for p in cls._PARAMS)

    # ---- construction and lifetime

    def _construct(self, values, extra=None, arrays=None, x=None, trees=None):
        """`extra`: the alias keywords of a class whose constructor takes **kwargs (the manifest's "kwargs": another
        library's spelling of a parameter, which the core maps onto the class's own: GradientBoosting). ABI 14 (lane
        wire5-gen, core-state row 28): `arrays` ((key, array) pairs: the construction's array block, delivered by the
        core to the methods the schema names: named arrays, an optimizer's params, a dict form's tensors), `x` (the data
        a class fits on at construction: WaveletPacket(data)) and `trees` ({param: nested value whose arrays are in the
        block: torch's param groups}) make it ONE C call, mojolearn_estimator_new_with_block."""
        d = self.__dict__
        d["_handle"] = 0
        for name, v in zip(self._PARAMS, values):
            d[name] = v
        d["_extra"] = dict(extra) if extra else None
        self._make(values, arrays, x, trees)

    def _pack_params(self, named, held, pairs, trees=None, block=None):
        """The named values of a construction / set_params: a grid or a JSON-text param's structured value as ONE TREE
        value (ABI 14, core-params rows 11 / 18: the core checks the grid and writes the JSON), `trees` likewise with
        its arrays in `block`; every other value packed as itself (lent where the schema says)."""
        cls = type(self)
        for name, v in pairs:
            key = name.encode("utf-8")
            if name in (trees or {}):
                _pack_tree(named, key, v, block)
            elif (name in cls._JSON_TEXT_PARAMS or name in cls._TREE_PARAMS) and v is not None \
                    and issubclass(type(v), (dict, list, tuple)):
                # lane parity-wiring (parity-main G06 W-G06-2; parity-large-a W-c): a JSON-text param's or a
                # "tree_value" param's nested value as ONE TREE whose array nodes are their lists of numbers
                # (categories=other.categories_; UserModel(program=(int_words, float_words, parameters)))
                _pack_tree(named, key, _tree_lists(v))
            elif name in cls._GRID_PARAMS and v is not None and issubclass(type(v), (dict, list, tuple)):
                _pack_tree(named, key, v)
            elif name in cls._LIFT_PARAMS and type(v) in (list, tuple) and v and all(
                    id(type(g)) in _DICT_IDS for g in v):
                # lane w667 (task O): torch's group dicts as ONE TREE, which the core lifts into ParamGroups
                _pack_tree(named, key, list(v))
            else:
                _pack_held(named, key, v, cls._VALUE_TYPES.get(name, ""), held, name)

    def _make(self, values, arrays=None, x=None, trees=None):
        """A new state from the given values (those that are not their default object), in ONE C call."""
        cls = type(self)
        named = _Named()
        held = {}
        given = []
        for name, v, dflt in zip(cls._PARAMS, values, cls._DEFAULTS):
            if v is dflt or (name in cls._DELIVERED and name not in (trees or {})):
                continue
            # (lane adapters-thin, rows 7-8: explicit (train, test) folds travel as the value itself, ONE TREE the core
            # reads as folds; the fold-by-fold mojolearn_estimator_folds path and `_explicit_folds` are deleted)
            given.append((name, v))
        block = list(arrays or ())
        tree_arrays = []
        self._pack_params(named, held, given, trees, tree_arrays)
        block += [(None, a) for a in tree_arrays]  # (the TREE_ARRAY positions follow the given block's arrays)
        extra = self.__dict__.get("_extra")
        if extra:
            for k, v in extra.items():
                _pack_held(named, k.encode("utf-8"), v, "", held, k)
        named.lend()  # ABI 11: every ARRAY value is lent (held beside the handle); the core decides view or copy
        family, state = _new_state(cls._NAME_B, named, block, x)
        # (a class that fits on its data at construction is fitted: the core ran that fit in the same call)
        self._adopt(family, state, fitted=cls._CONSTRUCT_INPUT is not None and (x is not None or bool(block)),
                    lent=held)
        if self.__dict__["_mask"] & CALL_NOTICES:
            # (lane old-python-core r2 F9: the construction left warnings, a CausalLM's NumericProfileSpeedWarning; the
            # mask the construction already asks carries the bit, so no other construction pays a read. The user's line:
            # _make <- _construct <- __init__)
            self._warn_constructed(4)
        _note_nested(self.__dict__["_nested"], [v for _n, v in given])

    def _adopt(self, family, state, fitted=False, lent=None):
        """Hold a state the core minted (a construction, a clone, a model load): its finalizer, its capabilities and
        its own lock (one state, one thread). `lent` ({parameter: the objects whose
        buffers its value lends}, ABI 11 decision (q)): held beside the handle (and by the finalizer) until the state
        is freed; set_params replaces a parameter's entry in place when the core took its new value."""
        d = self.__dict__
        for name in d.get("_cached", ()):  # a state made again (a grid parameter set after a fit): its fitted values go
            d.pop(name, None)
        lent = {} if lent is None else lent
        fin = weakref.finalize(self, _free, family, state, lent)
        fin.atexit = False  # at exit the process takes the core's table with it; no C call into a closing runtime
        # (lane predict-cache: `_forms`, the state's kept presented forms, `_kept_form`: a state held here keeps none)
        d.update(_handle=state, _family=family, _finalizer=fin, _fitted=fitted, _cached=[], _lent=lent, _nested={},
                 _forms={})
        self._read_mask()
        if "_lock" not in d:
            d["_lock"] = threading.RLock()  # one state, one thread (the core takes the process-wide lock itself)

    def _live(self):
        h = self.__dict__.get("_handle", 0)
        if h == _FREED:
            # core12: the class's words after close are the core's (mojolearn_estimator_closed_text; asked only on
            # this refusal path, never on a live call). Lane adopt-py (core-forms B8b): asked AS A REFUSAL (buf NULL,
            # cap -1: the words become this thread's refusal), read in its parts (`_text_of_error`); was the text
            # read by the two-call protocol and parsed
            rc = _estimator_closed_text(self._NAME_B, None, -1, None)
            raise _exception(_text_of_error("estimator_closed_text", rc))
        return h

    def close(self):
        """Free the estimator's native state now (it is freed when the estimator is collected otherwise). Safe to call
        twice; a closed estimator refuses every later call."""
        d = self.__dict__
        fin = d.get("_finalizer")
        if fin is not None and d.get("_handle", 0):
            with d["_lock"]:
                d["_handle"] = _FREED
                d["_forms"].clear()  # (lane predict-cache: its kept forms go with it)
                fin()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- scikit-learn's parameter surface

    def __setattr__(self, name, value):
        """Setting a parameter attribute (scikit-learn allows `est.alpha = 2.0`) is set_params of it: ABI 14
        (core-params row 16) the core keeps a fitted state's fit and, where it cannot carry the fit into the value,
        makes the new state wait for the next fit (scikit-learn's: the next fit uses it). (Deleted: the pending set.)"""
        if name in self._PARAM_SET and "_handle" in self.__dict__:
            # (audit adopt-py, round 8: ConstantLR's `schedule.peak_lr = 2e-3`, TransformerState's construction: a class
            # the core marks MOJOLEARN_STATE_NO_SET_PARAMS has no PUBLIC set_params (`_NoSetParams`), but its
            # parameters are still set as attributes, as the old package's schedules took them: the class's function,
            # read past the instance's mask (`type(self).set_params` is the plain function), and the core decides.
            # Was AttributeError 'no attribute set_params' on every such assignment)
            type(self).set_params(self, **{name: value})
            return
        if name not in self._PARAM_SET and isinstance(getattr(type(self), name, None), _FITTED_DESCRIPTORS):
            # lane thin7-core (item 2; was thin6-core's refusal here): a fitted attribute is the core's state; the
            # assignment is the core's (mojolearn_estimator_set_attribute: an attribute the schema declares
            # assignable, IncrementalPCA.components_ / KernelPCA.eigenvectors_, is taken by the next call; any other
            # is refused in the core's words). One class lookup per assignment of a name that is no parameter
            self._assign_attribute(name, value)
            return
        object.__setattr__(self, name, value)

    def _assign_attribute(self, name, value):
        """mojolearn_estimator_set_attribute: `value` described as every array argument is (its strided descriptor:
        THE COPY RULE); the core checks the attribute, shape and dtype, converts once and copies."""
        found = _array_in(value, name, False)  # (lane w691: the entry takes no DLPack tensor: laid out)
        d = self.__dict__
        with d["_lock"]:
            rc = _set_attribute(self._NAME_B, self._live(), name.encode("utf-8"), found.addr, found.rows, found.cols,
                                found.dtype)
            self._own_changed()  # (lane predict-cache: its kept forms go stale, `_kept_form`)
            if rc:
                _raise("estimator_set_attribute", rc)
            d.pop(name, None)  # a cached read of it is stale now
        del found

    def get_params(self, deep=True):
        """The estimator's parameters, by name: the values it was made with (scikit-learn's get_params). With
        deep=True a nested estimator's parameters are included as `name__key`, and the named members of a list
        parameter (VotingClassifier's estimators=[('lr', ...)] answers 'lr' and 'lr__C')."""
        d = self.__dict__
        out = {}
        names = self._SIGNATURE if self._SIGNATURE is not None else self._PARAMS
        for name in names:
            out[name] = d[name] if name in self._PARAM_SET else getattr(self, name, None)
        if deep and d.get("_handle"):
            # ABI 14 (core-params rows 17 / 20): the deep KEYS are the core's (mojolearn_estimator_param_names, depth
            # first), each value the Python object this estimator holds for it, else the core's; a state handle is
            # answered as the Python estimator it was given as. Lane adopt-py (core-forms B4): the keys this estimator
            # holds no object for are read from ONE mojolearn_estimator_get_params RESULT (was one get_param, and a
            # tree or items read, per key); an estimator with no nested key makes no second call
            keys = self._param_keys(True)
            if any(k not in out for k in keys):
                values = self._core_params(True)
                for k in keys:
                    if k not in out:
                        out[k] = values.get(k)
        return out

    def _param_keys(self, deep):
        """mojolearn_estimator_param_names: the core's parameter keys (the text buffer protocol, each ended by its NUL)."""
        count = c_int64(0)
        with self._lock:
            text = _text_answer(_param_names, "estimator_param_names", (self._live(), 1 if deep else 0),
                                (byref(count),))
        return text.split("\0") if text else []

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
        sent = []
        for key, value in params.items():
            if key in self._OWN_PARAMS and key not in self._PARAM_SET:
                object.__setattr__(self, key, value)  # a user subclass's own parameter: the core never sees it
            else:
                sent.append((key, value))
        if not sent:
            return self
        # ABI 14 (core-params rows 16, 18, 35): ONE call with every key as given (`a__b` at any depth, a list
        # member's name, a whole grid as one TREE value, another library's spelling of a **kwargs class): the core
        # routes, checks, carries the fit or makes the new state wait for the next fit, and refuses in its words.
        # (Deleted: the nested / member routing, the scratch state, the pending set, the grid's new state.)
        named, held = _Named(), {}
        self._pack_params(named, held, sent)
        named.lend()  # ABI 11: lent until the next set_params of it (the core decides view or copy)
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        with d["_lock"]:
            rc = _set_params(self._live(), n, keys, kinds, numbers, integers, texts, tuples, handles)
            self._own_changed()  # (lane predict-cache: its kept forms go stale, `_kept_form`)
            if rc:
                _raise("estimator_set_params", rc)
            d["_lent"].update(held)  # in place: the finalizer holds the same dict
            for key, value in sent:
                if key in self._PARAM_SET:
                    d[key] = value
                elif self._KWARGS and "__" not in key:
                    d["_extra"] = dict(d.get("_extra") or {}, **{key: value})  # (another library's spelling)
                else:
                    self._mirror_nested(key, value)
            for name in d["_cached"]:  # a fitted attribute may read a setting (scikit-learn reads them at fit)
                d.pop(name, None)
            d["_cached"] = []
        _note_nested(d["_nested"], [v for _k, v in sent])
        # the state's kind may change with a setting (its notice words with it): read once per set_params
        self._read_mask()
        return self

    # lane fix-py (round5 test_boundary_device test_a_refused_set_params_leaves_the_estimator, 10: GaussianCopula,
    # Session, RandomStream, GradScaler, ...): a class the core gives no set_params (its mask's
    # MOJOLEARN_STATE_NO_SET_PARAMS, read once after the construction with the mask) has no set_params attribute, as
    # in the old package (hasattr() answers False; scikit-learn's available_if form). One mask test per lookup.
    set_params = _NoSetParams(set_params)

    def _mirror_nested(self, key, value):
        """`a__b` the core set: the Python attribute b of the nested estimator this estimator holds as a, kept as the
        language's copy of what the core now holds (no C call: the core changed that state). Layout only."""
        head, _sep, rest = key.partition("__")
        nested = self.__dict__.get(head) if head in self._PARAM_SET else None
        if isinstance(nested, _Estimator) and rest:
            if "__" in rest:
                nested._mirror_nested(rest, value)
            elif rest in nested._PARAM_SET:
                nested.__dict__[rest] = value
                for name in nested.__dict__.get("_cached", ()):
                    nested.__dict__.pop(name, None)
                nested.__dict__["_cached"] = []

    def _read_mask(self):
        mask = c_int64(0)
        rc = _member_capabilities(self._family, self._live(), byref(mask), None, None)
        if rc:
            _raise("member_capabilities", rc)
        self.__dict__["_mask"] = mask.value
        return mask.value

    def _core_params(self, deep):
        """get_params(deep) as the core keeps it, {key: value}, in ONE call (lane adopt-py, core-forms B4:
        mojolearn_estimator_get_params, read by the one nested reader): an int, float, bool, str or None; a tuple / list
        of numbers; an array (a vector or a matrix); a dict (its keys by THE KEY SEGMENTS); a list of str; a list of
        (name, estimator) pairs or of estimators; an estimator the Python object this estimator passed for its handle
        (`_nested`), else the handle. The RESULT is freed on every path."""
        result = c_int64(0)
        # (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read; was get_params,
        # then the read)
        form, words, names = _read_buffers()
        with self._lock:
            rc = _get_params_read_c(self._live(), 1 if deep else 0, byref(result), form, words, _READ_FIELDS,
                                    ctypes.addressof(names), _READ_NAMES)
            text = _text_of_error("estimator_get_params", rc) if rc else None
        try:
            if text is not None:
                raise _exception(text)
            made = _result_value(result.value, _result_parse(result.value, form, words, names),
                                 self.__dict__.get("_nested"))
        finally:
            if result.value:
                _result_free(result.value)
        return made if isinstance(made, dict) else {}

    def _core_param(self, key):
        """get_params()[key] as the core keeps it (`_core_params`, deep: a `name__key` too). For tests and diagnosis:
        get_params answers the Python values the estimator holds. (Lane adopt-py: was mojolearn_estimator_get_param and a
        per-kind decode here.)"""
        values = self._core_params(True)
        if key not in values:
            raise _CoreKeyError("%r is not a parameter of %s" % (key, self._NAME))
        return values[key]

    # (Deleted, lane adopt-py (core-forms B4): `_core_param_tree`, the node-by-node decode of
    # mojolearn_estimator_get_param_tree's words; the core answers a nested / DICT value as fields of the get_params
    # RESULT, read by the one nested reader (`_core_params`).)

    # (Deleted, lane adopt-py (core-forms B4 with behind-c-a E3): `_core_param_items`, the per-kind sizing table of
    # mojolearn_estimator_get_param_items' parts and their decode; the core answers a list / array value as fields of
    # the get_params RESULT (`_core_params`).)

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
            # (lane old-python-core) no dtype is preserved by default: the core's outputs are float32 whatever the
            # input's dtype (the old package's _mode.py default); a class that keeps float32 says so in its tags
            tags.transformer_tags = TransformerTags(preserves_dtype=[])
        # lane old-python-core: the class's own tags, from the schema ("sklearn_tags": {"<section>.<tag>": value};
        # the old package's per-class __sklearn_tags__); read once per call of this protocol, never on a fit path
        given = dict(getattr(type(self), "_SKLEARN_TAGS", {}))
        # lane old-python-core r2 F3: the tags that depend on a parameter's value ("sklearn_tags_when"; the old
        # package's _sklearn_instance_target_tags: TweedieRegressor positive_only when power > 0, GradientBoosting
        # multi_output for a multi-regression loss); a value that does not compare leaves the defaults
        for cond in getattr(type(self), "_SKLEARN_TAGS_WHEN", ()):  # driver-loop: over the class's conditions
            v = self.__dict__.get(cond["param"])
            try:
                op = cond["op"]
                hit = (float(v) > cond["value"] if op == ">" else v in cond["value"] if op == "in"
                       else v == cond["value"])
            except (TypeError, ValueError):
                hit = False
            if hit:
                given.update(cond["tags"])
        for key, value in given.items():  # driver-loop: over the class's tags
            section, _, tag = key.rpartition(".")
            holder = getattr(tags, section, None) if section else tags
            if holder is not None:
                setattr(holder, tag, list(value) if isinstance(value, list) else value)
        return tags

    # ---- pickling, copy and deepcopy: THE STATE BLOB (ABI 14, core-state rows 15 / 21: mojolearn_state_save /
    # mojolearn_state_load; a new state, never a shared handle). (Deleted: the adapter's own saved-state format, the
    # export-by-index walk, the import walk and the labels restore.)

    def __reduce__(self):
        d = self.__dict__
        own = {n: d[n] for n in type(self)._OWN_PARAMS if n in d}  # a user subclass's own params (the core's none)
        args = (type(self), self.state_bytes(), bool(d.get("_fitted")), own, d.get("_extra"))
        kind = _output_kind(self)  # set_output's container travels with the copy (None: nothing added)
        return (_from_state, args + (kind,) if kind else args)

    def state_bytes(self):
        """The estimator's state as the core's one blob (fitted or not): what pickling, copy and deepcopy carry."""
        d = self.__dict__
        with d["_lock"]:  # the two calls are one operation of the state (capi/mojolearn_core.h THREADS)
            return _text_answer(_state_save, "state_save", (d["_family"], self._live()), decode=False)

    # (Deleted, lane fields-form: `_attribute_bytes`, the two-call bytes read of a text attribute; `_TextAttribute`
    # reads the core's answer through the one RESULT reader.)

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
        root = _device_answer(X if X is not None else y)  # (lane w1452: its output answered on the input's device)
        if slot.array_kw and kw and any(_given_value(kw, k) is not None for k in slot.array_kw):
            # lane wire-gen2 (lack-a2 W10, contract A3.1 (b)): fit keywords whose values are ARRAYS (GradientBoosting's
            # eval_set, group_id, pairs, ...) travel in the call's array block, the rest as keywords
            return self._fit_keyword_arrays(slot, X, y, w, kw)
        if kw and any(v is not None and _step_items(k, v, vtype) >= 0 for k, v, vtype in kw):
            # Pipeline.fit(X, y, stepname__eval_set=(X_val, y_val), stepname__h_0=...)
            return self._fit_keyword_arrays(slot, X, y, w, kw)
        if slot.sparse_out and slot.fit_output and _sparse_layout(X) is not None:
            # lane w481: a fit output of a sparse X that keeps its sparse form (fit_transform of Log1pTransformer,
            # TotalCountNormalizer, HighlyVariableGenes, ...) is the sparse matrix `transform` answers, from ONE fit
            # call with no dst and a RESULT (`_sparse_call`); it was sized here as a dense dst, which the core refuses.
            # One attribute test for every other fit
            return self._sparse_call(slot, X, kw, y, w, inputs, fit=True)
        # audit runtime-decisions: X or y given as its columns (`_Columns`) goes as named arrays the core stacks
        X, y, cols_x, cols_y = _columns_apart(X, y)
        # (w2-python: X None is NO X (NULL), as the C runner passes it, whether or not the method takes one: the core
        # admits an optional X absent (IPWEstimator.fit, the causal learners) and refuses a required one in its words;
        # was this adapter's own refusal of None, "X: an object of type NoneType is not read ...", ahead of the core's
        # checks, csmoke_a.causal_ipw_* and conv_c.py186 / py189 / py194)
        x = _NO_IN if X is None else _x_in(X, xdtype=slot.xdtype)
        # ABI 14 (core-labels-out row 4): y AS THE CALLER HOLDS IT, classes MOJOLEARN_CLASSES_GIVEN: the core routes it by
        # the method's schema inputs (labels encoded, targets cast, a y taken as given kept) and refuses in its words;
        # a waiting set_params is applied by the core before the fit (core-params row 16). A y is TEXT or described:
        # the descriptor says its rank (lane py-thin: the dense y's LAYOUT_Y_MATRIX word went with the dense path)
        ya = self._call_y(slot, y)
        wa = _w_in(w)
        # adapters3 (wire6 W6-1): X's column names as the reserved "feature_names_in" (none: the core forgets old ones)
        named = _call_values(kw, inputs, cols_x, cols_y, X) or _EMPTY
        packed = named.c()
        n, keys, kinds, numbers, integers, texts, tuples, _h, keep = packed
        # (adapters3, wire6 W6-2: a partial step asks for its warnings by MOJOLEARN_CALL_NOTICES; lane old-python-core
        # r2 F1: a whole fit asks too, for a column-vector y's DataConversionWarning, which the core raises for a fit of
        # any family; a family that keeps fit notices reads them after the fit, below, as before. lane py-thin: a
        # rank-3 X's steps are read by the core from its descriptor. Lane adopt-py, E1: the op says fit or partial
        # step; the call's flags are the fit output's query field and MOJOLEARN_CALL_NOTICES)
        op = OP_PARTIAL_FIT if slot.op == OP_PARTIAL_FIT else OP_FIT
        out = None
        dst, dst_dtype = None, 0
        rc = 0
        notes = ()
        with d["_lock"]:
            h = self._live()
            form = None
            if slot.fit_output:
                # ABI 14 (core-labels-out rows 5, 7): the output's presented form, asked once (as member_outputs was)
                # (lane adopt-py, E2: the fit's own op and flags; the core asks the fit output's form)
                form = self._output_form(h, OP_FIT, slot.fit_output | slot.ask_order, ya, x,
                                         named=packed if cols_x is not None or cols_y is not None else None)
                if form[7] != _W["CALL_FORM_RESULT"]:
                    out, dst = _empty(form[2], form[4:4 + form[3]])
                    dst_dtype = form[2]
            if form is not None and form[7] == _W["CALL_FORM_RESULT"]:
                # TEXT labels: the core writes the LABELS into a RESULT field (no dst holds text; nothing mapped here)
                out = _sparse_like(X, self._result_call(h, slot.op, x, ya, wa, packed, slot.fit_output))
            elif slot.result_object is not None:
                # lane adopt-py (core-forms B2): a fit that answers a result object (STL's DecomposeResult) is ONE
                # mojolearn_member_call_named with a RESULT asked: the core reads the object's attributes after the fit
                # into its fields (by their Python names); wrapped here in the object's class. Was: the plain fit, then
                # one attribute read per field (`_result_object`, deleted)
                out, rc, notes = self._result_object_fit(h, slot, x, ya, wa, packed)
            else:
                # lane adopt-py (behind-c-a E1): EVERY fit and partial step is ONE mojolearn_member_call_named (op FIT /
                # PARTIAL_FIT, y as held: the core encodes it, MOJOLEARN_CALL_NOTICES, the fit output in the flags'
                # query field with its one dst); was mojolearn_member_fit and its CLASSES_GIVEN word
                # (the dst described as a call's is, `_dst_shape`. Once per fit.)
                n_dst, dsts, ranks, shapes, dtypes, dkeep = _one_dst(dst, _dst_shape(form) if dst else (), dst_dtype)
                rc = _member_call_named(d["_family"], h, op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows,
                                        ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers,
                                        integers, texts, tuples, _h, 0, None, None, None, None, None, n_dst, dsts,
                                        ranks, shapes, dtypes, slot.fit_output | CALL_NOTICES, None, None)
                self._own_changed()  # (lane predict-cache: a fit: its kept forms go stale)
                del dkeep
                if rc and rc != NOTICED:
                    raise self._refused_fit(h, _text_of_error("fit", rc), 3)  # (the user's line: _fit <- the method)
            self._fit_done()
            # (wire6 W6-2: rc MOJOLEARN_NOTICED is success with warnings to read, the partial step's channel)
            found = self._call_notices(h, rc)
        _warn(notes, 3, self._NAME)  # (a result object's fit: the warnings its RESULT carried)
        _warn(found, 3, self._NAME)  # (the user's line: _warn <- _fit <- the method <- the user)
        return self if out is None else _answered(out, root)

    def _fit_done(self):
        """A fit ran on this state: fitted, every cached fitted attribute and set_output's column names read again at
        their next read. Called under the estimator's lock. Lane core-audit: one helper for the four fit forms (`_fit`,
        `_named`, `_fit_keyword_arrays`, `_fit_arrays` each held this copy)."""
        d = self.__dict__
        d["_fitted"] = True
        d.pop("_out_names", None)  # lane adapters-thin: set_output's column names are read again after a fit
        for name in d["_cached"]:
            d.pop(name, None)
        d["_cached"] = []

    def _output_form(self, h, op, flags, ya, x, n_keywords=0, named=None, n_arrays=0):
        """THE FORM OF THE COMING CALL (lane adopt-py, behind-c-a E2: mojolearn_member_call_form, asked with the call's
        own op, flags, X, y and keyword count): [rows, cols, dtype, rank, extent0, extent1, extent2, call form, then the
        answer's rank and its eight extents in X's terms (words 8 .. 16)]. The core applies once what this adapter did:
        a fit output's ask (op FIT, the fit output in the flags' query field), output_form vs output_form_x by X's
        layout, a table y's word (was a second call, mojolearn_member_y_word), a described y's element word and its
        rank, y's columns as targets, an X-less call's rows from y, a keyworded KEYWORDS form a RESULT. One call. Called
        under the estimator's lock. `named` (lane core-asks, item 1): the call's named values when X or y is given as
        its COLUMNS: mojolearn_member_call_form_named sizes the input the core stacks from them (was `_columns_form`,
        the 8-word mojolearn_member_output_form from a column's length); every other call sends only its count."""
        form = (c_int64 * 17)()
        if named is not None:
            n, keys, kinds, numbers, integers, _texts, tuples, _handles, keep = named
            rc = _member_call_form_named(self.__dict__["_family"], h, op, flags, x.addr, x.rows, x.cols, x.dtype,
                                         ya.addr, ya.rows, ya.cols, ya.dtype, n, keys, kinds, numbers, integers,
                                         tuples, n_arrays, form)
            del keep
        else:
            rc = _member_call_form(self.__dict__["_family"], h, op, flags, x.addr, x.rows, x.cols, x.dtype, ya.addr,
                                   ya.rows, ya.cols, ya.dtype, n_keywords, form)
        if rc:
            _raise("member_call_form", rc)
        return list(form)

    # (Deleted, lane core-asks item 1: `_columns_form`, the 8-word mojolearn_member_output_form of a call given X as its
    # columns, sized from a column's length; the core sizes it, mojolearn_member_call_form_named via `_output_form`.)

    def _kept_form(self, h, slot, ya, x, n_keywords):
        """THE PRESENTED FORM OF A CALL, KEPT (lane predict-cache, Andrew 2026-12-11): (form, kept). A plain call's form
        (`_PLAIN_OPS`, no query word, no y, X a strided descriptor) is answered from the estimator's kept forms while
        `_FORM_GEN` is the one it was asked at (kept True: the call passes MOJOLEARN_CALL_CHECK_DST, so the core sizes
        the answer inside the one call and refuses a dst of other extents before anything is written,
        src/capi/mojolearn_core_capi.mojo `_dst_extents_refuse`); any other ask is `_output_form` (kept False), a
        plain numeric vector or matrix then kept. The key uses the operation, flags and the input shape already
        admitted by _describe. Called under the estimator's lock."""
        key = None
        if (n_keywords == 0 and x.dtype == LAYOUT_STRIDED and ya.addr is None and slot.op in _PLAIN_OPS
                and not slot.flags & _QUERY_MASK and x.input_shape is not None):
            # _describe already holds the immutable input shape. The core sizes a plain numeric
            # destination from this shape and the model; bytes, strides and data addresses are unused.
            key = (slot.op, slot.flags, x.input_shape)
        gen = _FORM_GEN[0]
        forms = self.__dict__["_forms"]
        if key is not None:
            found = forms.get(key)
            if found is not None and found[0] == gen:
                return found[1], True
        ask = slot.flags | slot.ask_order
        form = self._output_form(h, slot.op, ask | CALL_KEEP_FORM if key is not None else ask, ya, x, n_keywords)
        if key is not None and form[16] < 0:
            if key not in forms and len(forms) >= _FORM_SLOTS:
                del forms[next(iter(forms))]  # (the oldest kept form)
            forms[key] = (gen, form)
        return form, False

    def _own_changed(self):
        """A call of this estimator that may change its state ran (audit predict-cache): ITS kept forms are dropped (the
        per-estimator count, kept as the forms themselves), never another estimator's. Under the estimator's lock."""
        self.__dict__["_forms"].clear()

    def _form_again(self, h, slot, ya, x, n_keywords):
        """A kept form's call was refused (lane predict-cache): the estimator's kept forms dropped and the form asked
        again (kept again), or None when the ask refuses (the caller raises the call's own refusal)."""
        self.__dict__["_forms"].clear()
        try:
            return self._kept_form(h, slot, ya, x, n_keywords)[0]
        except Exception:  # (the call's refusal is the one raised: `_apply`)
            return None

    def _result_call(self, h, op, x, ya, wa, packed, flags, block=None):
        """An output the core answers in a RESULT (MOJOLEARN_CALL_FORM_RESULT: TEXT labels, a fit's TEXT labels):
        mojolearn_member_call_named with no dst, the RESULT's one output field read and the RESULT freed. Called under
        the estimator's lock."""
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = packed or _EMPTY_PACKED
        na, akeys, aaddr, aranks, ashapes, adtypes = block[:6] if block else (0, None, None, None, None, None)
        value = c_double(0.0)
        result = c_int64(0)
        rc = _member_call_named(self.__dict__["_family"], h, op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows,
                                ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers, integers,
                                texts, tuples, handles, na, akeys, aaddr, aranks, ashapes, adtypes, 0, None, None, None,
                                None, flags | CALL_NOTICES, byref(value), byref(result))
        if flags & _QUERY_MASK or op not in _PLAIN_OPS:
            self._own_changed()  # (lane predict-cache: a fit's or a query method's RESULT: its kept forms go stale)
        text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
        try:
            if text is not None:
                raise self._refused_fit(h, text, 4) if op in (OP_FIT, OP_PARTIAL_FIT) else _exception(text)
            # lane adapters-thin (rows 1, 11-15): the list form's {"<output>": [arrays]} item when the core nested the
            # RESULT (MOJOLEARN_CALL_FORM_LIST); else the first public field, as before (thin-core audit: a RESULT of
            # several un-nested fields still answers its first, never a dict). One form call in place of the count call
            out = None
            if result.value:
                read = _result_form(result.value)
                if read[2]:
                    out = _nest_flat(_result_fields(result.value, read))
                    if isinstance(out, dict) and len(out) == 1:
                        out = next(iter(out.values()))
                elif read[0] == RESULT_FORM_CSR:
                    # sparse_output=True (OneHotEncoder, RandomTreesEmbedding): the CSR matrix's four fields
                    out = _csr_answer(_result_value(result.value, read))
                elif read[1]:
                    # (audit adopt-py, item 1: the first field from the one directory call, copied with no core call)
                    directory = _result_directory(result.value, read)
                    out = _result_field(result.value, next(iter(directory)), None, directory)
        finally:
            if result.value:
                _result_free(result.value)
        self._warn_noticed(h, rc, 4)  # (the user's line: _result_call <- _apply / _fit <- the method)
        return out

    def _result_object_fit(self, h, slot, x, ya, wa, packed):
        """Lane adopt-py (core-forms B2): a fit whose method answers a result object, as ONE mojolearn_member_call_named
        (op FIT, MOJOLEARN_CALL_NOTICES, no dst, a RESULT asked): the core fits and then writes the object's fields
        (each attribute by its Python name, as presented; "@result_class" its class) into the RESULT, read here by the
        one nested reader and wrapped in the object's class (`slot.result_object`, made once at import). Returns (the
        object, rc, the RESULT's warnings). The RESULT is freed on every path. Called under the estimator's lock."""
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = packed
        value = c_double(0.0)
        result = c_int64(0)
        rc = _member_call_named(self.__dict__["_family"], h, slot.op, x.addr, x.rows, x.cols, x.dtype, ya.addr,
                                ya.rows, ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers,
                                integers, texts, tuples, handles, 0, None, None, None, None, None, 0, None, None, None,
                                None, CALL_NOTICES, byref(value), byref(result))
        self._own_changed()  # (lane predict-cache: a fit: its kept forms go stale)
        text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
        fields, notes = {}, ()
        try:
            if text is not None:
                raise _exception(text)
            if result.value:
                notes = _result_warnings(result.value)
                fields = _result_value(result.value)
        finally:
            if result.value:
                _result_free(result.value)
        cls, names = slot.result_object
        fields = fields if isinstance(fields, dict) else {}
        return cls(**{name: fields.get(name) for name, _key, _rank, _want in names}), rc, notes

    def _warn_constructed(self, stacklevel):
        """Lane old-python-core r2 F9: the warnings a construction left (its state's mask answered MOJOLEARN_CALL_NOTICES:
        capi/mojolearn_core.h ABI 15), read once (mojolearn_estimator_notice) and raised at the user's line
        (`stacklevel` counted from the caller of this method)."""
        d = self.__dict__
        d["_mask"] &= ~CALL_NOTICES  # (the mask keeps the kind's capabilities only)
        with d["_lock"]:
            found = self._notices(self._live())
        _warn(found, stacklevel + 1, self._NAME)

    def _warn_noticed(self, h, rc, stacklevel):
        """adapters3 (wire6 W6-2): a call made with MOJOLEARN_CALL_NOTICES that answered MOJOLEARN_NOTICED (success,
        outputs written) left warnings: read them (mojolearn_estimator_notice, `_notices`) and raise each as Python's
        warning at the user's line (`stacklevel` counted from the caller of this method). Any other rc: nothing."""
        if rc != NOTICED:
            return
        _warn(self._notices(h), stacklevel + 1, self._NAME)

    # (Deleted, lane thin4-core D1 g: `_ragged_out`, MultiLabelBinarizer.inverse_transform's labels cut by the per-row
    # counts; the core answers the list of tuples, core/member_result.mojo `member_result_cut_by`.)

    def _call_notices(self, h, rc):
        """The warnings a call left when its kind keeps notices or it answered MOJOLEARN_NOTICED, else none (one mask
        test). Called under the estimator's lock. (lane py-thin: one copy of the three calls' test.)"""
        return self._notices(h) if (self.__dict__["_mask"] & CAN_NOTICES or rc == NOTICED) else ()

    def _refused_fit(self, h, refusal, stacklevel):
        """The exception of a refused fit, after the warnings its members gave before the refusal (a meta-estimator's:
        the state's mask then answers MOJOLEARN_CALL_NOTICES), raised at the user's line (`stacklevel` counted from the
        caller of this method). `refusal` is read before this call. The refusal path only; under the estimator's
        lock."""
        d = self.__dict__
        if d["_mask"] & CAN_NOTICES:
            mask = c_int64(0)
            if not _member_capabilities(d["_family"], h, byref(mask), None, None) and mask.value & CALL_NOTICES:
                _warn(self._notices(h), stacklevel + 1, self._NAME)
        return _exception(refusal)

    def _notices(self, h):
        """The warnings a fit left (mojolearn_estimator_notice) with their Python warning class, in Python's order."""
        d = self.__dict__
        count = c_int64(0)
        rc = _notice(d["_family"], h, -1, None, 0, None, None, byref(count))
        if rc:
            _raise("estimator_notice", rc)
        found = []
        for i in range(count.value):  # driver-loop: over the fit's notices (a few)
            category = c_int64()
            text = _text_answer(_notice, "estimator_notice", (d["_family"], h, i), (byref(category), None))
            found.append((text, _warning_class(category.value)))
        return found

    def _call_y(self, slot, y):
        """The y of a non-fit call (SCORE's labels / targets / codes, a label transformer's labels, a stratified
        splitter's): as the caller holds it (ABI 14, core-labels-out row 4: the core casts, encodes or compares; TEXT
        labels one TEXT buffer). (Deleted: `_score_y`'s int32 codes copy and float targets copy.)"""
        if y is None or not slot.takes_y:
            return _NO_IN
        found = _y_in(y)
        if (_is_text_in(found) and slot.op in (OP_FIT, OP_PARTIAL_FIT)
                and (getattr(getattr(y, "dtype", None), "kind", None) == "O" or hasattr(y, "dtypes"))):
            # lane w14-core item 1: a fit's text labels held as OBJECTS (an object array, a pandas object column or a
            # DataFrame of them) say so
            # (MOJOLEARN_TEXT_OBJECTS, the array's layout); the core keeps the form and answers classes_ and predict in
            # it. A list or a '<U' / '<S' array is a fixed-width text array, as np.asarray lays it out. Fits only
            found.dtype |= TEXT_OBJECTS
        return found

    def _call_x(self, slot, X):
        """X of a call: absent for a method without X (or an optional X not given), else by the copy rule."""
        if X is None:
            return _NO_IN  # (w2-python: NO X, the core's to admit or refuse in its words; see `_fit`)
        return _x_in(X, xdtype=slot.xdtype)

    def _apply(self, slot, X, y, w, kw, inputs=None):
        """One call of a fitted estimator by slot: a rows output sized by mojolearn_member_outputs and written by
        the core into the array returned, or SCORE's one number. `inputs`: the array-valued inputs sent as named
        values (`_with_inputs`). Lane interchange: its arrays answered in the caller's array library when X (else y)
        is a PyTorch / CuPy / JAX / TensorFlow / MAX array (`_answered`: the scikit-learn array-API convention,
        through DLPack, no copy); NumPy and every other input as before. (Audit interchange: applied at each return,
        never in a wrapper: a wrapper frame moved every warning's `stacklevel` off the user's line.)"""
        root = _answer_library(X if X is not None else y)
        _usable(slot)
        d = self.__dict__
        if slot.sparse_out and _sparse_layout(X) is not None:
            return _answered(self._sparse_call(slot, X, kw), root)
        if isinstance(X, _Ragged):
            # lane thin3-core (row 31): a ragged X's items go as the call's ARRAY LIST, answered in a RESULT (the joined
            # X's sizes are the core's); one isinstance test for every other call
            return _answered(self._named(slot, X, None, w, kw, inputs), root)
        # audit runtime-decisions: X given as its columns (`_Columns`: NonlinearMixedEffects.predict(ID, TIME)) goes as
        # named arrays the core stacks; the call's rows for the output's sizing are a column's length (a shape read)
        X, y, cols_x, cols_y = _columns_apart(X, y)
        try:
            x = _NO_IN if cols_x is not None else self._call_x(slot, X)
        except TypeError:
            if X is not None:
                # (lane w14-core item 4: scikit-learn checks fitted before reading X. The call's form asked with nothing
                # is the core's fitted check first, core/member_host_door.mojo `member_host_unfitted_first`: its
                # NotFittedError stands, else the unreadable X is the refusal. One ask, the refusal path only; no
                # second call and no fitted guess here)
                try:
                    with d["_lock"]:
                        self._output_form(self._live(), slot.op, slot.flags, _NO_IN, _NO_IN)
                except NotFittedError:
                    raise
                except Exception:
                    pass  # (any other answer to an empty ask: the unreadable X is the refusal)
            raise
        ya = _NO_IN if cols_y is not None else self._call_y(slot, y)
        block = None
        if slot.array_kw and kw and any(_given_value(kw, k) is not None for k in slot.array_kw):
            # lane parity29: a rows method's keyword ARRAYS (Sequential.predict's lengths, graph) go in the call's
            # array block by name beside X; the other keywords stay named values
            kw, block = _keyword_array_block(slot, kw)
        named = _call_values(kw, inputs, cols_x, cols_y, X)  # (wire6 W6-1: the core checks X's names against the fit's)
        packed = named.c() if named is not None else None
        if slot.output == _OUT["scalar"]:
            wa = _w_in(w)
            value = c_double(0.0)
            with d["_lock"]:
                self._call(slot, self._live(), x, ya, wa, packed, None, (), 0, byref(value), block=block)
            return value.value
        with d["_lock"]:
            h = self._live()
            # ABI 14 (core-labels-out rows 5, 7): the core's presented form of the output (rows, cols, dtype, rank and
            # extents, call form), one call where mojolearn_member_outputs was: the fit's label dtype, a vector or a
            # matrix by the fit's y, a rank-3 output of a rank-3 X, TEXT labels answered in a RESULT (decided there)
            # (lane thin4-core, D1 a; lane py-thin, core10 M3: X is its descriptor whenever given, so every sizing call
            # with X goes through mojolearn_member_output_form_x; the 8-word form is a call without X, or a TABLE /
            # sparse X; lane last-py, core11 R2: a "given" X is described too)
            # (lane adopt-py, E2: ONE mojolearn_member_call_form with the call's own X, y and keyword count; the core
            # answers a keyworded MOJOLEARN_CALL_FORM_KEYWORDS as a RESULT. The caller's keywords are counted, never the
            # reserved feature-names keyword, as the old `kw` test read them)
            # (lane predict-cache: a plain call's form kept on the estimator, `_kept_form`; `kept` True: its call is made
            # with MOJOLEARN_CALL_CHECK_DST)
            n_kw = 0
            if cols_x is not None or cols_y is not None:
                form = self._output_form(h, slot.op, slot.flags | slot.ask_order, ya, x, named=packed,
                                         n_arrays=block[0] if block else 0)
                kept = False
            elif block is not None or packed is not None:
                if packed and packed[0]:
                    n_kw = packed[0] - (named.keys[-1] == _FEATURE_NAMES_IN)
                if block:
                    n_kw += block[0]
                form, kept = self._output_form(h, slot.op, slot.flags | slot.ask_order, ya, x, n_kw), False
            else:
                form, kept = self._kept_form(h, slot, ya, x, n_kw)
            while True:  # driver-loop: at most twice (a kept form refused, then the form asked again; predict-cache)
                if form[7] == _W["CALL_FORM_RESULT"] or form[7] == CALL_FORM_LIST:
                    # (lane adapters-thin, row 1: MOJOLEARN_CALL_FORM_LIST, a fit of several outputs: the core answers one
                    # array per output in the RESULT; the list is read as the RESULT says, nothing cut here)
                    out = self._result_call(h, slot.op, x, ya, _NO_IN, packed, slot.flags, block)
                    return _answered(_sparse_like(X, out), root)
                # (lane thin4-core, D1 a: the 17-word form's answer rank and extents in X's terms, words 8 .. 16: the dst
                # is allocated in X's shape, the same C-order bytes; a rank-0 answer is Python's scalar)
                # (lane adopt-py, E2: every form has the 17 words; X's terms decide the scalar answer only for a
                # described X, as before)
                shaped = x.addr is not None and bool(x.dtype & LAYOUT_STRIDED)
                # The storage is the presented form; its descriptor the rows x cols the member writes (`_dst_shape`)
                out, dst = _empty(form[2], form[9:9 + form[8]] if shaped else form[4:4 + form[3]])
                refused = self._call(slot, h, x, ya, _NO_IN, packed, dst, _dst_shape(form), form[2], None, block=block,
                                     kept=-form[16] if kept else 0)
                if refused is None:
                    break
                # The core refused a stale destination before writing. A fresh form is safe to retry once.
                again = self._form_again(h, slot, ya, x, n_kw)
                if again is None:
                    raise _exception(refused)
                form, kept = again, False
            if shaped and form[8] == 0:
                return out.item() if hasattr(out, "item") else out[()]
        return _answered(out, root)

    def _label_sets(self, slot, y):
        """THE LABEL SETS (lane api-fix, from mlb-fix's FOR api-fix; plan `label_sets`: MultiLabelBinarizer fit /
        transform / fit_transform): y's collections as the call's array list, one entry per sample (`_block_arrays`
        over `_LABEL_SETS`: numbers described, texts one TEXT buffer, an empty sample described with no element), no
        X, no y, no weights; ONE mojolearn_member_call_named as `_named` makes it. The core joins, encodes and counts
        them and refuses mixed dtypes or a rank above 1 in its words (core/member_call_forms.mojo
        `member_call_label_sets`). A Python set or other iterable sample is listed (the container conversion; its
        labels are not read here). A fit without a fit output answers the estimator; any other answers the RESULT's
        field (the n x k indicator), several fields a tuple. (lane last-py, core11 R3 / R6: `_label_set_block` merged
        into `_block_arrays`; its dense path and its empty-sample dtype fill deleted.)"""
        samples = [items if hasattr(items, "dtype") or hasattr(items, "__array_interface__") else list(items)
                   for items in y]  # driver-loop: over the samples (one container conversion each)
        fields = self._named(slot, None, None, None, None, block=_block_arrays(_LABEL_SETS, (samples,)))
        if slot.op == OP_FIT and not slot.fit_output:
            return self
        values = tuple(fields.values())
        if not values:
            return None
        return values[0] if len(values) == 1 else values

    def _named(self, slot, X, y, w, kw, inputs=None, block=None):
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
        root = _device_answer(X if X is not None else y)  # (lane w1452: its fields answered on the input's device)
        # audit runtime-decisions: X or y given as its columns (`_Columns`) goes as named arrays the core stacks
        X, y, cols_x, cols_y = _columns_apart(X, y)
        # lane thin3-core (row 31): a ragged X's items go as the call's ARRAY LIST (the core joins them, y their
        # lengths: core/member_call_forms.mojo `member_call_ragged`); one isinstance test for every other call.
        # (lane api-fix: `block` given, the label sets' entries, `_label_sets`: the call has no X and answers its
        # RESULT's fields as they are)
        raw = block is not None
        if block is None:
            block = (0, None, None, None, None, None, ())
            if not fit and slot.array_kw and kw and any(_given_value(kw, k) is not None for k in slot.array_kw):
                # (w10-python, csmoke_b cases2_p3nbr_ivf_sq_filter: a RESULT method's keyword ARRAYS (IVFSQIndex.search's
                # filter) go in the call's array block by name, as `_apply` sends them; they went as named values, and
                # the core refused "search() got an unexpected keyword argument 'filter'")
                kw, block = _keyword_array_block(slot, kw)
        ragged = isinstance(X, _Ragged)
        if ragged:
            block = _block_arrays((("X", 0, (X.form,), False, True),), (X,))
            if X.texts:
                block[5][0] = block[5][0] & ~255 | DTYPE_TEXT
            X = None
        x = _NO_IN if (cols_x is not None or ragged or raw) else self._call_x(slot, X)
        ya = self._call_y(slot, y)  # as the caller holds it (the core routes it)
        wa = _w_in(w)
        named = _call_values(kw, inputs, cols_x, cols_y, X)  # (adapters3, wire6 W6-1)
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = (named or _EMPTY).c()
        value = c_double(0.0)
        result = c_int64(0)
        gone = ()  # the outputs the core marks absent for this call (its "@present"), read below
        csr = None  # the answer when the RESULT is one CSR matrix
        with d["_lock"]:
            h = self._live()
            rc = _member_call_named(d["_family"], h, slot.op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows,
                                    ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers, integers,
                                    texts, tuples, handles, *block[:6], 0, None, None, None,
                                    None, (slot.fit_output if fit else slot.flags)
                                    | CALL_NOTICES, byref(value), byref(result))
            if fit or slot.flags & _QUERY_MASK or slot.op not in _PLAIN_OPS:
                self._own_changed()  # (lane predict-cache: a call that may change its state: its kept forms go stale)
            # (read before any other call on this thread; wire6 W6-2: MOJOLEARN_NOTICED is success)
            text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
            notes = ()
            try:
                if text is not None:
                    raise self._refused_fit(h, text, 3) if fit else _exception(text)  # (here <- the method)
                if result.value:
                    # ABI 11: a method's warnings ride on its RESULT (mojolearn_result_notice); read before the free
                    notes = _result_warnings(result.value)
                if not result.value:
                    fields = {}
                    if not fit:
                        # (lane w1107) a method that answers nothing or its estimator (sparsify, add_seasonality) may
                        # change what a fitted attribute reads: each is read again
                        for name in d["_cached"]:
                            d.pop(name, None)
                        d["_cached"] = []
                elif slot.grid:
                    # lane adopt-py (B3): a grid's candidates as values, every field the RESULT gives; an estimator
                    # candidate (MOJOLEARN_DTYPE_ESTIMATOR, the handle given) as the caller's own object (`_nested`)
                    fields = _result_fields(result.value, given=d["_nested"])
                elif slot.read_all or slot.nested or slot.flat or raw:
                    # the names the RESULT gives (mojolearn_result_count / _name), in its order, with the core's
                    # nesting words when it is nested (lane adapters-thin: `_result_fields`)
                    fields = _result_fields(result.value)
                elif slot.absent:
                    # nn3b (2) (lane wire-gen2): an output the core leaves out when it is empty (state_dict's absent
                    # tensors, session_info's counters) is not read; Python's form omits it (or answers None)
                    # (audit adopt-py, item 1: one directory call names AND reads the fields)
                    present = _result_directory(result.value)
                    fields = {name: _result_field(result.value, name, None, present) for name in slot.outputs
                              if name not in slot.absent or name in present}
                else:
                    # (audit adopt-py: one call, each field copied; the same read gives the form fields)
                    read = _result_form(result.value)
                    directory = read[3]
                    # the outputs the core marked absent for this call (the RESULT's "@present", a method output's
                    # "when": kneighbors(return_distance=False)'s distances), as a function's are read: not read, and
                    # left out of the answer (`_shape_result`). One dict lookup per call
                    present = _present_of(read, len(slot.outputs))
                    if read[0] == RESULT_FORM_CSR:
                        # RandomTreesEmbedding(sparse_output=True).fit_transform: the CSR matrix in place of the output
                        csr = _csr_answer(_result_value(result.value, read))
                    if present is not None:
                        gone = frozenset(name for k, name in enumerate(slot.outputs) if not present[k])
                    fields = {name: _result_field(result.value, name, None, directory) for name in slot.outputs
                              if name not in gone}
            finally:
                if result.value:
                    _result_free(result.value)
            if fit:
                self._fit_done()
            found = self._call_notices(h, rc)
        _warn(notes, 3, self._NAME)
        _warn(found, 3, self._NAME)
        del block  # (the label sets' / ragged items' buffers, alive through the call above)
        if csr is not None:
            return _answered(csr, root)
        if raw:
            return fields
        if slot.flat:
            # adapters3 (wire6 W6-3): the core's dotted fields and declared nesting (Sequential.layers: a list of tuples);
            # lane thin3-core: a splitter's (train, test) pairs as Python's generator (flat "iter")
            made = _answered(_nest_flat(fields), root)
            return iter(made) if slot.flat == "iter" else made
        if slot.states or slot.texts:
            # lane wire-gen (lm1 G2 / G3, wire-core contract A3.5): a state output's (family, handle) wrapped as an
            # object of its class; a "text" output decoded into the Python value it encodes
            for name, cls_name in slot.states.items():
                if fields.get(name) is not None:
                    fields[name] = _state_of(fields[name], cls_name)
            for name, form in slot.texts.items():
                if name in fields:
                    fields[name] = _decode_text(fields[name], form)
        if slot.python_list:
            return _answered(_python_list(slot.python_list, fields, slot.outputs), root)
        return _answered(self._shape_result(slot, fields, value.value, gone), root)

    # ---- lane wire-gen (ABI 13; wire-core contract A3): the admit form, array blocks, state outputs

    def _tensor_of(self, handle):
        """lane w640 (S7): a tensor handle this object answered, as its class's PyTorch-like tensor (`_TENSOR`, set by
        the generated module from the manifest's "python_tensor_class"), else the int handle. One attribute read."""
        cls = getattr(type(self), "_TENSOR", None)
        return handle if cls is None else cls(self, handle)

    def _admit(self, slot, values, defaults, specs, arrays=(), into=None, kept=None):
        """A method run by a typed core admission (C59; the manifest's "call": "admit"): mojolearn_member_call_named
        with no X, the method's VALUES in its params' order (keywords NULL: values after the last one given are left
        out, so the core's default holds for them), its ARRAY BLOCK (`arrays`: the caller's values in the declared
        order, or a dict for named arrays), one dst per tensor / int output (one int64) and state output (two int64:
        family, handle), a RESULT for data / tensors outputs and the call's `*value` for a scalar. `specs`: each
        param's (key bytes, value type, reading). Returns the method's outputs as Python's: one itself, several a
        tuple, none the estimator ("self") or None. Lane interchange: its arrays answered in the library of the first
        array of `arrays` when it is a PyTorch / CuPy / JAX / TensorFlow / MAX array (`_answered`); every other call
        as before. (Audit interchange: at the return, never in a wrapper frame, which moved `_block_call`'s warnings
        off the user's line.) Lane w630 (task L7): `kept` ((the generated method's "keeps_arrays" values, whether to
        hold): SingleCellData.set's ((slot, key), not copy)) names a call whose arrays the core may keep past it; when
        held, the arrays the call lent (the caller's own, or the one conversion `_block_arrays` made) are held on the
        object under that key until it is set again or the object is freed (Python's lifetime rule for a borrowed
        element); a copied element holds nothing and lets the key's earlier holding go. None for every other call."""
        root = _answer_library(_first_array(arrays))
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
        return _answered(self._block_call(slot, n, kinds, numbers, integers, texts, tuples, handles, arrays, keep,
                                          into=into, kept=kept), root)

    def _block_call(self, slot, n, kinds, numbers, integers, texts, tuples, handles, arrays, keep, x=None,
                    keywords=None, into=None, kept=None):
        """One mojolearn_member_call_named with the array block and the dst block of the method's C55 outputs
        (`_admit`, and a method with declared arrays that is no admission: `keywords` its named keys then)."""
        d = self.__dict__
        x = _NO_IN if x is None else x
        if (slot.inputs_either and arrays is not None and not issubclass(type(arrays), dict)
                and _type_lookup(type(arrays), "keys") is None):
            # lane w481: a program's inputs in input order (one array, or a list / tuple of them), sent with no keys as
            # run_torch sends them; the core takes them one per declared input. Was `dict(arrays)`, which failed on an
            # array. A few type tests per call, through type's own slots (audit w481a: was isinstance, which reads the
            # object's __class__, and hasattr on its class, a metaclass hook): no hook of the caller's object runs
            seq = tuple(arrays) if type(arrays) in (list, tuple) else (arrays,)
            na, akeys, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(slot.arrays, (seq,),
                                                                              at_home=slot.name == _HOST_RUN)
        elif slot.arrays_named:
            given = arrays if isinstance(arrays, dict) else dict(arrays or {})
            na, akeys, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(slot.arrays, given, named_keys=True,
                                                                              at_home=slot.name == _HOST_RUN)
        else:
            na, akeys, aaddr, aranks, ashapes, adtypes, akeep = _block_arrays(
                slot.arrays, tuple(arrays or ()), lent=slot.name in _DEVICE_READ_METHODS,
                at_home=slot.name == _HOST_RUN)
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
        with d["_lock"]:
            h = self._live()
            rc = _member_call_named(d["_family"], h, slot.op, x.addr, x.rows, x.cols, x.dtype, None, 0, 0, 0, None, 0,
                                    0, n, keywords, kinds, numbers, integers, texts, tuples, handles, na, akeys, aaddr,
                                    aranks, ashapes, adtypes, *dst_args,
                                    slot.flags | CALL_NOTICES, byref(value),
                                    byref(result))
            if slot.flags & _QUERY_MASK or slot.op not in _PLAIN_OPS:
                self._own_changed()  # (lane predict-cache: a call that may change its state: its kept forms go stale)
            # (read before any other call on this thread; wire6 W6-2: MOJOLEARN_NOTICED is success)
            text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
            if kept is not None and text is None:
                # lane w630 (task L7): the core keeps these arrays (a borrowed SingleCellData element): held here under
                # the element's key, the earlier holding of that key let go (the core released it); a refused call
                # holds nothing. One compare for every other call. (lane w630a: `kept` is (key, hold): a copied
                # element, hold False, holds nothing and lets the key's earlier holding go)
                key, hold = kept
                held = d.setdefault("_kept_arrays", {})
                if hold:
                    held[key] = akeep
                else:
                    held.pop(key, None)
            notes = ()
            fields = {}
            gone = ()  # the outputs whose condition failed for this call (the core's "@present"), read below
            try:
                if text is not None:
                    raise _exception(text)
                if result.value:
                    notes = _result_warnings(result.value)
                    read = _result_form(result.value)
                    present = _result_directory(result.value, read)  # (audit adopt-py: one call, names and fields)
                    # the outputs the core marked absent for this call (the RESULT's "@present", one byte per output
                    # in the method's output order): an output whose condition ("when") failed is left out of the
                    # answer, as a rows method's is (lstm / gru / rnn(return_state=False) answer the output alone; was
                    # (output, None)). An output the method always has but which is empty for this model (the
                    # manifest's absent_when_empty, `slot.absent`: load_control's max_iterations) keeps its place as
                    # None, so the answer's length does not depend on the file. One dict lookup per call
                    marks = _present_of(read, len(specs))
                    if marks is not None:
                        gone = frozenset(k for k, s in enumerate(specs) if not marks[k] and s[0] not in slot.absent)
                    declared = {s[0] for s in specs}
                    tree = None
                    for k, s in enumerate(specs):
                        if k in gone:
                            continue  # absent for this call: nothing of it is read (it is left out of the answer below)
                        name, kind, per = s[0], s[1], s[4]
                        if not per and ((len(s) > 5 and s[5]) or (len(s) > 6 and s[6] in _NAMES_FORMS)):
                            # lane wire-gen2 (nn-cnn W3): the member names the fields (a state_dict): every field
                            # the RESULT gives that is no other declared output and no notice, in the RESULT's order
                            # (lane adapt2, "names_dict": every field, its TEXT field `name` the order)
                            fields[name] = {n: v for n, v in _result_fields(result.value, read).items()
                                            if n not in declared or n == name}
                        elif not per and kind in ("data", "tensors", "state") and name in present:
                            fields[name] = _result_field(result.value, name, None, present)
                        elif per or kind == "data":
                            # glue (lane thin5-core, D3; was the template's `_contain` wrap): an output the core answers
                            # nested (a container: Session.shape's tuple, learning_rates' list), read by the one nested
                            # reader, once, only when a declared field is not a plain one (no cost for any other call).
                            # core12 (last-py N1): a per-output list is the core's one LIST named after the output
                            # ("<name>.<k>" in "@nesting", core/member_result.mojo), read here too
                            if tree is None:
                                tree = _nest_flat(_result_fields(result.value, read)) if read[2] else {}
                            if isinstance(tree, dict) and name in tree:
                                fields[name] = tree[name]
                            elif per:
                                fields[name] = []  # no item: the RESULT has no "<name>" list (was `_list_fields`' [])
                    if slot.python_list == "bytes_list" and "offsets" in present:
                        # (lane w407a: pretokenize's cut points, the RESULT's field beside its bytes)
                        fields["offsets"] = _result_field(result.value, "offsets", None, present)
            finally:
                if result.value:
                    _result_free(result.value)
            found = self._call_notices(h, rc)
        del keep, akeep, dkeep
        _warn(notes, 4, self._NAME)
        _warn(found, 4, self._NAME)
        if slot.python_list and not given_dst:
            return _python_list(slot.python_list, fields, [s[0] for s in specs])
        out = []
        returns_self = False
        for k, s in enumerate(specs):
            name, kind, form, cls_name = s[0], s[1], s[2], s[3]
            if k in given_dst:
                continue  # parity-par W-PAR3: written into the caller's buffer
            if k in gone:
                continue  # the core marked it absent for this call ("@present"): left out of the answer
            if kind == "self":
                returns_self = True
                continue
            if kind == "none":
                continue
            if kind == "tensor":
                # lane w640 (S7): a tensor handle as the class's PyTorch-like tensor (`_TENSOR`, the manifest's
                # "python_tensor_class"; still the int handle), or the int itself; one attribute read per output
                out.append(self._tensor_of(int(cells[k][0])))
            elif kind == "int":
                out.append(int(cells[k][0]))
            elif kind == "scalar":
                out.append(value.value)
            elif kind == "state":
                if k in cells and cells[k][1]:
                    out.append(_state_of(cells[k], cls_name))
                elif fields.get(name) is not None:
                    out.append(_state_of(fields[name], cls_name))
                else:
                    out.append(None)
            elif kind == "tensors":
                # (lane w1215a: a rank-0 field is ONE tensor, not a list: Session.scan's final_state for one init_state;
                # was iterated as a list, a TypeError. One type test per such output)
                v = fields.get(name)
                out.append(None if v is None else self._tensor_of(v) if type(v) is int
                           else [self._tensor_of(int(i)) for i in (v.tolist() if hasattr(v, "tolist") else v)])
            elif len(s) > 6 and s[6] in _NAMES_FORMS:
                # (lane adapt2, lm3c 5: GenerationStream.state_dict: the fields as a dict in its names' order; lane
                # old-python-core r3 PF: "names_values" / "names_items", CausalLM.parameters / named_parameters, the
                # same dict as Python's iterator of its arrays / of its (name, array) pairs)
                named = _names_dict(fields.get(name) or {}, name)
                out.append(iter(named.values()) if s[6] == "names_values" else iter(named.items())
                           if s[6] == "names_items" else named)
            elif len(s) > 5 and s[5]:
                # (lane wire-gen2: a member-named output as Python's form: a dict, or an iterator of its values / items;
                # lane adapt2: "flat_dict", the dotted names nested as Python's dict, nn2b2 W2)
                v = fields.get(name) or {}
                if s[6] in _MODULE_FORMS:
                    # (lane w600, S1: Sequential.parameters / named_parameters: the model's own parameters, which
                    # an optimizer binds to, iterated as the read-only copies or (name, copy) pairs)
                    out.append(_ModuleParameters(self, v, s[6] == "module_items"))
                    continue
                out.append(iter(v.values()) if s[6] == "iter_values" else iter(v.items()) if s[6] == "iter_items"
                           else _nest_flat(v) if s[6] == "flat_dict" else v)
            else:
                out.append(_decode_text(fields.get(name), form))
        if given_dst:
            return into  # Python's: the dict (export_raw) or the buffer (export_gradients, fold_export) it was given
        if not out:
            return self if returns_self else None
        if slot.one_or_tuple and type(out[0]) is list:
            # lane w481: a lone per-output output (a program's outputs): one array for one output, else a tuple
            return out[0][0] if len(out[0]) == 1 else tuple(out[0])
        return out[0] if len(out) == 1 else tuple(out)

    def _arrays_call(self, slot, arrays, kw=None):
        """A method with a declared array block that is no admission (nn3's load_state_dict; the constructor's named
        arrays, `construct_with`): its keywords by name, its arrays as the block."""
        _usable(slot)
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = (_keywords(kw) or _EMPTY).c()
        return _answered(self._block_call(slot, n, kinds, numbers, integers, texts, tuples, handles, arrays, keep,
                                          keywords=keys), _device_answer(_first_array(arrays or ())))  # (lane w1452)

    # (adapters3, wire6 W6-4: `_deliver`, the second delivering call of a "delivered_by" dict param, deleted: the
    # core's mojolearn_estimator_new_with_block now delivers the construction's block to that method itself)

    def _fit_keyword_arrays(self, slot, X, y, w, kw):
        """lane wire-gen2 (lack-a2 W10; wire-core contract A3.1 (b), lack-a2 W9): a FIT whose keyword ARRAYS travel in
        mojolearn_member_call_named's array block under their keyword (a tuple keyword's items in order under the
        repeated key: eval_set=[(X_val, y_val)] or (X_val, y_val, w_val)); the other keywords as named values. A partial
        step (op PARTIAL_FIT) is the same call: the flags' query field is the fit output, 0 for a fit and a partial step.
        A fit with an output (fit_transform(X, graph=...), fit_predict(X, connectivity=...)) asks it in a RESULT, sized
        by the core (`_result_call`). The arrays are passed by pointer in their own dtype (the core casts once)."""
        d = self.__dict__
        # (lane py-thin: the block is `_keyword_array_block`'s, the one keyword-array reader; this copy deleted)
        rest, (na, akeys, aaddr, aranks, ashapes, adtypes, akeep) = _keyword_array_block(slot, kw)
        # (lane w481, w480 cause I: X None is NO X (NULL) for every fit, as `_fit` sends it; the core admits an absent
        # optional X, UMAP.fit_transform(None, graph=...), and refuses a required one in its words. Was: None sent
        # through `_x_in` whenever the method takes an X, refused here as an unreadable object)
        x = _NO_IN if X is None else _x_in(X, xdtype=slot.xdtype)
        ya = self._call_y(slot, y)  # ABI 14: as the caller holds it
        wa = _w_in(w)
        # (adapters3, wire6 W6-1: X's column names as the reserved "feature_names_in")
        named = _with_feature_names(_keywords(rest), X) or _EMPTY
        packed = named.c()
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = packed
        out = None
        with d["_lock"]:
            h = self._live()
            if slot.fit_output:
                # 2026-12-16: the fit's output in a RESULT (the core's FIT with its fit output in the query field, no
                # dst). Was: the flags' query 0 for every fit here, so fit_transform / fit_predict given a keyword
                # array ran the plain fit and returned the estimator, not the output
                out = self._result_call(h, slot.op, x, ya, wa, packed, slot.fit_output,
                                        block=(na, akeys, aaddr, aranks, ashapes, adtypes))
                self._fit_done()
            else:
                # (2026-12-16: the flags are CALL_NOTICES alone for a fit and a partial step. Was: a partial step's
                # MOJOLEARN_OP_PARTIAL_FIT in the query field, which the core refuses, so partial_fit(X, y, lengths=)
                # of the recurrent estimators was refused)
                rc = _member_call_named(d["_family"], h, slot.op, x.addr, x.rows, x.cols, x.dtype, ya.addr, ya.rows,
                                        ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers,
                                        integers, texts, tuples, handles, na, akeys, aaddr, aranks, ashapes, adtypes,
                                        0, None, None, None, None, CALL_NOTICES, None, None)
                self._own_changed()  # (lane predict-cache: a fit: its kept forms go stale)
                text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
                if text is not None:
                    raise self._refused_fit(h, text, 4)
                self._fit_done()
                self._warn_noticed(h, rc, 4)  # (wire6 W6-2; the user's line: here <- _fit <- fit)
        del akeep, keep
        return self if out is None else _answered(out, _device_answer(X if X is not None else y))  # (as `_fit`'s)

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
                                    None, None, None, slot.fit_output | CALL_NOTICES, None, byref(result))
            self._own_changed()  # (lane predict-cache: a fit: its kept forms go stale)
            text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
            if result.value:
                _result_free(result.value)
            if text is not None:
                raise _exception(text)
            self._fit_done()
            self._warn_noticed(h, rc, 3)  # (wire6 W6-2; the user's line: here <- the method)
        del akeep
        return self

    @classmethod
    def _construct_named(cls, entry, values, defaults, specs, arrays=None):
        """A named constructor (C56: the manifest's "constructs" entry "<Class>.<method>", or a module-level maker of
        another class: UNet makes a Sequential): the state made by the ENTRY's name from the values given (those that
        are not their default object), wrapped as `cls`. The constructor's checks are the core's. `arrays` (w23-python,
        conv_c.py153 call 3): a "delivered_by" value's array block (`_delivered_block`: LanguageModel(parameters=)), in
        the same ONE call, which the core hands to the delivering method (load_registry) and whose refusal is the
        construction's; was sent as a dict of arrays at NEW alone, so a registry of the wrong length was never read."""
        named = _Named()
        for (key, vtype, reading), v, dflt in zip(specs, values, defaults):
            if v is not dflt:
                _pack_value(named, key, v, vtype, reading)
        family, state = _new_state(entry, named, arrays, None)
        obj = _wrap_state(family, state, cls, fitted=True)
        if obj.__dict__["_mask"] & CALL_NOTICES:
            # (lane old-python-core r2 F9: CausalLM.load's NumericProfileSpeedWarning, read only when the construction
            # left one; the user's line: _construct_named <- the generated classmethod)
            obj._warn_constructed(3)
        return obj

    def check(self, X, *, method=None, fit=None, fit_both=False, max_rows=None, library=None):
        """Run one method of this fitted estimator on this library's device and on the other device's library and
        compare the two answers bit for bit (the core's check: the package's top-level `check` with this estimator).
        Returns the core's verdict as a dict."""
        from ._generated_functions import FUNCTIONS  # the generated top-level check (imported once, here)
        fn = FUNCTIONS.get("", {}).get("check")
        if fn is None:
            raise _coded(NotImplementedError,
                         "check: the loaded package offers no top-level check (its C path is not served)")
        verdict = fn(self, X, method=method, fit=fit, fit_both=fit_both, max_rows=max_rows, library=library)
        return _json.loads(verdict) if isinstance(verdict, (str, bytes, bytearray)) else verdict

    def _sparse_call(self, slot, X, kw, y=None, w=None, inputs=None, fit=False):
        """sparse W.4 / wire-core contract A3.6: a method whose result keeps a sparse X's form (the manifest's method
        "sparse" "output" "same" / "csr": ClippedStandardScaler, HighlyVariableGenes.transform of a sparse X): the
        call kept in a RESULT, its fields data / indices / indptr / shape (absent structure fields: X's own, the
        result shares X's structure), returned as X's own sparse class (duck typed: no SciPy import), else a
        SparseOutput. `fit` (lane w481): the fit method's own form of it (fit_transform of a sparse X:
        Log1pTransformer, TotalCountNormalizer, HighlyVariableGenes): ONE mojolearn_member_call_named of op FIT with
        the fit output in the flags' query field, y, the weights and the fit's named values as `_fit` sends them, no
        dst and a RESULT (the C root's sparse RESULT fit, src/capi/mojolearn_core_capi.mojo `member_state_fit_result`
        with sparse True); the estimator is left fitted. Was: `_fit` sized and sent a DENSE dst, which the core refuses
        for a sparse X (core/sparse_admit.mojo `sparse_same_open`)."""
        X = _sparse_native(X)  # (F14) a BSR / DIA / DOK / LIL X as its own CSR, once: the result takes CSR's class
        x = _x_in(X)
        d = self.__dict__
        if fit:
            ya, wa = self._call_y(slot, y), _w_in(w)
            yw = (ya.addr, ya.rows, ya.cols, ya.dtype, wa.addr, wa.rows, wa.dtype)
            named = _call_values(kw, inputs, None, None, X)  # (as `_fit`: the core forgets the old feature names)
            op, flags = OP_FIT, slot.fit_output | CALL_NOTICES
        else:
            yw = (None, 0, 0, 0, None, 0, 0)
            named = _keywords(kw)
            op, flags = slot.op, slot.flags | CALL_NOTICES
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = (named or _EMPTY).c()
        value = c_double(0.0)
        result = c_int64(0)
        found = ()
        with d["_lock"]:
            h = self._live()
            rc = _member_call_named(d["_family"], h, op, x.addr, x.rows, x.cols, x.dtype, *yw, n, keys, kinds, numbers,
                                    integers, texts, tuples, handles, 0, None, None, None, None, None, 0, None, None,
                                    None, None, flags, byref(value), byref(result))
            if fit or slot.flags & _QUERY_MASK or slot.op not in _PLAIN_OPS:
                self._own_changed()  # (lane predict-cache: a call that may change its state: its kept forms go stale)
            # (wire6 W6-2: MOJOLEARN_NOTICED is success; its warnings read below)
            text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
            fields = {}
            try:
                if text is not None:
                    raise self._refused_fit(h, text, 4) if fit else _exception(text)
                if result.value:
                    present = _result_directory(result.value)  # (audit adopt-py: one call, names and fields)
                    for name in ("data", "indices", "indptr", "shape", "layout"):
                        if name in present:
                            fields[name] = _result_field(result.value, name, None, present)
            finally:
                if result.value:
                    _result_free(result.value)
            if fit:
                self._fit_done()
                found = self._call_notices(h, rc)  # (as `_fit`: a kind that keeps notices, or MOJOLEARN_NOTICED)
            else:
                self._warn_noticed(h, rc, 4)  # (the user's line: _sparse_call <- _apply <- the method)
        _warn(found, 4, self._NAME)  # (a fit's: _warn <- _sparse_call <- _fit <- the method <- the user)
        # ABI 14 (core-labels-out row 25): the RESULT always answers its structure (a result sharing X's structure
        # carries X's indices / indptr itself); nothing is taken from X here
        data, indices, indptr = fields.get("data"), fields.get("indices"), fields.get("indptr")
        shape = fields.get("shape")
        shape = tuple(int(s) for s in (shape.tolist() if hasattr(shape, "tolist") else shape))
        # lane w849: a RESULT without "layout" is a CSR of its own structure whatever X's format is: a CSC X's class read
        # a square one's rows as columns
        return _sparse_like(X, SparseOutput(data, indices, indptr, shape), "layout" not in fields)

    def _method_for(self, method, flags):
        """ABI 14 (core-params row 26): the index of the method a call of method `method` with these flag keywords
        runs, the core's choice (mojolearn_estimator_method_for: two flags set, or a flag whose method this library
        does not serve, refused in its words)."""
        named = _Named()
        for k, v in flags:
            _pack(named, k.encode("utf-8"), v, "")
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
        chosen = c_int64(method)
        with self._lock:
            rc = _method_for(self._live(), method, n, keys, kinds, numbers, integers, texts, tuples, handles,
                             byref(chosen))
        if rc:
            _raise("estimator_method_for", rc)
        return chosen.value

    def _flag(self, value, names, level=None, fitted=False):
        """A python_flags call's answer in Python's tuple order (lack-a W2): `value` the flag method's outputs (a
        named tuple, attribute access by output name), `names` the order Python returns them in. A forecaster's bounds
        ("lo" among the names) are statsforecast's dict: 'mean', 'fitted', then an entry a level, 'lo-95' .. 'hi-95' and
        'fitted-lo-95' .. 'fitted-hi-95', its key the level as it was given. The outputs a call did not ask are absent
        from `value`, the others in the order of `names`. Layout only: views of the bounds' last axis."""
        if len(names) == 1:
            return value  # (one output is itself: get_support(indices=True)'s positions)
        if "lo" not in names:
            return tuple(getattr(value, n) for n in names)
        levels = level.tolist() if hasattr(level, "tolist") else level
        levels = [] if levels is None else (list(levels) if isinstance(levels, (list, tuple)) else [levels])
        present = [n for n in names if (levels or n in ("mean", "fitted")) and (fitted or not n.startswith("fitted"))]
        held = dict(zip(present, value))
        out = {n: held[n] for n in ("mean", "fitted") if n in held}
        order = sorted(range(len(levels)), key=lambda k: levels[k])
        for prefix, low, high in (("", "lo", "hi"), ("fitted-", "fitted_lo", "fitted_hi")):
            if low in held:
                for k in reversed(order):  # driver-loop: over the asked levels, the widest interval first
                    out["%slo-%s" % (prefix, levels[k])] = held[low][..., k]
                for k in order:
                    out["%shi-%s" % (prefix, levels[k])] = held[high][..., k]
        return out

    def _shape_result(self, slot, fields, value, gone=()):
        """The Python form of a RESULT: a grid's candidates as dicts of the caller's own values, a splitter's folds as
        (train, test) pairs, one output as itself, several as a named tuple (attribute and position access). `gone`:
        the outputs the core marked absent for this call ("@present"), left out as a function's absent outputs are."""
        if slot.grid:
            # lane adopt-py (core-forms B3): the core answers each candidate as its VALUES (getitem: one field per
            # parameter name; iter: "<i>.<name>" in a LIST), an estimator candidate the handle given (read back as the
            # caller's object by `_named`); read by the one nested reader. `_grid_candidates` (the positions mapped onto
            # the caller's lists) is deleted
            made = _nest_flat(fields)
            return made if slot.protocol == "getitem" else iter(made if isinstance(made, list) else ())
        if slot.nested:
            # result[a][b] (the manifest's "nested_result"; audit-p3-n-mixbayes R2-J): lane adapters-thin (row 10), the
            # core answers the fields by DOTTED names ("a.b"), read by the one nested reader (`_nest_flat`); the split
            # at the manifest's separator is deleted
            out = _nest_flat(fields)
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
        if slot.absent and len(slot.absent) == len(slot.outputs) > 1:
            # w17-python: a RESULT whose every output the core may leave out answers BY NAME (the names the model has:
            # MCMC.get_samples' sites, get_extra_fields' fields, session_info's counters), so Python's form is the dict
            # of the present ones in the manifest's order (numpyro's dict, the old session_info's dict). Was the named
            # tuple of every output with None for the absent ones, so `list(get_samples())` was its values. Layout only:
            # `fields` holds the present ones already (`_named`); two compares per call
            return {name: fields[name] for name in slot.outputs if name in fields}
        if gone:
            # an output the core marked absent ("@present" 0: kneighbors(return_distance=False)'s distances) is left
            # out, as the function form leaves one out: one output left is itself (scikit-learn's indices alone),
            # several the tuple of those that exist in their order, none Python's None. Layout only
            left = [fields.get(name) for name in slot.outputs if name not in gone]
            out = None if not left else (left[0] if len(left) == 1 else tuple(left))
            return {slot.output_key: out} if slot.output_key else out
        if len(slot.outputs) == 1:
            out = fields.get(slot.outputs[0])
        else:
            out = slot.result_type(*(fields.get(name) for name in slot.outputs))
        return {slot.output_key: out} if slot.output_key else out

    def _call(self, slot, h, x, ya, wa, packed, dst, shape, code, value, block=None, kept=False):
        """mojolearn_member_call, or mojolearn_member_call_named when a keyword is given (the core checks it and
        refuses an unknown one in Python's words). Called under the estimator's lock. `block` (lane parity29): the
        call's keyword arrays, `_keyword_array_block`'s (n, keys, arrays, ranks, shapes, dtypes, keep), or None.
        `kept` (lane predict-cache): the dst was sized from a KEPT form (`_kept_form`): the core checks its extents
        (MOJOLEARN_CALL_CHECK_DST) and only a stale destination is returned for a fresh sizing ask; None
        is returned on success."""
        family = self.__dict__["_family"]
        na, akeys, aaddr, aranks, ashapes, adtypes = (0, None, None, None, None, None) if block is None else block[:6]
        xw = x.dtype
        if (slot.op == OP_TRANSFORM or slot.op == OP_TRANSFORM + 1) and (xw == LAYOUT_STRIDED or xw & LAYOUT_DLPACK) \
                and not x.copied and _writable(x.keep[1]):
            # audit doors-data F (capi/mojolearn_core.h MOJOLEARN_ARRAY_INOUT on x_dtype): the caller's own X, described
            # and writable (a layout fact the core cannot see), is marked so; the core alone decides whether to write it
            # (copy=False: a float32 X it admits by pointer; a converted X's copy is never the caller's). (lane py-thin:
            # was a float32 dense-pointer test here, a dtype decision; X is always described now)
            xw |= ARRAY_INOUT
        # lane adopt-py (behind-c-a E1): EVERY call is ONE mojolearn_member_call_named; a call with no keyword, no array
        # block and no RESULT asked runs mojolearn_member_call's body at its cost (the header's rule), its dst extents
        # checked by the core (MOJOLEARN_CALL_CHECK_DST, as mojolearn_member_call checked them). Was a choice between
        # the two entries here
        plain = packed is None and block is None
        n, keys, kinds, numbers, integers, texts, tuples, handles, keep = packed or _EMPTY_PACKED
        result = c_int64(0)
        # (`shape` the dst's descriptor, `_dst_shape`; adapters-a-owed: the dst block is `_one_dst`'s, as a fit's)
        n_dst, dsts, ranks, shapes, dtypes, keep2 = _one_dst(dst, shape, code)
        rc = _member_call_named(family, h, slot.op, x.addr, x.rows, x.cols, xw, ya.addr, ya.rows, ya.cols,
                                ya.dtype, wa.addr, wa.rows, wa.dtype, n, keys, kinds, numbers, integers, texts, tuples,
                                handles, na, akeys, aaddr, aranks, ashapes, adtypes, n_dst, dsts, ranks, shapes, dtypes,
                                slot.flags | CALL_NOTICES | (kept or (CALL_CHECK_DST if plain and dst is not None else 0)),
                                value, None if plain else byref(result))
        if slot.flags & _QUERY_MASK or slot.op not in _PLAIN_OPS:
            self._own_changed()  # (lane predict-cache: a call that may change its state: its kept forms go stale)
        del block  # (the arrays' words were read through the block's pointers during the call)
        # the refusal text is read BEFORE any other call on this thread (capi/mojolearn_core.h THREADS: "read
        # mojolearn_core_last_error ... before that thread's next call that may refuse"); wire6 W6-2: MOJOLEARN_NOTICED
        # is success
        text = _text_of_error("call_named", rc) if rc and rc != NOTICED else None
        notes = ()
        if result.value:
            try:
                if text is None:
                    notes = _result_warnings(result.value)  # ABI 11: its warnings, read before the free
            finally:
                _result_free(result.value)  # an offered method writes its one output into dst; a RESULT kept is freed
        if text is not None:
            if kept and rc == FORM_STALE:
                return text  # (lane predict-cache: `_apply` asks the form again before raising it)
            raise _exception(text)
        _warn(notes, 4, self._NAME)  # the user's line: _call <- _apply <- the method
        self._warn_noticed(h, rc, 4)

    # ---- attributes by name

    def _read_attribute(self, key, rank=None, want=None):
        """One fitted attribute, laid out by the core's PRESENTED FORM (ABI 14, core-labels-out rows 8 / 9:
        mojolearn_estimator_attribute_form, once per first read after a fit): its kind (array, scalar, texts, bool,
        list, None, state(s), optional integers), rank, extents and dtype (classes_ in the fit's label dtype). `rank` /
        `want` (the manifest's) are kept for the callers' signature: the core decides both now. (Deleted: the rank /
        bool / labels-dtype rules and the sentinel decoding.)"""
        d = self.__dict__
        with d["_lock"]:
            h = self._live()
            form = (c_int64 * 6)()
            rc = _attribute_form(self._NAME_B, h, key, form)
            if rc:
                _raise("attribute_form", rc)
            kind, r, code = form[0], form[1], form[5]
            ext = tuple(form[2 + j] for j in range(max(min(r, 3), 0)))
            if r > 3 and kind == _W["PRESENT_ARRAY"]:
                # ABI 15 (lane parity-wiring, parity-large-c W5): the full shape of a rank-4+ attribute (Conv2d weight_)
                rk, full = c_int64(), (c_int64 * 8)()
                rc = _attribute_shape_n(self._NAME_B, h, key, byref(rk), full, 8)
                if rc:
                    _raise("attribute_shape_n", rc)
                ext = tuple(full[j] for j in range(rk.value))
            if kind in (_W["PRESENT_STATE"], _W["PRESENT_STATES"]):
                return self._read_result(key)
            if kind == PRESENT_RESULT:
                # lane adapters-thin (rows 3-5): a container (tuple / list / rows / csr) the core writes nested
                return self._read_result(key)
            if kind == _W["PRESENT_NONE"]:
                return None
            if kind in (_W["PRESENT_LIST"], _W["PRESENT_OPTIONAL"]):
                n = form[2]
                items = [self._read_item(h, key, i, kind == _W["PRESENT_OPTIONAL"]) for i in range(n)]
                if code == DTYPE_TEXT and form[3] < 0 and _np is not None:
                    # classes_ of a fit on several outputs of object labels (word 3 is -1): each output's as objects
                    return [_np.asarray(item, dtype=object) for item in items]
                return items
            if kind == _W["PRESENT_TEXTS"] and form[3] != TEXT_FIXED and _np is not None:
                # lane w14-core item 1: the core's TEXT form word (word 3): classes_ of a fit on object labels is objects
                return _np.asarray(self._read_present(h, key, -1, kind, ext, code), dtype=object)
            return self._read_present(h, key, -1, kind, ext, code)

    # (Deleted, lane adapters-thin row 1: `_split_outputs`, the read of the counts attribute after the call and its cut;
    # the core answers a fit of several outputs in the list form, MOJOLEARN_CALL_FORM_LIST, read by `_apply`)

    def _read_present(self, h, key, item, kind, ext, code):
        """One value in its presented form: the bytes copied once into the language's array of that shape (a
        rank-0 scalar a Python number; TEXT values a list of str; U8 booleans a bool array). Layout only."""
        count = math.prod(ext)
        if kind == _W["PRESENT_TEXTS"]:
            rows, cols, dtype = c_int64(), c_int64(), c_int64()
            self._attribute_copy(h, key, item, None, 0, -1, rows, cols, dtype)
            n = rows.value * cols.value
            buf = ctypes.create_string_buffer(max(n, 1))
            if n:
                self._attribute_copy(h, key, item, ctypes.addressof(buf), n, -1, rows, cols, dtype)
            return _as_language(_texts_of(buf.raw[:n]))
        rows, cols, dtype = c_int64(), c_int64(), c_int64()
        if kind == _W["PRESENT_BOOL"]:
            # lane thin7-core (item 1): the core writes the flags as booleans (dst MOJOLEARN_DTYPE_BOOL); was
            # astype(bool) of the bytes here
            out, addr = _empty(_W["DTYPE_BOOL"], ext if ext else (1,))
            if count:
                self._attribute_copy(h, key, item, addr, count, _W["DTYPE_BOOL"], rows, cols, dtype)
            return bool(out[0]) if not ext else out
        if kind == _W["PRESENT_SCALAR"] or not ext:
            if code == _W["DTYPE_U64"]:
                # (lane w675a: a uint64 scalar in its own word, as stored: an int64 cell would read one past 2**63
                # as negative)
                cell = ctypes.c_uint64()
                self._attribute_copy(h, key, item, ctypes.addressof(cell), 8, code, rows, cols, dtype)
                return cell.value
            # (lane w675a: int16 / uint16 are integers too; they were read as float64 and answered a float)
            integer = code in (DTYPE_I32, DTYPE_I64, DTYPE_U8, DTYPE_U32, DTYPE_I8, _W["DTYPE_I16"], _W["DTYPE_U16"])
            cell = c_int64() if integer else c_double()
            self._attribute_copy(h, key, item, ctypes.addressof(cell), 8, DTYPE_I64 if integer else DTYPE_F64, rows,
                                 cols, dtype)
            return cell.value
        out, addr = _empty(code, ext)
        if count:
            self._attribute_copy(h, key, item, addr, count * _ITEM[code], code, rows, cols, dtype)
        return out

    def _read_item(self, h, key, i, optional):
        """Item i of a list attribute (mojolearn_estimator_attribute_item): an OPTIONAL item (core-labels-out row 9)
        is MOJOLEARN_DTYPE_NONE (the language's None) or one integer; any other item its stored rows x cols (a TEXT
        item a list of str). Layout only: its shape is the core's (mojolearn_estimator_attribute_item_shaped; lane
        thin7-core, was the one-row-is-a-vector rule here and the reshape by "item_shapes_from")."""
        rows, cols, dtype, rank = c_int64(), c_int64(), c_int64(), c_int64()
        ext = (c_int64 * 8)()
        rc = _attribute_item_shaped(self._NAME_B, h, key, i, None, 0, -1, byref(rows), byref(cols), byref(dtype),
                                    byref(rank), ext)
        if rc:
            _raise("attribute", rc)
        r, c, code = rows.value, cols.value, dtype.value
        if code == DTYPE_NONE:
            return None
        if optional:
            return self._read_present(h, key, i, _W["PRESENT_SCALAR"], (), DTYPE_I64)
        if code == DTYPE_TEXT:
            return self._read_present(h, key, i, _W["PRESENT_TEXTS"], (r, c), code)
        return self._read_present(h, key, i, _W["PRESENT_ARRAY"], tuple(ext[:max(rank.value, 0)]), code)

    def _read_result(self, key, present=False):
        """A RESULT attribute (mojolearn_estimator_result; `present` True: mojolearn_estimator_present, lane adopt-py,
        core-forms B1: the core's whole ANSWER of an attribute, a composed object's fields or keyed states by their
        keys, in the same forms) laid out by the form the core DECLARES in it (ABI 14,
        core-labels-out row 24: "@form", "@handles", "@names"): VALUE the field named as the attribute; FIELDS a dict of
        every field not starting with '@' (cv_results_, best_params_); STATE / STATES / NAMED_STATES the handle field's
        states (each beside the "family" field) wrapped in their classes, one, a list, or a dict by the "@names" field
        (named_estimators_); a handle 0 of family -1 is None (leftovers3 W-LO16: scorer_). The RESULT is freed; every
        handle is a new state, and one the wrapping did not take is freed here, never leaked. (Deleted: the guessing of
        the handle field and of the names field.)"""
        d = self.__dict__
        result = c_int64(0)
        # (lane fields-form: a present answer and its read in ONE call, mojolearn_estimator_present_read)
        bufs = _read_buffers() if present else None
        with d["_lock"]:
            if present:
                rc = _present_read_c(self._live(), key, byref(result), bufs[0], bufs[1], _READ_FIELDS,
                                     ctypes.addressof(bufs[2]), _READ_NAMES)
            else:
                rc = _estimator_result(self._live(), key, byref(result))
            text = _text_of_error("estimator_present" if present else "estimator_result", rc) if rc else None
        if text is not None:
            if result.value:
                _result_free(result.value)  # (an answer written before a refused read)
            raise _exception(text)
        handles = families = names = None
        try:
            # lane adapters-thin (rows 3-5, 11-15): the form by mojolearn_result_form; a value, a mapping, a nested
            # container (tuple / list / rows) or a CSR record by the one nested reader; only the state forms below
            # (lane fields-form: the RESULT's one read, made with the answer for a present read)
            read = _result_parse(result.value, *bufs) if present else _result_form(result.value)
            form = read[0]
            if form not in (_W["RESULT_FORM_STATE"], _W["RESULT_FORM_STATES"], _W["RESULT_FORM_NAMED_STATES"]):
                # (thin-core audit: the form asked once; lane adopt-py: an ESTIMATOR field, a param the caller gave,
                # is the caller's own object)
                return _result_value(result.value, read, d["_nested"])
            # (lane core-audit: the one field reader `_result_field`, its int64 words as Python ints; `_result_int64s`,
            # a second reader of the same field, deleted)
            # (lane fields-form: every field from the one read, "@handles" / "@names" among its form fields: no call)
            public, held = read[3], read[4]
            handles = _ints_of(_result_field(result.value, str(_result_field(result.value, "@handles", None, held)[0]),
                                             None, public))
            families = _ints_of(_result_field(result.value, "family", None, public))
            if form == _W["RESULT_FORM_NAMED_STATES"] and "@keys" in held:
                # (numeric keys as the numbers the core states, int64 or float64; lane w712a)
                names = _ints_of(_result_field(result.value, "@keys", None, held), lambda number: number)
            elif form == _W["RESULT_FORM_NAMED_STATES"]:
                names = [str(v) for v in _result_field(
                    result.value, str(_result_field(result.value, "@names", None, held)[0]), None, public)]
        except BaseException:
            if handles is not None and families is not None:
                for h, fam in zip(handles, families):
                    if h:
                        _member_free(fam, h)  # read, never wrapped: freed here
            raise
        finally:
            _result_free(result.value)
        lent = d["_lent"]
        out = []
        try:
            for h, fam in zip(handles, families):  # driver-loop: over the states the RESULT names
                out.append(None if h == 0 and fam < 0 else _wrap_state(fam, h, lent=dict(lent) if lent else None))
        except BaseException:
            for h, fam in list(zip(handles, families))[len(out) + 1:]:
                if h:
                    _member_free(fam, h)
            raise
        if names is not None:
            return dict(zip(names, out))
        if form == _W["RESULT_FORM_STATE"]:
            return out[0] if out else None
        return out

    # (Deleted, lane adopt-py (core-forms B2): `_result_object`, one attribute read per field of a result object after
    # its fit; the fit answers the object's fields in its RESULT, `_result_object_fit`.)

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

    def vendor_used(self, *, numeric_mode=None):
        """The backend this estimator runs on: ``'cpu'``, ``'metal'``, ``'cuda'`` or ``'hip'``, read from the
        library it runs on. Needs no fit.

        Parameters
        ----------
        numeric_mode : {'identical', 'fast'}, optional
            The mode of the calls asked about. The backend is the device's vendor in either mode, so the answer is
            the same; the keyword is taken as the old RandomSurvivalForest.vendor_used took it."""
        # lane api-fix (api-parity2-a row 62): the old keyword; the core's answer (mojolearn_member_used, the state's
        # route record) does not depend on it
        v = self._used()[0]
        return _VENDOR_WORDS.get(v, "unknown")

    # ---- model files (ABI 10, lane S1): the bytes the Python package's `save` writes, built and read by the core

    def save_bytes(self):
        """The fitted estimator as the bytes of its model file (what `save` writes)."""
        d = self.__dict__
        with d["_lock"]:  # the two calls are one operation of the state (capi/mojolearn_core.h THREADS)
            return _text_answer(_model_save, "model_save", (d["_family"], self._live()), decode=False)

    def save(self, path):
        """Save the fitted estimator to ``path``: the model file the core writes, which ``load`` (of this class, in
        any language of Mojolearn) restores and which predicts what this estimator predicts.

        Parameters
        ----------
        path : str or path-like
            Destination file.
        """
        data = self.save_bytes()
        with open(_fs_path(path, "path"), "wb") as f:  # (lane thin6-core, item 3: no caller hook invoked)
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
        with open(_fs_path(path, "path"), "rb") as f:  # (lane thin6-core, item 3: no caller hook invoked)
            data = f.read()
        return cls.load_bytes(data, device=device)

    @classmethod
    def load_bytes(cls, data, *, device=None):
        """An estimator from the bytes of its model file (``load`` reads them from a path). The file's class is
        checked by the core: a file of another class is refused in its words (ABI 14, core-state row 21:
        mojolearn_model_load_as; ``mojolearn.load_model`` loads any file as its own class)."""
        family, state = _model_load_state(data, device, cls._NAME_B if cls is not _Estimator else None)
        # the parameters as the file holds them (scikit-learn's get_params of the loaded model): read once
        obj = _wrap_state(family, state, cls if cls is not _Estimator else None)
        # (lane old-python-core r2 F1: the load's warnings, read once: a .npy header's invalid escape sequence, the
        # core's DeprecationWarning on the loaded state's notice channel; one C call when there is none)
        with obj.__dict__["_lock"]:
            found = obj._notices(obj._live())
        _warn(found, 2, obj._NAME)  # (the load's warnings: almost always none)
        return obj

    # ---- scikit-learn's clone (ABI 10, mojolearn_estimator_clone)

    def __sklearn_clone__(self):
        """scikit-learn's clone: a new UNFITTED estimator with the same parameters, made by the core from this
        state's own named values (mojolearn_estimator_clone; ABI 14, core-state row 19: a META state and one with a
        grid or folds too). Nested Python estimators are cloned as scikit-learn clones them. (Deleted: the
        constructor fallbacks on pending params, grids and a refusal text.)"""
        d = self.__dict__
        family, state = c_int64(-1), c_int64(0)
        with d["_lock"]:
            rc = _estimator_clone(self._live(), byref(family), byref(state))
            text = _text_of_error("estimator_clone", rc) if rc else None
        if text is not None:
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
            # (a RandomStream given as a seed is the same stream in the clone's state: the core's clone shares it)
            od[name] = v.__sklearn_clone__() if isinstance(v, _Estimator) and v._NAME != "RandomStream" else v
        for name in cls._OWN_PARAMS:  # a user subclass's own parameters, as scikit-learn's clone copies them
            if name in d:
                od[name] = d[name]
        od["_extra"] = dict(d["_extra"]) if d.get("_extra") else None
        # lane adopt-py (B3): the handles the clone's state carries as given (a grid's estimator candidates: the core
        # carries the grid) read back as the caller's objects, as `_grid_entries` (deleted) made them
        od["_nested"].update(d["_nested"])
        kind = _output_kind(self)
        if kind:  # scikit-learn's clone keeps set_output's choice
            _output_to(obj, kind)
        return obj


_EMPTY = _Named()
_EMPTY_PACKED = _EMPTY.c()


def _dst_shape(form):
    """THE DST DESCRIPTION, one rule for a fit output and a call's answer (R's and MATLAB's `ml_dst_rank`): the rows x
    cols the member writes (form[0], form[1]), C order, rank 2; a rank-1 answer of at most one native column its rows
    alone, rank 1. A rank-1 answer of several native columns (one code per time step) is the core's one vector of
    rows x cols values in its row-major order (core/member_present.mojo `member_present_rank_words`): its storage stays
    that presented vector (`_empty` of form[4 .. ]), described as rows x cols, the same C-order bytes (a rank-1
    descriptor reads as one column and the core refuses it). (adapters-a-owed: was one expression in the fit and
    another in the call, the fit's at the presented extents.) Once per call."""
    return (form[0],) if form[3] == 1 and form[1] <= 1 else (form[0], form[1])


def _one_dst(dst, shape, code):
    """mojolearn_member_call_named's dst block of ONE output (lane adopt-py, behind-c-a E1: every fit and call goes
    through that entry): `dst` the output's address (None: no dst, n_dst 0), `shape` its extents (the core's form), `code`
    its dtype word. Returns (n_dst, dsts, ranks, shapes, dtypes, keep): the arrays the call reads, kept by the caller
    until it returns. Layout only; once per call."""
    if dst is None:
        return 0, None, None, None, None, ()
    extents = (c_int64 * max(len(shape), 1))(*shape)
    addr = (c_void_p * 1)(dst)
    shape_at = (c_void_p * 1)(ctypes.addressof(extents))
    ranks, dtypes = (c_int64 * 1)(len(shape)), (c_int64 * 1)(code)
    return 1, ctypes.addressof(addr), ranks, ctypes.addressof(shape_at), dtypes, (extents, addr, shape_at)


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


def _device_word(device):
    """A `device` argument as the core's device word (ABI 14, core-admission row 22: mojolearn_device_word; the core
    refuses a value with no word in the constructor's words). None: None; a str: its text; anything else: its repr,
    which the core refuses."""
    word = c_int64(0)
    if device is None:
        rc = _device_word_c(None, 1, byref(word))
    elif isinstance(device, str):
        rc = _device_word_c(device.encode("utf-8", "replace"), 1, byref(word))
    else:
        rc = _device_word_c(repr(device).encode("utf-8", "replace"), 0, byref(word))
    if rc:
        _raise("device_word", rc)
    return word.value


def _model_load_state(data, device, expected=None):
    """(family, state) of a model file's bytes (mojolearn_model_load_as with the expected class, `expected` bytes or
    None for any; the core refuses a file it does not read or of another class, in words)."""
    word = _device_word(device)
    family, state = c_int64(-1), c_int64(0)
    data = bytes(data)
    src = ctypes.create_string_buffer(data, max(len(data), 1))
    rc = _model_load_as(ctypes.addressof(src) if len(data) else None, len(data), word, expected, byref(family),
                        byref(state))  # (the core takes the process-wide lock for a load)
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
        with open(_fs_path(source, "source"), "rb") as f:  # (lane thin6-core, item 3: no caller hook invoked)
            data = f.read()
    return _Estimator.load_bytes(data, device=device)


# lane final-adapt (mrun2-py's `framework` SKIP; the common form of the other eight adapters: C++ / Rust
# Estimator::from_framework, Go NewFramework, Julia from_framework, MATLAB Model.from_framework, Lean
# Estimator.makeFramework, Mojo Member.framework, R's parsnip door): ONE call of mojolearn_estimator_new_framework
_new_framework = _C["mojolearn_estimator_new_framework"]


def from_framework(framework, model, mode, **params):
    """Make an estimator from another framework's model description: the estimator the core chooses for it, with
    the arguments converted by the core.

    Parameters
    ----------
    framework : str
        The framework whose description is given (``"parsnip"``: tidymodels).
    model : str
        The framework's model name (``"logistic_reg"``).
    mode : str
        The framework's mode (``"classification"``, ``"regression"``).
    **params
        The framework's arguments by its own names, and the engine's by the estimator's.

    Returns
    -------
    estimator
        A new, unfitted estimator of the class the core chose.

    Examples
    --------
    >>> import mojolearn_capi as ml
    >>> m = ml.from_framework("parsnip", "logistic_reg", "classification", penalty=0.1)
    """
    named = _Named()
    for key, v in params.items():
        _pack_value(named, key.encode("utf-8"), v, None)
    family, state = c_int64(-1), c_int64(0)
    n, keys, kinds, numbers, integers, texts, tuples, handles, keep = named.c()
    rc = _new_framework(str(framework).encode("utf-8"), str(model).encode("utf-8"), str(mode).encode("utf-8"), n,
                        keys, kinds, numbers, integers, texts, tuples, handles, byref(family), byref(state))
    del keep
    if rc:
        _raise("estimator_new_framework", rc)
    return _wrap_state(family.value, state.value, None, fitted=False)


def model_format(source):
    """The format tag of a model file written by an estimator's ``save`` (in any language of Mojolearn), without
    loading it.

    Parameters
    ----------
    source : str, path-like, or bytes
        The file's path, or its bytes.

    Returns
    -------
    str
        The file's format tag (``"mojolearn-meta-1"`` for a meta-estimator's file).

    Examples
    --------
    >>> import mojolearn_capi as ml
    >>> ml.model_format(ml.KMeans(n_clusters=2).fit([[0.0], [1.0]]).save_bytes())  # doctest: +SKIP
    """
    # lane core9 (mrun-py PRODUCT GAP 1): one call of mojolearn_model_format, two-call text protocol
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        with open(_fs_path(source, "source"), "rb") as f:
            data = f.read()
    src = data if data else None  # bytes go to the void* by pointer (ctypes), no copy; NULL only with length 0
    return _text_answer(_model_format, "model_format", (src, len(data)))


def _from_state(cls, blob, fitted, own=None, extra=None, output=None):
    """Unpickling (ABI 14, core-state row 15): the state the core's blob holds (mojolearn_state_load, the class
    expected: another class or another library build is refused in its words), wrapped in `cls`, its params read from
    the core; a user subclass's own params set back; set_output's container (`output`) set back."""
    family, state = c_int64(-1), c_int64(0)
    blob = bytes(blob)
    src = ctypes.create_string_buffer(blob, max(len(blob), 1))
    rc = _state_load(ctypes.addressof(src) if blob else None, len(blob), DEVICE_DEFAULT, cls._NAME_B or None,
                     byref(family), byref(state))
    if rc:
        _raise("state_load", rc)
    obj = _wrap_state(family.value, state.value, cls, fitted=fitted)
    for k, v in (own or {}).items():
        object.__setattr__(obj, k, v)
    obj.__dict__["_extra"] = dict(extra) if extra else None
    if output:
        _output_to(obj, output)
    return obj


#: where a warning class of a given NAME is looked up (the name is the core's: _K.NOTICE_CATEGORIES, generated from the
#: manifest's notice_categories): scikit-learn's or NumPy's own class when that package is imported, else this
#: package's or Python's built-in class of that name, else RuntimeWarning (FitFailedWarning's base, when scikit-learn
#: is not imported). A host-language lookup, once per warning raised; no table of the core's classes here. Audit
#: w656a: scipy.stats too (ConstantInputWarning, pearsonr's), so a filter on SciPy's class catches ours; only a module
#: already imported is read (sys.modules), never imported here.
_WARNING_MODULES = ("sklearn.exceptions", "numpy.exceptions", "numpy", "scipy.stats", "scipy.optimize", "scipy.sparse.linalg",
                    "scipy.integrate", "scipy.signal", "scipy.io.matlab", "scipy.io.wavfile", "scipy.linalg",
                    "scipy.cluster.hierarchy")


def _warning_class(category):
    name = _K.NOTICE_CATEGORIES.get(category)
    if name is None:
        return UserWarning
    for home in _WARNING_MODULES:
        found = getattr(sys.modules.get(home), name, None)
        if isinstance(found, type) and issubclass(found, Warning):
            return found
    found = globals().get(name, getattr(builtins, name, None))
    return found if isinstance(found, type) and issubclass(found, Warning) else RuntimeWarning


# (Deleted, lane thin3-core: `_construct_by_name`, used by nothing but a test, which now holds it.)


def estimator_names():
    """Every estimator name the loaded library describes (mojolearn_estimator_count / _name)."""
    return [_text_answer(_estimator_name, "estimator_name", (i,))
            for i in range(_estimator_count())]  # driver-loop: over the library's estimator names


# ---- the base class of the quasi-Monte Carlo engines (lane w805: scipy.stats.qmc.QMCEngine)


class QMCEngine(metaclass=abc.ABCMeta):
    """The type every engine of `stats.qmc` is an instance of, as scipy.stats.qmc.QMCEngine: Sobol, Halton,
    LatinHypercube, PoissonDisk, MultivariateNormalQMC and MultinomialQMC. It is for isinstance: it makes no engine
    itself, and an engine of your own (a subclass with its own _random) is refused, for no function of yours runs
    inside a computation."""

    _REFUSED = ("%s: no function of yours is called inside a computation, so an engine is one of stats.qmc's: Sobol, "
                "Halton, LatinHypercube, PoissonDisk, MultivariateNormalQMC or MultinomialQMC")

    def __init__(self, *args, **kwds):
        raise _type_error(self._REFUSED % "QMCEngine is a base class")

    def __init_subclass__(cls, **kwds):
        raise _type_error(QMCEngine._REFUSED % ("%s cannot subclass QMCEngine" % cls.__name__))


# ---- the base classes that objects are instances of, and the tests of a value's class, by the schema's names (an object's
# "family" and "family_tests": scipy.sparse's sparray and spmatrix, isspmatrix and the isspmatrix_<format> tests). Which class
# of this language a value is of is no argument of a C function; whether a thing is a sparse matrix, sparse.issparse, is


def _family(name, module, members):
    """The class `name` of `module` that the classes `members` are registered with: for isinstance, it makes no object."""
    def refuse(self, *args, **kwds):
        raise _type_error("%s is a base class: make a %s" % (name, " or a ".join(members)))

    def closed(cls, **kwds):
        raise _type_error("%s cannot subclass %s: it is for isinstance" % (cls.__name__, name))

    made = abc.ABCMeta(name, (), {
        "__doc__": "The type every %s is an instance of. It is for isinstance and makes no object itself." % ", ".join(members),
        "__module__": module.__name__, "__init__": refuse, "__init_subclass__": classmethod(closed)})
    for member in members:
        made.register(getattr(module, member))
    return made


def _family_test(name, module, members):
    """The function `name` of `module`: whether a value is of one of the classes `members`."""
    classes = tuple(getattr(module, member) for member in members)

    def test(x):
        return isinstance(x, classes)

    test.__name__ = test.__qualname__ = name
    test.__module__ = module.__name__
    test.__doc__ = "Whether x is a %s; False for anything else." % " or a ".join(members)
    return test


# ---- the frozen distributions (lane w656, SCIPY_NUMPY_ALIGNMENT T9, decision D4: scipy.stats.norm(loc, scale))


class _Frozen:
    """The base of the generated frozen distributions (_generated_functions.py `<module>_frozen`): scipy.stats'
    rv_frozen form. It holds the arguments as given at construction, `args` (the positional ones) and `kwds` (the
    keywords), as SciPy's object does; each generated method calls its function form with them. A wrong argument name
    or count is refused at construction, as SciPy's rv_frozen.__init__ refuses it (its dist._parse_args): the
    generated class's `_bind`, a def of exactly the held arguments, is called once with them (Python's own binding
    check, no rule here). Values are not judged here: every refusal or NaN of a value is the function form's, at the
    call. `dist` is the distribution's module (mojolearn.stats.norm), set by the package's __init__."""
    __slots__ = ("args", "kwds")
    dist = None

    def __init__(self, *args, **kwds):
        type(self)._bind(*args, **kwds)  # audit w656a: SciPy refuses a wrong name or count at construction
        self.args = args
        self.kwds = kwds

    @staticmethod
    def _bind(*args, **kwds):
        """The generated class's own (its held arguments); this base form binds anything."""

    def __repr__(self):
        name = getattr(self.dist, "__name__", type(self).__name__)
        held = [repr(a) for a in self.args] + ["%s=%r" % kv for kv in self.kwds.items()]
        return "<frozen %s(%s)>" % (name, ", ".join(held))


class _FrozenModule(types.ModuleType):
    """A distribution's public module (mojolearn.stats.norm) that is also callable, as scipy.stats.norm is:
    `stats.norm.cdf(x, loc, scale)` is the function form and `stats.norm(loc, scale)` its frozen object
    (`_frozen`, the generated class, set with this class by the package's __init__)."""
    _frozen = None

    def __call__(self, *args, **kwds):
        return self._frozen(*args, **kwds)


def _takes_frozen(make, text, stands, laws, root):
    """lane w805 (the manifest's "takes_frozen"): `make` (stats.make_distribution), whose argument `text` is a distribution's
    name, also given, as SciPy's is, the distribution itself: its module (stats.gamma) answers the distribution of the
    parameters given by name, make_distribution(stats.gamma)(a=2); its frozen form (stats.gamma(2, loc=1)) that one with
    its shift and scale; an object that stands for the array `stands`, as what `make` answers does, is itself. `laws`: {a module: ((a held name, make's argument),
    ...)}, `root` the package's name. One more call of `make`, no arithmetic."""

    @functools.wraps(make)
    def made(*args, **kwds):
        dist = args[0] if args else kwds.get(text)
        alone = len(args) + len(kwds) == 1
        if alone and stands is not None and isinstance(dist, _FittedObject) and dist._stands_for == stands:
            return dist
        if not isinstance(dist, (_Frozen, _FrozenModule)):
            return make(*args, **kwds)
        module = dist.dist if isinstance(dist, _Frozen) else dist
        path = module.__name__[len(root) + 1:]
        names = laws.get(path)
        if names is None or not alone:
            raise _type_error("%s takes one of the distributions of one variable by itself, got %s" % (make.__name__, path))

        def law(*held, **given):
            bound = inspect.signature(module._frozen._bind).bind(*held, **given).arguments
            named = {argument: bound[n] for n, argument in names if n in bound}
            return make(**{text: path.rpartition(".")[2]}, **named)
        return law(*dist.args, **dist.kwds) if isinstance(dist, _Frozen) else law
    _LAW_OF_FROZEN.append(made)
    return made


#: lane w816: the function above, for a frozen distribution that is an item of a list of distributions
#: (stats.sobol_indices(dists=[stats.uniform(0, 1), ..])); filled once, by the package's __init__
_LAW_OF_FROZEN = []


# ---- the operators of the sparse matrix types (lane w1238: scipy.sparse's csr_array .. lil_array, the manifest's "objects"):
# which method an operator or an index is, and an index written as positions. Layout only: every number is the core's


def _axis_places(key, n):
    """(the positions an index names along an axis of n, or None for all of them; whether it is one number)."""
    if key is Ellipsis or (isinstance(key, slice) and key == slice(None)):
        return None, False
    if isinstance(key, slice):
        return list(range(*key.indices(n))), False
    if _is_int(key) and not _is_bool(key):
        return [int(key)], True
    places = key.tolist() if hasattr(key, "tolist") else list(key)
    if places and all(_is_bool(p) for p in places):
        if len(places) != n:
            raise IndexError("boolean index has %d places for an axis of %d" % (len(places), n))
        places = [k for k, p in enumerate(places) if p]
    return places, False


def _place_ids(places):
    """Positions as int64 numbers (an empty list has no dtype of its own)."""
    return places if places is None or _np is None else _np.asarray(places, dtype=_np.int64)


def _matrix_places(self, key):
    rows, cols = (tuple(key) + (slice(None),))[:2] if isinstance(key, tuple) else (key, slice(None))
    if isinstance(key, tuple) and len(key) > 2:
        raise IndexError("a sparse matrix has two axes, got %d indices" % len(key))
    m, n = (int(s) for s in self.shape)
    sliced = [k is Ellipsis or isinstance(k, slice) for k in (rows, cols)]
    return _axis_places(rows, m), _axis_places(cols, n), sliced


def _matrix_getitem(self, key):
    """A[i, j] one number, A[[..], [..]] the numbers at those pairs, everything else the rows and the columns as a matrix."""
    (rows, one_row), (cols, one_col), sliced = _matrix_places(self, key)
    rows, cols = _place_ids(rows), _place_ids(cols)
    if one_row and one_col:
        return self.values_at(rows, cols)[0]
    if not any(sliced) and not one_row and not one_col:
        return self.values_at(rows, cols)
    return self.select(rows, cols)


def _matrix_setitem(self, key, value):
    """A[rows, columns] = a number, or as many as there are places."""
    (rows, one_row), (cols, one_col), sliced = _matrix_places(self, key)
    if any(sliced) or (one_row != one_col):  # (every named row with every named column)
        m, n = (int(s) for s in self.shape)
        rows = list(range(m)) if rows is None else rows
        cols = list(range(n)) if cols is None else cols
        rows, cols = [r for r in rows for _ in cols], cols * len(rows)
        value = value.toarray() if hasattr(value, "toarray") else value
        value = value if id(type(value)) in _NUMBER_IDS else [v for line in (
            value.tolist() if hasattr(value, "tolist") else value) for v in (line if isinstance(line, (list, tuple)) else (line,))]
    if rows and cols:
        self.set(_place_ids(rows), _place_ids(cols), value)


def _matrix_note(self, key, value):
    """A[i, j] = a number of a dok or a lil matrix (audit w1238a): noted, and put in its place with the others noted when the
    matrix is next read (`_matrix_noted`), so that n places in a loop are one `set` and not n. Everything else sets at once."""
    if not (isinstance(key, tuple) and len(key) == 2 and _is_int(key[0]) and _is_int(key[1]) and id(type(value)) in _NUMBER_IDS):
        return _matrix_setitem(self, key, value)
    m, n = self.shape
    if not (-m <= key[0] < m and -n <= key[1] < n):
        raise IndexError("index (%d, %d) out of range" % (key[0], key[1]))
    held = self.__dict__
    if "_noted" not in held:
        # (the arrays are taken off the object: reading any of them comes to `_matrix_noted`)
        held["_noted"] = ({k: held.pop(k) for k in self._holds if k in held and k not in ("shape", "format", "device")}, [], [], [])
    _, rows, cols, values = held["_noted"]
    rows.append(int(key[0]))
    cols.append(int(key[1]))
    values.append(value)


def _matrix_noted(self, name):
    """An attribute the object has no more: one of the arrays `_matrix_note` took off, with what was noted put in its place."""
    held = self.__dict__
    if "_noted" not in held or name not in held["_noted"][0]:
        raise AttributeError("'%s' object has no attribute '%s'" % (type(self).__name__, name))
    arrays, rows, cols, values = held.pop("_noted")
    held.update(arrays)
    self.set(_place_ids(rows), _place_ids(cols), values)
    return held[name]


def _matrix_state(self):
    """What a copy or a pickle of a dok or a lil matrix takes: its arrays, what was noted in its place."""
    getattr(self, "data")
    return self.__dict__


def _matrix_shape(self):
    return self.__dict__["shape"]


def _matrix_shaped(self, shape):
    """The extents an answer holds as an array, as the reference's tuple (audit w1238a: `A.shape == (2, 3)`)."""
    self.__dict__["shape"] = None if shape is None else tuple(int(n) for n in shape)


def _matrix_operator(sparse, dense):
    """An operator: method `sparse` for a sparse matrix on the right, `dense` for a number or an array; None: Python's refusal."""

    def written(self, other):
        name = sparse if _sparse_layout(other) is not None else dense
        if name is None or other is None or isinstance(other, (str, bytes, dict)) or not hasattr(self, name):
            return NotImplemented
        if name in ("add", "subtract") and self.format == "dia" and other.format != "dia":
            return getattr(self.tocsr(), name)(other)  # (the reference's: a table of diagonals only for two of them)
        return getattr(self, name)(other)
    return written


def _matrix_comparison(comparison):
    """A == B and its like: the method `compare`, 1 where it holds."""

    def written(self, other):
        if other is None or isinstance(other, (str, bytes, dict)):
            return NotImplemented
        return self.compare(other, comparison)
    return written


def _matrix_bool(self):
    """Of a matrix of one cell whether it is not zero; of another none, as the reference (`if A == B:` asks nothing)."""
    if tuple(self.shape) == (1, 1):
        return self.count_nonzero() != 0
    raise ValueError("The truth value of an array with more than one element is ambiguous. Use a.any() or a.all().")


def _matrix_star(self, other):
    """A * B of the older classes: the matrix product with a matrix or an array, each number times a number."""
    if other is None or isinstance(other, (str, bytes, dict)):
        return NotImplemented
    if _sparse_layout(other) is not None:
        return self.matmul(other)
    return self.scale(other) if _one_number(other) else self.dot(other)


def _matrix_rstar(self, other):
    """x * A of the older classes, likewise."""
    if other is None or isinstance(other, (str, bytes, dict)):
        return NotImplemented
    return self.scale(other) if _one_number(other) else _matrix_rmatmul(self, other)


def _one_number(x):
    return id(type(x)) in _NUMBER_IDS or getattr(x, "ndim", None) == 0


def _matrix_whole_power(self, n):
    """A ** n of the older classes: sparse.linalg.matrix_power, whose csr answer is the same family's matrix."""
    from ._generated_functions import FUNCTIONS
    made = FUNCTIONS["sparse.linalg"]["matrix_power"](self, n)
    return _MATRIX_TYPES["csr", "matrix"]((made.data, made.indices, made.indptr), shape=self.shape)


def _matrix_asformat(made):
    """`asformat` over the generated one: another format is an object of its class, this one's family."""

    @functools.wraps(made)
    def written(self, format, copy=False):
        if format is None or (isinstance(format, str) and format == self.format):
            return self.copy() if copy else self
        if not isinstance(format, str) or (format, self._family) not in _MATRIX_TYPES:
            return made(self, format, copy)  # (the core's words for it)
        return getattr(self, "to" + format)(copy=copy)
    return written


def _matrix_extreme(made):
    """`max` and `min` over the generated one: a number, or over an axis a coo matrix of this one's family."""

    @functools.wraps(made)
    def written(self, axis=None, explicit=False):
        answer = made(self, axis, explicit)
        if not isinstance(answer, tuple):
            return answer
        if answer[0] is not None:
            return answer[0]
        names = ("shape", "nnz", "data", "row", "col")
        return self._like(_MATRIX_TYPES["coo", self._family], names, ("nnz",), names, answer[1:], {"format": "coo"},
                          ("indices", "indptr", "offsets"))
    return written


def _matrix_rmatmul(self, other):
    """x @ A: the transpose's product with x, a matrix' rows taken as its vectors."""
    if not hasattr(self, "rdot") or other is None or isinstance(other, (str, bytes, dict)):
        return NotImplemented
    made = other if hasattr(other, "T") else (_np.asarray(other) if _np is not None else other)
    return self.rdot(made.T).T if len(getattr(made, "shape", ())) == 2 else self.rdot(made)


def _matrix_alone(name):
    def written(self):
        return getattr(self, name)() if hasattr(self, name) else NotImplemented
    return written


def _matrix_power(self, n):
    return self.power(n) if hasattr(self, "power") else NotImplemented


_MATRIX_OPERATORS = {
    "__getitem__": _matrix_getitem, "__setitem__": _matrix_setitem, "__add__": _matrix_operator("add", None),
    "__sub__": _matrix_operator("subtract", None), "__mul__": _matrix_operator("multiply", "scale"),
    "__rmul__": _matrix_operator(None, "scale"), "__truediv__": _matrix_operator(None, "divide"),
    "__matmul__": _matrix_operator("matmul", "dot"), "__rmatmul__": _matrix_rmatmul, "__neg__": _matrix_alone("negative"),
    "__abs__": _matrix_alone("abs"), "__pow__": _matrix_power, "__bool__": _matrix_bool,
    "__eq__": _matrix_comparison("equal"), "__ne__": _matrix_comparison("not_equal"), "__lt__": _matrix_comparison("less"),
    "__gt__": _matrix_comparison("greater"), "__le__": _matrix_comparison("less_equal"),
    "__ge__": _matrix_comparison("greater_equal"), "__hash__": object.__hash__,
    "__array_ufunc__": None,  # (an array on the left leaves the operator to the matrix)
}
#: what SciPy's older classes read otherwise: A * B is the matrix product and A ** n the matrix power
_OLDER_OPERATORS = {"__mul__": _matrix_star, "__rmul__": _matrix_rstar, "__pow__": _matrix_whole_power}
#: the methods whose answer is an object of a class the call chooses
_MATRIX_ANSWERS = {"asformat": _matrix_asformat, "max": _matrix_extreme, "min": _matrix_extreme}
#: the classes by (format, "array" or "matrix"), as they are made
_MATRIX_TYPES = {}


# ---- the objects that hold a fit (lane w779: scipy.interpolate's classes, the manifest's "objects")


class _FittedObject:
    """The base of the generated objects (_generated_functions.py `interpolate_PPoly` ..): what a fit answered and the
    constructor's arguments its methods take, held as attributes of their names, as SciPy's objects hold them. Each
    generated method is one call of a function form with them; nothing is computed or judged here."""
    _parts = None
    #: lane w805 (the manifest's "stands_for"): the held array the object is where a function takes an array, and the values
    #: that go with it, {"held": name} for another array the object holds. (Lane w813's `_given` was this attribute under
    #: another name: one since lane w823's merge; `_object_given` reads it for an argument that is no array, optimize.minimize's hess=BFGS(...).)
    _stands_for = None
    _stands_with = ()

    def __init_subclass__(cls, **kwds):
        """lane w1238: a sparse matrix type (one with `values_at`) has Python's operators and A[..], each a call of its methods."""
        super().__init_subclass__(**kwds)
        if "values_at" in cls.__dict__:
            kind, family = cls.__name__.rsplit("_", 2)[-2:]
            _MATRIX_TYPES[kind, family] = cls
            cls._family = family
            for name, written in _MATRIX_OPERATORS.items():
                setattr(cls, name, written)
            if family == "matrix":
                for name, written in _OLDER_OPERATORS.items():
                    setattr(cls, name, written)
            for name, over in _MATRIX_ANSWERS.items():
                if name in cls.__dict__:
                    setattr(cls, name, over(cls.__dict__[name]))
            if kind in ("dok", "lil"):
                cls.__setitem__, cls.__getattr__, cls.__getstate__ = _matrix_note, _matrix_noted, _matrix_state
            cls.shape = property(_matrix_shape, _matrix_shaped)

    def _hold(self, keeps, numbers, names, answer, held):
        """`answer` is what the fit's def returned, its outputs called `names` in order: those in `keeps` become
        attributes (one in `numbers` the integer it is); so do the arguments `held`."""
        self._holds = keeps + tuple(k for k in held if k not in keeps)
        self._change(keeps, numbers, names, answer, held)

    def _change(self, keeps, numbers, names, answer, held, drops=()):
        """What a method makes of the object it changes (`extend`, `add_xi`) or of the one it answers: no longer what
        `drops` names, the arguments `held`, then the outputs in `keeps`."""
        parts = dict(zip(names, answer if len(names) > 1 else (answer,)))
        for k in drops:  # small-loop(the arguments not passed on)
            setattr(self, k, None)
        for k, v in held.items():  # small-loop(the arguments held)
            setattr(self, k, v)
        for k in keeps:  # small-loop(the outputs kept)
            setattr(self, k, int(parts[k]) if k in numbers else parts[k])
        self._parts = None

    @classmethod
    def _made(cls, keeps, numbers, names, answer, held):
        """The object of a function that answers one (make_interp_spline): it unpacks into the function's outputs too."""
        made = object.__new__(cls)
        made._hold(keeps, numbers, names, answer, held)
        made._parts = answer
        return made

    @classmethod
    def _around(cls, name, value):
        """The object that holds `value` under `name` and nothing else (audit w1000a): the rotation among the values
        Rotation.align_vectors answers, and what RotationSpline answers at order 0."""
        made = object.__new__(cls)
        made._holds = (name,)
        setattr(made, name, value)
        return made

    def _like(self, cls, *change):
        """Another object of class `cls` from a method's answer: what this one holds, then `_change`."""
        made = object.__new__(cls)
        made._holds = self._holds
        for k in self._holds:  # small-loop(what is held)
            setattr(made, k, getattr(self, k))
        made._change(*change)
        return made

    def _remember(self, held, answer):
        """A method's answer, kept for the next ones (lane w1232a, scipy.odr's ODR.run and restart): `output` is the answer,
        and each name of `held` the output of it that the methods go on from."""
        self.output = answer
        for name, field in held.items():  # small-loop(a name or two)
            setattr(self, name, getattr(answer, field))
        return answer

    def _beside(self, cls, name, answer, asked, given):
        """Another object of class `cls` from a method's answer, as `_like`, held under `name`; with `asked`, a tuple of it
        and the answer's further outputs, one for each of the arguments `given`, None for one not given
        (Rotation.reduce's return_indices: the call answers no output of a group that was not given)."""
        first, rest = (answer[0], iter(answer[1:])) if isinstance(answer, tuple) else (answer, iter(()))
        made = self._like(cls, (name,), (), (name,), first, {})
        return (made, *(None if a is None else next(rest, None) for a in given)) if asked else made

    @staticmethod
    def _of(source, names):
        """What a class's constructor from another object takes (`PPoly.from_spline(tck)`): the held `names` of an object
        that has them, else the items of a tuple."""
        if isinstance(source, _FittedObject):
            items = tuple(getattr(source, k, None) for k in names)
        else:
            items = tuple(source) if hasattr(source, "__iter__") else ()
        if len(items) < len(names) or any(i is None for i in items):
            raise _type_error("expected an object with %s, or a tuple of them; got %s" % (", ".join(names), type(source).__name__))
        return items

    def _operate(self, other, method, by_value, operand):
        """An operator of the reference's (lane w813): the method for another object of this class, given what `operand`
        names of it, or the one for a number or an array; else Python's own refusal."""
        if isinstance(other, _FittedObject):
            if method is None or not all(hasattr(other, k) for k in operand):
                return NotImplemented
            return getattr(self, method)(**{to: getattr(other, k) for k, to in operand.items()})
        if by_value is None or isinstance(other, (str, bytes, dict)) or other is None:
            return NotImplemented
        return getattr(self, by_value)(other)

    def _as(self, source, extrapolate):
        """This object with the `extrapolate` given, or else with the one of the object it was made from, and its axis."""
        if isinstance(source, _FittedObject):
            for k in ("extrapolate", "axis"):  # small-loop(two names)
                if k in self._holds and hasattr(source, k):
                    setattr(self, k, getattr(source, k))
        if extrapolate is not None:
            self.extrapolate = extrapolate
        return self

    def __iter__(self):
        if self._parts is None:
            raise _type_error("'%s' object is not iterable" % type(self).__name__)
        return iter(self._parts)

    def __len__(self):
        if self._parts is None:
            raise _type_error("object of type '%s' has no len()" % type(self).__name__)
        return len(self._parts)

    def __getitem__(self, k):
        if self._parts is None:
            raise _type_error("'%s' object is not subscriptable" % type(self).__name__)
        return self._parts[k]

    def __bool__(self):
        return True

    def __repr__(self):
        return "<%s object: %s>" % (type(self).__name__, ", ".join(self._holds))


def _ready_object(cls):
    """The one object of a class whose constructor needs no argument, for its module to hold under the class's name (lane
    w1232a, the schema's "ready": scipy.odr.unilinear is a Model, not a class). Its fit is called when the object is first
    read, once, so that an import calls nothing; what the fit answered is then put in place whole."""
    ready = object.__new__(cls)

    def read(self, name):
        if self is not ready or "_holds" in self.__dict__ or name.startswith("__"):
            raise AttributeError("%r object has no attribute %r" % (cls.__name__, name))
        made = object.__new__(cls)
        cls.__init__(made)
        self.__dict__.update(made.__dict__)
        return getattr(self, name)

    def state(self):  # (a copy or a pickle of an object that nothing has read yet)
        return dict(self.__dict__ if self._holds else ())
    cls.__getattr__, cls.__getstate__ = read, state
    return ready


# ---- the public functions (ABI 9; generated wrappers in _generated_functions.py)


class _Function:
    """One public function: its id, found ONCE at import (a call by id looks nothing up), its visible outputs' names
    and kinds, and its thread word."""

    __slots__ = ("path", "types", "id", "out_names", "out_kinds", "refused", "result_object", "result_type",
                 "json_outputs", "lists", "list_outputs", "sparse_outputs", "star",
                 # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G2): the result class, decoded texts, json_text
                 # params, state outputs
                 "result_class", "texts", "json_text", "states", "ints_exact",
                 # (Deleted, lane adopt-py (behind-c-a E4): "follows", {output: the input whose dtype it follows}; the
                 # core answers a followed dtype in mojolearn_function_call_form)
                 # (Deleted, lane w630a: "by_key", read_h5ad's one RESULT field per key; it answers a SingleCellData)
                 # lane thin6-core (item 1; was "containers"): the outputs the core answers nested, the RESULT's form
                 "nested_outputs", "python_result",
                 # lane wiring-core: the outputs' Python forms (`forms`) and the function's (`fn_forms`)
                 "forms", "fn_forms",
                 # lane adapters-thin: the outputs the core cuts another by and leaves out of the RESULT
                 "sizes_outputs",
                 # lane owed-py: the outputs the entry writes for some calls only (the manifest's "entry_omits"), and
                 # whether the call reads "@present" for them (decided once in `resolve`)
                 "omits", "omit_at")

    def __init__(self, path, types, result_object=False, json_outputs=(), lists=None,
                 list_outputs=None, sparse_outputs=(), star=None, result_class=None, texts=None, json_text=(),
                 states=None, ints_exact=(), nested_outputs=(), python_result=None,
                 forms=None, fn_forms=None, sizes_outputs=(), omits=()):
        """ABI 11 (lane W2-GEN): `lists` {array: "list" | "named"} (an ARRAY LIST: the caller
        gives a sequence of arrays, or a dict of them for "named"; the key is repeated once per item, or
        "<array>.<name>"); `list_outputs` {output: the prefix of its fields} (lane adapters-thin: "<output>.", the core's
        "<output>.<i>" fields of a list, per-item or split_by output); `sizes_outputs` the outputs the core cuts by and
        leaves out of the RESULT (never read, never returned); `sparse_outputs` the outputs answered as CSR parts
        (fields NAME.indptr / .indices / .data / .shape)."""
        self.sizes_outputs = frozenset(sizes_outputs)
        self.path = path
        self.types = types
        self.result_object = result_object
        # the outputs whose U8 bytes are a JSON document (the manifest's output "text": "json"): returned decoded
        self.json_outputs = frozenset(json_outputs)
        self.lists = dict(lists or {})
        self.list_outputs = dict(list_outputs or {})
        self.sparse_outputs = frozenset(sparse_outputs)
        # the *args ARRAY LIST whose ROWS the function answers (train_test_split, resample, shuffle; the template's
        # `star_rows`): a Python list among its items goes as its row positions, and its per-item outputs are returned
        # item by item, as scikit-learn returns them. None for every other function, one that takes *args to compute
        # with their values included (stats.f_oneway, linalg.block_diag)
        self.star = star
        # lane wire-gen: `result_class` (class name, fields or None, ((attribute, part class, ((python name, output),
        # ...)), ...)): the RESULT as that Python result class (the manifest's "result_class"); `texts` {output: "utf8" |
        # "bool" | "uint8"} decoded as such; `json_text` the params an adapter json-encodes from a dict / list / bool
        # (misc-b W4); `states` {output: class name}: a new state (family, handle) wrapped as an object of its class
        self.result_class = result_class
        self.texts = dict(texts or {})
        self.json_text = frozenset(json_text)
        self.ints_exact = frozenset(ints_exact)  # leftovers3 W-LO12: a list of ints only is INTEGERS
        self.states = dict(states or {})
        # lane thin6-core (item 1; was `containers`, wrapped by `_contain`): the outputs the core answers as a nested
        # value of their own (a tuple / list, rows, a split output's tuple parts, a mapping by name: manifest
        # "core_nested", core/function_call.mojo `_contain_outputs`), read by the one nested reader; never given a dst
        self.nested_outputs = frozenset(nested_outputs)
        self.python_result = python_result  # "dict" | "namespace" | None (the manifest's "python_result")
        # lane wiring-core (manifest only, layout): {output: {"split_ends", "state_family", "python_in",
        # "result_word", "optional", "given_param", "text"}}; and the function's
        # own {"python_zip": [outputs]} (a list of tuples of those outputs' items)
        self.forms = dict(forms or {})
        self.fn_forms = dict(fn_forms or {})
        self.omits = frozenset(omits)
        self.omit_at = ()
        self.result_type = None
        self.id = -1
        self.out_names = ()
        self.out_kinds = ()
        self.refused = "RuntimeError: mojolearn: the package is not loaded"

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
        for k in range(no.value):  # driver-loop: over the function's outputs, once at import
            kind, dtype, rank = c_int64(), c_int64(), c_int64()
            try:
                names.append(_text_answer(_function_output, "function_output", (fid.value, k),
                                          (byref(kind), byref(dtype), byref(rank))))
            except Exception as e:  # (the function is refused at its call, in the core's words)
                # (lane adopt-py: the refusal's parts as raised, never its text parsed again)
                self.refused = _Refusal(type(e).__name__, str(e), core_text(e), core_text(e), details=error_details(e))
                return self
            kinds.append(kind.value)
        self.id, self.out_names, self.out_kinds = fid.value, tuple(names), tuple(kinds)
        # (Deleted, lane adopt-py (behind-c-a E4): `plain`, this adapter's per-output "a plain array the core writes into
        # a dst" rule (no result object, JSON, list, sparse, state, by-key, sizes or nested form); the core answers each
        # output's call form, mojolearn_function_call_form)
        # lane owed-py: the positions of the outputs the entry may leave out (empty for almost every function)
        self.omit_at = tuple(k for k, n in enumerate(names) if n in self.omits)
        if self.result_object and names:
            # the Python function returns one result object: its outputs as attributes (made once here)
            self.result_type = collections.namedtuple(re.sub(r"\W", "_", self.path) + "_result", names, rename=True)
        self.refused = None
        return self


def _function_array(a, key):
    """One array of a function or of a method's array block as the core takes it: (_In, rank, shape). A number is
    rank 0; text labels one TEXT buffer; a sparse matrix its descriptor. Any other array, of any rank, is its strided
    descriptor: the core admits a dense one by pointer and converts any other once (a function's in
    core/function_call.mojo `_strided_views`; a method block's entry and a label set's sample in
    core/member_array_block.mojo `_admit_entry` / core/member_call_forms.mojo `member_call_label_sets`, lane core11 R3).
    (lane py-thin, core10 M3: the rank > 2 dense branches deleted; lane last-py, core11 R3: the `block` argument and
    its dense-pointer / memoryview / numpy-copy tail deleted.) A bfloat16 array (ml_dtypes' dtype, or this package's
    own Array of bfloat16 words) is described as BF16 like any other array (`_strided_in`); the core takes it where the
    array takes BF16 and lays any layout out once (core12, last-py N3: the two BF16 branches here deleted)."""
    if _is_int(a) or _is_real(a) or _is_bool(a):
        code = DTYPE_I64 if (_is_int(a) and not _is_bool(a)) else DTYPE_F64
        # (lane w703e: an int outside int64 is refused; c_int64 keeps its low 64 bits, so the call computed with another
        # number without a word. NumPy's own scalars are made Python's by int() / float(). One compare per number)
        value = int(a) if code == DTYPE_I64 else float(a)
        if code == DTYPE_I64 and not _INT64_MIN <= value <= _INT64_MAX:
            raise _coded(OverflowError, "%s holds a value outside int64" % key)
        cell = (c_int64 if code == DTYPE_I64 else c_double)(value)
        return _In(ctypes.addressof(cell), 1, 1, code, cell, True, 0), 0, ()
    if type(a) is not SparseOutput and (_is_seq(a) or _is_text_labels(a)):  # (a sparse answer is a tuple by its parts)
        # (w2-python: the sequence test by type, `_is_seq`, here and in `_function_call_body`; isinstance() read a
        # caller's `__class__` property twice per array, test_parallel_fit_kmeans_refuses_protocol_objects...[X])
        # ABI 10 (decision (c)): an array of str labels (a metric's y_true / y_pred) as TEXT, rank 1: the values'
        # UTF-8 bytes, each followed by a NUL, in one buffer (one join, one encode). adapters-a-owed: a list as a y is
        # read (`_y_in`: str labels by one join, any other list by its one numpy layout: text as numpy lays it out,
        # [1, "a"] -> '1', 'a', as scikit-learn reads it; numbers described as before)
        found = _y_in(a, key)  # (audit lane w669a: a NUL refusal names this array, `key`)
        if _is_text_in(found):
            # lane w675 (item 4): one list of str is rank 1; an (n, 1) column goes as its n values. A matrix of str goes
            # as its rows x cols DESCRIBED texts: the core takes it as the labels of several outputs (cross_val_predict's
            # y, train_test_split's stratify) and refuses it, in words, for every array of one axis of texts
            if found.ndim == 2 and found.cols != 1:
                return found, 2, (found.rows, found.cols)
            if found.ndim == 2:
                _descriptor(found).rank = 1  # (the descriptor this call made: its rank is the array's)
            return found, 1, (found.rows,)
        d = _descriptor(found)
        return found, d.rank, tuple(d.extents[:d.rank])
    layout = _sparse_layout(a)
    if layout is not None:
        found = _sparse_in(a, layout, key)  # ABI 10: a sparse matrix as its descriptor (rank 2)
        return found, 2, (found.rows, found.cols)
    # lane caps2-adapt (item 1): a pyarrow / Polars array or table as the table of its ARROW pieces (MOJOLEARN_X_TABLE;
    # the core admits it, core/function_call.mojo `_table_views`, core/member_array_block.mojo `_admit_table`)
    found = _arrow_in(a, key)
    if found is not None:
        return found, found.ndim, ((found.rows, found.cols) if found.ndim == 2 else (found.rows,))
    texts = None if type(a) is _NDARRAY else _frame_texts(a)
    if texts is not None:
        return _function_array(texts, key)  # a DataFrame of text columns: its one array of texts, once
    found = _array_in(a, key)
    if found.dtype & LAYOUT_DLPACK:
        # lane w691 (ABI 17): a DLPack tensor in the direct form: rank 0 and no shape (the tensor states them; the
        # sizing call and the call read them from it). One bit test per array
        return found, 0, ()
    d = _descriptor(found)
    return found, d.rank, tuple(d.extents[:d.rank])


def _out_buffer(obj, key):
    """The caller's array given for an output (a parameter with "dst_of": matmul's `out`): written in place, by
    pointer, in its own dtype and shape (the core checks both against the output, in Python's words). It must be
    dense C order and writable: nothing is copied back."""
    ai = getattr(obj, "__array_interface__", None)
    if ai is None:
        raise _type_error("%s must be an array (an object with __array_interface__: a numpy array, a mojolearn "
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
        raise _value_error("%s must be a writable, C-contiguous array of a dtype the core writes (float32, float64, "
                         "int32, int64, uint8, uint32, int8, complex64, complex128): the core writes it in place" % key)
    return data[0], len(shape), (c_int64 * max(len(shape), 1))(*shape), code


def _carried_call(f, carry, given, arrays, values, outs):
    """lane w844 (the manifest's "python_carry": lgmres' outer_v, gcrotmk's CU): a list of pairs (a vector, its image or
    None, in the order the manifest gives) SciPy changes in place, sent as rows of vectors and rows of the last ones'
    images and rebuilt from the answer. Layout only: one pass over a handful of vectors."""
    vector, image = carry["vector"], carry["image"]
    # (SciPy's gcrotmk sorts the pairs without an image to the front)
    pairs = sorted(given, key=lambda p: p[image] is not None) if carry.get("imaged_first") else list(given)
    first = len(pairs)
    while first and pairs[first - 1][image] is not None:
        first -= 1

    def rows(vectors):
        if not vectors:
            return None
        return _np.stack([_np.asarray(v) for v in vectors]) if _np is not None else tuple(tuple(v) for v in vectors)
    sent = tuple((k, rows([p[vector] for p in pairs]) if k == carry["param"] else v) for k, v in arrays)
    sent += ((carry["images"], rows([p[image] for p in pairs[first:]])),)
    x, info, vectors, images = _function_call(f, sent, tuple(values) + (("return_vectors", True, False),), outs)
    free = len(vectors) - len(images)
    made = [(v, None if i < free else images[i - free]) for i, v in enumerate(vectors)]
    if carry.get("imaged_first"):
        made = made[free:] + made[:free]  # (and leaves the solution, which has none, last)
    given[:] = made if vector == 0 else [(c, u) for u, c in made]
    return x, info


def _function_call(f, arrays, values, outs=()):
    """`_function_call_body`, its arrays answered in the library of its first array argument when that is a PyTorch /
    CuPy / JAX / TensorFlow / MAX array (`_same_type`, lane interchange: fft, linalg, signal, stats and every other
    function family alike); every other call as before. Lane w701a: a device tensor the call wrote in place (nn.init) is
    itself the answer, as PyTorch returns the tensor it filled (the host values the core also answers are not sent back
    to the device)."""
    carry = f.fn_forms.get("python_carry")
    if carry is not None:
        carried = next((v for k, v in arrays if k == carry["param"]), None)
        if type(carried) is list:
            return _carried_call(f, carry, carried, arrays, values, outs)
    key, first = next(((k, v) for k, v in arrays if v is not None), (None, None))
    root = _answer_library(first)
    left = _DEVICE_LEFT[0]
    try:
        out = _function_call_body(f, arrays, values, outs)
    except _TensorGiven as given:
        return _session_call(given.session, f.path, arrays, values, outs)  # lane w885: the function in the tensor's session
    writes = f.fn_forms.get("inplace")
    if out is None and writes is not None:
        # lane w701b: a call given `out` answers no RESULT (its values are in the caller's array), and the caller's own
        # array is then the answer, as SciPy and NumPy return it (was None, against the function's own docstring)
        return next((v for k, v in arrays if k in writes and v is not None), None)
    if left != _DEVICE_LEFT[0] and type(root) is not _DeviceAnswer:
        # lane w1452: a host array first and a device one after it: the outputs the core left on the device are the latter's
        root = _device_among([v for _, v in arrays]) or root
    if root is None:
        return out
    if key in (writes or ()) and _on_device(first):
        return first
    return _same_type(out, root)


def _function_call_body(f, arrays, values, outs=()):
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
    # lane owed-py ("python_unpack": lu_solve's lu_and_piv): a kept tuple (lu_factor's pair, `_kept_class`) given as that
    # param is its RESULT handle, by exact type; only such a function pays the one test
    unpack = f.fn_forms.get("python_unpack")
    # lane w1437 ("python_held": splu_solve's factor): a result object that owns its RESULT is that handle
    takes = f.fn_forms.get("python_held")
    if takes is not None:
        values = tuple((k, _held_handle(v) if k == takes["param"] else v, d) for k, v, d in values)
    for key, v, dflt in values:
        if unpack is not None and key == unpack["param"] and type(v) in _KEPT_TYPES:
            v = v._held.handle
        if v is not dflt:
            if key in f.ints_exact and isinstance(v, (list, tuple)) and v \
                    and all(_is_int(e) and not _is_bool(e) for e in v):
                # (leftovers3 W-LO12: ints only, INTEGERS; one float item and the list is NUMBERS, as `_pack` sends it)
                _array_value(named, key.encode("utf-8"), _VALUE["integers"], _int64_buffer(v, key))
                continue
            # (ABI 14, core-params W8: a json_text param's structured value is ONE TREE value; the core writes its JSON)
            _pack_value(named, key.encode("utf-8"), v, f.types.get(key, ""),
                        "json_text" if key in f.json_text else "argument")
    akeys, ins, ranks, shapes = [], [], [], []
    per_key = False
    stood = ()  # the arguments a given object brought with it (`_stands_with`)
    beside = ()  # those of them that are arrays it holds (lane w1311)
    from_result = f.fn_forms.get("from_result") or {}
    # lane w682b: the arrays the core writes (the manifest's "inplace", in fn_forms): None for every other function, one
    # compare per array then
    writes = f.fn_forms.get("inplace")
    for key, a in arrays:
        if a is None:
            continue
        fr = from_result.get(key)
        # (lane w844: a result that is a named tuple too, binned_statistic_dd's own, has the field by name)
        if fr is not None and not hasattr(a, "__array_interface__") and (not _is_seq(a) or hasattr(a, fr)):
            # (lane wiring-core, parity-main G08 W1: a dict or result object given for the array is read at its field:
            # woe_binning's result given as woe_transform's binning, as origin/main read `_binning`; read_image's
            # MedicalImage given as write_mask's like, at `geometry`; layout only). A value with no such field goes on as
            # given, so the core refuses it in the array's own words (was: Python's KeyError / AttributeError)
            got = a.get(fr) if isinstance(a, dict) else getattr(a, fr, None)
            if got is not None:
                a = got
        form = f.lists.get(key)
        if form == "per_key":
            # glue (lane thin5-core, D3; was `_per_key`): a dict of arrays goes as its named items "<array>.<key>"; the
            # core makes one call per key (var_names its selection) and answers {key: answer} in one RESULT
            if isinstance(a, dict):
                per_key = True
                items = tuple(("%s.%s" % (key, name), item) for name, item in a.items())
            else:
                items = ((key, a),)
        elif form is None:
            items = ((key, a),)
        elif form == "or_array":
            # lane w779: one array itself (a nested list too), or a TUPLE of arrays, the key once per item (SciPy's xi)
            items = tuple((key, item) for item in a) if type(a) is tuple else ((key, a),)
        elif form == "one_alone":
            # audit w1235a: SciPy's args: a sequence's items (an array's are its first axis'), or one value given alone
            several = _is_seq(a) or (hasattr(a, "__array_interface__") and getattr(a, "shape", ()) != ())
            items = tuple((key, item) for item in a) if several else ((key, a),)
        elif form == "named":
            # an ARRAY LIST of named items: {name: array}, each keyed "<list>.<name>" (ABI 11, audit-p3-f6a N6')
            if not isinstance(a, dict):
                # (lane wiring-core, parity-main G14 W4: a record or result object, read_smiles' graph given to mpnn,
                # is its public attributes by name, as origin/main's vars(obj); layout only)
                a = _arg_form(a, "record")
            # (audit fix-py-conf: anything else goes under the list's own key, as the C runner gives it, and the core
            # refuses it in its words: "mojolearn.neuralops.mpnn: params must be a dict of the network's arrays (its
            # state_dict names: ...)"; was this runtime's own refusal, "params is a dict of named arrays")
            items = tuple(("%s.%s" % (key, name), item) for name, item in a.items()) if isinstance(a, dict) \
                else ((key, a),)
        else:
            # an ARRAY LIST: a sequence of arrays, the key repeated once per item, in order (audit-p3-f3a L1)
            if hasattr(a, "__array_interface__") or not _is_seq(a):
                raise _type_error("%s is a list or tuple of arrays" % key)
            items = tuple((key, item) for item in a)
        listed = form is not None and form != "per_key"
        for item_key, item in items:
            if key == f.star and _is_seq(item) and not hasattr(item, "__array_interface__"):
                # lane w8-core: a Python list / tuple item of *arrays (resample, train_test_split) goes as its ROW
                # POSITIONS (int64 0 .. n-1), the form the core takes the caller's objects in elsewhere (an ESTIMATOR
                # field's handles the caller gave): the core draws and moves the positions as any int64 rows, and
                # `_given_form` answers the caller's own objects at them, as scikit-learn's _safe_indexing of a list
                # does (the same objects, any element type). No value of the list is read here
                item = _positions(len(_plain_seq(item)))
            if listed and isinstance(item, _Frozen) and _LAW_OF_FROZEN:
                item = _LAW_OF_FROZEN[-1](item)  # (lane w816)
            if isinstance(item, _FittedObject) and item._stands_for is not None:
                # lane w805: a distribution given where a function takes one (stats.truncate(X, 0)) is the array it holds,
                # and what the schema says goes with it (CensoredData as fit's data: censored=True)
                for name, v in item._stands_with:  # small-loop(at most two)
                    if name in stood:  # (lane w816: once, where both of a function's samples are such objects)
                        continue
                    stood += (name,)
                    if type(v) is dict:  # (a control path's knots, beside its coefficients)
                        beside += ((name, getattr(item, v["held"])),)
                    else:
                        _pack_value(named, name.encode("utf-8"), v, f.types.get(name, ""), None)
                item = getattr(item, item._stands_for)
            if item is None and listed:
                # lane last-py (core11 R7; was `_no_none_items`, a refusal before the call): an ARRAY LIST's None item
                # is an entry with NULL data; the core refuses it in the list's words (`function_list_none_items`)
                found, rank, shape = _NO_IN, 0, ()
            else:
                lent = _inplace_writable(item, f.path, key) if writes is not None and key in writes else None
                found, rank, shape = _function_array(item, item_key) if lent is None else lent
            akeys.append(item_key.encode("utf-8"))
            ins.append(found)
            ranks.append(rank)
            shapes.append((c_int64 * max(len(shape), 1))(*shape))
    for key, a in beside:  # (one the call gives itself stands)
        if key.encode("utf-8") not in akeys:
            found, rank, shape = _function_array(a, key)
            akeys.append(key.encode("utf-8"))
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
    # (Deleted, lane w691: THE SIZING CALL'S DTYPE WORDS, this runtime's copy of the block's words with a described
    # array's element dtype in place of its MOJOLEARN_LAYOUT_STRIDED word, a scan over the arrays per call. The sizing
    # call takes the arrays' addresses now, ABI 17: the core reads a descriptor's element dtype and a DLPack tensor's
    # shape itself.)
    c_shapes = (c_void_p * max(na, 1))(*[ctypes.addressof(s) for s in shapes])
    s_ranks = (c_int64 * max(no, 1))()
    s_dtypes = (c_int64 * max(no, 1))()
    s_shapes = (c_int64 * (max(no, 1) * RANK_MAX))()
    s_forms = (c_int64 * max(no, 1))()
    values_out = (c_double * max(no, 1))()
    result = c_int64(0)
    outputs = [None] * no
    # (decided item 5: the core takes the process-wide lock inside the call, core/function_route.mojo `function_run`;
    # the sizing call reads no data and takes none)
    # lane adopt-py (behind-c-a E4): ONE mojolearn_function_call_form sizes AND forms every output for the call's arrays
    # (an output whose dtype follows an input array answered in it, the arrays' dtype words given), and says per output
    # how the call takes it: DST (allocate these extents), RESULT (pass NULL, read by name), NONE (absent for these
    # values), SCALAR (its value slot). Was: mojolearn_function_outputs, a second mojolearn_function_output_dtypes for a
    # "follows" function, and this adapter's allocation rule (kind, plain, dtype, rank, extents)
    # lane w691 (ABI 17): given the block the call takes, its addresses (c_arrays) included
    rc = _function_call_form(f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, na, c_akeys,
                             ctypes.addressof(c_arrays), c_ranks, ctypes.addressof(c_shapes), c_dtypes, s_ranks,
                             s_shapes, s_dtypes, s_forms)
    if rc:
        _raise("function_call_form", rc)
    # an output that does not exist for these values is the core's NONE form (the sizing's rank >= 0 with dtype -1, a
    # sizes or families output another is cut by); every other output exists. One compare per output per call
    gone_at = [s_forms[k] == _FORM_NONE for k in range(no)]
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
        elif s_forms[k] == _FORM_DST and s_dtypes[k] in _ITEM:
            # lane adopt-py (behind-c-a E4): the core's DST form (an ARRAY of known extents answered as itself); its
            # dtype is the core's (a followed dtype too). A dtype this language has no array for (`_ITEM`) passes NULL
            # and is read from the RESULT. (Deleted: the kind / `plain` / dtype / rank / extents rule)
            code = s_dtypes[k]
            out, addr = _empty(code, ext if rank else (1,))
            dsts[k] = out
            d_addr[k] = addr
            d_ranks[k] = rank
            d_dtypes[k] = s_dtypes[k]
    rc = _c_function_call(f.id, n, keys, kinds, numbers, integers, texts, tuples, handles, na, c_akeys,
                          ctypes.addressof(c_arrays), c_ranks, ctypes.addressof(c_shapes), c_dtypes, no,
                          ctypes.addressof(d_addr), d_ranks, ctypes.addressof(d_shapes), d_dtypes, values_out, no,
                          byref(result))
    # (lane predict-cache: a function may fit or change the estimators it is given: the kept forms go stale; no C call)
    _state_may_change()
    if rc:
        text = _text_of_error("function_call", rc)  # read before any other call on this thread
        told = _refused_warnings()
        if result.value:
            _result_free(result.value)
        _warn(told, 4, f.path)  # (what it warned of before its refusal, as the warnings of a call that returned, below)
        raise _exception(text)
    notes = ()
    try:
        if result.value:
            # ABI 11: the function's warnings ride on its RESULT (mojolearn_result_notice); read before the free
            notes = _result_warnings(result.value)
        # (lane fields-form: the RESULT's ONE read, mojolearn_result_read: form, directory and form fields ("@present",
        # "@nesting"), made at the first output that needs it and shared by every reader below)
        read = None
        if per_key:
            # glue (lane thin5-core, D3): the core's one field per key ("<key>", or "<key>.<output>" for several
            # outputs), in the core's key order, read as {key: answer}
            read = _result_form(result.value) if result.value else None
            directory = read[3] if read is not None else {}
            fields = {name: _result_field(result.value, name, None, directory) for name in directory}
            if len(f.out_names) == 1 and not f.result_object:
                keyed = fields
            else:
                keyed = {}
                for name, v in fields.items():  # driver-loop: over the RESULT's fields (once per call)
                    head, _, out = name.rpartition(".")
                    keyed.setdefault(head, {})[out] = v
                if f.result_type is not None:
                    keyed = {k: f.result_type(*[part.get(n) for n in f.out_names]) for k, part in keyed.items()}
        scalar = 0
        # lane fix-py-conf: the outputs that do not exist for these values are None, never read. An ARRAY output's
        # condition ("when") is the sizing's dtype -1 (no dst, not read below); a SCALAR the entry's result word leaves
        # out (catboost_auto_learning_rate's learning_rate) is NaN in `values`, told from a real NaN by the RESULT's
        # "@present". (audit fix-py-conf, CARE: the "@present" probe is made only for a NaN scalar, at most once per
        # call; it was made on every call that answered a RESULT, where the sizing already says which arrays exist)
        present = None
        if f.omit_at and result.value and not per_key:
            # lane owed-py (the manifest's "entry_omits": lfilter / sosfilt zf, rank_genes_groups pts_rest, lu_factor's
            # a): the entry writes such an output for some calls only; the core marks it absent in "@present"
            # (core/function_call.mojo FunctionOutputSpec.entry_may_omit). One probe per call of such a function only
            read = _result_form(result.value)
            present = _present_of(read, no) or b"\x01" * no
            for k in f.omit_at:  # driver-loop: over the function's entry-omitted outputs (one to three)
                if not present[k]:
                    gone_at[k] = True  # absent: not read below, left out of the answer as a `when` output is
        # lane w1437 ("python_holds": splu's SuperLU): the RESULT's owner to be, its handle given once everything is read (a read that
        # raises leaves the RESULT to the `finally` below)
        holds = _HeldResult(0) if f.fn_forms.get("python_holds") and result.value else None
        for k in range(no if not per_key else 0):
            gone = False
            if f.out_kinds[k] == OUTPUT_KIND_SCALAR and s_dtypes[k] >= 0 and result.value \
                    and values_out[scalar] != values_out[scalar]:
                if present is None:
                    if read is None:
                        read = _result_form(result.value)
                    present = _present_of(read, no) or b"\x01" * no
                gone = not present[k]
            if f.out_kinds[k] == OUTPUT_KIND_SCALAR:
                if s_dtypes[k] >= 0 and not gone:
                    # (lane wiring-core, parity-main G02 W10: an I64 scalar is Python's int, as the old functions
                    # returned it; the value word holds it exactly below 2**53)
                    # (lane thin6-core, item 1: a flag the core answers MOJOLEARN_DTYPE_BOOL is Python's bool; was
                    # the manifest's "text": "bool" form read below)
                    outputs[k] = int(values_out[scalar]) if s_dtypes[k] == DTYPE_I64 else (
                        values_out[scalar] != 0.0 if s_dtypes[k] == _W["DTYPE_BOOL"] else values_out[scalar])
                    if result.value and f.forms and "handle_family" in (f.forms.get(f.out_names[k]) or ()):
                        # a HANDLE output is the exact int64 word of its RESULT field, as the C program reads it,
                        # never the double of `values`: a handle is its index plus its generation << 32, and one
                        # above 2**53 does not survive a float64. From the RESULT's one read, no other call; only for
                        # an output the manifest names a handle
                        if read is None:
                            read = _result_form(result.value)
                        if f.out_names[k] in read[3]:
                            word = _result_field(result.value, f.out_names[k], None, read[3])
                            outputs[k] = int(word.reshape(-1)[0] if hasattr(word, "reshape") else word)
                scalar += 1
            elif dsts[k] is not None:
                outputs[k] = dsts[k] if (s_ranks[k] or f.out_names[k] in given) else dsts[k][0]
            elif f.out_names[k] in f.sizes_outputs:
                continue  # lane adapters-thin: the core cut another output by it and left it out (dropped below)
            elif f.out_names[k] in f.nested_outputs and result.value:
                # lane thin6-core (item 1): the core's nested value of this output (a tuple / list of numbers,
                # its rows, a tuple of tuples, a dict by name): the one nested reader, by the output's name
                if read is None:
                    read = _result_form(result.value)
                outputs[k] = _nested_output(result.value, f.out_names[k], read)
            elif f.out_names[k] in f.list_outputs and result.value:
                # ABI 11: a "list" / "per_item" output: the core answers its items "<output>.<i>" with "<output>" a
                # LIST in "@nesting" (a named list's items "<output>.<name>", a mapping; ONE unnamed item of a
                # "one_item_itself" output the field "<output>" itself), read by the one nested reader. (lane last-py:
                # `_list_fields`' index sort and list-or-dict choice no longer read for a function; core/function_call.mojo
                # `_nest_outputs` decides both)
                if read is None:
                    read = _result_form(result.value)
                outputs[k] = _nested_output(result.value, f.out_names[k], read)
                if outputs[k] is None and not gone_at[k]:  # (one absent for these values has no fields, named or not)
                    # w2-python (the shared reader rule of the Go, Rust, Lean and C++ adapters): a list output whose
                    # items the core wrote as RESULT fields no output names (lowbit.pack's "w" / "b",
                    # deeponet_backward's "branch_weights_0") is those fields by their own names. Read only when the
                    # nested read found nothing: no cost for any other call
                    outputs[k] = _loose_fields(result.value, f, f.out_names[k], read)
            elif not gone_at[k] and f.out_names[k] in f.sparse_outputs and result.value:
                if read is None:
                    read = _result_form(result.value)
                outputs[k] = _sparse_fields(result.value, f.out_names[k], read, holds)
            elif not gone_at[k] and result.value:  # (lane owed-py: an entry-typed output, dtype -1 rank -1, too)
                if read is None:
                    read = _result_form(result.value)  # (lane fields-form: the one read, shared)
                if f.out_names[k] in f.json_outputs:
                    # (lane thin2-core, row 32: the core answers a "json" output as ONE TEXT value, NUL-ended:
                    # the JSON parse is Python's reading of it)
                    outputs[k] = _json.loads(_result_bytes(result.value, f.out_names[k], read).rstrip(b"\0")
                                             .decode("utf-8"))
                else:
                    # (lane owed-py, audit fix-py-conf: the catch-all that read a field the RESULT lacks as None is
                    # deleted. An output that does not exist for these values is the core's statement: its sizing
                    # dtype -1 (a "when"), or "@present" 0 for an entry-omitted one (above); any other missing field is
                    # a core omission and raises the core's KeyError). Audit adopt-py (item 1): the RESULT's directory
                    # read once per call (one core call), each output copied from it; a field it does not list is read
                    # by name and raises as before
                    outputs[k] = _result_field(result.value, f.out_names[k], None, read[3])
        extra = None
        if f.python_result is not None and result.value and not per_key:
            # The reader rule of the Go, Rust, Julia, Lean, Mojo, R, MATLAB and C++ adapters: every public RESULT field
            # no output names is one more entry of its own name (cross_validate's test_<name> / train_<name> of
            # several scorers, which the core writes in place of test_score / train_score). A dotted field is a part
            # of a nested output, read with it above. One pass over the RESULT's directory (read once per call), only
            # for a dict / namespace answer
            if read is None:
                read = _result_form(result.value)
            for name in read[3]:  # small-loop(the RESULT's fields, a handful)
                if name not in f.out_names and "." not in name and not name.startswith("@"):
                    if extra is None:
                        extra = {}
                    extra[name] = _result_field(result.value, name, None, read[3])
        kept = f.fn_forms.get("python_kept")
        if holds is not None:
            # (everything was read: the object and the arrays over the RESULT's bytes own it from here on)
            holds.handle, result.value = result.value, 0
            held_result = None
        elif kept and result.value:
            # lane owed-py ("python_kept": lu_factor's pair): the RESULT stays alive, owned by the answer from here on
            # (freed once when it dies: `_HeldResult`), so lu_solve given the pair solves on what it keeps (the
            # refinement's A, the device factor), as the old package's _LUPair did
            held_result = _HeldResult(result.value)
            result.value = 0
        else:
            held_result = None
    finally:
        if result.value:
            _result_free(result.value)
    del keep, ins, held
    # audit interchange: 4, the user's line: _function_call_body <- _function_call (the lane's same-type frame) <- the
    # public function <- the user (was 3 before that frame came; the one caller of this body is `_function_call`)
    _warn(notes, 4, f.path)
    if per_key:
        return keyed
    if f.states or f.texts:
        # lane wire-gen: a new state output (nn2b D3, lm1 G3: wire-core contract A5) as an object of its class; a "text"
        # output decoded (lack-b W4: bool / uint8; utf8)
        for k in range(no):
            name = f.out_names[k]
            if name in f.states and outputs[k] is not None:
                outputs[k] = _state_of(outputs[k], f.states[name])
            elif name in f.texts:
                outputs[k] = _decode_text(outputs[k], f.texts[name])
    if f.forms:
        # lane wiring-core: a handle the call answers (check_cv's cv, get_scorer's scorer): the caller's own object
        # when it is the handle given as "given_param", None for 0, else a NEW object of the state's own class (the
        # caller owns it: "freed by the caller"); a "text" "bool" scalar Python's bool, "json_tuple" a tuple
        given_objs = {key: v for key, v, _ in values}
        for k in range(no):
            form = f.forms.get(f.out_names[k])
            if not form or outputs[k] is None:
                continue
            if "handle_family" in form:
                h = int(outputs[k].reshape(-1)[0] if hasattr(outputs[k], "reshape") else outputs[k])
                mine = given_objs.get(form.get("given_param"))
                if h == 0:
                    outputs[k] = None
                elif isinstance(mine, _Estimator) and mine.__dict__.get("_handle") == h:
                    outputs[k] = mine
                else:
                    outputs[k] = _wrap_state(form["handle_family"], h, None, fitted=False)
            elif form.get("text") == "json_tuple":
                # (parity-main G03 W7: numeric_profiles' JSON array as Python's tuple)
                outputs[k] = tuple(outputs[k]) if isinstance(outputs[k], list) else outputs[k]
            # (Deleted, lane thin6-core item 1: the "text": "bool" scalar flag's bool(); the core answers it
            # MOJOLEARN_DTYPE_BOOL, read as Python's bool above)
    names = f.out_names
    # (Deleted, lane thin6-core item 1: the `containers` wrap by `_contain` and the "python_nested" tuple of tuples;
    # the core answers both nested, core/function_call.mojo `_contain_outputs`, read above by `_nested_output`)
    # lane adapters-thin: the sizes outputs the core cut by are no part of the answer (they were the layout); they and
    # the result words below leave the answer in ONE filter (lane py-thin: was two copies of it)
    drop = {k for k in range(no) if names[k] in f.sizes_outputs} if f.sizes_outputs else set()
    if f.forms:
        # lane wiring-core (manifest only, layout): an output of state handles with its families output -> the fitted
        # estimator objects (each owns its handle; 0 None); a fixed-length output as a named tuple of floats. The
        # families / word outputs then leave the result.
        by = {names[k]: k for k in range(no)}
        for name, form in f.forms.items():
            k = by.get(name)
            if k is None:
                continue
            if form.get("state_family") is not None and outputs[k] is not None:
                # lane thin2-core (rows 16-17): the core answers the handles as (family, handle) rows and leaves the
                # families output out (plan "sizes_outputs"); each a fitted object owning its handle, 0 None
                words = _ints_of(outputs[k])
                outputs[k] = [None if words[i + 1] == 0 else _wrap_state(words[i], words[i + 1], None, fitted=True)
                              for i in range(0, len(words) - 1, 2)]
                if form.get("python_one") and len(outputs[k]) == 1:
                    # the manifest's "python_one": one state is Python's object itself (host_model's model, the old
                    # package's loaded model), not a list of one
                    outputs[k] = outputs[k][0]
            word = form.get("result_word")
            if word is not None and word in by:
                # Python does not return the result word (has_rate: the language's form). (lane py-thin, core10 M12:
                # the sentinel test deleted: the core answers the output absent, "@present" 0, read as None above)
                drop.add(by[word])
            # (Deleted, lane thin6-core item 1: the "python_fields" dict; the core answers the mapping by name)
            if form.get("python_hidden"):
                drop.add(k)  # lane owed-py: Python's answer leaves it out (solve's singular: numpy returns x)
            nt = form.get("python_namedtuple")
            if nt and outputs[k] is not None:
                # (lane old-python-core) a fixed-length output as Python's named tuple of floats (scipy's
                # ConfidenceInterval(low, high) of stats.bootstrap, as the old resample.py:65); of samples of more axes the
                # fields are the views along the last one, as SciPy's arrays `low` and `high`; layout only
                pair = _bunch_class(nt["name"], tuple(nt["fields"]))
                if getattr(outputs[k], "ndim", 1) > 1:
                    outputs[k] = pair(*[outputs[k][..., i] for i in range(len(nt["fields"]))])
                else:
                    outputs[k] = pair(*_ints_of(outputs[k], float))
    masked = f.fn_forms.get("python_masked")
    if masked and _np is not None:
        # lane w1241 (the manifest's "python_masked"): values and mask as one numpy.ma.MaskedArray, scipy.stats.mstats' own
        by = {names[k]: k for k in range(no)}
        for name, mask in masked.items():  # small-loop(the function's masked outputs: one)
            value, marks = outputs[by[name]], outputs[by[mask]]
            if isinstance(value, (float, _np.generic)) or (isinstance(value, _np.ndarray) and value.ndim == 0):
                # (audit w1241a: one number: numpy's `masked` in its place, as SciPy's reductions answer)
                outputs[by[name]] = _np.ma.masked if marks is not None and float(marks) != 0 else value
                drop.add(by[mask])
            elif isinstance(value, _np.ndarray) and isinstance(marks, _np.ndarray):
                outputs[by[name]] = _as_masked(value, marks)
                drop.add(by[mask])
    if drop:
        keep = [k for k in range(no) if k not in drop]
        outputs = [outputs[k] for k in keep]
        s_dtypes = [s_dtypes[k] for k in keep]
        gone_at = [gone_at[k] for k in keep]
        names = tuple(names[k] for k in keep)
        no = len(keep)
    if held_result is not None:
        # lane owed-py ("python_kept" {"name", "tuple"}: lu_factor's pair, the old package's _LUPair): a tuple of these
        # outputs (lu, piv) that owns the RESULT, the other present outputs its attributes (singular, pair, a)
        spec = f.fn_forms["python_kept"]
        by = {names[k]: outputs[k] for k in range(no)
              if not (outputs[k] is None and gone_at[k])}
        obj = _kept_class(spec["name"], tuple(spec["tuple"]))(by.get(n) for n in spec["tuple"])
        for n, v in by.items():  # driver-loop: over the function's outputs (a handful)
            if n not in spec["tuple"]:
                obj.__dict__[n] = v.item() if getattr(v, "ndim", 1) == 0 else v
        obj.__dict__["_held"] = held_result
        return obj
    bunch = f.fn_forms.get("python_bunch")
    if bunch:
        # lane wiring-core (parity-main G08 W3, "python_bunch" {"name", "tuple"}): scipy's tuple-bunch result
        # (KstestResult): a tuple of the named fields, every output also an attribute, `_asdict()`; layout only
        values_by = {names[k]: (outputs[k].item() if getattr(outputs[k], "ndim", 1) == 0 else outputs[k])
                     for k in range(no)}
        # lane owed-py (numpy's SVDResult / QRResult, the old package's linalg.svd / qr): the bunch is the answer only
        # while all its fields exist for these values. When ONE of them is left, that one itself is the answer
        # (svd(compute_uv=False) returns S, qr(mode='r') R; was a tuple of (None, S, None)); when none is, the plain
        # tuple of the outputs that exist (qr(mode='raw')'s (h, tau)), below
        absent = {names[k] for k in range(no) if outputs[k] is None and gone_at[k]}
        left = [n for n in bunch["tuple"] if n not in absent] if absent else bunch["tuple"]
        if len(left) == 1 and len(bunch["tuple"]) > 1:
            return values_by[left[0]]
    if bunch and len(left) == len(bunch["tuple"]):
        methods = bunch.get("methods")
        listed = bunch.get("list", False)
        cls = _bunch_class(bunch["name"], tuple(bunch["tuple"]), methods, listed)
        if listed:
            obj = cls(values_by[bunch["tuple"][0]])
            object.__setattr__(obj, bunch["tuple"][0], values_by[bunch["tuple"][0]])
        else:
            obj = cls(*[values_by.get(n) for n in bunch["tuple"]])
        for n, v in values_by.items():
            if n not in bunch["tuple"] and n not in absent:  # (lane owed-py: an absent output is no attribute)
                object.__setattr__(obj, n, v)
        if methods:
            # (lane old-python-core r2 F4) the call's own arguments a method passes again (TtestResult's
            # `_alternative`, scipy's private name), kept only when given: a few compares per call, no copy
            carried = {k for spec in methods.values() for k in spec.get("carry", ())}
            # (lane w816: `_bunch_method`)
            more = [spec["with"] for spec in methods.values() if "with" in spec]
            kept_arrays = {k for form in more for k in form["of"]}
            kept_arrays.update(k for spec in methods.values() if spec.get("given") for k in spec["arrays"])
            if kept_arrays:
                carried.update(k for form in more for k in form["carry"])
                for key, a in arrays:
                    if key in kept_arrays:
                        object.__setattr__(obj, "_" + key, a)
            for key, v, dflt in values:
                if key in carried and v is not dflt:
                    object.__setattr__(obj, "_" + key, v)
        return obj
    zipped = f.fn_forms.get("python_zip")
    if zipped:
        # lane wiring-core (parity-main G19 W2 / G18 W3): Python's list of tuples of these outputs' items (one tuple per
        # item: supported_ops' (op, subset), default_folds' (train, test)); layout only
        by = {names[k]: k for k in range(no)}
        cols = [outputs[by[n]] if n in by else () for n in zipped]
        return list(zip(*[(c.tolist() if hasattr(c, "tolist") and getattr(c, "ndim", 0) else c) for c in cols]))
    gather = f.fn_forms.get("python_gather")
    if gather is not None:
        # several outputs as one dict or object of SciPy's tuple (fmin_l_bfgs_b's d, brentq's r); layout only
        answer = _gathered(gather, names, outputs)
        if answer is not None:
            return answer
    if f.python_result is not None:
        # lane parity-wiring (the manifest's "python_result"): Python's dict / SimpleNamespace of the RESULT's present
        # fields (cross_validate, vpc, npde, mcrisk, pharmadev), a rank-0 field its Python scalar
        fields = {}
        tuples = None
        for k in range(no):
            if outputs[k] is None and gone_at[k]:
                continue
            v = outputs[k].item() if getattr(outputs[k], "ndim", 1) == 0 else outputs[k]
            place = f.forms.get(names[k], {}).get("python_in")
            if place and f.python_result == "namespace":
                # lane w816: the output's place among nested objects (SciPy's BootstrapSobolResult:
                # first_order.confidence_interval.low)
                node = fields.setdefault(place[0], types.SimpleNamespace())
                for key in place[1:-1]:  # small-loop(the names between: one at most)
                    if not hasattr(node, key):
                        setattr(node, key, types.SimpleNamespace())
                    node = getattr(node, key)
                setattr(node, place[-1], v)
            elif place:
                # lane wiring-core: the output's place in a nested dict (cross_validate's {"indices": {"train": ...}})
                fields.setdefault(place[0], {})[place[1]] = v
                if isinstance(place[1], int):
                    # (lane old-python-core r2 F12) an int subkey is a tuple position (ranking_report's curves)
                    tuples = tuples or set()
                    tuples.add(place[0])
            else:
                fields[names[k]] = v
        for key in tuples or ():
            part = fields[key]
            fields[key] = tuple(part[i] for i in sorted(part))
        for name, v in (extra or {}).items():  # small-loop(the RESULT's fields no output names)
            fields[name] = v.item() if getattr(v, "ndim", 1) == 0 else v
        return types.SimpleNamespace(**fields) if f.python_result == "namespace" else fields
    if f.result_class is not None and (len(f.result_class) < 5 or any(
            names[k] == f.result_class[4] and outputs[k] is not None for k in range(no))):
        # (audit w743a: a fifth word names the output whose presence asks for the class: make_classification's Bunch)
        second = f.fn_forms.get("python_second")
        if second is not None:
            # lane w844 (the manifest's "python_second": to_tree's rd=True, SciPy's (root, nodes)): the rows of the output
            # it names as records of the same class, the second item of a pair; without them the record alone. Layout only
            by_name = dict(zip(names, outputs))
            rows = by_name.pop(second["output"], None)
            record = _make_record(f.result_class, by_name)
            if rows is None:
                return record
            cls, whole = _record_class(f.result_class[0]), second["whole"]
            return record, [cls((n, int(v) if n in whole else v) for n, v in zip(second["fields"], row))
                            for row in rows.tolist()]
        # (a field of no axes is a Python number, as the bunch's and the tuple's above)
        record = _make_record(f.result_class, {names[k]: outputs[k].item() if getattr(outputs[k], "ndim", 1) == 0 else outputs[k]
                                               for k in range(no)})
        grows = f.fn_forms.get("python_grows")
        if grows is not None:
            _growing(record, f, grows, arrays, values)
        if holds is not None:
            object.__setattr__(record, "_held", holds)  # (no field of it)
        return record
    if f.result_type is not None:
        if len(names) != len(f.out_names):
            return collections.namedtuple(f.result_type.__name__, names, rename=True)(*outputs)
        return f.result_type(*outputs)
    if f.star is not None:
        # *arrays (scikit-learn's train_test_split / resample form): the per-item outputs item by item (train_0,
        # test_0, train_1, test_1, ...)
        # (lane w703e: by `names`, the names left after the drop above; f.out_names' positions are the whole list's)
        per = [outputs[k] for k in range(no) if names[k] in f.list_outputs and outputs[k] is not None]
        # (lane wiring-core, parity-main G14 W6: an item given as a Python list / tuple comes back a list, as
        # origin/main's resample returned it: `out.tolist()`; layout only)
        given_items = next((a for key, a in arrays if key == f.star), None) or ()
        # (w2-python: by type, `_is_seq`: isinstance() read a caller's `__class__` hook)
        as_list = [_is_seq(x) and not hasattr(x, "__array_interface__") for x in given_items]
        if not per:
            return None  # no array given: the core answers no output (resample())
        if len(per) == 1 and not isinstance(per[0], list):
            # the core answered ONE item as itself (the manifest's "one_item_itself": resample(X) is X's rows; lane
            # last-py, core11 item 3: was this adapter's "one output of one array" rule)
            return _given_form(per[0], given_items[0] if given_items else None, as_list[:1] == [True])
        return [_given_form(o[i], given_items[i] if i < len(given_items) else None,
                            i < len(as_list) and as_list[i])
                for i in range(min(len(o) for o in per)) for o in per]
    if no == 1:
        return outputs[0]
    # (lane wiring-core: an output marked "optional" keeps its place as None when absent: the *_backward tuples' bias
    # gradient with bias=False, as Python returned it)
    present = tuple(o for k, o in enumerate(outputs)
                    if not (o is None and gone_at[k] and not f.forms.get(names[k], {}).get("optional")))
    if not present and no > 1:
        # every output of a function of several is absent for these values: Python's None, as the old package
        # answered (was the empty tuple, which a caller unpacking the outputs reads as a wrong count)
        return None
    return present[0] if len(present) == 1 else present


def _gathered(gather, names, outputs):
    """The tuple of a call's answers with those `gather["outputs"]` names as one dict (or object) at the first one's
    place, beside a second reading of those `gather["also"]` names; None when the first is absent (full_output=False),
    unless the form is "always" there (find_peaks' properties, an empty dict for a call without a condition).
    An absent output inside is left out of the item; one outside keeps its place as None (leastsq's cov_x)."""
    inside = gather["outputs"]
    by = dict(zip(names, outputs))
    if by.get(inside[0]) is None and "always" not in gather:
        return None
    held = {}
    for n in [*gather.get("also", ()), *inside]:  # small-loop(the function's outputs, a handful, once per call)
        v = by.get(n)
        if v is not None:
            held[n] = v.item() if getattr(v, "ndim", 1) == 0 else v
    item = types.SimpleNamespace(**held) if gather["form"] == "namespace" else held
    return tuple([item if n == inside[0] else by[n] for n in names if n == inside[0] or n not in inside])


def _positions(n):
    """Lane w8-core: the row positions 0 .. n-1 of a Python list item as int64 (numpy's arange, else array.array): the
    core moves them as rows and `_given_form` answers the caller's objects at the positions it drew. Layout only."""
    if _np is not None:
        return _np.arange(n, dtype=_np.int64)
    return _array_mod.array("q", range(n))


def _given_form(out, given, as_list):
    """A *arrays item's answer in the container the caller gave it (layout only, once per item per call): a Python
    list / tuple, sent as its row positions (`_positions`), the list of the caller's OWN objects at the positions the
    core drew (scikit-learn's _safe_indexing of a list: the same objects); a numpy str / bytes array its own str dtype,
    where the core's TEXT field reads as numpy's object array (w2-python,
    test_resample_keeps_the_rows_and_dtype_of_every_layout [text]: the same values, the caller's dtype '<U4' kept). Any
    other answer as the core gave it."""
    if as_list:
        items = _plain_seq(given)  # (a list / tuple subclass read through the base type's own slots)
        return [items[k] for k in _ints_of(out)] if out is not None else []  # driver-loop: over the drawn rows
    if (_np is not None and type(given) is _np.ndarray and given.dtype.kind in "US" and type(out) is _np.ndarray
            and out.dtype.kind == "O"):
        return out.astype(given.dtype)
    return out


def _ints_of(v, cast=int):
    """A read's elements as a flat Python list of `cast` (an array, a list, or one scalar). Layout only."""
    if hasattr(v, "reshape"):
        return [cast(x) for x in v.reshape(-1).tolist()]
    if isinstance(v, (list, tuple)):
        return [cast(x) for x in v]
    return [cast(v)]


def _result_bytes(result, name, read=None):
    """A U8 (or one TEXT) field of a RESULT as its bytes, copied once as stored. `read`: the RESULT's `_result_form`
    answer when the caller holds it: the bytes copied from the address it lists, no core call (lane fields-form);
    else read by name (dst_dtype -1)."""
    entry = read[3].get(name) if read is not None else None
    if entry is not None:
        return ctypes.string_at(entry[4], entry[3]) if (entry[4] and entry[3]) else b""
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


_PRESENT_KEY = b"@present"


def _present_of(read, n):
    """The RESULT's "@present" form field (one byte per visible output, 1 exists / 0 absent; capi
    `_function_present`) as a bytes object, or None when the RESULT has none (every output exists). Lane fields-form:
    read from the RESULT's one `_result_form` answer (`read`; its form fields list "@present"), copied from the
    address it gives: no core call of its own (was a sizing probe and a copy, 1 to 2 calls)."""
    entry = read[4].get(_PRESENT_KEY.decode("ascii"))
    if entry is None:
        return None
    # (lane r8-go-py, round 8: the field is rank 1 of n bytes, one per output; its stored bytes are that count)
    count = entry[3] if entry[4] else 0
    covered = ctypes.string_at(entry[4], count) if count else b""
    return covered + b"\x01" * max(n - count, 0)  # (the outputs @present does not cover exist)


#: capi/mojolearn_core.h MOJOLEARN_RESULT_FIELD_WORDS (audit adopt-py): the words of one field in a RESULT's directory
_FIELD_WORDS = _W.get("RESULT_FIELD_WORDS", 15)
#: capi/mojolearn_core.h MOJOLEARN_RESULT_READ_WORDS (lane fields-form): the form words of mojolearn_result_read
_READ_WORDS = _W.get("RESULT_READ_WORDS", 8)
#: lane fields-form: the capacity of the first read (fields, name bytes): a RESULT that fits is read in ONE call, a
#: larger one in two (the core answers the sizes, no refusal)
_READ_FIELDS = 16
_READ_NAMES = 1024
_result_read_c = _C["mojolearn_result_read"]  # lane fields-form: a whole RESULT (form + directory) in one call


def _result_directory(result, read=None):
    """{name: (dtype, rank, extents, stored bytes, their address)} of a RESULT's public fields in its order: the
    directory of `_result_form`'s ONE mojolearn_result_read call (lane fields-form; was mojolearn_result_form then
    mojolearn_result_fields). `read`: that answer when the caller holds it; else read here. Layout only."""
    return (read if read is not None else _result_form(result))[3]


#: `_field_of`'s answer for a field the directory alone does not give (a dtype read converted): read it by name
_BY_NAME = object()


def _field_of(entry, given=None):
    """A field from its directory entry (`_result_directory`), copied ONCE from the RESULT's stored bytes into its
    language array (ctypes.memmove: no core call), shaped as `_result_field` shapes it. `_BY_NAME` for a field whose
    stored dtype this language reads converted (float64) or whose bytes the directory does not match: the caller reads
    it by name (`_result_field`), as before. Layout only."""
    dtype, rank, ext, nbytes, addr, unit = entry
    if dtype == DTYPE_NONE:
        return None
    if unit == FIELD_BYTES and dtype == DTYPE_U8:
        # lane w14-core item 3: ONE BYTE STRING (capi MOJOLEARN_FIELD_BYTES): Python's bytes from its pointer and length
        return ctypes.string_at(addr, nbytes) if (addr and nbytes) else b""
    if dtype in _TICK_CODES:
        # lane w8-core: int64 ticks of the field's unit word, laid out as numpy's datetime64 / timedelta64 of that unit
        shape = ext if rank else (1,)
        out, dst = _empty(DTYPE_I64, shape)
        n = 8 * math.prod(shape)
        if n:
            if not addr or nbytes != n:
                return _BY_NAME
            ctypes.memmove(dst, addr, n)
        return _ticks_shaped(out, dtype, unit, rank)
    if dtype == DTYPE_ESTIMATOR:
        n = max(math.prod(ext) if rank else 1, 1)
        cells = (c_int64 * n)()
        if addr and nbytes >= 8 * n:
            ctypes.memmove(cells, addr, 8 * n)
        elif n:
            return _BY_NAME
        made = [(given or {}).get(h, h) for h in cells]  # driver-loop: over the field's handles (one, or a few)
        return made[0] if n == 1 else made
    if dtype == DTYPE_TEXT:
        raw = ctypes.string_at(addr, nbytes) if (addr and nbytes) else b""
        if rank == 0:
            return raw[:-1].decode("utf-8")  # (one value: its bytes before the NUL that ends it, a NUL inside kept)
        values = _texts_of(raw) if raw else []
        if _np is None:
            return values
        # lane w14-core item 1: the field's TEXT form word (its unit word): labels of a fit on a fixed-width text y are a
        # '<U' array (scikit-learn's predict in the dtype of classes_); every other TEXT field objects, as before
        text = _np.asarray(values, dtype=str if unit == TEXT_FIXED else object)
        # a rank-2 TEXT field (a recurrent classifier's one label a step): its rows x cols values in C order, shaped
        return text.reshape(tuple(ext[:2])) if rank == 2 and len(values) == ext[0] * ext[1] else text
    if dtype not in _DST_CODES and dtype != DTYPE_DATETIME_NS:
        return _BY_NAME  # (a dtype read as float64: the core converts it, mojolearn_result_get)
    shape = ext if rank else (1,)
    out, dst = _empty(dtype, shape)
    n = _ITEM[dtype] * math.prod(shape)
    if n:
        if not addr or nbytes != n:
            return _BY_NAME
        ctypes.memmove(dst, addr, n)
    return _field_shaped(out, dtype, dtype, rank)


#: lane w8-core: the dtypes of int64 TICKS of a unit (MOJOLEARN_DTYPE_DATETIME 20, _TIMEDELTA 23) and numpy's unit texts
#: by NPY_DATETIMEUNIT number (`_DATETIME_UNITS` reversed)
_TICK_CODES = {_W["DTYPE_DATETIME"]: "datetime64", _W.get("DTYPE_TIMEDELTA", 23): "timedelta64"}
_UNIT_TEXTS = {v: k for k, v in _DATETIME_UNITS.items()}


def _ticks_shaped(out, code, unit, r):
    """A tick field's int64 copy as numpy's datetime64 / timedelta64 of its unit word (low 8 bits numpy's unit number,
    the multiplier above): a view, no conversion; rank 0 one numpy scalar. Without numpy (or an unknown unit word) the
    int64 ticks as copied. Layout only."""
    text = _UNIT_TEXTS.get(unit & 255) if unit >= 0 else None
    if _np is not None and text is not None:
        count = unit >> 8
        out = out.view("%s[%s%s]" % (_TICK_CODES[code], str(count) if count > 1 else "", text))
    return out[0] if r == 0 else out


def _field_shaped(out, code, stored, r):
    """A field's copied array in its Python form (`_result_field`, `_field_of`): a DATETIME_NS one as datetime64[ns];
    rank 0 a Python number (a complex, a bool for a BOOL field, an int for the integer dtypes). Layout only."""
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
        if stored == _W["DTYPE_BOOL"]:
            return bool(v)
        return int(v) if code in (DTYPE_I32, DTYPE_I64, DTYPE_U8, DTYPE_U32, DTYPE_I8, DTYPE_BF16, _W["DTYPE_I16"],
                                  _W["DTYPE_U16"], _W["DTYPE_U64"]) else float(v)
    return out


def _result_field(result, name, given=None, directory=None):
    """A field kept in a RESULT, copied once into its language array (row-major, the extents result_shape gives);
    a rank-0 field as a Python number; a TEXT field (ABI 10: get_feature_names_out's names) as an array of str
    (scikit-learn's object array; a list without numpy). An ESTIMATOR field (MOJOLEARN_DTYPE_ESTIMATOR: a handle the
    caller GAVE, never a new state: get_params, a grid candidate, a present answer's param) is the caller's own object
    for it (`given`, {handle: object}), else the handle (lane adopt-py, core-forms B1 / B3 / B4). `directory`: the
    RESULT's `_result_directory` when the caller read it: a field listed there is copied from it with no core call
    (audit adopt-py); any other (an '@' field, a converted dtype) is read by name."""
    if directory is not None:
        entry = directory.get(name)
        if entry is not None and entry[0] >= 0 and entry[0] & LAYOUT_DEVICE:
            # lane w683: a field on the device (a run on device arrays): its DLPack export, never a host copy (one bit
            # test per field)
            return _device_output(result, name)
        if entry is not None:
            got = _field_of(entry, given)
            if got is not _BY_NAME:
                return got
    key = name.encode("utf-8")
    rows, cols, dtype = c_int64(), c_int64(), c_int64()
    rc = _result_get(result, key, None, 0, -1, byref(rows), byref(cols), byref(dtype))
    if rc:
        _raise("result_get", rc)
    if dtype.value == DTYPE_ESTIMATOR:
        n = max(rows.value * max(cols.value, 1), 1)
        cells = (c_int64 * n)()
        rc = _result_get(result, key, ctypes.addressof(cells), 8 * n, -1, byref(rows), byref(cols), byref(dtype))
        if rc:
            _raise("result_get", rc)
        made = [(given or {}).get(h, h) for h in cells]  # driver-loop: over the field's handles (one, or a few)
        return made[0] if n == 1 else made
    if dtype.value == DTYPE_TEXT:
        n = cols.value  # its byte count, every NUL included
        buf = ctypes.create_string_buffer(max(n, 1))
        if n:
            rc = _result_get(result, key, ctypes.addressof(buf), n, -1, byref(rows), byref(cols), byref(dtype))
            if rc:
                _raise("result_get", rc)
        values = _texts_of(buf.raw[:n])
        # adapters3 (wire6 W6-3): a TEXT field of rank 0 (mojolearn_result_shape) is ONE str (Sequential.layers' layer
        # name), the core's declared form; any other rank the array of str
        rank = c_int64(-1)
        shape = (c_int64 * RANK_MAX)()
        if _result_shape(result, key, byref(rank), shape) == 0 and rank.value == 0:
            return values[0] if values else ""
        return _np.asarray(values, dtype=object) if _np is not None else values
    if dtype.value == DTYPE_NONE:
        return None  # ABI 11: a field whose value is Python's None
    if dtype.value in _TICK_CODES and directory is None:
        # lane w8-core: a tick field's unit word is a directory word: read the RESULT's directory once (one call)
        entry = _result_directory(result).get(name)
        got = _field_of(entry, given) if entry is not None else _BY_NAME
        if got is not _BY_NAME:
            return got
    rank = c_int64(0)
    shape = (c_int64 * RANK_MAX)()
    rc = _result_shape(result, key, byref(rank), shape)
    if rc:
        _raise("result_shape", rc)
    # ABI 11: every dtype in its own form (a C64 field into numpy complex64, U8 / U32 / I8 as such, BF16 as its raw
    # 16-bit words, DATETIME_NS as datetime64[ns]); another stored dtype into float64
    code = dtype.value if dtype.value in _DST_CODES or dtype.value == DTYPE_DATETIME_NS else DTYPE_F64
    stored = dtype.value  # (lane adapters-thin: a rank-0 BOOL item of a container is Python's bool)
    r = rank.value
    ext = tuple(shape[j] for j in range(r)) if r else (1,)
    out, addr = _empty(code, ext)
    n = _ITEM[code] * math.prod(ext)
    if n:
        # a dtype kept as stored is copied with dst_dtype -1 (no conversion asked); float64 for the others
        ask = -1 if code == dtype.value else code
        rc = _result_get(result, key, addr, n, ask, byref(rows), byref(cols), byref(dtype))
        if rc:
            _raise("result_get", rc)
    return _field_shaped(out, code, stored, r)


#: the dtypes an output is written / read in as they are (the four core reals and ABI 11's U8, BF16 (raw words),
#: U32, I8, C64, C128)
_DST_CODES = frozenset((DTYPE_F32, DTYPE_F64, DTYPE_I32, DTYPE_I64, DTYPE_U8, DTYPE_BF16, DTYPE_U32, DTYPE_I8,
                        DTYPE_C64, DTYPE_C128,
                        # adapters4 (genfix5 G5-2): a float16 model's RESULT fields in their own dtype
                        DTYPE_F16,
                        # lane thin6-core (item 7): a BOOL field (a "bool" output, a flag) as numpy's bool, as stored;
                        # was read as float64 (only a rank-0 one became Python's bool)
                        _W["DTYPE_BOOL"],
                        # lane w8-core: int16 / uint16 / uint64 fields as stored (resample of an int16 array answers
                        # int16, a labels dtype its own); they were read as float64
                        _W["DTYPE_I16"], _W["DTYPE_U16"], _W["DTYPE_U64"]))
# (lane adapters-thin: `_RESERVED_FIELDS` deleted: mojolearn_result_count / _name list the public fields only)
#: capi/mojolearn_core.h MOJOLEARN_CALL_FORM_LIST / MOJOLEARN_RESULT_FORM_CSR (lane adapters-thin)
CALL_FORM_LIST = 2
# (Deleted, lane adopt-py (behind-c-a E2): CALL_FORM_KEYWORDS, tested here with the call's keywords; the core answers a
# keyworded KEYWORDS form as a RESULT, mojolearn_member_call_form)
RESULT_FORM_CSR = 5
RESULT_FORM_SHARED_TABLE = 6
PRESENT_RESULT = 9


def _result_form(result):
    """(form, public field count, nested, {public name: entry}, {form field name: entry}) of a RESULT: ONE
    mojolearn_result_read call (lane fields-form; was mojolearn_result_form, then mojolearn_result_fields, then each
    "@" form field by name), a second only for a RESULT of more than `_READ_FIELDS` fields or `_READ_NAMES` name
    bytes (the first answers the sizes). An entry is (dtype, rank, extents, stored bytes, their address), read by
    `_field_of` / `_result_field`. Layout only."""
    form, words, names = _read_buffers()
    rc = _result_read_c(result, form, words, _READ_FIELDS, ctypes.addressof(names), _READ_NAMES)
    if rc:
        _raise("result_read", rc)
    return _result_parse(result, form, words, names)


def _read_buffers():
    """The first read's buffers (form words, `_READ_FIELDS` fields' words, `_READ_NAMES` name bytes): for
    `_result_form`, or the answer-and-read entries (mojolearn_estimator_present_read / _get_params_read) that fill them
    with the call that answers (lane fields-form)."""
    return ((c_int64 * _READ_WORDS)(), (c_int64 * (_FIELD_WORDS * _READ_FIELDS))(),
            ctypes.create_string_buffer(_READ_NAMES))


def _result_parse(result, form, words, names):
    """`_result_form`'s answer from a first read already made into `form`, `words`, `names`: the second read only when
    the capacity was short. Layout only."""
    if not form[6]:
        # (the capacity was short: the sizes the core answered, then the whole read)
        cap, cap_names = form[1] + form[4], max(form[5], 1)
        words = (c_int64 * (_FIELD_WORDS * cap))()
        names = ctypes.create_string_buffer(cap_names)
        rc = _result_read_c(result, form, words, cap, ctypes.addressof(names), cap_names)
        if rc:
            _raise("result_read", rc)
        if not form[6]:
            raise RuntimeError("result_read returned an incomplete directory at its requested capacity")
    count, formed = form[1], form[4]
    raw = names[:form[5]]
    public, held = {}, {}
    start = 0
    for i in range(count + formed):  # driver-loop: over the RESULT's fields (once per RESULT)
        b = _FIELD_WORDS * i
        end = words[b]
        rank = words[b + 2]
        # (lane w8-core: word 14, the time unit word of a DATETIME / TIMEDELTA field, -1 for any other)
        (public if i < count else held)[raw[start:end - 1].decode("utf-8")] = (
            words[b + 1], rank, tuple(words[b + 3:b + 3 + rank]), words[b + 11], words[b + 12],
            words[b + 14] if _FIELD_WORDS > 14 else -1)
        start = end
    return form[0], count, bool(form[2]), public, held


def _sparse_like(X, out, csr=True):
    """A sparse answer `out` (a SparseOutput; anything else as it is) in the sparse class of the X it answers (duck
    typed: no SciPy import). `csr`: its parts are a CSR matrix's, which only a CSR X's class reads as they are; any other
    X keeps the SparseOutput."""
    if type(out) is not SparseOutput or _sparse_layout(X) is None or (csr and X.format != "csr"):
        return out
    try:
        return type(X)((out.data, out.indices, out.indptr), shape=out.shape)
    except Exception:  # noqa: BLE001 - X's class takes no (data, indices, indptr) form: the parts themselves
        return out


def _csr_answer(record):
    """A CSR RESULT's record (`_result_value`) as the SparseOutput every sparse answer of a method is."""
    return SparseOutput(record.data, record.indices, record.indptr, record.shape)


def _result_value(result, read=None, given=None):
    """THE ONE NESTED RESULT READER (lane adapters-thin, rows 3, 10-15, 20): a RESULT as the core says it is. VALUE: the
    one public field; CSR: a SparseOutput of its four fields; FIELDS (and every other form a caller has not taken first):
    the public fields by name, nested by their dotted names and the core's "@nesting" words (`_nest_flat`). `read`: the
    `_result_form` answer the caller already holds (thin-core audit: one form read per RESULT, never two). Lane
    fields-form: form, directory and form fields from ONE mojolearn_result_read call, each field copied from its stored
    bytes: a k-field RESULT is 1 core call (audit adopt-py: 2; before it 1 + 5k). `given`: {handle: the caller's object} for its ESTIMATOR
    fields (`_result_field`)."""
    read = read if read is not None else _result_form(result)
    form, count = read[0], read[1]
    if form == _W["RESULT_FORM_VALUE"] and count:
        directory = _result_directory(result, read)
        return _result_field(result, next(iter(directory)), given, directory)
    if form == RESULT_FORM_SHARED_TABLE:
        directory = read[3]
        if not directory:
            return {}
        table = _result_field(result, next(iter(directory)), given, directory)
        return {_segment(key): table for key in directory}
    if form == RESULT_FORM_CSR:
        # (the CSR record Python presented: its three arrays, its shape as a tuple, format "csr")
        directory = _result_directory(result, read)
        shape = _result_field(result, "shape", None, directory)
        return types.SimpleNamespace(indptr=_result_field(result, "indptr", None, directory),
                                     indices=_result_field(result, "indices", None, directory),
                                     data=_result_field(result, "data", None, directory),
                                     shape=tuple(int(e) for e in shape), format="csr")
    return _nest_flat(_result_fields(result, read, given=given))


def _result_fields(result, read=None, under=None, given=None):
    """{name: value} of a RESULT's public fields in its order, with the core's three nesting fields ("@nesting",
    "@nesting_forms", "@nesting_counts", the form fields of the same read) when the RESULT is nested, for
    `_nest_flat`. Lane adapters-thin: no name filter (the core lists public fields first, the form fields after). `read`:
    the `_result_form` answer already held; else read here (one mojolearn_result_read call). `under`: only that output's fields ("<under>" and
    "<under>.<...>": `_nested_output`; lane py-thin, its own copy of this reader merged here)."""
    read = read if read is not None else _result_form(result)
    nested = read[2]
    head = None if under is None else under + "."
    # (audit adopt-py, item 1: the names, dtypes, shapes and addresses from ONE directory call; each field copied from
    # its stored bytes, no core call; was 5 calls per field)
    directory = _result_directory(result, read)
    fields = {n: _result_field(result, n, given, directory) for n in directory
              if head is None or n == under or n.startswith(head)}
    if nested:
        # (lane fields-form: the three nesting fields from the same one read, copied with no core call; was 2 to 3
        # calls each, by name)
        for n in ("@nesting", "@nesting_forms", "@nesting_counts"):
            fields[n] = _result_field(result, n, None, read[4])
    return fields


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


def _refused_warnings():
    """The warnings a function gave before the refusal this thread holds (cross_val_score's fits), as
    `_result_warnings`: the refusal's RESULT carries them (mojolearn_core_last_error_result). Read after `_text_of_error`;
    refusal path only."""
    result = c_int64(0)
    if _last_error_result(byref(result)) or not result.value:
        return ()
    try:
        return _result_warnings(result.value)
    finally:
        _result_free(result.value)


# (Deleted, audit runtime-decisions: `_result_dtype`, called by nothing.)


# (Deleted, lane fields-form: `_result_names`, called by nothing; the names are the keys of `_result_directory`.)


def _verify_lane(test):
    """The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the core's
    words). Once per verify() call that names a test."""
    if type(test) is not str:  # (representation: the C entry takes a text; no hook of the object is called)
        raise _type_error("test is the name of a verify test (a str), got %s" % type(test).__name__)
    lane = c_int64(0)
    rc = _verify_find(test.encode("utf-8"), byref(lane))
    if rc:
        _raise("verify_find", rc)
    return lane.value


def _verify_columns(coverage, flags, fields, lane=-1):
    """THE CORE VERIFY (ABI 12, lane CORE-VERIFY): mojolearn_verify_run over lane `lane` (the generated `verify()`
    passes the manifest's verify_all, every lane, or the lane of the test it names) with `flags`, or, with `coverage`,
    mojolearn_verify_coverage; the RESULT's `fields` (the manifest's "verify_report" / "verify_coverage" names, passed
    by the generated `verify()`) read once each into {name: list}, the RESULT freed. The core holds its process-wide
    lock for the whole run (capi/mojolearn_core.h THREADS). The core compares and hashes; this reads."""
    result = c_int64(0)
    rc = _verify_coverage(byref(result)) if coverage else _verify_run(lane, flags, byref(result))
    if rc:
        _raise("verify_coverage" if coverage else "verify_run", rc)
    try:
        # (lane fields-form: the RESULT's one read, each named field copied from it; a field it does not list is
        # still read by name and raises as before)
        directory = _result_form(result.value)[3]
        return {name: list(_result_field(result.value, name, None, directory)) for name in fields}
    finally:
        _result_free(result.value)


# (Deleted, lane core-audit: `_result_int64s`, a second reader of a RESULT field's int64 words; `_read_result` reads the
# handles through `_result_field`, the one field reader.)


def _nested_output(result, name, read=None):
    """THE ONE NESTED READER for one output of a function's RESULT (lane thin6-core, item 1): its field "<name>" or its
    fields "<name>.<...>" with the core's "@nesting" words, as `_nest_flat` lays them out (a tuple / list leaf its
    Python numbers, a mapping a dict). Only this output's fields are read. `read`: the RESULT's `_result_form` answer,
    shared by every output of the call (lane fields-form). Layout only."""
    made = _nest_flat(_result_fields(result, read, name))
    made = made.get(name) if isinstance(made, dict) else made
    if type(made) is list:
        # lane w818: an item that is a sparse matrix (load_svmlight_files' X of each file), its four CSR parts by name,
        # as the SparseOutput every sparse output is
        for k, item in enumerate(made):  # small-loop(the answer's items)
            if type(item) is dict and item.keys() == _SPARSE_PARTS:
                made[k] = SparseOutput(item["data"], item["indices"], item["indptr"],
                                       tuple(int(s) for s in item["shape"]))
    return made


_SPARSE_PARTS = frozenset(("data", "indices", "indptr", "shape"))


def _in_place_call(f, turned, arrays, values, outs=()):
    """lane w818 (the manifest's "python_in_place": scikit-learn's inplace_row_scale and its like): the function's answer
    written back into the matrix given first, and nothing returned, as scikit-learn's. The core lends a matrix's parts
    read-only and answers a new one; a SciPy CSR or CSC matrix is a view of its three arrays, which get the answer's. A CSC
    matrix is the CSR of its transpose over the same arrays, so its call is the counterpart's, `turned` (rows for
    columns). A dense NumPy array is written whole. What cannot be written is refused before the call. Layout only."""
    key, X = arrays[0]
    layout = getattr(X, "format", None) if hasattr(X, "nnz") else None
    if layout in ("csr", "csc"):
        parts, given = (X.data, X.indices, X.indptr), X
        if layout == "csc":
            f, given = turned, SparseOutput(X.data, X.indices, X.indptr, tuple(X.shape[::-1]))
    elif layout is None and hasattr(X, "__array_interface__"):
        parts, given = (X,), X
    else:
        raise _type_error("Expected a CSR or CSC sparse matrix, got %s." % type(X).__name__)
    for part in parts:
        _inplace_writable(part, f.path, key)
    answer = _function_call(f, ((key, given),) + tuple(arrays[1:]), values, outs)
    answered = (answer.data, answer.indices, answer.indptr) if layout is not None else (answer,)
    if getattr(parts[0].dtype, "kind", "f") not in "fc" and getattr(answered[0].dtype, "kind", "i") == "f":
        raise _type_error("mojolearn.%s: %s holds integers and the answer does not: give a matrix of float32 or float64"
                        % (f.path, key))
    for part, new in zip(parts, answered):
        if layout is None:
            part[...] = new
        else:
            part[:len(new)] = new  # (a SciPy matrix may hold room past its stored entries)
    if layout is not None and f.fn_forms["python_in_place"].get("reorders") and hasattr(X, "has_sorted_indices"):
        X.has_sorted_indices = False  # (SciPy keeps the word; the columns of a row may no longer ascend)


def _frame_columns(columns, dtypes):
    """lane w818 (the manifest's "python_frame": compose.column_selection, make_column_selector's call): a data frame
    given for the column names (anything with `columns` and `dtypes`: pandas, Polars) is its names and its dtypes'
    names; any other value goes as it is. The names and dtypes are read, never the data."""
    if dtypes is not None or not hasattr(columns, "columns") or not hasattr(columns, "dtypes"):
        return columns, dtypes
    names = list(columns.columns)
    if not all(isinstance(n, str) for n in names):
        raise _type_error("make_column_selector: the data frame's column names must be str")
    return names, [str(t) for t in list(columns.dtypes)]


def _dtype_names(value):
    """lane w818: a dtype given as pandas' select_dtypes takes it (a name, a type such as numpy.number or object, a
    dtype, or a list of them) as its name, or names."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_dtype_names(v) for v in value]
    if isinstance(value, type):
        return value.__name__
    return str(value) if hasattr(value, "kind") or hasattr(value, "name") else value


def _loose_fields(result, f, name, read):
    """The RESULT fields that no output of `f` names and that sit under no list output's "<output>." prefix (w2-python,
    the reader rule wave2-w2-adapters-b-for-others.md item 16): those named "<name>_<i>" as the list of output `name`'s
    items in the core's order, its index order (deeponet_backward's branch_weights_0, ...); else, for a function of ONE list output, every
    such field as {its name: value} (lowbit.pack's {"w": ..., "b": ...}); else None. Layout only, once per call."""
    directory = read[3]
    outs = set(f.out_names)
    heads = tuple(f.list_outputs.values())
    loose = [n for n in directory if n not in outs and not n.startswith(heads) and not n.startswith("@")]
    head = name + "_"
    mine = [n for n in loose if n.startswith(head) and n[len(head):].isdigit()]
    if mine:
        return [_result_field(result, n, None, directory) for n in mine]
    if len(f.list_outputs) == 1 and loose:
        return {n: _result_field(result, n, None, directory) for n in loose}
    return None


class SparseOutput(collections.namedtuple("SparseOutput", ("data", "indices", "indptr", "shape"))):
    """A sparse output's parts (CSR), field NAME.<part>. It has the attributes a sparse matrix is read by (`format`,
    `nnz`: `_sparse_layout`, `_sparse_in`), so an answer goes back in wherever a sparse matrix does, by pointer: the L
    and U of sparse.linalg.splu to splu_solve and spsolve_triangular (lane w791)."""

    __slots__ = ()
    format = "csr"

    @property
    def nnz(self):
        return len(self.indices)


def _item(value, k, default=None):
    """Item k of a Python pair / tuple argument whose items are C arrays (lane wire-gen2: weight_bounds=(0, 1),
    eval_set=(X_eval, y_eval)) or C values (parity-classic W8: optimize.minimize's args); `default` (None, or the
    value's default object: then nothing is sent) when the argument or that item is not given. Selection, never
    computing. (lane py-thin: `_item_or` merged into this.)"""
    if value is None:
        return default
    if isinstance(value, _Estimator):  # (a value object stands for the whole tuple: shgo's constraints=NonlinearConstraint)
        return value if k == 0 else default
    items = tuple(value)
    return items[k] if k < len(items) else default


def _one_behind_another(args):
    """The arrays a reference takes as *args where the C function takes one array, their numbers one behind another (NumPyro's
    SVI.run(rng_key, num_steps, *args)): no array none, one array itself, several laid side by side, each in C order. Layout only."""
    if len(args) < 2:
        return args[0] if args else None
    if any(a is None for a in args):
        raise TypeError("each of several data arrays must be given: got None among them")
    if _np is None:
        raise TypeError("several data arrays need NumPy to be laid one behind another: give their numbers as one array")
    return _np.concatenate([_np.ravel(_np.asarray(a)) for a in args])


class _Symbol:
    """lane S13: a name of an EquationSystem, or an expression of names, as the text that says it. Its operators write a longer
    text, and == an equation; the core reads the text and judges it. Nothing is computed here."""
    __slots__ = ("text",)
    __array_ufunc__ = None  # (a NumPy number on the left leaves the operator to the symbol)

    def __init__(self, text):
        self.text = str(text)

    def __str__(self):
        return self.text

    __repr__ = __str__

    def __hash__(self):
        return hash(self.text)

    def __bool__(self):
        raise TypeError("a symbol or an equation has no truth value: hand %s to EquationSystem.equations" % self.text)

    def __eq__(self, other):
        return _Symbol("%s == %s" % (self.text, _said(other)))

    def __neg__(self):
        return _Symbol("(-%s)" % self.text)

    def __pos__(self):
        return self

    def __abs__(self):
        return _Symbol("abs(%s)" % self.text)


def _said(x):
    """A side of an expression as its text: a symbol's own, a number as Python writes it."""
    if isinstance(x, _Symbol):
        return x.text
    if isinstance(x, str):
        return "(%s)" % x
    made = repr(float(x))
    return "(%s)" % made if made.startswith("-") else made


def _symbol_operator(sign, turned):
    def written(self, other):
        sides = (_said(other), self.text) if turned else (self.text, _said(other))
        return _Symbol("(%s %s %s)" % (sides[0], sign, sides[1]))
    return written


def _symbol_function(name, of_two=False):
    def written(self):
        return _Symbol("%s(%s)" % (name, self.text))

    def written_of_two(self, other):
        return _Symbol("%s(%s, %s)" % (name, self.text, _said(other)))
    made = written_of_two if of_two else written
    made.__name__ = name
    made.__doc__ = "The %s of it%s, in an equation." % (name, " and another" if of_two else "")
    return made


for _name, _sign in (("add", "+"), ("sub", "-"), ("mul", "*"), ("truediv", "/"), ("pow", "**")):
    setattr(_Symbol, "__%s__" % _name, _symbol_operator(_sign, False))
    setattr(_Symbol, "__r%s__" % _name, _symbol_operator(_sign, True))
for _name in ("exp", "log", "sqrt", "sin", "cos", "tanh", "sigmoid", "softplus", "relu", "erf"):
    setattr(_Symbol, _name, _symbol_function(_name))
for _name in ("minimum", "maximum"):
    setattr(_Symbol, _name, _symbol_function(_name, True))
del _name, _sign


def _rate_of(x):
    """D(x): the derivative of a state in time."""
    return _Symbol("D(%s)" % x)


def _statements(equations):
    """The equations of a call, each a text or what == made of symbols, one behind another or in a list, as a list of texts."""
    if len(equations) == 1 and isinstance(equations[0], (list, tuple)):
        equations = equations[0]
    return [str(e) if isinstance(e, _Symbol) else e for e in equations]


def _by_place_or_name(args, named, stem):
    """The arguments of a call that takes one a variable, by place or by the variable's name (NumPoly's poly(1, q1=x); lane w1338):
    `args` and then what `named` holds under stem0, stem1, .., each in its variable's place. Selection, never computing."""
    if not named:
        return args
    places = {}
    for name, value in named.items():
        digits = name[len(stem):]
        if not name.startswith(stem) or not digits.isdecimal() or digits != str(int(digits)):
            raise TypeError("got an unexpected keyword argument %r: the variables are %s0, %s1, .." % (name, stem, stem))
        places[int(digits)] = value
    for k in sorted(places):
        if k < len(args):
            raise TypeError("got multiple values for argument '%s%d'" % (stem, k))
    count = len(args) + len(places)
    for k in range(len(args), count):
        if k not in places:
            raise TypeError("missing a value for '%s%d': every variable takes one" % (stem, k))
    return tuple(args) + tuple(places[k] for k in range(len(args), count))


def _end_of(value, k, default):
    """Item k of an argument that is a pair of values, or one value for both, or None for neither (audit w1241a:
    scipy.stats.mstats' limits): an item left out is `default`, the value's default object (nothing is sent); None itself, an
    argument or an item, is sent as None. Selection, never computing."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)):
        return value
    return value[k] if k < len(value) else default


def _state_given(value, other):
    """(the argument, the C param that takes a specification) of an argument given as a value object (lane w813:
    optimize.minimize's constraints=NonlinearConstraint(...)), or as a list that holds one beside an array (the rows of a
    LinearConstraint). Selection, never computing: the core refuses what it does not take."""
    if isinstance(value, _Estimator):
        return None, value
    if type(value) in (list, tuple):
        states = [v for v in value if isinstance(v, _Estimator)]
        rest = [v for v in value if not isinstance(v, _Estimator)]
        if len(states) == 1 and len(rest) <= 1:
            return (rest[0] if rest else None), states[0]
    return value, other


def _object_given(value, array):
    """(the argument, the C array that takes an object) of an argument given as an object of the module's (lane w813:
    optimize.minimize's hess=BFGS(...)): the array its class stands for (`_stands_for`). Any other value leaves both as
    they were. Selection, never computing."""
    if isinstance(value, _FittedObject) and value._stands_for is not None:
        return None, getattr(value, value._stands_for)
    return value, array


def _text_given(value, other):
    """(the argument, the C param that takes a word) of an array argument given as a word (lane w829: scipy.signal's
    gausspulse(t='cutoff')). Selection, never computing: the core refuses another word."""
    return (None, value) if isinstance(value, str) else (value, other)


def _tuple_of(value, count=1):
    """A Python argument that is one array or the tuple of several (scipy.linalg's `c_or_cr`, c or (c, r)), as the tuple
    `_item` reads: a value that is not a tuple is its item 0, or each of its `count` items (lane w819: cKDTree's
    count_neighbors(weights=w) weighs both trees with w). Selection, never computing."""
    return value if value is None or isinstance(value, tuple) else (value,) * count


def _items_of_tuples(value, k):
    """Item k of a Python argument that is ONE tuple of arrays or a list / tuple of such tuples (lane w747b:
    optimize.milp's constraints, SciPy's one LinearConstraint (A, b_l, b_u) or a sequence of them), as the C form's
    ARRAY LIST: one item a tuple, None when no tuple gives it. A sequence of constraints holds tuples only; of two or
    more tuples, the second is a constraint when it begins with an array (its A) and one constraint's b_l when it
    begins with a number. Selection, never computing: the core refuses a tuple that leaves an item out, and stacks
    the rows."""
    if value is None:
        return None
    items = tuple(value)
    several = bool(items) and all(type(c) is tuple for c in items) and (
        len(items) == 1 or (len(items[1]) > 0 and hasattr(type(items[1][0]), "__len__")))
    picked = [c[k] if k < len(c) else None for c in (items if several else (items,))]
    return None if all(c is None for c in picked) else picked


def _pair_item(value, k, name, where, items="lower, upper"):
    """Item k of a Python (lower, upper) pair argument whose two items are C arrays (a "python_pair": the portfolio
    functions' weight_bounds); None when not given. The core receives the two items, never the pair, so the pair's
    form is this adapter's to check: anything but a tuple or list of two items is refused at item 0 (once per call),
    in the old door's words (old-python-core r2 F13; bindings/portfolio_door.mojo:257-259). Selection, never
    computing. `items`: the two items' names where the second is a list of arrays (tensor's (weights, factors))."""
    if value is None:
        return None
    # (a bunch this package answered is such a tuple: tensor.parafac's given to cp_to_tensor, lane w1362. By its exact type,
    # audit w1391: no method of a caller's own subclass of tuple is run)
    if k == 0 and ((type(value) not in (tuple, list) and type(value) not in _BUNCH_CLASSES.values()) or len(value) != 2):
        raise _type_error("%s: %s must be a (%s) pair, got %s" % (where, name, items, type(value).__name__))
    return value[k]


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
    """parity-nn W-NN16: Python's ONE state dict split into (the arrays `arrays` in that order, None when absent; every
    other key as a dict, sent as ONE TREE value of the json_text param: ABI 14, core-params row 11, the core writes its
    JSON), the inverse of `_state_dict_out`. Layout only."""
    if not isinstance(state, dict):
        raise _type_error("state must be a dict (the one export_state / state_dict returns), got %s"
                        % type(state).__name__)
    rest = {k: v for k, v in state.items() if k not in arrays}
    return tuple(state.get(a) for a in arrays), rest


def _held_field(result, name, directory, owner):
    """Lane w1437: a field of a RESULT that `owner` keeps alive, as an array over the RESULT's own bytes: no copy, and the
    RESULT lives while the array or a view of it does (the buffer under it holds `owner`). Without NumPy, for an empty field or a
    dtype NumPy reads otherwise, `_result_field`'s copy."""
    entry = directory.get(name) if directory is not None else None
    if owner is None or entry is None or _np is None:
        return _result_field(result, name, None, directory)
    dtype, rank, ext, nbytes, addr, _ = entry
    if dtype not in _HELD_DTYPES or not addr or nbytes == 0 or rank != 1 or nbytes != _ITEM[dtype] * ext[0]:
        return _result_field(result, name, None, directory)
    cells = (ctypes.c_char * nbytes).from_address(addr)
    cells._owner = owner
    return _np.frombuffer(cells, dtype=_HELD_DTYPES[dtype])


#: the dtypes of a CSR's parts
_HELD_DTYPES = {DTYPE_F32: "<f4", DTYPE_F64: "<f8", DTYPE_I32: "<i4", DTYPE_I64: "<i8"}


def _sparse_fields(result, name, read=None, owner=None):
    """A "sparse" output (ABI 11): its CSR parts NAME.data / .indices / .indptr / .shape, each read once, as one
    SparseOutput (no SciPy: scipy.sparse.csr_matrix((data, indices, indptr), shape=shape) makes it one). `read`: the
    RESULT's `_result_form` answer: each part copied from the address it lists, no core call (lane fields-form; was
    2 to 3 calls per part). `owner`: the RESULT is kept, and the parts are read in place (`_held_field`)."""
    directory = read[3] if read is not None else None
    if directory is not None and name in directory and name + ".shape" not in directory:
        # a "sparse" output whose form follows its input (sparse.csgraph.laplacian, as SciPy: a dense csgraph's
        # Laplacian is dense): the core wrote the field NAME itself, a dense array, read as any other field
        return _result_field(result, name, None, directory)
    shape = _result_field(result, name + ".shape", None, directory)
    shape = tuple(int(s) for s in (shape.tolist() if hasattr(shape, "tolist") else shape))
    return SparseOutput(_held_field(result, name + ".data", directory, owner),
                        _held_field(result, name + ".indices", directory, owner),
                        _held_field(result, name + ".indptr", directory, owner), shape)


# (Deleted, lane thin3-core: `_FOLD_FIELDS` and `_folds_of`, the cut of a splitter's four flat fields by their ends;
# every split method states "pairs" (core/schema/split.json) and the core answers the (train, test) pairs,
# core/member_result.mojo `member_result_pairs`; `_named` yields them, slot flat "iter".)


def _resolve_all(methods, functions):
    """Every method's operation words and every function's id, read ONCE at import (each call then looks nothing
    up)."""
    for m in methods:
        m.resolve()
    for f in functions:
        f.resolve()
