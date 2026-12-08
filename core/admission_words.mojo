# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TWO DECISIONS THE ADAPTERS MADE, IN CORE (lane core-admission, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md
rows 22 and 14). Python-free; no call into any language.

ROW 22, THE DEVICE WORD (`admission_device_word`). python_capi `_device_word` (and the C++, R glue, MATLAB mex and
mojo_api copies) validated a `device` argument against None / 'gpu' / 'cpu' in its own words before handing the core
its MOJOLEARN_DEVICE_* word. The core now takes the language's value as text and refuses in the constructor's words:
"device must be None, 'gpu' or 'cpu', got <repr>". The C form (WIRING, capi): mojolearn_device_word(const char
*device, int64_t is_text, int64_t *word): device NULL is None (MOJOLEARN_DEVICE_DEFAULT); is_text 1: device is the
value's UTF-8 text; is_text 0: device is the language's repr of a value that is not a text (Python's repr(3) "3"),
always refused. An adapter whose language has a device enum (julia, go, rust) passes the word as before.

ROW 14, ONE PUBLIC METHOD, TWO C FORMS (`admission_tensor_form`). A layer's forward / backward exist as two schema
methods: the array form (`forward`) and the session-tensor form (`forward_tensor`, its "python_name" `forward`). The
Python adapter chose between them by the argument's Python type (`_is_tensor_id`). The core now chooses: an adapter
calls the public name's method (`forward`) and passes a session tensor as the keyword the tensor form names (a
tensor id, kind INT, where the array form takes X); the core runs the tensor form when no X is given and a keyword the
array form does not have names a parameter of `<method>_tensor`. What the adapter keeps is layout only: which C slot
its language value goes into (an array -> X, a tensor id -> its keyword), which a typed C ABI cannot do for it. The
other two "dispatches" of row 14 are already one C method each (Session.load_weights takes `path` or the named arrays;
Tokenizer.encode takes `text` or the `data` bytes, "form_of" in the schema): the core picks the form from which slot
is given; the adapter only puts the value in its slot.

CARE: both once per public call (a construction or one method call), never in a loop: the device word is two
compares; the form choice runs only for a method that HAS a tensor sibling (a name lookup over the estimator's methods
and a scan of the given keywords, a handful), resolved before the member call; every other method pays one string
suffix test.
"""
from core.member_schema_types import SchemaEstimator
from core.py_str_repr import py_str_repr

#: capi/mojolearn_core.h MOJOLEARN_DEVICE_* (core/check_entry.mojo keeps the same three words)
comptime ADMIT_DEVICE_GPU = 0
comptime ADMIT_DEVICE_CPU = 1
comptime ADMIT_DEVICE_DEFAULT = 2
#: the suffix of a method's session-tensor form (core/schema/nn_*.json: forward_tensor, backward_tensor)
comptime ADMIT_TENSOR_SUFFIX = "_tensor"


def admission_device_word(given: Bool, is_text: Bool, text: String) raises -> Int:
    """`device` as the core's device word (python_capi `_device_word`, moved): not given (None) the library's column
    (MOJOLEARN_DEVICE_DEFAULT); 'gpu' / 'cpu' their words; anything else refused in the constructor's words, the
    value shown as Python's repr (a text quoted by `py_str_repr`; another value as the adapter's repr text)."""
    if not given:
        return ADMIT_DEVICE_DEFAULT
    if is_text:
        if text == "gpu":
            return ADMIT_DEVICE_GPU
        if text == "cpu":
            return ADMIT_DEVICE_CPU
        raise Error("ValueError: device must be None, 'gpu' or 'cpu', got " + py_str_repr(text))
    raise Error("ValueError: device must be None, 'gpu' or 'cpu', got " + text)


def _has_param(e: SchemaEstimator, method: Int, name: String) -> Bool:
    ref params = e.methods[method].params
    for i in range(len(params)):  # small-loop(one method's parameters)
        if params[i].name == name:
            return True
    return False


def admission_tensor_sibling(e: SchemaEstimator, method: Int) -> Int:
    """The index of `method`'s `<name>_tensor` sibling, -1 when it has none (or is a tensor form itself). No string
    is built or copied (lane audit-move-a: the old body copied the name and built `name + "_tensor"` on every call
    of a forms method without X, a per-step cost of a session-tensor training loop): one suffix test, then a length
    test and a prefix compare per method of the estimator. The C entry asks this BEFORE it builds the call's keyword
    names, so a method with no sibling builds none."""
    if method < 0 or method >= len(e.methods):
        return -1
    ref name = e.methods[method].name
    if name.endswith(ADMIT_TENSOR_SUFFIX):
        return -1
    var want = name.byte_length() + ADMIT_TENSOR_SUFFIX.byte_length()
    for i in range(len(e.methods)):  # small-loop(the estimator's methods)
        ref other = e.methods[i].name
        if other.byte_length() == want and other.startswith(name) and other.endswith(ADMIT_TENSOR_SUFFIX):
            return i
    return -1


def admission_tensor_form(e: SchemaEstimator, method: Int, x_given: Bool, keys: List[String]) -> Int:
    """The method that runs for a call of `method` (module note, row 14): its `<name>_tensor` sibling when X is not
    given and one of the given keywords `keys` is a parameter of the sibling that `method` lacks (a session tensor
    given where the array form takes X); else `method` itself. A method that is a tensor form, or has none, is
    itself."""
    if x_given:
        return method
    var sibling = admission_tensor_sibling(e, method)
    if sibling < 0:
        return method
    return admission_tensor_choice(e, method, sibling, keys)


def admission_tensor_choice(e: SchemaEstimator, method: Int, sibling: Int, keys: List[String]) -> Int:
    """`admission_tensor_form` once the caller has found the sibling (`admission_tensor_sibling`, >= 0) and X is not
    given (lane wire6, audit-move-a W2: the C entry asks for the sibling first, so a method without one builds no
    keyword names, and the sibling is not looked up twice)."""
    for k in range(len(keys)):  # small-loop(the call's keywords)
        if _has_param(e, sibling, keys[k]) and not _has_param(e, method, keys[k]):
            return sibling
    return method
