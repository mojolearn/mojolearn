# SPDX-License-Identifier: Apache-2.0
"""Native scalar preparation for the original int(step * batch * length).

NumPy scalar arithmetic is reproduced with native typed words. Calling even an
exact NumPy scalar's multiplication slot can reach np.seterrcall on overflow.
Admission and native refusal therefore precede arithmetic; no ufunc or warning
callback runs here. Native integer overflow is refused before a wrapped offset.

Promotion follows NumPy NEP 50 for Python scalar operands:
https://numpy.org/neps/nep-0050-scalar-promotion.html
The temporary promotion-state getter exists through NumPy 2.1, and 2.2 removed
it in favor of weak promotion:
https://numpy.org/doc/2.3/release/2.2.0-notes.html#nep-50-promotion-state-option-removed
"""
from std.python import Python, PythonObject
# RUN (lane rs-embedding-bytelm): the typed floating product, no Python import.
from training.lm_corpus_scalars_run import corpus_floating_product
from bindings.py_balanced import py_call, py_type, py_get
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_scalar_promotion_unpack import native_scalar_weak_promotion
from bindings.neural_block_admission_door import neural_native_scalar
from bindings.lm_keys_unpack import lm_keys
from bindings.py_balanced import py_item


def _integer_base(step: PythonObject, batch: Int, length: Int,
                  bits: Int, unsigned: Bool, weak: Bool) raises -> Int:
    var bi = native_loaded_module("builtins")
    var limit = py_call(bi.pow, 2, bits if unsigned else bits - 1)
    var minimum = PythonObject(0) if unsigned else -limit
    var maximum = limit - PythonObject(1)
    if weak and (Bool(py=PythonObject(batch) > maximum) or Bool(py=PythonObject(length) > maximum)):
        raise Error("ValueError: corpus batch dimensions exceed the NumPy scalar promotion width")
    # Exact builtin integer words avoid NumPy overflow/warning callbacks.
    # Reject overflow at each original multiplication, before int conversion.
    var first = py_call(bi.int, step) * PythonObject(batch)
    if Bool(py=first < minimum) or Bool(py=first > maximum):
        raise Error("ValueError: corpus step multiplication overflows its native scalar width")
    var product = first * PythonObject(length)
    if Bool(py=product < minimum) or Bool(py=product > maximum):
        raise Error("ValueError: corpus step multiplication overflows its native scalar width")
    return Int(py=product)


def _floating_base(step: PythonObject, batch: Int, length: Int, width: Int) raises -> Int:
    var bi = builtin_types()
    var value = Float64(py=py_call(bi[].t_float, step))
    var result = corpus_floating_product(value, batch, length, width)
    # Conversion through an exact builtin float retains truncation toward zero
    # and CPython's checked conversion into the native signed indexing word.
    return Int(py=py_call(bi[].t_int, PythonObject(result)))


def corpus_numeric_base(step: PythonObject, batch: Int, length: Int, context: PythonObject) raises -> Int:
    var nk = lm_keys()
    var bi = builtin_types()
    var cls = py_type(step)
    if cls is bi[].t_int or cls is bi[].t_float or cls is bi[].t_bool:
        # Preserve the original multiply-before-int order for ordinary scalar
        # values. These exact CPython number slots cannot bind caller hooks.
        var product = step * PythonObject(batch) * PythonObject(length)
        return Int(py=py_call(bi[].t_int, product))
    if not neural_native_scalar(step, context):
        raise Error("TypeError: corpus step_index requires a native numeric scalar without multiplication hooks")
    var admission = py_item(context, nk[].k_admission_context)
    var classes = py_item(admission, nk[].k_class_dtypes)
    var kind = -1
    var width = 0
    for k in range(4):  # small-loop(four native NumPy scalar kinds)
        for size in [1, 2, 4, 8]:  # small-loop(four supported native NumPy scalar widths)
            var dtype = py_get(classes, Python.tuple(k, size))
            if dtype is not None and dtype.type is cls:
                kind = k
                width = size
    if kind < 0:
        raise Error("TypeError: corpus step_index requires an admitted NumPy numeric scalar")
    var weak = native_scalar_weak_promotion(py_item(context, nk[].k_admission_context), "corpus")
    if kind == 2:
        return _floating_base(step, batch, length, width if weak else 8)
    if kind == 0 and width == 8 and not weak:
        # Legacy promotion of uint64 with the Python signed int operand is
        # float64; retaining the uint64 route here would change token offsets.
        return _floating_base(step, batch, length, 8)
    if kind == 3 or not weak:
        return _integer_base(step, batch, length, 64, False, False)
    return _integer_base(step, batch, length, 8 * width, kind == 0, True)
