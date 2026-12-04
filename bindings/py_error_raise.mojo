# SPDX-License-Identifier: Apache-2.0
"""The one error-class ladder of a C entry (lane typed-core-pilot, 2026-12-04; docs/plans/TYPED_CORE.md "The shared
blocks", B3).

Native code raises `Error("<Class>: words")`; the C entry raises the Python class the prefix names, once without the
prefix (bindings/native_error_class.mojo `error_without_class`). 418 hand-written ladder rungs in 105 files
(boundary-measure-RESULT.md section 1) each list the classes that family admits, and every other prefix falls to
ValueError with its text kept. This is that ladder, written once: the door passes the classes it admits as bits, so
a converted door raises exactly the classes, and the words, its own ladder raised.

    native_error_raise(error, classes)                    the ladder; ValueError for every prefix not admitted
    native_error_raise_ctx(error, classes, args_ptr, at)  the same, after the context classes: a
                                                          `NotFittedError:` (ERR_NOT_FITTED_CTX) or
                                                          `DataConversionWarning:` (ERR_WARNING_CTX) error raises the
                                                          class the call's context dictionary (the args tuple's item
                                                          `at`) holds under `active_not_fitted_class` /
                                                          `warning_category`

The error path only: nothing here runs on a call that returns.

No "<Class>: "-with-space-only mode (tc-audit-L8, 2026-12-04): the ladder that strips only the spaced prefix and raises
any other text as `Exception` is `optimizer_python_error` (bindings/optimizer_public_words_unpack.mojo), which a door
calls directly; a spaced mode here would change every rung, not add one.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_error_class import error_without_class
from bindings.causal_exception_unpack import causal_borrowed_item, causal_set_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error

comptime ERR_TYPE = 1
comptime ERR_ATTRIBUTE = 2
comptime ERR_IMPORT = 4
comptime ERR_RUNTIME = 8
comptime ERR_NOT_IMPLEMENTED = 16
comptime ERR_INDEX = 32
comptime ERR_KEY = 64
#: A caller's own Python exception stashed by `stash_python_error` is restored (optimizer_python_error).
comptime ERR_PENDING = 128
comptime ERR_NOT_FITTED_CTX = 256
comptime ERR_WARNING_CTX = 512
comptime ERR_ZERO_DIVISION = 1024
comptime ERR_INTERRUPTED = 2048
comptime ERR_OVERFLOW = 4096
comptime ERR_FILE_NOT_FOUND = 8192
comptime ERR_OS = 16384
comptime ERR_ASSERTION = 32768
comptime ERR_MODULE_NOT_FOUND = 65536
comptime ERR_STOP_ITERATION = 131072
#: A bare `Exception:` prefix raises `Exception`.
comptime ERR_EXCEPTION = 262144
#: A `ValueError:` prefix raises ValueError without the prefix (the default fallthrough does the same; the bit matters
#: with ERR_DEFAULT_TYPE).
comptime ERR_VALUE = 524288
#: Fallthrough: TypeError without a `TypeError:` prefix, in place of ValueError (doors whose ladder ended in TypeError).
comptime ERR_DEFAULT_TYPE = 1048576
#: Fallthrough: ValueError with the error's whole text, no prefix stripped (doors whose ladder ended
#: `raise_python_exception(error, ExceptionType.ValueError)`). ERR_DEFAULT_TYPE wins when both are set.
comptime ERR_DEFAULT_RAW = 2097152
#: Fallthrough: RuntimeError with a `RuntimeError:` prefix stripped, in place of ValueError (doors whose ladder ended
#: `raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))`; the
#: wave-2 asks of lanes 5, 6 and 7). ERR_DEFAULT_TYPE wins over it, and it wins over ERR_DEFAULT_RAW.
comptime ERR_DEFAULT_RUNTIME = 4194304


def native_error_raise(error: Error, classes: Int) -> PyObjectPtr:
    """Raise the Python class `error`'s prefix names when `classes` admits it, else ValueError (the text keeps any
    other prefix, as every family ladder did; ERR_DEFAULT_TYPE / ERR_DEFAULT_RUNTIME / ERR_DEFAULT_RAW change only
    that fallthrough).
    Every class prefix ends in `:` and none is a prefix of another, so the rung order never decides a class."""
    var message = String(error)
    if (classes & ERR_PENDING) != 0 and message == PYTHON_ERROR_PENDING:
        return optimizer_python_error(error)
    if (classes & ERR_TYPE) != 0 and message.startswith("TypeError:"):
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if (classes & ERR_ATTRIBUTE) != 0 and message.startswith("AttributeError:"):
        return raise_python_exception(error_without_class(error, "AttributeError"),
                                      ExceptionType("PyExc_AttributeError"))
    if (classes & ERR_IMPORT) != 0 and message.startswith("ImportError:"):
        return raise_python_exception(error_without_class(error, "ImportError"), ExceptionType("PyExc_ImportError"))
    if (classes & ERR_RUNTIME) != 0 and message.startswith("RuntimeError:"):
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if (classes & ERR_NOT_IMPLEMENTED) != 0 and message.startswith("NotImplementedError:"):
        return raise_python_exception(error_without_class(error, "NotImplementedError"),
                                      ExceptionType("PyExc_NotImplementedError"))
    if (classes & ERR_INDEX) != 0 and message.startswith("IndexError:"):
        return raise_python_exception(error_without_class(error, "IndexError"), ExceptionType("PyExc_IndexError"))
    if (classes & ERR_KEY) != 0 and message.startswith("KeyError:"):
        return raise_python_exception(error_without_class(error, "KeyError"), ExceptionType("PyExc_KeyError"))
    if (classes & ERR_ZERO_DIVISION) != 0 and message.startswith("ZeroDivisionError:"):
        return raise_python_exception(error_without_class(error, "ZeroDivisionError"),
                                      ExceptionType("PyExc_ZeroDivisionError"))
    if (classes & ERR_INTERRUPTED) != 0 and message.startswith("InterruptedError:"):
        return raise_python_exception(error_without_class(error, "InterruptedError"),
                                      ExceptionType("PyExc_InterruptedError"))
    if (classes & ERR_OVERFLOW) != 0 and message.startswith("OverflowError:"):
        return raise_python_exception(error_without_class(error, "OverflowError"), ExceptionType("PyExc_OverflowError"))
    if (classes & ERR_FILE_NOT_FOUND) != 0 and message.startswith("FileNotFoundError:"):
        return raise_python_exception(error_without_class(error, "FileNotFoundError"),
                                      ExceptionType("PyExc_FileNotFoundError"))
    if (classes & ERR_OS) != 0 and message.startswith("OSError:"):
        return raise_python_exception(error_without_class(error, "OSError"), ExceptionType("PyExc_OSError"))
    if (classes & ERR_ASSERTION) != 0 and message.startswith("AssertionError:"):
        return raise_python_exception(error_without_class(error, "AssertionError"),
                                      ExceptionType("PyExc_AssertionError"))
    if (classes & ERR_MODULE_NOT_FOUND) != 0 and message.startswith("ModuleNotFoundError:"):
        return raise_python_exception(error_without_class(error, "ModuleNotFoundError"),
                                      ExceptionType("PyExc_ModuleNotFoundError"))
    if (classes & ERR_STOP_ITERATION) != 0 and message.startswith("StopIteration:"):
        return raise_python_exception(error_without_class(error, "StopIteration"), ExceptionType("PyExc_StopIteration"))
    if (classes & ERR_EXCEPTION) != 0 and message.startswith("Exception:"):
        return raise_python_exception(error_without_class(error, "Exception"), ExceptionType("PyExc_Exception"))
    if (classes & ERR_VALUE) != 0 and message.startswith("ValueError:"):
        return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)
    if (classes & ERR_DEFAULT_TYPE) != 0:
        return raise_python_exception(error_without_class(error, "TypeError"), ExceptionType.TypeError)
    if (classes & ERR_DEFAULT_RUNTIME) != 0:
        return raise_python_exception(error_without_class(error, "RuntimeError"), ExceptionType("PyExc_RuntimeError"))
    if (classes & ERR_DEFAULT_RAW) != 0:
        return raise_python_exception(error, ExceptionType.ValueError)
    return raise_python_exception(error_without_class(error, "ValueError"), ExceptionType.ValueError)


def native_error_raise_ctx(error: Error, classes: Int, args_ptr: PyObjectPtr, at: Int) -> PyObjectPtr:
    """`native_error_raise` after the context classes (ERR_NOT_FITTED_CTX, ERR_WARNING_CTX): the class is the one
    the call's context dictionary, item `at` of the borrowed args tuple, holds."""
    var message = String(error)
    var not_fitted = (classes & ERR_NOT_FITTED_CTX) != 0 and message.startswith("NotFittedError:")
    var warning = (classes & ERR_WARNING_CTX) != 0 and message.startswith("DataConversionWarning:")
    if not_fitted or warning:
        try:
            ref cpy = Python().cpython()
            var context = cpy.PyTuple_GetItem(args_ptr, at)
            var cls = causal_borrowed_item(context, "warning_category" if warning else "active_not_fitted_class")
            return causal_set_exception(error_without_class(error, "DataConversionWarning" if warning else "NotFittedError"),
                                        cls)
        except nested:
            return raise_python_exception(nested)
    return native_error_raise(error, classes)
