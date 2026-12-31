# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The C library's last refusal text, PER CALLING THREAD (capi/mojolearn_core.h `mojolearn_core_last_error`;
lane CAPI, 2026-12-05): the C layer's part, the class word a refusal is recorded with (`capi_error_set`).

Lane final-core (wave 6): the per-thread slot, its store and its read moved unchanged to core/last_error.mojo
(`last_error_store`, `last_error_get`), so core/column_forward.mojo imports nothing from the C layer; this file
classes a text and stores it there. Cost unchanged: only the REFUSAL path and the reader touch the slot.
"""
from core.last_error import last_error_store
from capi.error_origin import ErrorOrigin, error_origin_set, ORIGIN_NONE

# lane core9 (2026-12-09), THE DEFAULT EXCEPTION CLASS, ONCE. The old package raised ValueError for every refusal
# text that named no class (its error ladders: 216b2387dc bindings/classical_error_boundary_pack.mojo:38-89,
# family_python_error_pack.mojo, msel_common_door.mojo `_error_class`, and the estimator doors' `_backend.py` mapping;
# the TypeError default belonged only to the param / attribute doors, whose texts carry "TypeError: " already). So a
# refusal recorded for a C caller that does not START with one of these class words followed by ": " is recorded with
# "ValueError: " in front, here, for every language; the core's ~13,000 refusal sites without a word need no edit.
# The list is the words the adapters map (python_capi/mojolearn_capi/_runtime.py `_exception`: every builtin Exception
# subclass by name, NotFittedError, KeyError, UnsupportedModel, GradcheckError, CrossVendorMismatch; rust/mojolearn/src/
# runtime.rs ErrorKind; the other adapters read the word as given) plus the two the core raises for another library's
# class (LinAlgError, numpy's; HostIForestKernelError) and SciPy's own, each where a function here raises it: FitError,
# UNURANError, OdrError (lane w1257: a refusal reached every caller as "ValueError: FitError: ..." while the word was not here), and
# the last two lines, scipy.io's four and those of sparse.linalg, cluster.vq, sparse.csgraph, optimize and spatial. ONE LIST IN FOUR
# PLACES, which a new word enters together: here; core/error_identifiers.mojo ERROR_KINDS (what it is for a program);
# tools/ops/gen_member_schema.py CLASS_WORDS (tools/tests/test_gen_member_schema_classed.py holds it to this one); and
# python_capi/mojolearn_capi/_runtime.py, its class, EXCEPTION_MODULES and _SCIPY_HOMES. A word outside it ("CausalLM: ...", CatBoost's "Error: ...") is
# part of the message, as the old package's ValueError carried it. Space-delimited: one `in` test on the refusal path.
comptime CAPI_CLASS_WORDS = (
    " ArithmeticError AssertionError AttributeError BlockingIOError BrokenPipeError BufferError BytesWarning"
    + " ChildProcessError ConnectionAbortedError ConnectionError ConnectionRefusedError ConnectionResetError"
    + " CrossVendorMismatch DeprecationWarning EOFError EncodingWarning EnvironmentError Exception ExceptionGroup"
    + " FileExistsError FileNotFoundError FitError FloatingPointError FutureWarning GradcheckError HostIForestKernelError"
    + " IOError ImportError ImportWarning IndentationError IndexError InterruptedError IsADirectoryError KeyError"
    + " LinAlgError LookupError MemoryError ModuleNotFoundError NameError NotADirectoryError NotFittedError"
    + " NotImplementedError OSError OdrError OverflowError PendingDeprecationWarning PermissionError ProcessLookupError"
    + " PythonFinalizationError RecursionError ReferenceError ResourceWarning RuntimeError RuntimeWarning"
    + " StopAsyncIteration StopIteration SyntaxError SyntaxWarning SystemError TabError TimeoutError TypeError"
    + " UNURANError UnboundLocalError UnicodeDecodeError UnicodeEncodeError UnicodeError UnicodeTranslateError UnicodeWarning"
    + " UnsupportedModel UserWarning ValueError Warning ZeroDivisionError"
    + " FortranFormattingError MatReadError MatWriteError ParseArffError"
    + " ArpackNoConvergence ClusterError NegativeCycleError NoConvergence QhullError "
)
comptime CAPI_DEFAULT_CLASS = "ValueError"


def capi_class_word(text: String) -> String:
    """The class word `text` starts with ("TypeError" of "TypeError: ..."): a word of CAPI_CLASS_WORDS followed by
    ": ". "" when it starts with none. Read on the refusal path only (at most 64 bytes of the text)."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var k = 0
    while k < n and k < 64:  # small-loop(the bytes of one leading word, at most 64, once per refusal)
        var b = Int(bytes[k])
        var letter = (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95
        var digit = b >= 48 and b <= 57 and k > 0
        if not (letter or digit):
            break
        k += 1
    if k == 0 or k + 1 >= n or Int(bytes[k]) != 58 or Int(bytes[k + 1]) != 32:
        return String("")
    var word = String(text[byte=0:k])
    if (" " + word + " ") in String(CAPI_CLASS_WORDS):
        return word^
    return String("")


def capi_error_classed(var text: String) -> String:
    """`text` as recorded for a C caller: unchanged when it starts with a class word (capi_class_word), else
    "ValueError: " + text (the default class, above)."""
    if text.byte_length() == 0 or capi_class_word(text).byte_length() > 0:
        return text^
    return String(CAPI_DEFAULT_CLASS) + ": " + text


def capi_error_set(var text: String):
    """Keep `text` as this thread's last refusal, with the default class word in front when it names none
    (capi_error_classed), in core/last_error.mojo's slot; what the thread's refusal before it was of is forgotten
    (capi/error_origin.mojo: the entry that answers this one says what it was). Never raises (it runs on every refusal
    path)."""
    error_origin_set(ErrorOrigin(ORIGIN_NONE, 0, 0, 0))
    last_error_store(capi_error_classed(text^))
