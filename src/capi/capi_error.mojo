# SPDX-License-Identifier: Apache-2.0
"""The C library's last refusal text, PER CALLING THREAD (capi/mojolearn_core.h `mojolearn_core_last_error`;
lane CAPI, 2026-12-05).

Why per thread and not per handle: a refusal at `mojolearn_member_new` has no handle yet, and a C caller
expects the errno / dlerror pattern (the text of the last failed call on this thread). Mojo has no
thread-local storage in its standard library, so the texts live in ONE process-wide slot keyed by the
thread's `pthread_self` word (core/operation_lock.mojo reads it the same way), under the slot's lock word.

Cost: only the REFUSAL path and the reader touch the slot (a lock, a scan of the threads that refused, one
String store); the success path of every function touches nothing here. The table holds at most
`CAPI_ERROR_THREADS` threads; past that, a new thread takes the entry a multiplicative hash of its thread word names
(an old thread's text is then lost, never another thread's text shown as its own: the entry's thread word is
rewritten with it).

The slot's name is the library's own (`MojolearnCapiLastErrorV1`): no Python image names it, so loading
this library beside one shares nothing through it. Serial by nature: one short critical section per
refusal; nothing to split.
"""
from std.ffi import external_call
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime CAPI_ERROR_THREADS = 256


struct CapiErrors(Defaultable, Movable):
    """Thread words and their last refusal texts (parallel lists), and the lock word."""
    var lock: List[Int64]
    var threads: List[Int]
    var texts: List[String]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.lock = List[Int64](length=1, fill=Int64(0))
        self.threads = List[Int]()
        self.texts = List[String]()


comptime CAPI_ERRORS = SharedSlot[CapiErrors, "MojolearnCapiLastErrorV1", 1]

# lane core9 (2026-12-09), THE DEFAULT EXCEPTION CLASS, ONCE. The old package raised ValueError for every refusal
# text that named no class (its error ladders: 216b2387dc bindings/classical_error_boundary_pack.mojo:38-89,
# family_python_error_pack.mojo, msel_common_door.mojo `_error_class`, and the estimator doors' `_backend.py` mapping;
# the TypeError default belonged only to the param / attribute doors, whose texts carry "TypeError: " already). So a
# refusal recorded for a C caller that does not START with one of these class words followed by ": " is recorded with
# "ValueError: " in front, here, for every language; the core's ~13,000 refusal sites without a word need no edit.
# The list is the words the adapters map (python_capi/mojolearn_capi/_runtime.py `_exception`: every builtin Exception
# subclass by name, NotFittedError, KeyError, UnsupportedModel, GradcheckError, CrossVendorMismatch; rust/mojolearn/src/
# runtime.rs ErrorKind; the other adapters read the word as given) plus the two the core raises for another library's
# class (LinAlgError, numpy's; HostIForestKernelError). A word outside it ("CausalLM: ...", CatBoost's "Error: ...") is
# part of the message, as the old package's ValueError carried it. Space-delimited: one `in` test on the refusal path.
comptime CAPI_CLASS_WORDS = (
    " ArithmeticError AssertionError AttributeError BlockingIOError BrokenPipeError BufferError BytesWarning"
    + " ChildProcessError ConnectionAbortedError ConnectionError ConnectionRefusedError ConnectionResetError"
    + " CrossVendorMismatch DeprecationWarning EOFError EncodingWarning EnvironmentError Exception ExceptionGroup"
    + " FileExistsError FileNotFoundError FloatingPointError FutureWarning GradcheckError HostIForestKernelError"
    + " IOError ImportError ImportWarning IndentationError IndexError InterruptedError IsADirectoryError KeyError"
    + " LinAlgError LookupError MemoryError ModuleNotFoundError NameError NotADirectoryError NotFittedError"
    + " NotImplementedError OSError OverflowError PendingDeprecationWarning PermissionError ProcessLookupError"
    + " PythonFinalizationError RecursionError ReferenceError ResourceWarning RuntimeError RuntimeWarning"
    + " StopAsyncIteration StopIteration SyntaxError SyntaxWarning SystemError TabError TimeoutError TypeError"
    + " UnboundLocalError UnicodeDecodeError UnicodeEncodeError UnicodeError UnicodeTranslateError UnicodeWarning"
    + " UnsupportedModel UserWarning ValueError Warning ZeroDivisionError "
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


def _thread_word() -> Int:
    return Int(external_call["pthread_self", UInt]())


def capi_error_set(var text: String):
    """Keep `text` as this thread's last refusal, with the default class word in front when it names none
    (capi_error_classed). Never raises (it runs on every refusal path)."""
    text = capi_error_classed(text^)
    try:
        var slot = CAPI_ERRORS.get_or_create_ptr()
        var me = _thread_word()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        var at = -1
        for i in range(len(slot[].threads)):  # small-loop(the threads that refused, at most CAPI_ERROR_THREADS)
            if slot[].threads[i] == me:
                at = i
                break
        if at < 0 and len(slot[].threads) < CAPI_ERROR_THREADS:
            slot[].threads.append(me)
            slot[].texts.append(text^)
        else:
            if at < 0:
                # lane leftovers-a (concurrency latent item): a thread word is an aligned address (pthread_t is a
                # pointer on macOS, a page-aligned TCB address on Linux), so `word % 256` was 0 for every thread and
                # each new thread past the table's size evicted entry 0 only. A multiplicative hash of the word's
                # bits spreads them over the whole table.
                at = Int((UInt64(me) * UInt64(0x9E3779B97F4A7C15)) >> 56) % CAPI_ERROR_THREADS
            slot[].threads[at] = me
            slot[].texts[at] = text^
        shared_slot_unlock(word)
    except:
        pass


def capi_error_get(buf: Int, cap: Int) -> Int:
    """This thread's last refusal text: its length in bytes (0: none); at most cap - 1 bytes and a NUL are
    copied to `buf` when buf != 0 and cap > 0. Never raises."""
    var length = 0
    if buf != 0 and cap > 0:
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)[0] = 0  # no text: an empty string
    try:
        var slot = CAPI_ERRORS.get_or_create_ptr()
        var me = _thread_word()
        var word = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].lock.unsafe_ptr())
        shared_slot_lock(word)
        for i in range(len(slot[].threads)):  # small-loop(the threads that refused, at most CAPI_ERROR_THREADS)
            if slot[].threads[i] == me:
                var bytes = slot[].texts[i].as_bytes()
                length = len(bytes)
                if buf != 0 and cap > 0:
                    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=buf)
                    var n = length if length < cap - 1 else cap - 1
                    for k in range(n):  # small-loop(the bytes of one error text, read after a refusal)
                        dst[k] = bytes[k]
                    dst[n] = 0
                break
        shared_slot_unlock(word)
    except:
        pass
    return length
