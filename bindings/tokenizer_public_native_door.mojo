# SPDX-License-Identifier: Apache-2.0
# Whole-operation tokenizer admission, orchestration and result conversion.
# Public wrappers connect once at import. No user iterator, scalar conversion,
# descriptor, path or buffer callback is used to admit product inputs.
#
# Every operation is UNPACK / RUN / PACK (audit of lane dw-neural-models,
# 2026-11-21). The fitted state is native (`BpeHandle`, `VocabHandle`,
# `TrainedVocabulary`); RUN is typed code of `tokenizer/` with no Python:
#   per call    bpe_encode / bpe_decode (bpe_encode_into, bpe_encode_batch_into,
#               bpe_check_ids, bpe_decode_seq_bytes), vocab_encode /
#               vocab_decode / vocab_pretokenize / vocab_cut (vocab_encode_ids,
#               vocab_decode_ids, pretokenize), gather_rows (core/lm_batch_run):
#               UNPACK copies the caller's text or ids into native lists once,
#               PACK boxes the ids or bytes.
#   training    trainer_train (bpe_train_fill), trained_render / trained_write
#               (render_ranks, render_tokenizer_json; the file is written here).
#   building    bpe_init / bpe_ranks / bpe_tokens / bpe_files / bpe_adopt,
#               vocab_init / vocab_spelled / vocab_json / vocab_pretrained,
#               trained_init / trainer_init / trained_tokenizer: UNPACK of a
#               caller's vocabulary definition (once per tokenizer), RUN builds
#               the rank table, PACK stores the handle and the public fields.
#   read-backs  bpe_fact / trained_fact / trainer_repr / vocab_fact /
#               vocab_pattern, the connects: UNPACK and PACK only.
# Not typed, stated: the opt-in fast provider arm of bpe_encode and
# trainer_train calls the fast binding's own entries (kept intact, undecided);
# NFC normalisation of a str for a tokenizer that declares it is CPython's
# unicodedata entry at UNPACK (a native NFC needs the Unicode composition
# tables in Mojo first).
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr, GILReleased
from bindings.py_c_entry import c_entry_args
from bindings.py_error_raise import native_error_raise, ERR_PENDING, ERR_TYPE, ERR_RUNTIME, ERR_FILE_NOT_FOUND
from std.ffi import c_int
from std.memory import unsafe_memcpy
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_class_admission_door import class_record, class_admit
from bindings.py_cpython_table import cpython_table
from bindings.cpython_utf8_unpack import cpython_utf8
from bindings.native_instance_item_pack import native_instance_item
from bindings.mode_metadata_native_door import _fields, _class_fields
from bindings.native_json_door import native_json_read, native_json_parse, native_path, native_path_exists
from bindings.neural_block_admission_door import neural_array_snapshot
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from core.device_route import DEVICE_CPU, DEVICE_GPU, DEVICE_INSTALL, device_cpu_fast, device_gpu_absent
from providers.python.device_route_boundary_door import device_unpack
from core.function_device import function_device_decide
from providers.python.borrowed_buffer_pyapi_unpack import admit_native_buffer_exporter, AdmittedBorrowedBuffer
from providers.python.autograd_program_arrays_pyapi_door import is_integer_input
from tokenizer.encoding import GPT2_ENDOFTEXT, GPT2_PAT_STR, BpeTokenizer, string_bytes
from tokenizer.impl.ranks import RankTable
from tokenizer.impl.byte_unicode import codepoint_to_byte
from tokenizer.impl.pretokenize import pretokenize_pattern
from tokenizer.impl.unicode_class import builtin_unicode_classes, UNICODE_VERSION_PINNED
from tokenizer.impl.vocab_build import MergeCheck, check_loose, table_from_tokens, ranks_text, unspell_error
from tokenizer.train.bpe_train import TrainedVocabulary, BPE_TRAINER_SABOTAGE
from tokenizer.train.emit import render_ranks, render_tokenizer_json
from tokenizer.vocab import VocabTokenizer
from core.sha256 import sha256_hex
from tokenizer.impl.tokenizer_host_shell_impl import (
    BpeHandle, BpeTrainedHandle, VocabHandle, _handle_from_table,
    bpe_handle_load, bpe_encode_into, bpe_encode_batch_into, bpe_check_ids,
    bpe_decode_seq_bytes, bpe_train_fill, trained_vocab_settle,
    tokenizer_append_bytes, vocab_check_pairs, vocab_encode_ids, vocab_decode_ids, vocab_ids_sabotage,
    vocab_fingerprint_hex, SpelledVocab, SpelledMerges, SPELLED_OK,
    SPELLED_BAD_ID, SPELLED_NOT_STR, SPELLED_RAISED, SPELLED_NOT_PAIR,
    SPELLED_NOT_LEVEL, spelled_vocab_tokens, spelled_merges_text, spelled_merges_list,
)
from core.lm_batch_run import lm_gather_rows
from core.shared_slot import SharedSlot
from core.entry_table import EntryRef, entry_ref_call, entry_ref_unresolved
from core.tokenizer_gpu_entry_table import TOK_GPU_OP_VOCAB_CUT, TOK_GPU_OP_VOCAB_DECODE, TOK_GPU_OP_VOCAB_ENCODE, TOK_GPU_OP_VOCAB_LOAD
from core.tokenizer_gpu_entry_table import (
    TOK_GPU_OP_BPE_LOAD, TOK_GPU_OP_BPE_ENCODE, TOK_GPU_OP_BPE_DECODE, TOK_GPU_OP_BPE_FREE, TOK_GPU_OP_BPE_TRAIN,
    TOK_GPU_OP_BPE_TRAINED_SIZES, TOK_GPU_OP_BPE_TRAINED_COPY, TOK_GPU_OP_BPE_TRAINED_FREE,
)
from bindings.tokenizer_gpu_connect_unpack import tokenizer_gpu_entry_connect, tokenizer_gpu_connection, TOKENIZER_GPU_PENDING


struct TokenizerPublicConnection(Defaultable, Movable):
    var vocab: PythonObject
    var bpe: PythonObject
    var error_handlers: PythonObject
    var error_lookup: PythonObject
    # Exact builtin iterator types and the fixed state-field names, captured
    # once per process instead of rebuilt (iterator allocations, list appends)
    # on every call and every batch row.
    var list_iter: PythonObject
    var tuple_iter: PythonObject
    var range_iter: PythonObject
    var reversed_iter: PythonObject
    var owner_names: PythonObject
    # The state-field names the per-call operations read, as str objects held
    # for the process (each was a new str built on every call).
    var k_handle: PythonObject
    var k_fast: PythonObject
    var k_normalizer: PythonObject
    var k_bos_ids: PythonObject
    var k_eos_ids: PythonObject
    # `models.Tokenizer(device="gpu")` (lane vdf2-tokmodel): the GPU tokenizer image's entry,
    # resolved ONCE at connect_vocab, or the words device='gpu' is refused with.
    var vocab_gpu_entry: EntryRef
    var vocab_gpu_refusal: String
    # `BpeTokenizer(device="gpu")` / `BpeVocabularyTrainer(device="gpu")` (lane FW-LM2 wave 6): the same
    # GPU tokenizer image's entry, resolved ONCE at the first device='gpu' construction from the BPE
    # context's connection holder ([8]), or the words device='gpu' is refused with.
    var bpe_gpu_entry: EntryRef
    var bpe_gpu_refusal: String

    def __init__(out self):
        self.vocab = PythonObject(None)
        self.bpe = PythonObject(None)
        self.error_handlers = PythonObject(None)
        self.error_lookup = PythonObject(None)
        self.list_iter = PythonObject(None)
        self.tuple_iter = PythonObject(None)
        self.range_iter = PythonObject(None)
        self.reversed_iter = PythonObject(None)
        self.owner_names = PythonObject(None)
        self.k_handle = PythonObject(None)
        self.k_fast = PythonObject(None)
        self.k_normalizer = PythonObject(None)
        self.k_bos_ids = PythonObject(None)
        self.k_eos_ids = PythonObject(None)
        self.vocab_gpu_entry = entry_ref_unresolved()
        self.vocab_gpu_refusal = String("RuntimeError: tokenizer requires its import-time native connection")
        self.bpe_gpu_entry = entry_ref_unresolved()
        self.bpe_gpu_refusal = String("RuntimeError: BPE tokenizer requires its import-time native connection")


comptime TOKENIZER_PUBLIC_CONNECTION = SharedSlot[TokenizerPublicConnection, "MojolearnTokenizerPublicConnectionV2"]


comptime _K_HANDLE = 0
comptime _K_FAST = 1
comptime _K_NORMALIZER = 2
comptime _K_BOS_IDS = 3
comptime _K_EOS_IDS = 4


def _key(which: Int) raises -> PythonObject:
    """UNPACK: one held state-field name of the per-call operations."""
    var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
    if state[].k_handle is None:
        state[].k_fast = PythonObject("_fast")
        state[].k_normalizer = PythonObject("normalizer")
        state[].k_bos_ids = PythonObject("bos_ids")
        state[].k_eos_ids = PythonObject("eos_ids")
        state[].k_handle = PythonObject("_handle")
    if which == _K_HANDLE:
        return state[].k_handle
    if which == _K_FAST:
        return state[].k_fast
    if which == _K_NORMALIZER:
        return state[].k_normalizer
    if which == _K_BOS_IDS:
        return state[].k_bos_ids
    return state[].k_eos_ids


def _vocab_context() raises -> PythonObject:
    var context = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()[].vocab
    if context is None:
        raise Error("RuntimeError: tokenizer requires its import-time native connection")
    return context


def _bpe_context() raises -> PythonObject:
    var context = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()[].bpe
    if context is None:
        raise Error("RuntimeError: BPE tokenizer requires its import-time native connection")
    return context


def _connect_iterator_types() raises:
    var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
    if state[].list_iter is not None:
        return
    var bi = native_loaded_module("builtins")
    state[].tuple_iter = py_type(py_call(bi.iter, Python.tuple()))
    state[].range_iter = py_type(py_call(bi.iter, py_call(bi.range, 0)))
    state[].reversed_iter = py_type(py_call(bi.reversed, Python.list()))
    state[].list_iter = py_type(py_call(bi.iter, Python.list()))


def _builtin_iterator(kind: PythonObject, with_reversed: Bool) raises -> Bool:
    # Exact builtin list/tuple/range (and optionally reversed-list) iterators.
    _connect_iterator_types()
    var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
    if kind is state[].list_iter or kind is state[].tuple_iter or kind is state[].range_iter:
        return True
    return with_reversed and kind is state[].reversed_iter


def _owner_names() raises -> PythonObject:
    var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
    if state[].owner_names is None:
        var names = Python.list()
        for name in [String("_handle"), String("_m"), String("_source"), String("_n_vocab"), String("_n_ranks"), String("_identity"), String("_max_token_bytes"), String("_fast"), String("_gpu"), String("_device"), String("device"), String("tokens"), String("merges"), String("stats"), String("vocab_size"), String("min_frequency"), String("backend"), String("pattern"), String("normalizer"), String("source"), String("added"), String("_added_by_id"), String("bos_ids"), String("eos_ids"), String("bos_token_id"), String("eos_token_id")]:  # driver-loop: over the fixed tokenizer state field names, once per process
            _ = py_call(names.append, PythonObject(name))
        state[].owner_names = py_call(builtin_types()[].t_tuple, names)
    return state[].owner_names


def _int(value: PythonObject, name: String) raises -> Int:
    if py_type(value) is not builtin_types()[].t_int:
        raise Error("TypeError: tokenizer " + name + " requires an exact int; Python scalar callbacks are unsupported")
    return Int(py=value)


def _bool(value: PythonObject, name: String) raises -> Bool:
    if py_type(value) is not builtin_types()[].t_bool:
        raise Error("TypeError: tokenizer " + name + " must be a bool, got " + _type_name(value))
    return Bool(py=value)


def _str(value: PythonObject, name: String) raises -> String:
    if py_type(value) is not builtin_types()[].t_str:
        raise Error("TypeError: tokenizer " + name + " requires an exact str")
    return String(py=value)


def _type_name(value: PythonObject) raises -> String:
    var bi = builtin_types()
    return String(py_call(bi[].t_type.__dict__["__name__"].__get__, py_type(value)))


def _sequence(value: PythonObject, name: String) raises:
    var bi = builtin_types()
    if py_type(value) is not bi[].t_list and py_type(value) is not bi[].t_tuple:
        raise Error("TypeError: tokenizer " + name + " requires a list or tuple; materialize Python iterators before the call")


def _documents(value: PythonObject, name: String) raises -> PythonObject:
    var bi = builtin_types()
    var kind = py_type(value)
    if kind is bi[].t_list or kind is bi[].t_tuple:
        return value
    # Exact builtin iterators walk native container storage; a user iterator,
    # generator, list subclass or __length_hint__ override is never admitted.
    if _builtin_iterator(kind, True):
        return py_call(bi[].t_list, value)
    if name == "encode_batch":
        raise Error("TypeError: encode_batch takes a sequence of documents, got " + _type_name(value) + "; use native containers")
    if name == "decode_bytes_batch":
        raise Error("TypeError: decode_bytes_batch takes a sequence of id sequences, got " + _type_name(value) + "; use native containers")
    if name == "tokens":
        raise Error("TypeError: tokens must be a sequence of bytes; use native containers")
    raise Error("TypeError: " + name + " requires native containers; materialize Python iterators before the call")


def _dictionary(value: PythonObject) raises:
    var bi = builtin_types()
    if py_type(value) is not bi[].t_dict:
        raise Error("TypeError: tokenizer metadata requires an exact dictionary")
    var keys = py_call(bi[].t_list, value.keys())
    for i in range(len(keys)):  # driver-loop: over admitted metadata dictionary key names
        _ = _str(keys[i], "dictionary key")


def _plain(value: PythonObject, depth: Int = 0) raises:
    # Validate the complete JSON/configuration tree before any lookup,
    # formatting, truth conversion or equality can invoke caller code.
    if depth > 1000:
        raise Error("ValueError: tokenizer metadata nesting limit exceeded")
    var bi = builtin_types()
    var kind = py_type(value)
    if value is None or kind is bi[].t_str or kind is bi[].t_int or kind is bi[].t_float or kind is bi[].t_bool:
        return
    if kind is bi[].t_dict:
        _dictionary(value)
        var values = py_call(bi[].t_list, value.values())
        for i in range(len(values)):  # driver-loop: over native JSON configuration members before conversion
            _plain(values[i], depth + 1)
        return
    _sequence(value, "metadata")
    for i in range(len(value)):  # driver-loop: over native JSON configuration members before conversion
        _plain(value[i], depth + 1)


comptime _OWNER_CLASS_SLOT = "tokenizer_owner_class_v1"


def _owner(value: PythonObject, cls: PythonObject) raises -> PythonObject:
    var bi = native_loaded_module("builtins")
    if py_type(cls) is not bi.type or py_type(value) is not cls:
        raise Error("TypeError: tokenizer requires its connected class; Python subclass protocols are unsupported")
    # The class-level checks (ancestry, attribute hooks, descriptors on the
    # fixed state names) are kept per class under the type-watcher record:
    # any change to the class bumps its epoch and forces them again. The
    # instance field names are still checked on every call.
    var mods = NativeModules()
    var class_admitted = class_record(mods, _OWNER_CLASS_SLOT, cls) is not None
    var namespace = _class_fields(mods, cls)
    if not class_admitted:
        var bases = py_call(bi.type.__dict__["__bases__"].__get__, cls)
        if len(bases) != 1 or bases[0] is not bi.object:
            raise Error("TypeError: tokenizer class ancestry changed after connection")
        if py_contains(namespace, "__getattribute__") or py_contains(namespace, "__getattr__") or py_contains(namespace, "__setattr__"):
            raise Error("TypeError: tokenizer attribute hooks are unsupported")
    # _fields checks a replaced __dict__ descriptor BEFORE storage access.
    var fields = _fields(value)
    var names = py_call(bi.list, fields.keys())
    var fixed = _owner_names()
    for group in range(1 if class_admitted else 2):  # small-loop(instance field names, then the fixed state field names)
        var group_names = names if group == 0 else fixed
        for i in range(len(group_names)):  # driver-loop: over native class and instance field metadata before access
            if py_contains(namespace, group_names[i]):
                var descriptor = namespace[group_names[i]]
                var slots = _class_fields(py_type(descriptor))
                if py_contains(slots, "__get__") or py_contains(slots, "__set__"):
                    raise Error("TypeError: tokenizer state field was replaced by a descriptor")
    if not class_admitted:
        class_admit(mods, _OWNER_CLASS_SLOT, cls, PythonObject(True))
    return fields


def _new(cls: PythonObject) raises -> PythonObject:
    var bi = native_loaded_module("builtins")
    if py_type(cls) is not bi.type:
        raise Error("TypeError: tokenizer class requires an ordinary connected type")
    return py_call(bi.object.__new__, cls)


def _native(entry: PythonObject) raises:
    if py_type(entry) is not py_type(native_loaded_module("builtins").len):
        raise Error("TypeError: tokenizer provider entry must be native")


def _connect_error_handlers() raises:
    var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
    if state[].error_handlers is not None:
        return
    var codecs = native_loaded_module("_codecs")
    var lookup = codecs.lookup_error
    _native(lookup)
    if lookup.__self__ is not codecs or _str(lookup.__name__, "codec lookup name") != "lookup_error":
        raise Error("TypeError: tokenizer connection requires the canonical native codec error lookup")
    var names = Python.tuple("strict", "ignore", "replace", "backslashreplace", "surrogateescape", "surrogatepass")
    var canonical = Python.tuple("strict_errors", "ignore_errors", "replace_errors", "backslashreplace_errors", "surrogateescape", "surrogatepass")
    var handlers = Python.dict()
    for i in range(len(names)):  # driver-loop: over canonical CPython UTF-8 error policies
        var entry = py_call(lookup, names[i])
        _native(entry)
        # A builtin such as print can still invoke Python hooks. Admit the
        # canonical unbound CPython handlers before retaining their identities;
        # exact builtin metadata reads cannot dispatch a Python descriptor.
        if (entry.__self__ is not None or entry.__module__ is not None
                or _str(entry.__name__, "codec handler name") != String(canonical[i])):
            raise Error("TypeError: tokenizer connection requires canonical builtin UTF-8 error handlers")
        py_setitem(handlers, names[i], entry)
    state[].error_lookup = lookup
    state[].error_handlers = handlers


def _bytes(value: PythonObject, allow_text: Bool = True, name: String = "text") raises -> List[UInt8]:
    var result = List[UInt8]()
    _ = _bytes_append(value, result, allow_text, name)
    return result^


def _bytes_append(value: PythonObject, mut arena: List[UInt8], allow_text: Bool = True, name: String = "text", index: Int = -1) raises -> Int:
    # `index` >= 0 labels a batch document ("document <index>"); the label is
    # built only when the input is refused, never on the success path.
    # One copy from the admitted buffer straight to the end of `arena`
    # (formerly a temporary List, then a byte-by-byte append). Returns the
    # number of bytes appended.
    var raw = value
    if py_type(raw) is builtin_types()[].t_str:
        if not allow_text:
            raise Error("TypeError: encode_bytes takes bytes; use encode for str")
        # Exact str uses CPython's native UTF-8 conversion, with no overridable
        # encode attribute or arbitrary codec name. PyUnicode_AsUTF8AndSize
        # exposes the str's own UTF-8 storage (owned by the str, valid while
        # `value` lives), so the bytes go straight into the arena: no
        # intermediate bytes object, no buffer pin, one entry resolved per
        # process instead of a by-name lookup per document.
        # cpython_utf8: the size through a volatile slot (lane sr-gbdt)
        var text_size = Int(0)
        var text_address = cpython_utf8(cpython_table(), raw._obj_ptr, text_size)
        if text_address == 0:
            var failure = stash_python_error()
            raise failure^
        var text_start = len(arena)
        arena.resize(text_start + text_size, 0)
        unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(arena.unsafe_ptr()) + text_start),
            src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=text_address), count=text_size)
        _ = value
        return text_size
    try:
        admit_native_buffer_exporter(raw)
    except:
        var label = name + " " + String(index) if index >= 0 else name
        raise Error("TypeError: " + label + " must be str or bytes-like, got " + _type_name(raw) + "; use exact native buffers without Python hooks")
    var pin = AdmittedBorrowedBuffer(raw)
    var count = pin.layout.value().count * pin.layout.value().itemsize
    var start = len(arena)
    arena.resize(start + count, 0)
    try:
        pin.layout.value().copy_to(Int(arena.unsafe_ptr()) + start)
    except error:
        pin.release()
        arena.resize(start, 0)
        raise error
    pin.release()
    _ = raw
    return count


def _py_bytes_at(address: Int, count: Int) raises -> PythonObject:
    # A bytes object straight from native storage (no temporary List).
    ref cpy = Python().cpython()
    var raw = cpython_table()[].PyBytes_FromStringAndSize(address, count)
    if not raw:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=raw)


def _py_bytes(values: List[UInt8]) raises -> PythonObject:
    ref cpy = Python().cpython()
    var raw = cpython_table()[].PyBytes_FromStringAndSize(Int(values.unsafe_ptr()), len(values))
    _ = values
    if not raw:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=raw)


def _tokenizer_result_list(size: Int) raises -> PythonObject:
    # Private, initially NULL-filled result storage; never publish or use a
    # Python protocol until every slot is set. PythonObject owns the list
    # immediately, so failure decrefs its initialized items and safely skips
    # unset slots through CPython's supported list destructor.
    ref cpy = Python().cpython()
    var raw = cpython_table()[].PyList_New(size)
    if not raw:
        raise cpy.unsafe_get_error()
    return PythonObject(from_owned=raw)


def _py_int_list(values: List[Int]) raises -> PythonObject:
    var out = _tokenizer_result_list(len(values))
    ref cpy = Python().cpython()
    var table = cpython_table()
    for i in range(len(values)):  # cpu-route: publish completed native token ids as Python integers
        var item = table[].PyLong_FromLongLong(Int64(values[i]))
        if not item:
            raise cpy.unsafe_get_error()
        # SetItem steals this new reference on both success and failure.
        if table[].PyList_SetItem(out._obj_ptr, i, item) != 0:
            raise cpy.unsafe_get_error()
    _ = values
    return out


def _ids(var value: PythonObject) raises -> List[Int]:
    var bi = builtin_types()
    var result = List[Int]()
    var kind = py_type(value)
    if _builtin_iterator(kind, False):
        value = py_call(bi[].t_list, value)
    var list_type = bi[].t_list
    var tuple_type = bi[].t_tuple
    if py_type(value) is list_type or py_type(value) is tuple_type:
        var int_type = bi[].t_int
        var bool_type = bi[].t_bool
        var n = len(value)
        result.reserve(n)
        # Items are read straight from the exact list/tuple storage through
        # entries resolved once per process (no boxed index, no generic
        # getitem); exact ints convert with PyLong_AsLongLong.
        var shared = cpython_table()
        var is_list = py_type(value) is list_type
        ref cpy = Python().cpython()
        for i in range(n):  # api-bound-loop: over the items of a Python list/tuple of ids (public type: sequence of int); one C-API read per id, no Python frame; integer arrays take the one-buffer path below
            var raw_item = shared[].PyList_GetItem(value._obj_ptr, i) if is_list else shared[].PyTuple_GetItem(value._obj_ptr, i)
            if not raw_item:
                # A list shortened by a NumPy scalar hook below.
                raise cpy.unsafe_get_error()
            var item = PythonObject(from_borrowed=raw_item)
            var item_type = py_type(item)
            # Exact int converts natively with no callback; only other
            # admitted integer scalars (NumPy) go through int().
            if item_type is int_type:
                var word = shared[].PyLong_AsLongLong(raw_item)
                if word == -1 and cpython_table()[].PyErr_Occurred():
                    raise cpy.unsafe_get_error()
                result.append(Int(word))
                continue
            if item_type is bool_type:
                raise Error("TypeError: ids must be int, not bool, at position " + String(i))
            if not is_integer_input(item):
                raise Error("TypeError: ids must be int, got " + _type_name(item) + " at position " + String(i))
            result.append(Int(py=py_call(int_type, item)))
        return result^
    # Ordinary integer array/memoryview/ndarray inputs retain their native
    # buffer semantics. Metadata and owner are captured once, before reading.
    if py_type(value) is bi[].t_str or py_type(value) is bi[].t_bytes or py_type(value) is bi[].t_bytearray:
        raise Error("TypeError: ids must be a sequence of int, got " + _type_name(value))
    try:
        admit_native_buffer_exporter(value)
    except:
        raise Error("TypeError: ids must be a sequence of int, got " + _type_name(value) + "; use native integer buffers")
    var pin = AdmittedBorrowedBuffer(value)
    try:
        var layout = pin.layout.value().copy()
        if len(layout.shape) != 1:
            raise Error("TypeError: tokenizer ids require a one-dimensional integer buffer")
        var format = pin.format
        var big_endian = format.startswith(">") or format.startswith("!")
        if format.startswith("@") or format.startswith("=") or format.startswith("<") or big_endian:
            var stripped = String(format[byte=1:])
            format = stripped^
        if format != "b" and format != "B" and format != "h" and format != "H" and format != "i" and format != "I" and format != "l" and format != "L" and format != "q" and format != "Q" and format != "n" and format != "N":
            raise Error("TypeError: tokenizer ids require a native integer buffer")
        var packed = List[UInt8](length=layout.count * layout.itemsize, fill=0)
        layout.copy_to(Int(packed.unsafe_ptr()))
        # Typed Mojo decode of the one packed copy: the result is sized once
        # and filled by index (no CPython call, no per-element growth).
        result = List[Int](length=layout.count, fill=0)
        for i in range(layout.count):  # typed Mojo over the admitted buffer: no CPython call per element
            var bits = UInt64(0)
            if layout.itemsize != 1 and layout.itemsize != 2 and layout.itemsize != 4 and layout.itemsize != 8:
                raise Error("TypeError: tokenizer integer buffer is wider than 64 bits")
            for byte in range(layout.itemsize):  # cpu-route: capture admitted native integer input storage without scalar callbacks
                var source = layout.itemsize - 1 - byte if big_endian else byte
                bits |= UInt64(packed[i * layout.itemsize + source]) << UInt64(8 * byte)
            var signed = format == "b" or format == "h" or format == "i" or format == "l" or format == "q" or format == "n"
            if signed and layout.itemsize < 8 and (bits & (UInt64(1) << UInt64(layout.itemsize * 8 - 1))) != 0:
                bits |= UInt64(0xffffffffffffffff) << UInt64(layout.itemsize * 8)
            if not signed and bits > UInt64(9223372036854775807):
                raise Error("ValueError: tokenizer id exceeds the supported integer range")
            result[i] = Int(bits)
    except error:
        pin.release()
        raise error
    pin.release()
    return result^


struct TokenizerUtf8Policy(Movable):
    var name: String
    var expected: PythonObject

    def __init__(out self, errors: PythonObject) raises:
        self.name = _str(errors, "errors")
        var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
        var handlers = state[].error_handlers
        if handlers is None or state[].error_lookup is None:
            raise Error("RuntimeError: tokenizer UTF-8 handlers require their import-time connection")
        self.expected = py_get(handlers, errors)
        if self.expected is None:
            raise Error("ValueError: tokenizer decode requires a builtin UTF-8 error policy")

    def decode(mut self, address: Int, count: Int) raises -> PythonObject:
        ref cpy = Python().cpython()
        var name = self.name.as_c_string_slice()
        # Retain immutable policy admission across the batch, but check the
        # live registry immediately before EVERY decode: admission/allocation
        # between rows must not conceal register_error replacing a handler.
        var found = cpython_table()[].PyCodec_LookupError(Int(name.unsafe_ptr()))
        if not found:
            var failure = stash_python_error()
            raise failure^
        var entry = PythonObject(from_owned=found)
        if entry is not self.expected:
            raise Error("ValueError: tokenizer decode requires its canonical builtin UTF-8 error policy")
        # Only admitted builtin policies reach CPython's native UTF-8 codec.
        # There is no bound bytes.decode object, argument tuple, or codec-name
        # dispatch. The caller retains/pins the byte storage with the GIL held.
        # A zero-length native List may expose a null address. Supply a valid
        # byte pointer even for empty input, without reading or copying data.
        var empty_byte = UInt8(0)
        var source = Int(Pointer(to=empty_byte)) if count == 0 else address
        var result = cpython_table()[].PyUnicode_DecodeUTF8(
            source, count, Int(name.unsafe_ptr()))
        _ = entry
        if not result:
            var failure = stash_python_error()
            raise failure^
        return PythonObject(from_owned=result)


def tokenizer_decode_utf8(raw: PythonObject, errors: PythonObject) raises -> PythonObject:
    var bi = builtin_types()
    if py_type(raw) is not bi[].t_bytes and py_type(raw) is not bi[].t_bytearray:
        raise Error("TypeError: tokenizer UTF-8 decoding requires exact native bytes")
    var policy = TokenizerUtf8Policy(errors)
    # Preserve bytearray export pinning across native decoding and exception
    # creation; exact type admission above excludes arbitrary buffer hooks.
    var pin = AdmittedBorrowedBuffer(raw)
    try:
        return policy.decode(pin.layout.value().address, pin.layout.value().count)
    finally:
        pin.release()


def _path(value: PythonObject) raises -> PythonObject:
    var path = native_path(value)
    if not String(path).startswith("/"):
        var getcwd = native_loaded_module("os").getcwd
        _native(getcwd)
        path = py_call(getcwd) + PythonObject("/") + path
    return path


def _identity(text: String, ranks: Int) raises -> PythonObject:
    var result = Python.dict()
    py_setitem(result, "schema", PythonObject("mojolearn.bpe-vocabulary.v1"))
    py_setitem(result, "sha256", PythonObject(sha256_hex(string_bytes(text))))
    py_setitem(result, "n_ranks", PythonObject(ranks))
    py_setitem(result, "n_vocab", PythonObject(ranks + 1))
    py_setitem(result, "endoftext_id", PythonObject(ranks))
    return result


def _pack_tokens(tokens: PythonObject, mut arena: List[UInt8], mut lengths: List[Int]) raises:
    var values = _documents(tokens, "tokens")
    for i in range(len(values)):  # driver-loop: over vocabulary entries (the tokenizer model definition, read once at load; bounded by vocabulary size, not by input data)
        lengths.append(_bytes_append(values[i], arena, False))


def _fast_selected(context: PythonObject) raises -> Bool:
    # Import connects available providers; native execution captures the
    # mutable process default at the same boundary as the former Python
    # selector. A later set_numeric_mode therefore retains its semantics.
    var backend = context[6]
    _dictionary(backend)
    var selected = _str(native_instance_item(backend, PythonObject("_DEFAULT_MODE")), "default numeric mode")
    if selected != "identical" and selected != "fast":
        raise Error("ValueError: tokenizer numeric mode must be identical or fast")
    return selected == "fast"


def _tokenizer_device(value: PythonObject, context: PythonObject) raises -> Int:
    """The admitted `device` of one tokenizer construction, read once
    (core/function_device.mojo's rule; the GPU implementation is the
    `_mojolearn_x_tokenizer` binding):

    * None keeps today's numeric_mode choice exactly (one identity compare;
      nothing else is read);
    * 'cpu' runs the host identical code; while numeric_mode is 'fast' it is
      refused in the estimators' `device_cpu_fast` words;
    * 'gpu' runs the GPU tokenizer (`_mojolearn_x_tokenizer`,
      tokenizer/gpu/bpe_gpu.mojo: the same ids, and for the trainer the same
      vocabulary, as the host column) for every operation, in either numeric
      mode. It is refused in the estimators' `device_gpu_absent` words on a
      CPU-only installation and in the binding's own connection words where
      it is not installed. The host code never runs in its place."""
    var request = device_unpack(value, native_loaded_module("builtins"))
    if request == DEVICE_INSTALL:
        return request
    if request == DEVICE_CPU:
        if _fast_selected(context):
            device_cpu_fast()
        return request
    var record = py_get(context[6], PythonObject("_CPU_ONLY"))
    if record is not None:
        device_gpu_absent()
    var gpu = tokenizer_gpu_connection(context[8])
    if py_type(gpu[0]) is builtin_types()[].t_str:
        raise Error(String(gpu[0]))
    _bpe_gpu_ready(context)
    return request


def _bpe_gpu_ready(context: PythonObject) raises:
    """The BpeTokenizer / BpeVocabularyTrainer GPU entry (core/tokenizer_gpu_entry_table.mojo
    TOK_GPU_OP_BPE_*), resolved at the first device='gpu' construction from the BPE context's GPU
    tokenizer holder ([8]; `tokenizer_gpu_connection`), once; then the words device='gpu' is
    refused with, if any (lane FW-LM2 wave 6; the form of `_vocab_gpu_ready`). Later calls: one
    string compare."""
    var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
    if state[].bpe_gpu_refusal == TOKENIZER_GPU_PENDING:
        state[].bpe_gpu_refusal = tokenizer_gpu_entry_connect(tokenizer_gpu_connection(context[8]),
                                                              state[].bpe_gpu_entry)
    if state[].bpe_gpu_refusal.byte_length() != 0:
        raise Error(state[].bpe_gpu_refusal)


def _bpe_gpu_load(entry: EntryRef, text: String) raises -> Int:
    """device='gpu': the canonical rank text handed by address to the GPU tokenizer image
    (TOK_GPU_OP_BPE_LOAD, the GIL released, as `bpe_gpu_load` released it around the parse and the
    upload): parsed and uploaded ONCE. Its handle word is the result."""
    var addresses: Array[Int, 1] = [Int(text.unsafe_ptr())]
    var ints: Array[Int, 1] = [text.byte_length()]
    var floats: Array[Float64, 0] = []
    var handle: Int
    var py = Python()
    with GILReleased(py):
        handle = entry_ref_call(entry, TOK_GPU_OP_BPE_LOAD, addresses, ints, floats)
    _ = text.byte_length()  # the text is read by address inside the call above
    if handle == 0:
        raise Error("RuntimeError: tokenizer (gpu): the device table was not created")
    return handle


def _bpe_gpu_encode(handle: BpeHandle, text: List[UInt8], lengths: List[Int64], ids: List[Int32],
                    counts: List[Int64], allow: Bool) raises -> Int:
    """device='gpu' encode_batch (TOK_GPU_OP_BPE_ENCODE, the GIL released): the text uploaded once,
    ids and counts read back once (tokenizer/gpu/bpe_gpu.mojo). Returns the id total."""
    var addresses: Array[Int, 5] = [handle.gpu_table, Int(text.unsafe_ptr()), Int(lengths.unsafe_ptr()),
                                    Int(ids.unsafe_ptr()), Int(counts.unsafe_ptr())]
    var ints: Array[Int, 4] = [len(lengths), len(text), len(text), 1 if allow else 0]
    var floats: Array[Float64, 0] = []
    var total: Int
    var py = Python()
    with GILReleased(py):
        total = entry_ref_call(handle.gpu_entry, TOK_GPU_OP_BPE_ENCODE, addresses, ints, floats)
    _ = len(text)
    _ = len(lengths)
    _ = len(ids)
    _ = len(counts)
    return total


def _cut_device(value: PythonObject, context: PythonObject) raises -> Int:
    """The admitted `device` of one `mojolearn.models.tokenizer.pretokenize` call, read once
    (core/function_device.mojo `function_device_decide`, the ONE rule of a public function; the
    function has both sides: the host cut here, the GPU cut through the GPU tokenizer image's
    native entry, TOK_GPU_OP_VOCAB_CUT). Returns DEVICE_GPU only where the GPU cut runs; None and
    'cpu' run the host cut (the CPU column, today's route), 'gpu' on a CPU-only installation is
    refused in the estimators' words, and where the image's entry did not resolve at connect_vocab
    in those words (the one refusal `_vocab_device` raises). `context` is the vocab context: [5]
    the backend's fields."""
    var request = device_unpack(value, native_loaded_module("builtins"))
    if request == DEVICE_INSTALL:
        return request
    var cpu_only = py_get(context[5], PythonObject("_CPU_ONLY")) is not None
    var decided = function_device_decide(request, cpu_only, True, True, "mojolearn.models.tokenizer.pretokenize")
    if decided.request != DEVICE_GPU:
        return DEVICE_CPU
    _vocab_gpu_ready()
    return DEVICE_GPU


def _vocab_gpu_ready() raises:
    """The `models.Tokenizer` / `pretokenize` GPU entry, resolved at the first device='gpu' call from
    the vocab context's GPU tokenizer holder ([6]; `tokenizer_gpu_connection`), once; then the words
    device='gpu' is refused with, if any (lane gs-fix-2: resolved at connect_vocab, so at import)."""
    var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
    if state[].vocab_gpu_refusal == TOKENIZER_GPU_PENDING:
        var context = state[].vocab
        state[].vocab_gpu_refusal = tokenizer_gpu_entry_connect(tokenizer_gpu_connection(context[6]),
                                                                state[].vocab_gpu_entry)
    if state[].vocab_gpu_refusal.byte_length() != 0:
        raise Error(state[].vocab_gpu_refusal)


def _vocab_device(value: PythonObject, context: PythonObject) raises -> Int:
    """The admitted `device` of one `mojolearn.models.Tokenizer` construction (the constructor and
    `from_pretrained`), read once before any file or table is read (lane vdf2-tokmodel). The
    estimators' meaning through the ONE rule (core/function_device.mojo `function_device_decide`;
    both sides exist): None keeps today's host route (one identity compare), 'cpu' runs the host
    tokenizer, 'gpu' runs encode and decode in the GPU tokenizer image (tokenizer/gpu/vocab_gpu.mojo,
    the same ids as the host column). 'gpu' on a CPU-only installation is refused in the
    estimators' words, and where the GPU image's entry did not resolve at connection, in those
    words. Returns DEVICE_INSTALL, DEVICE_CPU or DEVICE_GPU."""
    var request = device_unpack(value, native_loaded_module("builtins"))
    if request == DEVICE_INSTALL:
        return request
    var cpu_only = py_get(context[5], PythonObject("_CPU_ONLY")) is not None
    var decided = function_device_decide(request, cpu_only, True, True, "mojolearn.models.Tokenizer")
    if decided.request != DEVICE_GPU:
        return DEVICE_CPU
    _vocab_gpu_ready()
    return DEVICE_GPU


def _cut_gpu(bytes: List[UInt8], pattern: Int) raises -> PythonObject:
    """RUN of the GPU cut (lane vdl-pretok): the UNPACKed bytes handed by address to the GPU
    tokenizer image's native entry (TOK_GPU_OP_VOCAB_CUT, resolved once at connect_vocab, the GIL
    released; tokenizer/gpu/pretokenize_gpu.mojo `pretokenize_gpu_into`): the data uploaded once
    and the boundaries read back once inside the entry. No Python object crosses; this door only
    publishes the offsets (PACK)."""
    var entry = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()[].vocab_gpu_entry
    var n = len(bytes)
    var bounds = List[Int64](length=n + 1, fill=Int64(0))
    var addresses: Array[Int, 2] = [Int(bytes.unsafe_ptr()), Int(bounds.unsafe_ptr())]
    var ints: Array[Int, 2] = [n, pattern]
    var floats: Array[Float64, 0] = []
    var count: Int
    var py = Python()
    with GILReleased(py):
        count = entry_ref_call(entry, TOK_GPU_OP_VOCAB_CUT, addresses, ints, floats)
    if count < 1 or count > n + 1:
        raise Error("RuntimeError: the GPU pre-tokenizer returned " + String(count) + " boundaries")
    var offsets = List[Int](capacity=count)
    for i in range(count):  # cpu-route: the m + 1 finished boundaries, converted for publication
        offsets.append(Int(bounds[i]))
    _ = len(bytes)
    _ = len(bounds)
    return _py_int_list(offsets)


def _bpe_adopt(tokenizer: PythonObject, handle: PythonObject, source: PythonObject, context: PythonObject,
               device: Int) raises -> PythonObject:
    var fields = _owner(tokenizer, context[0])
    _ = _str(source, "source")
    var owner = handle.downcast_value_ptr[BpeHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    var text = ranks_text(owner[].tok.value().ranks)
    var count = owner[].tok.value().n_vocab()
    # device='gpu': the tables go to the device ONCE, here (the GPU binding's
    # `bpe_gpu_load` of the same canonical rank text); every operation then
    # routes on the handle flag it already downcasts: no added lookup per call.
    owner[].gpu_only = device == DEVICE_GPU
    # TOK_GPU_OP_BPE_LOAD (lane FW-LM2 wave 6; was the by-name `bpe_gpu_load` with a Python str, its
    # handle object kept in the tokenizer's `_gpu` field): the device tables live on the handle,
    # released with it (`BpeHandle.__del__`), or here when the handle is adopted again (where the
    # replaced `_gpu` object was dropped).
    var former = owner[].gpu_table
    var former_entry = owner[].gpu_entry
    owner[].gpu_table = 0
    if device == DEVICE_GPU:
        _bpe_gpu_ready(context)
        var entry = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()[].bpe_gpu_entry
        owner[].gpu_table = _bpe_gpu_load(entry, text)
        owner[].gpu_entry = entry
    if former != 0:
        var addresses: Array[Int, 1] = [former]
        var ints: Array[Int, 0] = []
        var floats: Array[Float64, 0] = []
        _ = entry_ref_call(former_entry, TOK_GPU_OP_BPE_FREE, addresses, ints, floats)
    # `_gpu` stays a state field (None): the device tables are the handle's now
    py_setitem(fields, "_gpu", PythonObject(None))
    var fast = PythonObject(None)
    if _fast_selected(context) and _bool(context[4][2], "connected fast encoder"):
        var entry = context[5][0]
        _native(entry)
        fast = Python.tuple(context[4][0], py_call(entry, PythonObject(text)))
    py_setitem(fields, "_source", source)
    py_setitem(fields, "_m", context[3])
    py_setitem(fields, "_handle", handle)
    py_setitem(fields, "_n_vocab", PythonObject(count))
    py_setitem(fields, "_identity", _identity(text, count - 1))
    py_setitem(fields, "_max_token_bytes", PythonObject(owner[].max_token_bytes))
    py_setitem(fields, "_fast", fast)
    _ = handle
    return PythonObject(None)


def _bpe_tokens(cls: PythonObject, tokens: PythonObject, context: PythonObject, device: Int) raises -> PythonObject:
    if cls is not context[0]:
        raise Error("TypeError: tokenizer factory requires the connected BpeTokenizer class")
    var arena = List[UInt8]()
    var lengths = List[Int]()
    _pack_tokens(tokens, arena, lengths)
    var table = table_from_tokens(arena, lengths)
    var handle = PythonObject(alloc=_handle_from_table(table^))
    var result = _new(cls)
    _ = _bpe_adopt(result, handle, PythonObject("<token bytes>"), context, device)
    return result


def _bpe_init(tokenizer: PythonObject, path: PythonObject, context: PythonObject, device: Int) raises -> PythonObject:
    _ = _owner(tokenizer, context[0])
    if path is None:
        raise Error("ValueError: BpeTokenizer needs a vocabulary; mojolearn ships none. Use from_ranks_file, from_files or from_token_bytes")
    var source = _path(path)
    if not native_path_exists(source):
        raise Error("FileNotFoundError: BpeTokenizer rank file does not exist: " + String(source))
    var handle = BpeHandle()
    bpe_handle_load(handle, String(source))
    return _bpe_adopt(tokenizer, PythonObject(alloc=handle^), source, context, device)


def _bpe_encode(tokenizer: PythonObject, data: PythonObject, allow_value: PythonObject, bytes_only: Bool, batch: Bool, context: PythonObject) raises -> PythonObject:
    var fields = _owner(tokenizer, context[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[BpeHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    var allow = _bool(allow_value, "allow_endoftext")
    var documents = Python.tuple(data)
    if batch:
        documents = _documents(data, "encode_batch")
    var text = List[UInt8]()
    var lengths = List[Int64]()
    for i in range(len(documents)):  # api-bound-loop: over the caller's documents (public type: sequence of str or bytes-like); one buffer read per document, never per byte or token
        lengths.append(Int64(_bytes_append(documents[i], text, not bytes_only, "document" if batch else "text", i if batch else -1)))
    var ids = List[Int32](length=max(len(text), 1), fill=0)
    var counts = List[Int64](length=max(len(lengths), 1), fill=0)
    var total = 0
    if owner[].gpu_only:
        # device='gpu': every document (one for encode), with or without
        # allow_endoftext, on the GPU: the text uploaded once, ids and counts
        # read back once (tokenizer/gpu/bpe_gpu.mojo). TOK_GPU_OP_BPE_ENCODE on the handle's device
        # tables (lane FW-LM2 wave 6; was the by-name `bpe_gpu_encode_batch` with boxed words).
        total = _bpe_gpu_encode(owner[], text, lengths, ids, counts, allow)
    elif not batch:
        if len(text) > 0:
            total = bpe_encode_into(owner[], Int(text.unsafe_ptr()), len(text), Int(ids.unsafe_ptr()), len(text), allow)
            counts[0] = Int64(total)
    elif len(lengths) > 0:
        # Retain the existing optional fast batch route. The imported module
        # and handle are read from the operation snapshot, never self._m.
        var fast = native_instance_item(fields, _key(_K_FAST))
        if fast is not None and not allow:
            _sequence(fast, "fast provider")
            if len(fast) != 2 or fast[0] is not context[4][0]:
                raise Error("TypeError: tokenizer fast provider changed after connection")
            var entry = context[5][1]
            _native(entry)
            total = _int(py_call(entry, fast[1], Int(text.unsafe_ptr()), Int(lengths.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(counts.unsafe_ptr()), Python.tuple(len(lengths), len(text), len(text), allow)), "encoded count")
        else:
            total = bpe_encode_batch_into(owner[], Int(text.unsafe_ptr()), Int(lengths.unsafe_ptr()), Int(ids.unsafe_ptr()), Int(counts.unsafe_ptr()), len(lengths), len(text), len(text), allow)
    if total < 0 or total > len(text):
        raise Error("RuntimeError: tokenizer returned an invalid encoded count")
    var result = _tokenizer_result_list(len(lengths))
    ref cpy = Python().cpython()
    var box_int = cpython_table()[].PyLong_FromLongLong
    var set_item = cpython_table()[].PyList_SetItem
    var at = 0
    for i in range(len(lengths)):  # cpu-route: prepare native document buffers and publish completed token lists
        var count = Int(counts[i])
        if count < 0 or at + count > total:
            raise Error("RuntimeError: tokenizer returned an invalid document count")
        var row = _tokenizer_result_list(count)
        for j in range(count):  # cpu-route: prepare native document buffers and publish completed token lists
            var item = box_int(Int64(ids[at + j]))
            if not item:
                raise cpy.unsafe_get_error()
            if set_item(row._obj_ptr, j, item) != 0:
                raise cpy.unsafe_get_error()
        at += count
        # Transfer the completed row's owned reference exactly once. SetItem
        # consumes it even on failure; unfilled outer slots remain private.
        if set_item(result._obj_ptr, i, row.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    if at != total:
        raise Error("RuntimeError: tokenizer counts differ from its total")
    _ = text
    _ = lengths
    _ = handle
    _ = data
    return result if batch else result[0]


def _bpe_decode(tokenizer: PythonObject, data: PythonObject, bytes_only: Bool, batch: Bool, errors: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _owner(tokenizer, context[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[BpeHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    var sequences = Python.tuple(data)
    if batch:
        sequences = _documents(data, "decode_bytes_batch")
    if owner[].gpu_only:
        var decoded = _bpe_decode_gpu(owner[], owner[].max_token_bytes, owner[].tok.value().n_vocab(), sequences,
                                      bytes_only, batch, errors)
        _ = handle  # the handle (and its device tables) outlives the GPU call above
        return decoded
    var count = len(sequences)
    var result = _tokenizer_result_list(count)
    ref cpy = Python().cpython()
    var set_item = cpython_table()[].PyList_SetItem
    var policy = Optional[TokenizerUtf8Policy](None)
    for i in range(count):  # cpu-route: marshal admitted id sequences and publish completed decoded bytes
        var ids = _ids(sequences[i])
        bpe_check_ids(ids, owner[].tok.value().n_vocab())
        var bytes = bpe_decode_seq_bytes(owner[], ids, len(ids) * owner[].max_token_bytes)
        var decoded: PythonObject
        if bytes_only:
            decoded = _py_bytes(bytes)
        else:
            # Lazy admission keeps empty-batch behavior and first-row id error
            # precedence. Exact immutable errors/handler identity are retained.
            if not policy:
                policy = TokenizerUtf8Policy(errors)
            decoded = policy.value().decode(Int(bytes.unsafe_ptr()), len(bytes))
        _ = bytes
        # SetItem steals the completed result on both success and failure;
        # the private result list owns all earlier slots during unwinding.
        if set_item(result._obj_ptr, i, decoded.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    _ = handle
    _ = data
    return result if batch else result[0]


def _bpe_decode_gpu(handle: BpeHandle, max_token_bytes: Int, nv: Int, sequences: PythonObject, bytes_only: Bool,
                    batch: Bool, errors: PythonObject) raises -> PythonObject:
    """decode / decode_batch of a tokenizer built with device='gpu': the admitted ids of every
    sequence in ONE int64 buffer (UNPACK of the caller's Python ints), one GPU call
    (`bpe_gpu_decode_batch`: the gather, the scan and the copy on the device, the bytes read back
    once), then each sequence's bytes published as the host route publishes them. An id outside
    [0, n_vocab) is refused in the host's words, naming its sequence's position."""
    var count = len(sequences)
    var all_ids = List[Int64]()
    var offs = List[Int64](length=count + 1, fill=Int64(0))
    # The host route raises the EARLIEST sequence's error, whatever its kind (an UNPACK refusal of
    # sequence j, or an id out of range in a sequence before it). So the UNPACK stops at the first
    # refusal, the device checks the sequences before it, and the refusal is raised only when none
    # of them holds a bad id.
    var converted = count
    var pending = Optional[Error](None)
    for i in range(count):  # api-bound-loop: over the caller's sequences (UNPACK of Python ints into one buffer)
        try:
            var ids = _ids(sequences[i])
            for k in range(len(ids)):  # api-bound-loop: over one sequence's admitted ids (UNPACK copy)
                all_ids.append(Int64(ids[k]))
        except error:
            converted = i
            pending = error^
            break
        offs[i + 1] = Int64(len(all_ids))
    if converted < count:
        offs.resize(converted + 1, Int64(0))
        count = converted
    var nids = len(all_ids)
    var cap = nids * max(max_token_bytes, String(GPT2_ENDOFTEXT).byte_length())
    var out = List[UInt8](length=max(cap, 1), fill=UInt8(0))
    var lens = List[Int64](length=max(count, 1), fill=Int64(0))
    # TOK_GPU_OP_BPE_DECODE on the handle's device tables, the GIL released (lane FW-LM2 wave 6; was the
    # by-name `bpe_gpu_decode_batch` with boxed words, which released it around the same call).
    var addresses: Array[Int, 5] = [handle.gpu_table, Int(all_ids.unsafe_ptr()), Int(offs.unsafe_ptr()),
                                    Int(out.unsafe_ptr()), Int(lens.unsafe_ptr())]
    var ints: Array[Int, 3] = [count, nids, cap]
    var floats: Array[Float64, 0] = []
    var total: Int
    var py = Python()
    with GILReleased(py):
        total = entry_ref_call(handle.gpu_entry, TOK_GPU_OP_BPE_DECODE, addresses, ints, floats)
    if total < 0:
        # The first offending id (global position -1 - total): its sequence's own check raises the
        # host route's words (refusal path only).
        var at = -1 - total
        var s = 0
        while s + 1 < count and Int(offs[s + 1]) <= at:  # driver-loop: over sequence offsets, refusal only
            s += 1
        bpe_check_ids(_ids(sequences[s]), nv)
        raise Error("RuntimeError: tokenizer GPU decode reported an id the host check accepts")
    if pending:
        # The UNPACK refusal itself, unchanged (a stashed Python error keeps its kind).
        raise pending.take()
    var result = _tokenizer_result_list(count)
    ref cpy = Python().cpython()
    var set_item = cpython_table()[].PyList_SetItem
    var policy = Optional[TokenizerUtf8Policy](None)
    var at = 0
    for i in range(count):  # cpu-route: publish completed decoded bytes per sequence
        var m = Int(lens[i])
        var decoded: PythonObject
        if bytes_only:
            decoded = _py_bytes_at(Int(out.unsafe_ptr()) + at, m)
        else:
            if not policy:
                policy = TokenizerUtf8Policy(errors)
            decoded = policy.value().decode(Int(out.unsafe_ptr()) + at, m)
        at += m
        if set_item(result._obj_ptr, i, decoded.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    _ = out
    _ = all_ids
    _ = offs
    _ = lens
    return result if batch else result[0]


def _trained_value(tokens: PythonObject, merges: PythonObject) raises -> TrainedVocabulary:
    var value = TrainedVocabulary()
    _pack_tokens(tokens, value.arena, value.length)
    _sequence(merges, "merges")
    for i in range(len(merges)):  # driver-loop: over vocabulary entries (the tokenizer model definition, read once at load; bounded by vocabulary size, not by input data)
        _sequence(merges[i], "merge ids")
        if len(merges[i]) != 3:
            raise Error("ValueError: trained merges require (left, right, new) ids")
        value.merge_left.append(_int(merges[i][0], "merge left id"))
        value.merge_right.append(_int(merges[i][1], "merge right id"))
        _ = _int(merges[i][2], "merge result id")
    trained_vocab_settle(value, len(value.length), len(merges))
    return value^


def _trained_init(value: PythonObject, tokens: PythonObject, merges: PythonObject, stats: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _owner(value, context[1])
    _ = _trained_value(tokens, merges)
    _dictionary(stats)
    _plain(stats)
    py_setitem(fields, "tokens", tokens)
    py_setitem(fields, "merges", merges)
    py_setitem(fields, "stats", py_call(builtin_types()[].t_dict, stats))
    return PythonObject(None)


def _trained_render(value: PythonObject, which: Int, context: PythonObject) raises -> String:
    var fields = _owner(value, context[1])
    var tokens = native_instance_item(fields, PythonObject("tokens"))
    var merges = native_instance_item(fields, PythonObject("merges"))
    var vocab = _trained_value(tokens, merges)
    return render_ranks(vocab) if which == 0 else render_tokenizer_json(vocab, String(GPT2_PAT_STR), String(GPT2_ENDOFTEXT))


def _trainer_init(value: PythonObject, size: PythonObject, frequency: PythonObject, backend: PythonObject, context: PythonObject,
                  device: Int) raises -> PythonObject:
    var fields = _owner(value, context[2])
    var n = _int(size, "vocab_size")
    var f = _int(frequency, "min_frequency")
    var name = _str(backend, "backend")
    if n < 256:
        raise Error("ValueError: vocab_size is below the 256 single-byte tokens")
    if f < 1:
        raise Error("ValueError: min_frequency must be at least 1")
    if name != "auto" and name != "mojo":
        raise Error("ValueError: backend must be auto or mojo; Python training is a verification oracle only")
    py_setitem(fields, "vocab_size", size)
    py_setitem(fields, "min_frequency", frequency)
    py_setitem(fields, "backend", backend)
    # The admitted `device` code, kept for train, which decides its arm per
    # call (numeric_mode may change after construction): one slot read per train.
    py_setitem(fields, "_device", PythonObject(device))
    return PythonObject(None)


def _trained_finish(value: TrainedVocabulary, size: Int, frequency: Int, context: PythonObject, include_backend: Bool = True) raises -> PythonObject:
    # Preallocated result lists filled by PyList_SetItem; each token's bytes
    # come straight from the arena (no per-byte copy, no append call).
    ref cpy = Python().cpython()
    var set_item = cpython_table()[].PyList_SetItem
    var base = Int(value.arena.unsafe_ptr())
    var tokens = _tokenizer_result_list(value.n_tokens())
    for i in range(value.n_tokens()):  # cpu-route: publish completed native trained vocabulary and merge records
        var token = _py_bytes_at(base + value.offset[i], value.length[i])
        if set_item(tokens._obj_ptr, i, token.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    var merges = _tokenizer_result_list(value.n_merges())
    for i in range(value.n_merges()):  # cpu-route: publish completed native trained vocabulary and merge records
        var record = Python.tuple(value.merge_left[i], value.merge_right[i], 256 + i)
        if set_item(merges._obj_ptr, i, record.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    var stats = Python.dict()
    py_setitem(stats, "n_tokens", PythonObject(value.n_tokens()))
    py_setitem(stats, "n_merges", PythonObject(value.n_merges()))
    py_setitem(stats, "n_groups", PythonObject(value.n_groups))
    py_setitem(stats, "n_ties_broken", PythonObject(value.n_ties_broken))
    py_setitem(stats, "tie_break", PythonObject("highest count, then smallest (left_id, right_id)"))
    py_setitem(stats, "vocab_size", PythonObject(size))
    py_setitem(stats, "min_frequency", PythonObject(frequency))
    if include_backend:
        py_setitem(stats, "backend", PythonObject("mojo"))
    var result = _new(context[1])
    var fields = _owner(result, context[1])
    py_setitem(fields, "tokens", tokens)
    py_setitem(fields, "merges", merges)
    py_setitem(fields, "stats", stats)
    return result


def _trained_from_handle(handle: PythonObject, sizes_entry: PythonObject, copy_entry: PythonObject, size: Int,
                         frequency: Int, context: PythonObject) raises -> PythonObject:
    """A device trainer's result (the Apple fast arm's or the GPU binding's handle, the host
    binding's sizes/copy ABI) as a TrainedBpeVocabulary."""
    var sizes = py_call(sizes_entry, handle)
    _sequence(sizes, "trained sizes")
    if len(sizes) != 5:
        raise Error("RuntimeError: tokenizer trainer returned invalid sizes")
    var count = _int(sizes[0], "trained tokens")
    var bytes_count = _int(sizes[1], "trained bytes")
    var merges = _int(sizes[2], "trained merges")
    if count < 256 or bytes_count < 0 or merges < 0:
        raise Error("RuntimeError: tokenizer trainer returned negative sizes")
    var vocab = TrainedVocabulary()
    vocab.arena = List[UInt8](length=bytes_count, fill=0)
    vocab.length = List[Int](length=count, fill=0)
    vocab.merge_left = List[Int](length=merges, fill=0)
    vocab.merge_right = List[Int](length=merges, fill=0)
    _ = py_call(copy_entry, handle, Int(vocab.arena.unsafe_ptr()), Int(vocab.length.unsafe_ptr()), Int(vocab.merge_left.unsafe_ptr()), Int(vocab.merge_right.unsafe_ptr()))
    vocab.n_ties_broken = _int(sizes[3], "trained ties")
    vocab.n_groups = _int(sizes[4], "trained groups")
    trained_vocab_settle(vocab, count, merges)
    return _trained_finish(vocab, size, frequency, context)


def _trained_from_gpu(entry: EntryRef, arena: List[UInt8], lengths: List[Int64], size: Int, frequency: Int,
                      context: PythonObject) raises -> PythonObject:
    """`BpeVocabularyTrainer(device="gpu").train` through the GPU tokenizer image's entry (lane FW-LM2
    wave 6): TOK_GPU_OP_BPE_TRAIN with the GIL released (as `bpe_gpu_train` released it), then the
    sizes and the copy-out into the trained vocabulary (the checks and words of
    `_trained_from_handle`), then the trained handle released."""
    var addresses: Array[Int, 2] = [Int(arena.unsafe_ptr()), Int(lengths.unsafe_ptr())]
    var ints: Array[Int, 4] = [len(lengths), len(arena), size, frequency]
    var floats: Array[Float64, 0] = []
    var trained: Int
    var py = Python()
    with GILReleased(py):
        trained = entry_ref_call(entry, TOK_GPU_OP_BPE_TRAIN, addresses, ints, floats)
    _ = len(arena)
    _ = len(lengths)
    var vocab = TrainedVocabulary()
    try:
        var sizes = List[Int64](length=5, fill=Int64(0))
        var size_addresses: Array[Int, 2] = [trained, Int(sizes.unsafe_ptr())]
        var none: Array[Int, 0] = []
        if entry_ref_call(entry, TOK_GPU_OP_BPE_TRAINED_SIZES, size_addresses, none, floats) != 5:
            raise Error("RuntimeError: tokenizer trainer returned invalid sizes")
        var count = Int(sizes[0])
        var bytes_count = Int(sizes[1])
        var merges = Int(sizes[2])
        if count < 256 or bytes_count < 0 or merges < 0:
            raise Error("RuntimeError: tokenizer trainer returned negative sizes")
        vocab.arena = List[UInt8](length=bytes_count, fill=0)
        vocab.length = List[Int](length=count, fill=0)
        vocab.merge_left = List[Int](length=merges, fill=0)
        vocab.merge_right = List[Int](length=merges, fill=0)
        var copy_addresses: Array[Int, 5] = [trained, Int(vocab.arena.unsafe_ptr()), Int(vocab.length.unsafe_ptr()),
                                             Int(vocab.merge_left.unsafe_ptr()), Int(vocab.merge_right.unsafe_ptr())]
        _ = entry_ref_call(entry, TOK_GPU_OP_BPE_TRAINED_COPY, copy_addresses, none, floats)
        vocab.n_ties_broken = Int(sizes[3])
        vocab.n_groups = Int(sizes[4])
        trained_vocab_settle(vocab, count, merges)
    finally:
        var free_addresses: Array[Int, 1] = [trained]
        var no_ints: Array[Int, 0] = []
        _ = entry_ref_call(entry, TOK_GPU_OP_BPE_TRAINED_FREE, free_addresses, no_ints, floats)
    return _trained_finish(vocab, size, frequency, context)


def _trainer_train(trainer: PythonObject, input_documents: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _owner(trainer, context[2])
    var size = _int(native_instance_item(fields, PythonObject("vocab_size")), "vocab_size")
    var frequency = _int(native_instance_item(fields, PythonObject("min_frequency")), "min_frequency")
    var backend = _str(native_instance_item(fields, PythonObject("backend")), "backend")
    if size < 256 or frequency < 1 or (backend != "auto" and backend != "mojo"):
        raise Error("ValueError: tokenizer trainer configuration was changed to an invalid value")
    var documents = _documents(input_documents, "documents")
    if len(documents) == 0:
        raise Error("ValueError: train needs at least one document")
    var arena = List[UInt8]()
    var lengths = List[Int64]()
    for i in range(len(documents)):  # api-bound-loop: over the caller's documents (public type: sequence of str or bytes-like); one buffer read per document, never per byte or token
        lengths.append(Int64(_bytes_append(documents[i], arena)))
    # The verify sabotage arm is the build define -D MOJOLEARN_BPE_TRAINER_SABOTAGE
    # (tokenizer/train/bpe_train.mojo), the CPU identity gate's sabotage host
    # set already builds with; the run-time environment arm, a getenv per train
    # call, is gone (lane envgate-neural-lm, 2026-11-15).
    var reverse = BPE_TRAINER_SABOTAGE
    var fast = context[4]
    # The constructor's admitted `device` (lane vdf-parallel): None keeps
    # numeric_mode's choice; 'cpu' runs the host trainer and is refused while
    # numeric_mode is 'fast'; 'gpu' runs the fast arm only, refused wherever
    # it would not run (mode, arm, sabotage build, vocabulary limit).
    var stored = py_get(fields, PythonObject("_device"))
    var device = DEVICE_INSTALL if stored is None else _int(stored, "device")
    var selected = _fast_selected(context)
    if device == DEVICE_CPU and selected:
        device_cpu_fast()
    if device == DEVICE_GPU:
        # device='gpu': every step on the GPU (tokenizer/gpu/bpe_gpu.mojo `bpe_gpu_train_into`):
        # the documents uploaded once, the host trainer's vocabulary merge for merge.
        if reverse:
            raise Error("RuntimeError: device='gpu' has no tie-break sabotage arm; this build's negative "
                + "control is the host trainer's")
        # TOK_GPU_OP_BPE_TRAIN / _TRAINED_SIZES / _TRAINED_COPY / _TRAINED_FREE (lane FW-LM2 wave 6;
        # was the by-name `bpe_gpu_train` / `bpe_gpu_trained_sizes` / `bpe_gpu_trained_copy` with boxed
        # words and a Python-owned trained handle): the same steps on typed words.
        _bpe_gpu_ready(context)
        var result = _trained_from_gpu(TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()[].bpe_gpu_entry, arena,
                                       lengths, size, frequency, context)
        _ = arena
        _ = lengths
        _ = input_documents
        return result
    var use_fast = selected and _bool(fast[1], "connected fast trainer") and not reverse and size <= _int(fast[3], "connected fast vocabulary limit")
    if use_fast:
        var entry = context[5][2]
        var sizes_entry = context[5][3]
        var copy_entry = context[5][4]
        _native(entry)
        _native(sizes_entry)
        _native(copy_entry)
        var handle = py_call(entry, Int(arena.unsafe_ptr()), Int(lengths.unsafe_ptr()), Python.tuple(len(lengths), len(arena), size, frequency, reverse))
        var result = _trained_from_handle(handle, sizes_entry, copy_entry, size, frequency, context)
        _ = arena
        _ = lengths
        _ = input_documents
        return result
    var handle = BpeTrainedHandle()
    bpe_train_fill(handle, Int(arena.unsafe_ptr()), Int(lengths.unsafe_ptr()), len(lengths), len(arena), size, frequency, reverse)
    _ = arena
    _ = lengths
    _ = input_documents
    return _trained_finish(handle.vocab.value(), size, frequency, context)


def _py_repr(obj: PythonObject) raises -> String:
    var bi = native_loaded_module("builtins")
    return String(py=py_call(bi.repr, obj))


def _py_str_bytes(text: PythonObject, mut out: List[UInt8], mut err: String) raises -> Int:
    """A Python object's spelling bytes: 0 a str (bytes in `out`), 1 not a
    str, 2 the conversion raised (its message in `err`)."""
    if py_type(text) is not builtin_types()[].t_str:
        return 1
    try:
        out = string_bytes(String(py=text))
    except error:
        err = String(error)
        return 2
    return 0


def _table_from_spelled(
    vocab: PythonObject,
    merges: PythonObject,
    version_line: Bool,
    ignore_merges: Bool,
) raises -> RankTable:
    """A rank table from `{byte-level spelling: id}` (ids 0..n-1, each
    once) and a merge list: either the text of a `vocab.bpe` file (one
    `a b` per line, an optional leading `#version` line, blank lines
    skipped) or a list whose items are `"a b"` strings or `[a, b]` pairs
    (a `tokenizer.json`'s `model.merges`). Every check in
    `impl/vocab_build.mojo` runs in `tokenizer_host_shell_impl.mojo`; this
    door reads the Python items into typed records and names a refusal by
    the item's Python repr."""
    var bi = native_loaded_module("builtins")
    _dictionary(vocab)
    _plain(vocab)
    _plain(merges)
    var items = py_call(bi.list, vocab.items())
    var n = Int(py=py_call(bi.len, items))
    var inv = codepoint_to_byte()
    var sv = SpelledVocab(n)
    var key_err = List[String](capacity=n)
    for k in range(n):  # driver-loop: over vocabulary entries (the tokenizer model definition, read once at load; bounded by vocabulary size, not by input data)
        var key = items[k][0]
        var val = items[k][1]
        var is_int = py_type(val) is bi.int
        sv.id_is_int.append(is_int)
        sv.ids.append(Int(py=val) if is_int else -1)
        var kb = List[UInt8]()
        var ke = String("")
        sv.key_kind.append(_py_str_bytes(key, kb, ke))
        sv.keys.append(kb^)
        key_err.append(ke^)
    var arena = List[UInt8]()
    var lengths = List[Int](capacity=n)
    var vf = spelled_vocab_tokens(sv, inv, arena, lengths)
    if vf.code != SPELLED_OK:
        var key = items[vf.k][0]
        if vf.code == SPELLED_BAD_ID:
            raise Error(
                "ValueError: id "
                + _py_repr(items[vf.k][1])
                + " of "
                + _py_repr(key)
                + " is not a unique id in [0, "
                + String(n)
                + ")"
            )
        if vf.code == SPELLED_NOT_STR:
            raise Error("ValueError: spelling " + _py_repr(key) + " is not a string")
        if vf.code == SPELLED_RAISED:
            raise Error(key_err[vf.k])
        raise Error(unspell_error("spelling " + _py_repr(key), vf.bad))
    var table = table_from_tokens(arena, lengths)
    var chk = MergeCheck(n)
    if py_type(merges) is bi.str:
        spelled_merges_text(table, string_bytes(String(py=merges)), inv, version_line, chk)
    else:
        var m = Int(py=py_call(bi.len, merges))
        var sm = SpelledMerges(m)
        var errs = List[String](capacity=3 * m)
        for k in range(m):  # driver-loop: over vocabulary entries (the tokenizer model definition, read once at load; bounded by vocabulary size, not by input data)
            var item = merges[k]
            var it = py_type(item)
            var kind = 2
            if it is bi.str:
                kind = 0
            elif (it is bi.list or it is bi.tuple) and Int(py=py_call(bi.len, item)) == 2:
                kind = 1
            sm.kind.append(kind)
            var tb = List[UInt8]()
            var te = String("")
            var tk = 0
            if kind == 0:
                tk = _py_str_bytes(item, tb, te)
            sm.str_kind.append(tk)
            sm.text.append(tb^)
            errs.append(te^)
            comptime for p in range(2):  # driver-loop: over admitted tokenizer configuration metadata
                var pb = List[UInt8]()
                var pe = String("")
                var pk = 0
                if kind == 1:
                    pk = _py_str_bytes(item[p], pb, pe)
                sm.part_kind.append(pk)
                sm.parts.append(pb^)
                errs.append(pe^)
        var mf = spelled_merges_list(table, sm, inv, chk)
        if mf.code != SPELLED_OK:
            var item = merges[mf.k]
            var label = "merge " + String(mf.k)
            if mf.code == SPELLED_NOT_PAIR:
                raise Error("ValueError: " + label + " " + _py_repr(item) + " is not a pair")
            if mf.code == SPELLED_NOT_LEVEL:
                raise Error(
                    "ValueError: " + label + " names " + _py_repr(item) + ", not a byte-level spelling"
                )
            if sm.kind[mf.k] == 0:
                raise Error(errs[3 * mf.k])
            var part = item[mf.part]
            if mf.code == SPELLED_NOT_STR:
                raise Error("ValueError: " + label + " names " + _py_repr(part) + " is not a string")
            if mf.code == SPELLED_RAISED:
                raise Error(errs[3 * mf.k + 1 + mf.part])
            raise Error(unspell_error(label + " names " + _py_repr(part), mf.bad))
    check_loose(table, chk, ignore_merges)
    return table^


def _bpe_files(cls: PythonObject, encoder: PythonObject, merges_path: PythonObject, context: PythonObject,
               device: Int) raises -> PythonObject:
    if cls is not context[0]:
        raise Error("TypeError: tokenizer factory requires the connected BpeTokenizer class")
    var path = _path(encoder)
    var merge_file = _path(merges_path)
    var vocab = native_json_read(path)
    _dictionary(vocab)
    var eot = py_call(vocab.pop, PythonObject(String(GPT2_ENDOFTEXT)), PythonObject(None))
    if eot is not None and _int(eot, "endoftext id") != len(vocab):
        raise Error("ValueError: endoftext id must follow the vocabulary ranks")
    var text = String("")
    with open(String(merge_file), "r") as file:
        text = file.read()
    var table = _table_from_spelled(vocab, PythonObject(text), True, False)
    var handle = PythonObject(alloc=_handle_from_table(table^))
    var result = _new(cls)
    _ = _bpe_adopt(result, handle, path + PythonObject(" + ") + merge_file, context, device)
    return result


def _vocab_pattern(pattern: PythonObject) raises -> Int:
    var name = _str(pattern, "pattern")
    if name == "gpt2":
        return 0
    if name == "llama3":
        return 1
    if name == "qwen2":
        return 2
    raise Error("ValueError: tokenizer unknown pattern " + name)


def _vocab_settle(tokenizer: PythonObject, options: PythonObject, context: PythonObject, mut device: Int) raises -> PythonObject:
    var fields = _owner(tokenizer, context[0])
    _sequence(options, "options")
    if len(options) != 8:
        raise Error("TypeError: tokenizer requires eight options")
    # options[7] is `device=`, admitted first (before any table is read) and stored as given, as
    # the estimators store theirs (lane vdf2-tokmodel).
    device = _vocab_device(options[7], context)
    _ = _vocab_pattern(options[0])
    if options[2] is not None and _str(options[2], "normalizer") != "NFC":
        raise Error("ValueError: tokenizer normalizer must be null or NFC")
    _ = _str(options[6], "source")
    _ = _bool(options[5], "ignore_merges")
    var added = Python.dict()
    if options[1] is not None:
        _dictionary(options[1])
        added = py_call(builtin_types()[].t_dict, options[1])
    var by_id = Python.dict()
    var keys = py_call(builtin_types()[].t_list, added.keys())
    for i in range(len(keys)):  # driver-loop: over admitted added-token configuration entries
        var id = _int(added[keys[i]], "added token id")
        if len(keys[i]) == 0 or id < 0:
            raise Error("ValueError: added token requires nonempty str and nonnegative int")
        if py_contains(by_id, PythonObject(id)):
            raise Error("ValueError: added tokens share an id")
        py_setitem(by_id, PythonObject(id), keys[i])
    var bos = _ids(options[3])
    var eos = _ids(options[4])
    py_setitem(fields, "pattern", options[0])
    py_setitem(fields, "normalizer", options[2])
    py_setitem(fields, "source", options[6])
    py_setitem(fields, "added", added)
    py_setitem(fields, "_added_by_id", by_id)
    py_setitem(fields, "bos_ids", py_call(builtin_types()[].t_tuple, _py_int_list(bos)))
    py_setitem(fields, "eos_ids", py_call(builtin_types()[].t_tuple, _py_int_list(eos)))
    py_setitem(fields, "_m", context[1])
    py_setitem(fields, "device", options[7])
    return fields


def _vocab_gpu_load(tok: VocabTokenizer) raises -> Int:
    """device='gpu': the host tables uploaded ONCE to the GPU tokenizer image (TOK_GPU_OP_VOCAB_LOAD,
    plain int64 spans, the GIL released); its handle word is the result."""
    ref ranks = tok.ranks
    var entry = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()[].vocab_gpu_entry
    var addresses: List[Int] = [
        Int(ranks.arena.unsafe_ptr()), Int(ranks.offset.unsafe_ptr()), Int(ranks.length.unsafe_ptr()),
        Int(ranks.buckets.unsafe_ptr()), Int(tok.sp_arena.unsafe_ptr()), Int(tok.sp_offset.unsafe_ptr()),
        Int(tok.sp_length.unsafe_ptr()), Int(tok.sp_id.unsafe_ptr()), Int(tok.added_of.unsafe_ptr()),
    ]
    var ints: List[Int] = [
        len(ranks.arena), len(ranks.offset), len(ranks.buckets), ranks.mask, len(tok.sp_arena),
        len(tok.sp_id), len(tok.added_of), tok.pattern,
    ]
    var floats = List[Float64]()
    var handle: Int
    var py = Python()
    with GILReleased(py):
        handle = entry_ref_call(entry, TOK_GPU_OP_VOCAB_LOAD, addresses, ints, floats)
    if handle == 0:
        raise Error("RuntimeError: tokenizer (gpu): the device table was not created")
    _ = len(addresses)
    return handle


def _vocab_finish(fields: PythonObject, var tok: VocabTokenizer, device: Int) raises:
    var added = native_instance_item(fields, PythonObject("added"))
    var keys = py_call(builtin_types()[].t_list, added.keys())
    var arena = List[UInt8]()
    var lengths = List[Int]()
    var ids = List[Int]()
    for i in range(len(keys)):  # driver-loop: over vocabulary entries (the tokenizer model definition, read once at load; bounded by vocabulary size, not by input data)
        lengths.append(_bytes_append(keys[i], arena))
        ids.append(_int(added[keys[i]], "added token id"))
    tok.set_specials(arena, lengths, ids)
    var handle = VocabHandle()
    handle.max_bytes = tok.max_token_bytes()
    handle.n_vocab = tok.n_vocab()
    py_setitem(fields, "_n_ranks", PythonObject(tok.n_ranks()))
    py_setitem(fields, "_n_vocab", PythonObject(handle.n_vocab))
    py_setitem(fields, "_max_token_bytes", PythonObject(handle.max_bytes))
    if device == DEVICE_GPU:
        handle.gpu_entry = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()[].vocab_gpu_entry
        handle.gpu_table = _vocab_gpu_load(tok)
    handle.tok = tok^
    py_setitem(fields, "_handle", PythonObject(alloc=handle^))


def _vocab_init(tokenizer: PythonObject, tokens: PythonObject, merges: PythonObject, options: PythonObject, context: PythonObject) raises -> PythonObject:
    var device = DEVICE_INSTALL
    var fields = _vocab_settle(tokenizer, options, context, device)
    var arena = List[UInt8]()
    var lengths = List[Int]()
    _pack_tokens(tokens, arena, lengths)
    var table = table_from_tokens(arena, lengths)
    _sequence(merges, "merges")
    var left = List[List[UInt8]]()
    var right = List[List[UInt8]]()
    for i in range(len(merges)):  # driver-loop: over vocabulary entries (the tokenizer model definition, read once at load; bounded by vocabulary size, not by input data)
        _sequence(merges[i], "merge pair")
        if len(merges[i]) != 2:
            raise Error("ValueError: tokenizer every merge must be a pair of bytes")
        left.append(_bytes(merges[i][0], False))
        right.append(_bytes(merges[i][1], False))
    var checks = MergeCheck(len(lengths))
    vocab_check_pairs(table, left, right, checks)
    check_loose(table, checks, _bool(options[5], "ignore_merges"))
    var tok = VocabTokenizer(table^, builtin_unicode_classes(), _vocab_pattern(options[0]))
    _vocab_finish(fields, tok^, device)
    return PythonObject(None)


def vocab_spelled_public_binding(cls: PythonObject, vocab: PythonObject, merges: PythonObject, options: PythonObject, context: PythonObject) raises -> PythonObject:
    if cls is not context[0]:
        raise Error("TypeError: tokenizer factory requires the connected Tokenizer class")
    var tokenizer = _new(cls)
    var device = DEVICE_INSTALL
    var fields = _vocab_settle(tokenizer, options, context, device)
    var table = _table_from_spelled(vocab, merges, False, _bool(options[5], "ignore_merges"))
    var tok = VocabTokenizer(table^, builtin_unicode_classes(), _vocab_pattern(options[0]))
    _vocab_finish(fields, tok^, device)
    return tokenizer


def _vocab_encode(tokenizer: PythonObject, data: PythonObject, add_special: PythonObject, allow_special: PythonObject, bytes_only: Bool, context: PythonObject) raises -> PythonObject:
    var fields = _owner(tokenizer, context[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[VocabHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer vocabulary is not loaded")
    var add = _bool(add_special, "add_special_tokens")
    var allow = _bool(allow_special, "allow_special")
    var normalizer = native_instance_item(fields, _key(_K_NORMALIZER))
    if normalizer is not None and _str(normalizer, "normalizer") != "NFC":
        raise Error("ValueError: tokenizer normalizer must be null or NFC")
    var text = data
    if py_type(text) is builtin_types()[].t_str and not bytes_only and normalizer is not None:
        var normalize = context[4]
        _native(normalize)
        text = py_call(normalize, "NFC", text)
    var bytes = _bytes(text, not bytes_only)
    var bos = List[Int]()
    var eos = List[Int]()
    if add:
        bos = _ids(native_instance_item(fields, _key(_K_BOS_IDS)))
        eos = _ids(native_instance_item(fields, _key(_K_EOS_IDS)))
    var ids: List[Int]
    if owner[].gpu_table != 0:
        ids = _vocab_encode_gpu(owner[], bytes, allow)
    else:
        ids = vocab_encode_ids(owner[].tok.value(), bytes, allow)
    var result = _tokenizer_result_list(len(bos) + len(ids) + len(eos))
    ref cpy = Python().cpython()
    var box_int = cpython_table()[].PyLong_FromLongLong
    var set_item = cpython_table()[].PyList_SetItem
    var at = 0
    for i in range(len(bos)):  # cpu-route: publish completed native token ids with admitted BOS and EOS metadata
        var item = box_int(Int64(bos[i]))
        if not item:
            raise cpy.unsafe_get_error()
        if set_item(result._obj_ptr, at, item) != 0:
            raise cpy.unsafe_get_error()
        at += 1
    for i in range(len(ids)):  # cpu-route: publish completed native token ids with admitted BOS and EOS metadata
        var item = box_int(Int64(ids[i]))
        if not item:
            raise cpy.unsafe_get_error()
        if set_item(result._obj_ptr, at, item) != 0:
            raise cpy.unsafe_get_error()
        at += 1
    for i in range(len(eos)):  # cpu-route: publish completed native token ids with admitted BOS and EOS metadata
        var item = box_int(Int64(eos[i]))
        if not item:
            raise cpy.unsafe_get_error()
        if set_item(result._obj_ptr, at, item) != 0:
            raise cpy.unsafe_get_error()
        at += 1
    _ = handle
    _ = data
    _ = text
    return result


def _vocab_encode_gpu(handle: VocabHandle, bytes: List[UInt8], allow: Bool) raises -> List[Int]:
    """device='gpu' encode: the UNPACKed (NFC-normalized) bytes handed to the GPU image by address
    (TOK_GPU_OP_VOCAB_ENCODE, the GIL released): uploaded once, the ids read back once. The ids are
    widened for PACK, the step the host route's List[Int] already is."""
    var n = len(bytes)
    var ids32 = List[Int32](length=max(n, 1), fill=Int32(0))
    var addresses: List[Int] = [handle.gpu_table, Int(bytes.unsafe_ptr()), Int(ids32.unsafe_ptr())]
    var ints: List[Int] = [n, 1 if allow else 0]
    var floats = List[Float64]()
    var count: Int
    var py = Python()
    with GILReleased(py):
        count = entry_ref_call(handle.gpu_entry, TOK_GPU_OP_VOCAB_ENCODE, addresses, ints, floats)
    if count < 0 or count > n:
        raise Error("RuntimeError: tokenizer (gpu) returned " + String(count) + " ids for " + String(n) + " bytes")
    var ids = List[Int](capacity=count)
    for i in range(count):  # cpu-route: the finished ids widened for publication (PACK)
        ids.append(Int(ids32[i]))
    _ = len(bytes)
    _ = len(ids32)
    return vocab_ids_sabotage(ids^)


def _vocab_decode_gpu(handle: VocabHandle, ids: List[Int]) raises -> List[UInt8]:
    """device='gpu' decode: the admitted ids (Int is int64) handed to the GPU image by address
    (TOK_GPU_OP_VOCAB_DECODE, the GIL released): the gather on the device, the bytes read back
    once. The first id that is neither an added token nor a rank is refused in the host's words
    (`VocabTokenizer.append_decoded`), by value and position."""
    var nids = len(ids)
    var cap = nids * handle.max_bytes
    var out = List[UInt8](length=max(cap, 1), fill=UInt8(0))
    var addresses: List[Int] = [handle.gpu_table, Int(ids.unsafe_ptr()), Int(out.unsafe_ptr())]
    var ints: List[Int] = [nids, cap]
    var floats = List[Float64]()
    var total: Int
    var py = Python()
    with GILReleased(py):
        total = entry_ref_call(handle.gpu_entry, TOK_GPU_OP_VOCAB_DECODE, addresses, ints, floats)
    if total < 0:
        var at = -1 - total
        if at >= nids:
            raise Error("RuntimeError: tokenizer (gpu) decode reported position " + String(at))
        raise Error("ValueError: id " + String(ids[at]) + " at position " + String(at) + " is outside [0, "
            + String(handle.n_vocab) + ") and no added token")
    if total > cap:
        raise Error("RuntimeError: tokenizer (gpu) decoded " + String(total) + " bytes into room for " + String(cap))
    out.resize(total, UInt8(0))
    _ = len(ids)
    return out^


def _vocab_decode(tokenizer: PythonObject, data: PythonObject, bytes_only: Bool, errors: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _owner(tokenizer, context[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[VocabHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer vocabulary is not loaded")
    var ids = _ids(data)
    var bytes: List[UInt8]
    if owner[].gpu_table != 0:
        bytes = _vocab_decode_gpu(owner[], ids)
    else:
        bytes = vocab_decode_ids(owner[].tok.value(), ids)
    var result: PythonObject
    if bytes_only:
        result = _py_bytes(bytes)
    else:
        var policy = TokenizerUtf8Policy(errors)
        result = policy.decode(Int(bytes.unsafe_ptr()), len(bytes))
    _ = bytes
    _ = handle
    _ = data
    return result


def _vocab_pretokenize(tokenizer: PythonObject, data: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = _owner(tokenizer, context[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[VocabHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer vocabulary is not loaded")
    var bytes = _bytes(data)
    var offsets = owner[].tok.value().pretokenize(bytes)
    var parts = max(len(offsets) - 1, 0)
    var result = _tokenizer_result_list(parts)
    ref cpy = Python().cpython()
    var set_item = cpython_table()[].PyList_SetItem
    var base = Int(bytes.unsafe_ptr())
    for i in range(parts):  # cpu-route: publish completed native pre-token boundaries as bytes
        var part = _py_bytes_at(base + offsets[i], offsets[i + 1] - offsets[i])
        if set_item(result._obj_ptr, i, part.steal_data()) != 0:
            raise cpy.unsafe_get_error()
    _ = bytes
    _ = offsets
    _ = handle
    _ = data
    return result


def tokenizer_vocab_encode(tokenizer: PythonObject, text: PythonObject, add_special: PythonObject, allow_special: PythonObject, bytes_only: PythonObject) raises -> PythonObject:
    return _vocab_encode(tokenizer, text, add_special, allow_special, _bool(bytes_only, "bytes_only"), _vocab_context())


def tokenizer_vocab_decode(tokenizer: PythonObject, ids: PythonObject, bytes_only: PythonObject, errors: PythonObject) raises -> PythonObject:
    return _vocab_decode(tokenizer, ids, _bool(bytes_only, "bytes_only"), errors, _vocab_context())


# TOMBSTONE: tokenizer_vocab_pretokenize (orphan wrapper of the deleted vocab_pretokenize_public) deleted 2026-11-08 by 00a4418230; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_tokenizer_vocab_public.patch


def tokenizer_vocab_fingerprint(tokenizer: PythonObject) raises -> PythonObject:
    var context = _vocab_context()
    var fields = _owner(tokenizer, context[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[VocabHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer vocabulary is not loaded")
    var pattern = native_instance_item(fields, PythonObject("pattern"))
    _ = _vocab_pattern(pattern)
    var normalizer = native_instance_item(fields, _key(_K_NORMALIZER))
    var unicode_version = PythonObject(UNICODE_VERSION_PINNED)
    if normalizer is not None:
        if _str(normalizer, "normalizer") != "NFC":
            raise Error("ValueError: tokenizer normalizer must be null or NFC")
        var namespace = _class_fields(context[0])
        var version = py_get(fields, "unicode_version", py_get(namespace, "unicode_version"))
        unicode_version = PythonObject(String(UNICODE_VERSION_PINNED) + "/normalizer:" + _str(version, "unicode_version"))
    var bos = native_instance_item(fields, _key(_K_BOS_IDS))
    var eos = native_instance_item(fields, _key(_K_EOS_IDS))
    _sequence(bos, "bos_ids")
    _sequence(eos, "eos_ids")
    _plain(bos)
    _plain(eos)
    _ = _ids(bos)
    _ = _ids(eos)
    # Preserve the exact historical settings serialization and hash. All
    # values are admitted native scalars/containers before CPython formats
    # them; no user repr, field descriptor or tokenizer._m lookup is used.
    var settings = Python.tuple(pattern, normalizer, unicode_version, bos, eos)
    var tail = List[UInt8]()
    for i in range(5):  # driver-loop: over the five historical tokenizer fingerprint settings
        var text = py_call(builtin_types()[].t_str, settings[i])
        tokenizer_append_bytes(tail, _bytes(text))
        tail.append(10)
    var result = PythonObject(vocab_fingerprint_hex(owner[].tok.value(), tail))
    _ = handle
    return result


def _vocab_config_pattern(pre: PythonObject, patterns: PythonObject) raises -> PythonObject:
    var bi = builtin_types()
    if pre is None:
        raise Error("tokenizer: pre_tokenizer is null; byte-level BPE requires a cut")
    var kind = String(py_get(pre, "type"))
    if kind == "ByteLevel":
        if Bool(py=py_get(pre, "use_regex", PythonObject(True))):
            return PythonObject("gpt2")
        raise Error("tokenizer: ByteLevel use_regex false is not a known cut")
    if kind == "Metaspace":
        raise Error("tokenizer: pre_tokenizer Metaspace is a SentencePiece family")
    if kind != "Sequence":
        raise Error("tokenizer: pre_tokenizer type " + kind + " is not a known cut")
    # Optional, not a PythonObject read and reassigned in a loop (modular/modular#7546 pattern; runtime-fix-save-forest sweep).
    var found = Optional[PythonObject]()
    var steps = py_get(pre, "pretokenizers", bi[].t_list())
    for i in range(len(steps)):  # driver-loop: over pre_tokenizer steps: configuration structure
        var step = steps[i]
        var t = String(py_get(step, "type"))
        if t == "Split":
            var pat = py_get(step, "pattern", bi[].t_dict())
            if py_type(pat) is not bi[].t_dict or py_get(pat, "Regex") is None:
                raise Error("tokenizer: Split pattern requires a Regex")
            var behavior = py_get(step, "behavior")
            if (behavior is not None and String(behavior) != "Isolated") or Bool(py=py_get(step, "invert", PythonObject(False))):
                raise Error("tokenizer: Split requires Isolated behavior without invert")
            var name = py_get(patterns, pat["Regex"])
            if name is None:
                raise Error("tokenizer: pre_tokenizer regex " + String(pat["Regex"]) + " is not one of the known patterns; refused by name")
            if found and not Bool(py=found.value() == name):
                raise Error("tokenizer: two Split steps with different patterns")
            found = name
        elif t == "ByteLevel":
            if Bool(py=py_get(step, "use_regex", PythonObject(False))):
                if found and String(found.value()) != "gpt2":
                    raise Error("tokenizer: Split followed by ByteLevel use_regex true cuts twice")
                found = PythonObject("gpt2")
        elif t == "Metaspace":
            raise Error("tokenizer: pre_tokenizer Metaspace is a SentencePiece family")
        else:
            raise Error("tokenizer: pre_tokenizer step " + t + " is not a known cut")
    if not found:
        raise Error("tokenizer: pre_tokenizer Sequence names no cut")
    return found.value()


def vocab_json_public_binding(cls: PythonObject, data: PythonObject, path: PythonObject,
                             cfg: PythonObject, module: PythonObject, patterns: PythonObject,
                             device: PythonObject) raises -> PythonObject:
    var bi = builtin_types()
    # `device=` refused before the configuration is read (stored by `_vocab_settle`).
    _ = _vocab_device(device, module)
    _plain(data)
    _plain(cfg)
    _plain(patterns)
    if py_type(data) is not bi[].t_dict:
        raise Error("tokenizer: not a JSON object")
    var model = py_get(data, "model")
    if model is None:
        model = bi[].t_dict()
    if String(py_get(model, "type")) != "BPE":
        raise Error("tokenizer: model.type must be BPE; SentencePiece Unigram is unsupported")
    if Bool(py=py_get(model, "byte_fallback", PythonObject(False))):
        raise Error("tokenizer: model.byte_fallback identifies SentencePiece-style BPE")
    if Bool(py=py_get(model, "continuing_subword_prefix")) or Bool(py=py_get(model, "end_of_word_suffix")):
        raise Error("tokenizer: continuing_subword_prefix / end_of_word_suffix is not byte-level BPE")
    var dec = py_get(data, "decoder")
    if dec is not None and String(py_get(dec, "type")) != "ByteLevel":
        raise Error("tokenizer: decoder must be ByteLevel")
    var norm = py_get(data, "normalizer")
    var normalizer = PythonObject(None)
    if norm is not None:
        var kind = String(py_get(norm, "type"))
        if kind == "NFC":
            normalizer = PythonObject("NFC")
        elif kind == "Sequence":
            var steps = py_get(norm, "normalizers", bi[].t_list())
            if len(steps) == 0:
                raise Error("tokenizer: empty normalizer Sequence")
            for i in range(len(steps)):  # small-loop(normalizer steps: configuration structure)
                if String(steps[i].get("type")) != "NFC":
                    raise Error("tokenizer: normalizer must be null or NFC")
            normalizer = PythonObject("NFC")
        else:
            raise Error("tokenizer: normalizer '" + kind + "' must be null or NFC")
    var pattern = _vocab_config_pattern(py_get(data, "pre_tokenizer"), patterns)
    var added = bi[].t_dict()
    var entries = py_get(data, "added_tokens")
    if entries is not None:
        for i in range(len(entries)):  # small-loop(added_tokens: configuration entries, not input data)
            var content = py_get(entries[i], "content")
            var id = py_get(entries[i], "id")
            if py_type(content) is not bi[].t_str or py_type(id) is not bi[].t_int:
                raise Error("tokenizer: added token lacks string content or int id")
            py_setitem(added, content, id)
    var vocab = py_get(model, "vocab")
    if py_type(vocab) is not bi[].t_dict:
        raise Error("tokenizer: model.vocab is not an object")
    var base = py_call(bi[].t_dict, vocab)
    var keys = py_call(bi[].t_list, added)
    for i in range(len(keys)):  # driver-loop: over added tokens: configuration entries
        _ = py_call(base.pop, keys[i], PythonObject(None))
    var merges = py_get(model, "merges")
    if merges is None:
        merges = bi[].t_list()
    if py_type(merges) is not bi[].t_list:
        raise Error("tokenizer: model.merges is not a list")
    var bos = bi[].t_list()
    var eos = bi[].t_list()
    var post = py_get(data, "post_processor")
    if post is not None:
        var kind = String(py_get(post, "type"))
        if kind == "TemplateProcessing":
            var single = py_get(post, "single", bi[].t_list())
            var specials = py_get(post, "special_tokens", bi[].t_dict())
            var seen = False
            for i in range(len(single)):  # driver-loop: over post_processor template items: configuration structure
                var item = single[i]
                if py_contains(item, "Sequence"):
                    seen = True
                elif py_contains(item, "SpecialToken"):
                    var name = py_get(item["SpecialToken"], "id")
                    var ids = py_get(py_get(specials, name, bi[].t_dict()), "ids")
                    if ids is None or len(ids) == 0:
                        raise Error("tokenizer: post_processor special token has no ids")
                    for j in range(len(ids)):  # driver-loop: over special token ids: configuration words
                        if seen:
                            _ = py_call(eos.append, py_call(bi[].t_int, ids[j]))
                        else:
                            _ = py_call(bos.append, py_call(bi[].t_int, ids[j]))
                else:
                    raise Error("tokenizer: post_processor template must contain Sequence or SpecialToken")
        elif kind != "ByteLevel":
            raise Error("tokenizer: post_processor type " + kind + " is not honored")
    if cfg is not None and py_type(cfg) is bi[].t_dict:
        var flag = py_get(cfg, "add_bos_token")
        if py_type(flag) is bi[].t_bool and not Bool(py=flag):
            bos.clear()
        flag = py_get(cfg, "add_eos_token")
        if py_type(flag) is bi[].t_bool and not Bool(py=flag):
            eos.clear()
    var options = bi[].t_list()
    _ = py_call(options.append, pattern)
    _ = py_call(options.append, added)
    _ = py_call(options.append, normalizer)
    _ = py_call(options.append, bos)
    _ = py_call(options.append, eos)
    _ = py_call(options.append, py_get(model, "ignore_merges", PythonObject(False)))
    var source = _path(path)
    _ = py_call(options.append, source)
    _ = py_call(options.append, device)
    var tokenizer = vocab_spelled_public_binding(cls, base, merges, options, module)
    var fields = _owner(tokenizer, module[0])
    py_setitem(fields, "bos_token_id", bos[0] if len(bos) != 0 else PythonObject(None))
    py_setitem(fields, "eos_token_id", eos[len(eos) - 1] if len(eos) != 0 else PythonObject(None))
    if cfg is not None and py_type(cfg) is bi[].t_dict:
        for key in [String("bos_token"), String("eos_token")]:  # driver-loop: over the two special-token names
            var value = py_get(cfg, key)
            if py_type(value) is bi[].t_dict:
                value = py_get(value, "content")
            if py_type(value) is bi[].t_str and py_contains(added, value):
                py_setitem(fields, PythonObject(key + "_id"), added[value])
    return tokenizer


def vocab_pretrained_public_binding(cls: PythonObject, path: PythonObject, module: PythonObject,
                                   patterns: PythonObject, device: PythonObject) raises -> PythonObject:
    # `device=` refused before any file is read.
    _ = _vocab_device(device, module)
    var text = native_path(path)
    var filename = text
    var directory = PythonObject(".")
    if native_path_exists(text, True):
        directory = py_call(text.rstrip, "/")
        filename = directory + PythonObject("/tokenizer.json")
        if not native_path_exists(filename):
            if native_path_exists(directory + PythonObject("/tokenizer.model")):
                raise Error("tokenizer: tokenizer.model without tokenizer.json is a SentencePiece family")
            raise Error("FileNotFoundError: directory holds no tokenizer.json")
    else:
        var pieces = py_call(text.rsplit, "/", 1)
        if len(pieces) == 2:
            directory = pieces[0] if len(pieces[0]) != 0 else PythonObject("/")
    if not native_path_exists(filename):
        raise Error("FileNotFoundError: tokenizer.json does not exist")
    var data = native_json_read(filename)
    var cfg = PythonObject(None)
    var config_path = directory + PythonObject("/tokenizer_config.json")
    if native_path_exists(config_path):
        cfg = native_json_read(config_path)
    filename = _path(filename)
    return vocab_json_public_binding(cls, data, filename, cfg, module, patterns, device)


def tokenizer_bpe_identity(tokenizer: PythonObject) raises -> PythonObject:
    var fields = _owner(tokenizer, _bpe_context()[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[BpeHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    var result = _identity(ranks_text(owner[].tok.value().ranks), owner[].tok.value().n_vocab() - 1)
    _ = handle
    return result


def tokenizer_bpe_handle(tokenizer: PythonObject) raises -> PythonObject:
    """UNPACK for a typed RUN outside this door (corpus tokenization): the
    loaded native handle object of a connected BpeTokenizer. The caller keeps
    the returned object alive past its RUN and reads it as a `BpeHandle`."""
    var fields = _owner(tokenizer, _bpe_context()[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[BpeHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    return handle


def tokenizer_bpe_for(vocabulary: PythonObject) raises -> PythonObject:
    var context = _bpe_context()
    var cls = py_type(vocabulary)
    if cls is context[0]:
        _ = _owner(vocabulary, context[0])
        return vocabulary
    if cls is context[1]:
        var fields = _owner(vocabulary, context[1])
        return _bpe_tokens(context[0], native_instance_item(fields, PythonObject("tokens")), context, DEVICE_INSTALL)
    var b = builtin_types()
    if cls is b[].t_list or cls is b[].t_tuple:
        if len(vocabulary) != 2:
            raise Error("TypeError: vocabulary file pair requires encoder_json and vocab_bpe")
        return _bpe_files(context[0], vocabulary[0], vocabulary[1], context, DEVICE_INSTALL)
    var result = _new(context[0])
    _ = _bpe_init(result, vocabulary, context, DEVICE_INSTALL)
    return result


def tokenizer_bpe_export(vocabulary: PythonObject) raises -> PythonObject:
    var context = _bpe_context()
    if py_type(vocabulary) is context[1]:
        var fields = _owner(vocabulary, context[1])
        var value = _trained_value(native_instance_item(fields, PythonObject("tokens")), native_instance_item(fields, PythonObject("merges")))
        var text = render_ranks(value)
        return Python.tuple(text, value.n_tokens(), "TrainedBpeVocabulary", _identity(text, value.n_tokens()))
    var tokenizer = tokenizer_bpe_for(vocabulary)
    var fields = _owner(tokenizer, context[0])
    var handle = native_instance_item(fields, _key(_K_HANDLE))
    var owner = handle.downcast_value_ptr[BpeHandle]()
    if not owner[].tok:
        raise Error("ValueError: tokenizer handle is not loaded")
    var source = _str(native_instance_item(fields, PythonObject("_source")), "vocabulary source")
    var text = ranks_text(owner[].tok.value().ranks)
    var ranks = owner[].tok.value().n_vocab() - 1
    var result = Python.tuple(text, ranks, source, _identity(text, ranks))
    _ = handle
    _ = tokenizer
    return result


def tokenizer_gather_rows(ids_all: PythonObject, output: PythonObject, batch_value: PythonObject, length_value: PythonObject, lo_value: PythonObject, modulus_value: PythonObject, base_value: PythonObject) raises -> PythonObject:
    var context = _bpe_context()[7]
    var source = neural_array_snapshot(ids_all, context)
    var target = neural_array_snapshot(output, context)
    var batch = _int(batch_value, "batch")
    var length = _int(length_value, "length")
    var lo = _int(lo_value, "lo")
    var modulus = _int(modulus_value, "modulus")
    var base = _int(base_value, "base")
    # These are private snapshots created after exact Array slot admission;
    # their owners and metadata cannot invoke user descriptors or converters.
    if String(source.dtype) != "<i4" or String(target.dtype) != "<i4" or String(source.order) != "C" or String(target.order) != "C":
        raise Error("TypeError: token row gathering requires contiguous int32 Arrays")
    if Bool(py=target._readonly) or Bool(py=target._store.readonly):
        raise Error("TypeError: token row output must have writable native storage")
    # RUN: the typed gather (core/lm_batch_run.mojo); UNPACK above, PACK the count below.
    var count = lm_gather_rows(Int(py=source._addr), Int(py=source.size), Int(py=target._addr), Int(py=target.size), batch, length, lo, modulus, base)
    _ = source
    _ = target
    _ = ids_all
    _ = output
    return PythonObject(count)


def tokenizer_public_call(operation: String, args: PythonObject, context: PythonObject) raises -> PythonObject:
    _sequence(args, "operation arguments")
    _sequence(context, "connected context")
    # The per-call encode/decode operations are matched first; every other
    # operation is a construction or metadata call (same semantics, the
    # names are distinct, so order does not change which branch runs).
    if operation == "bpe_encode":
        return _bpe_encode(args[0], args[1], args[2], _bool(args[3], "bytes_only"), _bool(args[4], "batch"), context)
    if operation == "bpe_decode":
        return _bpe_decode(args[0], args[1], _bool(args[2], "bytes_only"), _bool(args[3], "batch"), args[4], context)
    if operation == "vocab_encode":
        return _vocab_encode(args[0], args[1], args[2], args[3], _bool(args[4], "bytes_only"), context)
    if operation == "vocab_decode":
        return _vocab_decode(args[0], args[1], _bool(args[2], "bytes_only"), args[3], context)
    if operation == "connect_bpe":
        if len(context) != 9:
            raise Error("TypeError: BPE connection requires nine metadata entries")
        var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
        if state[].bpe is not None and state[].bpe is not context:
            raise Error("TypeError: BPE native context was already connected")
        _connect_error_handlers()
        # The GPU side of BpeTokenizer / BpeVocabularyTrainer(device="gpu"): resolved at the first
        # device='gpu' construction (`_bpe_gpu_ready`), never at import (as `_vocab_gpu_ready`).
        state[].bpe_gpu_refusal = String(TOKENIZER_GPU_PENDING)
        state[].bpe = context
        return PythonObject(None)
    if operation == "gather_rows":
        return tokenizer_gather_rows(args[0], args[1], args[2], args[3], args[4], args[5], args[6])
    if operation == "connect_vocab":
        if len(context) != 7 or py_type(context[0]) is not builtin_types()[].t_type:
            raise Error("TypeError: tokenizer connection requires its exact class and seven metadata entries")
        _dictionary(context[2])
        _plain(context[2])
        _native(context[4])
        _dictionary(context[5])
        var state = TOKENIZER_PUBLIC_CONNECTION.get_or_create_ptr()
        if state[].vocab is not None and state[].vocab is not context:
            raise Error("TypeError: tokenizer native context was already connected")
        _connect_error_handlers()
        # The GPU side of `Tokenizer(device="gpu")`: context[6] is the GPU tokenizer binding's
        # connection tuple; its entry is resolved here once (lane vdf2-tokmodel).
        # Resolved at the first device='gpu' call (`_vocab_gpu_ready`), never at import (lane gs-fix-2).
        state[].vocab_gpu_refusal = String(TOKENIZER_GPU_PENDING)
        state[].vocab = context
        return PythonObject(None)
    # Each public constructor's `device=` is its last item, admitted once
    # before any file or table is read (lane vdf-parallel, `_tokenizer_device`).
    if operation == "bpe_init":
        return _bpe_init(args[0], args[1], context, _tokenizer_device(args[2], context))
    if operation == "bpe_ranks":
        if args[0] is not context[0]:
            raise Error("TypeError: tokenizer factory requires its connected class")
        var device = _tokenizer_device(args[2], context)
        var result = _new(args[0])
        _ = _bpe_init(result, args[1], context, device)
        return result
    if operation == "bpe_tokens":
        if args[0] is not context[0]:
            raise Error("TypeError: tokenizer factory requires the connected BpeTokenizer class")
        return _bpe_tokens(args[0], args[1], context, _tokenizer_device(args[2], context))
    if operation == "bpe_files":
        if args[0] is not context[0]:
            raise Error("TypeError: tokenizer factory requires the connected BpeTokenizer class")
        return _bpe_files(args[0], args[1], args[2], context,
                          _tokenizer_device(args[3], context))
    if operation == "bpe_adopt":
        return _bpe_adopt(args[0], args[1], args[2], context, DEVICE_INSTALL)
    if operation == "bpe_fact":
        var fields = _owner(args[0], context[0])
        var name = _str(args[1], "fact")
        if name == "n_vocab" or name == "eot_token":
            var count = _int(native_instance_item(fields, PythonObject("_n_vocab")), "n_vocab")
            return PythonObject(count if name == "n_vocab" else count - 1)
        if name == "source":
            return PythonObject(_str(native_instance_item(fields, PythonObject("_source")), "source"))
        if name == "identity":
            var value = native_instance_item(fields, PythonObject("_identity"))
            _dictionary(value)
            _plain(value)
            return py_call(builtin_types()[].t_dict, value)
        var count = _int(native_instance_item(fields, PythonObject("_n_vocab")), "n_vocab")
        var source = _str(native_instance_item(fields, PythonObject("_source")), "source")
        return PythonObject("BpeTokenizer(n_vocab=" + String(count) + ", vocabulary=" + _py_repr(PythonObject(source)) + ")")
    if operation == "trained_init":
        return _trained_init(args[0], args[1], args[2], args[3], context)
    if operation == "trained_render" or operation == "trained_write":
        var text = _trained_render(args[0], _int(args[1], "format"), context)
        if operation == "trained_write":
            var path = native_path(args[2])
            with open(String(path), "w") as file:
                file.write(text)
            return args[2]
        return PythonObject(text)
    if operation == "trained_tokenizer":
        var fields = _owner(args[0], context[1])
        var device = _tokenizer_device(args[1], context)
        return _bpe_tokens(context[0], native_instance_item(fields, PythonObject("tokens")), context, device)
    if operation == "trained_fact":
        var fields = _owner(args[0], context[1])
        var name = _str(args[1], "fact")
        var tokens = native_instance_item(fields, PythonObject("tokens"))
        _sequence(tokens, "tokens")
        if name == "n_tokens":
            return PythonObject(len(tokens))
        if name == "identity":
            return _identity(_trained_render(args[0], 0, context), len(tokens))
        var stats = native_instance_item(fields, PythonObject("stats"))
        _dictionary(stats)
        if name == "tie_break":
            return PythonObject(_str(native_instance_item(stats, PythonObject("tie_break")), "tie_break"))
        var count = _int(native_instance_item(stats, PythonObject("n_ties_broken")), "n_ties_broken")
        if name == "n_ties_broken":
            return PythonObject(count)
        var merges = native_instance_item(fields, PythonObject("merges"))
        _sequence(merges, "merges")
        return PythonObject("TrainedBpeVocabulary(n_tokens=" + String(len(tokens)) + ", n_merges=" + String(len(merges)) + ", n_ties_broken=" + String(count) + ")")
    if operation == "trainer_init":
        return _trainer_init(args[0], args[1], args[2], args[3], context,
                             _tokenizer_device(args[4], context))
    if operation == "trainer_train":
        return _trainer_train(args[0], args[1], context)
    if operation == "trainer_repr":
        var fields = _owner(args[0], context[2])
        var size = _int(native_instance_item(fields, PythonObject("vocab_size")), "vocab_size")
        var frequency = _int(native_instance_item(fields, PythonObject("min_frequency")), "min_frequency")
        var backend = _str(native_instance_item(fields, PythonObject("backend")), "backend")
        return PythonObject("BpeVocabularyTrainer(vocab_size=" + String(size) + ", min_frequency=" + String(frequency) + ", backend=" + _py_repr(PythonObject(backend)) + ")")
    if operation == "vocab_init":
        return _vocab_init(args[0], args[1], args[2], args[3], context)
    if operation == "vocab_spelled":
        return vocab_spelled_public_binding(args[0], args[1], args[2], args[3], context)
    if operation == "vocab_pretrained":
        return vocab_pretrained_public_binding(args[0], args[1], context, context[2], args[2])
    if operation == "vocab_json":
        return vocab_json_public_binding(args[0], args[1], args[2], args[3], context, context[2], args[4])
    if operation == "vocab_pretokenize":
        return _vocab_pretokenize(args[0], args[1], context)
    if operation == "vocab_pattern":
        # `pattern_name` is total: anything but an exact str is simply not a
        # known pattern spelling (its documented None), never a refusal.
        if py_type(args[0]) is not builtin_types()[].t_str:
            return PythonObject(None)
        var name = _str(args[0], "regex")
        _dictionary(context[2])
        _plain(context[2])
        return py_get(context[2], PythonObject(name))
    if operation == "vocab_cut":
        # `device=` (lane vdf2-public), admitted before the data is read.
        var device = _cut_device(args[2], context)
        var bytes = _bytes(args[0])
        var pattern = _vocab_pattern(args[1])
        if device == DEVICE_GPU:
            return _cut_gpu(bytes, pattern)
        var offsets = pretokenize_pattern(bytes, builtin_unicode_classes(), pattern)
        return _py_int_list(offsets)
    if operation == "vocab_fact":
        var fields = _owner(args[0], context[0])
        var name = _str(args[1], "fact")
        if name == "n_vocab" or name == "n_ranks":
            return PythonObject(_int(native_instance_item(fields, PythonObject("_" + name)), name))
        var pattern = _str(native_instance_item(fields, PythonObject("pattern")), "pattern")
        var ranks = _int(native_instance_item(fields, PythonObject("_n_ranks")), "n_ranks")
        var added = native_instance_item(fields, PythonObject("added"))
        _dictionary(added)
        var source = _str(native_instance_item(fields, PythonObject("source")), "source")
        return PythonObject("Tokenizer(pattern=" + _py_repr(PythonObject(pattern)) + ", n_ranks=" + String(ranks) + ", added=" + String(len(added)) + ", source=" + _py_repr(PythonObject(source)) + ")")
    raise Error("ValueError: unknown tokenizer public operation")


def tokenizer_public_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = c_entry_args(args_ptr, 3, "TypeError: tokenizer public binding requires operation, values and context")
        var result = tokenizer_public_call(_str(args[0], "operation"), args[1], args[2])
        return result.steal_data()
    except error:
        # B3 (typed-core-L4 wave 2): pending, TypeError, RuntimeError, FileNotFoundError, else ValueError without its
        # prefix: the rungs of the hand ladder this replaced.
        return native_error_raise(error, ERR_PENDING | ERR_TYPE | ERR_RUNTIME | ERR_FILE_NOT_FOUND)
