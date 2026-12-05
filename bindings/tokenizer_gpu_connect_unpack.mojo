# SPDX-License-Identifier: Apache-2.0
"""UNPACK at import: the GPU tokenizer image's entry (`tokenizer_gpu_entry_v1`,
core/tokenizer_gpu_entry_table.mojo) resolved ONCE from the GPU tokenizer
binding's connection tuple (`mojolearn.tokenizer._gpu_binding`: the module
first, or one refusal string). Shared by the corpus door
(bindings/lm_corpus_metadata_door.mojo `corpus_gpu_connect`) and the
`models.Tokenizer` door (bindings/tokenizer_public_native_door.mojo
connect_vocab): one mechanism, read once per connection, never per call.
Import-time metadata only: no numerical work to split."""
from std.python import PythonObject
from bindings.image_identity_pack import image_identity_words_of
from bindings.py_scalars import builtin_types
from bindings.py_balanced import py_call, py_type, py_setitem
from core.entry_table import EntryRef
from core.tokenizer_gpu_entry_table import tokenizer_gpu_resolve, tokenizer_gpu_vendor_word


#: The refusal word a connection holds until the first device='gpu' call connects the GPU tokenizer
#: (`tokenizer_gpu_connection`): never raised as such, only compared.
comptime TOKENIZER_GPU_PENDING = "RuntimeError: the GPU tokenizer binding is connected at the first device='gpu' call"


def tokenizer_gpu_connection(holder: PythonObject) raises -> PythonObject:
    """The GPU tokenizer binding's connection tuple. `holder` is the one-item list
    python/mojolearn/tokenizer.py connects (`_GPU_CONNECTION`): its item is the import glue
    `_gpu_binding` until the FIRST device='gpu' call, which runs it once and keeps its tuple in the
    holder (lane gs-fix-2: `import mojolearn` loaded `_mojolearn_x_tokenizer` on every GPU box,
    test_lazy_family_import; the lazy connector form of `device_cpu_connect_late`). Later calls read
    the tuple: one type compare."""
    var bi = builtin_types()
    if py_type(holder) is bi[].t_tuple:
        return holder
    if py_type(holder) is not bi[].t_list or len(holder) != 1:
        raise Error("TypeError: GPU tokenizer connection requires its one-item holder")
    var item = holder[0]
    if py_type(item) is bi[].t_tuple:
        return item
    var got = py_call(item)
    py_setitem(holder, PythonObject(0), got)
    return got


def tokenizer_gpu_entry_connect(gpu: PythonObject, mut entry: EntryRef) raises -> String:
    """Resolve the image's entry into `entry`. Returns "" when resolved, else the words device='gpu'
    is refused with (the tuple's own string, or the connection failure); `entry` is then left as
    the caller holds it (unresolved)."""
    var bi = builtin_types()
    if py_type(gpu) is not bi[].t_tuple or len(gpu) < 1:
        raise Error("TypeError: GPU tokenizer connection requires its connection tuple")
    if py_type(gpu[0]) is bi[].t_str:
        return String(py=gpu[0])
    try:
        var module = gpu[0]
        # Lane IDR (wave 6): both words from the image's identity record (core/image_identity.mojo) when the
        # module published one; else the two exports by name, as before.
        var vendor_text = String()
        var mode = 0
        if not image_identity_words_of(module, "x_tokenizer", vendor_text, mode):
            mode = Int(py=py_call(module.x_tokenizer_numeric_mode))
            vendor_text = String(py=py_call(module.x_tokenizer_vendor))
        var vendor = tokenizer_gpu_vendor_word(vendor_text)
        entry = tokenizer_gpu_resolve(mode, vendor)
        return String("")
    except error:
        return String("ImportError: device='gpu' needs the GPU tokenizer binding, which is not connected: ") + String(error)
