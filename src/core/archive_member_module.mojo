# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MODEL FILE OF A MODULE STATE (`mojolearn-module-1`; lane verify-in-core round 3, helper P3-MF, 2026-12-08): the
save and load bodies of the module classes, which had no model file (`_save_members` refused "has no attribute
'save'", so the core verify's round trip, core/core_verify.mojo `_roundtrip_check`, checked nothing for them).

THE CLASSES (`archive_module_class`) AND HOW EACH LOADS
  import   the state made by name, then its exported blocks IMPORTED in order (the last with MEMBER_IMPORT_DONE)
           through the one tail (core/archive_member_common.mojo `archive_load_state`):
             Mamba1Block, Mamba2Block, Mamba3Block, TransformerBlock (mamba/nn_block_member.mojo: its weights, the
               blocks of its `state_dict` method's outputs, exported BY NAME; an empty optional tensor is left out)
             Conv1d, Conv2d, BatchNorm1d, BatchNorm2d, BasicBlock (x_cnn/nn_cnn_layer_member.mojo: the BY-INDEX walk,
               SCALARS then FAMILY+k, running statistics included; a None block is left out)
             LSTMRegressor, LSTMClassifier, GRURegressor, GRUClassifier, RNNRegressor, RNNClassifier
               (sequence/sequence_member.mojo: the BY-INDEX walk SCALARS, PARAMS, CURVE, FORM; a classifier's labels)
             OrthogonalMatchingPursuit, OrthogonalMatchingPursuitCV, MultiTaskElasticNet, MultiTaskLasso,
               MultiTaskElasticNetCV, MultiTaskLassoCV, RANSACRegressor, TheilSenRegressor (lane w550-a4,
               x_linear/linext_member.mojo: the BY-INDEX walk COEF, INTERCEPT, SCALARS, then the training records)
  deliver  the state made by name, then its `load_state_dict` method called with the saved arrays BY NAME (the
           member has no IMPORT: sequence/nn_graph_layer_member.mojo):
             GCNConv, SAGEConv (the arrays of their `state_dict` method's RESULT, by its field names)
             MoEBlock (router [E, D], gate_up_proj [E, 2F, D], down_proj [E, D, F] in their true shapes: its
               load_state_dict checks the exact 3-D shapes)
  The pools, Dropout2d and the adaptive pools are not served: their transient blocks (a forward's indices_, mask_)
  are refused by their IMPORT without a forward, so their save keeps the "no attribute 'save'" refusal.

THE FILE (one ZIP through the core's one writer `archive_zip_bytes`, members in name order)
  estimator      the class name                       format    "mojolearn-module-1"
  numeric_mode   "identical" / "fast"                  load      "import" / "deliver"
  params         text, one line per construct value of the record (header line "#mojolearn-module-1 params"; device
                 and numeric_mode left out: the load sets them; a parameter the schema reads as named arrays left
                 out: its arrays are the blocks), `name<TAB>kind<TAB>value...`:
                   i INT (the exact int64)   f FLOAT (the float64's bits as a decimal int64: exact)   b BOOL 0 / 1
                   s TEXT   t TEXTS (the items joined by U+001F)   (a text holding a TAB or newline is left out)
                   n NONE (then its integer word: given or left out)
                   q NUMBERS (comma-separated float64 bits <TAB> comma-separated exact ints <TAB> integer word)
                   a ARRAY (cols <TAB> comma-separated float64 bits <TAB> comma-separated exact ints <TAB> integer word)
                   d DICT (the key count, then U+001F before each text key <TAB> float64 bits <TAB> exact ints <TAB>
                     integer word; count 0: an empty dict or numeric keys, held in the bits as the value says)
                 any other kind is refused in words at the save (the tree formats, which write the same text as their
                 `params` member, leave it out instead: `archive_params_text`'s `strict`)
  import:  block_000 ... (each exported block's words, its dtype, shape [rows, cols]); blocks (int64: each block's
           NAME as the member's walk / the state_dict outputs give it, in import order); classes (a classifier);
           fitted_shape (int64 [features, outputs, classes] when the record keeps one)
  deliver: w_000 ... (each array in its true shape, float32); names (text: each array's load_state_dict key, one a
           line)

COST: once per save or load; the blocks are copied once into the file's owned members (data movement, no compute).
Serial by nature: a member walk of a handful of blocks. Python-free; imports nothing of bindings/.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import archive_i64
from core.native_archive_write import NativeArchiveMember, archive_string, archive_owned
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_OP_FREE, MEMBER_BLOCK_BY_INDEX,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_FAMILY_QUERY, MEMBER_F32, MEMBER_NONE, MEMBER_HOME_HOST,
)
from core.member_families import MEMBER_FAMILY_NN_BLOCK
from core.member_host_door import MemberNamed, member_host_call
from core.member_lent import lent_owned
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_NAMED_ARRAYS,
)
from core.result_store import ResultArray
from core.archive_member_common import (
    ArchiveLoad, ArchiveBlock, archive_block_of, archive_block_count, archive_dtype_word, archive_is_fast,
    archive_saved_mode, archive_saved_text, archive_i64_vector, archive_classes_member, archive_load_classes,
    archive_f64_at, archive_value_int, archive_value_float, archive_value_bool,
    archive_value_text, archive_load_mode_none, archive_value_whole, archive_shape_whole,
)
from core.archive_load_state import archive_load_state  # the one load tail (lane w55-layers: its own module)

#: The format tag (core/archive_member_entry.mojo `archive_class_format`, `_load_of`).
comptime ARCHIVE_MODULE_FORMAT = "mojolearn-module-1"

comptime _HEADER = "#mojolearn-module-1 params"


def archive_module_class(name: String) -> Bool:
    """A class whose model file is `mojolearn-module-1` (module note). One compare chain, once per ask."""
    return (name == "Mamba1Block" or name == "Mamba2Block" or name == "Mamba3Block" or name == "TransformerBlock"
            or name == "Conv1d" or name == "Conv2d" or name == "BatchNorm1d" or name == "BatchNorm2d"
            or name == "BasicBlock" or name == "LSTMRegressor" or name == "LSTMClassifier" or name == "GRURegressor"
            or name == "GRUClassifier" or name == "RNNRegressor" or name == "RNNClassifier" or name == "LabelEncoder"
            or _linext_class(name) or _delivers(name))


def _linext_class(name: String) -> Bool:
    """The LinearExt family's classes (lane w550-a4, x_linear/linext_member.mojo): the BY-INDEX walk (COEF, INTERCEPT,
    SCALARS, then the training records: alphas_, mse_path_, inlier_mask_, n_iter_), loaded by IMPORT."""
    return (name == "OrthogonalMatchingPursuit" or name == "OrthogonalMatchingPursuitCV"
            or name == "MultiTaskElasticNet" or name == "MultiTaskLasso" or name == "MultiTaskElasticNetCV"
            or name == "MultiTaskLassoCV" or name == "RANSACRegressor" or name == "TheilSenRegressor")


def _delivers(name: String) -> Bool:
    """A class loaded by delivering its arrays to its load_state_dict (its member has no IMPORT)."""
    return name == "GCNConv" or name == "SAGEConv" or name == "MoEBlock"


def _saves_labels(name: String) -> Bool:
    """These models keep their class values in the owner record, separately from their fitted blocks."""
    return name == "LSTMClassifier" or name == "GRUClassifier" or name == "RNNClassifier" or name == "LabelEncoder"


def _numbered(prefix: String, i: Int) -> String:
    """`prefix` and `i` as three digits (block_000): name order is index order."""
    var digits = String(i)
    while digits.byte_length() < 3:  # small-loop(at most two pad digits)
        digits = "0" + digits
    return prefix + digits


def _not_held(saved: String) -> Error:
    return Error("ValueError: mojolearn: the model bytes were saved by " + saved + ", which "
        + String(ARCHIVE_MODULE_FORMAT) + " does not hold")


# ---- the schema's method words ----

struct _MethodWords(Movable):
    """A method's member operation, query and RESULT export blocks (read once from the schema)."""
    var op: Int
    var query: Int
    var blocks: List[Int]

    def __init__(out self, op: Int, query: Int, var blocks: List[Int]):
        self.op = op
        self.query = query
        self.blocks = blocks^


def _method_words(index: Int, name: String) raises -> _MethodWords:
    """Method `name` of schema estimator `index`, refused in words when the schema has none."""
    ref e = schema_estimator_ref(index)[]
    for m in range(len(e.methods)):  # small-loop(the estimator's methods, once per save or load)
        if e.methods[m].name == name:
            return _MethodWords(e.methods[m].op, e.methods[m].query, e.methods[m].out_blocks.copy())
    raise Error("RuntimeError: mojolearn core: " + e.name + " has no method " + name + ", which its model file "
        + String(ARCHIVE_MODULE_FORMAT) + " needs")


def _named_arrays_param(index: Int, name: String) raises -> Bool:
    """Parameter `name` is read as named arrays (a block's weights: carried by the file's blocks, not its params)."""
    ref e = schema_estimator_ref(index)[]
    for p in range(len(e.params)):  # small-loop(the estimator's parameters, once per save)
        if e.params[p].name == name:
            return e.params[p].reads == SCHEMA_NAMED_ARRAYS
    return False


# ---- the params text ----

def _bits(numbers: List[Float64]) -> String:
    var text = String("")
    for j in range(len(numbers)):  # small-loop(a parameter's elements, once per save)
        if j > 0:
            text += ","
        text += String(Int(bitcast[DType.int64](numbers[j])))
    return text^


def _ints(words: List[Int64]) -> String:
    var text = String("")
    for j in range(len(words)):  # small-loop(a parameter's exact elements, once per save)
        if j > 0:
            text += ","
        text += String(Int(words[j]))
    return text^


def _plain(text: String) -> Bool:
    """A text the params line carries (no TAB, no newline)."""
    return text.find("\t") < 0 and text.find("\n") < 0


def archive_params_text(record: MemberSchemaRecord, strict: Bool) raises -> String:
    """The record's construct values as the file's params text (`archive_params_text_except`, nothing else left
    out). Once per save."""
    return archive_params_text_except(record, strict, String(""))


def archive_params_text_except(record: MemberSchemaRecord, strict: Bool, carried: String) raises -> String:
    """The record's construct values as the file's params text (module note). Shared (lane fix-trees-meta, smoke
    2afcec3334: the trees' files held no settings, so a loaded forest or GBDT answered another member digest): the
    tree formats write the same text as their `params` member (xtrees/archive_member_trees.mojo,
    gbdt/archive_member_gbdt.mojo). `strict`: a value of a kind the text does not carry is refused in words (the
    module file); False leaves it out (the tree formats, whose files held no settings before: a save never refused
    for one). A DICT (GBDT's class_weights) is carried as `d`. `carried` ("" none): the one parameter the format
    carries in a member of its own and its load always puts from there (a forest's inference_engine from its tag, a
    GBDT's loss from its `loss` member), left out of the text: (lane roundtrip-trees, smoke 17b5d89640: 225 tree lanes
    refused "the model file saved again from its loaded state differs / holds N bytes") written here as well, it came
    back from the load FIRST (another key order: the second save's text listed it first) or, when the fit was made
    without it, came back at all (one line more); so a loaded state saved again wrote another params text. One
    compare per value, once per save.

    ORDER (lane audit-roundtrip): the lines are written in NAME order (String byte order), never in the record's
    order, which is the history of the construction and set_params calls: two states of the same settings given in
    another order wrote other bytes, and a load (which puts the format's own values first, then the text's) could
    reorder them. One insertion of each line into a name-ordered index, once per save (a few tens of names)."""
    var names = List[String]()
    var lines = List[String]()
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per save)
        var name = record.keys[k].copy()
        if name == "device" or name == "numeric_mode" or name == carried or _named_arrays_param(record.index, name):
            continue
        var v = lent_owned(record.values[k])  # a LENT array read into an owned value (the save writes its words)
        var line = name + "\t"
        if v.kind == SCHEMA_VALUE_INT:
            line += "i\t" + String(Int(v.integer))
        elif v.kind == SCHEMA_VALUE_FLOAT:
            line += "f\t" + String(Int(bitcast[DType.int64](v.number)))
        elif v.kind == SCHEMA_VALUE_BOOL:
            line += "b\t" + (String("1") if (v.integer != 0 or v.number != 0.0) else String("0"))
        elif v.kind == SCHEMA_VALUE_TEXT:
            if not _plain(v.text):
                continue
            line += (String("t\t") if len(v.texts) > 0 else String("s\t")) + v.text
        elif v.kind == SCHEMA_VALUE_NONE:
            line += "n\t" + String(Int(v.integer))
        elif v.kind == SCHEMA_VALUE_NUMBERS:
            line += "q\t" + _bits(v.numbers) + "\t" + _ints(v.exact) + "\t" + String(Int(v.integer))
        elif v.kind == SCHEMA_VALUE_ARRAY:
            line += ("a\t" + String(v.cols) + "\t" + _bits(v.numbers) + "\t" + _ints(v.exact) + "\t"
                + String(Int(v.integer)))
        elif v.kind == SCHEMA_VALUE_DICT:
            # d DICT: the key count, then each text key after a U+001F (0: numeric keys, held in `numbers` as the
            # value says) <TAB> the float64 bits <TAB> the exact ints <TAB> the integer word. The count keeps an empty
            # dict, an empty-string key and a numeric-key dict apart (audit fix-trees-meta: the joined keys alone
            # read one '' key back as a numeric-key dict)
            var joined = String(len(v.keys))
            var plain = True
            for j in range(len(v.keys)):  # small-loop(a dict parameter's keys, once per save)
                joined += chr(0x1F)
                joined += v.keys[j]
                if not _plain(v.keys[j]) or v.keys[j].find(chr(0x1F)) >= 0:
                    plain = False
            if not plain:
                if strict:
                    raise Error("ValueError: mojolearn " + record.name + ".save: parameter " + name + " holds a "
                        + "dict key the file does not carry")
                continue
            line += ("d\t" + joined + "\t" + _bits(v.numbers) + "\t" + _ints(v.exact) + "\t"
                + String(Int(v.integer)))
        else:
            if not strict:
                continue  # a tree format's file: a value of another kind is left out (docstring)
            raise Error("ValueError: mojolearn " + record.name + ".save: parameter " + name + " holds a value the "
                + "module file does not carry")
        names.append(name^)
        lines.append(line^)
    var order = List[Int]()
    for i in range(len(names)):  # small-loop(the written values, once per save)
        var at = len(order)
        order.append(i)
        while at > 0 and names[i] < names[order[at - 1]]:  # small-loop(one insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    var text = String(_HEADER) + "\n"
    for j in range(len(order)):  # small-loop(the written values, in name order)
        text += lines[order[j]] + "\n"
    return text^


def _f64_list(text: String) raises -> List[Float64]:
    var values = List[Float64]()
    if text.byte_length() == 0:
        return values^
    var parts = text.split(",")
    for j in range(len(parts)):  # small-loop(a parameter's elements, once per load)
        values.append(bitcast[DType.float64](Int64(atol(String(parts[j])))))
    return values^


def _i64_list(text: String) raises -> List[Int64]:
    var values = List[Int64]()
    if text.byte_length() == 0:
        return values^
    var parts = text.split(",")
    for j in range(len(parts)):  # small-loop(a parameter's exact elements, once per load)
        values.append(Int64(atol(String(parts[j]))))
    return values^


def _bad_params(line: String) -> Error:
    return Error("ValueError: mojolearn: the model bytes hold a params line '" + line + "' that "
        + String(ARCHIVE_MODULE_FORMAT) + " does not write")


def archive_put_params(mut load: ArchiveLoad, text: String) raises:
    """The params text's values put back as the construction's named values (module note). Shared with the tree
    formats (`archive_params_text`): a name the format's own load already put (a forest's inference_engine from its
    tag, a GBDT's loss from its `loss` member; a save of this layout leaves it out of the text,
    `archive_params_text_except`) keeps that value and is not put twice. Once per load."""
    var lines = text.split("\n")
    for i in range(len(lines)):  # small-loop(the saved parameters, once per load)
        var line = String(lines[i])
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var f = line.split("\t")
        if len(f) < 3:
            raise _bad_params(line)
        var name = String(f[0])
        var kind = String(f[1])
        var value = String(f[2])
        var already = False
        for k in range(len(load.keys)):  # small-loop(the values the format's load put: a few)
            if load.keys[k] == name:
                already = True
                break
        if already:
            continue
        if kind == "i":
            load.put(name, archive_value_int(atol(value)))
        elif kind == "f":
            load.put(name, archive_value_float(bitcast[DType.float64](Int64(atol(value)))))
        elif kind == "b":
            load.put(name, archive_value_bool(value == "1"))
        elif kind == "s":
            load.put(name, archive_value_text(value))
        elif kind == "t":
            var texts = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy())
            var items = value.split(chr(0x1F))
            for j in range(len(items)):  # small-loop(the TEXTS items)
                texts.texts.append(String(items[j]))
            load.put(name, texts^)
        elif kind == "n":
            load.put(name, SchemaValue(SCHEMA_VALUE_NONE, 0.0, Int64(atol(value)), String("")))
        elif kind == "q":
            if len(f) < 5:
                raise _bad_params(line)
            var numbers = SchemaValue(_f64_list(value))
            numbers.exact = _i64_list(String(f[3]))
            numbers.integer = Int64(atol(String(f[4])))
            load.put(name, numbers^)
        elif kind == "a":
            if len(f) < 6:
                raise _bad_params(line)
            var array = SchemaValue(SCHEMA_VALUE_ARRAY, _f64_list(String(f[3])), Int(atol(value)), List[String]())
            array.exact = _i64_list(String(f[4]))
            array.integer = Int64(atol(String(f[5])))
            archive_value_whole(array)
            load.put(name, array^)
        elif kind == "d":
            if len(f) < 6:
                raise _bad_params(line)
            var keys = List[String]()
            var items = value.split(chr(0x1F))
            if len(items) < 1 or atol(String(items[0])) != len(items) - 1:
                raise _bad_params(line)  # the key count disagrees with the keys (a file this writer did not make)
            for j in range(1, len(items)):  # small-loop(the dict's keys)
                keys.append(String(items[j]))
            var mapping = SchemaValue(SCHEMA_VALUE_DICT, _f64_list(String(f[3])), 0, keys^)
            mapping.exact = _i64_list(String(f[4]))
            mapping.integer = Int64(atol(String(f[5])))
            archive_value_whole(mapping)
            load.put(name, mapping^)
        else:
            raise _bad_params(line)


# ---- a state's blocks ----

struct _Exported(Movable):
    """One exported block: its host view and its NAME (MEMBER_BLOCK_*) as the member answered it."""
    var view: MemberMatrix
    var block: Int

    def __init__(out self, view: MemberMatrix, block: Int):
        self.view = view
        self.block = block


def _export(plan: MemberPlan, state: Int, block: Int, by_index: Bool, est: String) raises -> _Exported:
    """Block `block` (by index or by name) of `state` as a host view and its name, refused in the member's words."""
    var call = MemberCall(plan.route, state)
    call.block = block
    call.flags = MEMBER_BLOCK_BY_INDEX if by_index else 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.given() and call.dst.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core: " + est + " exports block " + String(call.block)
            + " off the host; its model file is written from host words")
    return _Exported(call.dst, call.block)


def _held(view: MemberMatrix) -> Bool:
    """The view holds words (a None block or an empty optional tensor is left out of the file)."""
    return view.dtype != MEMBER_NONE and view.rows > 0 and view.cols > 0 and view.data != 0


def _view_bytes(view: MemberMatrix) -> List[UInt8]:
    """The view's rows x cols words, row-major, copied once (the file owns them: a later export may replace the
    member's export words)."""
    var width = view.element_bytes()
    var row_bytes = view.cols * width
    var bytes = List[UInt8](length=view.rows * row_bytes, fill=0)
    var stride = view.stride if view.stride > 0 else view.cols
    for r in range(view.rows):  # data movement: the block's rows into the file's member, once per save
        var at = view.data + (view.offset + r) * stride * width
        unsafe_memcpy(dest=bytes.unsafe_ptr() + r * row_bytes,
            src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at), count=row_bytes)
    return bytes^


def _block_member(name: String, view: MemberMatrix) raises -> NativeArchiveMember:
    var word = archive_dtype_word(view.dtype)
    var shape: List[Int] = [view.rows, view.cols]
    return archive_owned(name, word, shape^, view.element_bytes(), _view_bytes(view))


def _head(mut members: List[NativeArchiveMember], est: String, how: String):
    """estimator, format, load (in name order; numeric_mode and params follow later in the order)."""
    members.append(archive_string(String("estimator"), est))
    members.append(archive_string(String("format"), String(ARCHIVE_MODULE_FORMAT)))
    members.append(archive_string(String("load"), how))


def _mode_text(plan: MemberPlan) -> String:
    return String("fast") if archive_is_fast(plan) else String("identical")


# ---- the save ----

def archive_save_module(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """The `mojolearn-module-1` members of `state` (module note), in name order."""
    var est = record.name.copy()
    if not archive_module_class(est):
        raise Error("AttributeError: '" + est + "' object has no attribute 'save'")
    var params = archive_params_text(record, True)  # a value the file does not carry is refused before any block is read
    if _delivers(est):
        return _save_deliver(plan, record, state, est, params)
    return _save_import(plan, record, state, est, params)


def _save_import(plan: MemberPlan, record: MemberSchemaRecord, state: Int, est: String,
                 params: String) raises -> List[NativeArchiveMember]:
    var members = List[NativeArchiveMember]()
    var ids = List[Int]()
    if plan.family == MEMBER_FAMILY_NN_BLOCK:
        # the weights: the state_dict method's RESULT blocks, by name (the member refuses an export by index)
        var method = _method_words(record.index, String("state_dict"))
        for k in range(len(method.blocks)):  # driver-loop: over the block's weight tensors (at most twenty)
            if method.blocks[k] < 0:
                continue
            var got = _export(plan, state, method.blocks[k], False, est)
            if not _held(got.view):
                continue  # an optional tensor the block does not hold
            members.append(_block_member(_numbered("block_", len(ids)), got.view))
            ids.append(got.block)
    else:
        # the member's own walk by index (SCALARS then its family blocks), refused in its words when unfitted
        var count = archive_block_count(plan, state)
        for i in range(count):  # driver-loop: over the state's exported blocks (a handful)
            var got = _export(plan, state, i, True, est)
            if not _held(got.view):
                continue  # a None block (no gradient yet, untracked statistics)
            members.append(_block_member(_numbered("block_", len(ids)), got.view))
            ids.append(got.block)
    if len(ids) == 0:
        raise Error("ValueError: mojolearn " + est + ".save: the state holds no block to save (load its weights or "
            + "fit it first)")
    if len(ids) > 999:
        raise Error("RuntimeError: mojolearn core: " + est + " exports " + String(len(ids)) + " blocks; the module "
            + "file numbers at most 999")
    members.append(archive_i64_vector(String("blocks"), ids))
    if _saves_labels(est):
        members.append(archive_classes_member(plan, record, state, String("classes")))
    members.append(archive_string(String("estimator"), est))
    if len(record.fitted_shape) == 3:
        members.append(archive_i64_vector(String("fitted_shape"), record.fitted_shape))
    members.append(archive_string(String("format"), String(ARCHIVE_MODULE_FORMAT)))
    members.append(archive_string(String("load"), String("import")))
    members.append(archive_string(String("numeric_mode"), _mode_text(plan)))
    members.append(archive_string(String("params"), params))
    return members^


def _save_deliver(plan: MemberPlan, record: MemberSchemaRecord, state: Int, est: String,
                  params: String) raises -> List[NativeArchiveMember]:
    var names = List[String]()
    var arrays = List[NativeArchiveMember]()
    if est == "MoEBlock":
        # the three weights in their true shapes, D F E from SCALARS [D, F, E, k, norm_topk_prob]
        var scalars = _export(plan, state, MEMBER_BLOCK_SCALARS, False, est)
        var d = Int(archive_f64_at(scalars.view, 0, est))
        var f = Int(archive_f64_at(scalars.view, 1, est))
        var e = Int(archive_f64_at(scalars.view, 2, est))
        var shapes: List[List[Int]] = [[e, d], [e, 2 * f, d], [e, d, f]]
        var keys: List[String] = ["router", "gate_up_proj", "down_proj"]
        for j in range(3):  # driver-loop: over the three weights
            var got = _export(plan, state, MEMBER_BLOCK_FAMILY + j, False, est)
            var want = 1
            for a in range(len(shapes[j])):  # small-loop(rank)
                want *= shapes[j][a]
            if got.view.dtype != MEMBER_F32 or got.view.rows * got.view.cols != want:
                raise Error("ValueError: mojolearn MoEBlock.save: " + keys[j] + " holds a shape the block does not "
                    + "take (its load_state_dict refuses it)")
            arrays.append(archive_owned(_numbered("w_", j), String("<f4"), shapes[j].copy(), 4,
                                        _view_bytes(got.view)))
            names.append(keys[j])
    else:
        # GCNConv / SAGEConv: their state_dict's RESULT fields (PyG's names, copies), in its order
        var method = _method_words(record.index, String("state_dict"))
        var call = MemberCall(plan.route, state)
        call.flags = MEMBER_FAMILY_QUERY
        call.block = method.query
        var kept = List[ResultArray]()
        member_host_call(plan, record, method.op, call, List[String](), List[SchemaValue](), MemberMatrix(), kept)
        for j in range(len(kept)):  # driver-loop: over the layer's named tensors
            ref field = kept[j]
            if field.dtype != MEMBER_F32:
                raise Error("RuntimeError: mojolearn core: " + est + ".state_dict field '" + field.name
                    + "' is not float32")
            var shape = List[Int]()
            if field.rank > 2:
                shape = field.shape.copy()
            else:
                shape.append(field.rows)
                if field.rank == 2:
                    shape.append(field.cols)
            var n = field.count() * 4
            var bytes = List[UInt8](length=n, fill=0)
            if n > 0:
                unsafe_memcpy(dest=bytes.unsafe_ptr(), src=field.data.unsafe_ptr(), count=n)
            arrays.append(archive_owned(_numbered("w_", j), String("<f4"), shape^, 4, bytes^))
            names.append(field.name.copy())
        _ = len(kept)
    if len(names) == 0:
        raise Error("ValueError: mojolearn " + est + ".save: the layer holds no tensor to save")
    var listed = String("")
    for j in range(len(names)):  # small-loop(the layer's tensor names)
        if j > 0:
            listed += "\n"
        listed += names[j]
    var members = List[NativeArchiveMember]()
    _head(members, est, String("deliver"))
    members.append(archive_string(String("names"), listed))
    members.append(archive_string(String("numeric_mode"), _mode_text(plan)))
    members.append(archive_string(String("params"), params))
    for j in range(len(arrays)):  # small-loop(the layer's tensors: moved into the file's list)
        var item = archive_string(String(""), String(""))
        swap(item, arrays[j])
        members.append(item^)
    return members^


# ---- the load ----

def _find(members: List[NativeArchiveDecoded], name: String) -> Int:
    for i in range(len(members)):  # small-loop(the file's members, once per lookup)
        if members[i].name == name:
            return i
    return -1


def _need(members: List[NativeArchiveDecoded], name: String) raises -> Int:
    var at = _find(members, name)
    if at < 0:
        raise Error("ValueError: mojolearn: the model bytes hold no '" + name + "' (" + String(ARCHIVE_MODULE_FORMAT)
            + " writes it)")
    return at


def archive_module_delivers(members: List[NativeArchiveDecoded]) raises -> Bool:
    """The file loads by delivering arrays to load_state_dict (its `load` text is "deliver")."""
    return archive_saved_text(members, String("load")) == "deliver"


def _load_head(members: List[NativeArchiveDecoded], saved: String, how: String) raises -> ArchiveLoad:
    """The checks every module load makes first (the class, its load form), then the class made with its saved
    numeric mode and construct values."""
    if not archive_module_class(saved) or _delivers(saved) != (how == "deliver"):
        raise _not_held(saved)
    var form = archive_saved_text(members, String("load"))
    if form != how:
        raise Error("ValueError: mojolearn: the model bytes load a " + saved + " by '" + form + "'; "
            + String(ARCHIVE_MODULE_FORMAT) + " loads it by '" + how + "'")
    var load = ArchiveLoad(saved.copy())
    load.mode = archive_saved_mode(members)
    archive_put_params(load, archive_saved_text(members, String("params")))
    return load^


def archive_load_module(members: List[NativeArchiveDecoded], saved: String) raises -> ArchiveLoad:
    """An `import` module file as the one tail's load: the saved blocks imported in order (the last completes the
    state), a classifier's labels, the fitted shape. The blocks borrow the decoded members' words (the caller keeps
    them alive past the load)."""
    var load = _load_head(members, saved, String("import"))
    var at = _need(members, String("blocks"))
    if members[at].layout.kind != 0 or members[at].layout.dtype != "<i8":
        raise Error("ValueError: mojolearn: the model bytes' 'blocks' is not an int64 vector")
    var n = members[at].layout.count
    for i in range(n):  # driver-loop: over the saved blocks (a handful), in import order
        var b = _need(members, _numbered("block_", i))
        ref shape = members[b].layout.shape
        if len(shape) != 2:
            raise Error("ValueError: mojolearn: the model bytes' '" + members[b].name + "' is not a matrix")
        load.block(archive_block_of(archive_i64(members[at], i), members[b], shape[0], shape[1]))
    var c = _need(members, String("classes")) if saved == "LabelEncoder" else _find(members, String("classes"))
    if c >= 0:
        archive_load_classes(load, members[c])
        load.classes = load.labels_count
    var s = _find(members, String("fitted_shape"))
    if s >= 0 and members[s].layout.kind == 0 and members[s].layout.dtype == "<i8" and members[s].layout.count == 3:
        load.fitted_shape(archive_i64(members[s], 0), archive_i64(members[s], 1), archive_i64(members[s], 2))
        archive_shape_whole(load.shape)
    return load^


def _free_named(made: MemberNamed):
    var free = MemberCall(made.plan.route, made.state)
    try:
        _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
    except:
        pass  # best effort: the first refusal is raised


def archive_load_module_deliver(members: List[NativeArchiveDecoded], saved: String,
                                device: Int) raises -> MemberNamed:
    """A `deliver` module file: the layer made by name from the saved values on `device` (the one tail with no
    blocks: construction, device, mode), then its load_state_dict called with the saved arrays by name, as Python's
    construction and load_state_dict. The state is freed on a refusal."""
    var load = _load_head(members, saved, String("deliver"))
    # w49-native (wave49-core-causes entry 5: identity.nn-ep-moe / GCNConv / SAGEConv model-file lanes): the w31-bc
    # numeric_mode None mark, as core/archive_member_entry.mojo `_made_of` applies it to every other format (this form
    # returns before that hook, so its resave lost the mark). One scan of the member names per load
    archive_load_mode_none(load, members)
    var listed = archive_saved_text(members, String("names"))
    var names = List[String]()
    var lines = listed.split("\n")
    for i in range(len(lines)):  # small-loop(the layer's tensor names)
        if String(lines[i]).byte_length() > 0:
            names.append(String(lines[i]))
    var made = archive_load_state(load^, device)
    # a layer given its weights holds no fit (the tail marks every load fitted): as Python's construction and
    # load_state_dict leave it
    made.record.fitted = False
    try:
        _deliver(made, members, names)
    except error:
        _free_named(made)
        raise error^
    return made^


def _deliver(made: MemberNamed, members: List[NativeArchiveDecoded], names: List[String]) raises:
    """load_state_dict(arrays by name) on the made layer: each saved array in its true shape, float32, its key a
    NUL-ended name (MemberCall.array_keys), as core/core_verify.mojo `_run_method` hands a named method's arrays."""
    var method = _method_words(made.record.index, String("load_state_dict"))
    var blocks = List[ArchiveBlock]()
    var ranks = List[Int64]()
    var extents = List[List[Int64]]()
    var dtypes = List[Int64]()
    var key_bufs = List[List[UInt8]]()
    for j in range(len(names)):  # driver-loop: over the layer's saved tensors
        var at = _need(members, _numbered("w_", j))
        if members[at].layout.kind != 0 or members[at].layout.dtype != "<f4":
            raise Error("ValueError: mojolearn: the model bytes' '" + members[at].name + "' is not float32")
        var dims = members[at].layout.shape.copy()
        var rows = dims[0] if len(dims) > 0 else 1
        var cols = 1
        for a in range(1, len(dims)):  # small-loop(rank)
            cols *= dims[a]
        blocks.append(archive_block_of(0, members[at], rows, cols))
        var ext = List[Int64]()
        for a in range(len(dims)):  # small-loop(rank)
            ext.append(Int64(dims[a]))
        extents.append(ext^)
        ranks.append(Int64(len(dims)))
        dtypes.append(Int64(MEMBER_F32))
        var raw = names[j].as_bytes()
        var key = List[UInt8](capacity=len(raw) + 1)
        for b in range(len(raw)):  # small-loop(one tensor name's bytes)
            key.append(raw[b])
        key.append(UInt8(0))
        key_bufs.append(key^)
    var ptrs = List[Int]()
    var shapes = List[Int]()
    var key_ptrs = List[Int]()
    for j in range(len(blocks)):  # small-loop(the tensors): addresses once the lists stop growing
        ptrs.append(blocks[j].data)
        shapes.append(Int(extents[j].unsafe_ptr()))
        key_ptrs.append(Int(key_bufs[j].unsafe_ptr()))
    var call = MemberCall(made.plan.route, made.state)
    call.arrays = Int(ptrs.unsafe_ptr())
    call.array_count = len(ptrs)
    call.array_ranks = Int(ranks.unsafe_ptr())
    call.array_shapes = Int(shapes.unsafe_ptr())
    call.array_dtypes = Int(dtypes.unsafe_ptr())
    call.array_keys = Int(key_ptrs.unsafe_ptr())
    call.flags = MEMBER_FAMILY_QUERY
    call.block = method.query
    var kept = List[ResultArray]()
    member_host_call(made.plan, made.record, method.op, call, List[String](), List[SchemaValue](), MemberMatrix(), kept)
    _ = len(blocks)  # the call read the arrays through their addresses: alive past it (AGENTS.md part 6)
    _ = len(ranks)
    _ = len(extents)
    _ = len(dtypes)
    _ = len(key_bufs)
    _ = len(ptrs)
    _ = len(shapes)
    _ = len(key_ptrs)
    _ = len(kept)
