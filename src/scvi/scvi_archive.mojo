# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SCVI'S MODEL FILE IN CORE (lane nn-scvi, 2026-12-07): the `<dir>/<prefix>model.npz` file SCVI.save writes and
SCVI.load reads (bindings/scvi_pyapi_door.mojo `_save` :429-462 and `_load` :465-510, format "mojolearn-scvi-1"),
written and read here with the core's NPY / ZIP writer and reader (core/native_archive_write.mojo,
core/native_archive_read.mojo), so a file the Python package saved loads through C and the reverse: ONE format.

THE MEMBERS, in the order NumPy's `savez(path, **members)` writes the door's dict: `format` (0-d '<U16'), `params`
(float32 vector), `n_genes`, `n_batch`, `n_labels`, `n_epochs` (0-d int64: a Python int), `loss_curve` (float32),
`validation_curve` (float32, only when the model has one), one `init_<name>` per constructor setting that is not None
(a Python int '<i8', float '<f8', bool '|b1', str '<U<n>', 0-d each) in the constructor's order, `init_none` (the names
of the settings that are None, '<U<longest>' vector; an empty one is '<U1' of shape (0,), as `numpy.array([],
dtype=str)`). The settings come from the state's NEW words (autograd/scvi_schema.mojo): the value a word holds is the
one the constructor was given (an int setting as an int, a float setting as a float); `device` as the constructor was
given it (leftovers3: the member keeps that text, core/member_state_ops.mojo; None when none was given).

READ (`scvi_file_read`): the door's order and words: the format member checked first, then the four counts
(`.item()` of each), the arrays, the settings (init_<name>, or None when named by init_none), then its set_state's
checks (`_int` of the counts, `_config_words`' checks of every setting: autograd/scvi_schema.mojo
`scvi_setting_word`, the parameter count against the settings). A missing member is NumPy's KeyError text.

COST: once per save or load: the parameters are written from the state's own words (borrowed, no copy) and read
into the state's one vector (one copy out of the file's bytes, as NumPy's load makes one). Serial by nature (a few
dozen members; the ZIP records are prepared across the host's cores by the writer).
"""
from std.memory import unsafe_memcpy, bitcast
from core.native_archive_span import ArchiveSpan
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_uint
from core.native_archive_read import NativeArchiveDecoded, native_archive_read
from core.native_archive_fields import native_archive_field_index  # lane untangle-front: moved unchanged
from core.archive_member_common import (
    archive_zip_bytes, ARCHIVE_C_PYTHON_MINOR, ARCHIVE_C_PYTHON_MICRO, ArchiveLoad, ArchiveBlock, archive_block_f64,
)
from core.member_dtypes import MEMBER_F32
from core.abi.abi_core import MEMBER_BLOCK_SCALARS
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
)
from scvi.scvi_schema import (
    SCVI_FILE_FORMAT, SCVI_W_HIDDEN, SCVI_W_LATENT, SCVI_W_LAYERS, SCVI_W_DROPOUT,
    SCVI_W_DISPERSION, SCVI_W_LIKELIHOOD, SCVI_W_LATENT_DIST, SCVI_W_OBSERVED_LIB, SCVI_W_ENCODE_COV,
    SCVI_W_DEEP_INJECT, SCVI_W_BATCH_NORM, SCVI_W_LAYER_NORM, SCVI_W_MAX_EPOCHS, SCVI_W_BATCH_SIZE,
    SCVI_W_TRAIN_SIZE, SCVI_W_VALIDATION_SIZE, SCVI_W_SHUFFLE, SCVI_W_EARLY, SCVI_W_PATIENCE, SCVI_W_MIN_DELTA,
    SCVI_W_CHECK_VAL, SCVI_W_LR, SCVI_W_WEIGHT_DECAY, SCVI_W_EPS, SCVI_W_KL_EPOCHS, SCVI_W_KL_STEPS, SCVI_W_MAX_KL,
    SCVI_W_MIN_KL, SCVI_W_WARM, SCVI_W_SEED_LO, SCVI_W_SEED_HI, scvi_init_names, scvi_dispersion_names,
    scvi_likelihood_names, scvi_latent_names, scvi_norm_names, scvi_setting_word, scvi_default_words,
    scvi_value_int,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct ScviSaved(Movable):
    """A model file's content in the member's terms: the NEW words of its settings (words 0 .. 31; the defaults
    under any setting the file does not name), the fitted vector, the counts, the curves."""
    var words: List[Float64]
    var params: List[Float32]
    var genes: Int
    var batches: Int
    var labels: Int
    var epochs: Int
    var loss: List[Float32]
    var validation: List[Float32]
    var has_validation: Bool
    var device: String  # leftovers3: init_device ("" None)

    def __init__(out self):
        self.device = String("")
        self.words = scvi_default_words()
        self.params = List[Float32]()
        self.genes = 0
        self.batches = 1
        self.labels = 1
        self.epochs = 0
        self.loss = List[Float32]()
        self.validation = List[Float32]()
        self.has_validation = False


# ---------------------------------------------------------------------------------------------------------------
# write


def _scalar_bytes_i64(value: Int) -> List[UInt8]:
    var bytes = List[UInt8](capacity=8)
    archive_uint(bytes, bitcast[DType.uint64](Int64(value)), 8)
    return bytes^


def _member_i64(name: String, value: Int) -> NativeArchiveMember:
    """A Python int as `numpy.asanyarray` makes it: 0-d '<i8'."""
    return archive_owned(name, "<i8", List[Int](), 8, _scalar_bytes_i64(value))


def _member_f64(name: String, value: Float64) -> NativeArchiveMember:
    var bytes = List[UInt8](capacity=8)
    archive_uint(bytes, bitcast[DType.uint64](value), 8)
    return archive_owned(name, "<f8", List[Int](), 8, bytes^)


def _member_bool(name: String, value: Bool) -> NativeArchiveMember:
    var bytes = List[UInt8](capacity=1)
    bytes.append(UInt8(1) if value else UInt8(0))
    return archive_owned(name, "|b1", List[Int](), 1, bytes^)


def _member_text(name: String, text: String) -> NativeArchiveMember:
    """A Python str as `numpy.asanyarray` makes it: 0-d '<U<n>' (n code points, at least 1), UTF-32 little endian."""
    var bytes = List[UInt8]()
    var count = 0
    for point in text.codepoints():  # small-loop(the characters of one setting's text)
        archive_uint(bytes, UInt64(Int(point)), 4)
        count += 1
    if count == 0:
        archive_uint(bytes, 0, 4)
        count = 1
    return archive_owned(name, "<U" + String(count), List[Int](), count * 4, bytes^)


def _member_texts(name: String, texts: List[String]) -> NativeArchiveMember:
    """`numpy.array(texts, dtype=str)`: a '<U<longest>' vector (an empty list: '<U1' of shape (0,))."""
    var width = 1
    for i in range(len(texts)):  # small-loop(the None settings: at most 31 names)
        var n = 0
        for _ in texts[i].codepoints():  # small-loop(one name's characters)
            n += 1
        width = max(width, n)
    var bytes = List[UInt8](capacity=len(texts) * width * 4)
    for i in range(len(texts)):  # small-loop(the None settings)
        var n = 0
        for point in texts[i].codepoints():  # small-loop(one name's characters)
            archive_uint(bytes, UInt64(Int(point)), 4)
            n += 1
        while n < width:  # small-loop(the name's padding to the widest)
            archive_uint(bytes, 0, 4)
            n += 1
    var shape: List[Int] = [len(texts)]
    return archive_owned(name, "<U" + String(width), shape^, width * 4, bytes^)


def _member_f32_view(name: String, address: Int, count: Int) -> NativeArchiveMember:
    """A float32 vector of `count` words at `address`, BORROWED (the caller keeps them alive through the write)."""
    var shape: List[Int] = [count]
    var strides: List[Int] = [4]
    return NativeArchiveMember(name, String("<f4"), shape^, strides^, address if count > 0 else 0, count * 4, 4,
                               List[UInt8]())


def _seed_of(words: List[Float64]) -> Int:
    return (Int(words[SCVI_W_SEED_HI]) << 32) | Int(words[SCVI_W_SEED_LO])


def scvi_file_bytes(words: List[Float64], params: List[Float32], genes: Int, batches: Int, labels: Int, epochs: Int,
                    loss: List[Float32], validation: List[Float32], has_validation: Bool,
                    device: String) raises -> List[UInt8]:
    """The model file's bytes (module note) of a fitted state: its NEW words and fitted values; `device` the device
    the constructor was given ("" None; leftovers3: written as Python writes it, was always None)."""
    var members = List[NativeArchiveMember]()
    members.append(_member_text("format", SCVI_FILE_FORMAT))
    members.append(_member_f32_view("params", Int(params.unsafe_ptr()), len(params)))
    members.append(_member_i64("n_genes", genes))
    members.append(_member_i64("n_batch", batches))
    members.append(_member_i64("n_labels", labels))
    members.append(_member_i64("n_epochs", epochs))
    members.append(_member_f32_view("loss_curve", Int(loss.unsafe_ptr()), len(loss)))
    if has_validation:
        members.append(_member_f32_view("validation_curve", Int(validation.unsafe_ptr()), len(validation)))
    var none = List[String]()
    var names = scvi_init_names()
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): one member each
        ref name = names[k]
        var key = "init_" + name
        if name == "n_hidden":
            members.append(_member_i64(key, Int(words[SCVI_W_HIDDEN])))
        elif name == "n_latent":
            members.append(_member_i64(key, Int(words[SCVI_W_LATENT])))
        elif name == "n_layers":
            members.append(_member_i64(key, Int(words[SCVI_W_LAYERS])))
        elif name == "dropout_rate":
            members.append(_member_f64(key, words[SCVI_W_DROPOUT]))
        elif name == "dispersion":
            members.append(_member_text(key, scvi_dispersion_names()[Int(words[SCVI_W_DISPERSION])]))
        elif name == "gene_likelihood":
            members.append(_member_text(key, scvi_likelihood_names()[Int(words[SCVI_W_LIKELIHOOD])]))
        elif name == "latent_distribution":
            members.append(_member_text(key, scvi_latent_names()[Int(words[SCVI_W_LATENT_DIST])]))
        elif name == "use_observed_lib_size":
            members.append(_member_bool(key, words[SCVI_W_OBSERVED_LIB] != 0.0))
        elif name == "encode_covariates":
            members.append(_member_bool(key, words[SCVI_W_ENCODE_COV] != 0.0))
        elif name == "deeply_inject_covariates":
            members.append(_member_bool(key, words[SCVI_W_DEEP_INJECT] != 0.0))
        elif name == "use_batch_norm":
            members.append(_member_text(key, scvi_norm_names()[Int(words[SCVI_W_BATCH_NORM])]))
        elif name == "use_layer_norm":
            members.append(_member_text(key, scvi_norm_names()[Int(words[SCVI_W_LAYER_NORM])]))
        elif name == "max_epochs":
            if words[SCVI_W_MAX_EPOCHS] == 0.0:
                none.append(name.copy())
            else:
                members.append(_member_i64(key, Int(words[SCVI_W_MAX_EPOCHS])))
        elif name == "batch_size":
            members.append(_member_i64(key, Int(words[SCVI_W_BATCH_SIZE])))
        elif name == "train_size":
            if words[SCVI_W_TRAIN_SIZE] < 0.0:
                none.append(name.copy())
            else:
                members.append(_member_f64(key, words[SCVI_W_TRAIN_SIZE]))
        elif name == "validation_size":
            if words[SCVI_W_VALIDATION_SIZE] < 0.0:
                none.append(name.copy())
            else:
                members.append(_member_f64(key, words[SCVI_W_VALIDATION_SIZE]))
        elif name == "shuffle_set_split":
            members.append(_member_bool(key, words[SCVI_W_SHUFFLE] != 0.0))
        elif name == "early_stopping":
            members.append(_member_bool(key, words[SCVI_W_EARLY] != 0.0))
        elif name == "early_stopping_patience":
            members.append(_member_i64(key, Int(words[SCVI_W_PATIENCE])))
        elif name == "early_stopping_min_delta":
            members.append(_member_f64(key, words[SCVI_W_MIN_DELTA]))
        elif name == "check_val_every_n_epoch":
            if words[SCVI_W_CHECK_VAL] == 0.0:
                none.append(name.copy())
            else:
                members.append(_member_i64(key, Int(words[SCVI_W_CHECK_VAL])))
        elif name == "lr":
            members.append(_member_f64(key, words[SCVI_W_LR]))
        elif name == "weight_decay":
            members.append(_member_f64(key, words[SCVI_W_WEIGHT_DECAY]))
        elif name == "eps":
            members.append(_member_f64(key, words[SCVI_W_EPS]))
        elif name == "n_epochs_kl_warmup":
            if words[SCVI_W_KL_EPOCHS] < 0.0:
                none.append(name.copy())
            else:
                members.append(_member_i64(key, Int(words[SCVI_W_KL_EPOCHS])))
        elif name == "n_steps_kl_warmup":
            if words[SCVI_W_KL_STEPS] < 0.0:
                none.append(name.copy())
            else:
                members.append(_member_i64(key, Int(words[SCVI_W_KL_STEPS])))
        elif name == "max_kl_weight":
            members.append(_member_f64(key, words[SCVI_W_MAX_KL]))
        elif name == "min_kl_weight":
            members.append(_member_f64(key, words[SCVI_W_MIN_KL]))
        elif name == "warm_start":
            members.append(_member_bool(key, words[SCVI_W_WARM] != 0.0))
        elif name == "random_state":
            members.append(_member_i64(key, _seed_of(words)))
        elif name == "device" and device.byte_length() > 0:
            members.append(_member_text(key, device))  # leftovers3: the given device, as Python's file holds it
        else:
            none.append(name.copy())  # device None
    members.append(_member_texts("init_none", none))
    var bytes = archive_zip_bytes(members)
    # the borrowed members' words stay alive through the write
    _ = params.unsafe_ptr()
    _ = loss.unsafe_ptr()
    _ = validation.unsafe_ptr()
    return bytes^


# ---------------------------------------------------------------------------------------------------------------
# read


def _missing(name: String) -> Error:
    """NumPy's NpzFile refusal of an absent member (`z[key]`)."""
    return Error("KeyError: '" + name + " is not a file in the archive'")


def _text_of(member: NativeArchiveDecoded) -> String:
    var text = String("")
    if len(member.texts) > 0:
        for point in member.texts[0].points:  # small-loop(one text member's characters)
            text += chr(Int(point))
    return text^


def _item(member: NativeArchiveDecoded) raises -> SchemaValue:
    """`.item()` of a one-element member as a core value (a Python int, float, bool or str)."""
    ref layout = member.layout
    if layout.count != 1:
        raise Error("ValueError: can only convert an array of size 1 to a Python scalar")
    if layout.kind == 1:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, _text_of(member))
    var d = layout.dtype
    var at = layout.payload.address
    if d == "<i8":
        var v = SchemaValue(SCHEMA_VALUE_INT, Float64(_I64P(unsafe_from_address=at)[]), String(""))
        v.integer = _I64P(unsafe_from_address=at)[]
        return v^
    if d == "<i4":
        var x = Int64(_I32P(unsafe_from_address=at)[])
        var v = SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))
        v.integer = x
        return v^
    if d == "<f8":
        return SchemaValue(SCHEMA_VALUE_FLOAT, _F64P(unsafe_from_address=at)[], String(""))
    if d == "<f4":
        return SchemaValue(SCHEMA_VALUE_FLOAT, Float64(_F32P(unsafe_from_address=at)[]), String(""))
    # lane fix-neural (smoke 2afcec3334: "SCVI.load: member init_use_observed_lib_size has dtype <u1, not a saved
    # setting"): the npy decoder canonicalises a saved "|b1" member to "<u1" (core/native_archive_npy.mojo:182), as
    # core/archive_member_common.mojo:476 reads it; SCVI saves no uint8 setting, so "<u1" here is one of its bools
    if d == "|b1" or d == "<u1":
        var b = _U8P(unsafe_from_address=at)[] != 0
        var v = SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if b else 0.0, String(""))
        return v^
    raise Error("TypeError: SCVI.load: member " + member.name + " has dtype " + d + ", not a saved setting")


def _f32_vector(member: NativeArchiveDecoded, what: String) raises -> List[Float32]:
    """`numpy.array(member, dtype="float32")` of a numeric member: its elements in C order, float64 rounded once."""
    ref layout = member.layout
    if layout.kind != 0:
        raise Error("ValueError: could not convert string to float: " + what)
    var count = layout.count
    var out = List[Float32](length=count, fill=Float32(0))
    var at = layout.payload.address
    if count == 0:
        return out^
    if layout.fortran and len(layout.shape) > 1:
        raise Error("ValueError: SCVI.load: " + what + " is not a saved vector")
    if layout.dtype == "<f4":
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_F32P(unsafe_from_address=at), count=count)
    elif layout.dtype == "<f8":
        var src = _F64P(unsafe_from_address=at)
        for i in range(count):  # cpu-route: a float64 vector's one cast, once per load (the file's own words)
            out[i] = Float32(src[unsafe_offset=i])
    else:
        raise Error("TypeError: SCVI.load: " + what + " has dtype " + layout.dtype + ", not a float array")
    return out^


def _member_at(members: List[NativeArchiveDecoded], name: String) raises -> Int:
    var index = native_archive_field_index(members, name)
    if index < 0:
        raise _missing(name)
    return index


def scvi_file_read(bytes: Int, length: Int, path: String) raises -> ScviSaved:
    """A model file's content (module note), refused in the door's words; `path` names it in the refusals."""
    var members = List[NativeArchiveDecoded]()
    try:
        members = native_archive_read(ArchiveSpan(bytes, length), ARCHIVE_C_PYTHON_MINOR, ARCHIVE_C_PYTHON_MICRO)
    except:
        raise Error("ValueError: SCVI.load: " + path + " is not a model SCVI.save wrote")
    # the format, first (:477-483)
    var fmt = native_archive_field_index(members, "format")
    if fmt < 0 or members[fmt].layout.kind != 1 or members[fmt].layout.count != 1 or _text_of(members[fmt]) != SCVI_FILE_FORMAT:
        raise Error("ValueError: SCVI.load: " + path + " is not a model SCVI.save wrote")
    var saved = ScviSaved()
    # the counts' `.item()`, the arrays (:485-493)
    var genes_v = _item(members[_member_at(members, "n_genes")])
    var batches_v = _item(members[_member_at(members, "n_batch")])
    var labels_v = _item(members[_member_at(members, "n_labels")])
    var epochs_v = _item(members[_member_at(members, "n_epochs")])
    var params_at = _member_at(members, "params")
    var loss_at = _member_at(members, "loss_curve")
    var val_at = native_archive_field_index(members, "validation_curve")
    # the settings (:494-503): init_<name>, or None when init_none names it
    var none_at = _member_at(members, "init_none")
    var none_names = List[String]()
    for i in range(len(members[none_at].texts)):  # small-loop(the None settings: at most 31 names)
        var text = String("")
        for point in members[none_at].texts[i].points:  # small-loop(one name's characters)
            text += chr(Int(point))
        none_names.append(text^)
    var names = scvi_init_names()
    var given = List[Bool](length=len(names), fill=False)
    var values = List[SchemaValue]()
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names)
        var at = native_archive_field_index(members, "init_" + names[k])
        if at >= 0:
            values.append(_item(members[at]))
            given[k] = True
        else:
            var is_none = False
            for j in range(len(none_names)):  # small-loop(the None settings)
                is_none = is_none or none_names[j] == names[k]
            values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
            given[k] = is_none
    # set_state's checks (:365-374): the counts, the settings, the parameters' count
    saved.genes = scvi_value_int(genes_v, "n_genes", 1)
    saved.batches = scvi_value_int(batches_v, "n_batch", 1)
    saved.labels = scvi_value_int(labels_v, "n_labels", 1)
    saved.epochs = scvi_value_int(epochs_v, "n_epochs", 0)
    for k in range(len(names)):  # small-loop(constructor parameters: 31 names): the saved settings over the defaults
        if given[k]:
            scvi_setting_word(names[k], values[k], saved.words)
            if names[k] == "device" and values[k].kind == SCHEMA_VALUE_TEXT:
                saved.device = values[k].text.copy()  # leftovers3: kept for the next save, as Python keeps it
    saved.params = _f32_vector(members[params_at], "params")
    if len(members[params_at].layout.shape) != 1:
        saved.params = List[Float32]()  # the count check below refuses it in set_state's words
    saved.loss = _f32_vector(members[loss_at], "loss_curve")
    if val_at >= 0:
        saved.validation = _f32_vector(members[val_at], "validation_curve")
        saved.has_validation = True
    return saved^


# ---------------------------------------------------------------------------------------------------------------
# the bytes form: mojolearn_model_load's body for "mojolearn-scvi-1" (WIRING: core/archive_member_entry.mojo)


def _int_value(x: Int) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_INT, Float64(x), String(""))
    v.integer = Int64(x)
    return v^


def _bool_value(x: Bool) -> SchemaValue:
    var v = SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if x else 0.0, String(""))
    v.integer = Int64(1) if x else Int64(0)
    return v^


def _none_value() -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _put(mut keys: List[String], mut values: List[SchemaValue], name: String, var value: SchemaValue):
    keys.append(name.copy())
    values.append(value^)


def scvi_settings_named(w: List[Float64], mut keys: List[String], mut values: List[SchemaValue]) raises:
    """SCVI's settings words (a saved file's, or a loaded state's) as the named values of a construction of SCVI, in
    signature order: ONE definition for the bytes form (`scvi_archive_load`) and SCVI.load's record (leftovers
    2026-12-07: a state SCVI.load made digests and answers get_params as the model that was saved, the core digest
    rule: the fitted state and the settings, never how it was made). Once per load."""
    _put(keys, values, "n_hidden", _int_value(Int(w[SCVI_W_HIDDEN])))
    _put(keys, values, "n_latent", _int_value(Int(w[SCVI_W_LATENT])))
    _put(keys, values, "n_layers", _int_value(Int(w[SCVI_W_LAYERS])))
    _put(keys, values, "dropout_rate", SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_DROPOUT], String("")))
    _put(keys, values, "dispersion",
         SchemaValue(SCHEMA_VALUE_TEXT, 0.0, scvi_dispersion_names()[Int(w[SCVI_W_DISPERSION])]))
    _put(keys, values, "gene_likelihood",
         SchemaValue(SCHEMA_VALUE_TEXT, 0.0, scvi_likelihood_names()[Int(w[SCVI_W_LIKELIHOOD])]))
    _put(keys, values, "latent_distribution",
         SchemaValue(SCHEMA_VALUE_TEXT, 0.0, scvi_latent_names()[Int(w[SCVI_W_LATENT_DIST])]))
    _put(keys, values, "use_observed_lib_size", _bool_value(w[SCVI_W_OBSERVED_LIB] != 0.0))
    _put(keys, values, "encode_covariates", _bool_value(w[SCVI_W_ENCODE_COV] != 0.0))
    _put(keys, values, "deeply_inject_covariates", _bool_value(w[SCVI_W_DEEP_INJECT] != 0.0))
    _put(keys, values, "use_batch_norm",
         SchemaValue(SCHEMA_VALUE_TEXT, 0.0, scvi_norm_names()[Int(w[SCVI_W_BATCH_NORM])]))
    _put(keys, values, "use_layer_norm",
         SchemaValue(SCHEMA_VALUE_TEXT, 0.0, scvi_norm_names()[Int(w[SCVI_W_LAYER_NORM])]))
    _put(keys, values, "max_epochs",
         _none_value() if w[SCVI_W_MAX_EPOCHS] == 0.0 else _int_value(Int(w[SCVI_W_MAX_EPOCHS])))
    _put(keys, values, "batch_size", _int_value(Int(w[SCVI_W_BATCH_SIZE])))
    _put(keys, values, "train_size", _none_value() if w[SCVI_W_TRAIN_SIZE] < 0.0
         else SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_TRAIN_SIZE], String("")))
    _put(keys, values, "validation_size", _none_value() if w[SCVI_W_VALIDATION_SIZE] < 0.0
         else SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_VALIDATION_SIZE], String("")))
    _put(keys, values, "shuffle_set_split", _bool_value(w[SCVI_W_SHUFFLE] != 0.0))
    _put(keys, values, "early_stopping", _bool_value(w[SCVI_W_EARLY] != 0.0))
    _put(keys, values, "early_stopping_patience", _int_value(Int(w[SCVI_W_PATIENCE])))
    _put(keys, values, "early_stopping_min_delta", SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_MIN_DELTA], String("")))
    _put(keys, values, "check_val_every_n_epoch", _none_value() if w[SCVI_W_CHECK_VAL] == 0.0
         else _int_value(Int(w[SCVI_W_CHECK_VAL])))
    _put(keys, values, "lr", SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_LR], String("")))
    _put(keys, values, "weight_decay", SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_WEIGHT_DECAY], String("")))
    _put(keys, values, "eps", SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_EPS], String("")))
    _put(keys, values, "n_epochs_kl_warmup", _none_value() if w[SCVI_W_KL_EPOCHS] < 0.0
         else _int_value(Int(w[SCVI_W_KL_EPOCHS])))
    _put(keys, values, "n_steps_kl_warmup", _none_value() if w[SCVI_W_KL_STEPS] < 0.0
         else _int_value(Int(w[SCVI_W_KL_STEPS])))
    _put(keys, values, "max_kl_weight", SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_MAX_KL], String("")))
    _put(keys, values, "min_kl_weight", SchemaValue(SCHEMA_VALUE_FLOAT, w[SCVI_W_MIN_KL], String("")))
    _put(keys, values, "warm_start", _bool_value(w[SCVI_W_WARM] != 0.0))
    _put(keys, values, "random_state", _int_value(_seed_of(w)))


def _f32_block(block: Int, values: List[Float32]) -> ArchiveBlock:
    """An owned float32 import block (1 x n; rows 0 for an empty one)."""
    var bytes = List[UInt8](unsafe_uninit_length=len(values) * 4)
    if len(values) > 0:
        unsafe_memcpy(dest=bytes.unsafe_ptr(), src=_U8P(unsafe_from_address=Int(values.unsafe_ptr())),
                      count=len(values) * 4)
    return ArchiveBlock(block, 1 if len(values) > 0 else 0, len(values), MEMBER_F32, bytes^)


def scvi_archive_load(bytes: Int, length: Int, family_block: Int) raises -> ArchiveLoad:
    """mojolearn_model_load's body for a "mojolearn-scvi-1" file (the bytes SCVI.save writes): the file read with the
    door's checks (`scvi_file_read`), the saved settings as the named values of a construction of SCVI (core/
    archive_member_common.mojo `archive_load_state` makes it by name), the blocks the member imports
    (autograd/scvi_member.mojo IMPORT: SCALARS [n_genes, n_batch, n_labels, n_epochs], `family_block` the params,
    `family_block` + 1 the loss curve, + 2 the validation curve, rows 0 without one). Once per load."""
    var saved = scvi_file_read(bytes, length, String("the model bytes"))
    var load = ArchiveLoad(String("SCVI"))
    scvi_settings_named(saved.words, load.keys, load.values)
    var counts: List[Float64] = [Float64(saved.genes), Float64(saved.batches), Float64(saved.labels),
                                 Float64(saved.epochs)]
    load.block(archive_block_f64(MEMBER_BLOCK_SCALARS, counts))
    load.block(_f32_block(family_block + 1, saved.loss))
    load.block(_f32_block(family_block + 2, saved.validation))
    load.block(_f32_block(family_block, saved.params))  # last: the completing import checks the count
    return load^
