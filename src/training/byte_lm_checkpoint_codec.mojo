# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BYTE LANGUAGE MODEL'S SHAPE, STATE AND CHECKPOINTS IN CORE (lane LM2, 2026-12-07; "the JSON checkpoint moved
out of the door", docs/plans/C_LIBRARY_NN_SURFACE.md 2.6 and 10): everything the Python door computed over Python
objects for the trainer's state dictionary, its data schedule, its two checkpoint files and its digests, in typed Mojo
over the core's JSON document (core/native_json_value.mojo). No Python object.

  ByteShape, byte_shape_of_doc          bindings/byte_lm_metadata_pyapi_door.mojo `_Shape`, `_shape_of` (+ the
                                        dimension refusals and training/training_state_validation.mojo's rule)
  byte_schedule_admit                   bindings/training_metadata_pyapi_unpack.mojo `training_schedule_json` (the walk's
                                        limits, then the canonical text) + the door's `_schedule_vocabulary`
  byte_json_canonical                   bindings/native_transport_door.mojo `_transport_json` (sorted keys, no white
                                        space, ASCII; Python's float repr: core/member_schema_text.mojo)
  byte_state_text                       the door's `_state_dict` / `_config_dict` as the canonical JSON object (the
                                        binary checkpoint's metadata, the JSON checkpoint's payload, export_state's
                                        `state` field)
  byte_state_from_doc                   the door's `byte_state_unpack` (every refusal, in its order and words)
  byte_json_checkpoint_bytes / _read    bindings/byte_lm_json_checkpoint_pyapi_door.mojo `byte_json_encode` /
                                        `byte_json_payload` + `byte_json_arrays` (envelope, SHA-256, hex, 2 MiB)
  byte_binary_checkpoint_write / _read  bindings/byte_checkpoint_native_door.mojo `byte_checkpoint_save` / `_load` over
                                        the core's typed archive (core/byte_checkpoint_native_run.mojo)
  byte_model_digest / byte_training_digest   the door's `byte_lm_model_digest` / `_trainer_digest` walk
                                        (bindings/byte_lm_trainer_native_door.mojo: the same members, class word and
                                        format, so a C digest equals the Python package's `digest_` bit for bit)

The bytes of every file are the Python package's for the same state (the same canonical text, the same SHA-256 over
it, the same hex): a checkpoint written by Python loads in C and the reverse.

Cost: once per export, restore, checkpoint or digest; never per step. The hex coding and the state checks are serial
by nature (one ordered text); the big array work (the finite scans, the SHA-256 of the binary archive's arrays) is the
core's existing parallel code (`all_finite_f32`, core/byte_checkpoint_native_run.mojo: one host task per array).
"""
from std.math import isfinite
from std.memory import unsafe_memcpy
from core.host_helpers_impl import all_finite_f32
from core.byte_lm_format import BYTE_LM_JSON_SCHEMA
from core.native_json_value import (
    JsonDoc, json_parse, json_parse_unique, json_member, json_kind, json_count, json_item, json_string, json_escape_into,
    JSON_NULL, JSON_FALSE, JSON_TRUE, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT,
)
from core.member_schema_text import schema_float_repr, schema_parse_float
from core.sha256 import Sha256, sha256_hex
from core.native_archive_write import NativeArchiveMember, archive_owned
from core.fitted_digest import fitted_digest_hex
from training.byte_checkpoint_native_run import (
    ByteCheckpointWriteFailure, ByteCheckpointArchive, byte_file_write, byte_file_read, byte_checkpoint_write,
    byte_checkpoint_read_header, byte_checkpoint_read_arrays,
)
from training.training_state_validation import training_byte_shape_validate, training_admit_moments_and_flags
from training.byte_lm_config import BYTE_DEFAULT_PROFILE, byte_lm_arithmetic_suffix
from training.byte_lm_trainer_core import ByteCoreData, BYTE_CORE_SCALARS, BYTE_CORE_MAX_STEP

comptime BYTE_STATE_SCHEMA = "mojolearn.small-byte-lm-state.v1"
comptime BYTE_JSON_SCHEMA = BYTE_LM_JSON_SCHEMA  # one literal: training/byte_lm_format.mojo (lane split-build)
comptime BYTE_STREAM_SCHEMA = "mojolearn.byte-lm-stream.v1"
comptime BYTE_JSON_LIMIT = 2097152
comptime BYTE_DIGEST_CLASS = "SmallByteLanguageModelTrainer"
comptime BYTE_SCHEDULE_BUDGET = 256
comptime BYTE_SCHEDULE_BYTES = 16384
comptime BYTE_DIMENSION_MAX = 1048576

comptime _F32 = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32 = MutPointer[Int32, MutUntrackedOrigin]
comptime _U8 = MutPointer[UInt8, MutUntrackedOrigin]


# ================================================================ the shape

struct ByteShape(Copyable, Movable):
    """`ByteLanguageModelConfig`'s numbers: (batch, length, d_model, n_heads, n_kv, head_dim, intermediate, n_layers,
    vocab_size) and the chunked head flag (the door's `_Shape`)."""
    var d: List[Int]
    var chunked: Bool

    def __init__(out self, var d: List[Int], chunked: Bool):
        self.d = d^
        self.chunked = chunked

    def batch(self) -> Int:
        return self.d[0]

    def length(self) -> Int:
        return self.d[1]

    def vocab(self) -> Int:
        return self.d[8]

    def layers(self) -> Int:
        return self.d[7]

    def n_tensors(self) -> Int:
        return 2 + 9 * self.d[7]

    def words(self) -> List[Int]:
        """The ten shape words of the glue ABI and of the state (nine dimensions, the chunked head word)."""
        var words = List[Int](capacity=10)
        for i in range(9):  # small-loop(the nine dimensions)
            words.append(self.d[i])
        words.append(Int(self.chunked))
        return words^

    def shapes(self) -> List[List[Int]]:
        """`parameter_shapes`, in packing order."""
        var dm = self.d[2]
        var kd = self.d[4] * self.d[5]
        var ff = self.d[6]
        var out = List[List[Int]]()
        out.append([self.d[8], dm])
        for _ in range(self.d[7]):  # driver-loop: over the decoder layers (model structure)
            out.append([dm])
            out.append([dm, dm])
            out.append([kd, dm])
            out.append([kd, dm])
            out.append([dm, dm])
            out.append([dm])
            out.append([ff, dm])
            out.append([ff, dm])
            out.append([dm, ff])
        out.append([self.d[8], dm])
        return out^

    def names(self) -> List[String]:
        """`parameter_names`, in packing order."""
        var block = [String("norm1_w"), String("w_q"), String("w_k"), String("w_v"), String("w_o"),
                     String("norm2_w"), String("w_gate"), String("w_up"), String("w_down")]
        var out = List[String]()
        out.append(String("embed"))
        for layer in range(self.d[7]):  # driver-loop: over the decoder layers (model structure)
            for k in range(9):  # small-loop(the nine tensors of one block)
                out.append(String("block") + String(layer) + "." + block[k])
        out.append(String("lm_head"))
        return out^

    def sizes(self) -> List[Int]:
        """The element count of every parameter tensor, in packing order."""
        var shapes = self.shapes()
        var sizes = List[Int](capacity=len(shapes))
        for i in range(len(shapes)):  # driver-loop: over the parameter tensors (model structure)
            var count = 1
            for j in range(len(shapes[i])):  # small-loop(one tensor's shape words)
                count *= shapes[i][j]
            sizes.append(count)
        return sizes^

    def offsets(self) -> List[Int]:
        """`offsets`: the start of every tensor in the flat vector, plus the total."""
        var sizes = self.sizes()
        var out: List[Int] = [0]
        var total = 0
        for i in range(len(sizes)):  # driver-loop: over the parameter tensors (model structure)
            total += sizes[i]
            out.append(total)
        return out^

    def n_total(self) -> Int:
        var sizes = self.sizes()
        var total = 0
        for i in range(len(sizes)):  # driver-loop: over the parameter tensors (model structure)
            total += sizes[i]
        return total

    def is_default(self) -> Bool:
        return (not self.chunked and self.d[0] == 2 and self.d[1] == 32 and self.d[2] == 32 and self.d[3] == 4
                and self.d[4] == 2 and self.d[5] == 8 and self.d[6] == 64 and self.d[7] == 2 and self.d[8] == 256)

    def profile_base(self) -> String:
        """`shape.profile` (the door's `_Shape.profile(default)`): the profile name WITHOUT the binary's arithmetic
        suffix."""
        if self.is_default():
            return String(BYTE_DEFAULT_PROFILE)
        var b = self.d[0]
        var l = self.d[1]
        var dm = self.d[2]
        var h = self.d[3]
        var kv = self.d[4]
        var hd = self.d[5]
        var ff = self.d[6]
        var layers = self.d[7]
        var vocab = self.d[8]
        var suffix = String("-v256-blocks2.fp32.v2") if (layers == 2 and vocab == 256) else (
            String("-v") + String(vocab) + "-blocks" + String(layers) + ".fp32.v3")
        var head = String("-lmhead-chunk256-v2") if self.chunked else String("")
        return (String("mojolearn.byte-lm.b") + String(b) + "-l" + String(l) + "-d" + String(dm) + "-h" + String(h)
                + "-kv" + String(kv) + "-hd" + String(hd) + "-ff" + String(ff) + suffix + head)

    def profile(self) -> String:
        """The profile this library's binary computes the shape under: base + its arithmetic suffix (the door's
        `shape.profile(base) + suffix`, the suffix read back from the image's glue entry; here the library's own)."""
        return self.profile_base() + byte_lm_arithmetic_suffix()


def byte_shape_default() -> ByteShape:
    var d: List[Int] = [2, 32, 32, 4, 2, 8, 64, 2, 256]
    return ByteShape(d^, False)


def byte_shape_check(shape: ByteShape) raises:
    """The config's refusals: every dimension in [1, 2**20] (`_shape_of`), then the cross-dimension rule
    (training/training_state_validation.mojo `training_byte_shape_validate`, the config's __post_init__)."""
    for i in range(9):  # small-loop(the nine dimensions)
        if shape.d[i] < 1 or shape.d[i] > BYTE_DIMENSION_MAX:
            raise Error("ValueError: Byte-LM dimensions must be in [1, 2**20]")
    try:
        training_byte_shape_validate(shape.d, shape.chunked)
    except error:
        raise byte_value_error(error)


def byte_value_error(error: Error) -> Error:
    """A core refusal with Python's class word first (capi/mojolearn_core.h: a refusal names its class): the door
    raised the bare words of training/training_state_validation.mojo, which its ladder answered as ValueError."""
    var text = String(error)
    if text.find("Error: ") >= 0 and text.find("Error: ") < 40:
        return Error(text)
    return Error("ValueError: " + text)


def byte_shape_of_words(words: List[Int], first: Int) raises -> ByteShape:
    """A shape from ten words at `first` (nine dimensions, the chunked word 0 / 1), checked."""
    var d = List[Int](capacity=9)
    for i in range(9):  # small-loop(the nine dimensions)
        d.append(words[first + i])
    var shape = ByteShape(d^, words[first + 9] != 0)
    byte_shape_check(shape)
    return shape^


def _dimension_names() -> List[String]:
    return [String("batch"), String("length"), String("d_model"), String("n_heads"), String("n_kv"),
            String("head_dim"), String("intermediate"), String("n_layers"), String("vocab_size")]


def _json_is_int(doc: JsonDoc, node: Int) -> Bool:
    """A JSON integer token (Python's `int`; a float token is a Python float, never an index)."""
    if json_kind(doc, node) != JSON_NUMBER:
        return False
    var view = doc.text[node].as_bytes()
    for i in range(len(view)):  # small-loop(bytes of one number token)
        var c = Int(view[i])
        if c == 46 or c == 101 or c == 69 or c == 78 or c == 73:
            return False
    return True


def _json_int(doc: JsonDoc, node: Int) raises -> Int:
    """An integer token's value (int64; a longer token refuses as not an int)."""
    var view = doc.text[node].as_bytes()
    var negative = len(view) > 0 and Int(view[0]) == 45
    var value = 0
    for i in range(1 if negative else 0, len(view)):  # small-loop(digits of one integer token)
        var c = Int(view[i])
        if value > 922337203685477580:
            raise Error("integer token out of range")
        value = value * 10 + (c - 48)
    return -value if negative else value


def byte_shape_of_doc(doc: JsonDoc, state: Int) raises -> ByteShape:
    """`state_shape(state)` (the door's `_shape_of`): the defaults without `model_shape`; with it, one of the four
    allowed key sets (every dimension; without the chunked word; without n_layers and vocab_size; without the three),
    integer dimensions in [1, 2**20], a boolean chunked word."""
    var dims: List[Int] = [2, 32, 32, 4, 2, 8, 64, 2, 256]
    var value = json_member(doc, state, "model_shape")
    if value < 0:
        return ByteShape(dims^, False)
    if json_kind(doc, value) != JSON_OBJECT:
        raise Error("ValueError: Byte-LM model_shape has missing or unknown dimensions")
    var names = _dimension_names()
    var has = List[Bool](length=10, fill=False)
    for k in range(json_count(doc, value)):  # small-loop(the model_shape keys: at most ten)
        var key = doc.names[value][k]
        var found = -1
        for i in range(9):  # small-loop(the nine dimension names)
            if key == names[i]:
                found = i
        if key == "chunked_lm_head_v2":
            found = 9
        if found < 0:
            raise Error("ValueError: Byte-LM model_shape has missing or unknown dimensions")
        has[found] = True
    var base = True
    for i in range(7):  # small-loop(the seven required dimensions)
        base = base and has[i]
    if not base or has[7] != has[8]:
        raise Error("ValueError: Byte-LM model_shape has missing or unknown dimensions")
    for i in range(9):  # small-loop(the nine dimension names)
        var v = json_member(doc, value, names[i])
        if v < 0:
            continue
        if not _json_is_int(doc, v):
            raise Error("ValueError: Byte-LM shape requires integer dimensions")
        var n = 0
        try:
            n = _json_int(doc, v)
        except:
            raise Error("ValueError: Byte-LM dimensions must be in [1, 2**20]")
        if not (0 < n and n <= BYTE_DIMENSION_MAX):
            raise Error("ValueError: Byte-LM dimensions must be in [1, 2**20]")
        dims[i] = n
    var chunked = False
    var c = json_member(doc, value, "chunked_lm_head_v2")
    if c >= 0:
        var kind = json_kind(doc, c)
        if kind != JSON_TRUE and kind != JSON_FALSE:
            raise Error("ValueError: chunked_lm_head_v2 must be a boolean")
        chunked = kind == JSON_TRUE
    return ByteShape(dims^, chunked)


# ================================================================ canonical JSON (the transport text)

def _put_text(mut dst: List[UInt8], text: String):
    var view = text.as_bytes()
    for i in range(len(view)):  # small-loop(bytes of one token)
        dst.append(view[i])


def _is_float_token(token: String) -> Bool:
    var view = token.as_bytes()
    for i in range(len(view)):  # small-loop(bytes of one number token)
        var c = Int(view[i])
        if c == 46 or c == 101 or c == 69 or c == 78 or c == 73:
            return True
    return False


def _int_token_text(token: String) -> String:
    """Python's str(int(token)) of a JSON integer token (leading zeros dropped, '-0' is '0')."""
    var view = token.as_bytes()
    var negative = len(view) > 0 and Int(view[0]) == 45
    var start = 1 if negative else 0
    while start < len(view) - 1 and Int(view[start]) == 48:  # small-loop(leading zeros of one token)
        start += 1
    var digits = List[UInt8]()
    for i in range(start, len(view)):  # small-loop(digits of one integer token)
        digits.append(view[i])
    var text = String(StringSlice(unsafe_from_utf8=Span(digits)))
    _ = len(digits)
    if negative and text != "0":
        return "-" + text
    return text^


def _float_token_text(token: String, finite_error: String) raises -> String:
    """Python's repr(float(token)); a non-finite value refuses in `finite_error` (json.dumps(allow_nan=False))."""
    var parsed = schema_parse_float(token)
    if not parsed.ok:
        raise Error(finite_error)
    var x = parsed.number
    if not isfinite(x):
        raise Error(finite_error)
    return schema_float_repr(x)


def _member_order(doc: JsonDoc, node: Int) -> List[Int]:
    """The members of an object in Python's sort_keys order (code point order = UTF-8 byte order). Insertion sort:
    an object of the state or a schedule has at most 128 members."""
    var order = List[Int]()
    for k in range(json_count(doc, node)):  # small-loop(the members of one bounded object)
        var at = len(order)
        order.append(k)
        while at > 0 and doc.names[node][order[at - 1]] > doc.names[node][k]:  # small-loop(insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = k
    return order^


def byte_json_canonical(doc: JsonDoc, node: Int, mut dst: List[UInt8], finite_error: String, depth: Int = 0) raises:
    """`_transport_json(value)` of the parsed value: compact, keys sorted, ASCII strings (json.dumps' escapes),
    integers as str(int), floats as repr(float), finite only."""
    if depth > 64:
        raise Error(finite_error)
    var kind = json_kind(doc, node)
    if kind == JSON_NULL:
        _put_text(dst, "null")
    elif kind == JSON_TRUE:
        _put_text(dst, "true")
    elif kind == JSON_FALSE:
        _put_text(dst, "false")
    elif kind == JSON_NUMBER:
        var token = doc.text[node].copy()
        if _is_float_token(token):
            _put_text(dst, _float_token_text(token, finite_error))
        else:
            _put_text(dst, _int_token_text(token))
    elif kind == JSON_STRING:
        json_escape_into(dst, doc.text[node])
    elif kind == JSON_ARRAY:
        dst.append(UInt8(91))
        for i in range(json_count(doc, node)):  # driver-loop: over the elements of one bounded container
            if i:
                dst.append(UInt8(44))
            byte_json_canonical(doc, json_item(doc, node, i), dst, finite_error, depth + 1)
        dst.append(UInt8(93))
    else:
        dst.append(UInt8(123))
        var order = _member_order(doc, node)
        for i in range(len(order)):  # driver-loop: over the members of one bounded container
            if i:
                dst.append(UInt8(44))
            json_escape_into(dst, doc.names[node][order[i]])
            dst.append(UInt8(58))
            byte_json_canonical(doc, doc.kids[node][order[i]], dst, finite_error, depth + 1)
        dst.append(UInt8(125))


def _text_of(bytes: List[UInt8]) -> String:
    var text = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    _ = len(bytes)
    return text^


def _bytes_of(text: String) -> List[UInt8]:
    var out = List[UInt8](capacity=text.byte_length())
    _put_text(out, text)
    return out^


# ================================================================ the data schedule

def _code_points(text: String) -> Int:
    """len(str) of a UTF-8 text: its code points (bytes that are no continuation byte)."""
    var view = text.as_bytes()
    var count = 0
    for i in range(len(view)):  # small-loop(bytes of one bounded text)
        if (Int(view[i]) & 0xC0) != 0x80:
            count += 1
    return count


def _decimal_bit_length(token: String) -> Int:
    """int(token).bit_length() of a JSON integer token, exactly (the digits halved until zero; only for tokens of
    1233 digits or more, where the count of digits alone does not decide 4096 bits)."""
    var view = token.as_bytes()
    var digits = List[Int]()
    for i in range(len(view)):  # small-loop(digits of one integer token)
        var c = Int(view[i])
        if c >= 48 and c <= 57:
            digits.append(c - 48)
    var first = 0
    while first < len(digits) and digits[first] == 0:  # small-loop(leading zeros)
        first += 1
    var bits = 0
    while first < len(digits):  # small-loop(halvings of one bounded integer: at most ~4100)
        var carry = 0
        for i in range(first, len(digits)):  # small-loop(the digits of one halving)
            var value = carry * 10 + digits[i]
            digits[i] = value // 2
            carry = value % 2
        bits += 1
        while first < len(digits) and digits[first] == 0:  # small-loop(leading zeros)
            first += 1
    return bits


def _schedule_walk(doc: JsonDoc, node: Int, depth: Int, mut budget: Int, where: String) raises:
    """`training_json_walk`: at most 256 values, depth 8, 128 members / elements, keys and strings of at most 2048
    characters, integers of at most 4096 bits."""
    budget -= 1
    if depth > 8 or budget < 0:
        raise Error("ValueError: " + where + " is too complex")
    var kind = json_kind(doc, node)
    if kind == JSON_OBJECT:
        if json_count(doc, node) > 128:
            raise Error("ValueError: " + where + " object is too large")
        for k in range(json_count(doc, node)):  # small-loop(at most 128 bounded metadata keys)
            if _code_points(doc.names[node][k]) > 2048:
                raise Error("ValueError: " + where + " keys must be bounded strings")
            _schedule_walk(doc, doc.kids[node][k], depth + 1, budget, where)
    elif kind == JSON_ARRAY:
        if json_count(doc, node) > 128:
            raise Error("ValueError: " + where + " list is too large")
        for i in range(json_count(doc, node)):  # small-loop(at most 128 bounded metadata values)
            _schedule_walk(doc, json_item(doc, node, i), depth + 1, budget, where)
    elif kind == JSON_STRING:
        if _code_points(doc.text[node]) > 2048:
            raise Error("ValueError: " + where + " string is too large")
    elif kind == JSON_NUMBER and not _is_float_token(doc.text[node]):
        var digits = doc.text[node].byte_length()
        if digits >= 1233 and _decimal_bit_length(doc.text[node]) > 4096:
            raise Error("ValueError: " + where + " integer is too large")


def byte_schedule_canonical(doc: JsonDoc, root: Int, where: String) raises -> String:
    """`training_schedule_json(value, 256, 16384, where)` of a parsed value: a nonempty object, the walk's limits,
    finite, its canonical text of at most 16384 bytes."""
    if json_kind(doc, root) != JSON_OBJECT or json_count(doc, root) == 0:
        raise Error("ValueError: " + where + " must be a nonempty JSON object")
    var left = BYTE_SCHEDULE_BUDGET
    _schedule_walk(doc, root, 0, left, where)
    var out = List[UInt8]()
    byte_json_canonical(doc, root, out, "ValueError: " + where + " must be finite JSON")
    if len(out) > BYTE_SCHEDULE_BYTES:
        raise Error("ValueError: " + where + " exceeds " + String(BYTE_SCHEDULE_BYTES) + " bytes")
    return _text_of(out)


def byte_schedule_vocabulary(doc: JsonDoc, root: Int, vocab: Int) raises:
    """The door's `_schedule_vocabulary`: a recorded vocabulary carries an int n_vocab and a str sha256, and n_vocab
    equals the model's vocabulary."""
    var vocabulary = json_member(doc, root, "vocabulary")
    if vocabulary < 0 or json_kind(doc, vocabulary) == JSON_NULL:
        return
    var n_vocab = json_member(doc, vocabulary, "n_vocab")
    var sha = json_member(doc, vocabulary, "sha256")
    if json_kind(doc, vocabulary) != JSON_OBJECT or not _json_is_int(doc, n_vocab) or json_kind(doc, sha) != JSON_STRING:
        raise Error("ValueError: Byte-LM data_schedule vocabulary must carry an int n_vocab and a str sha256")
    var n = -1
    try:
        n = _json_int(doc, n_vocab)
    except:
        n = -1
    if n != vocab:
        raise Error("ValueError: Byte-LM data_schedule vocabulary does not match the configured vocabulary")


def byte_schedule_admit(text: String, vocab: Int) raises -> String:
    """The C form of `data_schedule` (a JSON object TEXT, Python's dict): parsed, walked, canonicalized and its
    vocabulary checked against the model's (construction and restore). A text naming a member twice is refused in the
    same words (lane lm2b): Python's dict cannot hold it, so it is no dict the door could be given."""
    var doc = JsonDoc()
    var root = -1
    try:
        root = json_parse_unique(doc, _bytes_of(text))
    except:
        raise Error("ValueError: Byte-LM data_schedule must be a nonempty JSON object")
    var canonical = byte_schedule_canonical(doc, root, "Byte-LM data_schedule")
    byte_schedule_vocabulary(doc, root, vocab)
    return canonical^


# ================================================================ the state's canonical text

def _put_int_list(mut dst: List[UInt8], values: List[Int]):
    dst.append(UInt8(91))
    for i in range(len(values)):  # driver-loop: over one registry list (model structure)
        if i:
            dst.append(UInt8(44))
        _put_text(dst, String(values[i]))
    dst.append(UInt8(93))


def _put_hex(mut dst: List[UInt8], address: Int, count: Int):
    """bytes.hex() of `count` bytes at `address`: two lowercase digits a byte."""
    var src = _U8(unsafe_from_address=address)
    for i in range(count):  # cpu-route: the JSON checkpoint's hex text, bounded by its 2 MiB limit
        var b = Int(src[i])
        var hi = b >> 4
        var lo = b & 15
        dst.append(UInt8(48 + hi) if hi < 10 else UInt8(87 + hi))
        dst.append(UInt8(48 + lo) if lo < 10 else UInt8(87 + lo))


def _put_descriptor(mut dst: List[UInt8], integer: Bool, address: Int, cells: Int):
    """{"dtype":"<f4"|"<i4","hex":"...","shape":[cells]} (keys sorted)."""
    _put_text(dst, "{\"dtype\":\"" + String("<i4" if integer else "<f4") + "\",\"hex\":\"")
    _put_hex(dst, address, cells * 4)
    _put_text(dst, "\",\"shape\":[" + String(cells) + "]}")


def byte_config_text(data: ByteCoreData) -> String:
    """The door's `_config_dict` as canonical JSON (keys sorted): the five optimizer scalars, kind, momentum,
    dampening, nesterov, max_norm."""
    var dst = List[UInt8]()
    _put_text(dst, "{\"beta1\":" + schema_float_repr(data.scalars[1]))
    _put_text(dst, ",\"beta2\":" + schema_float_repr(data.scalars[2]))
    _put_text(dst, ",\"dampening\":" + schema_float_repr(data.scalars[6]))
    _put_text(dst, ",\"eps\":" + schema_float_repr(data.scalars[3]))
    _put_text(dst, ",\"kind\":" + String(data.kind))
    _put_text(dst, ",\"lr\":" + schema_float_repr(data.scalars[0]))
    _put_text(dst, ",\"max_norm\":" + schema_float_repr(data.scalars[7]))
    _put_text(dst, ",\"momentum\":" + schema_float_repr(data.scalars[5]))
    _put_text(dst, ",\"nesterov\":" + String("true" if data.nesterov != 0 else "false"))
    _put_text(dst, ",\"weight_decay\":" + schema_float_repr(data.scalars[4]) + "}")
    return _text_of(dst)


def byte_model_shape_text(shape: ByteShape) -> String:
    """`model_shape` as canonical JSON (keys sorted)."""
    var d = shape.d.copy()
    return ("{\"batch\":" + String(d[0]) + ",\"chunked_lm_head_v2\":" + String("true" if shape.chunked else "false")
            + ",\"d_model\":" + String(d[2]) + ",\"head_dim\":" + String(d[5]) + ",\"intermediate\":" + String(d[6])
            + ",\"length\":" + String(d[1]) + ",\"n_heads\":" + String(d[3]) + ",\"n_kv\":" + String(d[4])
            + ",\"n_layers\":" + String(d[7]) + ",\"vocab_size\":" + String(d[8]) + "}")


def byte_state_text(data: ByteCoreData, shape: ByteShape, with_arrays: Bool, p: Int, m: Int, v: Int,
                    flags: Int) -> List[UInt8]:
    """The state dictionary (`export_state()`) as canonical JSON: keys sorted, the four arrays as the JSON
    checkpoint's hex descriptors when `with_arrays` (the payload), else left out (the binary archive's metadata and
    export_state's `state` field). `p`, `m`, `v`, `flags`: host addresses of the four arrays (read only with
    `with_arrays`)."""
    var dst = List[UInt8]()
    _put_text(dst, "{\"completed_steps\":" + String(data.completed))
    _put_text(dst, ",\"config\":" + byte_config_text(data))
    _put_text(dst, ",\"data_schedule\":" + data.schedule)
    if with_arrays:
        _put_text(dst, ",\"flags\":")
        _put_descriptor(dst, True, flags, data.n_tensors)
        _put_text(dst, ",\"m\":")
        _put_descriptor(dst, False, m, data.n_total)
    if data.has_model_shape:
        _put_text(dst, ",\"model_shape\":" + byte_model_shape_text(shape))
    _put_text(dst, ",\"next_batch_index\":" + String(data.completed))
    _put_text(dst, ",\"numeric_mode\":\"" + String("identical" if data.mode == 1 else "fast") + "\"")
    _put_text(dst, ",\"parameter_names\":[")
    var names = shape.names()
    for i in range(len(names)):  # driver-loop: over the parameter tensors (model structure)
        if i:
            dst.append(UInt8(44))
        json_escape_into(dst, names[i])
    _put_text(dst, "],\"parameter_offsets\":")
    _put_int_list(dst, shape.offsets())
    _put_text(dst, ",\"parameter_shapes\":[")
    var shapes = shape.shapes()
    for i in range(len(shapes)):  # driver-loop: over the parameter tensors (model structure)
        if i:
            dst.append(UInt8(44))
        _put_int_list(dst, shapes[i])
    dst.append(UInt8(93))
    if with_arrays:
        _put_text(dst, ",\"parameters\":")
        _put_descriptor(dst, False, p, data.n_total)
    _put_text(dst, ",\"profile\":")
    json_escape_into(dst, data.profile)
    _put_text(dst, ",\"schema\":\"" + String(BYTE_STATE_SCHEMA) + "\"")
    if with_arrays:
        _put_text(dst, ",\"v\":")
        _put_descriptor(dst, False, v, data.n_total)
    dst.append(UInt8(125))
    return dst^


def byte_shape_of_data(data: ByteCoreData) -> ByteShape:
    var d = List[Int](capacity=9)
    for i in range(9):  # small-loop(the nine dimensions)
        d.append(data.shape[i])
    return ByteShape(d^, data.shape[9] != 0)


# ================================================================ the state from a document (restore)

def _number_of(doc: JsonDoc, node: Int, mut ok: Bool) -> Float64:
    """Python's float(value) of a JSON scalar for the optimizer scalars (`training_f32_scalar(..., allow_string)`):
    a number, a bool refused, a str parsed as float() parses it."""
    ok = False
    var kind = json_kind(doc, node)
    if kind == JSON_NUMBER or kind == JSON_STRING:
        var parsed = schema_parse_float(doc.text[node])
        ok = parsed.ok
        return parsed.number
    return 0.0


def byte_f32_scalar(doc: JsonDoc, node: Int, name: String) raises -> Float64:
    """`training_f32_scalar(value, name, allow_string=True)`: a finite float32 scalar (rounded through float32)."""
    var kind = json_kind(doc, node)
    if kind == JSON_TRUE or kind == JSON_FALSE:
        raise Error("ValueError: " + name + " must be a finite float32 scalar")
    var ok = False
    var number = _number_of(doc, node, ok)
    if not ok:
        raise Error("ValueError: " + name + " must be a scalar")
    return byte_f32_value(number, name)


def byte_f32_value(number: Float64, name: String) raises -> Float64:
    """The float32 rounding and finite test of one optimizer scalar."""
    if number != number or abs(number) > Float64(3.4028234663852886e38):
        raise Error("ValueError: " + name + " must be finite float32")
    return Float64(Float32(number))


def byte_optimizer_check(scalars: List[Float64]) raises:
    """The door's `_optimizer_scalars` range rules (lr, beta1, beta2, eps, weight_decay already float32)."""
    if scalars[0] <= 0 or scalars[3] <= 0 or scalars[4] < 0:
        raise Error("ValueError: Byte-LM requires lr > 0, eps > 0 and weight_decay >= 0")
    if scalars[1] < 0 or scalars[1] >= 1 or scalars[2] < 0 or scalars[2] >= 1:
        raise Error("ValueError: Byte-LM betas must remain in [0, 1) in float32")


def _state_step(doc: JsonDoc, node: Int) raises -> Int:
    """The door's `_state_step`: an int (a bool refused) in [0, 999999]."""
    if not _json_is_int(doc, node):
        raise Error("ValueError: Byte-LM completed_steps must be an integer")
    var step = 0
    try:
        step = _json_int(doc, node)
    except:
        raise Error("ValueError: Byte-LM completed_steps must be in [0, 999999]")
    if step < 0 or step > BYTE_CORE_MAX_STEP:
        raise Error("ValueError: Byte-LM completed_steps must be in [0, 999999]")
    return step


def _json_equals_int(doc: JsonDoc, node: Int, wanted: Int) -> Bool:
    """Python's `value == wanted` for an int: an int, a float of that value, or a bool (True == 1)."""
    var kind = json_kind(doc, node)
    if kind == JSON_TRUE:
        return wanted == 1
    if kind == JSON_FALSE:
        return wanted == 0
    if kind != JSON_NUMBER:
        return False
    if _json_is_int(doc, node):
        try:
            return _json_int(doc, node) == wanted
        except:
            return False
    var parsed = schema_parse_float(doc.text[node])
    return parsed.ok and parsed.number == Float64(wanted)


def _json_int_list_equals(doc: JsonDoc, node: Int, wanted: List[Int]) -> Bool:
    if json_kind(doc, node) != JSON_ARRAY or json_count(doc, node) != len(wanted):
        return False
    for i in range(len(wanted)):  # driver-loop: over one registry list (model structure)
        if not _json_equals_int(doc, json_item(doc, node, i), wanted[i]):
            return False
    return True


def _registry_equals(doc: JsonDoc, state: Int, shape: ByteShape) -> Bool:
    """`parameter_names`, `parameter_shapes` and `parameter_offsets` equal the shape's registry."""
    var names_node = json_member(doc, state, "parameter_names")
    var names = shape.names()
    if json_kind(doc, names_node) != JSON_ARRAY or json_count(doc, names_node) != len(names):
        return False
    for i in range(len(names)):  # driver-loop: over the parameter tensors (model structure)
        var item = json_item(doc, names_node, i)
        if json_kind(doc, item) != JSON_STRING or doc.text[item] != names[i]:
            return False
    var shapes_node = json_member(doc, state, "parameter_shapes")
    var shapes = shape.shapes()
    if json_kind(doc, shapes_node) != JSON_ARRAY or json_count(doc, shapes_node) != len(shapes):
        return False
    for i in range(len(shapes)):  # driver-loop: over the parameter tensors (model structure)
        if not _json_int_list_equals(doc, json_item(doc, shapes_node, i), shapes[i]):
            return False
    return _json_int_list_equals(doc, json_member(doc, state, "parameter_offsets"), shape.offsets())


def _state_keys() -> List[String]:
    return [String("schema"), String("profile"), String("numeric_mode"), String("parameter_names"),
            String("parameter_shapes"), String("parameter_offsets"), String("parameters"), String("m"), String("v"),
            String("flags"), String("completed_steps"), String("next_batch_index"), String("config"),
            String("data_schedule")]


def byte_state_fields_check(doc: JsonDoc, state: Int, arrays_in_doc: Bool) raises:
    """The door's field-set rule: exactly the fourteen keys (and `model_shape` when present). The C form of
    load_state_dict gives the four arrays beside the text (`arrays_in_doc` False): the text then holds the other ten.
    A state naming a numeric profile is refused by that name."""
    if json_kind(doc, state) != JSON_OBJECT:
        raise Error("ValueError: Byte-LM state has missing or unknown fields")
    var keys = _state_keys()
    var wanted = 0
    var matched = 0
    var shape_key = False
    for k in range(json_count(doc, state)):  # small-loop(the state's keys: at most fifteen)
        var key = doc.names[state][k]
        if key == "model_shape":
            shape_key = True
            continue
        var known = False
        for i in range(len(keys)):  # small-loop(the fourteen state keys)
            if key == keys[i] and (arrays_in_doc or (i < 6 or i > 9)):
                known = True
        if known:
            matched += 1
    for i in range(len(keys)):  # small-loop(the fourteen state keys)
        if arrays_in_doc or (i < 6 or i > 9):
            wanted += 1
    if matched != wanted or json_count(doc, state) != wanted + Int(shape_key):
        var saved = json_member(doc, state, "numeric_profile")
        if saved >= 0:
            var named = String("")
            if json_kind(doc, saved) == JSON_STRING:
                named = "=" + json_string(doc, saved)
            raise Error("ValueError: Byte-LM state carries numeric_profile" + named
                        + "; Byte-LM training computes under fp32_v1 and its states carry no numeric_profile field")
        raise Error("ValueError: Byte-LM state has missing or unknown fields")


def byte_state_from_doc(doc: JsonDoc, state: Int, mode: Int, p: Int, m: Int, v: Int, flags: Int, n_p: Int, n_m: Int,
                        n_v: Int, n_flags: Int) raises -> ByteCoreData:
    """The door's `byte_state_unpack` of a state's metadata (`state`, already field-checked) and its four arrays (host
    float32 / int32 words at `p`, `m`, `v`, `flags`, `n_p` / `n_flags` elements as given): every refusal in the door's
    order and words; a detached typed state (nothing of a trainer is touched). `mode` the library's mode word (1
    identical, 0 fast): a state of the other mode has no image on this library (the door's "binding is None")."""
    var shape = byte_shape_of_doc(doc, state)
    try:
        training_byte_shape_validate(shape.d, shape.chunked)
    except error:
        raise byte_value_error(error)
    var mode_node = json_member(doc, state, "numeric_mode")
    var mode_text = json_string(doc, mode_node)
    if json_kind(doc, mode_node) != JSON_STRING or (mode_text != "identical" and mode_text != "fast"):
        raise Error("ValueError: Byte-LM state profile/registry/mode mismatch")
    var state_mode = 1 if mode_text == "identical" else 0
    if state_mode != mode:
        raise Error("ValueError: Byte-LM state profile/registry/mode mismatch")
    var expected_profile = shape.profile()
    var schema_node = json_member(doc, state, "schema")
    var profile_node = json_member(doc, state, "profile")
    if (json_kind(doc, schema_node) != JSON_STRING or json_string(doc, schema_node) != BYTE_STATE_SCHEMA
            or json_kind(doc, profile_node) != JSON_STRING or json_string(doc, profile_node) != expected_profile
            or not _registry_equals(doc, state, shape)):
        raise Error("ValueError: Byte-LM state profile/registry/mode mismatch")
    var cfg = json_member(doc, state, "config")
    var config_keys = [String("lr"), String("beta1"), String("beta2"), String("eps"), String("weight_decay"),
                       String("kind"), String("momentum"), String("dampening"), String("nesterov"), String("max_norm")]
    var cfg_ok = json_kind(doc, cfg) == JSON_OBJECT and json_count(doc, cfg) == len(config_keys)
    if cfg_ok:
        for i in range(len(config_keys)):  # small-loop(the ten configuration keys)
            cfg_ok = cfg_ok and json_member(doc, cfg, config_keys[i]) >= 0
    if not cfg_ok:
        raise Error("ValueError: Byte-LM state optimizer configuration mismatch")
    var scalars = List[Float64](capacity=BYTE_CORE_SCALARS)
    for i in range(5):  # small-loop(the five optimizer configuration scalars)
        scalars.append(byte_f32_scalar(doc, json_member(doc, cfg, config_keys[i]), "Byte-LM " + config_keys[i]))
    byte_optimizer_check(scalars)
    scalars.append(0.0)
    scalars.append(0.0)
    scalars.append(0.0)
    var kind_node = json_member(doc, cfg, "kind")
    var nesterov = json_member(doc, cfg, "nesterov")
    if not _json_is_int(doc, kind_node) or not _json_equals_int(doc, kind_node, 2) or json_kind(doc, nesterov) != JSON_FALSE:
        raise Error("ValueError: Byte-LM first profile supports AdamW without clipping or SGD options")
    for name in [String("momentum"), String("dampening"), String("max_norm")]:  # small-loop(the three unused slots)
        if byte_f32_scalar(doc, json_member(doc, cfg, name), name) != 0:
            raise Error("ValueError: Byte-LM first profile supports AdamW without clipping or SGD options")
    var completed = _state_step(doc, json_member(doc, state, "completed_steps"))
    if _state_step(doc, json_member(doc, state, "next_batch_index")) != completed:
        raise Error("ValueError: Byte-LM schedule cursor must match completed_steps")
    var count = shape.n_total()
    var tensors = shape.n_tensors()
    var has_model_shape = json_member(doc, state, "model_shape") >= 0
    var data = ByteCoreData(shape.words(), count, tensors, has_model_shape, expected_profile^, state_mode, False)
    byte_copy_f32(p, n_p, count, Int(data.parameters.unsafe_ptr()), "Byte-LM parameters")
    byte_copy_f32(m, n_m, count, Int(data.m.unsafe_ptr()), "Byte-LM m")
    byte_copy_f32(v, n_v, count, Int(data.v.unsafe_ptr()), "Byte-LM v")
    if n_flags != tensors:
        raise Error("ValueError: Byte-LM flags has an unexpected shape")
    if tensors > 0:
        unsafe_memcpy(dest=_I32(unsafe_from_address=Int(data.flags.unsafe_ptr())), src=_I32(unsafe_from_address=flags),
                      count=tensors)
    try:
        training_admit_moments_and_flags(Int(data.v.unsafe_ptr()), count, Int(data.flags.unsafe_ptr()), tensors)
    except error:
        raise byte_value_error(error)
    data.schedule = byte_schedule_canonical(doc, json_member(doc, state, "data_schedule"), "Byte-LM data_schedule")
    data.completed = completed
    data.scalars = scalars^
    return data^


def byte_copy_f32(source: Int, given: Int, count: Int, target: Int, name: String) raises:
    """`training_words32_into(value, [count], name)` of a float32 vector already checked for its dtype: its length,
    then the copy and the finite test (the door's words)."""
    if given != count:
        raise Error("ValueError: " + name + " has an unexpected shape")
    if count > 0:
        unsafe_memcpy(dest=_F32(unsafe_from_address=target), src=_F32(unsafe_from_address=source), count=count)
        if all_finite_f32(_F32(unsafe_from_address=target), count) == 0:
            raise Error("ValueError: " + name + " must be finite float32")


# ================================================================ the JSON checkpoint

def byte_json_checkpoint_bytes(data: ByteCoreData, shape: ByteShape, p: Int, m: Int, v: Int, flags: Int) raises -> List[UInt8]:
    """`byte_json_encode(export_state())`: the envelope {"payload", "payload_sha256", "schema"} as canonical JSON
    and a newline; refused above 2 MiB (the door also refuses before the export when n_total * 24 + n_tensors * 8
    exceeds it: `byte_json_size_check`)."""
    var payload = byte_state_text(data, shape, True, p, m, v, flags)
    var hasher = Sha256()
    hasher.update(Int(payload.unsafe_ptr()), len(payload))
    var digest = hasher.hexdigest()
    var out = List[UInt8](capacity=len(payload) + 160)
    _put_text(out, "{\"payload\":")
    for i in range(len(payload)):  # cpu-route: one copy of the bounded payload text
        out.append(payload[i])
    _put_text(out, ",\"payload_sha256\":\"" + digest + "\",\"schema\":\"" + String(BYTE_JSON_SCHEMA) + "\"}\n")
    if len(out) > BYTE_JSON_LIMIT:
        raise Error("ValueError: Byte-LM checkpoint exceeds 2 MiB")
    return out^


def byte_json_size_check(shape: ByteShape) raises:
    """The door's refusal before an export: the JSON form holds at most about 87,000 parameters."""
    if shape.n_total() * 24 + shape.n_tensors() * 8 > BYTE_JSON_LIMIT:
        raise Error("ValueError: Byte-LM checkpoint exceeds 2 MiB; export state_dict arrays")


def _hex_value(c: Int) -> Int:
    if c >= 48 and c <= 57:
        return c - 48
    if c >= 97 and c <= 102:
        return c - 87
    if c >= 65 and c <= 70:
        return c - 55
    return -1


def _hex_decode(text: String, mut dst: List[UInt8]) raises:
    """bytes.fromhex(text): pairs of hex digits, ASCII white space skipped between pairs."""
    var view = text.as_bytes()
    var i = 0
    var n = len(view)
    while i < n:  # cpu-route: the JSON checkpoint's hex text, bounded by its 2 MiB limit
        var c = Int(view[i])
        if c == 32 or c == 9 or c == 10 or c == 13 or c == 11 or c == 12:
            i += 1
            continue
        if i + 1 >= n:
            raise Error("ValueError: Byte-LM checkpoint tensor is not hexadecimal")
        var hi = _hex_value(c)
        var lo = _hex_value(Int(view[i + 1]))
        if hi < 0 or lo < 0:
            raise Error("ValueError: Byte-LM checkpoint tensor is not hexadecimal")
        dst.append(UInt8(hi * 16 + lo))
        i += 2


def _decoded_array(doc: JsonDoc, payload: Int, name: String, integer: Bool, cells: Int) raises -> List[UInt8]:
    """`byte_json_arrays`' check of one descriptor and its bytes."""
    var descriptor = json_member(doc, payload, name)
    var dtype = json_member(doc, descriptor, "dtype")
    var dims = json_member(doc, descriptor, "shape")
    var hex = json_member(doc, descriptor, "hex")
    if (json_kind(doc, descriptor) != JSON_OBJECT or json_count(doc, descriptor) != 3
            or json_kind(doc, dtype) != JSON_STRING or json_string(doc, dtype) != ("<i4" if integer else "<f4")
            or json_kind(doc, dims) != JSON_ARRAY or json_count(doc, dims) != 1
            or not _json_equals_int(doc, json_item(doc, dims, 0), cells)
            or json_kind(doc, hex) != JSON_STRING or _code_points(doc.text[hex]) != cells * 8):
        raise Error("ValueError: Byte-LM checkpoint tensor descriptor mismatch")
    var raw = List[UInt8](capacity=cells * 4)
    _hex_decode(doc.text[hex], raw)
    if len(raw) != cells * 4:
        raise Error("ValueError: Byte-LM checkpoint tensor byte count mismatch")
    return raw^


def byte_json_checkpoint_read(bytes: Int, length: Int, mode: Int) raises -> ByteCoreData:
    """`byte_json_payload` + `byte_json_arrays` + `byte_state_unpack` of a JSON checkpoint's bytes (at `bytes`,
    `length`): the envelope, its SHA-256 over the payload's canonical text, the shape, the four hex arrays, then the
    state's whole admission. A detached typed state."""
    if length > BYTE_JSON_LIMIT:
        raise Error("ValueError: Byte-LM checkpoint exceeds 2 MiB")
    var raw = List[UInt8](capacity=length)
    var src = _U8(unsafe_from_address=bytes)
    for i in range(length):  # cpu-route: one copy of the bounded checkpoint bytes into the parser's list
        raw.append(src[i])
    var doc = JsonDoc()
    var envelope = -1
    try:
        # lane lm2b: a duplicated key at any depth is refused, as the door's `byte_json_payload`
        # (`native_json_parse_unique`, bindings/byte_lm_json_checkpoint_pyapi_door.mojo:38) refuses it
        envelope = json_parse_unique(doc, raw)
    except:
        raise Error("ValueError: Byte-LM checkpoint is not valid bounded JSON")
    var payload = json_member(doc, envelope, "payload")
    var sha = json_member(doc, envelope, "payload_sha256")
    var schema = json_member(doc, envelope, "schema")
    if (json_kind(doc, envelope) != JSON_OBJECT or json_count(doc, envelope) != 3 or payload < 0 or sha < 0
            or json_kind(doc, schema) != JSON_STRING or json_string(doc, schema) != BYTE_JSON_SCHEMA):
        raise Error("ValueError: Byte-LM checkpoint schema mismatch")
    var canonical = List[UInt8]()
    byte_json_canonical(doc, payload, canonical, "ValueError: Byte-LM checkpoint is not valid bounded JSON")
    var hasher = Sha256()
    hasher.update(Int(canonical.unsafe_ptr()), len(canonical))
    if json_kind(doc, sha) != JSON_STRING or json_string(doc, sha) != hasher.hexdigest():
        raise Error("ValueError: Byte-LM checkpoint integrity mismatch")
    _ = len(canonical)
    if json_kind(doc, payload) != JSON_OBJECT:
        raise Error("ValueError: Byte-LM checkpoint payload must be an object")
    var described = byte_shape_of_doc(doc, payload)
    try:
        training_byte_shape_validate(described.d, described.chunked)
    except error:
        raise byte_value_error(error)
    var total = described.n_total()
    var tensors = described.n_tensors()
    var p = _decoded_array(doc, payload, "parameters", False, total)
    var m = _decoded_array(doc, payload, "m", False, total)
    var v = _decoded_array(doc, payload, "v", False, total)
    var f = _decoded_array(doc, payload, "flags", True, tensors)
    byte_state_fields_check(doc, payload, True)
    var data = byte_state_from_doc(doc, payload, mode, Int(p.unsafe_ptr()), Int(m.unsafe_ptr()), Int(v.unsafe_ptr()),
                                   Int(f.unsafe_ptr()), total, total, total, tensors)
    _ = len(p)
    _ = len(m)
    _ = len(v)
    _ = len(f)
    return data^


def byte_json_checkpoint_read_path(path: String, mode: Int) raises -> ByteCoreData:
    """`byte_json_read(path)` then the bytes' read: one bounded read of the file (at most one byte past the limit,
    which the limit refuses)."""
    var failure = ByteCheckpointWriteFailure()
    var data = List[UInt8](unsafe_uninit_length=BYTE_JSON_LIMIT + 1)
    var got = 0
    try:
        got = byte_file_read(path, Int(data.unsafe_ptr()), BYTE_JSON_LIMIT + 1, failure)
    except error:
        raise Error(byte_file_error_text(failure, String(error)))
    var state = byte_json_checkpoint_read(Int(data.unsafe_ptr()), got, mode)
    _ = len(data)
    return state^


def byte_json_checkpoint_write_path(path: String, encoded: List[UInt8]) raises:
    """`byte_json_write(path, encoded)`: the core's atomic write (a temporary beside the target, fsync, one rename)."""
    var failure = ByteCheckpointWriteFailure()
    try:
        byte_file_write(path, Int(encoded.unsafe_ptr()), len(encoded), failure)
    except error:
        raise Error(byte_file_error_text(failure, String(error)))
    _ = len(encoded)


def byte_file_error_text(failure: ByteCheckpointWriteFailure, said: String) -> String:
    """A failed file call in OSError's words (Python's OSError subclass of its errno names the file): the class word
    from the errno, then `[Errno n] <operation>: '<path>'`; any other refusal as it was said."""
    if failure.number == 0:
        return said
    var cls = String("OSError")
    if failure.number == 2:
        cls = String("FileNotFoundError")
    elif failure.number == 13 or failure.number == 1:
        cls = String("PermissionError")
    elif failure.number == 17:
        cls = String("FileExistsError")
    elif failure.number == 21:
        cls = String("IsADirectoryError")
    elif failure.number == 20:
        cls = String("NotADirectoryError")
    var text = cls + ": [Errno " + String(failure.number) + "] " + failure.operation + ": '" + failure.path + "'"
    if failure.second.byte_length() > 0:
        text += " -> '" + failure.second + "'"
    return text^


# ================================================================ the binary checkpoint (mojolearn.byte-lm-stream.v1)

def byte_binary_state_check(data: ByteCoreData, shape: ByteShape) raises:
    """`byte_checkpoint_validate_state`' rules on a state being written: `identical` mode only, and the profile is the
    shape's base profile (the archive carries no arithmetic suffix)."""
    if data.mode != 1 or data.profile != shape.profile_base():
        raise Error("ValueError: Byte-LM checkpoint profile/registry/mode mismatch")


def byte_binary_checkpoint_write(path: String, data: ByteCoreData, shape: ByteShape, p: Int, m: Int, v: Int,
                                 flags: Int) raises -> String:
    """`byte_checkpoint_save(path, export_state())`: the state's metadata text and the four arrays through the core's
    archive writer (four digests on four host tasks, one ordered write, fsync, rename). Returns the file's SHA-256."""
    byte_binary_state_check(data, shape)
    var metadata = byte_state_text(data, shape, False, 0, 0, 0, 0)
    var addresses: List[Int] = [p, m, v, flags]
    var counts: List[Int] = [data.n_total, data.n_total, data.n_total, data.n_tensors]
    var failure = ByteCheckpointWriteFailure()
    var digest = String("")
    try:
        digest = byte_checkpoint_write(path, Int(metadata.unsafe_ptr()), len(metadata), addresses, counts, failure)
    except error:
        raise Error(byte_file_error_text(failure, String(error)))
    _ = len(metadata)
    return digest^


def byte_binary_checkpoint_read_path(path: String, mode: Int) raises -> ByteCoreData:
    """`byte_checkpoint_load(path)` + `byte_state_unpack`: the header (magic, length, its SHA-256, its canonical
    text) read and admitted before anything is allocated, the arrays read in place and checked against their digests
    (one host task each), then the state's whole admission."""
    var failure = ByteCheckpointWriteFailure()
    var archive = ByteCheckpointArchive()
    try:
        archive = byte_checkpoint_read_header(path, failure)
    except error:
        raise Error(byte_file_error_text(failure, String(error)))
    var doc = JsonDoc()
    var state = -1
    try:
        state = json_parse(doc, _bytes_of(archive.metadata))
    except:
        raise Error("ValueError: Byte-LM checkpoint state metadata mismatch")
    # the archive's state admission (`byte_checkpoint_validate_state`): its field set, schema, identical mode, base
    # profile and registry, its step words
    if json_kind(doc, state) != JSON_OBJECT:
        raise Error("ValueError: Byte-LM checkpoint array registry mismatch")
    var fields = 0
    var keys = _state_keys()
    for i in range(len(keys)):  # small-loop(the fourteen state keys; the archive's metadata holds ten of them)
        if (i < 6 or i > 9) and json_member(doc, state, keys[i]) >= 0:
            fields += 1
    var with_shape = json_member(doc, state, "model_shape") >= 0
    if fields != 10 or json_count(doc, state) != 10 + Int(with_shape):
        raise Error("ValueError: Byte-LM checkpoint state has missing or unknown fields")
    if json_string(doc, json_member(doc, state, "schema")) != BYTE_STATE_SCHEMA:
        raise Error("ValueError: Byte-LM checkpoint state schema mismatch")
    var shape = byte_shape_of_doc(doc, state)
    byte_shape_check(shape)
    var mode_node = json_member(doc, state, "numeric_mode")
    var profile_node = json_member(doc, state, "profile")
    if (json_string(doc, mode_node) != "identical" or json_string(doc, profile_node) != shape.profile_base()
            or not _registry_equals(doc, state, shape)):
        raise Error("ValueError: Byte-LM checkpoint profile/registry/mode mismatch")
    var steps_node = json_member(doc, state, "completed_steps")
    if (not _json_is_int(doc, steps_node) or not _json_is_int(doc, json_member(doc, state, "next_batch_index"))
            or json_kind(doc, json_member(doc, state, "config")) != JSON_OBJECT
            or json_kind(doc, json_member(doc, state, "data_schedule")) != JSON_OBJECT):
        raise Error("ValueError: Byte-LM checkpoint state metadata mismatch")
    var step = _json_int(doc, steps_node)
    if step < 0 or not _json_equals_int(doc, json_member(doc, state, "next_batch_index"), step):
        raise Error("ValueError: Byte-LM checkpoint state metadata mismatch")
    var total = shape.n_total()
    var tensors = shape.n_tensors()
    for i in range(4):  # small-loop(the four checkpoint arrays)
        if archive.counts[i] != (tensors if i == 3 else total):
            raise Error("ValueError: Byte-LM checkpoint array descriptor mismatch")
    if not archive.complete:
        raise Error("ValueError: Byte-LM checkpoint truncated or trailing array data")
    var p = List[Float32](unsafe_uninit_length=total)
    var m = List[Float32](unsafe_uninit_length=total)
    var v = List[Float32](unsafe_uninit_length=total)
    var f = List[Int32](length=tensors, fill=0)
    var addresses: List[Int] = [Int(p.unsafe_ptr()), Int(m.unsafe_ptr()), Int(v.unsafe_ptr()), Int(f.unsafe_ptr())]
    try:
        byte_checkpoint_read_arrays(path, archive, addresses, failure)
    except error:
        raise Error(byte_file_error_text(failure, String(error)))
    # the binary archive's state holds `profile` = the base profile; the trainer's restore admits it against the
    # library's profile (base + suffix), as the door's `byte_state_unpack` of the loaded dict does
    byte_state_fields_check(doc, state, False)
    var data = byte_state_from_doc(doc, state, mode, Int(p.unsafe_ptr()), Int(m.unsafe_ptr()), Int(v.unsafe_ptr()),
                                   Int(f.unsafe_ptr()), total, total, total, tensors)
    _ = len(p)
    _ = len(m)
    _ = len(v)
    _ = len(f)
    return data^


# ================================================================ the digests (the door's own walk)

def _digest_f32(name: String, address: Int, n: Int) -> NativeArchiveMember:
    """A float32 vector of `n` values at `address`, read in place (the caller keeps its owner alive)."""
    return NativeArchiveMember(name, String("<f4"), List[Int](length=1, fill=n), List[Int](length=1, fill=4),
                               address, 4 * n, 4, List[UInt8]())


def _digest_words(name: String, words: List[Int]) -> NativeArchiveMember:
    """Integer words as one little-endian int64 vector (owned bytes)."""
    var raw = List[UInt8](capacity=8 * len(words))
    for i in range(len(words)):  # driver-loop: over a few metadata words (shape, step count)
        var word = UInt64(words[i])
        for k in range(8):  # small-loop(the eight bytes of one word)
            raw.append(((word >> UInt64(8 * k)) & UInt64(255)).cast[DType.uint8]())
    return archive_owned(name, String("<i8"), List[Int](length=1, fill=len(words)), 8, raw^)


def byte_model_digest(parameters: Int, n: Int, shape_words: List[Int]) -> String:
    """`digest_` of a byte language model (a trainer and a for_inference model alike): its `n` float32 parameters at
    `parameters` and its ten shape words, members in name order, under the trainer's class word."""
    var members = List[NativeArchiveMember]()
    members.append(_digest_f32(String("parameters"), parameters, n))
    members.append(_digest_words(String("shape"), shape_words))
    var text = fitted_digest_hex(String(BYTE_DIGEST_CLASS), members)
    _ = members
    return text^


def byte_training_digest(completed: Int, m: Int, v: Int, n: Int) -> String:
    """`training_digest_`: the completed step count and the optimizer moments, under the class word + "#training"."""
    var steps: List[Int] = [completed]
    var members = List[NativeArchiveMember]()
    members.append(_digest_words(String("completed_steps"), steps))
    members.append(_digest_f32(String("m"), m, n))
    members.append(_digest_f32(String("v"), v, n))
    var text = fitted_digest_hex(String(BYTE_DIGEST_CLASS) + "#training", members)
    _ = members
    return text^
