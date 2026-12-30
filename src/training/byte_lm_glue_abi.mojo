# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The byte LM glue ABI, shared by its two entries (training/byte_lm_glue_entry.mojo
on a GPU column, training/byte_lm_host_glue_entry.mojo on the CPU column) and
their caller, and the trainer dispatch's operation codes.

A call is the descriptor shape of `core/native_descriptor_abi.mojo`. A text
answer is written as UTF-8 into a caller buffer: a = [buffer], p[0] = its
capacity; the result is the byte count. `BG_ABSENT` (-1) answers an
operation the column does not carry (the CPU column has no attention or step
glue arm). The caller owns every buffer until the synchronous call returns;
nothing is retained.
"""
from core.entry_table import EntryRef, entry_ref_call
from core.native_string import unsafe_string_from_utf8_cstr

comptime BYTE_LM_TRAINER_OPS = 19
# The answer word of operation 7's five-descriptor form and of operation 14 (training/byte_lm_logits.mojo
# BYTE_ANSWER_*: the same numbers): the float32 logits, or one int32 greedy next byte a row.
comptime BYTE_LM_ANSWER_LOGITS = 0
comptime BYTE_LM_ANSWER_NEXT = 1
# An inference model's parameters kept on a GPU column (2026-12-17, training/byte_lm_inference.mojo; the GPU
# dispatch serves them, the CPU column's host dispatch refuses them: its models run the host inference dispatch).
#: a = [params], plan words, scalars -> the session's address
comptime BYTE_LM_OP_INFER_OPEN = 13
#: a = [session, ids, out, lengths or 0, answer], plan words (batch p[14], length p[15]), scalars -> values written
comptime BYTE_LM_OP_INFER_LOGITS = 14
#: a = [session, ids (batch * (length + 1)), loss out (one float32)], plan words, scalars -> 1
comptime BYTE_LM_OP_INFER_LOSS = 15
#: a = [session] -> 0
comptime BYTE_LM_OP_INFER_CLOSE = 16
#: (lane w965) operation 13 over packed parameters: a = [payload, its bytes, table (training/byte_lm_packed.mojo)], plan
#: words, scalars -> the session's address, or -1 - the first flat index of a value that is not finite (none opened)
comptime BYTE_LM_OP_INFER_OPEN_PACKED = 17
#: (lane w965) a = [session, out (n_total float32)], plan words, scalars -> n_total: the parameters the session holds
comptime BYTE_LM_OP_INFER_PARAMETERS = 18

comptime BG_NUMERIC_MODE = 0
comptime BG_VENDOR = 1
comptime BG_PROFILE = 2
comptime BG_SUFFIX = 3
#: p = [capacity, 10 shape words]
comptime BG_CONFIG_PROFILE = 4
#: p = [capacity, field]: 0 arm, 1 default, 2 trial_build (int result), 3 resolved_hd64
comptime BG_ATTENTION_ARM = 5
#: p = [capacity, field, 10 shape words]: 0 profile (text), 1 retained exp bytes per layer (int result)
comptime BG_MEMORY_PROFILE = 6
#: p = [capacity, field]: 0 arm (text), 1 trial_build (int result)
comptime BG_STEP_GLUE_ARM = 7
#: result: the address of a new native session owned by the caller until BG_SESSION_FREE
comptime BG_SESSION_NEW = 8
#: a = [session]
comptime BG_SESSION_FREE = 9
comptime BG_OP_COUNT = 10

comptime BG_ABSENT = -1
comptime BG_TEXT_CAPACITY = 512


def byte_lm_glue_text(text: String, a: List[Int], p: List[Int]) raises -> Int:
    """Publisher side: write `text` into the caller's buffer (a[0], p[0])."""
    if len(a) != 1 or a[0] == 0 or len(p) < 1:
        raise Error("byte LM glue: missing text buffer")
    var bytes = text.as_bytes()
    if len(bytes) > p[0]:
        raise Error("byte LM glue: text buffer too short")
    var dst = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[0])
    for i in range(len(bytes)):  # driver-loop: copy one short metadata answer
        dst[unsafe_offset=i] = bytes[i]
    _ = text
    return len(bytes)


def byte_lm_glue_shape(p: List[Int], first: Int) raises -> List[Int]:
    """Publisher side: the 10 shape words at p[first:first + 10]."""
    if len(p) != first + 10:
        raise Error("byte LM: expected 10 shape words")
    var words = List[Int]()
    for i in range(first, first + 10):  # small-loop(the ten shape words)
        words.append(p[i])
    return words^


def byte_lm_trainer_call(trainer: EntryRef, op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Caller side: one trainer operation (the former provider execute)
    through the resolved entry: one indirect call."""
    return entry_ref_call(trainer, op, a, p, f)


def byte_lm_glue_call(glue: EntryRef, op: Int, a: List[Int], p: List[Int]) raises -> Int:
    """Caller side: one glue operation through the resolved glue entry."""
    var f: Array[Float64, 0] = []
    var result = entry_ref_call(glue, op, Int(a.unsafe_ptr()), len(a), Int(p.unsafe_ptr()), len(p), 0, 0)
    _ = a
    _ = p
    _ = f
    return result


def byte_lm_glue_read_text(glue: EntryRef, op: Int, var p: List[Int]) raises -> Optional[String]:
    """Caller side: a text answer, or None where the image has no such entry.
    `p` holds the operation's words after the capacity word."""
    var buffer = List[UInt8](length=BG_TEXT_CAPACITY + 1, fill=0)
    var words: List[Int] = [BG_TEXT_CAPACITY]
    for i in range(len(p)):  # small-loop(at most twelve request words)
        words.append(p[i])
    var a: List[Int] = [Int(buffer.unsafe_ptr())]
    var size = byte_lm_glue_call(glue, op, a, words)
    if size == BG_ABSENT:
        return None
    if size < 0 or size > BG_TEXT_CAPACITY:
        raise Error("byte LM glue: invalid text answer")
    buffer[size] = 0
    var text = unsafe_string_from_utf8_cstr(buffer.unsafe_ptr())
    _ = buffer^  # keep the answer buffer alive past the copy
    return text^


def byte_lm_glue_read_int(glue: EntryRef, op: Int, var p: List[Int]) raises -> Int:
    """Caller side: an integer answer (BG_ABSENT where the image has none);
    the text buffer is passed so a publisher reads one request shape."""
    var buffer = List[UInt8](length=BG_TEXT_CAPACITY + 1, fill=0)
    var words: List[Int] = [BG_TEXT_CAPACITY]
    for i in range(len(p)):  # small-loop(at most twelve request words)
        words.append(p[i])
    var a: List[Int] = [Int(buffer.unsafe_ptr())]
    var value = byte_lm_glue_call(glue, op, a, words)
    _ = buffer^
    return value


def byte_lm_session_new(glue: EntryRef) raises -> Int:
    """Caller side: a call-scoped native session of the image `key` names."""
    var session = byte_lm_glue_call(glue, BG_SESSION_NEW, List[Int](), List[Int]())
    if session == 0:
        raise Error("byte LM glue: session creation returned a null handle")
    return session


def byte_lm_session_free(glue: EntryRef, session: Int) raises:
    var a: List[Int] = [session]
    _ = byte_lm_glue_call(glue, BG_SESSION_FREE, a, List[Int]())
