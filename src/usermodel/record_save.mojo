# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PROGRAM THAT A FUNCTION OF THE LIBRARY WRITES, ANSWERED AND SAVED (sindy.model_program, lane w1292; pde.method_of_lines, lane S9;
integrate.universal_program, lane S8; integrate.system_program, lane S13; kinetics.network_program, lane S17): the three arrays
mojolearn.optimize.UserObjective takes, and the file Program.save writes. Host, once a call; no state."""
from core.fn_f5_shared import f5_field, f5_fill, f5_mint
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.result_store import ResultArray
from training.checkpoint import CKPT_SECTION_PROGRAM, Checkpoint, save_checkpoint
from usermodel.lower import UmRecord


def um_record_save(path: String, record: UmRecord) raises:
    """The program as the file Program.save writes and Session.load_program reads (autograd/model_checkpoint.mojo): its constants the
    tensors p0, p1, .."""
    var ck = Checkpoint()
    ck.section_kind = CKPT_SECTION_PROGRAM
    ck.offsets.append(0)
    var at = 1  # (behind the version: the count of the inputs)
    var inputs = Int(record.ints[at])
    at += 1
    for _ in range(inputs):  # small-loop(the inputs' shapes, read past)
        at += 1 + Int(record.ints[at])
    if record.ints[0] != 1:
        at += inputs  # (their kinds)
    var constants = Int(record.ints[at])
    at += 1
    var total = 0
    for k in range(constants):  # small-loop(the constants)
        var count = 1
        for e in range(Int(record.ints[at])):  # small-loop(at most two axes)
            count *= Int(record.ints[at + 1 + e])
        at += 1 + Int(record.ints[at])
        total += count
        ck.offsets.append(total)
        ck.names.append(String("p") + String(k))
        ck.buf_initialized.append(False)
    if constants == 0:  # (a file holds one tensor at least: the unused word Program.save writes for a program without parameters)
        total = 1
        ck.offsets.append(1)
        ck.names.append(String("unused"))
        ck.buf_initialized.append(False)
        ck.param = List[Float32](length=1, fill=Float32(0))
    else:
        ck.param = record.params.copy()
    ck.m_state = List[Float32](length=total, fill=Float32(0))
    ck.v_state = List[Float32](length=total, fill=Float32(0))
    ck.ext_ints = record.ints.copy()
    ck.ext_floats = record.floats.copy()
    _ = save_checkpoint(path, ck)


def um_record_answer(path: String, record: UmRecord, result: Int) raises:
    """The RESULT of a function that answers a program: int_words, float_words and parameters; saved too where `path` is not empty."""
    if path.byte_length() > 0:
        um_record_save(path, record)
    var fields = List[ResultArray]()
    var ints = f5_field("int_words", MEMBER_I64, List[Int](length=1, fill=len(record.ints)), False)
    f5_fill(ints, record.ints)
    fields.append(ints^)
    var floats = f5_field("float_words", MEMBER_F32, List[Int](length=1, fill=len(record.floats)), False)
    f5_fill(floats, record.floats)
    fields.append(floats^)
    var params = f5_field("parameters", MEMBER_F32, List[Int](length=1, fill=len(record.params)), False)
    f5_fill(params, record.params)
    fields.append(params^)
    f5_mint(fields^, result)
