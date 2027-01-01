# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A PROGRAM'S RECORD WRITTEN BY THE LIBRARY ITSELF (usermodel/lower.mojo THE RECORD): a family that turns a model of its own into a program
writes the nodes here, and answers the record as the three arrays a UserObjective takes, or saves it as Program.save does. Moved out of
sindy/program.mojo, bodies unchanged, when the reaction networks (sde/network_program.mojo) became its second user.

  RecordWriter      the inputs, the constants and the nodes, one after another
  RecordReader      a record's whole numbers read in order
  record_fields     the record as a RESULT's int_words, float_words and parameters
  save_record       the record as a program file
  record_text       the record as the JSON a session's node holds

Host, once a call; no state."""
from autograd.program_literals import ProgramLiterals
from core.fn_f5_shared import f5_field, f5_fill
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.native_json_value import json_float_text
from core.result_store import ResultArray
from training.checkpoint import CKPT_SECTION_PROGRAM, Checkpoint, save_checkpoint
from usermodel.lower import UmRecord


struct RecordWriter(Movable):
    """A record being written. A reference r >= 0 names input r or node r - inputs, r < 0 constant -r - 1."""

    var inputs: List[Int]      # the inputs' counts, a line each
    var shapes: List[Int64]    # the constants' shapes
    var constants: Int
    var numbers: List[Float32]
    var nodes: List[Int64]
    var floats: List[Float32]
    var count: Int

    def __init__(out self):
        self.inputs = List[Int]()
        self.shapes = List[Int64]()
        self.constants = 0
        self.numbers = List[Float32]()
        self.nodes = List[Int64]()
        self.floats = List[Float32]()
        self.count = 0

    def node(mut self, code: Int, refs: List[Int], ints: List[Int]) -> Int:
        """One more operation; its reference. (Every input is named before the first.)"""
        self.nodes.append(Int64(code))
        self.nodes.append(Int64(len(refs)))
        for k in range(len(refs)):  # small-loop(a node's operands)
            self.nodes.append(Int64(refs[k]))
        self.nodes.append(Int64(len(ints)))
        for k in range(len(ints)):  # small-loop(its whole numbers)
            self.nodes.append(Int64(ints[k]))
        self.nodes.append(Int64(0))
        self.count += 1
        return len(self.inputs) + self.count - 1

    def constant(mut self, rows: Int, cols: Int, var values: List[Float32]) -> Int:
        """A matrix of numbers, row by row; its reference."""
        self.shapes.append(Int64(2))
        self.shapes.append(Int64(rows))
        self.shapes.append(Int64(cols))
        self.numbers.extend(values^)
        self.constants += 1
        return -self.constants

    def finished(self, answer: Int, count: Int, var what: String) -> UmRecord:
        """The record, whose one answer is `count` numbers."""
        var ints: List[Int64] = [Int64(1), Int64(len(self.inputs))]
        for k in range(len(self.inputs)):  # small-loop(the inputs)
            ints.append(Int64(1))
            ints.append(Int64(self.inputs[k]))
        ints.append(Int64(self.constants))
        ints.extend(self.shapes.copy())
        ints.append(Int64(self.count))
        ints.extend(self.nodes.copy())
        ints.append(Int64(1))
        ints.append(Int64(answer))
        ints.append(Int64(1))
        ints.append(Int64(count))
        return UmRecord(ints^, self.floats.copy(), self.numbers.copy(), ProgramLiterals(), what^)


struct RecordReader(Movable):
    """A record's whole numbers, read in order."""

    var at: Int

    def __init__(out self):
        self.at = 0

    def take(mut self, ints: List[Int64]) raises -> Int:
        if self.at >= len(ints):
            raise Error("RuntimeError: mojolearn: a damaged program record")
        self.at += 1
        return Int(ints[self.at - 1])

    def shape(mut self, ints: List[Int64]) raises -> List[Int]:
        var rank = self.take(ints)
        var dims = List[Int](capacity=rank)
        for _ in range(rank):  # small-loop(at most two axes)
            dims.append(self.take(ints))
        return dims^


def record_count(dims: List[Int]) -> Int:
    """The numbers of a shape."""
    var n = 1
    for k in range(len(dims)):  # small-loop(at most two axes)
        n *= dims[k]
    return n


def record_fields(record: UmRecord) raises -> List[ResultArray]:
    """The record as the three arrays UserObjective takes as a tuple."""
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
    return fields^


def save_record(path: String, record: UmRecord) raises:
    """The program as the file Program.save writes and Session.load_program reads (autograd/model_checkpoint.mojo): its constants the
    tensors p0, p1, .."""
    var ck = Checkpoint()
    ck.section_kind = CKPT_SECTION_PROGRAM
    ck.offsets.append(0)
    var r = RecordReader()
    _ = r.take(record.ints)
    for _ in range(r.take(record.ints)):  # small-loop(the inputs)
        _ = r.shape(record.ints)
    var constants = r.take(record.ints)
    var total = 0
    for k in range(constants):  # small-loop(the constants)
        total += record_count(r.shape(record.ints))
        ck.offsets.append(total)
        ck.names.append(String("p") + String(k))
        ck.buf_initialized.append(False)
    ck.param = record.params.copy()
    ck.m_state = List[Float32](length=total, fill=Float32(0))
    ck.v_state = List[Float32](length=total, fill=Float32(0))
    ck.ext_ints = record.ints.copy()
    ck.ext_floats = record.floats.copy()
    _ = save_checkpoint(path, ck)


def record_text(record: UmRecord) -> String:
    """The JSON of the three lists, as a node of a session holds a program by its words (optimize/rule_arguments.mojo)."""
    var text = String("[[")
    for k in range(len(record.ints)):  # driver-loop: over a small program's words
        text += (", " if k > 0 else "") + String(Int(record.ints[k]))
    text += "], ["
    for k in range(len(record.floats)):  # as above
        text += (", " if k > 0 else "") + json_float_text(Float64(record.floats[k]))
    text += "], ["
    for k in range(len(record.params)):  # as above
        text += (", " if k > 0 else "") + json_float_text(Float64(record.params[k]))
    return text + "]]"
