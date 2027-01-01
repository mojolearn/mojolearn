# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A PROGRAM'S RECORD WRITTEN BY THE LIBRARY ITSELF (usermodel/lower.mojo THE RECORD): a family that turns a model of its own into a program
writes the nodes here (sindy/program.mojo, sde/network_program.mojo). usermodel/record_save.mojo answers the record and saves it.

  RecordWriter      the inputs, the constants and the nodes, one after another
  RecordReader      a record's whole numbers read in order

Host, once a call; no state."""
from autograd.program_literals import ProgramLiterals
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
