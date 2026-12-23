# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of one random-stream request, as typed words (lane nf-randstreams, 2026-12-01).

ONE REQUEST, TWO COLUMNS (the survival family's form, survival/run.mojo). The door
(bindings/randstreams_door.mojo) admits the call and writes one request: Int64 words holding the operation, the
sizes, the stream words, the parameters (float32 bit patterns) and the addresses of the host buffers it owns for
the call (the output, the Sobol / Halton table). The host column runs it here (`rs_run_host`); the device column is
randstreams/device.mojo `rs_run_device` (called by randstreams/stream_member.mojo on a GPU column), which reads the
same words with `RsRequest.read`. Both write the same words: the bodies are
randstreams/stream.mojo and randstreams/qmc.mojo on either side.

Request words: [0] op, [1] n, [2] first, [3] seed, [4] stream, [5] a (float32 bits) or low, [6] b (float32 bits) or
range, [7] kind, [8] out address, [9] table address, [10] table words, [11] d, [12] limit.
No Python object, no module state.
"""
from std.memory import bitcast
from randstreams.stream import RandStream, rs_stream
from randstreams.fill import rs_fill_host, rs_fill_int_host, rs_permutation_host
from randstreams.qmc import latin_fill_host, qmc_fill_words_host
from randstreams.qmc_improve import QiF32P, qmc_improve_host

comptime RS_RUN_DRAW = 1
comptime RS_RUN_INT = 2
comptime RS_RUN_PERM = 3
comptime RS_RUN_QMC = 4
comptime RS_RUN_LATIN = 5  # lane w765b: one Latin hypercube (n, d, table, table_words, out)
#: audit w769: the n x d points at `out` improved in place (kind: randstreams/qmc_improve.mojo's word; seed; first: the
#: engine's point count before the draw)
comptime RS_RUN_IMPROVE = 6

comptime RS_REQUEST_WORDS = 13


struct RsRequest(Copyable, Movable):
    """One request (module note)."""
    var op: Int
    var n: Int
    var first: UInt64
    var seed: UInt64
    var stream: UInt64
    var a: Float32
    var b: Float32
    var low: Int64
    var width: UInt64
    var kind: Int
    var out: Int
    var table: Int
    var table_words: Int
    var d: Int
    var limit: UInt64

    def __init__(out self, op: Int):
        self.op = op
        self.n = 0
        self.first = 0
        self.seed = 0
        self.stream = 0
        self.a = 0.0
        self.b = 0.0
        self.low = 0
        self.width = 1
        self.kind = 0
        self.out = 0
        self.table = 0
        self.table_words = 0
        self.d = 0
        self.limit = 0

    def write(self) -> List[Int64]:
        var w = List[Int64](length=RS_REQUEST_WORDS, fill=Int64(0))
        w[0] = Int64(self.op)
        w[1] = Int64(self.n)
        w[2] = self.first.cast[DType.int64]()
        w[3] = self.seed.cast[DType.int64]()
        w[4] = self.stream.cast[DType.int64]()
        if self.op == RS_RUN_INT:
            w[5] = self.low
            w[6] = self.width.cast[DType.int64]()
        else:
            w[5] = Int64(Int(bitcast[DType.uint32](self.a)))
            w[6] = Int64(Int(bitcast[DType.uint32](self.b)))
        w[7] = Int64(self.kind)
        w[8] = Int64(self.out)
        w[9] = Int64(self.table)
        w[10] = Int64(self.table_words)
        w[11] = Int64(self.d)
        w[12] = self.limit.cast[DType.int64]()
        return w^

    @staticmethod
    def read(address: Int, count: Int) raises -> RsRequest:
        if count != RS_REQUEST_WORDS:
            raise Error("RuntimeError: randstreams request: " + String(count) + " words, expected "
                        + String(RS_REQUEST_WORDS))
        var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        var q = RsRequest(Int(p[0]))
        q.n = Int(p[1])
        q.first = p[2].cast[DType.uint64]()
        q.seed = p[3].cast[DType.uint64]()
        q.stream = p[4].cast[DType.uint64]()
        if q.op == RS_RUN_INT:
            q.low = p[5]
            q.width = p[6].cast[DType.uint64]()
        else:
            q.a = bitcast[DType.float32](UInt32(Int(p[5]) & 0xFFFFFFFF))
            q.b = bitcast[DType.float32](UInt32(Int(p[6]) & 0xFFFFFFFF))
        q.kind = Int(p[7])
        q.out = Int(p[8])
        q.table = Int(p[9])
        q.table_words = Int(p[10])
        q.d = Int(p[11])
        q.limit = p[12].cast[DType.uint64]()
        return q^

    def rs(self) -> RandStream:
        return rs_stream(self.seed, self.stream)


def rs_run_host(address: Int, count: Int) raises:
    """RUN of a request on the host column (the host cores)."""
    var q = RsRequest.read(address, count)
    if q.op == RS_RUN_DRAW:
        rs_fill_host(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.out), q.n, q.rs(), q.first,
                     q.kind, q.a, q.b)
    elif q.op == RS_RUN_INT:
        rs_fill_int_host(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=q.out), q.n, q.rs(), q.first,
                         q.low, q.width)
    elif q.op == RS_RUN_PERM:
        rs_permutation_host(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=q.out), q.n, q.rs())
    elif q.op == RS_RUN_QMC:
        qmc_fill_words_host(q.kind, q.d, q.table, q.table_words, q.limit, q.first, q.n,
                            MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.out))
    elif q.op == RS_RUN_LATIN:
        latin_fill_host(q.d, q.table, q.table_words, q.n, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=q.out))
    elif q.op == RS_RUN_IMPROVE:
        qmc_improve_host(q.kind, QiF32P(unsafe_from_address=q.out), q.n, q.d, q.seed, q.first)
    else:
        raise Error("RuntimeError: unknown randstreams request " + String(q.op))
