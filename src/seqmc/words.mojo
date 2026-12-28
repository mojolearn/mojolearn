# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The request words of the sequential-models family (lane nf-particle-hmm, 2026-12-01).

ONE REQUEST, TWO COLUMNS (survival/run.mojo's construction). A door admits the inputs and writes one request: Int64
words holding the operation, the sizes, the options and the addresses of the admitted input words and of the output
buffers the door owns for the call. The host column reads it in seqmc/hmm_run.mojo / seqmc/pf_run.mojo; the device
column is the GPU binding's typed table (`x_seqmc_native_api_v1` operation 0, seqmc/native_entry.mojo), which reads
the same words with the same readers. Floats
are their binary64 bits. No Python object, no module state.
"""
from std.memory import bitcast


struct Words(Movable):
    """A request being written."""
    var w: List[Int64]

    def __init__(out self, op: Int):
        self.w = List[Int64]()
        self.w.append(Int64(op))

    def put(mut self, v: Int):
        self.w.append(Int64(v))

    def putf(mut self, v: Float64):
        self.w.append(bitcast[DType.int64](v))

    def putb(mut self, v: Bool):
        self.w.append(Int64(1) if v else Int64(0))

    def address(self) -> Int:
        return Int(self.w.unsafe_ptr())

    def count(self) -> Int:
        return len(self.w)


struct WordReader(Movable):
    """A request being read (at the address the door passed; it stays alive for the call)."""
    var p: MutPointer[Int64, MutUntrackedOrigin]
    var count: Int
    var at: Int

    def __init__(out self, address: Int, count: Int):
        self.p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        self.count = count
        self.at = 1

    def op(self) -> Int:
        return Int(self.p[unsafe_offset=0])

    def int(mut self) raises -> Int:
        if self.at >= self.count:
            raise Error("RuntimeError: sequential-models request: " + String(self.count) + " words are too few")
        var v = Int(self.p[unsafe_offset=self.at])
        self.at += 1
        return v

    def f64(mut self) raises -> Float64:
        return bitcast[DType.float64](Int64(self.int()))

    def f32(mut self) raises -> Float32:
        """A float word rounded once to float32 (the family's data path)."""
        return Float32(self.f64())

    def flag(mut self) raises -> Bool:
        return self.int() != 0
