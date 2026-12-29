# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the chem family's device-capable operations as typed requests (lane nf-chem, 2026-12-01).

ONE REQUEST, TWO COLUMNS (the survival family's form, survival/run.mojo): the door (bindings/chem_door.mojo) admits
the molecules into one packed graph (chem/graph.mojo) it keeps alive for the call, owns the output, and writes one
request of Int64 words: [0] the operation (RUN_*), [1..3] M, A, B, [4] the graph's address, [5] the output's
address, [6..9] the operation's parameters. The host column runs it here (`run_host`, chem/chem_host.mojo); the
device column is the GPU binding's typed table `chem_native_api_v1` (chem/native_entry.mojo), which reads the same
words with `ChemRequest.read` and runs chem/chem_dev.mojo. Both write the same output words. No Python object, no
module state.
"""
from chem.graph import GL
from chem.chem_host import host_morgan, host_paths, host_descriptors
from chem.select import host_butina_into, host_maxmin_into

comptime RUN_MORGAN = 1
comptime RUN_PATH = 2
comptime RUN_DESC = 3
#: Butina and MaxMin (lane cov-nf-d, 2026-12-01): the request's m, a, b are the fingerprints' n, width and metric
#: word, `graph` the packed rows' address, `dst` the members (Butina, n Int32) or picks (MaxMin, pick_size Int32,
#: the first picks filled in). Butina: p0 the starts' address (n + 2 Int32), p1 the address of the float32
#: threshold. MaxMin: p0 pick_size, p1 the number of first picks.
comptime RUN_BUTINA = 4
comptime RUN_MAXMIN = 5
#: Butina's and MaxMin's p3 (lane w923): the fingerprints are host words; the caller's words on the device, on the session's
#: queue; or int32 counts there, which MinMax reads as float32 (chem/chem_dev.mojo `_rows_up`)
comptime CHEM_LENT_NONE = 0
comptime CHEM_LENT_WORDS = 1
comptime CHEM_LENT_COUNTS = 2

#: Morgan's p3, two flags: include_redundant_environments and include_chirality
comptime MORGAN_REDUNDANT = 1
comptime MORGAN_CHIRAL = 2

comptime CHEM_REQUEST_WORDS = 10


struct ChemRequest(Copyable, Movable):
    """One device-capable request: the operation, the graph's sizes and address, the output's address and up to
    four integer parameters (Morgan: radius, fp_size, count, the MORGAN_* flags; paths: min_path,
    max_path, fp_size, count; descriptors: none)."""
    var op: Int
    var m: Int
    var a: Int
    var b: Int
    var graph: Int
    var dst: Int
    var p0: Int
    var p1: Int
    var p2: Int
    var p3: Int

    def __init__(out self, op: Int, l: GL, graph: Int, dst: Int, p0: Int, p1: Int, p2: Int, p3: Int):
        self.op = op
        self.m = l.m
        self.a = l.a
        self.b = l.b
        self.graph = graph
        self.dst = dst
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3

    def layout(self) -> GL:
        return GL(self.m, self.a, self.b)

    def write(self) -> List[Int64]:
        var w: List[Int64] = [
            Int64(self.op), Int64(self.m), Int64(self.a), Int64(self.b), Int64(self.graph), Int64(self.dst),
            Int64(self.p0), Int64(self.p1), Int64(self.p2), Int64(self.p3),
        ]
        return w^

    @staticmethod
    def read(address: Int, count: Int) raises -> Self:
        if count != CHEM_REQUEST_WORDS:
            raise Error("RuntimeError: chem request: " + String(count) + " words, expected "
                        + String(CHEM_REQUEST_WORDS))
        var p = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address)
        var l = GL(Int(p[unsafe_offset=1]), Int(p[unsafe_offset=2]), Int(p[unsafe_offset=3]))
        return Self(Int(p[unsafe_offset=0]), l, Int(p[unsafe_offset=4]), Int(p[unsafe_offset=5]), Int(p[unsafe_offset=6]), Int(p[unsafe_offset=7]), Int(p[unsafe_offset=8]), Int(p[unsafe_offset=9]))


def run_request_host(r: ChemRequest) raises:
    """RUN of a request on the host column."""
    var l = r.layout()
    if r.op == RUN_MORGAN:
        if r.p3 & MORGAN_CHIRAL != 0:
            host_morgan[True](r.graph, l, r.p0, r.p1, r.p2, r.p3 & MORGAN_REDUNDANT, r.dst)
        else:
            host_morgan(r.graph, l, r.p0, r.p1, r.p2, r.p3, r.dst)
    elif r.op == RUN_PATH:
        host_paths(r.graph, l, r.p0, r.p1, r.p2, r.p3, r.dst)
    elif r.op == RUN_DESC:
        host_descriptors(r.graph, l, r.dst)
    elif r.op == RUN_BUTINA:
        var thresh = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=r.p1)[unsafe_offset=0]
        host_butina_into(r.graph, r.m, r.a, r.b, thresh, r.dst, r.p0, r.p2)
    elif r.op == RUN_MAXMIN:
        host_maxmin_into(r.graph, r.m, r.a, r.b, r.p0, r.p1, r.dst)
    else:
        raise Error("RuntimeError: unknown chem request " + String(r.op))


def run_host(address: Int, count: Int) raises:
    """RUN of the request of `count` Int64 words at `address` on the host column."""
    run_request_host(ChemRequest.read(address, count))
