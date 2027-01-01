# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The numbers of a model verification report (`python -m mojolearn_capi verify-model`;
the old bindings/mojolearn/_verify_model.py is at 838ad63a2e).

A report says which model ran (the file's SHA-256 and its description hash),
on which inputs (each input's digest) and what came out (each output's
digest), so a report written on one install can be compared with one written
on another. Python formats the report; every number in it comes from here
(the Python doors, the same names with a _py suffix, are in model_verify_pyapi.mojo):

  verify_digest              FNV-1a64 over a host buffer, the identity digest
                             (core/identity_trace.mojo fnv1a64_bytes, called,
                             not restated), as sixteen hex digits
  verify_file_sha256         SHA-256 of a whole file (FIPS 180-4), 64 hex digits
  verify_model_info          the kind of a model file and its description hash
  verify_fill                the seeded inputs of a report, Philox4x32-10
                             (core/philox.mojo) per element: values in
                             [-1, 1), or ids in [0, n) for a model whose first
                             layer reads ids (model_input_id_range)

All of it is host side: a report is computed over files and over the host
arrays a run returned, after the run (cpu-route: verification digests over
host files and returned arrays, outside any fit or predict).
"""
from core.identity_trace import FNV_OFFSET, _hex16, fnv1a64_bytes
from core.philox import philox4x32_10
from core.sha256 import sha256_hex
from sequence.ops import FP
from autograd.model_checkpoint import _seq_record
from autograd.model_description import ModelSpec
from autograd.model_blocks import block_input_id_range, is_block
from autograd.nn_graph_kinds import ngk_has_graph_layer
from checks.numerics import identical_mul
from training.checkpoint import (
    CKPT_SECTION_PROGRAM, CKPT_SECTION_SEQUENTIAL, read_checkpoint_unchecked,
)

comptime _BP = Pointer[UInt8, MutUntrackedOrigin]

# verify_model_info's kind names
comptime VERIFY_KIND_PROGRAM = "program"
comptime VERIFY_KIND_SEQUENTIAL = "sequential"
comptime VERIFY_KIND_SEQUENTIAL_EXPORT = "sequential-export"


# ---------------------------------------------------------------- FNV-1a64

def _fold_addr(seed: UInt64, addr: Int, nbytes: Int) -> UInt64:
    if nbytes <= 0:
        return seed
    return fnv1a64_bytes(seed, _BP(unsafe_from_address=addr), nbytes)


def _fold_i64(seed: UInt64, xs: List[Int64]) -> UInt64:
    # the words' little-endian bytes, in order
    var h = _fold_addr(seed, Int(xs.unsafe_ptr()), 8 * len(xs))
    _ = len(xs)  # hold the list past the fold (Mojo frees a local at its last use)
    return h


def _fold_f32(seed: UInt64, xs: List[Float32]) -> UInt64:
    # the floats' bits, in order
    var h = _fold_addr(seed, Int(xs.unsafe_ptr()), 4 * len(xs))
    _ = len(xs)
    return h


def verify_digest(a: Int, n: Int) raises -> String:
    """FNV-1a64 over `n` bytes at host address `a`, as sixteen hex
    digits. The caller keeps the buffer alive across the call."""
    if n < 0:
        raise Error("mojolearn: verify_digest takes a byte count >= 0")
    if n > 0 and a == 0:
        raise Error("mojolearn: verify_digest was given a null buffer")
    # cpu-route: verification digest over a returned host array
    return _hex16(_fold_addr(FNV_OFFSET, a, n))


# ---------------------------------------------------------------- SHA-256

# The SHA-256 itself lives in core/sha256.mojo (moved word for word); it is
# imported here so `from autograd.model_verify import sha256_hex` keeps working.


def _read_file(path: String) raises -> List[UInt8]:
    # training/checkpoint.mojo's binary read idiom
    var raw = List[UInt8]()
    with open(path, "r") as fh:
        var body = fh.read_bytes()
        for i in range(len(body)):  # cpu-route: the model file read on the host
            raw.append(body[i])
    return raw^


def verify_file_sha256(path: String) raises -> Tuple[String, Int]:
    """(the SHA-256 of the file at `path` (64 hex digits), its byte count)."""
    var data = _read_file(path)
    return (sha256_hex(data), len(data))


# ---------------------------------------------------------------- model files

def verify_model_info(file: String) raises -> Tuple[String, String]:
    """(kind, description hash) of a saved model file.

    kind is "program" (Program.save), "sequential" (Sequential.save, optimizer=True)
    or "sequential-export" (Sequential.save with optimizer=False; the file's word, kept). The description hash is
    FNV-1a64 over what the model computes, without its parameter values or
    training state: a program's description words (autograd/program.mojo
    program_words: inputs, parameter shapes, every node and its arguments,
    outputs), or a Sequential model's description words and layer table. So
    a checkpoint and an export of one model share it, and a model whose
    weights changed keeps it while its file hash changes."""
    var ck = read_checkpoint_unchecked(file)
    var kind: String
    var h = FNV_OFFSET
    if ck.section_kind == CKPT_SECTION_PROGRAM:
        kind = String(VERIFY_KIND_PROGRAM)
        h = _fold_i64(h, ck.ext_ints)
        h = _fold_f32(h, ck.ext_floats)
    elif ck.section_kind == CKPT_SECTION_SEQUENTIAL:
        var r = _seq_record(ck, file)
        kind = String(VERIFY_KIND_SEQUENTIAL_EXPORT) if r.is_export else String(VERIFY_KIND_SEQUENTIAL)
        var words = List[Int64]()
        for i in range(len(r.prog)):  # driver-loop: over description words
            words.append(Int64(r.prog[i]))
        h = _fold_i64(h, words)
        h = _fold_f32(h, r.table)
    else:
        raise Error("mojolearn: '" + file + "' is not a saved model (a Program, Sequential checkpoint "
                    + "or Sequential export)")
    return (kind, _hex16(h))


def verify_program_info(ext_ints: List[Int64], ext_floats: List[Float32]) -> Tuple[String, String]:
    """`verify_model_info` of a program file, from the program's description
    words in memory (model_checkpoint.mojo `ProgramSaved`: the exact words the save
    wrote as the file's extension, its captured states among them), so a save does not parse the file it
    just wrote (row N167). Same fold, same digest."""
    var h = _fold_i64(FNV_OFFSET, ext_ints)
    h = _fold_f32(h, ext_floats)
    return (String(VERIFY_KIND_PROGRAM), _hex16(h))


# ---------------------------------------------------------------- seeded inputs

def model_input_id_range(spec: ModelSpec) -> Int:
    """n when the model's input values must be integer ids in [0, n) (its
    first layer reads ids: autograd/model_blocks.mojo block_input_id_range),
    else 0. The seeded probe of the model's report is made in that range."""
    if spec.n_layers() < 1 or not is_block(spec.kinds[0]):
        return 0
    return block_input_id_range(spec.kinds[0], spec.xargs, 0)


def verify_fill(addr: Int, count: Int, s: Int, st: Int, id_range: Int = 0) raises -> Int:
    """Fill `n` float32 values at `addr` with the report's seeded inputs:
    value i of input `stream` is Philox4x32-10 at counter (i low, i high,
    stream, 0) under key `seed`, its first word's top 24 bits u, as
    u * 2^-23 - 1 in [-1, 1). With `id_range` n > 0 (a model whose input is
    ids, model_input_id_range) value i is the id (u * n) >> 24 in [0, n),
    stored as its float32 (exact: n < 2^24). Every step is exact in float32
    or in integers, so the values are the same bits on every install."""
    if count < 0 or s < 0 or st < 0 or st > 0xFFFFFFFF:
        raise Error("mojolearn: verify_fill takes n >= 0, seed >= 0 and a stream below 2^32")
    if id_range < 0 or id_range >= 0x1000000:
        raise Error("mojolearn: verify_fill takes an id range in [0, 2^24)")
    if count == 0:
        return 0
    var p = FP(unsafe_from_address=addr)
    var su = UInt64(s)
    var key = SIMD[DType.uint32, 2](UInt32(su & 0xFFFFFFFF), UInt32((su >> 32) & 0xFFFFFFFF))
    var step = Float32(1.1920928955078125e-07)  # 2^-23
    for i in range(count):  # cpu-route: verification inputs made on the host before the run
        var iu = UInt64(i)
        var ctr = SIMD[DType.uint32, 4](
            UInt32(iu & 0xFFFFFFFF), UInt32((iu >> 32) & 0xFFFFFFFF), UInt32(st), UInt32(0)
        )
        var r = philox4x32_10(ctr, key)
        var u = r[0] >> 8
        if id_range > 0:
            p[unsafe_offset=i] = Float32((Int(u) * id_range) >> 24)
        else:
            # lane w102-census-rest (2026-12-14, census cpc1-0022 LINE :183, fused here and inlined in
            # program_verify_report and sequential_member._probe_report): u < 2^24 times 2^-23 is exact, the same word
            # fused or not; pinned so the census needs no allow entry. Bits unchanged.
            p[unsafe_offset=i] = identical_mul(Float32(Int(u)), step) - Float32(1.0)
    return count


# ---------------------------------------------------------------- the probe graph (Andrew 2026-12-06)
# A model with graph layers (gcn_conv, sage_conv, gat_conv, gin_conv) takes one graph a batch and refuses a call
# without one, so its report cannot probe 16 seeded rows alone. Its report probes ONE seeded sample (shape
# (1, n_features_in_): verify_fill, the report's seed, stream 0) on the SEEDED RING GRAPH below, which depends on
# the sample's node count N only; the report records `"graph": {"kind": "ring", "nodes": N, "edges": E}` (E = 2N,
# or N for the small rings of one and two nodes: `verify_ring_edges`) and
# verify-model rebuilds the same graph from those words (as the old bindings/mojolearn/_verify_model.py at 838ad63a2e did), with no user input.

comptime VERIFY_GRAPH_RING = "ring"


def model_reads_graph(spec: ModelSpec) -> Bool:
    """True when the model has a layer that reads the call's graph (autograd/nn_graph_kinds.mojo
    `ngk_has_graph_layer`: the four graph convolutions; the spectral convolution reads none)."""
    return ngk_has_graph_layer(spec.kinds)


def verify_ring_edges(nodes: Int) -> Int:
    """The ring's edge count, every directed edge once: 2N for N >= 3 (each of its N undirected edges both ways);
    2 for N = 2 (the one undirected edge 0 - 1 both ways: the ring's two edges between the same two nodes are not
    written twice); 1 for N = 1 (the self-loop 0 -> 0, once). Exact for every N >= 1."""
    if nodes >= 3:
        return 2 * nodes
    return nodes   # N = 2: 2 edges; N = 1: 1 edge


def verify_ring_graph(addr: Int, nodes: Int) raises -> Int:
    """Write the probe's ring over `nodes` = N nodes as PyTorch Geometric's edge index, int32 (2, E) C order at
    `addr` (row 0 the sources, row 1 the targets; E = `verify_ring_edges(N)`), and return E. N >= 3: edge k < N is
    k -> (k + 1) mod N and edge N + k is (k + 1) mod N -> k. THE SMALL RINGS, deliberately (audit-decisions,
    2026-12-06; the lane wrote 2N edges for every N, so N = 2 doubled both edges and N = 1 doubled its self-loop):
    N = 2 is 0 -> 1 then 1 -> 0, each once; N = 1 is the one self-loop 0 -> 0, so every node of every probe ring
    has one in-neighbour at least. No edge weights (a gcn_conv reads weight 1). Exact integers: the same words on
    every install. SERIAL BY NATURE: 2E integer stores once per save or verify-model run (cpu-route: a
    verification input made on the host before the run)."""
    if nodes < 1 or nodes > 0x10000000:
        # 2N edges within graph='s 2^29 (bindings/sequential_graph_unpack.mojo _MAX_EDGES)
        raise Error("mojolearn: verify_ring_graph takes 1 to 2^28 nodes")
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr)
    var e = verify_ring_edges(nodes)
    if nodes < 3:
        # N = 1: [[0], [0]]; N = 2: [[0, 1], [1, 0]]
        for k in range(nodes):  # small-loop(the one or two edges of a small ring)
            p[unsafe_offset=k] = Int32(k)
            p[unsafe_offset=e + k] = Int32((k + 1) % nodes)
        return e
    for k in range(nodes):  # cpu-route: verification graph made on the host before the run
        var after = (k + 1) % nodes
        p[unsafe_offset=k] = Int32(k)
        p[unsafe_offset=e + k] = Int32(after)
        p[unsafe_offset=nodes + k] = Int32(after)
        p[unsafe_offset=e + nodes + k] = Int32(k)
    return e
