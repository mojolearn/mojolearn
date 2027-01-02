# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CAPTURED PROGRAMS of an operation session (lane ag-program, 2026-10-19).

An inference session (`OpsSession`, record off) logs every operation call
it runs (`OpsLog`: the operation code, the input handles, the integer and
float arguments and the result handle). `OpsSession.capture(inputs,
outputs)` walks that log back from the named outputs to the named inputs
and keeps the operations the outputs depend on, in their order, as an
`OpsProgram`:

  values   0 .. n_in - 1        the program's inputs (their recorded shapes)
           n_in + k             the result of kept operation k
           -(j + 1)             parameter j: a session tensor made by
                                `upload` (a trainable weight, or any array
                                not named as an input), read IN PLACE at
                                each run, so an optimizer step between runs
                                is seen by the next run
  nodes    code, value refs of its inputs, its integer and float arguments
  outputs  value refs and their recorded shapes

`OpsSession.run_program` replays the nodes on the session's executor in
ONE binding call: the inputs are uploaded through their CastIn
descriptors into a scratch tape the session keeps for replays (its storage
reused run after run), every node runs through the same `OpsSession` entry
the eager call ran (so the same kernels with the same arguments: the same
words), and the outputs are downloaded into the caller's arrays. The host
loop over nodes is a driver loop over model structure; every element of
work is on the executor.

Index arguments (lane ag-program-embedding): `embedding` and `take`
called with an ids TENSOR (a session tensor of int32 words: one uploaded
with `OpsSession.upload_ids`, or an input of the program) record the ids as
a value ref like any other input, so a program holds them; each input has a
kind (PROGRAM_IN_FLOAT: cast to float32 at each run; PROGRAM_IN_IDS: cast
to int32 words, as `upload_ids` casts them). Not captured: the same
operations called with a caller ARRAY of ids, whose integer arguments carry
the array's address, gone by the time the program runs.

The description round-trips through integer and float words
(`program_words` / `program_from_words`), the extension record of a
CKPT_SECTION_PROGRAM checkpoint (autograd/model_checkpoint.mojo), so a
program saved on one install loads and runs on any other, the CPU-only
install included.
"""
from autograd.op_declared import op_is_elementary
from autograd.program_literals import ProgramLiterals, program_literals_read
from autograd.rankn import RN_MAX_RANK, ShapeN
# lane w1110: the two shape helpers are autograd/rankn.mojo's (moved from rankn_api.mojo, unchanged), so that a program's
# words (this module: no tape, no kernel) are compiled without the tape by a unit that only writes programs: a derivative
# rule's family unit
from autograd.rankn import rn_dims, rn_shape

# The description's record version (the first extension word of a saved program).
# Version 2 (lane ag-program-embedding) adds one kind word per input after
# the input shapes; a program whose inputs are all PROGRAM_IN_FLOAT is still
# written as version 1, word for word what it was, and both versions load.
comptime PROGRAM_RECORD_VERSION_1 = 1
comptime PROGRAM_RECORD_VERSION_2 = 2
# Version 3 (lane x1-executor-state-and-step-ops) writes the input kind words
# always, adds one kind word per parameter after the parameter shapes
# (PROGRAM_PARAM_*), and admits the block step op codes 81..84. It is written
# only by a program that holds a step op or a state parameter; every other
# program is still written as version 1 or 2, word for word what it was.
comptime PROGRAM_RECORD_VERSION = 3
# The kind of a program input: float32 values, or int32 words (embedding and
# take ids), each cast from the caller's array at every run.
comptime PROGRAM_IN_FLOAT = 0
comptime PROGRAM_IN_IDS = 1
# The kind of a program parameter (version 3): a weight read in place, or
# carried state written in place by a step op (float values, or int32 words).
comptime PROGRAM_PARAM_WEIGHT = 0
comptime PROGRAM_PARAM_STATE = 1
comptime PROGRAM_PARAM_STATE_WORDS = 2
# The largest operation code a program may hold (autograd/ops_api.mojo OPS_*):
# OPS_INDEX 76 ends the import family; 77..80 are captured Transformer
# RMSNorm, rotary, projection and ascending-key softmax; 81..84 the block step
# ops (autograd/block_step_ops.mojo), 85..86 the generation pick and decode
# condition (autograd/generation_ops.mojo, lane x45c), version 3 records
# only. Code 47 stays reserved. 87..88 (lane fx-ops-session-blocks,
# 2026-11-18): the chunked LM head loss and the small MLP, now public
# Session operations (`lm_head_loss`, `small_mlp`), so a program captured
# from them and saved loads again; `program_words` already wrote them as
# version 3 records (any code above PROGRAM_MAX_CODE_V2) and the loader
# refused them. 90, 91 and 93 (2026-11-19): `conv_block`, `conv_linear` and
# `lm_embedding`, public the same way; 89 and 92 are unused codes, which a
# replay refuses by name.
comptime PROGRAM_MAX_CODE_V2 = 80
# 94: the recurrent scan (`lstm`, `gru`, `rnn`; autograd/rules_recurrent.mojo).
# nn-blocks-qkv begin: 95..129 the 2026-11-25 operations (lane rnn-parity 95; lanes nn-blocks-pg 110..112,
# -scatter 113..117, -scan 118..121, -qkv 122..125 (`attention`, autograd/nn_qkv.mojo), -cbw 126..129); a code
# of the range no operation took is refused by name at replay, as 89 and 92 are. 119 (lane activation-ckpt): a
# checkpointed segment (autograd/nn_ckpt.mojo OPS_CHECKPOINT); its words hold the segment's program words.
comptime PROGRAM_MAX_CODE = 314  # (lane w877: 310, 311 a public function as a node and one more output of its call,
# autograd/function_node.mojo OPS_FUNCTION / OPS_FUNCTION_OUTPUT: version 3 records; the node's integer words hold the
# function's path and its arguments' JSON text, so a saved program carries function nodes with no new record field.)
# (lane w886: 312 the derivative of softmax, log-softmax and log-sum-exp, autograd/row_adjoint.mojo, and 265..268 those of the
# Fourier operations, autograd/spectral_session.mojo; a saved program that holds a custom operation's backward may hold them.)
# (lane w1026: 313 the backward of a table of distances, autograd/pair_adjoint.mojo, and 314 a rule's elementwise
# operations in float64, autograd/wide.mojo, held the same way.)
# Session layers through 189, projected LSTM and its output selector at 190..191, the
# special-function family at 240..249 (lane scvi-1, autograd/special_session.mojo; 192..239 no operation takes, refused by
# name at replay as 89 and 92 are), message passing with edge features at 300..309 (lane gnn-edge-1,
# autograd/gnn_edge.mojo; 250..299 no operation of this lane takes, refused by name at replay); onnx-ops-4's
# non_max_suppression and its count take 250 / 251 (autograd/nms.mojo; merge-wave-5); fft-2's spectral family takes
# 260..268 (range ..269, autograd/spectral_session.mojo; merge-wave-7); 252..259 and 270..299 stay unused.
# Above it, 315 is the planner's own chain and is never loaded; 320..324 (log1p, expm1, arctan, arcsin, tan: audit w1474a,
# autograd/op_declared.mojo `op_is_elementary`) are admitted by name
# nn-blocks-qkv end
# nn-blocks-scan begin: the scan over a captured cell (autograd/nn_scan.mojo), version 3 records only; its
# node's integer words hold the nested cell's own program words, checked when the scan runs.
comptime PROGRAM_SCAN_CODE = 118
# nn-blocks-scan end
# nn-blocks-cbw begin: 126, a custom operation with a user-defined backward
# rule (autograd/nn_cbw.mojo OPS_CUSTOM_VJP; version 3 records): its integer
# and float arguments hold both captured programs
comptime PROGRAM_CBW_CODE = 126
# nn-blocks-cbw end


struct OpsLog(Movable):
    """The operation calls of an inference session since its last reset,
    flattened: entry k's input handles are hs[h_at[k] : h_at[k + 1]], its
    integers ints[i_at[k] : i_at[k + 1]], its floats fs[f_at[k] : f_at[k + 1]]."""
    var code: List[Int]
    var res: List[Int]
    var h_at: List[Int]
    var hs: List[Int]
    var i_at: List[Int]
    var ints: List[Int]
    var f_at: List[Int]
    var fs: List[Float32]
    #: the numbers of fs that float32 does not hold (autograd/program_literals.mojo)
    var literals: ProgramLiterals

    def __init__(out self):
        self.code = List[Int]()
        self.res = List[Int]()
        self.h_at = List[Int]()
        self.hs = List[Int]()
        self.i_at = List[Int]()
        self.ints = List[Int]()
        self.f_at = List[Int]()
        self.fs = List[Float32]()
        self.literals = ProgramLiterals()
        self.h_at.append(0)
        self.i_at.append(0)
        self.f_at.append(0)

    def count(self) -> Int:
        return len(self.code)

    def clear(mut self):
        self.code.clear()
        self.res.clear()
        self.h_at.clear()
        self.hs.clear()
        self.i_at.clear()
        self.ints.clear()
        self.f_at.clear()
        self.fs.clear()
        self.literals.clear()
        self.h_at.append(0)
        self.i_at.append(0)
        self.f_at.append(0)

    def add(mut self, code: Int, hs: List[Int], ints: List[Int], fs: List[Float32], res: Int):
        self.code.append(code)
        self.res.append(res)
        for k in range(len(hs)):  # small-loop(hs: an op's input handles): argument words, no data
            self.hs.append(hs[k])
        for k in range(len(ints)):  # small-loop(ints: an op's integer arguments): argument words, no data
            self.ints.append(ints[k])
        for k in range(len(fs)):  # small-loop(fs: an op's float arguments): argument words, no data
            self.fs.append(fs[k])
        self.h_at.append(len(self.hs))
        self.i_at.append(len(self.ints))
        self.f_at.append(len(self.fs))

    def keep_literal(mut self, value: Float64):
        """The number the last entry's last float argument was rounded from."""
        var at = len(self.fs) - 1
        self.literals.keep(at, self.fs[at], value)


struct OpsProgram(Copyable, Movable):
    """A captured inference program (the value encoding is the module
    docstring's)."""
    var live: Bool
    var n_in: Int
    var in_shapes: List[ShapeN]
    #: PROGRAM_IN_FLOAT or PROGRAM_IN_IDS per input
    var in_kinds: List[Int]
    #: session handles of the parameters, and the shapes they had at capture
    var params: List[Int]
    var param_shapes: List[ShapeN]
    #: PROGRAM_PARAM_* per parameter; a shorter list means weights for the rest
    var param_kinds: List[Int]
    var code: List[Int]
    var a_at: List[Int]
    var args: List[Int]
    var i_at: List[Int]
    var ints: List[Int]
    var f_at: List[Int]
    var fs: List[Float32]
    #: the numbers of fs that float32 does not hold (autograd/program_literals.mojo); read by 64-bit evaluations of a
    #: saved program only, never by a replay
    var literals: ProgramLiterals
    var outs: List[Int]
    var out_shapes: List[ShapeN]
    #: 1 per output whose words are int32 (an argmax, a function's integers: find_peaks), set by capture and kept by the
    #: saved record; EMPTY when every output is float32 words (lane w878: such an output read back as a float's bits)
    var out_ids: List[Int]

    def __init__(out self):
        self.live = True
        self.n_in = 0
        self.in_shapes = List[ShapeN]()
        self.in_kinds = List[Int]()
        self.params = List[Int]()
        self.param_shapes = List[ShapeN]()
        self.param_kinds = List[Int]()
        self.code = List[Int]()
        self.a_at = List[Int]()
        self.args = List[Int]()
        self.i_at = List[Int]()
        self.ints = List[Int]()
        self.f_at = List[Int]()
        self.fs = List[Float32]()
        self.literals = ProgramLiterals()
        self.outs = List[Int]()
        self.out_shapes = List[ShapeN]()
        self.out_ids = List[Int]()
        self.a_at.append(0)
        self.i_at.append(0)
        self.f_at.append(0)

    def n_nodes(self) -> Int:
        return len(self.code)

    def n_values(self) -> Int:
        """Inputs plus node results (the non-negative refs)."""
        return self.n_in + len(self.code)

    def param_kind(self, j: Int) -> Int:
        """PROGRAM_PARAM_* of parameter j."""
        if j < len(self.param_kinds):
            return self.param_kinds[j]
        return PROGRAM_PARAM_WEIGHT

    def end_node(mut self):
        """Close the node whose code, args, ints and floats were just appended."""
        self.a_at.append(len(self.args))
        self.i_at.append(len(self.ints))
        self.f_at.append(len(self.fs))


def same_shape(a: ShapeN, b: ShapeN) -> Bool:
    if a.ndim != b.ndim:
        return False
    for k in range(a.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        if a.d[k] != b.d[k]:
            return False
    return True


def shape_text(s: ShapeN) -> String:
    var out = String("(")
    for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): message text, no data
        if k > 0:
            out += ", "
        out += String(s.d[k])
    return out + ")"


def program_refuses_node(code: Int, n_args: Int) -> Bool:
    """Operations a program cannot hold: the reserved code 47, which names
    no operation, and embedding and take (autograd/ops_api.mojo
    OPS_EMBEDDING = 32, OPS_TAKE = 41) called with a caller array of ids
    (one tensor argument; the integer arguments carry the array's address).
    With the ids as a tensor (two tensor arguments) they are held."""
    if code == 47:
        return True
    if code == 32 or code == 41:
        return n_args != 2
    return False


def program_sparse_tables(p: OpsProgram) -> List[Bool]:
    """Per parameter of p, whether an embedding(sparse=True) node reads it as
    its table: the record's own word (the node's integers are padding_idx,
    scale_grad_by_freq, sparse), so a saved and loaded program says it too.
    One walk of the nodes, once a fit or a distribution."""
    var out = List[Bool](length=len(p.params), fill=False)
    for k in range(p.n_nodes()):  # driver-loop: over captured operations
        if p.code[k] != 32 or p.i_at[k + 1] - p.i_at[k] < 3 or p.ints[p.i_at[k] + 2] == 0:
            continue
        var table = p.args[p.a_at[k]]
        if table < 0:
            out[-table - 1] = True
    return out^


def program_sparse_operands(p: OpsProgram) -> List[Int]:
    """The operands of p (its inputs, then its parameters) that an
    embedding(sparse=True) node reads as its table: what the node that runs p
    inside another graph (a checkpointed segment, a scan's cell) hands the
    session or the program it stands in. One walk, once a decoded node."""
    var out = List[Int]()
    for k in range(p.n_nodes()):  # driver-loop: over captured operations
        if p.code[k] != 32 or p.i_at[k + 1] - p.i_at[k] < 3 or p.ints[p.i_at[k] + 2] == 0:
            continue
        var table = p.args[p.a_at[k]]
        if table < p.n_in:
            out.append(table if table >= 0 else p.n_in - table - 1)
    return out^


# ---------------------------------------------------------------- words
def _put_shape(mut xi: List[Int64], s: ShapeN):
    xi.append(Int64(s.ndim))
    for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape words, no data
        xi.append(Int64(s.d[k]))


#: or-ed into the rank word of an OUTPUT shape whose words are int32 (`OpsProgram.out_ids`; lane w878): a record without
#: an integer output is written as it was
comptime _OUT_IDS_BIT = 16


def _put_out_shape(mut xi: List[Int64], s: ShapeN, ids: Bool):
    """An output's shape words: `_put_shape`'s, the rank word marked for an output of int32 words."""
    if not ids:
        _put_shape(xi, s)
        return
    xi.append(Int64(s.ndim + _OUT_IDS_BIT))
    for k in range(s.ndim):  # small-loop(ndim: tensor rank, at most 8): shape words, no data
        xi.append(Int64(s.d[k]))


def program_words(p: OpsProgram) -> Tuple[List[Int64], List[Float32]]:
    """The program's description as checkpoint extension words:
    ints [record version, n_in, (ndim, dims...) per input, (version 2
    only) one kind word per input, n_params,
    (ndim, dims...) per parameter, n_nodes, per node (code, n_args, the
    refs, n_ints, the ints, n_floats), n_out, the output refs, (ndim,
    dims...) per output, then the numbers float32 does not hold, if any
    (autograd/program_literals.mojo)]; floats every node's float arguments in
    node order."""
    var xi = List[Int64]()
    var any_ids = False
    for k in range(len(p.in_kinds)):  # driver-loop: over program inputs
        if p.in_kinds[k] != PROGRAM_IN_FLOAT:
            any_ids = True
    var v3 = False
    for k in range(len(p.params)):  # driver-loop: over program parameters
        if p.param_kind(k) != PROGRAM_PARAM_WEIGHT:
            v3 = True
    for k in range(p.n_nodes()):  # driver-loop: over program nodes
        if p.code[k] > PROGRAM_MAX_CODE_V2:
            v3 = True
    var version: Int = PROGRAM_RECORD_VERSION if v3 else (
        PROGRAM_RECORD_VERSION_2 if any_ids else PROGRAM_RECORD_VERSION_1)
    xi.append(Int64(version))
    xi.append(Int64(p.n_in))
    for k in range(p.n_in):  # driver-loop: over program inputs
        _put_shape(xi, p.in_shapes[k])
    if any_ids or v3:
        for k in range(p.n_in):  # driver-loop: over program inputs
            xi.append(Int64(p.in_kinds[k]))
    xi.append(Int64(len(p.params)))
    for k in range(len(p.params)):  # driver-loop: over program parameters
        _put_shape(xi, p.param_shapes[k])
    if v3:
        for k in range(len(p.params)):  # driver-loop: over program parameters
            xi.append(Int64(p.param_kind(k)))
    var nn = p.n_nodes()
    xi.append(Int64(nn))
    for k in range(nn):  # driver-loop: over program nodes
        xi.append(Int64(p.code[k]))
        xi.append(Int64(p.a_at[k + 1] - p.a_at[k]))
        for j in range(p.a_at[k], p.a_at[k + 1]):  # small-loop(args: a node's input refs): description words, no data
            xi.append(Int64(p.args[j]))
        xi.append(Int64(p.i_at[k + 1] - p.i_at[k]))
        for j in range(p.i_at[k], p.i_at[k + 1]):  # small-loop(ints: a node's integer arguments): description words, no data
            xi.append(Int64(p.ints[j]))
        xi.append(Int64(p.f_at[k + 1] - p.f_at[k]))
    xi.append(Int64(len(p.outs)))
    for k in range(len(p.outs)):  # driver-loop: over program outputs
        xi.append(Int64(p.outs[k]))
    for k in range(len(p.outs)):  # driver-loop: over program outputs
        _put_out_shape(xi, p.out_shapes[k], k < len(p.out_ids) and p.out_ids[k] != 0)
    p.literals.put(xi)
    return (xi^, p.fs.copy())


struct _Reader(Movable):
    var at: Int
    var n: Int

    def __init__(out self, n: Int):
        self.at = 0
        self.n = n

    def take(mut self, xi: List[Int64], what: String) raises -> Int:
        if self.at >= self.n:
            raise Error(what + ": the program record ends early")
        var v = Int(xi[self.at])
        self.at += 1
        return v

    def shape(mut self, xi: List[Int64], what: String) raises -> ShapeN:
        var nd = self.take(xi, what)
        # A rank-0 shape (a scalar: ShapeN.scalar, rn_shape of no dims) is a tape shape `_put_shape` writes, e.g. a
        # loss summed over every axis with keepdims 0 (ops_api `_reduce_n`); refusing it made every program with a
        # scalar output unloadable (box job cpc1-0003, native check batch_source row 1).
        if nd < 0 or nd > RN_MAX_RANK:
            raise Error(what + ": a program shape has 0 to 8 dimensions")
        var dims = List[Int](capacity=nd)
        for _ in range(nd):  # small-loop(ndim: tensor rank, at most 8): shape words, no data
            dims.append(self.take(xi, what))
        # lane w464a (2026-12-17): rn_shape refuses a product that wraps (the one check of a saved shape's count: a
        # training checkpoint compares it with the values its layout holds)
        return rn_shape(dims, what)

    def out_shape(mut self, xi: List[Int64], what: String, mut ids: Bool) raises -> ShapeN:
        """An OUTPUT's shape (`_put_out_shape`): whether its words are int32 into `ids`, and an extent of 0 served (an
        output of no element: a function's empty answer, autograd/function_node.mojo)."""
        var nd = self.take(xi, what)
        ids = nd >= _OUT_IDS_BIT
        if ids:
            nd -= _OUT_IDS_BIT
        if nd < 0 or nd > RN_MAX_RANK:
            raise Error(what + ": a program shape has 0 to 8 dimensions")
        var dims = List[Int](capacity=max(nd, 1))
        var none = False
        for _ in range(nd):  # small-loop(ndim: tensor rank, at most 8): shape words, no data
            var extent = self.take(xi, what)
            if extent == 0:
                none = True
            elif extent < 0 or extent > (1 << 40):
                raise Error(what + ": a program output's extent is out of range")
            dims.append(extent)
        if not none:
            return rn_shape(dims, what)
        # (no element: the extents are never multiplied into a size, each is bounded above)
        var d = Array[Int, RN_MAX_RANK](fill=1)
        for k in range(nd):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
            d[k] = dims[k]
        return ShapeN(nd, d^)


def program_from_words(xi: List[Int64], xf: List[Float32], what: String) raises -> OpsProgram:
    """The program `program_words` wrote, checked word by word (every ref
    names an input, a parameter or an earlier node). Its parameters are the
    caller's to fill: `params` holds one 0 per parameter shape."""
    var r = _Reader(len(xi))
    var version = r.take(xi, what)
    if version != PROGRAM_RECORD_VERSION_1 and version != PROGRAM_RECORD_VERSION_2 and version != PROGRAM_RECORD_VERSION:
        raise Error(what + ": an unknown program record version")
    var max_code = PROGRAM_MAX_CODE if version == PROGRAM_RECORD_VERSION else PROGRAM_MAX_CODE_V2
    var p = OpsProgram()
    var n_in = r.take(xi, what)
    if n_in < 1:
        raise Error(what + ": a program has at least one input")
    p.n_in = n_in
    for _ in range(n_in):  # driver-loop: over program inputs
        p.in_shapes.append(r.shape(xi, what))
    for _ in range(n_in):  # driver-loop: over program inputs
        var kind: Int = PROGRAM_IN_FLOAT
        if version != PROGRAM_RECORD_VERSION_1:
            kind = r.take(xi, what)
            if kind != PROGRAM_IN_FLOAT and kind != PROGRAM_IN_IDS:
                raise Error(what + ": a program input has an unknown kind")
        p.in_kinds.append(kind)
    var n_p = r.take(xi, what)
    if n_p < 0:
        raise Error(what + ": a damaged parameter count")
    for _ in range(n_p):  # driver-loop: over program parameters
        p.params.append(0)
        p.param_shapes.append(r.shape(xi, what))
    for _ in range(n_p):  # driver-loop: over program parameters
        var pk: Int = PROGRAM_PARAM_WEIGHT
        if version == PROGRAM_RECORD_VERSION:
            pk = r.take(xi, what)
            if pk != PROGRAM_PARAM_WEIGHT and pk != PROGRAM_PARAM_STATE and pk != PROGRAM_PARAM_STATE_WORDS:
                raise Error(what + ": a program parameter has an unknown kind")
        p.param_kinds.append(pk)
    var nn = r.take(xi, what)
    if nn < 0:
        raise Error(what + ": a damaged node count")
    var nf_total = 0
    for k in range(nn):  # driver-loop: over program nodes
        var code = r.take(xi, what)
        # (audit w1474a: log1p .. tan, 320..324, in a record of any version: the library writes its own programs as version 1)
        if code < 1 or (code > max_code and not op_is_elementary(code) and not ((code == PROGRAM_SCAN_CODE or code == PROGRAM_CBW_CODE) and version == PROGRAM_RECORD_VERSION)) or code == 47:  # nn-blocks-scan 118, nn-blocks-cbw 126
            raise Error(what + ": node " + String(k) + " holds an unknown operation code " + String(code))
        p.code.append(code)
        var na = r.take(xi, what)
        if na < 0 or na > len(xi):
            raise Error(what + ": a damaged argument count")
        if program_refuses_node(code, na):
            raise Error(what + ": node " + String(k) + " reads a caller's index array, which a program cannot hold")
        for _ in range(na):  # small-loop(args: a node's input refs): description words, no data
            var rf = r.take(xi, what)
            if rf < -n_p or rf >= n_in + k:
                raise Error(what + ": node " + String(k) + " reads a value that is not before it")
            p.args.append(rf)
        var ni = r.take(xi, what)
        if ni < 0 or ni > len(xi):
            raise Error(what + ": a damaged integer count")
        for _ in range(ni):  # small-loop(ints: a node's integer arguments): description words, no data
            p.ints.append(r.take(xi, what))
        var nf = r.take(xi, what)
        if nf < 0 or nf > len(xf) - nf_total:  # lane w464: no wrapping sum (xf[nf_total + j] below)
            raise Error(what + ": a damaged float count")
        for j in range(nf):  # small-loop(fs: a node's float arguments): description words, no data
            p.fs.append(xf[nf_total + j])
        nf_total += nf
        p.end_node()
    if nf_total != len(xf):
        raise Error(what + ": the program record holds extra float words")
    var no = r.take(xi, what)
    if no < 1:
        raise Error(what + ": a program has at least one output")
    for _ in range(no):  # driver-loop: over program outputs
        var rf = r.take(xi, what)
        if rf < -n_p or rf >= n_in + nn:
            raise Error(what + ": an output names no value of the program")
        p.outs.append(rf)
    var any_out_ids = False
    for _ in range(no):  # driver-loop: over program outputs
        var ids = False
        p.out_shapes.append(r.out_shape(xi, what, ids))
        p.out_ids.append(1 if ids else 0)
        any_out_ids = any_out_ids or ids
    if not any_out_ids:
        p.out_ids.clear()
    var constants = 0
    for k in range(len(p.param_shapes)):  # driver-loop: over program parameters
        constants += p.param_shapes[k].count()
    p.literals = program_literals_read(xi, r.at, xf, constants, what)
    return p^
