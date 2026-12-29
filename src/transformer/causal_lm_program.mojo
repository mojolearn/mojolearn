# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`CausalLM.generate` as ONE `Program.decode` over ONE operation session
(lane x45c-causal-generate-program-decode, 2026-11-09; plan
plan EXECUTOR_CONSOLIDATION_AND_CLEANUP (git history) row X4 "CausalLM.generate as
Program.decode", API plan EXECUTOR_X1_API (git history) section 4).

`CausalLMProgram` is one inference `OpsSession` on the device holding

- the embedding table, the final norm weight and the head (or the tied
  table) as uploaded parameters, read in place at every run;
- every layer's weights as ONE packed parameter (`upload_block`), its carried
  float state as ONE declared state tensor and, where the block carries
  integers (attention: cached tokens; Mamba-2: buffer length; Mamba-3:
  buffer length and pending), one int32-word state tensor: the layers of a
  stack of any mix of attention, Mamba-1, Mamba-2 and Mamba-3 blocks are
  state tensors of this one session, not one executor per layer;
- the rows state (autograd/generation_ops.mojo: row status, lengths, eos
  ids, the alive word and the sampler's position).

One decode step is the captured body

    ids (b, 1) -> embedding -> step op per layer -> rms_norm -> head -> lm_pick -> ids (b, 1)

and the condition `lm_alive` (some row active, no row failed). A read runs
the prompt (L > 1) eagerly through the same ops, captures the body at its
first L = 1 step, and runs every further token as the executor's bounded
loop (`control_run`): the chunk rule enqueues several bodies between two
status reads, the gate undoes the writes of bodies past the stop, and the
token record is kept on the device. Nothing crosses to the host between
tokens: no per-layer state round trip, no host token loop, no host logits.

Lane fixed15-decode (2026-11-25): a fixed15_v1 layer (any parts mask) is
one attention step op over weights the program adopts at its open
(`attn_step_adopt_source`): the profile constructor of the block entries
(transformer/fixed15_layer_weights.mojo, the same uploads and per-part
checks as op 35 and the decode session open), the planes of each part the
mask sets and the float32 weight of each part it clears, behind a
one-float placeholder weights tensor. A fixed15_v1 head is `OPS_LINEAR15`
over the adopted head planes (`llama_int15_proj`, the resident session's
head call). So under the fixed15_v1 default `generate` stays one program on
the GPU, with the bits of the per-layer route: the same step op over the
same weights constructor, the same head product.

A read with generation rules or beams (transformer/generation_rules.mojo, transformer/generation_beams.mojo) has their
words behind the rows state (`CausalProgramTail`), in the same tensor, so the loop's gate covers them; a longer or
shorter tail makes a new rows tensor and drops the captured body, never the weights. With beams the pick is OPS_LM_BEAM
and every layer's cache follows the rows that run on (OPS_LM_BEAM_CACHE): the step is still one captured body.

Weights are keyed by the caller's addresses and the process weight epoch
(core/weight_epoch.mojo); the state is loaded from the caller's arrays at
every read and exported once at its end (the caller's arrays are the truth
between public calls).
"""
from std.memory import bitcast, unsafe_memcpy
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.cast_in import CastIn, CAST_KIND_SIGNED
from core.neural_context import neural_ctx
from transformer.weight_epoch import weight_epoch
from sequence.ops import FP
from sequence.exec_device import DeviceExec
from autograd.rankn import ShapeN
from autograd.ops_api import (
    OpsSession, ops_session_open, ops_session, ops_session_close, OPS_DEVICE, OPS_EMBEDDING, OPS_RMS_NORM,
    OPS_TRANSFORMER_LINEAR,
)
from autograd.generation_ops import (
    OPS_LM_PICK, OPS_LM_ALIVE, OPS_LM_BEAM, OPS_LM_BEAM_CACHE, OPS_LM_RULED_PICK, lm_rows_words, LM_PICK_GREEDY,
    LM_PICK_SAMPLE,
)
from transformer.generation_beams import BEAM_FROM
from autograd.block_step_ops import (
    OPS_M1_STEP, OPS_M2_STEP, OPS_M3_STEP, OPS_ATTN_STEP, BLOCK_PART_WEIGHTS, BLOCK_PART_STATE,
    BLOCK_PART_WORDS, block_weight_sizes, block_state_sizes, block_int_words, block_step_reports_to_host,
    block_offsets, block_guard, OPS_LINEAR15, attn_step_adopt_source, linear15_adopt, _attn_dims, _attn_opts,
)
from transformer.fixed15_layer_weights import (
    _int15_entry_parts, _upload_planes, _upload_planes_one, _profile_weights, _lean_for_w,
)
from transformer.block_options import BLOCK_OPTION_ADDRS
from transformer.impl.llama.modeling_llama import LlamaDeviceWeights
from max.gpu.host import DeviceContext
from autograd.program_control import control_prepare, control_run
from autograd.program_io import ProgramInput
from autograd.program_loop import LOOP_CHECK_AUTO

comptime _CTX = "MojolearnNeuralTransformerContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnNeuralTransformerContextFastV3"


def _pieces(addrs: List[Int], sizes: List[Int], what: String) raises -> List[CastIn]:
    """One float32 C-order source per piece; an absent piece (size 0) is an
    empty source. A null address for a present piece is refused."""
    if len(addrs) != len(sizes):
        raise Error("CausalLM: " + what + ": expected " + String(len(sizes)) + " arrays, got " + String(len(addrs)))
    var out = List[CastIn](capacity=len(sizes))
    for i in range(len(sizes)):  # driver-loop: over a block's weight or state pieces (model structure)
        if sizes[i] == 0:
            out.append(CastIn.f32_c(0, 0, 1))
        elif addrs[i] == 0:
            raise Error("CausalLM: " + what + ": null buffer address at piece " + String(i))
        else:
            out.append(CastIn.f32_c(addrs[i], sizes[i], 1))
    return out^


def _ids_src(addr: Int, rows: Int, cols: Int) -> CastIn:
    """A C-contiguous int32 (rows, cols) host array."""
    return CastIn(addr, CAST_KIND_SIGNED, 4, rows, cols, cols * 4, 4)


# The fixed15 block entry's address layout (transformer_binding_impl
# INT15_ENTRY_ADDRS): 13 base slots, the options tail, then the planes.
comptime _F15_PLANES_AT = 13 + BLOCK_OPTION_ADDRS


def _fixed15_layer(ctx: DeviceContext, ints: List[Int], weights: List[Int], planes: List[Int]) raises -> LlamaDeviceWeights:
    """Lane fixed15-decode: a fixed15_v1 attention layer's device weights
    from the program descriptor (`weights` in `block_weight_sizes` order:
    the nine base pieces then the eleven optional ones; `planes` the parts
    mask and 21 plane addresses), through the block entries' own checks and
    constructor (`_int15_entry_parts`, `_upload_planes`, `_profile_weights`),
    so the layer's weights are op 35's. Once per program open."""
    if len(planes) != 22 or len(weights) != 9 + BLOCK_OPTION_ADDRS:
        raise Error("CausalLM: a fixed15_v1 layer takes 20 weight pieces and its mask with 21 plane addresses")
    var dims = _attn_dims(ints)
    var opts = _attn_opts(ints)
    var what = String("CausalLM decode program (fixed15_v1 layer)")
    # [x, the nine base weights, k cache, v cache, y, the optional tail, planes]
    var a = List[Int](length=_F15_PLANES_AT + 21, fill=0)
    for i in range(9):  # small-loop(9: the base weight slots): address words, no data
        a[1 + i] = weights[i]
    for i in range(BLOCK_OPTION_ADDRS):  # small-loop(11: the optional weight slots): address words, no data
        a[13 + i] = weights[9 + i]
    for i in range(21):  # small-loop(21: the seven plane triples): address words, no data
        a[_F15_PLANES_AT + i] = planes[1 + i]
    var parts = _int15_entry_parts(a, _F15_PLANES_AT, planes[0], opts.gated(), what)
    var p15 = _upload_planes(ctx, dims, opts, a, _F15_PLANES_AT, parts)
    return _profile_weights(ctx, dims, opts, a, p15^, what)


struct CausalLMLayerSpec(Copyable, Movable):
    """One layer of the stack: its step op, the op's integer and float
    arguments, and the host addresses of its weight pieces in
    `block_weight_sizes` order (0 for an absent optional piece). `planes`
    (lane fixed15-decode): empty for a float32 layer; for a fixed15_v1
    attention layer its parts mask and the 21 plane addresses (three per
    projection, q k v o gate up down; zeros for a part the mask clears),
    and then the weight piece of each part the mask sets is 0."""
    var code: Int
    var ints: List[Int]
    var fs: List[Float32]
    var weights: List[Int]
    var planes: List[Int]

    def __init__(out self, code: Int, var ints: List[Int], var fs: List[Float32], var weights: List[Int],
                 var planes: List[Int]):
        self.code = code
        self.ints = ints^
        self.fs = fs^
        self.weights = weights^
        self.planes = planes^


struct CausalLMDecodeResult(Movable):
    """What one read produced: the picked tokens step-major (`wrote` steps of
    b ids), the forwards run (a failed pick still ran its forward) and the
    first failing token (-1 none)."""
    var tokens: List[Int32]
    var wrote: Int
    var forwards: Int
    var bad_token: Int

    def __init__(out self):
        self.tokens = List[Int32]()
        self.wrote = 0
        self.forwards = 0
        self.bad_token = -1


struct CausalProgramTail(Copyable, Movable):
    """What a read's rules and beams add to its rows state and its pick, from the read descriptor."""
    var address: Int  # the caller's int32 words: the rules' table, then the beam state, which is written back
    var words: Int
    var table: Int  # the table's words, 0: no rule
    var bans: Int
    var columns: Int
    var beams: Int  # 0: no search
    var most: Int
    var early: Int
    var longest: Int
    var fs: List[Float32]  # the CUT_* words

    def __init__(out self, address: Int, p: List[Int], f: List[Float32]):
        self.address = address
        self.words = p[13]
        self.table = p[14]
        self.bans = p[15]
        self.columns = p[16]
        self.beams = p[17]
        self.most = p[18]
        self.early = p[19]
        self.longest = p[20]
        self.fs = [f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8]]


def _same_words(a: List[Float32], b: List[Float32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a pick's floats)
        if bitcast[DType.uint32](a[i]) != bitcast[DType.uint32](b[i]):
            return False
    return True


struct CausalLMProgram(Movable):
    var sid: Int
    var b: Int
    var v: Int
    var d: Int
    var eps: Float32
    var embed: Int
    var norm: Int
    var head: Int
    #: lane fixed15-decode: the head is OPS_LINEAR15 over adopted planes
    #: (`head` is then its placeholder weights tensor)
    var head15: Bool
    var codes: List[Int]
    var ints: List[List[Int]]
    var fs: List[List[Float32]]
    var w: List[Int]
    var st: List[Int]
    var q: List[Int]
    var rows: Int
    var n_rows: Int
    var n_eos: Int
    #: the captured decode body and condition (0 until the first L = 1 step)
    var body: Int
    var cond: Int
    #: the pick's operation (OPS_LM_PICK, or OPS_LM_RULED_PICK under rules) and the arguments the body was captured with
    var pick: Int
    var pick_ints: List[Int]
    var pick_fs: List[Float32]
    #: the beams of a search (0: a pick), and where the rows state holds the row each row's caches come from
    var beams: Int
    var origins: Int
    #: the version key: every weight address and the weight epoch at load
    var key: List[Int]
    var epoch: Int
    var closed: Bool

    def __init__(out self, pe: Int, v: Int, d: Int, pn: Int, eps: Float32, ph: Int, b: Int,
                 layers: List[CausalLMLayerSpec], n_eos: Int, head15: List[Int]) raises:
        """Upload the weights (`pe` the (v, d) table, `pn` the (d) final norm
        or 0 for none, `ph` the (v, d) head or 0 for tied) and allocate the
        state of every layer for `b` rows (loaded at each read). `head15`:
        empty, or the fixed15_v1 head's plane triple (hi, lo, exponents of
        the (v, d) head, tied or not), which then replaces `ph`."""
        if len(head15) != 0 and len(head15) != 3:
            raise Error("CausalLM: the decode program's fixed15_v1 head takes three plane addresses")
        if b < 1 or v < 1 or d < 1:
            raise Error("CausalLM: B, vocab and d_model must be positive")
        if pe == 0:
            raise Error("CausalLM: null embedding address")
        if pn != 0 and not (eps >= 0):
            raise Error("CausalLM: rms_norm eps must be at least 0")
        self.epoch = weight_epoch()
        var ex = DeviceExec(neural_ctx[_CTX]())
        self.sid = ops_session_open[DeviceExec, OPS_DEVICE](ex^, False)
        self.b = b
        self.v = v
        self.d = d
        self.eps = eps
        self.embed = 0
        self.norm = 0
        self.head = 0
        self.head15 = len(head15) == 3
        self.codes = List[Int]()
        self.ints = List[List[Int]]()
        self.fs = List[List[Float32]]()
        self.w = List[Int]()
        self.st = List[Int]()
        self.q = List[Int]()
        self.rows = 0
        self.n_eos = n_eos
        self.n_rows = lm_rows_words(b, n_eos)
        self.body = 0
        self.cond = 0
        self.pick = OPS_LM_PICK
        self.pick_ints = List[Int]()
        self.pick_fs = List[Float32]()
        self.beams = 0
        self.origins = 0
        # The version key is the read descriptor's (`causal_program_open`
        # sets it from the layout `causal_program_matches` compares with).
        self.key = List[Int]()
        self.closed = False
        try:
            var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
            # lane fx-llama-refuse-watermark: the session is this program's
            # own and each layer has its own state tensor; outside the step
            # ops it is written only by `load_layer` (`load_block` of the
            # word and of the floats), which resets the attention entries'
            # refusal watermark, and a decode loop that ran bodies past its
            # stop drops the entries (autograd/program_control.mojo). Read
            # on every IDENTICAL build.
            s[].steps.attn_cache_private = True
            self.embed = s[].upload(CastIn.f32_c(pe, v, d), False)
            if pn != 0:
                self.norm = s[].upload(CastIn.f32_c(pn, 1, d), False)
            # lane fixed15-decode: the one-float placeholder weights tensor of
            # an adopted product (never read by its op)
            var one: List[Float32] = [Float32(0)]
            if self.head15:
                var ctx15 = s[].ex.ctx.copy()
                self.head = s[].upload(CastIn.f32_c(Int(one.unsafe_ptr()), 1, 1), False)
                var hp = _upload_planes_one(ctx15, head15, 0, v, d, "head")
                var head_w = s[].buffer(self.head)
                linear15_adopt(ctx15, s[].steps, head_w, hp^)
            else:
                self.head = self.embed if ph == 0 else s[].upload(CastIn.f32_c(ph, v, d), False)
            for i in range(len(layers)):  # driver-loop: over the model's layers (one packed weight, state and words tensor each)
                ref spec = layers[i]
                var code = spec.code
                var ints = spec.ints.copy()
                var wh: Int
                if len(spec.planes) > 0:
                    if code != OPS_ATTN_STEP:
                        raise Error("CausalLM: only an attention layer computes under fixed15_v1")
                    wh = s[].upload(CastIn.f32_c(Int(one.unsafe_ptr()), 1, 1), False)
                    var ctx15 = s[].ex.ctx.copy()
                    var w15 = _fixed15_layer(ctx15, ints, spec.weights, spec.planes)
                    var lean = _lean_for_w(ints[4], w15)
                    var layer_w = s[].buffer(wh)
                    attn_step_adopt_source(s[].steps, w15^, layer_w, ints, lean)
                else:
                    var wsizes = block_weight_sizes(code, ints)
                    wh = s[].upload_block(code, ints, BLOCK_PART_WEIGHTS, _pieces(spec.weights, wsizes, "weights"),
                                          List[Int]())
                # The state tensor is allocated here and loaded at every read
                # (`load_layer`); its initial contents are the device's zeros.
                var ssizes = block_state_sizes(code, ints)
                var zsrc = List[CastIn](capacity=len(ssizes))
                var most = 1
                for k in range(len(ssizes)):  # small-loop(ssizes: a block's state pieces): layout arithmetic, no data
                    most = max(most, ssizes[k])
                var zero = List[Float32](length=most, fill=Float32(0))
                for k in range(len(ssizes)):  # small-loop(ssizes: a block's state pieces): one source each
                    zsrc.append(CastIn.f32_c(Int(zero.unsafe_ptr()), ssizes[k], 1) if ssizes[k] > 0
                                else CastIn.f32_c(0, 0, 1))
                var sh = s[].upload_block(code, ints, BLOCK_PART_STATE, zsrc, List[Int]())
                _ = len(zero)  # keep-alive past the staging copies
                var qh = 0
                var nk = block_int_words(code)
                if nk > 0:
                    qh = s[].upload_block(code, ints, BLOCK_PART_WORDS, List[CastIn](), List[Int](length=nk, fill=0))
                if code == OPS_ATTN_STEP and ints[7] == 0:
                    # A full-causal cache is append-only behind its position
                    # word: the loop's gate restores the word, not the cache.
                    s[].declare_append(sh, qh)
                self.codes.append(code)
                self.ints.append(ints^)
                self.fs.append(spec.fs.copy())
                self.w.append(wh)
                self.st.append(sh)
                self.q.append(qh)
            _ = len(one)  # keep-alive past the placeholder uploads
            self._make_rows(self.n_rows)
            s[].ex.sync()
        except error:
            self.close()
            raise error

    def __deinit__(deinit self):
        if not self.closed:
            try:
                ops_session_close[DeviceExec, OPS_DEVICE](self.sid)
            except:
                pass

    def close(mut self):
        if self.closed:
            return
        self.closed = True
        try:
            ops_session_close[DeviceExec, OPS_DEVICE](self.sid)
        except:
            pass

    def matches(self, key: List[Int], n_eos: Int) raises -> Bool:
        """Whether this program serves a model whose weights sit at `key`
        ([embedding, norm, head, b, every layer's weight addresses]) at the
        current weight epoch."""
        return not self.closed and self.epoch == weight_epoch() and self.key == key and self.n_eos == n_eos

    # ------------------------------------------------------------ state
    def load_layer(mut self, i: Int, pieces: List[Int], words: List[Int]) raises:
        """Layer i's carried state from the caller's arrays (`block_state_sizes`
        order) and its carried integers, in place."""
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        var code = self.codes[i]
        var ints = self.ints[i].copy()
        if self.q[i] != 0:
            s[].load_block(self.q[i], code, ints, BLOCK_PART_WORDS, List[CastIn](), words)
        s[].load_block(self.st[i], code, ints, BLOCK_PART_STATE,
                       _pieces(pieces, block_state_sizes(code, ints), "state"), List[Int]())

    def export_layers(mut self, pieces: List[List[Int]], mut words: List[List[Int]], reports: List[List[Int]]) raises:
        """Every layer's state into the caller's arrays and its carried
        integers into `words`, behind one wait; Mamba reports (`reports[i]`,
        0 addresses skipped, empty for none) of the last run too."""
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        # The carried integers come back from their word tensors (two words
        # at most a layer): a resident entry dropped after a loop's overrun
        # rebuilds from the same words.
        var host = List[Float32](length=max(1, 2 * len(self.codes)), fill=Float32(0))
        words.clear()
        for i in range(len(self.codes)):  # driver-loop: over the model's layers (state export, queued)
            var code = self.codes[i]
            var ints = self.ints[i].copy()
            var sizes = block_state_sizes(code, ints)
            var offs = block_offsets(sizes, block_guard(code))
            var buf = s[].buffer(self.st[i])
            for k in range(len(sizes)):  # small-loop(sizes: a block's state pieces): one queued copy each
                if sizes[k] > 0 and pieces[i][k] != 0:
                    s[].ex.download_async(FP(unsafe_from_address=pieces[i][k]), buf.unsafe_offset(offs[k]), sizes[k])
            var nk = block_int_words(code)
            if nk > 0:
                s[].ex.download_async(FP(unsafe_from_address=Int(host.unsafe_ptr()) + 8 * i), s[].buffer(self.q[i]), nk)
            if len(reports[i]) > 0:
                var ctx = s[].ex.ctx.copy()
                block_step_reports_to_host(ctx, s[].steps, code, Int(s[].buffer(self.w[i])), Int(buf), reports[i])
        s[].ex.sync()
        for i in range(len(self.codes)):  # driver-loop: over the model's layers (carried integers)
            var mine = List[Int]()
            for k in range(block_int_words(self.codes[i])):  # small-loop(at most two state words): word decode, no data
                mine.append(Int(bitcast[DType.int32](host[2 * i + k])))
            words.append(mine^)

    def _make_rows(mut self, n: Int) raises:
        """The rows state tensor, of n words (loaded at every read)."""
        var zeros = List[Int32](length=n, fill=Int32(0))
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        self.rows = s[].upload_ids(_ids_src(Int(zeros.unsafe_ptr()), 1, n), ShapeN.matrix(1, n))
        _ = len(zeros)  # keep-alive past the staging copy
        s[].declare_state(self.rows)
        self.n_rows = n

    def _drop_body(mut self) raises:
        if self.body == 0:
            return
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        s[].program_free(self.body)
        s[].program_free(self.cond)
        self.body = 0
        self.cond = 0

    def load_rows(mut self, finished: List[Bool], lengths: List[Int], eos: List[Int], position: Int,
                  tail: CausalProgramTail) raises:
        """The rows state: status, lengths, the eos ids and the sampler's next
        output position; alive = some row unfinished. Then the read's rules and beams."""
        var b = self.b
        if len(finished) != b or len(lengths) != b or len(eos) != self.n_eos:
            raise Error("CausalLM: generation rows do not match the decode program")
        var own = lm_rows_words(b, self.n_eos)
        if self.n_rows != own + tail.words:
            self._drop_body()
            var old = ops_session[DeviceExec, OPS_DEVICE](self.sid)
            old[].reset()
            old[].free(self.rows)
            self._make_rows(own + tail.words)
        var w = List[Int32](length=self.n_rows, fill=Int32(0))
        if tail.words > 0:
            unsafe_memcpy(dest=w.unsafe_ptr().unsafe_offset(own),
                          src=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=tail.address), count=tail.words)
        var alive = 0
        for r in range(b):  # driver-loop: over batch rows (state words, no data)
            w[r] = Int32(1 if finished[r] else 0)
            w[b + r] = Int32(lengths[r])
            w[2 * b + r] = Int32(-1)
            if not finished[r]:
                alive = 1
        w[3 * b] = Int32(alive)
        w[3 * b + 1] = Int32(-1)
        w[3 * b + 2] = Int32(position)
        w[3 * b + 3] = Int32(self.n_eos)
        for i in range(self.n_eos):  # small-loop(eos: the stream's end ids): state words, no data
            w[3 * b + 4 + i] = Int32(eos[i])
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        s[].load_into(self.rows, _ids_src(Int(w.unsafe_ptr()), 1, self.n_rows))
        s[].ex.sync()
        _ = len(w)

    def read_rows(mut self, mut finished: List[Bool], mut lengths: List[Int], tail: CausalProgramTail) raises -> Tuple[Int, Int]:
        """The rows state back: status and lengths into the caller's lists, a search's state into the caller's words;
        returns (alive, first failing token or -1)."""
        var b = self.b
        var host = List[Float32](length=self.n_rows, fill=Float32(0))
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        s[].download(self.rows, FP(unsafe_from_address=Int(host.unsafe_ptr())))
        for r in range(b):  # driver-loop: over batch rows (state words, no data)
            finished[r] = bitcast[DType.int32](host[r]) != 0
            lengths[r] = Int(bitcast[DType.int32](host[b + r]))
        if tail.beams > 0:
            var from_at = lm_rows_words(b, self.n_eos) + tail.table
            unsafe_memcpy(dest=FP(unsafe_from_address=tail.address).unsafe_offset(tail.table),
                          src=host.unsafe_ptr().unsafe_offset(from_at), count=tail.words - tail.table)
        return (Int(bitcast[DType.int32](host[3 * b])), Int(bitcast[DType.int32](host[3 * b + 1])))

    # ------------------------------------------------------------ runs
    def _chain(mut self, ids: Int) raises -> Int:
        """embedding -> every layer's step op -> norm -> head -> pick."""
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        var pad_none: List[Int] = [-1]
        var x = s[].op(OPS_EMBEDDING, [self.embed, ids], pad_none, List[Float32]())
        for i in range(len(self.codes)):  # driver-loop: over the model's layers, one step op each
            var hs: List[Int] = [x, self.w[i], self.st[i]]
            if self.q[i] != 0:
                hs.append(self.q[i])
            x = s[].op(self.codes[i], hs, self.ints[i].copy(), self.fs[i].copy())
        if self.norm != 0:
            var eps: List[Float32] = [self.eps]
            x = s[].op(OPS_RMS_NORM, [x, self.norm], List[Int](), eps)
        var logits: Int
        if self.head15:
            var nk: List[Int] = [self.v, self.d]
            logits = s[].op(OPS_LINEAR15, [x, self.head], nk, List[Float32]())
        else:
            logits = s[].op(OPS_TRANSFORMER_LINEAR, [x, self.head], List[Int](), List[Float32]())
        if self.beams > 0:
            var next = s[].op(OPS_LM_BEAM, [logits, self.rows], self.pick_ints.copy(), self.pick_fs.copy())
            for i in range(len(self.codes)):  # driver-loop: over the model's layers, one cache gather each
                var ints: List[Int] = [self.b, self.origins, self.codes[i]]
                for k in range(len(self.ints[i])):  # small-loop(a layer's op words)
                    ints.append(self.ints[i][k])
                var hs: List[Int] = [next, self.rows, self.st[i]]
                if self.q[i] != 0:
                    hs.append(self.q[i])
                next = s[].op(OPS_LM_BEAM_CACHE, hs, ints, List[Float32]())
            return next
        return s[].op(self.pick, [logits, self.rows], self.pick_ints.copy(), self.pick_fs.copy())

    def set_policy(mut self, pad: Int, greedy: Bool, top_k: Int, seed: UInt64, temperature: Float32,
                   top_p: Float32, tail: CausalProgramTail) raises:
        """The pick's arguments, or a search's; a change drops the captured body."""
        var own = lm_rows_words(self.b, self.n_eos)
        var ints: List[Int]
        var fs: List[Float32]
        var seed_lo = Int(seed & UInt64(0xFFFFFFFF))
        var seed_hi = Int(seed >> 32)
        if tail.beams > 0:
            var state = own + tail.table
            ints = [self.b // tail.beams, self.v, tail.beams, tail.most, tail.early, tail.longest, self.n_eos, state,
                    own if tail.table > 0 else 0, tail.bans, tail.columns, 0 if greedy else 1, 0 if greedy else top_k,
                    seed_lo, seed_hi]
            fs = tail.fs.copy()
            self.origins = state + BEAM_FROM * self.b
        else:
            ints = [self.b, self.v, pad, LM_PICK_GREEDY if greedy else LM_PICK_SAMPLE,
                    0 if greedy else top_k, seed_lo, seed_hi]
            if tail.table > 0:
                ints.append(own)
                ints.append(tail.bans)
                ints.append(tail.columns)
                fs = tail.fs.copy()
            else:
                fs = [Float32(1.0) if greedy else temperature, Float32(1.0) if greedy else top_p]
        self.pick = OPS_LM_RULED_PICK if tail.table > 0 else OPS_LM_PICK  # (its integers' count differs: a change is one of `ints`)
        if ints == self.pick_ints and self.beams == tail.beams and _same_words(fs, self.pick_fs):
            return
        self._drop_body()
        self.beams = tail.beams
        self.pick_ints = ints^
        self.pick_fs = fs^

    def step(mut self, ids_addr: Int, l: Int, mut out: List[Int32]) raises -> Bool:
        """One forward of `l` tokens per row (the prompt, or one token) and
        its pick, eagerly; the picked ids go into `out` (b) and the result is
        the alive word. At its first L = 1 step the program captures the
        decode body and the condition from this very step."""
        var b = self.b
        var s = ops_session[DeviceExec, OPS_DEVICE](self.sid)
        s[].reset()
        var ids = s[].upload_ids(_ids_src(ids_addr, b, l), ShapeN.matrix(b, l))
        var picked = self._chain(ids)
        var bl: List[Int] = [b]
        var alive = s[].op(OPS_LM_ALIVE, [ids, self.rows], bl, List[Float32]())
        if l == 1 and self.body == 0:
            var ins: List[Int] = [ids]
            var po: List[Int] = [picked]
            var ao: List[Int] = [alive]
            self.body = s[].capture(ins, po)
            self.cond = s[].capture(ins, ao)
        var host = List[Float32](length=b, fill=Float32(0))
        s[].download(picked, FP(unsafe_from_address=Int(host.unsafe_ptr())))
        var flag = s[].scalar(alive)
        out.resize(b, Int32(0))
        for r in range(b):  # driver-loop: over batch rows (id words, no data)
            out[r] = bitcast[DType.int32](host[r])
        s[].free(ids)
        s[].reset()
        return flag != Float32(0)

    def decode(mut self, first: List[Int32], n: Int, mut result: CausalLMDecodeResult) raises:
        """Up to n further tokens from the ids `first` (b), as the executor's
        bounded loop over the captured body with the alive condition; the
        tokens of every committed iteration are appended to `result`."""
        if n <= 0:
            return
        if self.body == 0:
            raise Error("CausalLM: the decode body is captured at the first one-token step")
        var b = self.b
        var plan = control_prepare[DeviceExec, OPS_DEVICE](
            self.sid, self.body, self.cond, 0, self.sid, self.sid, n, False, LOOP_CHECK_AUTO, False, True)
        var inputs = List[ProgramInput]()
        inputs.append(ProgramInput(_ids_src(Int(first.unsafe_ptr()), b, 1), ShapeN.matrix(b, 1),
                                   List[Float64](), List[Int64]()))
        var r = control_run[DeviceExec, OPS_DEVICE](self.sid, plan, inputs^)
        _ = len(first)
        var iters = r.iterations
        result.forwards += iters
        if len(r.history) > 0 and iters > 0:
            ref h = r.history[0]
            for k in range(iters * b):  # driver-loop: over the device token record (id words, no data)
                result.tokens.append(bitcast[DType.int32](h.data[k]))
            result.wrote += iters



# ---------------------------------------------------------------- the read
# The one native entry of a CausalLM read on the decode program (the shell,
# bindings/causal_lm_public.mojo `_read_program`, admits the Python model and
# state and calls this through providers/python/causal_lm_program_pyapi.mojo).
#
# p: [b, vocab, d_model, n_layers, n_eos, pad, greedy, top_k, seed_lo, seed_hi,
#     length, n, position, the tail's words, its rules table's words, ban units,
#     columns, beams, most new tokens, early, longest] (`CausalProgramTail`)
# f: [eps, temperature, top_p, penalty, typical, epsilon, eta, min_p, top_h, then
#     each Mamba-2 layer's dt_lo, dt_hi]
# a: [embedding, norm, head, ids (b, length) int32, tokens out (b * n) int32
#     step-major, finished in/out (b) int32, lengths in/out (b) int32,
#     the tail int32 (0 none), eos ids..., n_head15 (0 or 3), the fixed15_v1 head's hi, lo and
#     exponent planes, then per layer: code, n_ints, ints..., n_weights,
#     weights..., n_planes (0 or 22), parts mask and 21 plane addresses,
#     n_state, state arrays..., n_words, words..., n_reports, reports...]
#     (lane fixed15-decode: the two plane lists; a fixed15_v1 head sends a
#     zero head address, a fixed15_v1 layer zero weight slots for its parts)
# Returns [wrote, forwards, bad token (-1 none), alive, per layer its words...].
comptime CAUSAL_PROGRAM_P = 21
comptime CAUSAL_PROGRAM_A = 8
comptime CAUSAL_PROGRAM_F = 9


struct _Cursor:
    var at: Int

    def __init__(out self, at: Int):
        self.at = at

    def take(mut self, a: List[Int]) raises -> Int:
        if self.at >= len(a):
            raise Error("CausalLM: decode program descriptor is short")
        var v = a[self.at]
        self.at += 1
        return v

    def take_list(mut self, a: List[Int]) raises -> List[Int]:
        var n = self.take(a)
        if n < 0:
            raise Error("CausalLM: decode program descriptor holds a negative count")
        var out = List[Int](capacity=n)
        for _ in range(n):  # small-loop(n: a layer's descriptor words): argument words, no data
            out.append(self.take(a))
        return out^


struct CausalProgramLayout(Movable):
    """The parsed per-layer part of a read descriptor."""
    var specs: List[CausalLMLayerSpec]
    var states: List[List[Int]]
    var words: List[List[Int]]
    var reports: List[List[Int]]
    var eos: List[Int]
    var head15: List[Int]
    var key: List[Int]

    def __init__(out self, a: List[Int], p: List[Int], f: List[Float32]) raises:
        if len(p) != CAUSAL_PROGRAM_P or len(a) < CAUSAL_PROGRAM_A or len(f) < CAUSAL_PROGRAM_F:
            raise Error("CausalLM: invalid decode program descriptor")
        var b = p[0]
        var n_layers = p[3]
        var n_eos = p[4]
        self.specs = List[CausalLMLayerSpec]()
        self.states = List[List[Int]]()
        self.words = List[List[Int]]()
        self.reports = List[List[Int]]()
        self.eos = List[Int]()
        self.key = [a[0], a[1], a[2], b]
        var c = _Cursor(CAUSAL_PROGRAM_A)
        for _ in range(n_eos):  # small-loop(n_eos: the stream's end ids): argument words, no data
            self.eos.append(c.take(a))
        # lane fixed15-decode: the fixed15_v1 head's plane triple (or none)
        self.head15 = c.take_list(a)
        if len(self.head15) != 0 and len(self.head15) != 3:
            raise Error("CausalLM: decode program descriptor holds a head plane list of "
                        + String(len(self.head15)) + " words")
        for k in range(len(self.head15)):  # small-loop(head15: the head's plane triple): key words, no data
            self.key.append(self.head15[k])
        var fat = CAUSAL_PROGRAM_F
        for _ in range(n_layers):  # driver-loop: over the model's layers (descriptor parse)
            var code = c.take(a)
            var ints = c.take_list(a)
            var weights = c.take_list(a)
            # lane fixed15-decode: [parts mask, 21 plane addresses], or none
            var planes = c.take_list(a)
            if len(planes) != 0 and len(planes) != 22:
                raise Error("CausalLM: decode program descriptor holds a layer plane list of "
                            + String(len(planes)) + " words")
            var fs = List[Float32]()
            if code == OPS_M2_STEP:
                if fat + 2 > len(f):
                    raise Error("CausalLM: decode program descriptor misses a Mamba-2 dt limit")
                fs.append(f[fat])
                fs.append(f[fat + 1])
                fat += 2
            for k in range(len(ints)):  # small-loop(ints: a layer's op words): key words, no data
                self.key.append(ints[k])
            for k in range(len(weights)):  # small-loop(weights: a layer's weight addresses): key words, no data
                self.key.append(weights[k])
            # the mask and the planes: a model whose mask or planes changed is
            # a new program
            self.key.append(len(planes))
            for k in range(len(planes)):  # small-loop(planes: the mask and 21 plane addresses): key words, no data
                self.key.append(planes[k])
            self.specs.append(CausalLMLayerSpec(code, ints^, fs^, weights^, planes^))
            self.states.append(c.take_list(a))
            self.words.append(c.take_list(a))
            self.reports.append(c.take_list(a))


def causal_program_open(a: List[Int], p: List[Int], f: List[Float32]) raises -> CausalLMProgram:
    """A new decode program for the read descriptor's model."""
    var layout = CausalProgramLayout(a, p, f)
    var prog = CausalLMProgram(a[0], p[1], p[2], a[1], f[0], a[2], p[0], layout.specs, p[4], layout.head15)
    # lane fixed15-decode: the key `causal_program_matches` compares (before,
    # the constructor kept [embedding, norm, head, b, weights...] while the
    # layout's key also holds each layer's integers, so no held program ever
    # matched and every read rebuilt its program and uploaded every weight).
    prog.key = layout.key.copy()
    return prog^


def causal_program_matches(prog: CausalLMProgram, a: List[Int], p: List[Int], f: List[Float32]) raises -> Bool:
    var layout = CausalProgramLayout(a, p, f)
    return prog.matches(layout.key, p[4]) and prog.v == p[1] and prog.d == p[2]


def causal_program_read(mut prog: CausalLMProgram, a: List[Int], p: List[Int], f: List[Float32]) raises -> List[Int]:
    """One read: load every layer's state and the rows, run the prompt (or
    the current token) and up to n - 1 more tokens as the decode loop,
    export the state, the rows and the tokens. A failure leaves the
    caller's arrays as the last export (this read's state is lost: the
    caller marks the stream unusable)."""
    var layout = CausalProgramLayout(a, p, f)
    var b = p[0]
    var length = p[10]
    var n = p[11]
    var fin = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[5])
    var lens = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[6])
    var finished = List[Bool](capacity=b)
    var lengths = List[Int](capacity=b)
    for r in range(b):  # driver-loop: over batch rows (row flags, no data)
        finished.append(fin[unsafe_offset=r] != 0)
        lengths.append(Int(lens[unsafe_offset=r]))
    for i in range(len(layout.specs)):  # driver-loop: over the model's layers (state load)
        prog.load_layer(i, layout.states[i], layout.words[i])
    var tail = CausalProgramTail(a[7], p, f)
    prog.load_rows(finished, lengths, layout.eos, p[12], tail)
    prog.set_policy(p[5], p[6] != 0, p[7], (UInt64(p[9]) << 32) | UInt64(p[8]), f[1], f[2], tail)
    var result = CausalLMDecodeResult()
    var alive = True
    if n >= 1:
        var ids = List[Int32]()
        alive = prog.step(a[3], length, ids)
        result.forwards = 1
        result.wrote = 1
        result.tokens = ids.copy()
        if alive and n > 1 and length > 1 and prog.body == 0:
            # The body is captured at the first one-token step.
            var next = List[Int32]()
            alive = prog.step(Int(ids.unsafe_ptr()), 1, next)
            # Mojo frees a local at its last named use: without this use the
            # old ids list died at unsafe_ptr() (before `ids = next^`) and the
            # step read freed memory as token ids ("embedding: id <address>").
            _ = len(ids)
            result.forwards += 1
            result.wrote += 1
            for r in range(b):  # driver-loop: over batch rows (id words, no data)
                result.tokens.append(next[r])
            ids = next^
        if alive and result.wrote < n:
            prog.decode(ids, n - result.wrote, result)
    var row = prog.read_rows(finished, lengths, tail)
    var bad = row[1]
    if bad >= 0:
        # The failing forward ran; its pick did not commit.
        result.wrote -= 1
    var words = List[List[Int]]()
    prog.export_layers(layout.states, words, layout.reports)
    for r in range(b):  # driver-loop: over batch rows (row flags, no data)
        fin[unsafe_offset=r] = Int32(1 if finished[r] else 0)
        lens[unsafe_offset=r] = Int32(lengths[r])
    var out = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[4])
    for k in range(result.wrote * b):  # driver-loop: over the committed token record (id words, no data)
        out[unsafe_offset=k] = result.tokens[k]
    var ret: List[Int] = [result.wrote, result.forwards, bad, row[0]]
    for i in range(len(words)):  # driver-loop: over the model's layers (carried integers)
        for k in range(len(words[i])):  # small-loop(at most two state words)
            ret.append(words[i][k])
    return ret^
