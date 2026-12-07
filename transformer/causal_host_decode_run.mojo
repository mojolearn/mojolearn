# SPDX-License-Identifier: Apache-2.0
"""RUN of the CausalLM typed host decode loop (lane LMD, wave 7b; moved
unchanged out of bindings/causal_lm_public_door.mojo `_host_decode_tokens`,
written by lane LMS, wave 6 part 3).

One read's tokens: per token the read plan's position check, the embedding,
every layer's request (a table call or a block-session call), the norm and
head (float32 linear, or the int15 quantize + GEMM), the pick, the stop test.
Typed words, native buffers and the stream's typed fields only.

THE GIL. The loop is called with the GIL held and keeps exactly the windows
the door's loop had: the GIL is released only inside each image call, by the
door's own call functions, which the loop reaches through the static methods
of `CausalHostDecodeCalls` (a compile-time parameter, no indirection): a
table call releases around its one entry (`_causal_table_call`), a block
session call reserves with the GIL held, runs released, releases
(`transformer_block_session_run_words`; the reserve's busy/closed test relies
on the GIL). Everything else here (zero fills, counter words, the position
check, the pick, the stop test) runs with the GIL held, as before. No Python
object is read or written; no user callback or streamer exists per token.

Serial by nature: each token's forward reads the previous token's pick and
state, each layer the previous layer's output; the kernels inside each image
call do their own splitting.
"""
from std.memory import unsafe_memset_zero
from core.entry_table import EntryRef, entry_ref_unresolved
from core.device_plan import DevicePlanHold, device_plan_hold, device_plan_retarget, device_plan_release
from core.hostptr import f32_ptr, i32_ptr
from core.generation_policy_impl import GenerationSamplingScratch
from core.causal_layer_run import CAUSAL_LAYER_TRANSFORMER, CAUSAL_LAYER_MAMBA1
from core.causal_lm_entry_table import (
    CAUSAL_LIN_GEMM_INT15, CAUSAL_LIN_QUANTIZE_INT15, CAUSAL_PRIM_EMBED_FORWARD, CAUSAL_PRIM_NORM_FORWARD,
    CAUSAL_PRIM_LINEAR_FORWARD,
)
from transformer.causal_lm_public_impl import causal_lm_pick_step, causal_lm_rows_done


trait CausalHostDecodeCalls:
    """The two image calls of the loop, supplied by the door that owns their
    GIL windows (static: the loop is instantiated once per door)."""

    @staticmethod
    def table_call(entry: EntryRef, operation: Int, addresses: List[Int], ints: List[Int],
                   floats: List[Float64]) raises -> Int: ...

    @staticmethod
    def session_call(entry: EntryRef, handle: Int, operation: Int, addresses: List[Int],
                     words: List[Int]) raises -> Int: ...


def causal_lm_decode_done(produced: Int, max_new: Int, finished: List[Bool]) -> Bool:
    """The stream's stop test (`GenerationHandle.done`): the token budget is
    spent or every row finished."""
    if produced >= max_new:
        return True
    return causal_lm_rows_done(finished)


struct CausalHostDecodeLayer(Copyable, Movable):
    """One layer of the typed loop: the request words of
    `_causal_layer_run_owned`, built once per read. Per token only the
    input / output addresses, the length word and the counter word change."""

    var session: Bool
    var entry: EntryRef
    var handle: Int
    var operation: Int
    var addresses: List[Int]
    var words: List[Int]
    var floats: List[Float64]
    # Index into the owner's unique layer states (`CausalStateOwner.slots`).
    var slot: Int
    # Address slots of the output and of the Mamba-2 h_last report (-1: none).
    var y_index: Int
    var last_index: Int
    # Word slot of the counter in `words` (-1: not sent; Mamba-1 profile 1).
    var counter_word: Int
    # The old output / report Arrays were zero filled (not a device Mamba).
    var zero_fill: Bool
    # Float32 words of one h_last report (Mamba-2), else 0.
    var report_count: Int
    # A placed ParallelCausalLM's layer owner device (the run's held plan points here before the layer's call, so its
    # Mamba entries take the owner's context); -1: the model is not placed (leftovers 2026-12-07, leftovers2).
    var owner: Int

    def __init__(out self):
        self.session = False
        self.entry = entry_ref_unresolved()
        self.handle = 0
        self.operation = 0
        self.addresses = List[Int]()
        self.words = List[Int]()
        self.floats = List[Float64]()
        self.slot = 0
        self.y_index = -1
        self.last_index = -1
        self.counter_word = -1
        self.zero_fill = True
        self.report_count = 0
        self.owner = -1


struct CausalHostDecodePlan(Movable):
    """Everything the typed loop reads, as words and native buffers."""

    var layers: List[CausalHostDecodeLayer]
    var kind: Int
    # The owner words of part 2, held here for the run: one counter per unique
    # layer state (`CausalStateOwner.layers`), the state's position.
    var counters: List[Int]
    var positions: Int
    var state_capacity: Int
    var limited: Bool
    var max_positions: Int
    var b: Int
    var d: Int
    var v: Int
    # The current forward's length (the first: the stream's current tokens).
    var l: Int
    var ids_address: Int
    var prim: EntryRef
    var lin: EntryRef
    var embed_weight: Int
    var normalize: Bool
    var packed: Bool
    var norm_eps: Float64
    var head_weights: List[Int]
    # Native scratch, sized once per read for the first (longest) forward.
    var x_a: List[Float32]
    var x_b: List[Float32]
    var hn: List[Float32]
    var logits: List[Float32]
    var hi: List[Int8]
    var lo: List[Int8]
    var ex: List[Int32]
    # Two token rows (b words each): a pick writes the half the last committed
    # pick did not, so a failed pick never overwrites the committed tokens.
    var tokens2: List[Int32]
    var committed: Int
    # Per layer: the two h_last report Arrays' addresses (Mamba-2; 0 else) and
    # which of the two the layer's last completed run wrote (-1: none).
    var reports: List[Int]
    var report_used: List[Int]
    var wrote: Int
    var forward_failed: Bool

    def __init__(out self):
        self.layers = List[CausalHostDecodeLayer]()
        self.kind = CAUSAL_LAYER_TRANSFORMER
        self.counters = List[Int]()
        self.positions = 0
        self.state_capacity = 0
        self.limited = False
        self.max_positions = 0
        self.b = 0
        self.d = 0
        self.v = 0
        self.l = 0
        self.ids_address = 0
        self.prim = entry_ref_unresolved()
        self.lin = entry_ref_unresolved()
        self.embed_weight = 0
        self.normalize = False
        self.packed = False
        self.norm_eps = 0.0
        self.head_weights = List[Int]()
        self.x_a = List[Float32]()
        self.x_b = List[Float32]()
        self.hn = List[Float32]()
        self.logits = List[Float32]()
        self.hi = List[Int8]()
        self.lo = List[Int8]()
        self.ex = List[Int32]()
        self.tokens2 = List[Int32]()
        self.committed = -1
        self.reports = List[Int]()
        self.report_used = List[Int]()
        self.wrote = 0
        self.forward_failed = False

    def scratch(mut self):
        """The read's scratch, once per read, ONE BODY for the door's `_read_typed` and the core's `causal_core_read`
        (lane causal-door, 2026-12-07): the two activation buffers, the norm output and the logits for the prompt
        span (b * l), the int15 activation planes when the head is packed (`packed` set first), and the two token
        rows. Unfilled: the loop zero-fills every word a run reads or writes in part before each run, where the old
        per-token loop's fresh Arrays were zero filled (audit ALMS: a fill here was one more pass over
        b*l*(3d+v) words per read)."""
        var span = self.b * self.l
        self.x_a = List[Float32](unsafe_uninit_length=max(1, span * self.d))
        self.x_b = List[Float32](unsafe_uninit_length=max(1, span * self.d))
        self.hn = List[Float32](unsafe_uninit_length=max(1, span * self.d))
        self.logits = List[Float32](unsafe_uninit_length=max(1, span * self.v))
        if self.packed:
            self.hi = List[Int8](unsafe_uninit_length=max(1, span * self.d))
            self.lo = List[Int8](unsafe_uninit_length=max(1, span * self.d))
            self.ex = List[Int32](unsafe_uninit_length=max(1, span))
        else:
            self.hi = List[Int8](length=1, fill=0)
            self.lo = List[Int8](length=1, fill=0)
            self.ex = List[Int32](length=1, fill=0)
        self.tokens2 = List[Int32](length=2 * self.b, fill=0)


def causal_host_decode_run[C: CausalHostDecodeCalls](
    mut plan: CausalHostDecodePlan, capacity: Int, max_new: Int, mut produced: Int,
    mut finished: List[Bool], mut lengths: List[Int], eos: List[Int], pad: Int, greedy: Bool,
    temperature: Float32, top_k: Int, top_p: Float64, seed: UInt64,
    mut tokens: List[Int32], mut sampling: GenerationSamplingScratch,
) raises:
    """`_causal_host_decode_steps` with, for a placed ParallelCausalLM (a layer owner kept), one device plan held for
    the whole run and pointed at each layer's owner by a word compare (leftovers2, 2026-12-07: before, each placed
    layer call entered and left a plan, a slot compare-exchange and a placement-log append under its lock, per layer
    per token). An unplaced model holds nothing (one compare per run)."""
    var hold = DevicePlanHold()
    if len(plan.layers) > 0 and plan.layers[0].owner >= 0:
        hold = device_plan_hold(0)
    try:
        _causal_host_decode_steps[C](hold, plan, capacity, max_new, produced, finished, lengths, eos, pad, greedy,
                                     temperature, top_k, top_p, seed, tokens, sampling)
    finally:
        device_plan_release(hold)


def _causal_host_decode_steps[C: CausalHostDecodeCalls](
    mut hold: DevicePlanHold, mut plan: CausalHostDecodePlan, capacity: Int, max_new: Int, mut produced: Int,
    mut finished: List[Bool], mut lengths: List[Int], eos: List[Int], pad: Int, greedy: Bool,
    temperature: Float32, top_k: Int, top_p: Float64, seed: UInt64,
    mut tokens: List[Int32], mut sampling: GenerationSamplingScratch,
) raises:
    """RUN of the typed host decode loop: up to `capacity` tokens, while a row
    is unfinished. `produced` .. `seed` are the stream's typed fields
    (`GenerationHandle`), passed by reference: `produced`, `finished` and
    `lengths` advance in place exactly as the door's loop advanced them.
    `plan.wrote`, `plan.committed`, the counters and the position record the
    progress of every completed step; `plan.forward_failed` is True when a
    forward (not the position check before it, not the pick after it)
    raised."""
    var b = plan.b
    var d = plan.d
    var v = plan.v
    var no_floats = List[Float64]()
    var emb_addresses: List[Int] = [0, plan.embed_weight, plan.ids_address]
    var emb_words: List[Int] = [0, v, d]
    var norm_addresses: List[Int] = [0, 0, plan.head_weights[0]]
    var norm_words: List[Int] = [0, d]
    var norm_floats: List[Float64] = [plan.norm_eps]
    var hi_address = Int(plan.hi.unsafe_ptr())
    var lo_address = Int(plan.lo.unsafe_ptr())
    var ex_address = Int(plan.ex.unsafe_ptr())
    var logits_address = Int(plan.logits.unsafe_ptr())
    var head_words: List[Int] = [0, v, d]
    var linear_addresses: List[Int] = [logits_address, 0, plan.head_weights[1]]
    var quant_addresses: List[Int] = [hi_address, lo_address, ex_address, 0]
    var quant_words: List[Int] = [0, d]
    # The packed head's plane triple follows the norm and float32 head slots
    # (GenerationHeadSnapshot: [norm, head or None, planes x3]).
    var gemm_addresses = List[Int]()
    if plan.packed:
        gemm_addresses = [logits_address, hi_address, lo_address, ex_address,
                          plan.head_weights[2], plan.head_weights[3], plan.head_weights[4]]
    var mamba1 = plan.kind == CAUSAL_LAYER_MAMBA1
    while plan.wrote < capacity and not causal_lm_decode_done(produced, max_new, finished):  # driver-loop: over decode steps, one model forward each
        var l = plan.l
        # The read plan's position check, at its place: before the forward, outside its failure mark.
        if l < 0 or plan.positions < 0:
            raise Error("CausalLM: negative sequence position")
        if plan.limited and plan.positions + l > plan.max_positions:
            raise Error("CausalLM: max_tokens or sequence exceeds max_positions")
        if plan.positions + l > plan.state_capacity:
            raise Error("CausalLM: sequence exceeds allocated state capacity")
        plan.forward_failed = True
        var n = b * l
        var x = Int(plan.x_a.unsafe_ptr())
        var y = Int(plan.x_b.unsafe_ptr())
        # Embedding (`_causal_model_embedding_prepared`: a zero-filled [b, l, d] output).
        unsafe_memset_zero(f32_ptr(x), n * d)
        emb_addresses[0] = x
        emb_words[0] = n
        _ = C.table_call(plan.prim, CAUSAL_PRIM_EMBED_FORWARD, emb_addresses, emb_words, no_floats)
        # Layers (`_run_snapshot` -> `_causal_layer_run_owned`), in order; a counter is read after the layer
        # before it ran (two layers may share one state).
        for i in range(len(plan.layers)):  # driver-loop: over the model's layers
            # The plan words this layer reads, taken before its request is borrowed.
            var slot = plan.layers[i].slot
            var counter = plan.counters[slot]
            var which = -1
            var report = 0
            if plan.layers[i].last_index >= 0:
                which = 1 if plan.report_used[i] == 0 else 0
                report = plan.reports[2 * i + which]
            var result = 0
            if True:
                ref layer = plan.layers[i]
                if layer.zero_fill:
                    unsafe_memset_zero(f32_ptr(y), n * d)
                layer.addresses[0] = x
                layer.addresses[layer.y_index] = y
                layer.words[1] = l
                if layer.counter_word >= 0:
                    layer.words[layer.counter_word] = counter
                if which >= 0:
                    if layer.zero_fill:
                        unsafe_memset_zero(f32_ptr(report), layer.report_count)
                    layer.addresses[layer.last_index] = report
                if layer.session:
                    result = C.session_call(layer.entry, layer.handle, layer.operation,
                        layer.addresses, layer.words)
                else:
                    if hold.slot >= 0:
                        # a placed model's layer (ParallelCausalLM): the run's held plan on its owner (a word compare)
                        device_plan_retarget(hold, layer.owner)
                    result = C.table_call(layer.entry, layer.operation, layer.addresses, layer.words, layer.floats)
            plan.counters[slot] = counter + l if mamba1 else result
            if which >= 0:
                plan.report_used[i] = which
            var t = x
            x = y
            y = t
        if hold.slot >= 0:
            device_plan_retarget(hold, 0)  # the norm, the head and the next embedding on the process device
        # Head (`_causal_model_head_prepared`, not flat; zero-filled norm output and logits).
        var hn = x
        if plan.normalize:
            hn = Int(plan.hn.unsafe_ptr())
            unsafe_memset_zero(f32_ptr(hn), n * d)
            norm_addresses[0] = hn
            norm_addresses[1] = x
            norm_words[0] = n
            _ = C.table_call(plan.prim, CAUSAL_PRIM_NORM_FORWARD, norm_addresses, norm_words, norm_floats)
        unsafe_memset_zero(f32_ptr(logits_address), n * v)
        head_words[0] = n
        if not plan.packed:
            linear_addresses[1] = hn
            _ = C.table_call(plan.prim, CAUSAL_PRIM_LINEAR_FORWARD, linear_addresses, head_words, no_floats)
        else:
            unsafe_memset_zero(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=hi_address), n * d)
            unsafe_memset_zero(MutPointer[Int8, MutUntrackedOrigin](unsafe_from_address=lo_address), n * d)
            unsafe_memset_zero(i32_ptr(ex_address), n)
            quant_addresses[3] = hn
            quant_words[0] = n
            _ = C.table_call(plan.lin, CAUSAL_LIN_QUANTIZE_INT15, quant_addresses, quant_words, no_floats)
            _ = C.table_call(plan.lin, CAUSAL_LIN_GEMM_INT15, gemm_addresses, head_words, no_floats)
        # The read plan's position advance (the forward's PACK).
        plan.positions = plan.positions + l
        plan.forward_failed = False
        # Pick into the half the committed tokens are not in.
        var half = 1 if plan.committed == 0 else 0
        var dst = Int(plan.tokens2.unsafe_ptr()) + half * b * 4
        causal_lm_pick_step(f32_ptr(logits_address), i32_ptr(dst), b, l, v, finished, lengths, eos, pad,
                            greedy, temperature, top_k, top_p, seed, produced, tokens, sampling)
        plan.committed = half
        emb_addresses[2] = dst
        plan.l = 1
        produced += 1
        plan.wrote += 1
    _ = no_floats
