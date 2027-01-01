# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INFERENCE MODEL'S PARAMETERS, KEPT ON THE GPU (2026-12-17; AGENTS.md "The GPU path" and Care: "Hoist whatever
does not change across iterations (rounded weights, tables, plans, uploaded parameters) so it is computed once and
kept"). A LanguageModelTrainer made by for_inference holds parameters and no optimizer state. On a GPU column
its parameters are uploaded ONCE per model, at its first call after construction or load_parameters, into one
`ByteInferenceSession`, which keeps them on the device with a view of every tensor and the rope table, as predict
keeps a fitted model's arrays; every later call of the model runs on them:

  logits and next_bytes (the trainer dispatch's operation 14): the forward (training/byte_lm_logits.mojo
     `_logits_enqueue`) on a scratch kept for the last call shape, then only the answer leaves the device
     (`_logits_answer`: the logits, masked on the device for a ragged batch, or each row's greedy next byte);
  the loss (operation 15): the forward of the evaluation's [batch, length] inputs, then the trainer's head and loss
     (`identical_gemm_into` and `identical_ce_forward_into`, or the chunked head
     `chunked_lm_head_v2_gemm_forward_into`, as training/byte_lm.mojo `_byte_forward_loss` launches them) on a loss
     scratch kept with the model: no moment, no optimizer word, no gradient; one float comes back.

Was: an upload of every parameter on every logits call (operation 7), a host argmax and a host row copy over the
downloaded logits (training/byte_lm_member.mojo), and on every loss call a whole trainer (the parameters, two zero
moment vectors, the gradient and every training buffer) built, compared and freed (operation 8): about six times
the parameters per call.

THE SAME BITS: the same kernels on the same operands in the same order as the trainer's logits and evaluate (the
block forward is `llama_decoder_layer_forward` on views of the same flat parameters; its `forward_only` admits no
other arithmetic); the mask is a +0.0 fill and the pick an integer-key argmax. So the GPU's answers are the trainer's
and, by the identical contract, the CPU column's (verify: identity.byte-lm-infer.*, held by same_as to their .cpu
twins on every GPU column).

PARAMETERS GIVEN PACKED (lane w965): a model given block-scaled FP8 or FP4 tensors opens by `byte_inference_open_packed`
(operation 17), which decodes them on the device; from there on its session is any other. Its parameters are read back
only when they are asked for (operation 18).

LIFETIME: `byte_inference_open` (operation 13) and its packed form return the address of a heap session; the member's
state owns it (training/byte_lm_member.mojo LmInferenceCell.device, a ByteCoreInference) and frees it with
`byte_inference_close` (operation 16) when the state is freed, its parameters are replaced or it is closed (the next
call opens a new one). One caller uses a state at a time (capi/mojolearn_core.h THREADS), as with the cell's other kept
buffers; every operation runs under the device-work lock (member_call's, or the close's own: a free takes no other lock).

SECOND BINARY: compiled into every GPU column's library (its trainer dispatch, training/byte_lm_native_dispatch.mojo).
Each session is its caller's heap object, so two libraries never share one; the one process-wide word is the upload
count (core/byte_inference_count.mojo, a named slot: an atomic add, safe from any library of the process).

PARALLEL PLAN: every operation is one sequence of device launches over the whole batch, each splitting its rows and
cells across the GPU's threads; the host does the call's admission and one copy each way. A loop here runs over the
model's layers (a driver loop) or a batch's admitted lengths.
"""
from std.memory.alloc import unsafe_alloc
from std.memory import bitcast
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import neural_ctx
from core.device_scan import device_first_token_oob
from training.byte_lm_config import ByteConfig, byte_loss_unignored
from core.nan_canon import NAN_CANON_BITS
from core.device_work_lock import DeviceWorkHold, device_work_entry
from training.byte_lm import (
    byte_dims, _block_weights_dev, _param_dev_view, byte_require_tokens_device,
    _byte_validate_allocations,
)
from training.byte_lm_afn import afn_upload_ids
from training.group_scan import DeviceGroupScan
from training.byte_lm_logits import (
    ByteLogitsScratch, _logits_enqueue, _logits_blocks_enqueue, _logits_answer, _logits_params_upload,
    byte_logits_validate, BYTE_ANSWER_LOGITS, BYTE_ANSWER_NEXT,
)
from training.byte_lm_binding_impl import _validate_slot_table, _read_f32, _read_ids, _write_loss
from training.byte_lm_session_ops import BYTE_LM_NEURAL_CTX
from training.checks.train_loop import _zeros, _zeros_i32, _ones, download_f32
from training.checks.loss import identical_ce_forward_into, identical_ce_ones_floats, identical_ce_workspace_max_floats
from training.checks.loss_contract import REDUCTION_MEAN, CeConfig
from training.chunked_lm_head_v2 import chunked_lm_head_v2_gemm_forward_into
from gemm.neural_dispatch import identical_gemm_into
from gemm.experiments.neural_switches import ROLE_HEAD
from gemm.contract import OP_NT
from transformer.impl.llama.modeling_llama import LlamaDeviceWeights, LlamaRopeTable
# lane w965: parameters given as block-scaled FP8 or FP4, decoded on the device by the format's one kernel, reached through
# its seam (a split library's unit lmunpack holds it: this module compiles none of it)
from core.device_scan import device_first_nonfinite
from gemm.mx_words import mx_blocks, mx_code_bytes
from training.seam_mx_unpack import seam_mx_unpack_device
from training.byte_lm_packed import BYTE_PACKED_F32, BYTE_PACKED_WORDS


struct ByteLossScratch(Movable):
    """The loss's device buffers at the model's evaluation shape [batch, length] (its config's): the forward's
    (`fwd`, a ByteLogitsScratch; for a chunked-head shape its `logits` is one vocabulary panel and its `head_ws` the
    chunked head's workspace), the targets and the cross-entropy's buffers, sized and aliased as the trainer's
    ByteBuffers sizes and aliases them (training/byte_lm.mojo, DEVIATION 3011: `ce_shift` IS the logits). Built at the
    model's first loss and kept: every buffer is written whole before it is read by each loss."""
    var fwd: ByteLogitsScratch
    var targets: DeviceBuffer[DType.int32]
    var ce_max: DeviceBuffer[DType.float32]
    var ce_shift: DeviceBuffer[DType.float32]
    var ce_expo: DeviceBuffer[DType.float32]
    var ce_denom: DeviceBuffer[DType.float32]
    var ce_logdenom: DeviceBuffer[DType.float32]
    var ce_logp_target: DeviceBuffer[DType.float32]
    var ce_nll: DeviceBuffer[DType.float32]
    var ce_logp: DeviceBuffer[DType.float32]
    var ce_logp_sum: DeviceBuffer[DType.float32]
    var ce_smooth: DeviceBuffer[DType.float32]
    var ce_row: DeviceBuffer[DType.float32]
    var ce_total: DeviceBuffer[DType.float32]
    var ce_loss: DeviceBuffer[DType.float32]
    var ce_ones: DeviceBuffer[DType.float32]
    var ce_ws: DeviceBuffer[DType.float32]
    var group: DeviceGroupScan

    def __init__(out self, ctx: DeviceContext, config: ByteConfig) raises:
        var m = config.batch * config.length
        var vocab = config.vocab_size
        var chunked = config.chunked_lm_head_v2
        self.fwd = ByteLogitsScratch(ctx, config.batch, config.length, config, None, chunked_loss=chunked)
        self.targets = _zeros_i32(ctx, m)
        self.ce_max = _zeros(ctx, m)
        if chunked:
            self.ce_shift = _zeros(ctx, 1)
        else:
            self.ce_shift = self.fwd.logits.create_sub_buffer[DType.float32](0, m * vocab)
        self.ce_expo = _zeros(ctx, 1 if chunked else m * vocab)
        self.ce_denom = _zeros(ctx, m)
        self.ce_logdenom = _zeros(ctx, m)
        self.ce_logp_target = _zeros(ctx, m)
        self.ce_nll = _zeros(ctx, m)
        self.ce_logp = _zeros(ctx, 1)
        self.ce_logp_sum = _zeros(ctx, 1)
        self.ce_smooth = _zeros(ctx, 1)
        self.ce_row = _zeros(ctx, m)
        self.ce_total = _zeros(ctx, 1)
        self.ce_loss = _zeros(ctx, 1)
        self.ce_ones = _ones(ctx, 1 if chunked else identical_ce_ones_floats(m, vocab))
        self.ce_ws = _zeros(ctx, 1 if chunked else identical_ce_workspace_max_floats(m, vocab, REDUCTION_MEAN))
        self.group = DeviceGroupScan(ctx)


struct ByteInferenceSession(Movable):
    """One inference model's parameters on the device (module note): the flat parameters uploaded once (and refused
    when one is not finite, on the device), a view of every block tensor, the embedding and the head, the rope table,
    the logits scratch of the last call shape and the loss scratch."""
    var config: ByteConfig
    var ctx: Optional[DeviceContext]
    var flat: DeviceBuffer[DType.float32]
    var weights: List[LlamaDeviceWeights]
    var emb_w: DeviceBuffer[DType.float32]
    var lm_w: DeviceBuffer[DType.float32]
    var rope: LlamaRopeTable
    var scratch: Optional[ByteLogitsScratch]
    var loss: Optional[ByteLossScratch]

    def __init__(out self, var ctx: DeviceContext, var flat: DeviceBuffer[DType.float32], config: ByteConfig) raises:
        """The session of the parameters in `flat` (n_total float32 on the device, registry order, every one finite: the
        two opens below upload or decode them once): views of it, no copy."""
        var weights = List[LlamaDeviceWeights]()
        for layer in range(config.n_layers):  # driver-loop: over decoder layers
            weights.append(_block_weights_dev(ctx, flat, layer, config))
        var vd = config.vocab_size * config.d_model
        var offsets = config.offsets()
        self.emb_w = _param_dev_view(flat, 0, vd)
        self.lm_w = _param_dev_view(flat, offsets[config.n_tensors() - 1], vd)
        self.rope = LlamaRopeTable(ctx, byte_dims(config), Float32(10000), config.length)
        self.weights = weights^
        self.flat = flat^
        self.config = config.copy()
        self.scratch = Optional[ByteLogitsScratch]()
        self.loss = Optional[ByteLossScratch]()
        self.ctx = ctx^

    def __deinit__(deinit self):
        # Buffers die before their context, and the frees they enqueue drain before the context goes (DEVIATION 2520,
        # the order of training/byte_lm_binding_impl.mojo ByteLMSessionTier.__deinit__).
        _ = self.loss^
        _ = self.scratch^
        _ = self.weights^
        _ = self.emb_w^
        _ = self.lm_w^
        _ = self.rope^
        _ = self.flat^
        if self.ctx:
            try:
                self.ctx.value().synchronize()
            except:
                pass
        _ = self.ctx^


comptime _SessionPtr = MutPointer[ByteInferenceSession, MutUntrackedOrigin]


def _session(address: Int, config: ByteConfig) raises -> _SessionPtr:
    """The session at `address`, refused when it is 0 or was opened for another model shape."""
    if address == 0:
        raise Error("byte LM inference: no open session")
    var s = _SessionPtr(unsafe_from_address=address)
    if s[].config.profile() != config.profile():
        raise Error("byte LM inference: the session was opened for another model shape")
    return s


def byte_inference_open(params_address: Int, config: ByteConfig) raises -> Int:
    """Operation 13: the model's parameters (n_total float32 at `params_address`, borrowed for the call) uploaded
    into a new session (module note); its address, which the caller owns until `byte_inference_close`."""
    config.validate()
    var n = config.n_total()
    var slots: List[Int] = [params_address]
    var cells: List[Int] = [n]
    _validate_slot_table(slots, cells, 1)
    var params = _read_f32(params_address, n)
    # the one upload into one device buffer, the non-finite refusal as a device scan (training/byte_lm_logits.mojo
    # `_logits_params_upload`, which also waits for the upload)
    var ctx = neural_ctx[BYTE_LM_NEURAL_CTX]()
    var flat = _logits_params_upload(ctx, params, config)
    return _kept(ByteInferenceSession(ctx^, flat^, config))


def _kept(var session: ByteInferenceSession) -> Int:
    """`session` as a heap object; its address."""
    var owner = unsafe_alloc[ByteInferenceSession](1)
    owner.unsafe_write(session^)
    return Int(owner)


def byte_inference_open_packed(payload: Int, payload_bytes: Int, table_address: Int, config: ByteConfig) raises -> Int:
    """Operation 17 (lane w965): `byte_inference_open` for parameters given packed (training/byte_lm_packed.mojo: the
    `payload_bytes` at `payload` and the table at `table_address`, borrowed for the call). The packed bytes go up in one
    copy; each block-scaled tensor is decoded on the device into its place among the float32 parameters by the one
    unpacking kernel (training/seam_mx_unpack.mojo: gemm/mx_device.mojo), a tensor given as numbers is moved there; the
    packed bytes are then freed: the device keeps the float32 parameters alone. Returns the session's address, or, when a
    value is not finite, -1 - its flat index (the first one's), with nothing opened. One launch or device copy a tensor, one
    wait."""
    config.validate()
    if payload == 0 or payload_bytes < 1 or table_address == 0:
        raise Error("byte LM inference: a packed open takes its payload and its table")
    var table = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=table_address)
    var offsets = config.offsets()
    var n = config.n_total()
    var ctx = neural_ctx[BYTE_LM_NEURAL_CTX]()
    var flat = ctx.enqueue_create_buffer[DType.float32](n)
    var packed = ctx.enqueue_create_buffer[DType.uint8](payload_bytes)
    ctx.enqueue_copy(dst_buf=packed, src_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=payload))
    # the launches' views, held until the wait below
    var words = List[DeviceBuffer[DType.uint32]]()
    var bytes = List[DeviceBuffer[DType.uint8]]()
    try:
        for t in range(config.n_tensors()):  # driver-loop: over the model's tensors (one launch or copy each)
            var form = table[unsafe_offset=BYTE_PACKED_WORDS * t]
            var rows = table[unsafe_offset=BYTE_PACKED_WORDS * t + 1]
            var cols = table[unsafe_offset=BYTE_PACKED_WORDS * t + 2]
            var at = table[unsafe_offset=BYTE_PACKED_WORDS * t + 3]
            var count = rows * cols
            if rows < 1 or cols < 1 or count != offsets[t + 1] - offsets[t]:
                raise Error("byte LM inference: packed tensor " + String(t) + " has not its registry extents")
            if form == BYTE_PACKED_F32:
                var into = flat.create_sub_buffer[DType.float32](offsets[t], count)
                var given = packed.create_sub_buffer[DType.float32](at // 4, count)
                ctx.enqueue_copy(dst_buf=into, src_buf=given)
                continue
            var values = flat.create_sub_buffer[DType.uint32](offsets[t], count)
            var codes = packed.create_sub_buffer[DType.uint8](at, rows * mx_code_bytes(form, cols))
            var scales = packed.create_sub_buffer[DType.uint8](table[unsafe_offset=BYTE_PACKED_WORDS * t + 4], rows * mx_blocks(cols))
            seam_mx_unpack_device(ctx, values, codes, scales, rows, cols, form)
            words.append(values^)
            bytes.append(codes^)
            bytes.append(scales^)
    except error:
        ctx.synchronize()  # the upload still reads `payload`, which the caller frees on a refusal
        raise error^
    var bad = device_first_nonfinite(ctx, flat, n)  # its wait completes the copies and the launches above
    _ = len(words)
    _ = len(bytes)
    _ = packed^
    if bad >= 0:
        return -1 - bad
    return _kept(ByteInferenceSession(ctx^, flat^, config))


def byte_inference_parameters(address: Int, output: Int, config: ByteConfig) raises -> Int:
    """Operation 18 (lane w965): the parameters the session at `address` holds, n_total float32 in registry order, into
    `output`: a model given packed keeps no float32 copy on the host, so its parameters are read from here (its digest,
    `parameters_`, a save). Returns the count. One copy and its wait."""
    var s = _session(address, config)
    var n = config.n_total()
    var slots: List[Int] = [output]
    var cells: List[Int] = [n]
    _validate_slot_table(slots, cells, 0)
    ref ctx = s[].ctx.value()
    ctx.enqueue_copy(dst_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=output), src_buf=s[].flat)
    ctx.synchronize()
    return n


def byte_inference_close(address: Int) raises:
    """Operation 16: the session freed (its buffers, then a wait for their frees, then its context)."""
    if address == 0:
        raise Error("byte LM inference: close takes one open session")
    var owner = _SessionPtr(unsafe_from_address=address)
    # audit w452a: THE DEVICE-WORK LOCK around the frees and the wait on the process context (core/device_work_lock.mojo;
    # the trainer's session entry holds it the same way, training/byte_lm_session_entry.mojo). A model's free
    # (mojolearn_member_free takes no lock: core/process_lock.mojo) reached this with none held, so freeing one model
    # while another thread ran a model on the same context enqueued and waited beside that thread's work. A nested
    # level when the caller already holds it (close, load_parameters: inside member_call)
    var hold = DeviceWorkHold(device_work_entry())
    owner.unsafe_deinit_pointee()
    owner.unsafe_free()
    hold.give()


def byte_inference_logits(address: Int, tokens: Int, output: Int, lengths_address: Int, answer: Int, batch: Int,
                          length: Int, config: ByteConfig) raises -> Int:
    """Operation 14: logits or next bytes of int32 `tokens` [batch, length] on the session's parameters. `answer`
    BYTE_ANSWER_LOGITS writes batch * length * vocab float32 to `output` (`lengths_address`, when not 0, a ragged
    batch's int32 row lengths: the logits past them are +0.0); BYTE_ANSWER_NEXT writes one int32 next byte a row at
    its last real position. The logits scratch is kept for the call shape and rebuilt when it changes. Returns the
    values written."""
    var s = _session(address, config)
    if answer != BYTE_ANSWER_LOGITS and answer != BYTE_ANSWER_NEXT:
        raise Error("byte LM inference: the answer is 0 (logits) or 1 (next bytes), got " + String(answer))
    var m = batch * length
    var slots: List[Int] = [tokens]
    var cells: List[Int] = [m]
    if lengths_address != 0:
        slots.append(lengths_address)
        cells.append(batch)
    var n_inputs = len(slots)
    slots.append(output)
    cells.append(batch if answer == BYTE_ANSWER_NEXT else m * config.vocab_size)
    _validate_slot_table(slots, cells, n_inputs)
    var ids = _read_ids(tokens, m)
    var lengths = _read_ids(lengths_address, batch) if lengths_address != 0 else List[Int32]()
    byte_logits_validate(ids, batch, length, config)
    ref ctx = s[].ctx.value()
    var rebuild = True
    if s[].scratch:
        rebuild = not s[].scratch.value().fits(batch, length)
    if rebuild:
        s[].scratch = None  # (the old shape's buffers go first)
        s[].scratch = ByteLogitsScratch(ctx, batch, length, config)
    _logits_enqueue(ctx, s[].weights, s[].emb_w, s[].lm_w, s[].rope, s[].scratch.value(), ids, batch, length, config)
    var written = _logits_answer(ctx, s[].scratch.value(), batch, length, config.vocab_size, answer, lengths, output)
    ctx.synchronize()
    _ = len(ids)  # read by the upload inside `_logits_enqueue`: alive past the wait (AGENTS.md part 6)
    return written


def byte_inference_loss(address: Int, tokens: Int, loss_out: Int, config: ByteConfig) raises -> Int:
    """Operation 15: the mean next-byte cross-entropy of int32 `tokens` [batch, length + 1] at the model's evaluation
    shape on the session's parameters, written as one float32 to `loss_out` (module note: the forward, the trainer's
    head and loss, no optimizer state; the inputs and targets split on their way up, as the trainer splits them,
    `afn_upload_ids`; the inputs refused on the device outside the vocabulary, the targets by the cross-entropy, which
    ignores -100 as the CPU column does and divides by the targets it does not ignore, or both strictly for the chunked
    head). A batch whose every target is -100 answers NaN (the one NaN word) on every column and either head; a
    non-finite loss is answered, as the CPU column answers it. The loss scratch is built at the first loss and kept.
    Returns 1."""
    var s = _session(address, config)
    _byte_validate_allocations(config)
    var batch = config.batch
    var length = config.length
    var m = batch * length
    var count = batch * (length + 1)
    var slots: List[Int] = [tokens, loss_out]
    var cells: List[Int] = [count, 1]
    _validate_slot_table(slots, cells, 1)
    var ids = _read_ids(tokens, count)
    # audit w452a (Andrew, 2026-12-17): THE MEAN'S DIVISOR is the count of targets not ignored (-100), as the CPU
    # column's oracle divides (`ce_divisor(MEAN, ce_count(targets))`); was the row count m, so a batch with an ignored
    # target gave a GPU loss m / count times smaller than the CPU column's. A batch whose every target is ignored has
    # the loss NaN on every column (PyTorch's answer), the one NaN word, and runs nothing
    var unignored = byte_loss_unignored(ids, batch, length)
    if unignored == 0:
        _write_loss(loss_out, bitcast[DType.float32](NAN_CANON_BITS))
        return 1
    ref ctx = s[].ctx.value()
    if not s[].loss:
        s[].loss = ByteLossScratch(ctx, config)
    ref sc = s[].loss.value()
    var vocab = config.vocab_size
    afn_upload_ids(ctx, sc.fwd.ids, sc.targets, ids, batch, length)
    if config.chunked_lm_head_v2:
        # the chunked head reads every target as a vocabulary index (the CPU column's chunked head refuses the same)
        byte_require_tokens_device(ctx, sc.group, sc.fwd.ids, sc.targets, config)  # its wait also completes the uploads
    else:
        # the inputs refused on the device; the targets are the cross-entropy's to admit, which ignores
        # IGNORE_INDEX_DEFAULT (-100), as the CPU column's loss does (training/byte_lm_host.mojo `byte_host_loss`,
        # `ce_forward_oracle`; the member admits -100 only where an id is a target alone, its last column). Was the
        # trainer evaluate's strict rule, which refused on a GPU the -100 targets the CPU column ignores
        if device_first_token_oob(ctx, sc.fwd.ids, m, vocab) >= 0:  # its wait also completes the uploads
            raise Error("byte LM: token ID outside configured vocabulary")
    _logits_blocks_enqueue(ctx, s[].weights, s[].emb_w, s[].rope, sc.fwd, batch, length, config)
    if config.chunked_lm_head_v2:
        chunked_lm_head_v2_gemm_forward_into(
            ctx, sc.ce_loss, sc.ce_max, sc.ce_denom, sc.ce_row, sc.fwd.logits, sc.fwd.head_ws,
            sc.fwd.stages[config.n_layers - 1].residual2, s[].lm_w, sc.targets, m, vocab, config.d_model,
        )
    else:
        identical_gemm_into[ROLE=ROLE_HEAD](ctx, sc.fwd.logits, sc.fwd.stages[config.n_layers - 1].residual2,
            s[].lm_w, sc.fwd.head_ws, m, vocab, config.d_model, OP_NT)
        identical_ce_forward_into(ctx, sc.ce_max, sc.ce_shift, sc.ce_expo, sc.ce_denom, sc.ce_logdenom,
            sc.ce_logp_target, sc.ce_nll, sc.ce_logp, sc.ce_logp_sum, sc.ce_smooth, sc.ce_row, sc.ce_total,
            sc.ce_loss, sc.fwd.logits, sc.targets, sc.ce_ones, sc.ce_ws, m, unignored, CeConfig.causal_lm(vocab))
    var losses = download_f32(ctx, sc.ce_loss, 1)  # waits for the loss
    _ = len(ids)  # read by the uploads: alive past their wait (AGENTS.md part 6)
    # audit w452a: a non-finite loss is ANSWERED, as the CPU column's host loss answers it (training/byte_lm_host.mojo
    # `byte_host_loss`, no refusal); was refused here (the trainer evaluate's rule, which keeps its own refusal on both
    # columns). Its NaN word is made the one word by the member (training/byte_lm_member.mojo `_inference_query`)
    _write_loss(loss_out, losses[0])
    return 1
