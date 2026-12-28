# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Whole-model schema over the shared NativeDescriptorCall provider interface.
# Metadata words: program length, option length, CastIn count, classes address,
# classification output width/target, native class-count result address; then
# program words, options, and ten native CastIn words per input (lane w640b: seven, then a stepped view's steps,
# inner and step stride, zeros for a plain input). This is an
# internal engine table, not a separate Python/Torch/MAX provider implementation.
from core.cast_in import CastIn, label_kind_of

comptime MODEL_SOURCE_WORDS = 10
from core.native_descriptor_call import native_descriptor_words
from autograd.model_execution import (
    model_fit_ignore_index,  # lane p090n-loss2
    model_fit_native, model_fit_source_native, model_predict_native, model_class_count,
    model_step_native,  # lane p090n-step
)
from autograd.model import SESSION_WORDS  # lane p090n-resident
from autograd.model import STEP_PART_STEP  # lane driver-gaps
from sequence.exec_trait import Exec
from autograd.model import LOSS_CROSS_ENTROPY, LOSS_NLL, LOSS_WORD_REDUCTION  # lane p090n-loss2
from autograd.nn_losses3 import nn_ignore_class_drop  # lane p090n-loss2
from sequence.ops import FP
from sequence.fit_loop_words import FIT_LOOP_MARK
from autograd.batch_source import BATCH_SOURCE_FIT_WORDS
from autograd.model_fit_plan import FitPlan, FitCheckpointHook  # lane dist-train

comptime MODEL_ABI_NAME = "mojolearn.model.execution.v1"
comptime MODEL_FIT = 0
comptime MODEL_FIT_LABELS = 1
comptime MODEL_PREDICT = 2
comptime MODEL_PREDICT_LABELS = 3
# lane stream-fits (2026-11-25): two more trailing marks of a fit's options, read and taken off (as FIT_LOOP_MARK)
# before every count and position below, so the fit ABI of before is unchanged without them.
#   FIT_SOURCE_MARK: Sequential.fit(source=). The options end [..., source words..., mark] (the
#     BATCH_SOURCE_FIT_WORDS words of autograd/batch_source.mojo batch_source_fit_words: the address of the source
#     the handle's owner keeps, and max_steps; lane w3i11-source-keep) and the addresses [..., position out (2 int64
#     words)].
#   FIT_STATE3_MARK: the third optimizer state buffer (centered RMSprop, `optimizer_w_`): the options end [...,
#     mark] and the addresses [..., the buffer]. Before FIT_SOURCE_MARK's words when both are present.
comptime FIT_SOURCE_MARK = 0x46535243
comptime FIT_STATE3_MARK = 0x46535433
# lane p090n-step (2026-12-01): Sequential's training step (train_step, loss_and_grads, apply_gradients;
# autograd/model.mojo model_step_state). The options end [..., part, FIT_STEP_MARK] and the addresses [..., loss out
# (one float32), gradient (n_params float32: out for loss_and_grads, in for apply_gradients)], BEFORE
# FIT_STATE3_MARK's word and buffer when both are present; read last, so every fit of before reads its marks as it
# did (one compare more a fit request).
comptime FIT_STEP_MARK = 0x46535450
# lane p090n-resident (2026-12-01): a training step names the model's training session (the parameters and the
# optimizer buffers kept on the device between calls, sequence/model_train_session_device.mojo): its options end
# [..., owner, token, count, continuing, FIT_SESSION_MARK, part, FIT_STEP_MARK] (the model's identity word, the
# session's token, the parameter count, 1 when the binding holds a session the call must find). Read only inside a
# step request, after the step's own words, so a fit and a step without a session read as before. The dispatch
# answers 1 in the result word when the session holds the training state after the call, else 0 (the model's own
# arrays hold it).
comptime FIT_SESSION_MARK = 0x46535353
comptime FIT_SESSION_WORDS = 4
# lane fp16-infer-2 (2026-11-29): a float16 predict (MODEL_PREDICT / MODEL_PREDICT_LABELS, a sliding window too)
# names the model's device-resident float16 weight block: its options end [..., owner, token, count, mark]
# (sequence/perf3_seq_resident_words.mojo's three words: the model's identity, the block's token, the parameter
# count). The words are read and taken off here, before every other count and position, so the predict ABI of
# before is unchanged without them. The device dispatch swaps the params address for the block
# (sequence/model_resident_device.mojo); the host dispatch serves its own kept block (lane fp16-storage-1,
# sequence/model_resident_host.mojo).
comptime MODEL_RESIDENT_MARK = 0x4D524631
# lane nf-leftovers-2 (2026-12-02): Sequential.fit(graph=) / predict(graph=) (the graph layers, autograd/nn_graph_kinds.mojo).
# The options end [..., nodes, edges, MODEL_GRAPH_MARK] and the addresses [..., the int32 edge list (2 * edges
# words, [src | dst]), the float32 edge weights or 0], AFTER every other mark: read and taken off FIRST, so every
# request of before reads its marks as it did (one compare more a request).
comptime MODEL_GRAPH_MARK = 0x4D475248
comptime MODEL_GRAPH_WORDS = 2
comptime MODEL_RESIDENT_WORDS = 3
# lane fp16-storage-1 (2026-11-29): the float32 predict names the model's resident float32 block the same way, with
# this mark instead (same three words, same token: one record and one store for both kinds; the float32 block is
# keyed by the owner word, the float16 one by owner + SEQ_RESIDENT_HALF_KEY). The device dispatch serves it from the
# store, the host dispatch reads params_ in place (sequence/model_resident_device.mojo, model_resident_host.mojo).
comptime MODEL_RESIDENT_F32_MARK = 0x4D524633
# lane dist-train (2026-12-07): Sequential.fit(devices=, logical_shards=, checkpoint_every=, checkpoint_path=), THE FIT
# PLAN (autograd/model_fit_plan.mojo). An array fit's options end [..., device_0 .. device_{D-1}, D, L, every,
# FIT_PLAN_MARK] and its addresses [..., the FitCheckpointHook address or 0], AFTER every other mark: read and taken off
# FIRST (before MODEL_GRAPH_MARK), only for a fit request, so every request of before reads its marks as it did (one
# compare more a fit request). D = 0: no devices (the call's executor; L is then 0).
comptime FIT_PLAN_MARK = 0x46504C4E
comptime FIT_PLAN_MAX_DEVICES = 64


def model_descriptor_words(prog: List[Int], options: List[Int], sources: List[CastIn],
                           classes: Int = 0, outputs: Int = 0, target: Int = 0, count_result: Int = 0) -> List[Int]:
    var words = List[Int]()
    model_descriptor_words_into(words, prog, options, sources, classes, outputs, target, count_result)
    return words^


def model_descriptor_words_into(mut words: List[Int], prog: List[Int], options: List[Int], sources: List[CastIn],
                                classes: Int = 0, outputs: Int = 0, target: Int = 0, count_result: Int = 0):
    """`model_descriptor_words` written into a list the caller keeps (cleared first, its capacity kept): a caller
    that sends a request per step (the C library's Sequential.train_step, lane NN2a2) allocates nothing after its
    first call. One layout, one body."""
    words.clear()
    words.append(len(prog))
    words.append(len(options))
    words.append(len(sources))
    words.append(classes)
    words.append(outputs)
    words.append(target)
    words.append(count_result)
    for word in prog:  # driver-loop: native model description metadata
        words.append(word)
    for word in options:  # driver-loop: native model execution options
        words.append(word)
    for src in sources:  # driver-loop: already admitted input descriptors
        words.append(src.addr)
        words.append(src.kind)
        words.append(src.itemsize)
        words.append(src.rows)
        words.append(src.cols)
        words.append(src.s0)
        words.append(src.s1)
        # lane w640b: a stepped view's words (batch_first=False's input; 0, 0, 0 for every other input)
        words.append(src.steps)
        words.append(src.inner)
        words.append(src.s2)


struct NativeModelRequest(Movable):
    var addresses: List[Int]
    var program: List[Int]
    var options: List[Int]
    var sources: List[CastIn]
    var floats: List[Float64]
    var classes: Int
    var outputs: Int
    var target: Int
    var count_result: Int
    # lane alm-neural (2026-11-24): the fit loop's record words (sequence/fit_loop_words.mojo), or 0. A fit
    # that wants the record ends its options with FIT_LOOP_MARK and its addresses with the words' address;
    # both are taken off here, so every other count and position reads as before.
    var loop_words: Int
    # lane stream-fits: FIT_SOURCE_MARK's words and position-out address (empty / 0: a fit on arrays), and
    # FIT_STATE3_MARK's buffer (0: none)
    var source_words: List[Int]
    var source_out: Int
    var state3: Int
    # lane fp16-infer-2: MODEL_RESIDENT_MARK's words (owner 0: none) and whether the device dispatch put the
    # resident block's device address in addresses[1] (`resident`)
    var resident_owner: Int
    var resident_token: Int
    var resident_count: Int
    var resident: Bool
    # lane fp16-storage-1: the named block is the float16 one (MODEL_RESIDENT_MARK) or the float32 one
    # (MODEL_RESIDENT_F32_MARK); only a predict of the same precision may read it (model_execution _resident_admit)
    var resident_half: Bool
    # lane p090n-step: FIT_STEP_MARK's part (-1: a fit) and its loss and gradient addresses
    var step_part: Int
    var step_loss: Int
    var step_grads: Int
    # lane p090n-resident: FIT_SESSION_MARK's words (owner 0: none) and the four buffer addresses (amp-fix: and the
    # session's AmpSession, SESSION_WORDS words in all, autograd/model.mojo SESSION_A) the dispatch
    # resolved them to (empty: the call trains on the model's arrays, uploaded and downloaded as before)
    var session_owner: Int
    var session_token: Int
    var session_count: Int
    var session_continuing: Bool
    var session_bufs: List[Int]
    # lane nf-leftovers-2: MODEL_GRAPH_MARK's words [edge list address, weights address or 0, nodes, edges] (empty:
    # no graph)
    var graph_words: List[Int]
    # lane dist-train: FIT_PLAN_MARK's words (empty / 0: none) and the FitPlan address the dispatch made (0: none yet)
    var plan_devices: List[Int]
    var plan_shards: Int
    var plan_every: Int
    var plan_hook: Int
    var plan_given: Bool
    var plan: Int
    # lane w833: a predict's rows already on the executor, their address (`sequence/model_device_dispatch.mojo` resolves a
    # source whose address is a member-store slot's negative word); 0: the source is the caller's array
    var x_at: Int

    def __init__(out self, op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int) raises:
        if op < MODEL_FIT or op > MODEL_PREDICT_LABELS:
            raise Error("native model: unknown operation")
        var words = native_descriptor_words(pp, np)
        if len(words) < 7:
            raise Error("native model: missing metadata header")
        var nprog = words[0]
        var nopt = words[1]
        var nsrc = words[2]
        if nprog < 0 or nopt < 0 or nsrc < 0 or len(words) != 7 + nprog + nopt + MODEL_SOURCE_WORDS * nsrc:
            raise Error("native model: invalid metadata span")
        if nf < 0 or (nf > 0 and ff == 0):
            raise Error("native model: invalid scalar span")
        self.addresses = native_descriptor_words(aa, na)
        self.x_at = 0
        self.loop_words = 0
        self.source_words = List[Int]()
        self.source_out = 0
        self.state3 = 0
        self.resident_owner = 0
        self.resident_token = 0
        self.resident_count = 0
        self.resident = False
        self.resident_half = False
        self.step_part = -1
        self.step_loss = 0
        self.step_grads = 0
        self.session_owner = 0
        self.session_token = 0
        self.session_count = 0
        self.session_continuing = False
        self.session_bufs = List[Int]()
        self.graph_words = List[Int]()
        self.plan_devices = List[Int]()
        self.plan_shards = 0
        self.plan_every = 0
        self.plan_hook = 0
        self.plan_given = False
        self.plan = 0
        var marks = 0  # option words taken off the end (marks and the source words)
        # lane dist-train: the fit plan's words, the last mark of a fit request (read first)
        if (op <= MODEL_FIT_LABELS and nopt > 3 and len(self.addresses) >= 1
                and words[7 + nprog + nopt - 1] == FIT_PLAN_MARK):
            var end = 7 + nprog + nopt - 1
            var devices = words[end - 3]
            self.plan_shards = words[end - 2]
            self.plan_every = words[end - 1]
            if (devices < 0 or devices > FIT_PLAN_MAX_DEVICES or nopt < 4 + devices or self.plan_shards < 0
                    or self.plan_every < 0 or (devices > 0 and self.plan_shards < devices)
                    or (devices == 0 and self.plan_shards != 0)):
                raise Error("native model: damaged fit plan words")
            for k in range(devices):  # small-loop(the plan's device ids, at most 64)
                self.plan_devices.append(words[end - 3 - devices + k])
            self.plan_hook = self.addresses.pop()
            if self.plan_every > 0 and self.plan_hook == 0:
                raise Error("native model: damaged fit plan words")
            self.plan_given = True
            nopt -= 4 + devices
            marks += 4 + devices
        # lane nf-leftovers-2: the graph's words, the last mark of any request (read first)
        if (nopt > MODEL_GRAPH_WORDS and len(self.addresses) >= 2
                and words[7 + nprog + nopt - 1] == MODEL_GRAPH_MARK):
            var first = 7 + nprog + nopt - 1 - MODEL_GRAPH_WORDS
            var weights = self.addresses.pop()
            var edges = self.addresses.pop()
            self.graph_words = [edges, weights, words[first], words[first + 1]]
            nopt -= MODEL_GRAPH_WORDS + 1
            marks += MODEL_GRAPH_WORDS + 1
            if words[first] < 1 or words[first + 1] < 0 or (words[first + 1] > 0 and edges == 0):
                raise Error("native model: damaged graph words")
        # lane fp16-infer-2: a predict's resident-block words; lane fp16-storage-1: either kind's mark (at most two
        # compares a predict call, once a call; the float32 mark, which every Sequential predict now carries, first)
        var resident_mark = words[7 + nprog + nopt - 1] if (op >= MODEL_PREDICT and nopt > MODEL_RESIDENT_WORDS) else 0
        if resident_mark == MODEL_RESIDENT_F32_MARK or resident_mark == MODEL_RESIDENT_MARK:
            self.resident_half = resident_mark == MODEL_RESIDENT_MARK
            var first = 7 + nprog + nopt - 1 - MODEL_RESIDENT_WORDS
            self.resident_owner = words[first]
            self.resident_token = words[first + 1]
            self.resident_count = words[first + 2]
            nopt -= MODEL_RESIDENT_WORDS + 1
            marks += MODEL_RESIDENT_WORDS + 1
            if self.resident_owner == 0 or self.resident_token <= 0 or self.resident_count <= 0:
                raise Error("native model: damaged resident block words")
        var looped = (op <= MODEL_FIT_LABELS and nopt > 0 and na > 0
                      and words[7 + nprog + nopt - 1] == FIT_LOOP_MARK)
        if looped:
            nopt -= 1
            marks += 1
            self.loop_words = self.addresses.pop()
        if (op <= MODEL_FIT_LABELS and nopt > BATCH_SOURCE_FIT_WORDS and len(self.addresses) > 1
                and words[7 + nprog + nopt - 1] == FIT_SOURCE_MARK):
            var first = 7 + nprog + nopt - 1 - BATCH_SOURCE_FIT_WORDS
            for k in range(BATCH_SOURCE_FIT_WORDS):  # small-loop(the source words)
                self.source_words.append(words[first + k])
            nopt -= BATCH_SOURCE_FIT_WORDS + 1
            marks += BATCH_SOURCE_FIT_WORDS + 1
            self.source_out = self.addresses.pop()
            if self.source_words[0] == 0 or self.source_out == 0:
                raise Error("native model: damaged batch source words")
        if (op <= MODEL_FIT_LABELS and nopt > 0 and len(self.addresses) > 0
                and words[7 + nprog + nopt - 1] == FIT_STATE3_MARK):
            nopt -= 1
            marks += 1
            self.state3 = self.addresses.pop()
        # lane p090n-step: a training step's part and its two addresses, the last mark read
        if (op == MODEL_FIT and nopt > 1 and len(self.addresses) > 2
                and words[7 + nprog + nopt - 1] == FIT_STEP_MARK):
            self.step_part = words[7 + nprog + nopt - 2]
            nopt -= 2
            marks += 2
            self.step_grads = self.addresses.pop()
            self.step_loss = self.addresses.pop()
            if self.step_part < 0:
                raise Error("native model: damaged training step words")
            # lane p090n-resident: the step's session words, read only inside a step request
            if nopt > FIT_SESSION_WORDS and words[7 + nprog + nopt - 1] == FIT_SESSION_MARK:
                var first = 7 + nprog + nopt - 1 - FIT_SESSION_WORDS
                self.session_owner = words[first]
                self.session_token = words[first + 1]
                self.session_count = words[first + 2]
                self.session_continuing = words[first + 3] != 0
                nopt -= FIT_SESSION_WORDS + 1
                marks += FIT_SESSION_WORDS + 1
                if self.session_owner == 0 or self.session_token <= 0 or self.session_count <= 0:
                    raise Error("native model: damaged training session words")
        self.program = List[Int]()
        self.options = List[Int]()
        self.sources = List[CastIn]()
        self.floats = List[Float64]()
        self.classes = words[3]
        self.outputs = words[4]
        self.target = words[5]
        self.count_result = words[6]
        var at = 7
        for _ in range(nprog):  # driver-loop: borrow admitted model words
            self.program.append(words[at])
            at += 1
        for _ in range(nopt):  # driver-loop: borrow admitted operation options
            self.options.append(words[at])
            at += 1
        at += marks  # the mark words (and a source's words)
        for _ in range(nsrc):  # driver-loop: borrow admitted CastIn records
            var src = CastIn(words[at], words[at + 1], words[at + 2], words[at + 3], words[at + 4], words[at + 5],
                             words[at + 6])
            if words[at + 7] > 0:
                src = src.stepped(words[at + 7], words[at + 9])  # lane w640b (inner is cols // steps)
            self.sources.append(src)
            at += MODEL_SOURCE_WORDS
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        for i in range(nf):  # driver-loop: native scalar metadata
            self.floats.append(scalars[unsafe_offset=i])
        if op <= MODEL_FIT_LABELS:
            # 13 addresses: validation data; 15: validation data with the training and validation lengths
            if nsrc != (5 if (len(self.addresses) == 13 or len(self.addresses) == 15) else 2):
                raise Error("native model: missing fit input descriptors")
        elif nsrc != 1:
            raise Error("native model: prediction requires one input descriptor")

    def graph_address(self) -> Int:
        """lane nf-leftovers-2: the address of the graph words (NgkGraph.set_input reads them), 0 without a graph.
        The list lives as long as the request."""
        if len(self.graph_words) != 4:
            return 0
        return Int(self.graph_words.unsafe_ptr())

    def session_address(self) -> Int:
        """lane p090n-resident: the address of the session's SESSION_WORDS buffer addresses (autograd/model.mojo),
        0 when the dispatch resolved none. The list lives as long as the request."""
        if len(self.session_bufs) != SESSION_WORDS:
            return 0
        return Int(self.session_bufs.unsafe_ptr())

    def label_kind(self) raises -> Int:
        var src = self.sources[1]
        src.check("y")
        if src.cols != 1:
            raise Error("model_labels: the labels must be one per row")
        if self.classes == 0 or self.count_result == 0:
            raise Error("model_labels: null buffer address")
        if self.target != 1 and self.target != 2:
            raise Error("model_fit_labels: target must be 1 (cross_entropy) or 2 (bce_with_logits)")
        return label_kind_of(src.kind, src.itemsize, "y")


def model_request_execute[E: Exec](mut ex: E, op: Int, request: NativeModelRequest,
                                  codes: Int = 0, classes: Int = 0) raises -> Int:
    # lane dist-train: THE FIT PLAN. The device dispatch makes the plan of a fit on several devices (it owns their
    # executors, sequence/model_plan_device.mojo) and names it in `request.plan`; a plan naming no replica (a
    # periodic checkpoint only, or the CPU library's devices=(0,)) is made here. Nothing for a request without the
    # mark (one Bool test a call).
    var local_plan = FitPlan(0, 0, 0)
    var plan = request.plan
    if request.plan_given and plan == 0:
        comptime if not E.IS_DEVICE:
            if len(request.plan_devices) > 1 or (len(request.plan_devices) == 1 and request.plan_devices[0] != 0):
                raise Error("ValueError: CPU replay uses devices=(0,); logical shards retain the distributed "
                            + "reduction order")
        else:
            if len(request.plan_devices) > 0:
                raise Error("RuntimeError: mojolearn core: a fit on devices reached the executor without its plan")
        local_plan = FitPlan(request.plan_shards, request.plan_every, request.plan_hook)
        plan = Int(Pointer(to=local_plan))
    if plan != 0 and (request.source_out != 0 or request.step_part >= 0):
        # lane driver-gaps (2026-12-08): a fit from a batch source and train_step / train_steps take devices and
        # logical shards (the streamed and stepped planned instances); a periodic checkpoint stays the array fit's
        if request.plan_every > 0:
            raise Error("ValueError: checkpoint_every applies to a fit on arrays; a fit from a source saves its "
                        + "position with save after a call (steps=), a training step after any step")
        if request.step_part > STEP_PART_STEP:
            raise Error("ValueError: devices= applies to train_step and train_steps; loss_and_grads, "
                        + "apply_gradients and evaluate run on one device")
    var answer = _model_request_run(ex, op, request, codes, classes, plan)
    _ = local_plan.logical_shards
    return answer


def _model_request_run[E: Exec](mut ex: E, op: Int, request: NativeModelRequest, codes: Int, classes: Int,
                                plan: Int) raises -> Int:
    if op == MODEL_FIT_LABELS:
        # lane p090n-loss2: cross_entropy's and nll's ignore_index: a label equal to it is no class; its class is
        # dropped from the sorted labels and its rows' codes become -1 (nn_ignore_class_drop: a scan of the
        # classes once a fit, nothing launched when no label is ignore_index)
        var kept = classes
        var loss_code = request.options[1] % LOSS_WORD_REDUCTION
        if request.target == 1 and (loss_code == LOSS_CROSS_ENTROPY or loss_code == LOSS_NLL):
            kept = nn_ignore_class_drop(ex, codes, request.sources[1].rows, classes, request.classes,
                                        request.sources[1].kind, request.sources[1].itemsize,
                                        model_fit_ignore_index(request.program, request.floats))
        var count = model_class_count(kept, request.outputs, request.target)
        if request.plan_hook != 0:
            # lane dist-train: a periodic checkpoint carries the classes the label sort found (before the loop)
            Pointer[FitCheckpointHook, MutUntrackedOrigin](unsafe_from_address=request.plan_hook)[].class_count = (
                count)
        var epochs = model_fit_native(ex, request.addresses, request.sources, request.program,
                                      request.options, request.floats, codes, count, request.loop_words,
                                      request.state3, kept != classes, request.graph_address(), plan)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=request.count_result)[unsafe_offset=0] = count
        return epochs
    if op == MODEL_FIT:
        if request.source_out != 0:
            return model_fit_source_native(ex, request.addresses, request.program, request.options,
                                           request.floats, request.source_words,
                                           request.source_out, request.loop_words, request.state3,
                                           Optional[List[CastIn]](request.sources.copy()), plan)
        if request.step_part >= 0:
            # lane p090n-step: Sequential's training step (one compare more an array fit request)
            return model_step_native(ex, request.addresses, request.sources, request.program, request.options,
                                     request.floats, request.state3, request.step_part, request.step_loss,
                                     request.step_grads, request.session_address(), request.session_token, plan)
        return model_fit_native(ex, request.addresses, request.sources, request.program,
                                request.options, request.floats, loop_words=request.loop_words,
                                state3=request.state3, graph=request.graph_address(), plan=plan)
    return model_predict_native(ex, request.addresses, request.sources[0], request.program,
                                request.floats, request.options, op == MODEL_PREDICT_LABELS, request.resident,
                                request.resident_count, request.resident_half, request.graph_address(), request.x_at)
