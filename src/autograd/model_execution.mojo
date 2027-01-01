# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native whole-model execution shared by public packed doors and direct sibling
# dispatch. Input metadata has already been admitted to CastIn/native vectors.
# No provider object or CPython entry is used inside these operations.
from std.memory.alloc import unsafe_alloc
from sequence.exec_trait import Exec
from sequence.adafactor import af_shape_words
from sequence.recurrent import OptConfig
from sequence.ops import FP
from core.cast_in import CastIn
from autograd.model import (
    FS_EPOCH, FS_SOURCE, IP64, SPEC2_HEADER, SPEC2_VERSION, FitConfig, FitValidation, ModelSpec, model_fit,
    model_fit_state, model_fit_state_source, model_predict, parse_model,
    OUT_AUTOCAST_F16,  # lane fp16-infer-1
    OUT_NEXT_TOKEN,  # lane p090n-bytelm
    FS_STEP, model_step_state, model_forward_train,  # lane p090n-step
    model_backward_input,  # lane w1106i
    LOSS_POISSON_NLL,  # lane w1369
)
from autograd.batch_source import (
    batch_source_fit_held, source_part_load, program_training_source_refuse, batch_source_part_of,
)
from autograd.model_checkpoint import model_layout
from autograd.weight_import import WI_LAYOUT_NATIVE, _expected, _slot_offset, _slots
from autograd.nn_optim import NN_OPT_ADAFACTOR, NN_OPT_LAMB, NN_SCHED_ARGS
from autograd.nn_optim import NN_TRAIN_MARK, NN_TRAIN_WORDS, nn_train_admit  # lane p090n-optim
from autograd.nn_pgseq import PgSeqTable, pgseq_table  # nn-blocks-pgseq
from autograd.nn_losses3_ops import NN_LOSS_MARK, NN_LOSS_WORDS, nn_loss_admit  # lane p090n-loss2
from autograd.amp_words import AmpConfig, NN_AMP_MARK, NN_AMP_WORDS, nn_amp_admit  # lane mixed-precision
from autograd.sequential_compile_words import seq_compile_cw_at  # lane w600a (S2): the per-class weights' block
from autograd.sequential_compile_words import seq_compile_ms_words  # lane w854: the milestones past the eighth
from autograd.cast_ops import gather_labels
from autograd.profile import ag_profile_on, ag_profile_reset, ag_profile_report
from autograd.sliding_window import SWI_MARK, model_sliding_window_native  # nn-3d-infer
from autograd.sliding_window import SWI_OPT_PRECISION, SWI_PRECISION_F16  # fp16-infer-2
from std.sys.info import size_of  # lane care-2-neural: the step setup store's entry layout word
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock

comptime FIT_INTS = 14
comptime FIT_FLOATS = 9
comptime FIT_ADDRS = 4
comptime FIT_ADDRS_STATE = 8
comptime FIT_INTS_STATE = 15
comptime FIT_ADDRS_VALIDATED = 13
# lane p090n-step (2026-12-01): Sequential.forward, the training-mode forward of one batch, rides the predict request
# with the options [N, seed low, seed high, step, MODEL_TRAIN_FORWARD_MARK] (addresses as a predict's), admitted on
# the predict's refusal path only (as the sliding window's SWI_MARK), so a predict of before makes the tests it made
comptime MODEL_TRAIN_FORWARD_MARK = 0x4D544657
comptime MODEL_TRAIN_FORWARD_WORDS = 5
# lane w1106i: Sequential.backward, the gradient of an output with respect to X, admitted on the same refusal path: options
# [N, transform, train, seed low, seed high, step, MODEL_BACKWARD_MARK], addresses [0, params, dX out, the output's gradient]
comptime MODEL_BACKWARD_MARK = 0x4D424B57
comptime MODEL_BACKWARD_WORDS = 7


def model_fptr(address: Int, what: String) raises -> FP:
    if address == 0:
        raise Error("sequence: null float32 buffer for " + what)
    return FP(unsafe_from_address=address)


def model_float_words(values: List[Float64], start: Int = 0) -> List[Float32]:
    var result = List[Float32]()
    for i in range(start, len(values)):  # driver-loop: admitted native model scalar words
        result.append(Float32(values[i]))
    return result^


def model_seed(words: List[Int], at: Int) raises -> UInt64:
    var lo = words[at]
    var hi = words[at + 1]
    if lo < 0 or hi < 0 or lo > 0xFFFFFFFF or hi > 0xFFFFFFFF:
        raise Error("model: the seed words must be 32-bit non-negative values")
    return (UInt64(hi) << 32) | UInt64(lo)


def model_counts_native(prog: List[Int], table: List[Float64]) raises -> Tuple[Int, Int]:
    """(parameters, outputs) of a description. A model without any parameter counts 0 (lane w716a): the caller that
    trains, saves or loads parameters refuses it (sequence/sequential_member.mojo `_program`)."""
    var spec = parse_model(prog, model_float_words(table), True)
    return (spec.n_params, spec.out_features())


def model_fit_loss_at(prog: List[Int], fp: List[Float64]) -> Int:
    """The position of compile's loss words (autograd/nn_losses3.mojo NN_LOSS_MARK) in a fit's float words, or
    -1 (lane p090n-loss2): after the 9 head words, one per layer, the schedule's NN_SCHED_ARGS words and, when
    present, compile's training words, as model_fit_setup reads them. A few compares, once per fit."""
    var n_layers = prog[SPEC2_HEADER - 1] if len(prog) >= SPEC2_HEADER and prog[0] == SPEC2_VERSION else (
        prog[2] if len(prog) > 2 else 0
    )
    var at = FIT_FLOATS + n_layers + NN_SCHED_ARGS
    if len(fp) >= at + NN_TRAIN_WORDS and fp[at] == Float64(NN_TRAIN_MARK):
        at += NN_TRAIN_WORDS
    if len(fp) >= at + NN_LOSS_WORDS and fp[at] == Float64(NN_LOSS_MARK):
        return at
    return -1


def model_fit_ignore_index(prog: List[Int], fp: List[Float64]) raises -> Int:
    """compile's ignore_index of a fit's float words (lane p090n-loss2; -100, PyTorch's default, when absent),
    admitted as model_fit_setup admits it."""
    var at = model_fit_loss_at(prog, fp)
    if at < 0:
        return -100
    nn_loss_admit(fp[at + 1], fp[at + 2])
    return Int(fp[at + 1])


@fieldwise_init
struct ModelFitSetup(Movable):
    """The parsed description and the fit options of one fit call (model_fit_setup)."""

    var spec: ModelSpec
    var cfg: FitConfig


def model_fit_setup(prog: List[Int], ip: List[Int], fp: List[Float64]) raises -> ModelFitSetup:
    """The description and FitConfig of a fit's program, integer and float words (the 14 or 15 option words, the 9
    head floats, one float per layer, then optionally the schedule's NN_SCHED_ARGS words and the parameter groups'
    words). One body for the array fit (model_fit_native) and the streamed one (model_fit_source_native)."""
    # lane nn-optim: the floats are the 9 head words, one per layer, then (optionally) the schedule's
    # NN_SCHED_ARGS words (autograd/nn_optim.mojo); without them every argument word is 0
    var n_layers = prog[SPEC2_HEADER - 1] if len(prog) >= SPEC2_HEADER and prog[0] == SPEC2_VERSION else (
        prog[2] if len(prog) > 2 else 0
    )
    var table = List[Float32]()
    var sched_args = List[Float64](length=NN_SCHED_ARGS, fill=0.0)
    var table_end = len(fp)
    # nn-blocks-pgseq: the parameter-group words (autograd/nn_pgseq.mojo) follow the schedule's, when the model
    # was compiled with param_groups
    var grouped = len(fp) > FIT_FLOATS + n_layers + NN_SCHED_ARGS
    if len(fp) == FIT_FLOATS + n_layers + NN_SCHED_ARGS or grouped:
        table_end = FIT_FLOATS + n_layers
        for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
            sched_args[k] = fp[table_end + k]
    # lane p090n-optim: compile's training words (autograd/nn_optim.mojo NN_TRAIN_MARK) may follow the schedule's,
    # before the parameter groups' (a group block starts with its group count, never the mark)
    var groups_at = FIT_FLOATS + n_layers + NN_SCHED_ARGS
    var clip_norm = Float64(0)
    var clip_value = Float64(0)
    var accum = 1
    if grouped and len(fp) >= groups_at + NN_TRAIN_WORDS and fp[groups_at] == Float64(NN_TRAIN_MARK):
        clip_norm = fp[groups_at + 1]
        clip_value = fp[groups_at + 2]
        var a = fp[groups_at + 3]
        if not (a == a and a >= 1.0 and a <= 65536.0 and Float64(Int(a)) == a):
            raise Error("ValueError: accumulation_steps must be a whole number from 1 to 65536")
        accum = Int(a)
        nn_train_admit(clip_norm, clip_value, accum)
        groups_at += NN_TRAIN_WORDS
        grouped = len(fp) > groups_at
    # lane p090n-loss2: compile's loss words (autograd/nn_losses3.mojo NN_LOSS_MARK) may follow, before the groups'
    var ignore_index = -100
    var margin_p = 1
    var token_mask = False  # lane p090n-sambafix: compile was given ignore_index for token_cross_entropy
    if grouped and len(fp) >= groups_at + NN_LOSS_WORDS and fp[groups_at] == Float64(NN_LOSS_MARK):
        nn_loss_admit(fp[groups_at + 1], fp[groups_at + 2])
        if fp[groups_at + 3] != 0.0 and fp[groups_at + 3] != 1.0:
            raise Error("ValueError: the loss words' token mask must be 0 or 1")
        ignore_index = Int(fp[groups_at + 1])
        margin_p = Int(fp[groups_at + 2])
        token_mask = fp[groups_at + 3] == 1.0
        groups_at += NN_LOSS_WORDS
        grouped = len(fp) > groups_at
    # lane mixed-precision: compile's autocast and GradScaler words (autograd/amp.mojo NN_AMP_MARK) may follow the loss
    # words, before the groups'; admitted here as compile admits them (one compare a fit when absent)
    var amp = AmpConfig()
    if grouped and len(fp) >= groups_at + NN_AMP_WORDS and fp[groups_at] == Float64(NN_AMP_MARK):
        var kind_f = fp[groups_at + 1]
        if not (kind_f == 0.0 or kind_f == 1.0 or kind_f == 2.0) or (
            fp[groups_at + 2] != 0.0 and fp[groups_at + 2] != 1.0
        ):
            raise Error("ValueError: the mixed-precision words must be a dtype code 0 .. 2 and a 0 / 1 scaler word")
        amp.kind = Int(kind_f)
        amp.scaler = fp[groups_at + 2] == 1.0
        nn_amp_admit(amp.kind, amp.scaler, fp[groups_at + 3], fp[groups_at + 4], fp[groups_at + 5], fp[groups_at + 6])
        if amp.scaler:
            amp.init_scale = Float32(fp[groups_at + 3])
            amp.growth_factor = Float32(fp[groups_at + 4])
            amp.backoff_factor = Float32(fp[groups_at + 5])
            amp.growth_interval = Int(fp[groups_at + 6])
        groups_at += NN_AMP_WORDS
        grouped = len(fp) > groups_at
    # lane w600a (S2): compile(weight=)'s per-class weights may follow, before the groups' (one compare a fit when absent;
    # autograd/sequential_compile_words.mojo SEQ_CW_MARK)
    var class_weight = List[Float32]()
    if grouped and seq_compile_cw_at(fp, groups_at) >= 0:
        var nw = Int(fp[groups_at + 1])
        for k in range(nw):  # small-loop(the classes' weights, once per fit)
            class_weight.append(Float32(fp[groups_at + 2 + k]))
        groups_at += 2 + nw
        grouped = len(fp) > groups_at
    # lane w854: MultiStepLR's milestones past the eighth may follow, before the groups' (one compare a fit when absent;
    # autograd/sequential_compile_words.mojo SEQ_MS_MARK)
    if grouped:
        var further = seq_compile_ms_words(fp, groups_at)
        for k in range(2, further):  # small-loop(the further milestones, once per fit)
            sched_args.append(fp[groups_at + k])
        groups_at += further
        grouped = len(fp) > groups_at
    for i in range(FIT_FLOATS, table_end):  # driver-loop: admitted native model scalar words
        table.append(Float32(fp[i]))
    var spec = parse_model(prog, table)
    var opt = OptConfig(ip[3], ip[4], Float32(fp[1]), Float32(fp[2]), Float32(fp[3]), Float32(fp[4]), Float32(fp[5]))
    var offsets = List[Int]()
    # lane w995: max_grad_norm reads the parameter tensors too (NnTrainLane: clip_grad_norm_ in the contract's order,
    # the norm of the per-tensor norms); the layout is derived once a fit, only for the fits that read it
    var clip_tensors = clip_norm > 0.0
    if ip[3] == NN_OPT_LAMB or grouped or clip_tensors:
        var names = List[String]()
        model_layout(spec, offsets, names)
    # nn-blocks-pgseq: the group table, once a fit (the runs of one group's tensors, each group's words)
    var groups = PgSeqTable()
    if grouped:
        groups = pgseq_table(fp, groups_at, ip[3], offsets, spec.n_params)
    if ip[3] != NN_OPT_LAMB and not clip_tensors:
        offsets = List[Int]()
    var cfg = FitConfig(
        ip[1], ip[2], opt, Float32(fp[0]), ip[5], ip[6], Float32(fp[7]),
        ip[7], ip[8], ip[9] != 0, model_seed(ip, 10), ip[12],
        fp[6], Float32(fp[8]), ip[13] != 0, sched_args^, offsets^,
    )
    # lane p090n-optim: the training words (0, 0, 1 when absent)
    cfg.clip_norm = Float32(clip_norm)
    cfg.clip_value = Float32(clip_value)
    cfg.accum = accum
    cfg.ignore_index = ignore_index  # lane p090n-loss2 (-100 and 1 when absent)
    cfg.margin_p = margin_p
    cfg.token_ignore = token_mask  # the masked LM head form, decided once a fit by what compile was asked
    cfg.amp = amp  # lane mixed-precision (off when absent)
    if cfg.loss == LOSS_POISSON_NLL and len(class_weight) == 1:
        # lane w1369: PoissonNLLLoss's one number is its eps, no weight (autograd/sequential_compile_words.mojo)
        cfg.poisson_eps = class_weight[0]
    else:
        cfg.class_weight = class_weight^  # lane w600a (S2): empty when compile had no weight
    if ip[3] == NN_OPT_ADAFACTOR:
        var run = 0
        for i in range(spec.n_layers()):  # driver-loop: parameter shapes, once per fit
            for slot in range(_slots(spec, i)):
                var dims = _expected(spec, i, slot, WI_LAYOUT_NATIVE)
                var off = _slot_offset(spec, i, slot)
                var factors = af_shape_words(dims, 0, len(dims))  # (lane w1047: any rank, as torch's last two dimensions)
                var group = 0
                if grouped:
                    while run + 1 < groups.runs() and off >= groups.run_hi[run]:
                        run += 1
                    group = groups.run_group[run]
                cfg.af_tensors.append((off, factors[0], factors[1], group))
    cfg.groups = groups^
    return ModelFitSetup(spec^, cfg^)


# Lane care-2-neural (2026-12-02): a training session's parsed description, kept per session. Before, every
# train_step / train_steps / loss_and_grads / apply_gradients / evaluate call re-ran model_fit_setup: parse_model's
# lists (a dozen plus two shapes a layer), the float table, LAMB's or the groups' layout names and tables and
# Adafactor's tensor walk, all from words that do not change while the binding holds the model's training session
# (any other operation on the model, set_params and compile included, settles the session first and the next step
# opens a new token: sequence/model_train_session_device.mojo). A step that runs on a device session (the dispatch
# resolved one: `session` != 0) now finds its setup here by the session's token and reads it in place; only the
# call's own words (batch, seed, init) are written into it. The words it was made from are kept and compared
# (description, floats and every option word but N, batch, seed, init and resume): a difference, never expected
# within a session, makes the call parse as before. Steps without a device session (the host column, a full session
# store) parse as before and keep nothing. An entry is PINNED while its step runs (a second call on the same token
# meanwhile parses its own); at most _STEP_SETUP_SLOTS entries are kept (memory reasoning: a few models trained at
# once in a process; an ended session's entry is the first unpinned one replaced). Entries live on the heap, the
# store holds their addresses; each entry's first word is its layout word, and an entry of another layout (a binary
# built from other source met this store's name) is never read past that word, used or freed.
comptime _STEP_SETUP_SLOTS = 16


struct _StepSetup(Movable):
    var layout: Int  # FIRST field: read before anything else (store note above)
    var token: Int
    var pins: Int
    var prog: List[Int]
    var ip: List[Int]
    var fp: List[Float64]
    var setup: ModelFitSetup

    def __init__(out self, token: Int, prog: List[Int], ip: List[Int], fp: List[Float64], var setup: ModelFitSetup):
        self.layout = _step_setup_layout()
        self.token = token
        self.pins = 1
        self.prog = prog.copy()
        self.ip = ip.copy()
        self.fp = fp.copy()
        self.setup = setup^


struct _StepSetupStore(Defaultable, Movable):
    var addr: List[Int]
    var lock: List[Int64]

    def __init__(out self):
        self.addr = List[Int]()
        self.lock = List[Int64](length=1, fill=Int64(0))


comptime _STEP_SETUP_NAME = (
    "MojolearnSequentialStepSetupIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    else "MojolearnSequentialStepSetupFastV1"
)
comptime _STEP_SETUP_STORE = SharedSlot[_StepSetupStore, _STEP_SETUP_NAME]
comptime _StepSetupPtr = Pointer[_StepSetup, MutUntrackedOrigin]


def _step_setup_layout() -> Int:
    """An entry's layout word: the sizes of the entry, the description and the fit options (a field added to any
    of them changes it)."""
    return 0x5353 * (1 << 48) + size_of[ModelSpec]() * (1 << 32) + size_of[FitConfig]() * (1 << 16) + size_of[
        _StepSetup
    ]()


def _step_setup_lock_word(
    s: Pointer[_StepSetupStore, MutUntrackedOrigin]
) -> MutPointer[Int64, MutUntrackedOrigin]:
    # The list's buffer is allocated once at creation and never grows.
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](s[].lock.unsafe_ptr())


def _step_setup_same(e: _StepSetupPtr, prog: List[Int], ip: List[Int], fp: List[Float64]) -> Bool:
    """The entry was made from these words: the description, the floats, and every option word but the call's own
    (0 N, 7 batch, 10 and 11 the seed, 13 init, 14 resume). Word compares, no allocation."""
    if len(e[].prog) != len(prog) or len(e[].ip) != len(ip) or len(e[].fp) != len(fp):
        return False
    for i in range(len(prog)):  # driver-loop: over the description's words (model structure, no data)
        if e[].prog[i] != prog[i]:
            return False
    for i in range(len(fp)):  # driver-loop: over the fit's float option words (head, layer and option words)
        if e[].fp[i] != fp[i]:
            return False
    for i in range(len(ip)):  # small-loop(FIT_INTS_STATE = 15 option words)
        if i != 0 and i != 7 and i != 10 and i != 11 and i != 13 and i != 14 and e[].ip[i] != ip[i]:
            return False
    return True


def _step_setup_take(token: Int, prog: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """The address of the session's kept setup made from these words, pinned for the caller; 0 when none is kept
    or it is pinned (the caller makes one: _step_setup_keep)."""
    var s = _STEP_SETUP_STORE.get_or_create_ptr()
    var lock = _step_setup_lock_word(s)
    var layout = _step_setup_layout()
    var found = 0
    shared_slot_lock(lock)
    for i in range(len(s[].addr)):  # small-loop(_STEP_SETUP_SLOTS kept step setups): a token lookup, no data
        var e = _StepSetupPtr(unsafe_from_address=s[].addr[i])
        # audit-e-neural: a pinned or stale entry of the token is passed over, not the end of the search (a stale
        # first entry had made every later call of the session re-parse and allocate a new entry)
        if e[].layout == layout and e[].token == token and e[].pins == 0 and _step_setup_same(e, prog, ip, fp):
            e[].pins = 1
            found = s[].addr[i]
            break
    shared_slot_unlock(lock)
    return found


def _step_setup_keep(made: Int) raises -> Bool:
    """Keep the new pinned entry at `made` (an alloc'ed _StepSetup); when the store is full, the first unpinned
    entry of this layout is replaced and freed. False: every slot is pinned or of another layout, nothing is kept
    (the caller frees `made` after its step)."""
    var s = _STEP_SETUP_STORE.get_or_create_ptr()
    var lock = _step_setup_lock_word(s)
    var layout = _step_setup_layout()
    var gone = 0
    var kept = True
    shared_slot_lock(lock)
    if len(s[].addr) >= _STEP_SETUP_SLOTS:
        kept = False
        for i in range(len(s[].addr)):  # small-loop(_STEP_SETUP_SLOTS kept step setups): the oldest unpinned one
            var e = _StepSetupPtr(unsafe_from_address=s[].addr[i])
            if e[].layout == layout and e[].pins == 0:
                gone = s[].addr.pop(i)
                kept = True
                break
    if kept:
        s[].addr.append(made)
    shared_slot_unlock(lock)
    if gone != 0:
        _step_setup_free(gone)  # out of the store: no lookup reaches it
    return kept


def _step_setup_free(address: Int):
    var p = _StepSetupPtr(unsafe_from_address=address)
    p.unsafe_deinit_pointee()
    p.unsafe_free()


def _step_setup_release(address: Int, kept: Bool) raises:
    """The step that pinned the entry at `address` has run (or raised): unpin it, or free it when it was not kept."""
    if not kept:
        _step_setup_free(address)
        return
    var s = _STEP_SETUP_STORE.get_or_create_ptr()
    var lock = _step_setup_lock_word(s)
    shared_slot_lock(lock)
    _StepSetupPtr(unsafe_from_address=address)[].pins = 0
    shared_slot_unlock(lock)


def model_fit_source_native[E: Exec](
    mut ex: E, addrs: List[Int], prog: List[Int], ip: List[Int], fp: List[Float64],
    words: List[Int], source_out: Int, loop_words: Int = 0, state3: Int = 0,
    sources: Optional[List[CastIn]] = None, plan: Int = 0,
) raises -> Int:
    """Sequential.fit(source=) (lane stream-fits, 2026-11-25): the stateful fit's 8 addresses and 15 integer words
    (N, X and y unused: the source holds the rows) with the batch source's words (autograd/batch_source.mojo
    batch_source_fit_words: the address of the source the handle's owner keeps, in the door's image, and
    max_steps; lane w3i11-source-keep). The source is used HERE in place, never opened or closed: it stands at the
    handle's position; a resume refuses a source that is not the one its state was trained on
    (program_training_source_refuse against the state's FS_SOURCE words) and starts at the state's consumed
    position, whatever the handle's (so a fresh process resumes with a new handle at (0, 0)). Returns the
    iterations run in all (the state's FS_EPOCH).

    Lane stream-fits-2: with validation_data, 13 addresses and 16 integers as the array fit's validated form
    (addresses 8 to 10 unused: the validation rows, targets and classes are `sources` 2 to 4; 11 the validation
    curve, 12 the result words; ip[15] restore_best_weights), or 15 with the validation rows' lengths (address 13
    unused: the training lengths are the source's; 14 the validation lengths).

    `plan` (lane driver-gaps, 2026-12-08): 0, or the FitPlan of `fit(source=, devices=, logical_shards=)`
    (autograd/model_fit_plan.mojo), passed to model_fit_state_source."""
    var validated_lengths = len(addrs) == FIT_ADDRS_VALIDATED + 2 and len(ip) == FIT_INTS_STATE + 1
    var validated = (len(addrs) == FIT_ADDRS_VALIDATED and len(ip) == FIT_INTS_STATE + 1) or validated_lengths
    if not validated and (len(addrs) != FIT_ADDRS_STATE or len(ip) != FIT_INTS_STATE):
        raise Error("model_fit: Sequential.fit(source=) takes 8 addresses and 15 integer parameters (13 and 16 with "
                    + "validation data, 15 and 16 with its lengths)")
    if len(fp) < FIT_FLOATS + 1:
        raise Error("model_fit: Sequential.fit(source=) takes 9 floats plus one per layer")
    var validation = Optional[FitValidation]()
    if validated:
        if not sources or len(sources.value()) != 5:
            raise Error("model_fit: Sequential.fit(source=) with validation data needs its input descriptors")
        ref casts = sources.value()
        var val_lengths = Optional[FP]()
        if validated_lengths:
            val_lengths = Optional[FP](model_fptr(addrs[14], "validation lengths"))
        validation = Optional[FitValidation](FitValidation(
            casts[2], casts[3], casts[4], model_fptr(addrs[11], "validation curve"), ip[15] != 0,
            IP64(unsafe_from_address=addrs[12]), val_lengths,
        ))
    var setup = model_fit_setup(prog, ip, fp)
    var held = batch_source_fit_held(words)
    var src = held[0]
    var max_steps = held[1]
    var sa = addrs[6]
    if sa == 0:
        raise Error("model_fit: null training-state buffer")
    var state = IP64(unsafe_from_address=sa)
    var resume = ip[14] != 0
    if resume:
        var saved = source_part_load(state.unsafe_offset(FS_SOURCE))
        if saved.present:
            # the same sealed data, plan and fields; then the state's consumed position, whatever the handle's
            if not src[].spec.sealed:
                raise Error("ValueError: Sequential.fit(resume=True): the shard index under " + src[].spec.path
                            + " records no content digest, so a resume could not tell these shards from other data "
                            + "of the same shape; call BatchSource.seal(path) once after writing the shards, then "
                            + "open the source again")
            program_training_source_refuse(batch_source_part_of(src[].spec), saved, "Sequential.fit(resume=True)")
            src[].seek(saved.epoch, saved.consumed)
    var prev = model_fptr(addrs[3], "loss_curve")
    if resume and Int(state[unsafe_offset=FS_EPOCH]) > 0:
        prev = model_fptr(addrs[7], "earlier loss_curve")
    _ = model_fit_state_source(ex, setup.spec, setup.cfg, src[], max_steps, model_fptr(addrs[2], "params"),
                               model_fptr(addrs[3], "loss_curve"), model_fptr(addrs[4], "m"),
                               model_fptr(addrs[5], "v"), state, prev, resume, loop_words, state3, source_out,
                               validation, plan)
    return Int(state[unsafe_offset=FS_EPOCH])


def model_fit_native[E: Exec](
    mut ex: E, addrs: List[Int], sources: List[CastIn], prog: List[Int], ip: List[Int], fp: List[Float64],
    codes_dev: Int = 0, n_classes: Int = 0, loop_words: Int = 0, state3: Int = 0, masked: Bool = False,
    graph: Int = 0, plan: Int = 0,
) raises -> Int:
    # `plan` (lane dist-train): 0, or the FitPlan address (autograd/model_fit_plan.mojo): devices, logical shards and
    # a periodic checkpoint; the fit with the training state only (the C library's Sequential always passes it)
    # `masked` (lane p090n-loss2): the label sort's codes hold -1 for the rows whose label was compile's
    # ignore_index (autograd/nn_losses3.mojo nn_ignore_class_drop); the fit trains the masked form of its loss
    # `loop_words` (lane alm-neural, 2026-11-24): the address of the fit loop's record words
    # (sequence/fit_loop_words.mojo), or 0; the model trainer writes it once, after its epoch loop
    # lane rnn-parity-c: 15 addresses with validation_data and lengths: the 13 of a validated fit, then the training
    # lengths (13) and the validation rows' lengths (14), both N / n_val float32 words
    var validated_lengths = len(addrs) == FIT_ADDRS_VALIDATED + 2 and len(ip) == 16
    var validated = (len(addrs) == FIT_ADDRS_VALIDATED and len(ip) == 16) or validated_lengths
    # lane seq-blocks-3: a ninth address after the training state holds N float32 sequence lengths (0: none)
    var with_lengths = len(addrs) == FIT_ADDRS_STATE + 1 and len(ip) == FIT_INTS_STATE
    # nn-losses-2: a tenth address holds the ctc loss's N float32 target lengths (the ninth may then be 0)
    var with_targets = len(addrs) == FIT_ADDRS_STATE + 2 and len(ip) == FIT_INTS_STATE
    if with_targets:
        with_lengths = True
    var stateful = (len(addrs) == FIT_ADDRS_STATE and len(ip) == FIT_INTS_STATE) or validated or with_lengths
    var plain = len(addrs) == FIT_ADDRS and len(ip) == FIT_INTS
    if not (stateful or plain) or len(fp) < FIT_FLOATS + 1:
        raise Error("model_fit: requires 4 addresses and 14 integer parameters (or 8 and 15 with the "
                    + "training state, 9 with sequence lengths, 10 with the ctc target lengths, 13 with validation data, "
                    + "15 with validation data and lengths) and 9 floats plus one per layer")
    var setup = model_fit_setup(prog, ip, fp)
    var spec = setup.spec.copy()
    var cfg = setup.cfg.copy()
    cfg.masked = masked  # lane p090n-loss2
    cfg.graph = graph  # lane nf-leftovers-2: the graph words' address (0: none)
    var N = ip[0]
    # MOJOLEARN_AG_PROFILE (lane ag-pass2-kernels): this fit's launch
    # profile, counted by the executor, printed after it
    var profile = ag_profile_on()
    if profile:
        ag_profile_reset()
    var n_iter: Int
    if stateful:
        var validation = Optional[FitValidation]()
        if validated:
            var classes = CastIn.f32_c(0, 1, 1)
            if cfg.target != 0:
                classes = sources[4]
                if n_classes > 0:
                    classes.rows = n_classes
            var val_lengths = Optional[FP]()
            if validated_lengths:
                val_lengths = Optional[FP](model_fptr(addrs[14], "validation lengths"))
            validation = Optional[FitValidation](FitValidation(
                sources[2], sources[3],
                classes, model_fptr(addrs[11], "validation curve"), ip[15] != 0,
                IP64(unsafe_from_address=addrs[12]), val_lengths,
            ))
        var sa = addrs[6]
        if sa == 0:
            raise Error("model_fit: null training-state buffer")
        var state = IP64(unsafe_from_address=sa)
        var resume = ip[14] != 0
        var prev = model_fptr(addrs[3], "loss_curve")
        if resume and Int(state[unsafe_offset=FS_EPOCH]) > 0:
            prev = model_fptr(addrs[7], "earlier loss_curve")
        var y = CastIn.f32_c(0, 1, 1) if codes_dev != 0 else sources[1]
        var lengths = Optional[FP]()
        if with_lengths and addrs[8] != 0:
            lengths = Optional[FP](model_fptr(addrs[8], "lengths"))
        elif validated_lengths:
            lengths = Optional[FP](model_fptr(addrs[13], "lengths"))
        var target_lengths = Optional[FP]()  # nn-losses-2
        if with_targets:
            target_lengths = Optional[FP](model_fptr(addrs[9], "target_lengths"))
        _ = model_fit_state(ex, spec, cfg, sources[0], y, N,
                            model_fptr(addrs[2], "params"), model_fptr(addrs[3], "loss_curve"),
                            model_fptr(addrs[4], "m"), model_fptr(addrs[5], "v"), state, prev, resume, validation,
                            codes_dev, lengths, target_lengths, loop_words, state3, plan)
        n_iter = Int(state[unsafe_offset=FS_EPOCH])
    else:
        if plan != 0:
            raise Error("model_fit: devices and checkpoints need the training-state addresses")
        if codes_dev != 0:
            raise Error("model_fit_labels: requires the training-state addresses")
        n_iter = model_fit(ex, spec, cfg, sources[0], sources[1], N,
                           model_fptr(addrs[2], "params"), model_fptr(addrs[3], "loss_curve"), loop_words)
    if profile:
        print("AG_PROFILE fit=model_fit")
        print(ag_profile_report())
    return n_iter


def model_step_native[E: Exec](
    mut ex: E, addrs: List[Int], sources: List[CastIn], prog: List[Int], ip: List[Int], fp: List[Float64],
    state3: Int, part: Int, step_loss: Int, step_grads: Int, session: Int = 0, token: Int = 0, plan: Int = 0,
) raises -> Int:
    """Sequential's training step (lane p090n-step): a fit request whose options end in FIT_STEP_MARK
    (autograd/model_descriptor.mojo). The stateful fit's 8 addresses (9 with the sequence lengths, 10 with the
    ctc target lengths; addresses 3 and 7, the curves, are not read) and 15 integer words (batch N, one epoch, no
    shuffle), the fit's floats; `part`, `step_loss` and `step_grads` as model_step_state's; `session` (lane
    p090n-resident) as model_step_state's: 0, or the address of the session's four buffer addresses the dispatch
    resolved (autograd/model_descriptor.mojo NativeModelRequest.session_address); `token` (lane care-2-neural) the
    session's token, under which a step with a session keeps its parsed setup (_step_setup_take). Returns the
    optimizer steps completed (the state's FS_STEP). `plan` (lane driver-gaps): 0, or the FitPlan of
    `train_step(devices=)` / `train_steps(devices=)`, passed to model_step_state."""
    var with_lengths = len(addrs) == FIT_ADDRS_STATE + 1
    var with_targets = len(addrs) == FIT_ADDRS_STATE + 2
    if (len(addrs) != FIT_ADDRS_STATE and not with_lengths and not with_targets) or len(ip) != FIT_INTS_STATE:
        raise Error("model step: requires 8 addresses (9 with sequence lengths, 10 with the ctc target lengths) "
                    + "and 15 integer parameters")
    if len(fp) < FIT_FLOATS + 1 or len(sources) != 2:
        raise Error("model step: requires 9 floats plus one per layer and the X and y descriptors")
    var sa = addrs[6]
    if sa == 0:
        raise Error("model step: null training-state buffer")
    var lengths = Optional[FP]()
    if (with_lengths or with_targets) and addrs[8] != 0:
        lengths = Optional[FP](model_fptr(addrs[8], "lengths"))
    var target_lengths = Optional[FP]()
    if with_targets:
        target_lengths = Optional[FP](model_fptr(addrs[9], "target_lengths"))
    var state = IP64(unsafe_from_address=sa)
    if session == 0 or token <= 0:
        # no device session (the host column, a full session store): the setup made for this call, as before
        var setup = model_fit_setup(prog, ip, fp)
        _ = model_step_state(ex, setup.spec, setup.cfg, sources[0], sources[1], ip[0],
                             model_fptr(addrs[2], "params"), model_fptr(addrs[4], "m"), model_fptr(addrs[5], "v"),
                             state, ip[14] != 0, lengths, target_lengths, state3, part, step_loss, step_grads, session,
                             plan)
        return Int(state[unsafe_offset=FS_STEP])
    # lane care-2-neural: the session's kept setup (made by its first step), the call's own words written into it
    var at = _step_setup_take(token, prog, ip, fp)
    var kept = True
    if at == 0:
        var entry = _StepSetup(token, prog, ip, fp, model_fit_setup(prog, ip, fp))  # a refusal here keeps nothing
        var made = unsafe_alloc[_StepSetup](1)
        made.unsafe_write(entry^)
        at = Int(made)
        kept = _step_setup_keep(at)
    var e = _StepSetupPtr(unsafe_from_address=at)
    # the call's own FitConfig words, as model_fit_setup's constructor takes them (batch, seed, init)
    e[].setup.cfg.batch = ip[7]
    e[].setup.cfg.init = ip[13] != 0
    try:
        e[].setup.cfg.seed = model_seed(ip, 10)
        _ = model_step_state(ex, e[].setup.spec, e[].setup.cfg, sources[0], sources[1], ip[0],
                             model_fptr(addrs[2], "params"), model_fptr(addrs[4], "m"), model_fptr(addrs[5], "v"),
                             state, ip[14] != 0, lengths, target_lengths, state3, part, step_loss, step_grads, session,
                             plan)
    except err:
        # audit-e-neural: the error's name is not `e` (the entry pointer above is `e` in this scope)
        _step_setup_release(at, kept)
        raise err
    _step_setup_release(at, kept)
    return Int(state[unsafe_offset=FS_STEP])


def model_predict_native[E: Exec](
    mut ex: E, addrs: List[Int], source: CastIn, prog: List[Int], table: List[Float64], ip: List[Int],
    labels: Bool = False, resident: Bool = False, resident_count: Int = 0, resident_half: Bool = False,
    graph: Int = 0, x_at: Int = 0,
) raises -> Int:
    # lane seq-blocks-3: one more trailing address holds N float32 sequence lengths (0: none)
    # lane fp16-infer-2: `resident`: addrs[1] is the model's resident weight block of `resident_count` floats (the
    # dispatch put it there, sequence/model_resident_device.mojo, model_resident_host.mojo); lane fp16-storage-1: the
    # block is float16 (`resident_half`) or float32, and only a predict of that precision may read it, and only when
    # its count is this model's (_resident_admit, once a call)
    var base = 4 if labels else 3
    if labels:
        if (len(addrs) != 4 and len(addrs) != 5) or len(ip) != 5:
            raise Error("model_predict_labels: requires 4 addresses (5 with sequence lengths) and "
                        + "[N, chunk, transform, k, item size]")
        if ip[2] != 4 and ip[2] != 5:
            # lane fp16-infer-1: the fp16 autocast labels (OUT_AUTOCAST_F16 + 4 / + 5), tested on this refusal's
            # path only; model_predict selects its half instantiation from the flag
            if ip[2] != OUT_AUTOCAST_F16 + 4 and ip[2] != OUT_AUTOCAST_F16 + 5:
                raise Error("model_predict_labels: transform must be 4 (argmax) or 5 (threshold)")
    elif (len(addrs) != 3 and len(addrs) != 4) or len(ip) != 3:
        # nn-3d-infer: a sliding-window inference (autograd/sliding_window.mojo), its options ending in SWI_MARK,
        # tested on this refusal's path only, so a predict of before makes the tests it made. Addresses: 0, params,
        # out, the caller's window weight map (0 none).
        if len(addrs) == 4 and len(ip) > 1 and ip[len(ip) - 1] == SWI_MARK:
            var sw_options = List[Int]()
            for k in range(len(ip) - 1):  # small-loop(SWI_OPT_WORDS = 18 option words): metadata, no data
                sw_options.append(ip[k])
            var sw_spec = parse_model(prog, model_float_words(table))
            if resident:
                _resident_admit(sw_spec, resident_count, len(sw_options) > SWI_OPT_PRECISION
                                and sw_options[SWI_OPT_PRECISION] == SWI_PRECISION_F16, resident_half)
            var sw_weights = FP(unsafe_from_address=addrs[3]) if addrs[3] != 0 else model_fptr(addrs[2], "out")
            return model_sliding_window_native(ex, sw_spec, source, model_fptr(addrs[1], "params"),
                                               model_fptr(addrs[2], "out"), sw_weights, sw_options, resident)
        # lane p090n-step: Sequential.forward (the training-mode forward of one batch), after the sliding window's
        # test on this refusal's path only
        if (not labels and not resident and len(ip) == MODEL_TRAIN_FORWARD_WORDS
                and ip[MODEL_TRAIN_FORWARD_WORDS - 1] == MODEL_TRAIN_FORWARD_MARK):
            var tf_spec = parse_model(prog, model_float_words(table), True)  # lane w716a: a forward trains nothing
            var tf_lengths = Optional[FP]()
            if len(addrs) == 4 and addrs[3] != 0:
                tf_lengths = Optional[FP](model_fptr(addrs[3], "lengths"))
            return model_forward_train(ex, tf_spec, source, ip[0], model_fptr(addrs[1], "params"),
                                       model_fptr(addrs[2], "out"), model_seed(ip, 1), ip[3], tf_lengths)
        if (not labels and not resident and len(addrs) == 4 and len(ip) == MODEL_BACKWARD_WORDS
                and ip[MODEL_BACKWARD_WORDS - 1] == MODEL_BACKWARD_MARK):  # lane w1106i
            return model_backward_input(ex, parse_model(prog, model_float_words(table), True), source, ip[0],
                                        model_fptr(addrs[1], "params"), model_fptr(addrs[3], "grad_out"),
                                        model_fptr(addrs[2], "out"), ip[1], ip[2] != 0, model_seed(ip, 3), ip[5])
        raise Error("model_predict: requires 3 addresses (4 with sequence lengths) and 3 integer parameters")
    var lengths = Optional[FP]()
    var positions = 0  # lane p090n-bytelm
    if len(addrs) == base + 1 and addrs[base] != 0:
        # lane p090n-bytelm: a next-token predict's fourth address holds its rows' lengths, which choose the position
        # of each row's next token (the forward reads no lengths: causal attention never sees later positions);
        # tested only when a fourth address is given
        if not labels and (ip[2] == OUT_NEXT_TOKEN or ip[2] == OUT_AUTOCAST_F16 + OUT_NEXT_TOKEN):
            positions = addrs[base]
        else:
            lengths = Optional[FP](model_fptr(addrs[base], "lengths"))
    var spec = parse_model(prog, model_float_words(table), True)  # lane w716a: forward in eval() mode comes here too
    var n = ip[0]
    if resident:
        _resident_admit(spec, resident_count, ip[2] >= OUT_AUTOCAST_F16, resident_half)
    if labels:
        if addrs[2] == 0 or addrs[3] == 0:
            raise Error("model_gather_labels: null buffer address")
        # (a negative label address: a hand-off slot of float labels, as `to` below)
        _ = model_predict(ex, spec, source, n, model_fptr(addrs[1], "params"),
                          FP(unsafe_from_address=addrs[3] if addrs[3] > 0 else addrs[1]), ip[1], ip[2], addrs[2],
                          ip[3], ip[4], lengths, resident, graph=graph, x_at=x_at, to=min(addrs[3], 0))
        return n
    # lane w1041: a negative output word names a slot of the hand-off store: the host pointer is then never written, and
    # the parameters' own stands in its place
    var to = min(addrs[2], 0)
    # lane small-fixes-1: model_predict returns the words it wrote (n * 2, n, n * outputs, or n * pixels for
    # OUT_SEG_ARGMAX); the compare chain that recomputed them here is gone
    return model_predict(ex, spec, source, n, model_fptr(addrs[1], "params"),
                         model_fptr(addrs[1] if to < 0 else addrs[2], "out"), ip[1],
                         ip[2], 0, 0, 0, lengths, resident, positions, graph, x_at, to)


def _resident_admit(spec: ModelSpec, count: Int, half: Bool, block_half: Bool) raises:
    """lane fp16-infer-2: a resident weight block is read only by a predict of its own precision (lane
    fp16-storage-1: the float16 block by a float16 predict, the float32 block by a float32 one), and only when it
    holds this model's parameter count."""
    if half != block_half:
        raise Error("model_predict: a resident weight block is read by a predict of its own precision only")
    if count != spec.n_params:
        raise Error("model_predict: the resident weight block does not hold this model's parameters")


def model_class_count(k: Int, outputs: Int, target: Int) raises -> Int:
    if k == -2:
        raise Error("mojolearn: y contains a NaN label; NaN is not a class")
    if target == 1 and k != outputs:
        raise Error("the labels have " + String(k) + " classes but the model has " + String(outputs) + " outputs")
    if target == 2 and (k != 2 or outputs != 1):
        raise Error("bce_with_logits needs two classes and a model with one output")
    return k
