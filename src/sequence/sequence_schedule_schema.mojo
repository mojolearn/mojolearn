# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RECURRENT ESTIMATORS' `lr_schedule` THROUGH THE C LIBRARY (lane NN2a, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md
2.4 row "lr_schedule sequence.json", docs/plans/C_LIBRARY_NN_SURFACE.md 4.3: the six schedules are SPEC values).

The six recurrent estimators of core/schema/sequence.json (LSTM / GRU / RNN, regressor and classifier) take
`lr_schedule` as an ESTIMATOR value of role "spec": a state of the schedule family (NN_SCHEDULE, family 67 of
C_LIBRARY_NN_SURFACE.md section 8: StepLR, ExponentialLR, OneCycleLR, ConstantLR, WarmupLinearLR, WarmupCosineLR,
lane NN2b's core/schema/nn_schedule.json) or None. `sequence_lr_schedule_hook` (C16, the param's hook) reads the
specification through its handle (its family, kind and NEW words: core/member_schema_types.mojo SchemaNested) and
writes the NEW words the member already reads (sequence/sequence_member.mojo NEW words [20] .. [29], lane mf-ens6),
exactly what the Python door writes (bindings/member_sequence_boundary_door.mojo `sequence_fit_rates_public`
:237-253, over bindings/optimizer_admission_door.mojo `opt_schedule` :71 and bindings/optimizer_public_door.mojo
`schedule_spec_admitted` :532):

  [20] 1 (a built-in schedule); [21] its class index (the door's `schedule_kind`: the order of the optimizer
  context's `schedules`, 0 ConstantLR, 1 WarmupLinearLR, 2 WarmupCosineLR, 3 StepLR, 4 ExponentialLR, 5 OneCycleLR);
  [22] LrSpec.kind; [23 .. 25] LrSpec.a, b, c; [26 .. 29] LrSpec.f0 .. f3 (sequence/lr_table.mojo `LrSpec`).

THE SPECIFICATIONS' WORDS (lane NN2b, core/schema/nn_schedule.json, the NEW words each schedule state keeps):
  StepLR (kind 0)        [0] 0, [1] base_lr, [2] step_size, [3] gamma
  ExponentialLR (1)      [0] 1, [1] base_lr, [2] gamma
  OneCycleLR (2)         [0] 2, [1] max_lr, [2] total_steps, [3] pct_start, [4] anneal_strategy (0 'cos', 1 'linear'),
                         [5] div_factor, [6] final_div_factor, [7] three_phase
  ConstantLR (3), WarmupLinearLR (4), WarmupCosineLR (5)
                         [0] kind, [1] peak_lr, [2] warmup_steps, [3] total_steps, [4] 1: total_steps given,
                         [5] min_lr
and the door's LrSpec of each (`schedule_spec_admitted`): a warmup schedule (ConstantLR, WarmupLinearLR,
WarmupCosineLR) LrSpec(its class index, warmup_steps, total_steps or -1, 0, peak_lr, min_lr, 0, 0); StepLR and
ExponentialLR the decay readback's LrSpec(20, step_size or 1, 0, 0, base_lr, gamma, 0, 0)
(training/optimizer_schedule_plan.mojo `optimizer_decay_readback`, with its finite check); OneCycleLR LrSpec(10,
linear, three_phase, total_steps, max_lr, div_factor, final_div_factor, pct_start).

With lr_schedule None nothing is written (word 20 stays 0) and `learning_rate` is read into word 7 (its `read_when`:
Python reads learning_rate only without a schedule). A specification of another family (a GP kernel, a layer) or any
other value is refused in the door's words (`opt_schedule`).

Python-free; once per construction (the staged C path packs the estimator's words once a fit). Serial by nature.
"""
from core.member_schema_types import SchemaValue, SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR
from core.member_schema_text import schema_word_put
from core.member_families import MEMBER_FAMILY_NN_SCHEDULE
from core.abi.abi_core import MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY, member_call, member_call_of
from core.member_state_entry import member_state_find
from core.schedule_words import SCHEDULE_BASE_LRS_AT
from training.optimizer_schedule_plan import optimizer_decay_readback

#: NEW word 20: 1 with a built-in schedule (sequence/sequence_member.mojo); 21 .. 29 the class index and the LrSpec
comptime SEQUENCE_SCHEMA_SCHEDULE = 20


def sequence_schedule_refusal() -> String:
    """The door's refusal of a value that is no built-in schedule (bindings/optimizer_admission_door.mojo:76)."""
    return ("TypeError: optimizer lr_schedule requires a built-in native schedule (ConstantWithWarmupLR, WarmupLinearLR, "
        + "WarmupCosineLR, StepLR, ExponentialLR or OneCycleLR); Python learning-rate callbacks cannot execute in the "
        + "native runtime")


def schedule_base_lr(handle: Int, owner: String) raises -> Float64:
    """The first group's initial_lr (torch's `scheduler.base_lrs[0]`) of the schedule state `handle`: one export call
    of the schedule's own member (lane w662: its rate is its optimizer's). Once per construction of a receiver."""
    var entry = member_state_find(handle)
    if entry[].family != MEMBER_FAMILY_NN_SCHEDULE:
        raise Error("TypeError: " + owner + ": a learning-rate schedule of mojolearn.optim is required")
    var call = member_call_of(entry[].plan, entry[].state)
    call.block = MEMBER_BLOCK_FAMILY + SCHEDULE_BASE_LRS_AT
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    if call.dst.data == 0 or call.dst.cols < 1:
        raise Error("RuntimeError: mojolearn core: " + owner + ": the schedule has no base rate")
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)[unsafe_offset=0]


def sequence_schedule_words(family: Int, kind: Int, w: List[Float64], base: Float64) raises -> List[Float64]:
    """NEW words 21 .. 29 (module note) of a schedule specification (its family, kind and words) and its base rate
    `base` (lane w662, task O: a schedule takes its optimizer first, so the rate StepLR / ExponentialLR decay and the
    warmup schedules' peak are its first group's initial_lr, `schedule_base_lr`; their removed base_lr / peak_lr words
    are no longer read)."""
    if family != MEMBER_FAMILY_NN_SCHEDULE or kind < 0 or kind > 5:
        raise Error(sequence_schedule_refusal())
    var acc = List[Float64](length=9, fill=0.0)
    if kind == 0 or kind == 1:
        # StepLR / ExponentialLR: class index 3 / 4, the decay readback
        if (kind == 0 and len(w) < 4) or (kind == 1 and len(w) < 3):
            raise Error(sequence_schedule_refusal())
        var gamma = w[3] if kind == 0 else w[2]
        var spec = optimizer_decay_readback(base, gamma).spec(Int(w[2]) if kind == 0 else 1)
        acc[0] = 3.0 if kind == 0 else 4.0
        acc[1] = Float64(spec.kind)
        acc[2] = Float64(spec.a)
        acc[3] = Float64(spec.b)
        acc[4] = Float64(spec.c)
        acc[5] = spec.f0
        acc[6] = spec.f1
        acc[7] = spec.f2
        acc[8] = spec.f3
        return acc^
    if kind == 2:
        # OneCycleLR: class index 5, LrSpec(10, linear, three_phase, total_steps, max_lr, div, final_div, pct_start)
        # lane w655 (task O): OneCycleLR's words 8 .. 16 (core/schema/nn_schedule.json): [8] cycle_momentum (torch's
        # default True, refused: the fit steps the rate only), [11] total_steps given, [12] epochs, [14]
        # steps_per_epoch (total_steps None: their product, as torch's; the schedule's NEW checked them)
        if len(w) < 17:
            raise Error(sequence_schedule_refusal())
        if w[8] != 0.0:
            raise Error("ValueError: OneCycleLR with cycle_momentum=True (PyTorch's default) cycles the momentum, "
                + "which lr_schedule does not: this schedule sets the learning rate only; pass cycle_momentum=False")
        var total = Int(w[2]) if w[11] != 0.0 else Int(w[12]) * Int(w[14])
        acc[0] = 5.0
        acc[1] = 10.0
        acc[2] = 1.0 if w[4] != 0.0 else 0.0
        acc[3] = 1.0 if w[7] != 0.0 else 0.0
        acc[4] = Float64(total)
        acc[5] = w[1]
        acc[6] = w[5]
        acc[7] = w[6]
        acc[8] = w[3]
        return acc^
    # ConstantWithWarmupLR / WarmupLinearLR / WarmupCosineLR: class index 0 / 1 / 2, LrSpec(index, warmup, total or -1,
    # 0, the base rate, min_lr, 0, 0); ConstantWithWarmupLR has no total_steps and min_lr (its word 3 is last_epoch)
    if len(w) < 6:
        raise Error(sequence_schedule_refusal())
    var index = kind - 3
    var constant = kind == 3
    acc[0] = Float64(index)
    acc[1] = Float64(index)
    acc[2] = Float64(Int(w[2]))
    acc[3] = Float64(Int(w[3])) if (not constant and w[4] != 0.0) else -1.0
    acc[4] = 0.0
    acc[5] = Float64(Float32(base))  # (the float32-rounded peak, as the schedule's own spec keeps it)
    acc[6] = 0.0 if constant else w[5]
    return acc^


def sequence_lr_schedule_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                              validate: Bool) raises:
    """The recurrent estimators' `lr_schedule` (module note): None writes nothing; a schedule specification writes
    NEW words 20 .. 29. Once per construction."""
    try:
        ref v = finals[at]
        if v.kind == SCHEMA_VALUE_NONE:
            return
        if v.kind != SCHEMA_VALUE_ESTIMATOR or len(v.nested) < 1:
            raise Error(sequence_schedule_refusal())
        ref nested = v.nested[0]
        # lane w662: the schedule's base rate read once from its state (its first group's initial_lr: one export
        # call of the schedule member, `schedule_base_lr` above); OneCycleLR's is its max_lr word
        var base = 0.0
        if nested.family == MEMBER_FAMILY_NN_SCHEDULE and nested.kind != 2:
            base = schedule_base_lr(Int(nested.handle), e.name)
        var tail = sequence_schedule_words(nested.family, nested.kind, nested.words, base)
        schema_word_put(words, SEQUENCE_SCHEMA_SCHEDULE, 1.0)
        for k in range(len(tail)):  # small-loop(the nine schedule words)
            schema_word_put(words, SEQUENCE_SCHEMA_SCHEDULE + 1 + k, tail[k])
    except error:
        if validate:
            raise error^
