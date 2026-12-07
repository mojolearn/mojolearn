# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RECURRENT ESTIMATORS' `lr_schedule` THROUGH THE C LIBRARY (lane NN2a, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md
2.4 row "lr_schedule sequence.json", docs/plans/C_LIBRARY_NN_SURFACE.md 4.3: the six schedules are SPEC values).

The six recurrent estimators of core/schema/sequence.json (LSTM / GRU / RNN, regressor and classifier) take
`lr_schedule` as an ESTIMATOR value of role "spec": a state of the schedule family (NN_SCHEDULE, family 67 of
C_LIBRARY_NN_SURFACE.md section 8: StepLR, ExponentialLR, OneCycleLR, ConstantLR, WarmupLinearLR, WarmupCosineLR,
core/schema/nn_schedule.json, lane NN2b) or None. The param packs {"count_tail": 20}: NEW word 20 is the
specification's word count and its words are appended after the thirty NEW words. `sequence_schema_finish` (the
estimators' C18 finish) moves them into the NEW words the member already reads (sequence/sequence_member.mojo NEW
words [20] .. [29], lane mf-ens6), exactly what the Python door writes (bindings/member_sequence_boundary_door.mojo
`sequence_fit_rates_public`):

  [20] 1 (a built-in schedule); [21] its class index (0 ConstantLR, 1 WarmupLinearLR, 2 WarmupCosineLR, 3 StepLR,
  4 ExponentialLR, 5 OneCycleLR: the door's `schedule_kind`, the order of the optimizer context's `schedules`);
  [22] LrSpec.kind; [23 .. 25] LrSpec.a, b, c; [26 .. 29] LrSpec.f0 .. f3 (sequence/lr_table.mojo `LrSpec`: the
  door's `schedule_spec_admitted`).

THE SPECIFICATION'S WORDS (the contract with lane NN2b's schedule finish, training/schedule_member.mojo /
core/schema/nn_schedule.json; ten words, the canonical words a schedule state keeps):

  0 SCHEDULE_SPEC_TAG (67.0, the family number: a specification of another family, a GP kernel say, is refused in the
    door's words instead of read as a schedule); 1 the class index above; 2 LrSpec.kind; 3 a; 4 b; 5 c; 6 f0; 7 f1;
  8 f2; 9 f3, each as the door's `schedule_spec_admitted` reads a freshly constructed schedule object.

With lr_schedule None nothing is packed (word 20 stays 0) and `learning_rate` is read into word 7 (its `read_when`:
Python reads learning_rate only without a schedule, `sequence_fit_rates_public`). With a schedule, learning_rate is
not read, as in Python: word 7 stays at the member's 0 and the schedule's series replaces every step's rate.

Python-free; once per construction (the estimator's words are packed once a fit: the staged C path). No loop but the
nine schedule words. Serial by nature.
"""

#: sequence/sequence_member.mojo `_WORDS` (the recurrent member's thirty NEW words)
comptime SEQUENCE_SCHEMA_WORDS = 30
#: NEW word 20: 1 with a built-in schedule (the member's own word); during packing, the specification's word count
comptime SEQUENCE_SCHEMA_SCHEDULE = 20
#: the specification's first word: NN_SCHEDULE's family number (C_LIBRARY_NN_SURFACE.md section 8)
comptime SCHEDULE_SPEC_TAG = 67.0
#: tag, class index, LrSpec.kind, a, b, c, f0, f1, f2, f3
comptime SCHEDULE_SPEC_WORDS = 10
#: the highest class index (OneCycleLR); the member's NEW refuses another (sequence/sequence_member.mojo `_new`)
comptime SCHEDULE_CLASS_LAST = 5

#: the door's refusal of a value that is no built-in schedule (bindings/optimizer_admission_door.mojo:76 `opt_schedule`)
def sequence_schedule_refusal() -> String:
    return ("TypeError: optimizer lr_schedule requires a built-in native schedule (ConstantLR, WarmupLinearLR, "
        + "WarmupCosineLR, StepLR, ExponentialLR or OneCycleLR); Python learning-rate callbacks cannot execute in the "
        + "native runtime")


def sequence_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """The recurrent estimators' finish (module note): the packed `lr_schedule` specification moved into NEW words
    20 .. 29, or word 20 left 0 without one. `kind` (0 regressor, 1 classifier) is not read: the six estimators pack
    the schedule alike. Once per construction."""
    if len(words) < SEQUENCE_SCHEMA_WORDS:
        raise Error("RuntimeError: mojolearn core: the recurrent schema packs " + String(SEQUENCE_SCHEMA_WORDS)
            + " words, got " + String(len(words)))
    var given = Int(words[SEQUENCE_SCHEMA_SCHEDULE])
    if given == 0:
        if len(words) > SEQUENCE_SCHEMA_WORDS:
            words.resize(SEQUENCE_SCHEMA_WORDS, 0.0)
        return
    var first = SEQUENCE_SCHEMA_WORDS
    if (given != SCHEDULE_SPEC_WORDS or len(words) != SEQUENCE_SCHEMA_WORDS + given
            or words[first] != SCHEDULE_SPEC_TAG):
        raise Error(sequence_schedule_refusal())
    var class_index = words[first + 1]
    if class_index < 0.0 or class_index > Float64(SCHEDULE_CLASS_LAST) or class_index != Float64(Int(class_index)):
        raise Error(sequence_schedule_refusal())
    words[SEQUENCE_SCHEMA_SCHEDULE] = 1.0
    for k in range(SCHEDULE_SPEC_WORDS - 1):  # small-loop(the nine schedule words, once per construction)
        words[SEQUENCE_SCHEMA_SCHEDULE + 1 + k] = words[first + 1 + k]
    words.resize(SEQUENCE_SCHEMA_WORDS, 0.0)
