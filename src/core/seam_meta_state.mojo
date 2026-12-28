# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE OPERATIONS' CALLS INTO THE PARALLEL DRIVERS AND THE CONFORMAL MEMBER (lane split-seams-a, round 3,
2026-12-08; the form of core/seam_meta.mojo, kept apart from it because core/conformal_member.mojo imports
core/member_host_params.mojo, which imports core/seam_meta.mojo): what core/member_state_ops.mojo calls of them: the
parallel drivers' device twins' release at a state's free, and the late-bound Conformal member entry. In the single
library they are these direct calls, inlined (@always_inline: the same code as before, no call added). A split build
stages capi/split/front/core/seam_meta_state.mojo over this file: the same names through the meta unit's entry
(core/split_unit.mojo SPLIT_OP_SEAM; ids in core/seam_ids_a.mojo).

(Lane w540-p4, NO_DUPLICATES P4: the PARALLEL member family is gone with its four holder classes, and with it the
holder's attach after NEW and its late-bound member entry; their state now lives with the estimators' own `devices`,
parallel/parallel_devices_kept.mojo.)

Once per free (the twins' scan, as before) or per late-bound family's first construction; none is on a fit's, a
predict's or a step's path.
"""
from core.member_families import MEMBER_FAMILY_CONFORMAL, MEMBER_FAMILY_LM_BYTE
from core.member_families import MEMBER_FAMILY_CAUSAL, MEMBER_FAMILY_LINEAR_EXT  # lanes w1061, w849
from core.nested_regressor import NESTED_REGRESSOR_LATE_KEY
from ensemble.nested_regressor_entry import nested_regressor_v1
from core.member_families import MEMBER_FAMILY_GBDT  # lane w1072
from core.nested_start import NESTED_START_LATE_KEY
from ensemble.nested_start_entry import nested_start_v1
from core.member_late_entry import member_late_publish
from core.byte_parallel_words import BYTE_PARALLEL_LATE_KEY  # lane w540-p4
from training.byte_parallel_entry import byte_parallel_v1  # lane w540-p4
from parallel.parallel_drive import par_twin_release_handle
from conformal.conformal_member import conformal_member_v1
from core.meta_iterimp_words import II_RENEW_LATE_KEY  # lane w42-compile-fix
from model_selection.meta_admit_search import meta_iterimp_renew_v1  # lane w42-compile-fix


@always_inline
def seam_par_twin_release_handle(handle: Int):
    """core/parallel_drive.mojo `par_twin_release_handle` (once per free of any state: one lock and a scan of at most
    PAR_TWIN_CACHE_LIMIT entries)."""
    par_twin_release_handle(handle)


@always_inline
def seam_meta_publish_late(family: Int) raises:
    """The late-bound Conformal member entry (core/member_late_entry.mojo), as core/member_state_ops.mojo
    `member_state_publish_late` publishes it before a construction. A split build publishes it at the meta unit's
    HELLO instead (capi/split/unit_meta.mojo), before any route of the unit.
    (Lane w540-p4, NO_DUPLICATES P4) Before an LmByte construction: the training cell's entry of
    LanguageModelTrainer(devices=) (training/byte_parallel_entry.mojo `byte_parallel_v1`, under
    core/byte_parallel_words.mojo BYTE_PARALLEL_LATE_KEY), which training/seam_byte_parallel.mojo calls; a split build
    needs none (that seam's split form asks the meta unit directly)."""
    if family == MEMBER_FAMILY_CONFORMAL:
        member_late_publish(MEMBER_FAMILY_CONFORMAL, conformal_member_v1)
    elif family == MEMBER_FAMILY_LM_BYTE:
        member_late_publish(BYTE_PARALLEL_LATE_KEY, byte_parallel_v1)
    elif family == MEMBER_FAMILY_LINEAR_EXT or family == MEMBER_FAMILY_CAUSAL:
        # (lane w849) RANSACRegressor(estimator=...): the entry that clones, fits and runs its nested regressor; (lane
        # w1061) DRLearner(model_final=..., featurizer=...) too
        member_late_publish(NESTED_REGRESSOR_LATE_KEY, nested_regressor_v1)
        if family == MEMBER_FAMILY_CAUSAL:  # (follow-up w1073b) and the causal learners' propensity and outcome models
            member_late_publish(NESTED_START_LATE_KEY, nested_start_v1)
    elif family == MEMBER_FAMILY_GBDT:
        # (lane w1072) GradientBoosting*(init=<an estimator>): the entry that fits it and answers with it
        member_late_publish(NESTED_START_LATE_KEY, nested_start_v1)


@always_inline
def seam_meta_publish_loads() raises:
    """(lane w1072) The two entries of an estimator fitted inside another member's fit, published before a file or a state
    blob is read: a process that loads a RANSACRegressor(estimator=...) or a GradientBoosting*(init=...) before it made
    one by name found no entry. Two locked scans of the few late entries, once per load. A split build opens the unit
    that publishes them where the load meets such a class (core/seam_meta.mojo `seam_meta_holders_open`)."""
    member_late_publish(NESTED_REGRESSOR_LATE_KEY, nested_regressor_v1)
    member_late_publish(NESTED_START_LATE_KEY, nested_start_v1)


@always_inline
def seam_meta_iterimp_publish() raises:
    """(lane w42-compile-fix) THE PER-STEP RENEW's entry (model_selection/meta_admit_search.mojo
    `meta_iterimp_renew_v1`) published under core/meta_iterimp_words.mojo II_RENEW_LATE_KEY, which the prep stack's
    IterativeImputer reads (x_prep/iterimp_run.mojo `_renew_entry`). Its address is taken HERE, by
    core/member_state_ops.mojo, which no member body reaches, never inside the admission the entry calls (the address
    taken there closed a call cycle the compiler refused). A split build publishes it at the meta unit's HELLO
    (capi/split/unit_meta.mojo). One lock and a scan of the few late entries; a repeat is a no-op."""
    member_late_publish(II_RENEW_LATE_KEY, meta_iterimp_renew_v1)
