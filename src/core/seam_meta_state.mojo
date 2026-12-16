# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATE OPERATIONS' CALLS INTO THE PARALLEL AND CONFORMAL MEMBERS (lane split-seams-a, round 3, 2026-12-08; the form
of core/seam_meta.mojo, kept apart from it because core/conformal_member.mojo imports core/member_host_params.mojo,
which imports core/seam_meta.mojo): what core/member_state_ops.mojo calls of them: a Parallel holder's attach after
NEW, its device twins' release at a state's free, and the late-bound Parallel and Conformal member entries. In the
single library they are these direct calls, inlined (@always_inline: the same code as before, no call added). A split
build stages capi/split/front/core/seam_meta_state.mojo over this file: the same names through the meta unit's entry
(core/split_unit.mojo SPLIT_OP_SEAM; ids in core/seam_ids_a.mojo).

Once per Parallel construction, per free (the twins' scan, as before) or per late-bound family's first construction;
none is on a fit's, a predict's or a step's path.
"""
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.member_families import MEMBER_FAMILY_PARALLEL, MEMBER_FAMILY_CONFORMAL
from core.member_late_entry import member_late_publish
from parallel.parallel_member import parallel_member_attach, parallel_member_v1
from parallel.parallel_drive import par_twin_release_handle
from conformal.conformal_member import conformal_member_v1
from core.meta_iterimp_words import II_RENEW_LATE_KEY  # lane w42-compile-fix
from model_selection.meta_admit_search import meta_iterimp_renew_v1  # lane w42-compile-fix


@always_inline
def seam_parallel_member_attach(state: Int, mut record: MemberSchemaRecord, keys: List[String],
                                values: List[SchemaValue]) raises:
    """core/parallel_member.mojo `parallel_member_attach` (once per Parallel holder's construction by name)."""
    parallel_member_attach(state, record, keys, values)


@always_inline
def seam_par_twin_release_handle(handle: Int):
    """core/parallel_drive.mojo `par_twin_release_handle` (once per free of any state: one lock and a scan of at most
    PAR_TWIN_CACHE_LIMIT entries)."""
    par_twin_release_handle(handle)


@always_inline
def seam_meta_publish_late(family: Int) raises:
    """The late-bound Parallel and Conformal member entries (core/member_late_entry.mojo), as
    core/member_state_ops.mojo `member_state_publish_late` publishes them before a construction. A split build
    publishes them at the meta unit's HELLO instead (capi/split/unit_meta.mojo), before any route of the unit."""
    if family == MEMBER_FAMILY_PARALLEL:
        member_late_publish(MEMBER_FAMILY_PARALLEL, parallel_member_v1)
    elif family == MEMBER_FAMILY_CONFORMAL:
        member_late_publish(MEMBER_FAMILY_CONFORMAL, conformal_member_v1)


@always_inline
def seam_meta_iterimp_publish() raises:
    """(lane w42-compile-fix) THE PER-STEP RENEW's entry (model_selection/meta_admit_search.mojo
    `meta_iterimp_renew_v1`) published under core/meta_iterimp_words.mojo II_RENEW_LATE_KEY, which the prep stack's
    IterativeImputer reads (x_prep/iterimp_run.mojo `_renew_entry`). Its address is taken HERE, by
    core/member_state_ops.mojo, which no member body reaches, never inside the admission the entry calls (the address
    taken there closed a call cycle the compiler refused). A split build publishes it at the meta unit's HELLO
    (capi/split/unit_meta.mojo). One lock and a scan of the few late entries; a repeat is a no-op."""
    member_late_publish(II_RENEW_LATE_KEY, meta_iterimp_renew_v1)
