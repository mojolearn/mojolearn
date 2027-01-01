# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A nested estimator's own words on the calls its meta-estimator makes: its option words, its lent arrays, its class
weights."""
from core.abi.abi_core import MEMBER_FIT_OPTIONS, MemberCall, MemberMatrix, MemberPlan, member_call_of
from core.member_dtypes import MEMBER_F32

#: `call.flags` of MEMBER_OP_NEW / MEMBER_OP_FIT to a kind that documents it: THE AUX LENDING. The estimator's array
#: parameters are lent in `call.y` or `call.eval_x` as one dense host float32 view (core/member_host_door.mojo
#: `_aux_lend`, a schema's "aux_lent"; mixture/mixture_member.mojo's nested fit of x_cluster kind 5), read by pointer
#: for that call only. 0 (the default): nothing is lent.
comptime MEMBER_SEEDS_LENT = 274877906944


#: `MemberPlan.cw_form` (lane nested-meta P3 b): how a nested estimator's class_weight dict table reaches its fit.
comptime MEMBER_CW_FORM_NONE = 0
comptime MEMBER_CW_FORM_OPTION = 1
comptime MEMBER_CW_FORM_GIVEN = 2
comptime MEMBER_CW_FORM_TAIL = 3


#: `MemberPlan.lent_slot` (lane nested-meta): where a nested fit's lent array words go (core/member_host_door.mojo
#: `_aux_view`'s rule): none; `call.eval_x` (a regressor or classifier, or an estimator whose aux slot is eval_x);
#: `call.y` (an unsupervised member: its y gives way to the aux words, as scikit-learn ignores it).
comptime MEMBER_LENT_NONE = 0
comptime MEMBER_LENT_EVAL_X = 1
comptime MEMBER_LENT_Y = 2


def member_call_options(plan: MemberPlan, mut call: MemberCall):
    """A NESTED estimator's call-stage option words (spec C22; `MemberPlan.call_options`) on a non-fit `call` of it,
    as its standalone call hands them (core/member_host_door.mojo `_apply`: MEMBER_FIT_OPTIONS on a non-fit call,
    the words by address, no copy: the plan outlives the call). Call it AFTER the caller set `call.flags` (a meta
    forwarding its caller's flags overwrites them). One length test for every plan without (lane nested-meta, P3 a2)."""
    if len(plan.call_options) > 0:
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(plan.call_options.unsafe_ptr())
        call.param_count = len(plan.call_options)


def member_call_staged(plan: MemberPlan, state: Int) raises -> MemberCall:
    """`member_call_of` for a NON-FIT call of a nested member (predict, predict_proba, decision_function, transform,
    score): the plan's call-stage option words on it (`member_call_options`). Never for FIT, OUTPUTS, EXPORT or FREE
    (their `params` keep their meaning)."""
    var call = member_call_of(plan, state)
    member_call_options(plan, call)
    return call^


def member_fit_lent(plan: MemberPlan, mut call: MemberCall):
    """A NESTED estimator's lent words at its FIT, as its standalone fit lends them (lane nested-meta, P3 a3 / b):
    its lent array words (`MemberPlan.lent`, MEMBER_SEEDS_LENT, in `call.eval_x` or `call.y` by `lent_slot`:
    core/member_host_door.mojo `_aux_view`) and its class-weight table (`MemberPlan.cw_given`, MEMBER_CW_GIVEN in
    `call.y_given`: `_class_weight_given`). Views by address: the words live in the META's plan store entry (lent)
    and in the plan (cw_given), both alive past the fit (THE LIFETIME RULE). Two compares for every plan without."""
    # a plan whose words no entry holds (address 0 for a nonempty view) lends nothing rather than a null view
    if plan.lent_slot != MEMBER_LENT_NONE and (plan.lent != 0 or plan.lent_rows * plan.lent_cols == 0):
        var view = MemberMatrix(plan.lent, plan.lent_rows, plan.lent_cols, MEMBER_F32)
        call.flags |= MEMBER_SEEDS_LENT
        if plan.lent_slot == MEMBER_LENT_EVAL_X:
            call.eval_x = view
        else:
            call.y = view
    plan.cw_given.lend(call)


@always_inline
def member_fit_own(plan: MemberPlan, mut call: MemberCall):
    """A NESTED estimator's own construction words on a FIT `call` of it (lane nested-meta P3 a, a4): its fit option
    words (MEMBER_FIT_OPTIONS, by address: the plan outlives the fit), its fit flags (C19) and its lent words
    (`member_fit_lent`), as its standalone fit hands them. For a caller with no option words of its own (a chain's
    steps, AdaBoost's rounds, an IterativeImputer's steps); the member set's worker and RFE's rounds keep their own
    order (their callers' option words first). One length test and two compares for every plan without. Inlined: the
    call sits in the rounds of a fit."""
    if len(plan.fit_options) > 0:
        call.flags |= MEMBER_FIT_OPTIONS
        call.params = Int(plan.fit_options.unsafe_ptr())
        call.param_count = len(plan.fit_options)
    call.flags |= plan.fit_flags
    member_fit_lent(plan, call)
