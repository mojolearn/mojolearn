# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITS THAT READ THEIR ROWS ON THE HOST BY THEIR ALGORITHM (lane w1132c): why a Session's tensor is refused as such a
call's X (`host_only_reason`) or as its y (`host_only_targets`), in words, where it was brought home without a word. Asked
once per estimator node of a device session whose X, or y, is a tensor (capi/mojolearn_core_capi.mojo
`_member_reads_inside`, autograd/ops_api.mojo `_member_reads_y`); a call given numbers, on any library, never asks. A leaf:
no device import, no state."""
from core.member_abi import MemberPlan, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_NLME, MEMBER_FAMILY_SURVX
from core.meta_iterimp_words import II_OWNER_FAMILY, II_OWNER_HEAD, II_OWNER_KIND, II_OWNER_POSTERIOR
from core.meta_words import META_ITERIMP

#: the kinds of a boosting state's first word, restated (gbdt/gbdt_member.mojo _KIND_FEATURE_FREQ, _KIND_ORDERED); its second
#: is the length of the loss's name, whose letters follow
comptime _GBDT_FEATURE_FREQ = 3.0
comptime _GBDT_ORDERED = 4.0


def host_only_reason(plan: MemberPlan, operation: Int) -> String:
    """The reason `operation` of a state of `plan` reads its rows on the host, "" for every other: a few compares."""
    if (plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) > II_OWNER_HEAD
            and Int(plan.params[II_OWNER_KIND]) == META_ITERIMP and plan.params[II_OWNER_POSTERIOR] != 0.0
            and plan.params[II_OWNER_FAMILY] >= 0.0
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM)):
        return ("with sample_posterior=True and an estimator of its own, each missing value is drawn from one stream of "
                + "random numbers, and a draw begins where the rejections of the one before it ended, so the draws are made "
                + "one after another on the host")
    if plan.family == MEMBER_FAMILY_GBDT and operation == MEMBER_OP_FIT and len(plan.params) >= 2:
        return _boosting_reason(plan)
    if plan.family == MEMBER_FAMILY_NLME and operation == MEMBER_OP_FIT:
        # (its predict reads ID and TIME in the tensor: nlme/records_device.mojo)
        return ("a fit admits each record of doses and observations against its keywords, puts the records in subject and "
                + "time order, and keeps them as numbers of the fitted model, which its later covariance and gradient "
                + "answers run over again, so ID and TIME are numbers of the host")
    return String("")


def _boosting_reason(plan: MemberPlan) -> String:
    """The boosting fits of `host_only_reason` (lane w1144): two kinds, and one loss of the others."""
    if plan.params[0] == _GBDT_ORDERED:
        return ("its fit chooses every column's borders from the column's sorted values, and checks the caller's permutation "
                + "id by id, on the host before the first tree; its device form is not built")
    if plan.params[0] == _GBDT_FEATURE_FREQ:
        return ("its fit counts the categories of its source columns, and chooses every other column's borders from the "
                + "column's sorted values, on the host before the first level; its device form is not built")
    var pairs = StaticString("PairLogit")
    if plan.params[1] == Float64(pairs.byte_length()) and len(plan.params) >= 2 + pairs.byte_length():
        var letters = pairs.as_bytes()
        for i in range(pairs.byte_length()):  # small-loop(the loss's letters)
            if Int(plan.params[2 + i]) != Int(letters[i]):
                return String("")
        return ("with loss_function='PairLogit' its fit lists the pairs of every group on the host, row after row, for how many "
                + "there are is known only once they are listed; its device form is not built")
    return String("")


def host_only_targets(family: Int, name: String, operation: Int) -> String:
    """The reason a fit of the class `name` reads its y on the host though it reads its X in device memory, "" for every
    other. Asked once a node given a tensor as y, in a device session (autograd/ops_api.mojo `_member_reads_y`)."""
    if family == MEMBER_FAMILY_SURVX and operation == MEMBER_OP_FIT and name == "RandomSurvivalForest":
        return ("the forest's splits compare each subject's place among the distinct event times, which are the attribute "
                + "unique_times_, and one sort on the host makes both")
    return String("")
