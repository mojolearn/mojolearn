# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITS THAT READ THEIR ROWS ON THE HOST BY THEIR ALGORITHM (lane w1132c): why a Session's tensor is refused as such a
call's X, in words, where it was brought home without a word. Asked once per estimator node of a device session whose X is
a tensor (capi/mojolearn_core_capi.mojo `_member_reads_inside`); a call given numbers, on any library, never asks. A leaf:
no device import, no state."""
from core.member_abi import MemberPlan, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_NLME, MEMBER_FAMILY_SURVX
from core.meta_iterimp_words import II_OWNER_FAMILY, II_OWNER_HEAD, II_OWNER_KIND, II_OWNER_POSTERIOR
from core.meta_words import META_ITERIMP


def host_only_reason(plan: MemberPlan, operation: Int) -> String:
    """The reason `operation` of a state of `plan` reads its rows on the host, "" for every other: a few compares."""
    if (plan.family == MEMBER_FAMILY_ENSEMBLE and len(plan.params) > II_OWNER_HEAD
            and Int(plan.params[II_OWNER_KIND]) == META_ITERIMP and plan.params[II_OWNER_POSTERIOR] != 0.0
            and plan.params[II_OWNER_FAMILY] >= 0.0
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_TRANSFORM)):
        return ("with sample_posterior=True and an estimator of its own, each missing value is drawn from one stream of "
                + "random numbers, and a draw begins where the rejections of the one before it ended, so the draws are made "
                + "one after another on the host")
    if plan.family == MEMBER_FAMILY_NLME and operation == MEMBER_OP_FIT:
        # (its predict reads ID and TIME in the tensor: nlme/records_device.mojo)
        return ("a fit admits each record of doses and observations against its keywords, puts the records in subject and "
                + "time order, and keeps them as numbers of the fitted model, which its later covariance and gradient "
                + "answers run over again, so ID and TIME are numbers of the host")
    return String("")


#: SURVX's kind of RandomSurvivalForest (survx/survx_member.mojo SURVX_KIND_RSF, restated: this module is a leaf)
comptime _SURVX_KIND_RSF = 7


def host_only_targets(plan: MemberPlan, operation: Int) -> String:
    """The reason a fit of a state of `plan` reads its y on the host though it reads its X in device memory, "" for every
    other: two compares."""
    if plan.family == MEMBER_FAMILY_SURVX and plan.kind == _SURVX_KIND_RSF and operation == MEMBER_OP_FIT:
        return ("the forest's splits compare each subject's place among the distinct event times, which are the attribute "
                + "unique_times_, and one sort on the host makes both")
    return String("")
