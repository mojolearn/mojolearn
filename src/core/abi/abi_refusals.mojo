# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Refusals that several members and the host door say in the same words."""


def member_score_lengths_refusal(rows: Int, got: Int) -> Error:
    """The one refusal of a score whose y length is not X's rows (w51-native, job 0105 parity_a members row 21: the
    generic score door and the forest classifier's own score each wrote it): scikit-learn's words, then the old
    package's score words (216b2387dc bindings/classical_labels_door.mojo:1767), both texts callers match on."""
    return Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(rows) + ", "
                 + String(got) + "] (y_true and y_pred lengths differ)")


#: The words of a sizing refusal of an output its CALL sizes (core/member_host_door.mojo `member_host_outputs_sized`;
#: core/member_present_entry.mojo `member_present_output_into` presents such an output as a RESULT of unknown width on
#: these words). Kept here so a member can say it too (`member_outputs_in_result`)
comptime MEMBER_NOT_SIZED_BEFORE_CALL = "is not sized before the call"


def member_outputs_in_result(family: String) raises:
    """MEMBER_OP_OUTPUTS of a member whose every method keeps its arrays in the call's RESULT (causal, survx): nothing
    is sized before the call, said in MEMBER_NOT_SIZED_BEFORE_CALL's words, so mojolearn_member_output_form /
    _call_form present the call's RESULT form (lane w17-core: the member answered member_unsupported's "has no
    operation 8", which the presented form passed on as a refusal: c.log 'restore SLearner: ... no operation 8',
    'restore RandomSurvivalForest: a survx member has no operation 8'). Once per sizing call."""
    raise Error("NotImplementedError: mojolearn core C API: the output of a " + family + " member "
        + MEMBER_NOT_SIZED_BEFORE_CALL + " (its methods keep their arrays in the call's RESULT): read a RESULT")
