# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEMBER INTERFACE'S FROZEN PART: the layouts of a call, a view and a plan, the operations, the capability bits and
flags every family names, and the calls through a plan.

FROZEN: every library compiles this file, so one line here rebuilds all of them. A NEW NAME NEVER GOES HERE. It goes into
the topic file beside this one that its users import already (abi_residency, abi_sparse, abi_chain, abi_finite, abi_given,
abi_layouts, abi_calls, abi_series, abi_nested, abi_fit_output, abi_archive, abi_pins, abi_refusals, abi_partial,
abi_reads), or, when only some of a topic's users need it, into a new file of its own. A topic file imports this one and no
other topic; this one imports no topic.

The numbers are one space each across all the files of this directory: a capability bit, and a bit of `call.flags`.
tools/ops/check_hand_numbers.py reads them all (tools/ops/abi_files.py).
"""
# THE FACADE (tools/ops/abi_split_apply.py). Until the switch this file hands on the names of core/member_abi.mojo; the
# switch replaces the import below by their definitions, cut from that file as it then stands.
from core.member_abi import (
    MEMBER_CALL_LAYOUT,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_DECISION, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM,
    MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT_STD, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_OP_NAMES,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE,
    MEMBER_CAN_TRANSFORM, MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_PARTIAL_FIT, MEMBER_CAN_PREDICT_STD,
    MEMBER_CAN_SCORE_SAMPLES, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_WEIGHTED_SCORE,
    MEMBER_CAN_DEVICE_VIEWS, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_COLUMN_INDEX, MEMBER_CAN_COEF, MEMBER_CAN_IMPORTANCES,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_STEPS, MEMBER_CAN_FORECAST, MEMBER_CAN_TEST_ROWS,
    MEMBER_CAN_SCOPE, MEMBER_CAN_DEVICE_PLAN, MEMBER_CAN_NOTICES, MEMBER_BORROWS_FIT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR,
    MEMBER_IGNORES_Y, MEMBER_STATE_LOCKED,
    MEMBER_DTYPE_UNSAID, MEMBER_SCOPE_NONE, MEMBER_NEEDS_PREDICTOR, MEMBER_NEEDS_TRANSFORMER,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_FEATURE_IMPORTANCES, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_NOTICES, MEMBER_BLOCK_HISTORY, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_BY_INDEX, MEMBER_EXPORT_OWN, MEMBER_IMPORT_DONE, MEMBER_X_UNTESTED, MEMBER_CW_GIVEN, MEMBER_FAMILY_QUERY,
    MEMBER_FIT_OPTIONS,
    MEMBER_HOME_HOST, MEMBER_HOME_DEVICE, MEMBER_HOME_HANDOFF,
    member_keeps_label_dtype,
    MemberMatrix, MemberCall, MemberRef, MemberPlan, MemberCwGiven,
    member_call, member_call_of, member_new, member_kind_capabilities, member_block_view, member_own, member_outputs,
    member_output_dtype, member_outputs_of, member_free, member_require, member_call_from_spans, member_unsupported,
)
