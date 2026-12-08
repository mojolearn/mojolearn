# SPDX-License-Identifier: Apache-2.0
"""THE PRESENTED FORM OF A METHOD'S OUTPUT, ANSWERED BEFORE THE CALL (lane core-labels-out, 2026-12-07;
docs/plans/NOT_IN_CORE_2026-12-07.md rows 5 and 7). Python-free.

`member_present_output` is the sizing call of the two-call protocol (core/member_host_door.mojo
`member_host_outputs_sized` / `member_host_fit_outputs_sized`, unchanged) plus what every adapter decided after it
(python_capi `_apply` 3420-3447 and `_fit` 3271-3284, julia `_out_type` / `_out_vector`, go `output`, rust, C++, R,
MATLAB): the dtype the output is presented in (a class-coded output of a fit on numeric labels in the fit's y dtype;
of a fit on TEXT labels: TEXT, answered in a RESULT field of the labels themselves), its RANK and extents (a vector,
a matrix, or X's rank 3; core/member_present.mojo `member_present_rank`) and its CALL FORM (0: a dst of rows x cols
through mojolearn_member_call; 1: no dst, a RESULT through mojolearn_member_call_named whose field named as the
method's output holds it). The C library answers it as mojolearn_member_output_form (WIRING in the lane's RESULT).

It lives apart from core/member_present.mojo because it calls the door (core/member_host_door.mojo imports
member_present; a door import there would make the two modules import each other).

COST: once per sizing call, where every adapter made the same decisions after its own sizing call: one sizing call
(unchanged), one scan of the estimator's methods for a state made by name, no allocation beyond the answer.
"""
from core.member_abi import MemberPlan, MEMBER_OP_FIT
from core.member_host_door import member_host_outputs_sized, member_host_fit_outputs_sized
from core.member_present import (
    member_present_rank, member_present_text_coded, member_present_label_dtype, MEMBER_Y_MATRIX,
)
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_ROLE_CLASS_CODES, SCHEMA_DTYPE_TEXT, SCHEMA_SHAPE_FORM_UNSET

#: The call form of `member_present_output` (capi MOJOLEARN_CALL_FORM_*)
comptime PRESENT_CALL_DST = 0     # a dst of rows x cols (mojolearn_member_call / _member_fit), shaped by rank and extents
comptime PRESENT_CALL_RESULT = 1  # no dst: a RESULT (mojolearn_member_call_named, n_dst 0) holds the output (TEXT)


def member_present_output(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, query: Int,
                          fit_ask: Bool, steps: Int, rows: Int, features: Int, targets: Int,
                          y_dtype: Int) raises -> List[Int]:
    """[rows, cols, dtype, rank, extent0, extent1, extent2, call form] of the output of (`operation`, `query`: -1 none)
    for a coming call of `rows` x `features` X (`steps` > 0: X of rank 3, t steps) and `targets` y columns; `fit_ask`:
    the output of a FIT whose fit_output is `operation` (fit_predict / fit_transform), sized from the settings and
    this input, its labels' dtype and y's rank from `y_dtype` (the coming y's dtype word with MEMBER_Y_MATRIX, -1 no
    y); else from the state's last fit (its record: `y_dtype`, `y_matrix`, its labels). Module note. Once per sizing
    call."""
    var sized: List[Int]
    if fit_ask:
        sized = member_host_fit_outputs_sized(plan, record, state, operation, rows, features, targets)
    else:
        sized = member_host_outputs_sized(plan, record, state, operation, query, rows, features, targets)
    var role = -1
    var shape_form = SCHEMA_SHAPE_FORM_UNSET
    if record.named():
        ref e = schema_estimator_ref(record.index)[]  # read in place
        for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per sizing call)
            ref m = e.methods[i]
            var found = (m.op == MEMBER_OP_FIT and m.fit_output == operation) if fit_ask else (
                m.op == operation and m.query == query)
            if found:
                role = m.role
                shape_form = m.shape_form
                break
    var dtype = sized[2]
    var y_matrix: Bool
    if fit_ask:
        y_matrix = y_dtype >= 0 and (y_dtype & MEMBER_Y_MATRIX) != 0
        if role == SCHEMA_ROLE_CLASS_CODES and y_dtype >= 0:
            dtype = member_present_label_dtype(y_dtype, dtype)  # the coming fit's labels: TEXT or its y dtype
    else:
        y_matrix = record.y_matrix
        if member_present_text_coded(record, operation, query, role):
            dtype = SCHEMA_DTYPE_TEXT
        elif role == SCHEMA_ROLE_CLASS_CODES and len(record.labels) > 0:
            dtype = member_present_label_dtype(record.y_dtype, dtype)  # numeric labels: the fit's y dtype
    var shape = member_present_rank(shape_form, sized[0], sized[1], steps, y_matrix)
    var form = PRESENT_CALL_RESULT if dtype == SCHEMA_DTYPE_TEXT else PRESENT_CALL_DST
    var answer: List[Int] = [sized[0], sized[1], dtype, shape[0], shape[1], shape[2], shape[3], form]
    return answer^
