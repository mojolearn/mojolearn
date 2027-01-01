# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
(unchanged) and the record's presented-form word (resolved at construction: lane audit-move-a); the C entry calls
`member_present_output_into`, which allocates nothing beyond the sizing call's own answer.
"""
from core.abi.abi_core import MemberPlan, MEMBER_OP_FIT, MEMBER_OP_INVERSE_TRANSFORM
from core.member_dtypes import MEMBER_I32, MEMBER_COLS_ZERO_WIDTH
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_HELD  # fix-csmoke audit: a fit that holds its own output
from core.member_host_door import member_host_outputs_sized, member_host_fit_outputs_sized
from core.member_host_door import member_host_csr_asked, member_host_csr_possible  # a transform answered as a CSR matrix
from core.member_host_door import member_host_query_sized  # lane w14-core item 6: a staged query its member sizes
from core.abi.abi_refusals import MEMBER_NOT_SIZED_BEFORE_CALL  # audit fix-py-conf: an output its call sizes
from core.member_host_door import member_host_list_sizes  # lane adapters-thin (row 1, THE LIST FORM)
from core.member_present import (
    member_present_rank_words, member_present_text_coded, member_present_label_dtype, MEMBER_Y_MATRIX,
    member_present_step_rank,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SCHEMA_ROLE_CLASS_CODES, SCHEMA_DTYPE_TEXT, SCHEMA_SHAPE_FORM_UNSET
from core.member_schema_types import SCHEMA_SHAPE_FORM_STAGES
from core.member_schema_types import PRESENT_WORD_FIELD_SHIFT  # lane fix-round2b: a field-form method's RESULT form
from core.member_schema_cache import schema_estimator_ref
from core.member_host_params import member_host_param_value

#: The call form of `member_present_output` (capi MOJOLEARN_CALL_FORM_*)
comptime PRESENT_CALL_DST = 0     # a dst of rows x cols (mojolearn_member_call / _member_fit), shaped by rank and extents
comptime PRESENT_CALL_RESULT = 1  # no dst: a RESULT (mojolearn_member_call_named, n_dst 0) holds the output (TEXT)
#: lane fix-csmoke: the words every member's refusal of a width its fit decides carries (x_prep/prep_member.mojo,
#: x_prep/select_member.mojo, decomposition/xdecomp_member.mojo; core/member_host_door.mojo `_fit_outputs_before_state`
#: asks again on the same words)
comptime _WIDTH_AFTER_FIT = "known after its fit"


def member_present_width_after_fit(form: List[Int]) -> Bool:
    """Whether a fit ask's presented form is THE WIDTH AFTER THE FIT (lane fix-csmoke; `member_present_output_into`):
    a RESULT of rank 0, cols 0 and dtype -1, which no TEXT output (dtype TEXT) or zero-width output (rank 2) is."""
    return form[7] == PRESENT_CALL_RESULT and form[3] == 0 and form[1] == 0 and form[2] < 0
#: lane adapters-thin (row 1): a list answer (a fit of several outputs of a "split_by_attribute" method): a RESULT call
#: whose fields are "<output>.<j>" listed in "@nesting" (core/member_host_door.mojo `member_host_list_cut`)
comptime PRESENT_CALL_LIST = 2
#: audit of lane fix-round2b: an output whose form follows the call's KEYWORDS (the spherical transforms' pairs=True:
#: float32 pairs, not complex64), which a sizing call (it takes no keywords) cannot see: the words are the dst of the
#: call WITHOUT keywords (mojolearn_member_output_form_x lays it out in X's terms: X's leading axes, then one field's
#: extents), written straight into the caller's buffer as before; a call WITH keywords passes no dst and reads its
#: RESULT, sized by the core with the keywords (the lane presented every such call as a RESULT, one copy of the whole
#: output per call in every adapter where the plain call wrote into the caller's buffer)
comptime PRESENT_CALL_KEYWORDS = 3
#: lane behind-c-a (E4, mojolearn_function_call_form's per-output words; capi MOJOLEARN_CALL_FORM_NONE / _SCALAR): an
#: output the call writes nowhere for these values (absent, or the sizes another output is cut by), and a number the
#: call writes into its value slot
comptime PRESENT_CALL_NONE = 4
comptime PRESENT_CALL_SCALAR = 5


def member_present_output(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, query: Int,
                          fit_ask: Bool, steps: Int, rows: Int, features: Int, targets: Int,
                          y_dtype: Int) raises -> List[Int]:
    """[rows, cols, dtype, rank, extent0, extent1, extent2, call form] of the output of (`operation`, `query`: -1 none)
    for a coming call of `rows` x `features` X (`steps` > 0: X of rank 3, t steps) and `targets` y columns; `fit_ask`:
    the output of a FIT whose fit_output is `operation` (fit_predict / fit_transform), sized from the settings and
    this input, its labels' dtype and y's rank from `y_dtype` (the coming y's dtype word with MEMBER_Y_MATRIX, -1 no
    y); else from the state's last fit (its record: `y_dtype`, `y_matrix`, its labels). Module note. Once per sizing
    call."""
    var answer = List[Int](length=8, fill=0)
    member_present_output_into(plan, record, state, operation, query, fit_ask, steps, rows, features, targets, y_dtype,
                               Int(answer.unsafe_ptr()))
    return answer^


def member_present_after_fit_into(rows: Int, dst: Int):
    """THE WIDTH AFTER THE FIT (`member_present_width_after_fit`) written at `dst`: a RESULT of `rows` rows, rank 0,
    cols 0, dtype -1."""
    var w = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
    w[unsafe_offset=0] = Int64(rows)
    w[unsafe_offset=1] = 0
    w[unsafe_offset=2] = -1
    w[unsafe_offset=3] = 0
    w[unsafe_offset=4] = 0
    w[unsafe_offset=5] = 0
    w[unsafe_offset=6] = 0
    w[unsafe_offset=7] = Int64(PRESENT_CALL_RESULT)


def _stages_of(record: MemberSchemaRecord, word: Int, cols: Int) -> Int:
    """The stage count s of a SCHEMA_SHAPE_FORM_STAGES output of `cols` = s * o columns (lane runtime-decisions; was
    python_capi `_rank3(rows, self.get_params()[middle])`): the word's fixed count, else the current value of its
    construction param (get_params' value: the one Python reshaped by). 0, the plain rank rule, when s does not divide
    `cols` or the param cannot be read (a state not made by name). Only a staged method's sizing call pays the one
    parameter read."""
    var s = _stage_count(record, word)
    if s <= 0 or cols % s != 0:
        return 0
    return s


def _stage_count(record: MemberSchemaRecord, word: Int) -> Int:
    """The stage count of a staged method's presented-form `word`: its fixed count, else the current value of its
    construction param; 0 when neither is readable. One parameter read, a staged method's sizing call only."""
    var count = (word >> 16) & 0xFFFF
    var param = ((word >> 32) & 0xFFFF) - 1
    var s = count
    if s <= 0 and param >= 0:
        try:
            ref e = schema_estimator_ref(record.index)[]
            if param < len(e.params):
                s = Int(member_host_param_value(record, e.params[param].name).number)
        except:
            s = 0
    return s


def _staged_sized(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, query: Int, word: Int,
                  rows: Int, features: Int, targets: Int, steps: Int) raises -> List[Int]:
    """THE SIZING OF A STAGED QUERY (lane nf-rest, 2026-12-12): a SCHEMA_SHAPE_FORM_STAGES method ("[n,t*o]",
    staged_predict: its schema size rule is unknown, since t is a construction value the inputs do not give) is
    [rows, s * o, dtype], s its stage count (`_stage_count`) and o and dtype the plain `operation`'s own sizing (the
    member's OUTPUTS of predict). Was refused by `member_host_outputs_sized` ("not sized before the call") and
    presented as a rank-0 RESULT, so no adapter got the (rows, s, o) answer Python gives (runtime_decisions_check
    test_staged_answer_is_rank3, cpc1-0083). A stage count that cannot be read, or a plain sizing with no columns,
    keeps the query's own sizing (and its refusal). Once per staged sizing call; nothing on a call."""
    # lane w14-core item 6 (p3trees_auxiliary_case in every adapter but C): a member that sizes the staged query itself
    # (a forest: rows x (trees * outputs), a classifier's outputs its classes) is taken at its word first; predict's
    # columns x s is the rule for a member that does not (GradientBoosting). One OUTPUTS ask more per staged sizing
    var own = member_host_query_sized(plan, state, operation, query, rows, features, targets, steps)
    if len(own) >= 3:  # (lane w520-s4a) a fourth word: the member's fitted stage count
        return own^
    var s = _stage_count(record, word)
    if s > 0:
        var base = member_host_outputs_sized(plan, record, state, operation, -1, rows, features, targets, steps)
        if base[1] > 0 and base[1] != MEMBER_COLS_ZERO_WIDTH:
            base[1] = base[1] * s
            return base^
    return member_host_outputs_sized(plan, record, state, operation, query, rows, features, targets, steps)


def member_present_output_into(plan: MemberPlan, record: MemberSchemaRecord, state: Int, operation: Int, query: Int,
                               fit_ask: Bool, steps: Int, rows: Int, features: Int, targets: Int, y_dtype: Int,
                               dst: Int) raises:
    """`member_present_output`'s eight words written as int64 at `dst` (the C entry's own form buffer: no answer list).
    CARE (lane audit-move-a, audit-move-c item 5: the Python runtime asks this on EVERY predict): the method's role and
    shape form come from the record's `present_word`, resolved once at construction (core/member_host_door.mojo
    `_made_record`), never a schema lookup or a method scan; the rank is computed into locals. What remains per call is
    the sizing call itself (the old path's mojolearn_member_outputs) and a scan of a handful of ints."""
    var sized: List[Int]
    if fit_ask and member_host_csr_possible(plan, record, operation):
        # a fit output that may be a CSR matrix: a RESULT of the width after the fit, whose "@form" says which it is
        member_present_after_fit_into(rows, dst)
        return
    if fit_ask:
        try:
            sized = member_host_fit_outputs_sized(plan, record, state, operation, rows, features, targets, steps)
        except error:
            # lane fix-csmoke (round 1: OneHotEncoder, SimpleImputer, VarianceThreshold, HighlyVariableGenes,
            # LabelBinarizer, MultiLabelBinarizer, TargetEncoder, IterativeImputer fit_transform refused "... output
            # width is known after its fit" in every adapter): a fit output whose width only its fit decides is
            # presented as a RESULT of unknown width (`member_present_width_after_fit`: rank 0, dtype -1, cols 0), so
            # the caller passes no dst and the C root's fit sizes it after the fit (capi/mojolearn_core_capi.mojo
            # `_fit_output_result`). Any other refusal stands. Only a refused fit-output ask pays the text test
            # fix-csmoke audit: a kind whose fit HOLDS its own output (MEMBER_FIT_OUTPUT_HELD: a forecaster's
            # forecast(y, h), sized by h and the fitted series, which no sizing before the fit gives; TargetEncoder;
            # IterativeImputer) is presented the same way whatever its sizing said: its one fit sizes the output and
            # refuses in its own words (forecast(y, h) was refused "not sized before the call" in every adapter)
            if String(error).find(_WIDTH_AFTER_FIT) < 0 and (record.mask & MEMBER_FIT_OUTPUT_HELD) == 0:
                raise error^
            member_present_after_fit_into(rows, dst)
            return
    else:
        # fix-csmoke audit: a rank-3 X's steps reach the member's sizing (Xdawn's csp_space transform), as they reach
        # its call and the RESULT path's sizing (core/member_host_door.mojo `member_host_call_result`)
        try:
            # a staged query (lane nf-rest): one present-word scan for a query method, none for a plain one
            var staged = record.present_word(operation, query) if query >= 0 else -1
            if staged >= 0 and ((staged >> 8) & 255) == SCHEMA_SHAPE_FORM_STAGES:
                sized = _staged_sized(plan, record, state, operation, query, staged, rows, features, targets, steps)
            else:
                sized = member_host_outputs_sized(plan, record, state, operation, query, rows, features, targets,
                                                  steps)
        except error:
            # audit fix-py-conf (lane fix-py-conf's core finding (a)): an output only its CALL sizes (a query method
            # whose schema size rule the sizing cannot answer before the call: ExtraTrees / GradientBoosting
            # staged_predict, apply, GaussianProcessRegressor.sample_y, CoxTimeVaryingFitter.predict_log_partial_hazard,
            # GradientBoosting.predict_classes, MinCovDet.mahalanobis) is presented as a RESULT of unknown width
            # (rank 0, cols 0, dtype -1), the fit-output ask's form above: the caller passes no dst and the call's
            # RESULT path sizes it (`member_host_call_result`), as the C runner's named call does. Was refused "not
            # sized before the call" by mojolearn_member_output_form, so no adapter could call these methods. Any
            # other refusal stands; only a refused sizing pays the text test
            if String(error).find(MEMBER_NOT_SIZED_BEFORE_CALL) < 0:
                raise error^
            member_present_after_fit_into(rows, dst)
            return
    if sized[1] == MEMBER_COLS_ZERO_WIDTH:
        # parity-api (2026-12-09): a ZERO-WIDTH output (scikit-learn's (n, 0)) is presented as a matrix of rows x 0 in a
        # RESULT (a dst of cols 0 would read as a vector): rows, 0, its dtype, rank 2, extents (rows, 0), the RESULT
        # call form (core/member_host_door.mojo keeps it as `result_zero_width`). One compare for every other output
        var z = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
        z[unsafe_offset=0] = Int64(sized[0])
        z[unsafe_offset=1] = 0
        z[unsafe_offset=2] = Int64(sized[2])
        z[unsafe_offset=3] = 2
        z[unsafe_offset=4] = Int64(sized[0])
        z[unsafe_offset=5] = 0
        z[unsafe_offset=6] = 0
        z[unsafe_offset=7] = Int64(PRESENT_CALL_RESULT)
        return
    var role = -1
    var shape_form = SCHEMA_SHAPE_FORM_UNSET
    var word = record.present_word(MEMBER_OP_FIT, operation) if fit_ask else record.present_word(operation, query)
    if word >= 0:
        role = (word & 255) - 1
        shape_form = (word >> 8) & 255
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
            if operation == MEMBER_OP_INVERSE_TRANSFORM and record.y_matrix and record.name == "LabelBinarizer":
                # lane leftovers-b (parity-large-a doubt; origin/main bindings/prep_labels_native_door.mojo:1270-1271
                # `_take_i32`): an indicator-fitted LabelBinarizer's inverse_transform answers its n x K indicator as
                # int32, whatever y's dtype was: the one decode into the caller's dst writes int32 (`_out_close`)
                dtype = MEMBER_I32
    var rank = 0
    var e0 = 0
    var e1 = 0
    var e2 = 0
    var stages = _stages_of(record, word, sized[1]) if shape_form == SCHEMA_SHAPE_FORM_STAGES else 0
    if shape_form == SCHEMA_SHAPE_FORM_STAGES and len(sized) >= 4 and sized[3] > 0 and sized[1] % sized[3] == 0:
        # (lane w520-s4a) the member's fitted stage count (`member_host_query_sized`'s fourth word) wins over the
        # construction param: an early-stopped boosting answers its n_estimators_ stages, as scikit-learn's
        stages = sized[3]
    # a recurrent predict / predict_proba of one row a step (output='sequence'): (n, T) or (n, T, width), the C-order
    # words unchanged (`member_present_step_rank`; two compares for every other family)
    var step_rank = 0
    if not fit_ask:
        step_rank = member_present_step_rank(plan.family, record.fit_words, operation, query, sized[1], steps)
    if step_rank == 2:
        rank = 2
        e0 = sized[0]
        e1 = sized[1]
    elif step_rank == 3:
        rank = 3
        e0 = sized[0]
        e1 = steps
        e2 = sized[1] // steps
    elif stages > 0:
        # lane runtime-decisions (was python_capi `_rank3`, the schema's "python_rank3"): a rows x (s * o) staged
        # output answered at rank 3 (rows, s, o), the C-order words unchanged
        rank = 3
        e0 = sized[0]
        e1 = stages
        e2 = sized[1] // stages
    elif len(sized) >= 4 and shape_form != SCHEMA_SHAPE_FORM_STAGES and sized[3] > 0 and sized[1] % sized[3] == 0:
        # a member's own rank-3 answer (`member_host_outputs`' fourth word, its last extent): the form the RESULT path
        # keeps (core/member_host_door.mojo `member_host_call_result`)
        rank = 3
        e0 = sized[0]
        e1 = sized[1] // sized[3]
        e2 = sized[3]
    else:
        member_present_rank_words(shape_form, sized[0], sized[1], steps, y_matrix, rank, e0, e1, e2)
    # core-owed-a (2026-12-11): THE CORE'S GUARANTEE to every adapter: the extents it sizes its storage from multiply
    # out to the rows x cols the member writes (rank 1: extent0 = rows x cols, the flat answer of a "[n]" method of
    # several columns included, which the adapters size from word 4 and describe as a rows x cols dst; rank 2 and 3
    # their extents). A mismatch is a defect in the rank rule (core/member_present.mojo), refused in words before any
    # adapter allocates. Once per sizing call: three multiplies and a compare, no allocation. core-owed-b: compared to
    # rows x cols exactly (was rows x max(cols, 1): a member of cols 0 presented as rank 1 / 2 spans 0 elements and was
    # refused as a rank-rule defect)
    var spanned = e0 if rank == 1 else (e0 * e1 if rank == 2 else e0 * e1 * e2)
    if spanned != sized[0] * sized[1]:
        raise Error("ValueError: mojolearn core: the presented form of rank " + String(rank) + " spans "
            + String(spanned) + " elements, the member writes " + String(sized[0]) + " x " + String(sized[1])
            + " (an internal error in the result's shape rule; please report it)")
    var form = PRESENT_CALL_RESULT if dtype == SCHEMA_DTYPE_TEXT else PRESENT_CALL_DST
    if not fit_ask and word >= 0 and ((word >> 48) & 4095) > 0:
        # lane adapters-thin (row 1): THE LIST FORM: a fit of several outputs (the counts attribute the word names is not
        # None) answers one array per output through a RESULT call (core/member_host_door.mojo `member_host_call_result`
        # cuts it); one bit test for every other output
        if len(member_host_list_sizes(plan, record, state, ((word >> 48) & 4095) - 1)) > 0:
            form = PRESENT_CALL_LIST
    if not fit_ask and word >= 0 and ((word >> PRESENT_WORD_FIELD_SHIFT) & 1) != 0 and form == PRESENT_CALL_DST:
        # lane fix-round2b (fix-convc audit OWED): a FIELD-FORM method (the spherical transforms): this keyword-free
        # sizing is the answer of a call without keywords (complex64 coefficients, laid out in X's terms by
        # mojolearn_member_output_form_x); a pairs=True call (float32 pairs) is sized by its keywords, which only the
        # call sees: PRESENT_CALL_KEYWORDS (audit of lane fix-round2b: the lane presented a RESULT for every call, one
        # copy of the output per call where the plain call wrote into the caller's buffer). One bit test
        form = PRESENT_CALL_KEYWORDS
    if not fit_ask and query < 0 and form == PRESENT_CALL_DST and member_host_csr_asked(plan, record, operation, state):
        # the answer is a CSR matrix's fields in a RESULT ("@form" CSR: `member_host_csr_asked` says whose); the form
        # said a dense dst, which such a call refuses
        form = PRESENT_CALL_RESULT
    var out = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst)
    out[unsafe_offset=0] = Int64(sized[0])
    out[unsafe_offset=1] = Int64(sized[1])
    out[unsafe_offset=2] = Int64(dtype)
    out[unsafe_offset=3] = Int64(rank)
    out[unsafe_offset=4] = Int64(e0)
    out[unsafe_offset=5] = Int64(e1)
    out[unsafe_offset=6] = Int64(e2)
    out[unsafe_offset=7] = Int64(form)
