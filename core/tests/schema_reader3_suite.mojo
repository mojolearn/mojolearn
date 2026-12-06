# SPDX-License-Identifier: Apache-2.0
"""THE READER-3 NATIVE CASES (lane R1 READER-3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row R1: "core/tests/
core_member_smoke.mojo gains one case per new reading"), run by core/tests/core_member_smoke.mojo `main`
(`run_checks`). One case per new reading of ABI 9: an ESTIMATOR value (3.3: role, need, an unresolved handle, a
nested value given to a number), an ESTIMATOR_LIST (named, 'drop'), param_grid (given by name; required but never a
missing argument), scorer and cv (several names, the fold-count range, 'prefit', the kind words), program,
`available_when` (2.2), the function schema reader (4.2-4.5: Python's TypeError words for a function, the int /
float request, the arrays' shapes and the samples' count, the output shapes), the unlabeled -1 (C43), a RESULT's
arrays (2.6); lane P3-R1-AUDIT added the one-parameter check ahead of its stage (P35, SelectKBest's score_func) and
the capability names of `needs`. Each case builds its own small schema by hand (the spec's fields), so it reads the READER and nothing
the generator emits; expectations come from the cited Python source or are properties.

The cases that need a member state (the aux lending at a fit, a list / text attribute, the second output, an X-less
call, a grid entry checked by a nested estimator's generated schema) are decided by the member lanes' C smokes
(smoke_p3xcl, smoke_p3mix, smoke_p3xnb, smoke_p3mlpseq, smoke_p3fcst, smoke_p3gp, smoke_p3search) at the W1 gate.

No Python; serial (a handful of values per case).
"""
from core.member_schema import (
    schema_check_at, schema_words_staged_on, schema_cond_holds, schema_check_param, schema_need_mask, SchemaAt,
)
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaEstimator, SchemaCond, SchemaNested,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE, SCHEMA_VALUE_ESTIMATOR,
    SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_VALUE_FLOAT,
    SCHEMA_NUMBER, SCHEMA_ESTIMATOR, SCHEMA_ESTIMATOR_LIST, SCHEMA_PARAM_GRID, SCHEMA_SCORER, SCHEMA_CV,
    SCHEMA_PROGRAM, SCHEMA_PACK_WORD, SCHEMA_PACK_INT, SCHEMA_PACK_FLOAT,
    SCHEMA_STAGE_CONSTRUCT, SCHEMA_STAGE_FIT_XY, SCHEMA_COND_TRUTHY, SCHEMA_ENUM,
    SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_REGRESSOR, SCHEMA_ESTIMATOR_SPLITTER,
)
from core.member_abi import (
    MemberMatrix, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_I64, MEMBER_F32, MEMBER_HOME_DEVICE,
)
from core.member_labels import member_labels_encode_unlabeled
from core.member_result import member_result_array
from core.function_schema import (
    FunctionSchema, FunctionArray, FunctionOutput, function_check, function_pack, function_arrays_admit,
    function_output_shape, FUNCTION_STAGE_CALL, FUNCTION_DTYPE_F32, FUNCTION_DTYPE_F64, FUNCTION_OUTPUT_SCALAR,
    FUNCTION_OUTPUT_ARRAY,
)


def _require(ok: Bool, message: String) raises:
    if not ok:
        raise Error("schema_reader3_suite: " + message)


def _raised(e: SchemaEstimator, keys: List[String], values: List[SchemaValue]) -> String:
    """The construct stage's refusal ("" none)."""
    try:
        schema_check_at(e, keys, values, SCHEMA_STAGE_CONSTRUCT, True, SchemaAt())
    except error:
        return String(error)
    return String("")


def _one(name: String) -> List[String]:
    var keys: List[String] = [name]
    return keys^


def _value(var v: SchemaValue) -> List[SchemaValue]:
    var values = List[SchemaValue]()
    values.append(v^)
    return values^


def _estimator(handle: Int, role: Int, mask: Int, var name: String) -> SchemaValue:
    """An ESTIMATOR value as the C library's resolver hands it to the reader: its handle and what it names."""
    var handles: List[Int64] = [Int64(handle)]
    var v = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    v.nested.append(SchemaNested(Int64(handle), 3, 0, 5, role, mask, False, name^))
    return v^


def estimator_value_case() raises:
    """3.3 ESTIMATOR (C46): CalibratedClassifierCV-like `estimator` takes a classifier with predict_proba (roles,
    needs); a regressor is refused with the role text, a classifier without predict_proba with the need text, an
    unresolved handle in the reader's words, None is accepted, and an ESTIMATOR given to a number param is refused."""
    var e = SchemaEstimator(String("Meta"), 39, 5, 2)
    var p = SchemaParam(String("estimator"), SCHEMA_ESTIMATOR)
    p.stage = SCHEMA_STAGE_CONSTRUCT
    p.est_roles.append(SCHEMA_ESTIMATOR_CLASSIFIER)
    p.est_role_text = String("ValueError: {estimator} needs a classifier, got {nested} (a {role})")
    p.est_needs.append(String("predict_proba"))
    p.est_need_texts.append(String("TypeError: {nested} has no predict_proba"))
    e.params.append(p^)
    var n = SchemaParam(String("n"), SCHEMA_NUMBER)
    n.stage = SCHEMA_STAGE_CONSTRUCT
    n.pack = SCHEMA_PACK_WORD
    n.index = 0
    e.params.append(n^)
    var good = _estimator(4294967297, SCHEMA_ESTIMATOR_CLASSIFIER, MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA,
                          String("LogisticRegression"))
    _require(_raised(e, _one("estimator"), _value(good^)) == "", "a classifier with predict_proba is accepted")
    var regressor = _estimator(4294967298, SCHEMA_ESTIMATOR_REGRESSOR, MEMBER_CAN_PREDICT, String("Ridge"))
    var got = _raised(e, _one("estimator"), _value(regressor^))
    _require(got == "ValueError: Meta needs a classifier, got Ridge (a regressor)", "the role text: " + got)
    var no_proba = _estimator(4294967299, SCHEMA_ESTIMATOR_CLASSIFIER, MEMBER_CAN_PREDICT, String("LinearSVC"))
    got = _raised(e, _one("estimator"), _value(no_proba^))
    _require(got == "TypeError: LinearSVC has no predict_proba", "the need text: " + got)
    var handles: List[Int64] = [Int64(77)]
    var unresolved = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
    got = _raised(e, _one("estimator"), _value(unresolved^))
    _require(got.startswith("ValueError: mojolearn core C API: Meta: estimator names state 77, which is not a live"),
             "an unresolved handle: " + got)
    _require(_raised(e, _one("estimator"), _value(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))) == "",
             "None is accepted (the META's default estimator)")
    var misplaced = _estimator(4294967297, SCHEMA_ESTIMATOR_CLASSIFIER, MEMBER_CAN_PREDICT, String("LogisticRegression"))
    got = _raised(e, _one("n"), _value(misplaced^))
    _require(got.startswith("TypeError: Meta: n=") and got.endswith("is an estimator, which n does not take"),
             "an estimator given to a number: " + got)


def estimator_list_case() raises:
    """3.3 ESTIMATOR_LIST (C47): a named list (Voting's estimators) takes (name, estimator) pairs; 'drop' only when
    `allow` lists it; names and handles must pair up."""
    var e = SchemaEstimator(String("Voting"), 39, 0, 1)
    var p = SchemaParam(String("estimators"), SCHEMA_ESTIMATOR_LIST)
    p.stage = SCHEMA_STAGE_CONSTRUCT
    p.est_named = True
    e.params.append(p^)
    var handles: List[Int64] = [Int64(4294967297), Int64(-1)]
    var names: List[String] = ["lr", "off"]
    var listed = SchemaValue(SCHEMA_VALUE_ESTIMATOR_LIST, handles^, names^)
    listed.nested.append(SchemaNested(Int64(4294967297), 3, 0, 5, SCHEMA_ESTIMATOR_CLASSIFIER, MEMBER_CAN_PREDICT,
                                      False, String("LogisticRegression")))
    listed.nested.append(SchemaNested())
    var got = _raised(e, _one("estimators"), _value(listed.copy()))
    _require(got == "ValueError: Voting: estimators takes no 'drop' entry", "'drop' not allowed: " + got)
    e.params[0].est_allow_drop = True
    _require(_raised(e, _one("estimators"), _value(listed.copy())) == "", "'drop' allowed")
    var short: List[String] = ["lr"]
    listed.keys = short^
    got = _raised(e, _one("estimators"), _value(listed^))
    _require(got.startswith("TypeError: Voting: estimators takes a list of (name, estimator) pairs: 2 estimators, 1"),
             "names and handles pair up: " + got)


def grid_scorer_cv_program_case() raises:
    """3.3 param_grid / scorer / cv / program (C48-C51): param_grid given by name is refused in the spec's words
    and, though required, is no missing argument; one scorer refuses several names; a cv int below its minimum is
    refused with the low text, 'prefit' (a listed spelling) is accepted, another str with the parameter's
    enum_text; a program takes a non-empty path."""
    var e = SchemaEstimator(String("Search"), 39, 10, 1)
    var grid = SchemaParam(String("param_grid"), SCHEMA_PARAM_GRID)
    grid.stage = SCHEMA_STAGE_CONSTRUCT
    grid.required = True
    e.params.append(grid^)
    var scoring = SchemaParam(String("scoring"), SCHEMA_SCORER)
    scoring.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(scoring^)
    var cv = SchemaParam(String("cv"), SCHEMA_CV)
    cv.stage = SCHEMA_STAGE_CONSTRUCT
    cv.has_low = True
    cv.low = 2.0
    cv.low_text = String("ValueError: cv must be at least 2, got {repr}")
    var prefit: List[String] = ["prefit"]
    cv.spellings = prefit^
    var codes: List[Float64] = [-1.0]
    cv.codes = codes^
    cv.enum_text = String("TypeError: Search: cv={repr} is not a splitter")
    e.params.append(cv^)
    var program = SchemaParam(String("model"), SCHEMA_PROGRAM)
    program.stage = SCHEMA_STAGE_CONSTRUCT
    e.params.append(program^)
    _require(_raised(e, List[String](), List[SchemaValue]()) == "", "param_grid is never a missing argument")
    var got = _raised(e, _one("param_grid"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("C"))))
    _require(got == "TypeError: mojolearn core C API: pass param_grid through mojolearn_estimator_grid",
             "param_grid by name: " + got)
    got = _raised(e, _one("scoring"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("r2") + chr(31) + "accuracy")))
    _require(got.startswith("ValueError: Search: scoring takes one scorer"), "several scorers: " + got)
    _require(_raised(e, _one("scoring"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("r2")))) == "", "one name")
    got = _raised(e, _one("cv"), _value(SchemaValue(SCHEMA_VALUE_INT, 1.0, String(""))))
    _require(got == "ValueError: cv must be at least 2, got 1", "cv below its minimum: " + got)
    _require(_raised(e, _one("cv"), _value(SchemaValue(SCHEMA_VALUE_INT, 5.0, String("")))) == "", "cv=5")
    _require(_raised(e, _one("cv"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("prefit")))) == "", "'prefit'")
    got = _raised(e, _one("cv"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("folds"))))
    _require(got == "TypeError: Search: cv='folds' is not a splitter", "cv's own words: " + got)
    var splitter = _estimator(4294967300, SCHEMA_ESTIMATOR_SPLITTER, 0, String("KFold"))
    _require(_raised(e, _one("cv"), _value(splitter^)) == "", "a splitter handle")
    _require(_raised(e, _one("model"), _value(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("m.program")))) == "",
             "a program path")
    got = _raised(e, _one("model"), _value(SchemaValue(SCHEMA_VALUE_INT, 3.0, String(""))))
    _require(got.startswith("TypeError: Search: model takes a captured program"), "a program as a number: " + got)


def available_when_case() raises:
    """2.2 `available_when` (C45 of the pass-3 spec): LocalOutlierFactor's predict exists only with novelty=True
    (scikit-learn: `available_if(self._check_novelty_predict)`); the cond is read from the named values once."""
    var e = SchemaEstimator(String("LocalOutlierFactor"), 12, 1, 1)
    var novelty = SchemaParam(String("novelty"), SCHEMA_NUMBER)
    novelty.stage = SCHEMA_STAGE_CONSTRUCT
    novelty.default_value = SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String(""))
    e.params.append(novelty^)
    e.conds.append(SchemaCond(SCHEMA_COND_TRUTHY, 0))
    _require(not schema_cond_holds(e, 0, List[String](), List[SchemaValue]()), "novelty=False: predict unavailable")
    _require(schema_cond_holds(e, 0, _one("novelty"), _value(SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))),
             "novelty=True: predict available")
    _require(schema_cond_holds(e, -1, List[String](), List[SchemaValue]()), "no cond: always available")


def function_case() raises:
    """4.2-4.5: a function's keywords are refused in Python's words for a FUNCTION ("TypeError: r2_score() got an
    unexpected keyword argument 'foo'"), its int / float slots packed, its arrays admitted (an unknown one, a dtype
    it does not take, y_true and y_pred of different lengths in scikit-learn's check_consistent_length words), its
    outputs sized from the bound names."""
    var f = FunctionSchema(String("metrics.r2_score"), String("metrics"), String("r2_score"))
    var p = SchemaParam(String("multioutput"), SCHEMA_NUMBER)
    p.stage = SCHEMA_STAGE_CONSTRUCT
    p.pack = SCHEMA_PACK_INT
    p.index = 1
    p.default_value = SchemaValue(SCHEMA_VALUE_INT, 0.0, String(""))
    f.params.params.append(p^)
    var q = SchemaParam(String("eps"), SCHEMA_NUMBER)
    q.stage = SCHEMA_STAGE_CONSTRUCT
    q.pack = SCHEMA_PACK_FLOAT
    q.index = 0
    q.default_value = SchemaValue(SCHEMA_VALUE_FLOAT, 0.5, String(""))
    f.params.params.append(q^)
    f.ints = 2
    f.floats = 1
    f.arrays.append(FunctionArray(String("y_true"), FUNCTION_DTYPE_F32 | FUNCTION_DTYPE_F64, String("[n]"), False))
    f.arrays.append(FunctionArray(String("y_pred"), FUNCTION_DTYPE_F32 | FUNCTION_DTYPE_F64, String("[n] or [n,k]"),
                                  False))
    f.outputs.append(FunctionOutput(String("score"), FUNCTION_OUTPUT_SCALAR, 1, String("")))
    f.outputs.append(FunctionOutput(String("residual"), FUNCTION_OUTPUT_ARRAY, 0, String("[n]")))
    var raised = String("")
    try:
        function_check(f, _one("foo"), _value(SchemaValue(SCHEMA_VALUE_INT, 1.0, String(""))), FUNCTION_STAGE_CALL,
                       SchemaAt())
    except error:
        raised = String(error)
    _require(raised == "TypeError: r2_score() got an unexpected keyword argument 'foo'", "a function's words: " + raised)
    var packed = function_pack(f, _one("multioutput"), _value(SchemaValue(SCHEMA_VALUE_INT, 3.0, String(""))))
    _require(len(packed.ints) == 2 and packed.ints[1] == Int64(3) and packed.ints[0] == Int64(0), "the int slots")
    _require(len(packed.floats) == 1 and packed.floats[0] == 0.5, "the float slot (its default)")
    var names: List[String] = ["y_true", "y_pred"]
    var rows: List[Int] = [5, 5]
    var cols: List[Int] = [1, 1]
    var dtypes: List[Int] = [0, 1]
    var bound = function_arrays_admit(f, names, rows, cols, dtypes)
    _require(bound.get("n") == 5, "n bound to 5")
    var shape = function_output_shape(f, 1, bound)
    _require(shape[0] == 5 and shape[1] == 1, "the residual is [n]")
    _require(function_output_shape(f, 0, bound)[0] == 1, "the score is a scalar")
    rows[1] = 4
    raised = String("")
    try:
        _ = function_arrays_admit(f, names, rows, cols, dtypes)
    except error:
        raised = String(error)
    _require(raised == "ValueError: Found input variables with inconsistent numbers of samples: [5, 4]",
             "the samples' count: " + raised)
    rows[1] = 5
    dtypes[1] = MEMBER_I64
    raised = String("")
    try:
        _ = function_arrays_admit(f, names, rows, cols, dtypes)
    except error:
        raised = String(error)
    _require(raised.startswith("TypeError: mojolearn core: r2_score: y_pred of dtype 3"), "a dtype: " + raised)
    var missing: List[String] = ["y_true"]
    var one_row: List[Int] = [5]
    var one_col: List[Int] = [1]
    var one_dtype: List[Int] = [0]
    raised = String("")
    try:
        _ = function_arrays_admit(f, missing, one_row, one_col, one_dtype)
    except error:
        raised = String(error)
    _require(raised == "TypeError: r2_score() missing 1 required positional argument: 'y_pred'", "missing: " + raised)


def unlabeled_case() raises:
    """C43 (scikit-learn LabelPropagation: `classes = np.unique(y); classes = classes[classes != -1]`): y = [-1, 0, 2,
    -1, 2] has the classes [0, 2] and the codes [-1, 0, 1, -1, 1]."""
    var y: List[Int64] = [-1, 0, 2, -1, 2]
    var codes = List[Int32]()
    var labels = member_labels_encode_unlabeled(MemberMatrix(Int(y.unsafe_ptr()), 5, 1, MEMBER_I64),
                                                String("LabelSpreading"), codes)
    _require(labels.count() == 2, "two classes without -1, got " + String(labels.count()))
    var classes = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=labels.address())
    _require(classes[0] == Int64(0) and classes[1] == Int64(2), "the classes [0, 2]")
    _require(codes[0] == -1 and codes[1] == 0 and codes[2] == 1 and codes[3] == -1 and codes[4] == 1,
             "the codes [-1, 0, 1, -1, 1]")
    _ = len(y)


def result_case() raises:
    """2.6 RESULT: an exported block (a strided host view) copied once into the result store's `ResultArray`
    (core/member_result.mojo; lane P3-R1-AUDIT: one result type, the store's), dense row-major, in the store's shape
    words: a matrix rows x cols, a vector n x 0 (core/result_store.mojo module note "SHAPES"); a device-home view is
    refused in words."""
    var block: List[Float32] = [1.0, 2.0, 9.0, 3.0, 4.0, 9.0]  # 2 x 2 of a block of stride 3
    var view = MemberMatrix(Int(block.unsafe_ptr()), 2, 2, MEMBER_F32)
    view.stride = 3
    var matrix = member_result_array(String("distances"), view, -1)
    _require(matrix.name == "distances" and matrix.rank == 2 and matrix.rows == 2 and matrix.cols == 2
             and matrix.dtype == MEMBER_F32 and len(matrix.data) == 16, "a 2 x 2 float32 matrix")
    var dense = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(matrix.data.unsafe_ptr()))
    _require(dense[0] == 1.0 and dense[1] == 2.0 and dense[2] == 3.0 and dense[3] == 4.0, "dense row-major copy")
    _ = len(matrix.data)
    var vector = member_result_array(String("indices"), view, 1)
    _require(vector.rank == 1 and vector.rows == 4 and vector.cols == 0, "a vector is n x 0")
    view.home = MEMBER_HOME_DEVICE
    var raised = String("")
    try:
        _ = member_result_array(String("device"), view, -1)
    except error:
        raised = String(error)
    _require(raised.startswith("RuntimeError: mojolearn core: the result array device was exported as device"),
             "a device view: " + raised)
    _ = len(block)


def y_by_param_first_case() raises:
    """P35 (lane P3-R1-AUDIT): `schema_check_param` checks ONE parameter ahead of its stage, as SelectKBest's door
    refuses score_func before it reads y (bindings/select_public_door.mojo:365-388; the words of
    bindings/member_select_route_unpack.mojo:151, core/schema/select.json:68): a spelling it does not list is refused
    in those words, a listed one passes, and another parameter's bad value is not this check's (its own stage
    refuses it later)."""
    var text = String("TypeError: mojolearn: SelectKBest score_func must be f_classif, chi2, f_regression, "
        + "r_regression, mutual_info_classif or mutual_info_regression; a user callable is not supported")
    var e = SchemaEstimator(String("SelectKBest"), 0, 0, 7)
    var p = SchemaParam(String("score_func"), SCHEMA_ENUM)
    var spellings: List[String] = ["f_classif", "chi2", "f_regression", "r_regression", "mutual_info_classif",
                                   "mutual_info_regression"]
    p.spellings = spellings^
    var codes: List[Float64] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    p.codes = codes^
    p.enum_text = text.copy()
    p.default_value = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("f_classif"))
    p.stage = SCHEMA_STAGE_FIT_XY
    e.params.append(p^)
    var k = SchemaParam(String("k"), SCHEMA_NUMBER)
    k.has_low = True
    k.low = 0.0
    k.low_text = String("ValueError: k must be >= 0, got {repr}")
    k.default_value = SchemaValue(SCHEMA_VALUE_INT, 10.0, String(""))
    k.stage = SCHEMA_STAGE_FIT_XY
    e.params.append(k^)
    var keys: List[String] = ["score_func", "k"]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("anova")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, -1.0, String("")))
    var raised = String("")
    try:
        schema_check_param(e, keys, values, 0, True, SchemaAt())
    except error:
        raised = String(error)
    _require(raised == text, "score_func refused in the door's words: " + raised)
    values[0] = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("f_regression"))
    raised = String("")
    try:
        schema_check_param(e, keys, values, 0, True, SchemaAt())
    except error:
        raised = String(error)
    _require(raised == "", "a listed score_func passes; k's bad value is its own stage's: " + raised)


def need_mask_case() raises:
    """3.3 `needs` (C46): the capability names a meta-estimator calls on its nested estimator map to MEMBER_CAN_*
    bits; a name the core does not know is 0 (refused by the reader in words)."""
    _require(schema_need_mask(String("predict_proba")) == MEMBER_CAN_PREDICT_PROBA, "predict_proba")
    _require(schema_need_mask(String("predict")) == MEMBER_CAN_PREDICT, "predict")
    _require(schema_need_mask(String("predict_log_proba")) == 0, "an unknown capability is 0")


def run_checks() raises:
    y_by_param_first_case()
    need_mask_case()
    estimator_value_case()
    estimator_list_case()
    grid_scorer_cv_program_case()
    available_when_case()
    function_case()
    unlabeled_case()
    result_case()
