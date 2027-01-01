# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR SCHEMA'S TYPES (lane CAPI, 2026-12-05): the language-neutral description of a public estimator's
hyperparameters, read by core/member_schema.mojo (validate + pack named values into a member's NEW words) and
filled by core/member_schema_table.mojo, which tools/ops/gen_member_schema.py WRITES from core/schema/<family>.json
(the single source of truth; `--check` in tools/ops/merge_checks.sh as `schema`). Nothing here is edited per
estimator: a family lane writes a JSON file and runs the generator.

A VALUE crosses from a caller as (kind, number, integer, text, numbers): SCHEMA_VALUE_INT uses `integer` (exact;
`number` its float64 view), _FLOAT / _BOOL use `number` (a bool is 0 / 1), _TEXT uses `text`, _NUMBERS `numbers`
(a fixed-length tuple of numbers: MinMaxScaler's feature_range; lane AUDIT-GEN), _NONE none of them
(capi/mojolearn_core.h MOJOLEARN_VALUE_* mirror these).

A PARAM's `kind_texts[k]` is the refusal text of a value of kind k ("" = the kind is accepted), the words the
Python door raises for that type, with the placeholders {repr} {str} {type} {estimator} (core/member_schema.mojo
`schema_format`). Its `reads` word says how an accepted value is read and its `pack` where it lands (module note of
core/member_schema.mojo). Serial by nature: a schema is read once per construction, never per call.
"""

comptime SCHEMA_VALUE_INT = 0
comptime SCHEMA_VALUE_FLOAT = 1
comptime SCHEMA_VALUE_BOOL = 2
comptime SCHEMA_VALUE_TEXT = 3
comptime SCHEMA_VALUE_NONE = 4
#: lane wire6 (leftovers3's open item: from_nmtran given an explicit None): the `integer` word of a NONE in the reader's
#: FINALS that the caller did NOT give (the parameter's default, core/member_schema.mojo `_finals`); a None the caller
#: gave has 0 there. A construction hook that must tell "left out" from "given None" reads it (nlme/nmtran_values.mojo)
comptime SCHEMA_NONE_UNSET = 1313821767
comptime SCHEMA_VALUE_NUMBERS = 5          # a tuple of numbers (Python's tuple / list of floats); lane AUDIT-GEN
comptime SCHEMA_VALUE_ARRAY = 6            # a float64 matrix or vector: `numbers` row-major, `cols` its columns (0: a
                                           # vector); docs/plans/SCHEMA_READER_SPEC.md C5 (ABI 8)
comptime SCHEMA_VALUE_DICT = 7             # a dict: text keys in `keys` and n values in `numbers`; numeric keys: `keys`
                                           # empty and `numbers` = n keys then n values (C5, ABI 8)
# lane w80-r-adapter (FOLLOWUPS w64a-keys-runner): a text-keyed DICT whose `integer` is this word holds the caller
# language's NAMES, not texts the caller chose: its TREE DICT node had word 2 = 1 (capi/mojolearn_core.h "A DICT
# NODE'S KEYS"): an R named list, the only map R has, whose keys are always text. Such a
# key that spells a number names the numeric class it spells (class_weight; core/class_weight_plan.mojo
# `class_weight_text_key`); a text key of any other dict is a str and names only a text class, as scikit-learn's
# `class_weight[c]` lookup (Python's {'0': 2} names no int class 0). Carried by the value's copies; the module model
# file saves a DICT's integer word (core/archive_member_module.mojo); an ASCII word ("NamedKey") no other marker uses
comptime SCHEMA_DICT_NAMES = Int64(0x4E616D65644B6579)
# ---- docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3 (lane R1 READER-3, 2026-12-06; ABI 9): a nested estimator named by its
# STATE HANDLE. `integer` the handle ((generation << 32) | (slot + 1), core/member_state_table.mojo), also
# `handles[0]`; `nested[0]` what the handle's state is (SchemaNested, filled by the adapter that resolves the handle:
# the C library through its state table) and `text` its display (Python's repr of the object, for {repr}).
comptime SCHEMA_VALUE_ESTIMATOR = 8
# a list of nested estimators (VotingClassifier's estimators, a Stacking's): `handles` n handles (-1 'drop', -2
# 'passthrough'), `keys` their n names (empty: an unnamed list), `integer` n, `nested` one description per handle
comptime SCHEMA_VALUE_ESTIMATOR_LIST = 9
comptime SCHEMA_VALUE_KINDS = 10
# ---- pass 3 second wiring (lane W2-CORE; W2-CAPI decodes the wire kinds MOJOLEARN_VALUE_DATETIMES 13 / _CALLABLE 14
# into these; they are NOT indexes of a param's kind_texts, which stay SCHEMA_VALUE_KINDS long):
#: an int64 array of NANOSECONDS since 1970 (numpy datetime64[ns]; audit-p3-n-prophet X3): `numbers` the float64 of each
#: element, `exact` the int64 words, `cols` its columns (0 a vector). Read only by a parameter whose times may be
#: datetimes (`SchemaParam.datetime_word` >= 0: ProphetForecaster's changepoints); any other parameter refuses it in
#: its ARRAY kind words (core/member_schema.mojo `_kind_phase`).
comptime SCHEMA_VALUE_DATETIMES = 13
#: a callable (a Python function, an R closure, a Go func; decision (s)): `text` its repr. The core accepts none: the
#: reader refuses it in the parameter's own words for the kind the value would be in Python (a callable is no number,
#: text or array: the param's first non-empty kind text of INT / FLOAT / TEXT, or Python's TypeError words naming it).
comptime SCHEMA_VALUE_CALLABLE = 14
#: lane fix-py: an object of the caller's language that is no value the core reads (capi/mojolearn_core.h
#: MOJOLEARN_VALUE_OBJECT): `text` names its type. Refused by `_kind_phase` at the parameter's stage as a TypeError
#: naming the parameter (so an unknown name and an earlier stage's refusal come first, as the old door's order had)
comptime SCHEMA_VALUE_OBJECT = 18
#: a list of BYTE STRINGS that may hold NUL bytes (lane wire-core, interface version 13: MOJOLEARN_VALUE_BYTES 15; lm1's
#: token bytes): `texts` the items (each String holds the item's raw bytes, not necessarily UTF-8: read them with
#: `as_bytes()`), `exact` their lengths, `integer` the count. Read only by a parameter with `takes_bytes`; any other
#: parameter refuses it in its TEXT kind words.
comptime SCHEMA_VALUE_BYTES = 15
#: lane wiring-rows (parity-main G06 W-G06-1): the `integer` word of an INTEGERS value (a NUMBERS / ARRAY value with
#: `exact`) given with C MOJOLEARN_VALUE_BOOLS (128): its 0 / 1 elements are a BOOLEAN array's (NumPy '|b1', a list of
#: bools), which a reader that tells a mask from indices reads (TotalCountNormalizer's columns); 0 for every other value
comptime SCHEMA_INTEGERS_BOOLS = 1
#: lane leftovers-b (wiring-rows item 10): the `integer` word of an ARRAY value the C library converted to float64
#: from a described float32 / float16 array (capi `_strided_value`): the source's element type, which a refusal that
#: names the caller's dtype reads (TotalCountNormalizer's columns: NumPy's '<f4' / '<f2', origin/main's words)
comptime SCHEMA_ARRAY_FROM_F32 = 2
comptime SCHEMA_ARRAY_FROM_F16 = 3
#: The handle words of an ESTIMATOR_LIST entry that is no estimator (scikit-learn's 'drop' / 'passthrough').
comptime SCHEMA_HANDLE_DROP = -1
comptime SCHEMA_HANDLE_PASSTHROUGH = -2

#: How an accepted value is read (core/member_schema.mojo `_param`).
comptime SCHEMA_IGNORED = 0                # accepted (by its kind texts), packs nothing (copy, verbose, copy_x)
comptime SCHEMA_TRUTHY = 1                 # Python truthiness -> 0 / 1
comptime SCHEMA_NUMBER = 2                 # a number (bool 0 / 1; `truncate`: Python int(); None -> `none_number`), range
comptime SCHEMA_ENUM = 3                   # a text spelling -> its code; refused spellings; a number is a code
comptime SCHEMA_MODE = 4                   # numeric_mode: None / 'identical' (this library), 'fast' refused
comptime SCHEMA_DEVICE = 5                 # device: None / 'cpu' / 'gpu' -> the route's device word
comptime SCHEMA_REFUSE_UNLESS_DEFAULT = 6  # refused when truthy (`refuse_truthy`) or not None
comptime SCHEMA_MAX_LEAVES = 7             # RandomForest max_leaves: None -> -1, -1 or a positive int
comptime SCHEMA_MAX_FEATURES = 8           # RandomForest max_features: None / 'sqrt' / 'log2' / int count / fraction
comptime SCHEMA_NUMBERS = 9                # a tuple of `length` numbers (`length_text`); `finite32_text`: each finite
                                           # in float32 range; `increasing32_text`: strictly increasing after the
                                           # float32 rounding; packed by SCHEMA_PACK_WORDS (`round32`: as float32)
comptime SCHEMA_NUMBER_LIST = 10           # a list of numbers of any length (`length` -1) or `length`; C6
comptime SCHEMA_INT_LIST = 11              # a list of whole numbers (`element_text` refuses a fraction; `truncate`:
                                           # Python int() of each); C6
comptime SCHEMA_ARRAY = 12                 # an ARRAY value (pack MATRIX_WORDS / AUX); C5
comptime SCHEMA_DICT = 13                  # a DICT value (class_weight: the member's class-weight tail); C5
comptime SCHEMA_UNION = 14                 # the first of `forms` that accepts the value reads it (SchemaForm); C15
comptime SCHEMA_HOOK = 15                  # a core function reads and packs it (`hook`: the table's schema_hook code); C16
# ---- the readings of C_LIBRARY_PASS3_SPEC.md 3.3 (C46-C51; lane R1 READER-3). None packs a word: the value stays in
# the state's named values (MemberSchemaRecord.values), where the META admission (core/meta_admit.mojo, lane E0) and
# the function call read it. The reader checks the value's kind and, for a nested estimator, its role and needs.
comptime SCHEMA_ESTIMATOR = 16             # "type": "estimator": an ESTIMATOR (or None: `est_default_*`)
comptime SCHEMA_ESTIMATOR_LIST = 17        # "type": "estimator_list": an ESTIMATOR_LIST (`est_named`, `est_allow_*`)
comptime SCHEMA_PARAM_GRID = 18            # "type": "param_grid": filled by mojolearn_estimator_grid only
comptime SCHEMA_SCORER = 19                # "type": "scorer": a scorer name, names (`scorer_multi`), a make_scorer spec
comptime SCHEMA_CV = 20                    # "type": "cv": an int, None, a splitter handle, or explicit folds
comptime SCHEMA_PROGRAM = 21               # "type": "program": a captured ops program (a saved file's path as TEXT)
# ---- lane wire-core (2026-12-07, interface version 13; docs/plans/WIRE_WAVE1_CONTRACT.md A4): grammar C52-C59
#: "type": "tensor" (C52): a session-relative tensor id (an INT) or ids (`tensor_list`: a TENSORS / INTEGERS value,
#: decoded into NUMBERS whose `exact` holds the ids). Accepted by its kind texts; packs nothing (the value stays in the
#: method's finals, which the admit member reads); the session checks that an id is live.
comptime SCHEMA_TENSOR = 22
#: "type": "named_arrays" (lane NN3; contract B5.1): a constructor's dict of arrays that travels as method
#: `delivered_by`'s named array block (the adapter's second call); the reader reads and packs nothing for it.
comptime SCHEMA_NAMED_ARRAYS = 23
#: C53 `est_fitted`: how a receiving state treats a nested state param.
comptime SCHEMA_FITTED_CLONE = 0
comptime SCHEMA_FITTED_PREFIT = 1
comptime SCHEMA_FITTED_BORROW = 2
comptime SCHEMA_FITTED_KEEP = 3
#: C58 `path`: a TEXT the core opens.
comptime SCHEMA_PATH_NONE = 0
comptime SCHEMA_PATH_READ = 1
comptime SCHEMA_PATH_WRITE = 2
comptime SCHEMA_PATH_DIR = 3
#: C55 output kinds (SchemaMethod.out_kinds; SCHEMA_OUT_DST: today's dst / RESULT output, as `out_blocks` says).
comptime SCHEMA_OUT_DST = 0
comptime SCHEMA_OUT_TENSOR = 1
comptime SCHEMA_OUT_TENSORS = 2
comptime SCHEMA_OUT_STATE = 3
comptime SCHEMA_OUT_DATA = 4
comptime SCHEMA_OUT_SCALAR = 5
comptime SCHEMA_OUT_INT = 6
comptime SCHEMA_OUT_SELF = 7
comptime SCHEMA_OUT_NONE = 8
#: `out_holds` bits: the new state of a "state" output holds the calling state.
comptime SCHEMA_HOLDS_SELF = 1
#: C54 array roles.
comptime SCHEMA_ARRAY_INPUT = 0
comptime SCHEMA_ARRAY_OUTPUT = 1
comptime SCHEMA_ARRAY_INOUT = 2
#: C54 `SchemaArray.dtypes` bit of a sparse descriptor (MOJOLEARN_LAYOUT_SPARSE entry); every other bit is 1 << the
#: MEMBER dtype code.
comptime SCHEMA_ARRAY_SPARSE_BIT = 65536

#: WHEN the Python surface raises a parameter's checks (core/schema/<family>.json "stage"; every adapter follows
#: the same stages: core/member_schema.mojo `schema_check_stage`). An unknown parameter name is always refused at
#: construction.
comptime SCHEMA_STAGE_CONSTRUCT = 0        # the constructor
comptime SCHEMA_STAGE_FIT = 1              # fit, before any data is read
comptime SCHEMA_STAGE_FIT_XY = 2           # fit, after X and y were admitted, before the sample weights
comptime SCHEMA_STAGE_FIT_DATA = 3         # fit, after every data check (labels, weights, finiteness)
comptime SCHEMA_STAGE_FIT_X = 4            # fit, after X's shape admission, before the other fit-stage params (C11)
comptime SCHEMA_STAGE_CALL = 5             # once after a successful fit; refused at the state's next non-fit call (C11)
comptime SCHEMA_STAGE_UNFITTED_CALL = 6    # checked at construction; its refusal is the state's call refusal until its first fit replaces it (audit-p3-n-geo S-A)

#: Where it lands in the NEW words.
comptime SCHEMA_PACK_NONE = 0
comptime SCHEMA_PACK_WORD = 1              # words[index] = value
comptime SCHEMA_PACK_WORD_BITS = 2         # words[index] = the bits of Int64(value) (a seed)
comptime SCHEMA_PACK_SLOT = 3              # forest slot `index`: (int bits, value, 0) at slot_head + 3 * index
comptime SCHEMA_PACK_APPEND_SLOT = 4       # a forest slot appended when the value is not 0 (count word + 1)
comptime SCHEMA_PACK_WORDS = 5             # a tuple: words[index + k] = element k (rounded to float32 with `round32`)
comptime SCHEMA_PACK_SPLIT32 = 6           # Python int() masked to 64 bits: low 32 -> words[index], high -> index + 1 (C17)
comptime SCHEMA_PACK_WORD_AND_BITS = 7     # the float -> words[index], the int64 bits -> words[index2] (C17)
comptime SCHEMA_PACK_COUNT_TAIL = 8        # words[index] = element count; the elements appended after the words (C6)
comptime SCHEMA_PACK_MATRIX_WORDS = 9      # words[index] given, index+1 rows, index+2 cols, then rows*cols float32 (C5)
comptime SCHEMA_PACK_AUX = 10              # the array lent as the member's auxiliary buffer `index` (C5)
comptime SCHEMA_PACK_FIT_OPTION = 11       # option word `index` of every FIT of the state (MEMBER_FIT_OPTIONS; C21)
comptime SCHEMA_PACK_CALL_OPTION = 12      # option word `index` of every non-fit call of the state (C22)
# ---- a FUNCTION's request (C_LIBRARY_PASS3_SPEC.md 4.3 "pack", 9.5: one function description, lane F0's
# core/function_call.mojo): the request's int and float spans are ONE word list, so a function param uses the packs
# above: {"int": k} -> WORD_BITS k, {"float": k} -> WORD ints + k, {"word": k} -> WORD_BITS / WORD (its reading),
# {"address": k} -> AUX k (tools/ops/gen_function_schema.py `estimator_pack`). No pack of its own (lane RECONCILE
# deleted R1's SCHEMA_PACK_INT 13 / SCHEMA_PACK_FLOAT 14 and their SchemaPacked.ints / .floats, which F0 never read).

#: CONDITIONS (SchemaCond.op; C10): `param` P's final value (after its fold) tested; ALL / ANY over `children`.
comptime SCHEMA_COND_IN = 0                # P is a str equal to one of `texts`
comptime SCHEMA_COND_NOT_IN = 1            # P is not a str equal to any of `texts`
comptime SCHEMA_COND_CODES = 2             # P's packed code is one of `numbers`
comptime SCHEMA_COND_NOT_CODES = 3         # P's packed code is none of `numbers`
comptime SCHEMA_COND_TRUTHY = 4            # Python truthiness of P is True
comptime SCHEMA_COND_FALSY = 5             # Python truthiness of P is False
comptime SCHEMA_COND_NONE = 6              # P is None
comptime SCHEMA_COND_NOT_NONE = 7          # P is not None
comptime SCHEMA_COND_DIFFERS = 8           # P != its default (Python ==: 3 == 3.0, True == 1, '3' != 3)
comptime SCHEMA_COND_EQUALS = 9            # P's number == numbers[0]
comptime SCHEMA_COND_NOT_EQUALS = 10       # P's number != numbers[0] (NaN: True)
comptime SCHEMA_COND_POSITIVE = 11         # P is a number > 0
comptime SCHEMA_COND_LT_PARAM = 12         # P's number < param `other`'s number (False with a None / a str)
comptime SCHEMA_COND_LE_PARAM = 13
comptime SCHEMA_COND_GT_PARAM = 14
comptime SCHEMA_COND_GE_PARAM = 15
comptime SCHEMA_COND_LT = 16               # P's number < numbers[0] (False for None, a str, NaN)
comptime SCHEMA_COND_LE = 17
comptime SCHEMA_COND_GT = 18
comptime SCHEMA_COND_GE = 19
comptime SCHEMA_COND_BELOW_ROWS = 20       # P's number < X's rows (fit_x or later)
comptime SCHEMA_COND_ALL = 21              # every child holds
comptime SCHEMA_COND_ANY = 22              # some child holds
comptime SCHEMA_COND_INPUT_Y = 23          # the fit was given y

#: What a union FORM accepts (SchemaForm.accept; C15).
comptime SCHEMA_ACCEPT_NONE = 0
comptime SCHEMA_ACCEPT_BOOL = 1
comptime SCHEMA_ACCEPT_INT = 2
comptime SCHEMA_ACCEPT_FLOAT = 3
comptime SCHEMA_ACCEPT_NUMBER = 4          # an int or a float, not a bool
comptime SCHEMA_ACCEPT_TEXT = 5            # any str
comptime SCHEMA_ACCEPT_SPELLING = 6        # a str (after the param's fold) that is one of the form's spellings
comptime SCHEMA_ACCEPT_ARRAY = 7
comptime SCHEMA_ACCEPT_DICT = 8
comptime SCHEMA_ACCEPT_ESTIMATOR = 9       # a state handle (SCHEMA_VALUE_ESTIMATOR; parity-api: minimize's fun)

#: What a form writes into a word (SchemaForm.word_what).
comptime SCHEMA_FORM_WORD_VALUE = 0        # the number
comptime SCHEMA_FORM_WORD_CODE = 1         # the spelling's code
comptime SCHEMA_FORM_WORD_COUNT = 2        # the number as a count (an int)
comptime SCHEMA_FORM_WORD_FRACTION = 3     # the number as a fraction
comptime SCHEMA_FORM_WORD_CONSTANT = 4     # word_const
comptime SCHEMA_FORM_WORD_BITS = 5         # an INT form's exact integer as its int64 bits (a seed; parity-wiring)
comptime SCHEMA_FORM_WORD_HANDLE = 6       # an ESTIMATOR form's state handle as its int64 bits (parity-api)
comptime SCHEMA_FORM_WORD_COLS = 7         # an ARRAY form's columns, 0 for a vector (lane w731a)
comptime SCHEMA_FORM_WORD_SHAPE = 8        # an ARRAY form's rank, its extents in the words after it (audit w742a)

#: A method's score (SchemaMethod.score; C25).
comptime SCHEMA_SCORE_MEMBER = 0           # the member's own MEMBER_OP_SCORE
comptime SCHEMA_SCORE_ACCURACY = 1         # PREDICT then accuracy (weighted with sample_weight)
comptime SCHEMA_SCORE_R2 = 2               # PREDICT then R^2 in float64
comptime SCHEMA_SCORE_R2_WEIGHTED = 3      # PREDICT then R^2 with sample_weight, uniform over targets
# lane lack-a: the member's own MEMBER_OP_SCORE without sample_weight (its resident fold path kept), PREDICT then the
# weighted accuracy with it: a classifier whose member publishes no weighted score (no MEMBER_CAN_WEIGHTED_SCORE: the
# forests', GBDT's), whose Python score takes sample_weight (scikit-learn's ClassifierMixin.score)
comptime SCHEMA_SCORE_MEMBER_OR_ACCURACY = 4

#: Names kinds of lane lack-a's rules (SchemaMethod.names_kind, the one names rule: lane wire-core), numbered as Python's names kinds
#: (bindings/feature_names_pack.mojo NAMES_*): core/member_names.mojo answers each. (Lane wire-core3, contract A8: the
#: `names_rule` field's PREFIXED 1 / MASKED 2 / KEEP_INDICATOR 7 are gone: core/member_names_rules.mojo NAMES_KIND_*
#: name them; kind 7 is one body for SimpleImputer and IterativeImputer.)
comptime SCHEMA_NAMES_VOTING = 9
comptime SCHEMA_NAMES_STACKING = 10  # lane lack-a2: StackingClassifier / Regressor (`_stacking_names`)
comptime SCHEMA_NAMES_TREES_EMBEDDING = 11
#: lane w28-compose: Pipeline / FeatureUnion / ColumnTransformer, answered by the C entry (core/seam_meta.mojo
#: `seam_meta_names_out`, ensemble/meta_names_run.mojo), never by core/member_names.mojo
comptime SCHEMA_NAMES_COMPOSITE = 14

#: The role of an estimator (SchemaEstimator.role; C23).
comptime SCHEMA_ESTIMATOR_TRANSFORMER = 0
comptime SCHEMA_ESTIMATOR_CLUSTERER = 1
comptime SCHEMA_ESTIMATOR_REGRESSOR = 2
comptime SCHEMA_ESTIMATOR_CLASSIFIER = 3
comptime SCHEMA_ESTIMATOR_OUTLIER_DETECTOR = 4
comptime SCHEMA_ESTIMATOR_FORECASTER = 5
# lane R1 READER-3 (C_LIBRARY_PASS3_SPEC.md 5.1 "role 'spec'", 3.3 cv "a splitter handle"): a specification with no
# fit (the GP kernels, the mixedmodels families, the bayes models, make_scorer's scorer, the schedulers) and a
# splitter of the SPLIT family (KFold ...), so an ESTIMATOR value's `roles` can name them
comptime SCHEMA_ESTIMATOR_SPEC = 6
comptime SCHEMA_ESTIMATOR_SPLITTER = 7


def schema_role_name(role: Int) -> String:
    """The role word of SCHEMA_ESTIMATOR_* (the JSON's "role"; a refusal that names a nested estimator's role)."""
    if role == SCHEMA_ESTIMATOR_TRANSFORMER:
        return String("transformer")
    if role == SCHEMA_ESTIMATOR_CLUSTERER:
        return String("clusterer")
    if role == SCHEMA_ESTIMATOR_REGRESSOR:
        return String("regressor")
    if role == SCHEMA_ESTIMATOR_CLASSIFIER:
        return String("classifier")
    if role == SCHEMA_ESTIMATOR_OUTLIER_DETECTOR:
        return String("outlier_detector")
    if role == SCHEMA_ESTIMATOR_FORECASTER:
        return String("forecaster")
    if role == SCHEMA_ESTIMATOR_SPEC:
        return String("spec")
    if role == SCHEMA_ESTIMATOR_SPLITTER:
        return String("splitter")
    return String("unknown")


#: A METHOD's inputs (a mask), its output form and the role of its output (lane ADAPTER-GEN, 2026-12-05; capi
#: MOJOLEARN_INPUT_* / MOJOLEARN_OUTPUT_* / MOJOLEARN_ROLE_* mirror them; tools/ops/gen_member_schema.py reads the
#: JSON's "inputs" / "output" strings into these words).
comptime SCHEMA_INPUT_X = 1                # X, float32 rows x features
comptime SCHEMA_INPUT_Y = 2                # y (float32 targets, or class codes with SCHEMA_INPUT_Y_CODES)
comptime SCHEMA_INPUT_Y_CODES = 4          # y holds int32 class codes 0 .. classes-1 (the adapter encodes labels)
comptime SCHEMA_INPUT_WEIGHTS = 8          # optional float32 sample weights
comptime SCHEMA_INPUT_Y_LABELS = 16        # y may be the caller's NUMERIC labels (float / int, `classes` =
                                           # MEMBER_CLASSES_LABELS): the core encodes them, keeps `classes_` and maps
                                           # the predictions back (core/member_labels.mojo; lane CORE-ADMIT)
comptime SCHEMA_INPUT_CLASSES = 32         # partial_fit's `classes` (labels, optional; C23)
comptime SCHEMA_INPUT_EXOG = 64            # a forecaster's exogenous matrix (optional)
comptime SCHEMA_INPUT_LENGTHS = 128        # a sequence fit's per-row lengths (optional)
comptime SCHEMA_INPUT_NO_X = 256           # a method without X (a forecaster's fit, a y-only transformer)
comptime SCHEMA_INPUT_X3 = 512             # X of rank 3 (rows x steps x features: x.steps = steps)
# lane wiring-core (parity-main G17 W1): X of rank 4 (n x c x h x w, a CNN's images) passed by the adapter as n rows of
# c * h * w columns in C order; the member reads n x CHW. An adapter's flag: the core reads X as the matrix it is given
comptime SCHEMA_INPUT_X4 = 16384
comptime SCHEMA_INPUT_SCALARS = 1024       # scalar arguments (steps / h / start / end)
comptime SCHEMA_INPUT_SPARSE = 4096        # X may be a sparse descriptor (decision (g), C_LIBRARY_SPARSE_INPUT.md: the
                                           # manifest's "sparse", capi MOJOLEARN_INPUT_SPARSE; lane W1C-GEN's number)
comptime SCHEMA_INPUT_Y_RAW = 8192         # audit-p3-m-xcl X3 ("y:batch[n,c]"): y handed to the member AS GIVEN (no
                                           # float32 cast, no label encoding; any of F32 / F64 / I32 / I64 / TEXT, n x
                                           # c): Harmony's batch covariates; GEN's input form (lane W1C-CORE)
comptime SCHEMA_INPUT_Y_OPTIONAL = 2048    # y may be left out ("y:...?", Python's y=None); without it a method that
                                           # takes y refuses a missing one in Python's words (lane P3-W1B)
# lane old-python-core r2 F1: the method's y is a VECTOR (a schema y of one axis: "y:F32[n]", "y:labels[n]",
# "y:I32codes[n]"; never "y:batch[...]"): a fit given an (n, 1) matrix y (MEMBER_Y_MATRIX) ravels it and raises
# scikit-learn's DataConversionWarning, as `column_or_1d(y, warn=True)` does (core/member_state_ops.mojo
# `member_state_fit`). capi MOJOLEARN_INPUT_Y_VECTOR; tools/ops/gen_member_schema.py INPUT_BITS "y_vector"
comptime SCHEMA_INPUT_Y_VECTOR = 32768
# lane core-forms (T1): no input bit of the schema's inputs: SchemaMethod.rows_independent answered in
# mojolearn_estimator_method's *inputs (capi MOJOLEARN_INPUT_ROWS_INDEPENDENT; tools/ops/gen_member_schema.py INPUT_BITS)
comptime SCHEMA_INPUT_ROWS_INDEPENDENT = 65536
# w12-audit: the fit's y is ONE SERIES PER ROW (a schema y "y:F32[s,o]": ARIMA, Theta, ETS, GARCH, Prophet): a fit given
# a rank-1 y (no MEMBER_Y_MATRIX) takes it as one series of its values, 1 x n, as statsmodels' endog and the old
# package's fit(y) did (core/member_state_ops.mojo `member_state_y_series`). capi MOJOLEARN_INPUT_Y_SERIES;
# tools/ops/gen_member_schema.py INPUT_BITS "y_series"
comptime SCHEMA_INPUT_Y_SERIES = 131072
# lane w937a: no input bit of the schema's inputs: SchemaMethod.changes_state answered in mojolearn_estimator_method's
# *inputs (capi MOJOLEARN_INPUT_CHANGES_STATE; tools/ops/gen_member_schema.py INPUT_BITS)
comptime SCHEMA_INPUT_CHANGES_STATE = 262144
# lane w1439: no input bit of the schema's inputs either: the method changes its estimator under one setting of it alone
# (SchemaMethod.changes_when_param), answered in mojolearn_estimator_method's *inputs (capi
# MOJOLEARN_INPUT_CHANGES_STATE_WHEN; tools/ops/gen_member_schema.py INPUT_BITS "changes_state_when"). Beside the bits it
# is one of (this file holds every bit of that word; core/abi's topic files hold the members' flags, not these)
comptime SCHEMA_INPUT_CHANGES_STATE_WHEN = 524288
comptime SCHEMA_OUTPUT_SELF = 0           # the method returns the estimator (fit, partial_fit)
comptime SCHEMA_OUTPUT_ROWS = 1            # rows x (mojolearn_member_outputs columns) of the output dtype
comptime SCHEMA_OUTPUT_SCALAR = 2          # one float64 (the call's value: score)
# lane R1 READER-3 (C_LIBRARY_PASS3_SPEC.md 2.6 "ragged outputs"): the outputs' sizes are known only after the call
# (radius_neighbors, a data-sized query): the member writes them as export blocks of its state (SchemaMethod.out_blocks)
# and the door copies them, once, into a RESULT the core owns (core/member_host_door.mojo `member_host_call`: the
# result store's `ResultArray`s, core/result_store.mojo), read by name
comptime SCHEMA_OUTPUT_RESULT = 3
# How a query method's output is sized before its call (SchemaMethod.size_rule; lane P3-W1B, mojolearn_member_outputs)
#: decision (a) (lane W1C-CORE): a method op the CORE answers with no member call: get_feature_names_out's names
#: (SchemaMethod.names_*; core/member_names.mojo). Above every MEMBER_OP_* (0 .. 15), so no member is ever sent it.
comptime SCHEMA_OP_NAMES = 64
comptime SCHEMA_SIZE_UNKNOWN = -1   # its shape names a symbol the inputs do not give (kneighbors' k, sample's s)
comptime SCHEMA_SIZE_BASE = 0       # the base operation's method's shape (predict_log_proba: predict_proba's)
comptime SCHEMA_SIZE_SCALAR = 1     # one number (a score query)
comptime SCHEMA_SIZE_SQUARE = 2     # d x d, d = the member's OUTPUTS width of the method's op (get_precision; audit-new-finance 2)
# THE SPARSE RULE OF A METHOD (grammar C60, docs/plans/C_LIBRARY_SPARSE_INPUT.md 2.4; lane sparse): what the core does
# with a sparse X (core/sparse_admit.mojo, resolved by core/member_host_sparse.mojo once per call). SchemaMethod
# .sparse_rule; SCHEMA_SPARSE_UNSET is a table the generator wrote before C60 (the member admits the descriptor
# itself, the behaviour before this lane); the generator writes every method's word, 0 when it has no "sparse" key
comptime SCHEMA_SPARSE_UNSET = -1
comptime SCHEMA_SPARSE_REFUSE = 0            # scikit-learn's refusal, the estimator's name in it (2.5)
comptime SCHEMA_SPARSE_KERNEL = 1            # the member reads the CSR (form below)
comptime SCHEMA_SPARSE_KERNEL_OR_DENSIFY = 2 # the hook (sparse_hook) decides per call: KERNEL or DENSIFY
comptime SCHEMA_SPARSE_DENSIFY = 3           # the exact dense float32 X (the Python door's densify)
comptime SCHEMA_SPARSE_KERNEL_OR_REFUSE = 4  # the hook decides per call: KERNEL, or REFUSE (SpectralClustering: only a
                                             # precomputed affinity is read sparse; Python refuses the others)
# SchemaMethod.sparse_form ("form" of C60): how a KERNEL method's member reads the CSR
comptime SCHEMA_SPARSE_FORM_DESCRIPTOR = 0   # the descriptor itself (core/member_csr_input.mojo `member_csr_admit`)
comptime SCHEMA_SPARSE_FORM_BLOCK = 1        # MEMBER_X_CSR's block (int32 offsets / columns, float32 values)
comptime SCHEMA_SPARSE_FORM_NB = 2           # naive Bayes' six-word record in call.column_index (NB_X_CSR)
comptime SCHEMA_SPARSE_FORM_COO = 3          # MEMBER_X_COO's four words: the stored (row, col, value) triples in the
                                             # caller's order (SpectralClustering, DiffusionMap)
# SchemaMethod.sparse_hook ("when" of C60): the typed core rule of a KERNEL_OR_DENSIFY method
comptime SCHEMA_SPARSE_HOOK_NONE = 0
comptime SCHEMA_SPARSE_HOOK_DECOMP_FIT = 1   # "decomp_fit", by the kind (NEW word 0): PCA whiten False, a CSR solver,
                                             # an int / None count (pca_csr_plan > 0); TruncatedSVD algorithm='randomized'
comptime SCHEMA_SPARSE_HOOK_DECOMP_QUERY = 2 # "decomp_query": PCA a model fitted without whitening; TruncatedSVD always
comptime SCHEMA_SPARSE_HOOK_NB = 3           # "nb": a device column whose route carries the CSR entry; the host densifies
comptime SCHEMA_SPARSE_HOOK_SPECTRAL = 4     # "spectral": affinity 'precomputed' or 'precomputed_nearest_neighbors'
                                             # (NEW word 8: 1 or 3)
# SchemaMethod.sparse_output ("output" of C60)
comptime SCHEMA_SPARSE_OUTPUT_DENSE = 0      # a dense dst, as for a dense X
comptime SCHEMA_SPARSE_OUTPUT_SAME = 1       # the result has X's structure: a mojolearn_sparse dst, nnz values
comptime SCHEMA_SPARSE_OUTPUT_CSR = 2        # a NEW CSR structure: RESULT fields data / indices / indptr / shape
                                             # (contract A3.6; its member side is lane sparse2's)
#: ABI 9's text dtype (C_LIBRARY_PASS3_SPEC.md 2.6: MOJOLEARN_DTYPE_TEXT 5): UTF-8 values, each ended by a NUL byte
comptime SCHEMA_DTYPE_TEXT = 5
comptime SCHEMA_ROLE_VALUES = 0            # numbers as they are
comptime SCHEMA_ROLE_CLASS_CODES = 1       # class codes 0 .. classes-1: the CORE writes them as the fit's labels
                                           # (lane core-labels-out: numbers in the fit's dtype, TEXT in a RESULT)
comptime SCHEMA_ROLE_CLUSTER_LABELS = 2    # cluster numbers from 0 (a value, not a position: no base applies)
#: SchemaMethod.shape_form (lane core-labels-out, NOT_IN_CORE row 7): the rank rule of a rows output, the form code the
#: Python template's `output_shape` / `rank3_output` computed in every adapter
comptime SCHEMA_SHAPE_FORM_UNSET = 0       # a table written before the field: a matrix unless one column
comptime SCHEMA_SHAPE_FORM_VECTOR = 1      # "[n]": one value per row, rank 1
comptime SCHEMA_SHAPE_FORM_MATRIX = 2      # "[n,k]": rank 2, one column included
comptime SCHEMA_SHAPE_FORM_BY_Y = 3        # "[n,t]": rank 1 when one column and the fit's y was a vector, else rank 2
comptime SCHEMA_SHAPE_FORM_X3 = 4          # "[n,t,f]" of an X "[n,t,f]": rank 3 (n, t, cols / t) of a rank-3 X
comptime SCHEMA_SHAPE_FORM_SERIES_BY_Y = 5  # "[s,h]" series-major (lane parity-wiring round 2, parity-main G11 W5 /
                                            # G15 W5): rank 1 (h,) when ONE series and the fit's y was a vector
comptime SCHEMA_SHAPE_FORM_STAGES = 6      # "[n,s,o]" (lane runtime-decisions; was python_capi `_rank3`, the schema's
                                           # "python_rank3"): rank 3 (rows, s, cols / s) of a rows x (s * o) output, s
                                           # the method's stage count (SchemaMethod.stages_count, else the value of the
                                           # construction param SchemaMethod.stages_param: a forest's n_estimators)

#: Where a fitted ATTRIBUTE is stored (core/member_schema_run.mojo `schema_attribute_read`).
comptime SCHEMA_ATTR_BLOCK = 0             # a whole export block (MEMBER_BLOCK_*)
comptime SCHEMA_ATTR_BLOCK_ROW = 1         # row `index` of an export block
comptime SCHEMA_ATTR_BLOCK_AT = 2          # element `index` (row-major) of an export block
comptime SCHEMA_ATTR_SHAPE = 3             # entry `index` of the fitted shape (0 features, 1 outputs, 2 classes)
# 4 (the leading elements of a block, one per target) went with its one attribute, Ridge's intercept_, now a block of its
# own with a shape_block (lane w708c); never reused
comptime SCHEMA_ATTR_LABELS = 5            # the classes of a fit on numeric labels (core/member_labels.mojo), in
                                           # their own dtype (float64 or int64: `dtype` -1); lane CORE-ADMIT
comptime SCHEMA_ATTR_COLUMN = 6            # column `arg0` of the block (a vector); C26
comptime SCHEMA_ATTR_STRIDE = 7            # every `arg1`-th element of the block from element `arg0`
comptime SCHEMA_ATTR_COLUMNS = 8           # the first SCALARS[`arg0`] columns of the block
comptime SCHEMA_ATTR_BLOCK_DIM = 9         # the block's row (`arg0` 0) or column (`arg0` 1) count, a scalar
comptime SCHEMA_ATTR_CONSTANT = 10         # a fixed value (`constant`, or `text` for dtype text)
comptime SCHEMA_ATTR_CODES_AS_LABELS = 11  # the block's class codes printed as the fit's labels
comptime SCHEMA_ATTR_PART = 12             # the `arg0`-th of `arg1` equal parts of a 1 x m block
comptime SCHEMA_ATTR_PENDING = 13          # not served by the C library yet: refused with `text`
comptime SCHEMA_ATTR_LIST_FROM = 14        # the words of the block from element `arg0` to its end, a vector (A6)
# ---- lane R1 READER-3 (C_LIBRARY_PASS3_SPEC.md 2.6 "list / tuple / text attributes"):
# a LIST (MLP coefs_ / intercepts_, CategoricalNB category_count_, UMAP graph_ as a CSR tuple): item i is the whole
# export block `block + i * list_step`, of dtype `list_dtypes[i]` (empty: `dtype`); the item count is `list_count`
# (> 0), or the float64 word SCALARS[`list_count_at`] (`list_count` 0). One item is read per call
# (core/member_schema_run.mojo `schema_attribute_item`); `schema_attribute_read` of a list refuses, naming the call.
comptime SCHEMA_ATTR_LIST = 15
# a TEXT attribute (Theta's model_, MLP out_activation_): the block's codes (float64 or int32 words) printed as
# `texts[code]`, every value followed by a NUL byte, dtype SCHEMA_DTYPE_TEXT (a code outside `texts`: refused)
comptime SCHEMA_ATTR_TEXT_CODES = 16
# ---- pass 3 wave 1 wiring (lane W1C-CORE; the numbers are lane W1C-GEN's, docs in
# ~/mojolearn-evidence/briefs-20261206/wiring-contracts.md): read by core/member_schema_run.mojo
# the state's NEW words from word `arg0`, their count the NEW word `arg1` (a float64 vector read from the record, no
# member call; lane M-XNB: LogisticRegressionCV Cs_)
comptime SCHEMA_ATTR_NEW_WORDS = 17
# element `arg0` of block `block` (float64), once per row of block `arg1` (audit-p3-m-xnb SN3: LogisticRegressionCV
# C_, the chosen C once per row of coef_)
comptime SCHEMA_ATTR_REPEAT = 18
# the state's route mode as TEXT ('identical' / 'fast'; lane M-NB SN3: numeric_mode_), a fitted attribute
comptime SCHEMA_ATTR_MODE_TEXT = 19
# whether the fit's input was copied by the core's cast (one U8 byte 0 / 1: input_copied_ / fortran_copied_; lanes
# M-NB SN4, M-SVM SN3, M-FCST SN5, M-XDEC G3), a fitted attribute
comptime SCHEMA_ATTR_FIT_COPIED = 20
# decision (d): a NEW state handle the caller owns (the member's spec words at export block `block`: word 0 the member
# KIND, the rest its NEW words; a list's item i at block + i * list_step), made by core/member_host_door.mojo
# `member_host_attribute_state` and minted by the C library (mojolearn_estimator_result's int64 field)
comptime SCHEMA_ATTR_STATE = 21
# Python's None (audit-p3-n-rand N-1; the copulas' nine attributes): no value, nothing to copy, fitted or not; the read
# answers `SchemaAttributeRead.none` (capi: rows 0, cols 0, MOJOLEARN_DTYPE_NONE 14)
comptime SCHEMA_ATTR_NONE = 22
#: SchemaAttribute.as_dtype: -1 none, MEMBER_I64 (a float64 word given as a Python int), MEMBER_I32 (a float32
#: block's slots holding int32 words, relabelled: lane AUDIT-RSCE, HighlyVariableGenes' highly_variable_), or this (a
#: float64 word, or a float32 0 / 1 word, given as a Python bool: one byte 0 / 1). The generator writes -2 for "as":
#: "BOOL" (tools/ops/gen_member_schema.py AS_DTYPES); lane AUDIT-READER: the reader tested MEMBER_U8 and missed it.
comptime SCHEMA_AS_BOOL = -2

#: Fitted-shape queries (SchemaAttribute.index of SCHEMA_ATTR_SHAPE).
comptime SCHEMA_SHAPE_FEATURES = 0
comptime SCHEMA_SHAPE_OUTPUTS = 1
comptime SCHEMA_SHAPE_CLASSES = 2
comptime SCHEMA_SHAPE_ROWS = 3             # the fit's sample count (n_samples_fit_; C26)


struct SchemaNested(Copyable, Movable):
    """What a nested estimator's STATE HANDLE names (C_LIBRARY_PASS3_SPEC.md 3.3; lane R1 READER-3): filled ONCE per
    construction by the adapter that resolves the handle (the C library: its state table's entry and record,
    core/member_host_door.mojo `member_host_nested`), read by the reader's ESTIMATOR checks (role, needs, prefit).
    The META admission does NOT read it: it resolves each handle itself through the state table and clones the
    state's plan and record (core/meta_admit.mojo `meta_nested_of_handle`, lane E0; lane P3-R1-AUDIT corrected this
    note). A description is taken once, at construction: a nested handle freed (or fitted) afterwards does not change
    it. `family` -1: no estimator (a list's 'drop' / 'passthrough', `handle` -1 / -2)."""
    var handle: Int64
    var family: Int
    var kind: Int
    var index: Int             # the schema estimator the state was made from (-1: not made by name)
    var role: Int              # its SCHEMA_ESTIMATOR_* (-1: not known: a state not made by name)
    var mask: Int              # its kind-exact capability mask (MEMBER_CAN_*)
    var fitted: Bool           # it holds a fit (its record's fitted shape or labels say so; a prefit check)
    var name: String           # its public class name
    # a SPEC state's NEW words (role spec; lane M-GP R1-1): what a parameter packing the specification reads
    # ({"count_tail": k}: the GP kernels' canonical words); empty otherwise
    var words: List[Float64]
    # lane wire-core (interface version 13): the member's own state word of the nested state (0: not resolved), for a
    # param packed {"state_words": k} (nn3's decode session: the block reads its state's slot directly)
    var state: Int

    def __init__(out self):
        self.handle = Int64(0)
        self.state = 0
        self.family = -1
        self.kind = -1
        self.index = -1
        self.role = -1
        self.mask = 0
        self.fitted = False
        self.name = String("")
        self.words = List[Float64]()

    def __init__(out self, handle: Int64, family: Int, kind: Int, index: Int, role: Int, mask: Int, fitted: Bool,
                 var name: String):
        self.handle = handle
        self.state = 0
        self.family = family
        self.kind = kind
        self.index = index
        self.role = role
        self.mask = mask
        self.fitted = fitted
        self.name = name^
        self.words = List[Float64]()


struct SchemaValue(Copyable, Movable):
    """A named value. `integer` is the EXACT value of an INT (and the 0 / 1 of a BOOL): an int64 travels whole
    (lane ADAPTER-GEN item 2: a float64 alone rounds a whole number above 2**53); `number` is its float64 view.
    `numbers` holds a NUMBERS value's elements (empty for every other kind: an empty List allocates nothing).
    An ARRAY (C5) holds its elements row-major in `numbers` and its column count in `cols` (0: a vector); a DICT
    its text keys in `keys` and their values in `numbers`, or (numeric keys, `keys` empty) n keys then n values.
    An ESTIMATOR / ESTIMATOR_LIST (ABI 9, lane R1 READER-3) its handles in `handles` (a list's names in `keys`) and,
    once resolved, what each names in `nested` (empty until the adapter resolves it)."""
    var kind: Int
    var number: Float64
    var integer: Int64
    var text: String
    var numbers: List[Float64]
    var cols: Int
    var keys: List[String]
    var handles: List[Int64]
    var nested: List[SchemaNested]
    # decision (c) (lane W1C-CORE): an INTEGERS value (C MOJOLEARN_VALUE_INTEGERS) is a NUMBERS (cols 0) or ARRAY
    # (cols > 0) value whose `numbers` hold the float64 views and `exact` the int64 elements themselves (naive Bayes
    # classes= above 2**53, GBDT index lists, HostGBDT's map); empty for every other value (no allocation). A reader
    # that needs exactness reads `exact` when it is non-empty
    var exact: List[Int64]
    # a TEXTS value (C MOJOLEARN_VALUE_TEXTS): kind SCHEMA_VALUE_TEXT, `text` the items joined by "\x1f" (the joined
    # form every TEXT-list reader takes) and `texts` the items; empty for every other value
    var texts: List[String]
    # THE LENT FORM (decision (q), capi MOJOLEARN_VALUE_LENT; declared by lane W2-CORE, TAKEN by lane LENT: the design
    # and every reading are core/member_lent.mojo's): an ARRAY value whose `lent_count` float64 elements (`lent_dtype`
    # MEMBER_F64), `cols` columns, are at the caller's `lent_data`, which the adapter keeps alive for the state's life;
    # `numbers` and `exact` are EMPTY (a copy of the value copies these words only). Read through `lent_len` /
    # `lent_f64_ptr`, never `numbers`. 0 / -1 / 0: not lent (the value OWNS its elements: the one owner flag)
    var lent_data: Int
    var lent_dtype: Int
    var lent_count: Int
    # THE ARRAY'S OWN SHAPE AND ELEMENT TYPE (lane w560-array-params): an ARRAY / NUMBERS / INTEGERS value given as a
    # `mojolearn_strided` descriptor (capi `_strided_value`; the descriptor states both) keeps its extents, axis 0
    # first, in `shape` WHERE ROWS AND COLS CANNOT SAY IT: a rank of 3 .. 8 (otherwise lost in the X_STEPS form, rows
    # its leading axis and cols the rest) or an empty matrix of 0 columns; and the caller's element type in
    # `elem_dtype` (MOJOLEARN_DTYPE_*, the one dtype table of core/member_dtypes.mojo). A vector, a matrix and every
    # other value: `shape` empty (an empty List allocates nothing; the rank is then 2 when `cols` > 0, else 1:
    # `schema_value_rank`); `elem_dtype` -1 for a value not described (its kind's: int64 for exact words, else
    # float64: `schema_value_dtype`). Read by the packer only for a row that asks (SchemaParam.rank_word /
    # dtype_word) and by the default rank refusal (core/member_schema.mojo `_rank_refused`); nothing per element.
    var shape: List[Int]
    var elem_dtype: Int
    # ABI 16 (lane w663, task L2: native string columns): A TEXT COLUMN's view (C MOJOLEARN_VALUE_TEXT_COLUMN, decoded
    # by capi `_text_column_value`): `column_width` the offsets' bytes, 4 or 8 (0: the value is no column, every other
    # value), `column_bytes` the address of the caller's UTF-8 bytes, `column_offsets` the address of its `column_count`
    # + 1 offsets (value k: bytes [offsets[k], offsets[k + 1])); BORROWED for the call, admitted once (core/text_column
    # .mojo `text_column_admit`). The kind is SCHEMA_VALUE_TEXT; `texts` / `text` also hold the items unless the call
    # reads the column in place (core/function_call.mojo FunctionTextSpec.offsets_slot), so every other reader of a list
    # of str sees the TEXTS value it saw before. Four Int words: a copy of the value copies the view, never the bytes.
    # Lane w711: a column THE CORE LAID OUT (MOJOLEARN_TEXT_COLUMN_LENGTHS / _FIXED) holds its offsets, and after them
    # its bytes when it made those too, in `exact`: `column_offsets` (and `column_bytes`) are then 0 and are read
    # through the two functions below, never as stored addresses, so a copied value reads its own copy
    var column_bytes: Int
    var column_offsets: Int
    var column_width: Int
    var column_count: Int

    @always_inline
    def column_offsets_at(self) -> Int:
        """The address of the column's offsets: the caller's, or the core's own in `exact`."""
        if self.column_offsets == 0 and len(self.exact) > 0:
            return Int(self.exact.unsafe_ptr())
        return self.column_offsets

    @always_inline
    def column_bytes_at(self) -> Int:
        """The address of the column's bytes: the caller's, or the core's own after its offsets in `exact`."""
        if self.column_bytes == 0 and len(self.exact) > self.column_count + 1:
            return Int(self.exact.unsafe_ptr()) + 8 * (self.column_count + 1)
        return self.column_bytes

    def __init__(out self, kind: Int, number: Float64, var text: String):
        """A value from its float64 view: an INT or BOOL takes `integer` from it (exact within 2**53; a larger
        integer is given exactly with the form below)."""
        self.kind = kind
        self.number = number
        self.integer = Int64(0)
        if (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL) and number > -9.2e18 and number < 9.2e18:
            self.integer = Int64(Int(number))
        self.text = text^
        self.numbers = List[Float64]()
        self.cols = 0
        self.keys = List[String]()
        self.handles = List[Int64]()
        self.nested = List[SchemaNested]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1
        self.column_bytes = 0
        self.column_offsets = 0
        self.column_width = 0
        self.column_count = 0

    def __init__(out self, kind: Int, number: Float64, integer: Int64, var text: String):
        """A value with its exact integer: an INT's `number` is set to the float64 view of `integer` here."""
        self.kind = kind
        self.number = Float64(Int(integer)) if kind == SCHEMA_VALUE_INT else number
        self.integer = integer
        self.text = text^
        self.numbers = List[Float64]()
        self.cols = 0
        self.keys = List[String]()
        self.handles = List[Int64]()
        self.nested = List[SchemaNested]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1
        self.column_bytes = 0
        self.column_offsets = 0
        self.column_width = 0
        self.column_count = 0

    def __init__(out self, var numbers: List[Float64]):
        """A NUMBERS value (a tuple of numbers), owning its elements."""
        self.kind = SCHEMA_VALUE_NUMBERS
        self.number = 0.0
        self.integer = Int64(0)
        self.text = String("")
        self.numbers = numbers^
        self.cols = 0
        self.keys = List[String]()
        self.handles = List[Int64]()
        self.nested = List[SchemaNested]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1
        self.column_bytes = 0
        self.column_offsets = 0
        self.column_width = 0
        self.column_count = 0

    def __init__(out self, kind: Int, var numbers: List[Float64], cols: Int, var keys: List[String]):
        """An ARRAY (`numbers` row-major, `cols` columns, 0 a vector) or a DICT (`keys` text keys and their values
        in `numbers`; numeric keys: `keys` empty, `numbers` n keys then n values), owning its elements (C5)."""
        self.kind = kind
        self.number = 0.0
        self.integer = Int64(0)
        self.text = String("")
        self.numbers = numbers^
        self.cols = cols
        self.keys = keys^
        self.handles = List[Int64]()
        self.nested = List[SchemaNested]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1
        self.column_bytes = 0
        self.column_offsets = 0
        self.column_width = 0
        self.column_count = 0

    def __init__(out self, kind: Int, var handles: List[Int64], var keys: List[String]):
        """An ESTIMATOR (`kind` SCHEMA_VALUE_ESTIMATOR, one handle) or an ESTIMATOR_LIST (n handles; `keys` the n
        names, empty for an unnamed list), as the C library decodes MOJOLEARN_VALUE_ESTIMATOR / _LIST (ABI 9):
        `integer` the one handle (an ESTIMATOR) or the count n (a list). `nested` is filled by the resolver."""
        self.kind = kind
        self.number = 0.0
        self.integer = Int64(len(handles))
        if kind == SCHEMA_VALUE_ESTIMATOR and len(handles) > 0:
            self.integer = handles[0]
        self.text = String("")
        self.numbers = List[Float64]()
        self.cols = 0
        self.keys = keys^
        self.handles = handles^
        self.nested = List[SchemaNested]()
        self.exact = List[Int64]()
        self.texts = List[String]()
        self.lent_data = 0
        self.lent_dtype = -1
        self.lent_count = 0
        self.shape = List[Int]()
        self.elem_dtype = -1
        self.column_bytes = 0
        self.column_offsets = 0
        self.column_width = 0
        self.column_count = 0


#: the element types of `schema_value_dtype` when the value states none (core/member_dtypes.mojo MEMBER_F64 / _I64:
#: the one dtype table; restated so this floor module imports no other)
comptime SCHEMA_ELEM_F64 = 1
comptime SCHEMA_ELEM_I64 = 3


@always_inline
def schema_value_rank(value: SchemaValue) -> Int:
    """The rank of an array-like value (lane w560-array-params): its stated shape's, else 2 for an ARRAY / DATETIMES
    with columns and 1 for any other ARRAY or a NUMBERS tuple; 0 for a value that is no array. One compare chain."""
    if len(value.shape) > 0:
        return len(value.shape)
    if value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_DATETIMES:
        return 2 if value.cols > 0 else 1
    if value.kind == SCHEMA_VALUE_NUMBERS:
        return 1
    return 0


@always_inline
def schema_value_dtype(value: SchemaValue) -> Int:
    """The element type of an array-like value (lane w560-array-params): the caller's stated one (`elem_dtype`), else
    int64 for a value with exact words (an INTEGERS value) and float64 for any other. One compare chain."""
    if value.elem_dtype >= 0:
        return value.elem_dtype
    if len(value.exact) > 0:
        return SCHEMA_ELEM_I64
    return SCHEMA_ELEM_F64


struct SchemaParam(Copyable, Movable):
    var name: String
    var reads: Int
    var default_value: SchemaValue
    var kind_texts: List[String]
    var pack: Int
    var index: Int
    var truncate: Bool
    var nan_refused: Bool
    var none_number: Float64
    var has_low: Bool
    var low: Float64
    var low_inclusive: Bool
    var low_text: String
    var has_high: Bool
    var high: Float64
    var high_inclusive: Bool
    var high_text: String
    var spellings: List[String]
    var codes: List[Float64]
    # the codes of spellings whose meaning follows the run's numeric mode, in a FAST run (lane CAPI-DEVICES; JSON
    # "fast_spellings": the forests' inference_engine='auto' is 'parallel_groves' in fast, as the Python door reads
    # it); the staged path (C, Mojo API) reads them in a fast library, every other run reads `codes`
    var fast_spellings: List[String]
    var fast_codes: List[Float64]
    var refused: List[String]
    var refused_texts: List[String]
    var enum_text: String
    var refuse_truthy: Bool
    var refuse_text: String
    var requires: String
    var requires_text: String
    var stage: Int
    var c_refused: List[String]
    var c_refused_texts: List[String]
    var length: Int
    var length_text: String
    var finite32_text: String
    var increasing32_text: String
    var round32: Bool
    var count_text: String     # SCHEMA_MAX_FEATURES: an int count outside [1, n_features] once X is known
                               # (the fit_data stage), with {n_features}; "" none (lane CORE-ADMIT)
    var range_after: Int       # -1, or the index of the parameter after whose checks this one's RANGE is checked
                               # (its kind and reading at its own place): the order of a door whose range check
                               # is made later than its kind check (KMeans n_clusters < 1 by the member's NEW,
                               # after n_init's kind; lane CORE-ADMIT)
    # ---- docs/plans/SCHEMA_READER_SPEC.md section 2.2 (lane SCHEMA-READER, 2026-12-06): every field below has
    # the default its __init__ sets; core/member_schema.mojo reads them, tools/ops/gen_member_schema.py writes them.
    var text_read: Int         # C2: 0 none, 1 Python int() of a str, 2 Python float() of a str
    var text_parsed_text: String  # C2: a str that parses is refused with this text
    var whole_text: String     # C14: int(v) != v refused (and a parsed str with C2)
    var seq_element: Int       # C3: 0 none, 1 int, 2 float: a str read as the sequence of its characters
    var seq_length: Int        # C3: -1 any
    var seq_length_text: String
    var seq_element_text: String
    var seq_then: Int          # C3: 0 the characters are the value, 1 refused with kind_texts[TEXT] after parsing
    var finite_text: String    # C14: NaN or +-inf refused
    var nan_text: String       # C14: NaN refused with its own text
    var float32_finite_text: String  # C14: not finite in float32 refused
    var subnormal32_text: String     # C14: a float32-subnormal value refused
    var integral_only: Bool    # C14: a FLOAT refused with its kind text even when whole
    var excluded: List[Float64]  # C14: these values refused with `excluded_text`
    var excluded_text: String
    var has_clamp: Bool        # C14: below `clamp_min` packs clamp_min (never refused)
    var clamp_min: Float64
    var relax_cond: Int        # C14: -1, or a cond index: when it holds the low bound is inclusive (relax_inclusive)
    var relax_floor: Float64   #      and max(value, relax_floor) is packed
    var relax_inclusive: Bool
    var fold: Int              # C12: 0 none, 1 lower, 2 strip_lower (the refusal shows the original spelling)
    var text_of_any: Bool      # C12: a non-str is looked up as its str() (refused with enum_text)
    var int_code: Bool         # C13: an INT is the raw code (no range)
    var has_min_code: Bool     # C13: an int code below min_code refused
    var min_code: Float64
    var min_code_text: String
    var truthy_otherwise: Bool # C13: a listed spelling's code, else 0 / 1 by truthiness
    var has_unknown_code: Bool # lane parity-wiring (G14 W11): a text that is no spelling packs `unknown_code` (the
    var unknown_code: Float64  # member refuses it in its own words at its own stage) instead of the enum_text refusal
    var falsy_as: Int         # C13: 0 no, 1 a falsy value reads as the default, 2 as None
    var none_from: Int         # C13: -1, or the param index whose final value a None takes
    var value_stage: Int       # C11: the stage of the VALUE phase; -1: `stage` (the generator may write it either way)
    var truncate_stage: Int    # C11: -1, or the stage at which Python's int() of the value is taken
    var truncate_after: Int    #      and the param index it is taken after (-1: at the param's place)
    var read_when: Int         # C10: -1, or a cond index: when it is false the DEFAULT is packed, the value unread
                               #      (a cond on the data packs a given value at construction: member_schema `_read_when`)
    var unread_text: String    #      ... except a value that differs from the default, refused with this text
    var range_when: Int        # C10: -1, or a cond index gating the range (min / max / nan / finite) only
    var gates: List[SchemaGate]  # C10: "when" entries
    var refuse_conds: List[Int]  # C10: "refuse_when": cond indexes, checked before the value checks, in order
    var refuse_cond_texts: List[String]
    var forms: List[SchemaForm]  # C15: the union's forms, tried in order
    var hook: Int              # C16: the table's schema_hook code (0 none)
    var length_rule: Int       # C6: 0 none, 1 the list's length must be the class count (fit_data)
    var nonnegative_text: String  # C6
    var sum_one_text: String   # C6
    var empty_text: String     # C6
    var element_text: String   # C6
    #: lane wiring-rows (parity-main G02 W2): the refusal of a list ELEMENT that is no number (a str, None, a list:
    #: only a nested value, MOJOLEARN_VALUE_TREE, can hold one), checked element by element before element_text as
    #: origin/main providers/python/arima_lifecycle_pyapi_door.mojo:33-40 (ARIMA's "TypeError: ARIMA orders require
    #: native numeric scalars"); "" = a TREE is read as before (accepted by its kind texts)
    var element_type_text: String
    #: lane core10 (core-audit mechanism 5; JSON "item_text"): the refusal of a tuple / list value one of whose items is
    #: a bool or no int / float (ripley's window bounds), read from its nested value (a TREE: the only form that holds a
    #: bool or a str inside a list); "" none. Was python_capi `_numbers_items`
    var item_text: String
    #: lane core10 (mechanism 5): the param a function's "undefined_returns" names (cohen_kappa_score's
    #: replace_undefined_by) takes ANY value; one that is no number (a str, None, a bool, a nested value) is read as the
    #: param's default (NaN), and the adapter returns its caller's object when the result is undefined. Was `_number_or`
    var undefined_any: Bool
    #: lane core10 (core-audit mechanism 6; JSON "tuple_items" (an int) and "list_one_text" of an "array_block" fit
    #: keyword): the items of ONE tuple value in the fit's array block (eval_set's (X, y): 2) and the refusal of a list
    #: of more than one such tuple (the block holds more than `tuple_items` entries under the keyword). 0 / "" none.
    #: Was python_capi `_fit_keyword_arrays`' count of the list
    var tuple_items: Int
    var list_one_text: String
    var has_element_min: Bool  # C6
    var element_min: Float64
    var element_min_inclusive: Bool
    var element_min_text: String
    var scalar_as_list: Int    # C6: 0 no, 1 an int / float / bool is a one-element list, 2 only a float, 3 only an int (a float / bool keeps its kind text; audit-p3-n-rand R1-8)
    # lane old-python-core r2 F9 (JSON "scalar_from_size1": true; KernelDensity's bandwidth, the old
    # bindings/host_kde_bandwidth_native_unpack.mojo:91-103): a NUMBERS / ARRAY value of ONE element is that element as a
    # float (Python's float() of a size-1 array; core/member_schema.mojo `_kind_phase`), the fit raising numpy's
    # DeprecationWarning (core/member_state_ops.mojo `_size1_notices`); any other size keeps the kind text's refusal
    var scalar_from_size1: Bool
    # ---- pass 3 second wiring (lane W2-CORE; GEN's keys, wiring-contracts.md W2-GEN B)
    var also_stage: Int        # -1, or a second stage this param's checks also run at (audit-p3-n-geo S-A)
    var cols_word: Int         # -1, or the word that receives an ARRAY value's columns beside its count_tail (audit-p3-n-mixbayes R1-A)
    var datetime_word: Int     # -1, or the word set to 1 by a DATETIMES value (audit-p3-n-prophet X3: datetime changepoints)
    # lane w560-array-params (THE ARRAY'S SHAPE AND ELEMENT TYPE, with a count_tail pack only; core/member_schema.mojo
    # `_array_pack`): -1, or the word that receives an array value's RANK, its extents (axis 0 first) appended to the
    # tail right after its elements (the tail is count + rank words); a row with it takes an array of ANY rank (the
    # member reads the shape), one without refuses a rank above 2 (`_rank_refused`)
    var rank_word: Int
    # -1, or the word that receives an array value's ELEMENT TYPE (MOJOLEARN_DTYPE_*: `schema_value_dtype`); with it an
    # integer-typed array's tail words are its elements' int64 BITS (exact past 2**53), a float one's their float64
    var dtype_word: Int
    # the words refusing an array of rank above 2 on a row without rank_word ({ndim} its rank); "" the core's words
    var rank_text: String
    # (audit w560a; JSON "flat_matrix": true) a count_tail row without cols_word / rank_word whose member reads an
    # n x m array from the flat tail, its columns known otherwise (a forecaster's holidays (n_obs, n_holidays), a
    # copula's k_dim x k_dim corr); any other such row refuses an n x m array with n > 1 and m > 1 in words
    # (core/member_schema.mojo `_matrix_refused`), where it was read flat before. GEN writes `pJ.flat_matrix = True`
    var flat_matrix: Bool
    var dict_text_keys: Bool   # C5: dict_keys "text" (else "labels")
    var required: Bool         # C7: no default; refused at construction when not given
    # lane leftovers-a (rt-classical X): a FUNCTION param before "*" in its Python signature (generator
    # gen_function_schema.py `params_lines`): a missing required one is a missing POSITIONAL argument
    var positional: Bool
    # lane w10-glcm: a METHOD keyword after "*" in its Python signature (schema "keyword_only": true, generator
    # gen_member_schema.py): a missing required one is a missing KEYWORD-ONLY argument (OrderedRMSE.fit's permutation)
    var keyword_only: Bool
    var python_pending: Bool   # C8
    var c_refuse_default_text: String  # C27: the C path refuses a value whose reading differs from the default's
    var rows_text: String      # C36: an int above X's rows ({n_samples})
    var fitted_rows_text: String  # C36: an int above the fitted rows ({n_samples_fit}), call stage
    var width_text: String     # C36: an ARRAY whose columns are not X's ({array_cols} {n_features})
    var ndim_text: String      # an ARRAY given as a vector (cols 0) where Python admits 2-D only (audit-p3-m-xnb SN2)
    var fit_only: Bool         # read by Python's fit only: not checked at a partial_fit's stages (audit-p3-m-xdec S1)
    # M-NBR SN5 (lane W1C-CORE): a CALL-stage param's methods, as (op, query) PAIRS (query -1 none): its refusal is
    # raised by a call of one of them only (NearestNeighbors' radius by radius_neighbors); empty: every non-fit call
    var call_ops: List[Int]
    var index2: Int            # C17: WORD_AND_BITS' second word (-1 none)
    var low_bits: Int          # C17: an int masked to its low n bits before packing (0 none)
    var none_flag_word: Int    # 0.8: -1, or the word that is 1 when the value is not None (else none_flag_value)
    var none_flag_value: Float64
    var none_flag_bit: Int     # 0.8: -1, or a bit OR-ed (2^b) into none_flag_word instead of writing it
    var fresh_word: Int        # 0.8: -1, or the word that is 1 when the value is None (a fresh seed per fit)
    var packs2: List[Int]      # 0.8: a second SPLIT32 word pair for the same value (-1 none)
    var elem_low: Float64      # C34: element_range
    var elem_high: Float64
    var has_elem_range: Bool
    var elem_nondecreasing: Bool
    var elem_text: String
    var elem_text_no_repr: String
    var refuse_falsy: Bool     # refuse_if "falsy" (SCHEMA_REFUSE_UNLESS_DEFAULT)
    var refuse_differs: Bool   # refuse_if "differs_from_default"
    # ---- after the spec (lane AUDIT-READER, the reader side of afam1-e2's A1-A15; spec C38-C44)
    var also_word: List[Int]   # C39 pack_also: word also_word[k] gets the value too, while cond also_cond[k] holds
    var also_cond: List[Int]   #     (-1 always): Python's int() of it (also_int[k]) or its truth 1 / 0
    var also_int: List[Bool]
    var refuse_first: List[Bool]  # C40: refuse_when entry k is checked BEFORE the kind texts (default: after them)
    var req_param: Int         # C34 requires_range (C44: its own fields, not a refuse_when): -1, or the NUMBERS param
    var req_low: Float64       #     whose every element must be inside the OPEN range (req_low, req_high), and
    var req_high: Float64      #     strictly increasing with req_increasing, while this param is truthy; else req_text
    var req_increasing: Bool
    var req_text: String
    # (w470, 2026-12-17: `alias_fixed`, a param an ALIAS fixed, went with its only users HostStandardScaler and
    # HostMinMaxScaler: one name per feature; an alias now fixes nothing, tools/ops/gen_member_schema.py resolve_aliases)
    # sfix-gbdt (applied by SFIX-CORE): "hook_default": the hook also runs, validating, when the parameter is NOT given
    # (a cross-parameter validator that Python's constructor / fit runs over every value: GBDT's gbdt_learner_hook)
    var hook_default: Bool
    # ---- lane R1 READER-3: the nested-estimator readings of C_LIBRARY_PASS3_SPEC.md 3.3 (C46-C51); every field
    # empty / False / -1 for every other reading (an empty List allocates nothing)
    var est_roles: List[Int]   # "roles": the SCHEMA_ESTIMATOR_* a nested estimator may have (empty: any)
    var est_role_text: String  #   its refusal ({repr} the value, {nested} the nested class, {role} its role word);
                               #   "": the reader's own words
    var est_needs: List[String]  # "needs": capability names the nested estimator must have (`schema_need_mask`)
    var est_need_texts: List[String]  # one refusal text per need ("": the reader's own words), same placeholders
    var est_default_name: String  # "default_estimator": the class used for None ("" none: None stays None) and
    var est_default_keys: List[String]  # its named values (the META admission makes that state: lane E0)
    var est_default_values: List[SchemaValue]
    var est_prefit: Bool       # "fitted": "prefit": the META copies the nested FITTED blocks (default "clone")
    var est_prefit_when: Int   # "prefit_when": a cond index under which it is prefit (-1 none; cv == 'prefit')
    var est_named: Bool        # estimator_list "named": a list of (name, estimator) pairs
    var est_allow_drop: Bool   # estimator_list "allow" has "drop"
    var est_allow_passthrough: Bool  # ... has "passthrough"
    var grid_distributions: Bool  # param_grid "distributions": param_distributions (RandomizedSearchCV)
    var scorer_multi: Bool     # scorer "multi": several scorers (a list of names, a dict name -> scorer)
    # ---- lane wire-core (2026-12-07, interface version 13; docs/plans/WIRE_WAVE1_CONTRACT.md A4; grammar C52-C58)
    var tensor_list: Bool      # C52 "list": true: a tensor param takes several ids (a TENSORS / INTEGERS value)
    var tensor_scalar_list: Bool  # C52 "scalar_as_list": "all" with "list": one id (an INT) reads as a one-id list
    var est_fitted: Int        # C53: SCHEMA_FITTED_CLONE 0 (default), _PREFIT 1, _BORROW 2, _KEEP 3
    var path: Int              # C58: SCHEMA_PATH_NONE 0, _READ 1, _WRITE 2, _DIR 3 (a TEXT the core opens)
    var takes_bytes: Bool      # the param reads a BYTES value (SCHEMA_VALUE_BYTES: lm1's token bytes)
    # lane w8-core (schema "one_text": true): ONE str only; a TEXTS value (a list / tuple of str, decoded as a TEXT whose
    # `texts` holds the items) is refused in the param's tuple kind words (core/member_schema.mojo `_kind_phase`)
    var one_text: Bool
    # lane w4-core-owed (THE SETTABLE ATTRIBUTE, schema "settable": true): set_params of only such params sets the
    # attribute of the same name on the LIVE state (core/member_host_params.mojo `_set_live`: its block exported, the
    # word written, imported back with MEMBER_IMPORT_SET; the member checks it in its words), never a state made again:
    # Python's attribute assignment (CausalLM.max_positions = 3, TransformerState.batch_size = 2)
    var settable: Bool
    var state_word: Int        # nn3 "pack": {"state_words": k}: words k..k+4 of a nested state (-1 none)
    # lack-b3 W-SRC (lane wire-core2; GEN's `pK.handle_option = k`, pack "word_bits_option"): a FIT keyword of type
    # estimator (a BatchSource's `source`) writes the given state's C handle as its int64 BITS into option word k
    # (0 for None) and packs nothing else; -1 none
    var handle_option: Int
    var delivered_by: Int     # SCHEMA_NAMED_ARRAYS: the method index whose array block carries the dict (-1)
    var est_family: Int        # C53 "family": the member family a borrowed / kept state must have (-1 any)
    var est_kinds: List[String]  # C53 "kinds": the classes it may be (empty: any of the family)
    # lane LM2 (2) (c), lane wire-core: "keep": false: the state's record does not keep this param's value once it is
    # packed (the byte LM's parameters array: n_total float64 for the state's life, 1.3 GB at 162M); True: kept
    var keep_value: Bool
    # ---- lane core-params W1 (applied by lane wire5-core, interface version 14; docs/plans/WIRE_MOVE_CONTRACT.md A4):
    # "json_text": true: a structured value (TREE / TEXTS / DICT / NUMBERS / INTEGERS / scalar) given to this param is
    # made its JSON text by the core (core/member_param_tree.mojo `member_param_json_texts`), estimator and function
    # params alike; GEN writes `pJ.json_text = True`
    var json_text: Bool
    # lane adapters-thin (row 6): "tree_structure": true: a TREE value given to this ignored text param is made the
    # structure text of the value by the core (core/member_param_tree.mojo `tree_digest_structure`: digest(value));
    # GEN writes `pJ.tree_structure = True`
    var tree_structure: Bool
    # lane adapters-thin (rows 25, 26; capi MOJOLEARN_VALUE_UNTYPED): the int / float words of the stated value type for an
    # untyped double (1 an int and no float, 2 both, 0 no int); -1 (the default): derived from kind_texts (INT / FLOAT
    # taken); GEN writes `pJ.untyped_rule = <n>` only where the stated type says otherwise
    var untyped_rule: Int
    # lane core-forms (B5; capi MOJOLEARN_VALUE_UNTYPED on a STRIDED NUMBERS or a TEXT value; was R `.ml_values`, MATLAB
    # `ml_value_of` / `ml_type_has`, Julia `_pack!`, Lean `ml_pack_values`, each choosing a kind from the manifest's value
    # type): the stated value type's container words, SCHEMA_UNTYPED_* bits (array, list, tuple, integers, bools_mask,
    # texts, str); 0 none. Read by core/member_untyped.mojo `untyped_resolve` for an untyped container. GEN writes
    # `pJ.untyped_parts = <bits>` where any is set. Lane core-asks (item 2): also bytes, dict and the two name words
    # (callable_by_name, type_as_name), SCHEMA_UNTYPED_BYTES .. _DICT
    var untyped_parts: Int
    # "python_dict_lift": the class a dict given here is lifted to (torch's param groups -> "ParamGroup"; core
    # member_host_lift_groups), "" none; GEN writes `pJ.dict_lift = String("<Class>")`
    var dict_lift: String
    # lane wiring-core (no adapter shifts an index): the param's values are 0-based positions ("positions": true); a
    # 1-based state's get_param answers them in its index base (the C library adds it), the given ones carry
    # MOJOLEARN_VALUE_BASE1
    var positions: Bool
    # lane thin7-core (item 1 (h); was Julia's NUMBERS tuple-vs-list by the manifest type and R's): a numbers value of
    # this param is a TUPLE in the languages that tell the two apart (its stated value type is a tuple); else a list.
    # Answered by capi mojolearn_estimator_get_param_shape. GEN: the param's "value" text starting with "tuple"
    var numbers_tuple: Bool
    # (2026-12-16, w408a; the orchestrator's decision) "positions_text": the words refusing a TEXT value of a positions
    # param from a 1-based caller, whose text form counts from 0 by its own format (GBDT's interaction_constraints:
    # XGBoost's '[[0, 1], [2, 3]]'), so it is read neither way silently; a 0-based caller's text is taken as before.
    # "" when the param has no such text form. GEN writes `pJ.positions_text = String(<text>)`
    var positions_text: String
    # (2026-12-16, w408a) "positions_keys": a DICT value with numeric keys holds feature POSITIONS as its keys and
    # values beside them (GBDT's monotone_constraints {column: sign}); its other forms (a list of signs by place) hold no
    # position. Only the keys follow the caller's index base: taken off a 1-based caller's keys once, given back by
    # get_params (capi `_position_keys_from_base`). GEN writes `pJ.positions_keys = True`
    var positions_keys: Bool

    def __init__(out self, var name: String, reads: Int):
        self.name = name^
        self.reads = reads
        self.default_value = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        self.kind_texts = List[String](length=SCHEMA_VALUE_KINDS, fill=String(""))
        self.pack = SCHEMA_PACK_NONE
        self.index = 0
        self.truncate = False
        self.nan_refused = False
        self.none_number = 0.0
        self.has_low = False
        self.low = 0.0
        self.low_inclusive = True
        self.low_text = String("")
        self.has_high = False
        self.high = 0.0
        self.high_inclusive = True
        self.high_text = String("")
        self.spellings = List[String]()
        self.codes = List[Float64]()
        self.fast_spellings = List[String]()
        self.fast_codes = List[Float64]()
        self.refused = List[String]()
        self.refused_texts = List[String]()
        self.enum_text = String("")
        self.refuse_truthy = False
        self.refuse_text = String("")
        self.requires = String("")
        self.requires_text = String("")
        self.stage = SCHEMA_STAGE_FIT
        self.c_refused = List[String]()
        self.c_refused_texts = List[String]()
        self.length = 0
        self.length_text = String("")
        self.finite32_text = String("")
        self.increasing32_text = String("")
        self.round32 = False
        self.count_text = String("")
        self.range_after = -1
        self.text_read = 0
        self.text_parsed_text = String("")
        self.whole_text = String("")
        self.seq_element = 0
        self.seq_length = -1
        self.seq_length_text = String("")
        self.seq_element_text = String("")
        self.seq_then = 0
        self.finite_text = String("")
        self.nan_text = String("")
        self.float32_finite_text = String("")
        self.subnormal32_text = String("")
        self.integral_only = False
        self.excluded = List[Float64]()
        self.excluded_text = String("")
        self.has_clamp = False
        self.clamp_min = 0.0
        self.relax_cond = -1
        self.relax_floor = 0.0
        self.relax_inclusive = False
        self.fold = 0
        self.text_of_any = False
        self.int_code = False
        self.has_min_code = False
        self.min_code = 0.0
        self.min_code_text = String("")
        self.truthy_otherwise = False
        self.has_unknown_code = False
        self.unknown_code = 0.0
        self.falsy_as = 0
        self.none_from = -1
        self.value_stage = -1
        self.truncate_stage = -1
        self.truncate_after = -1
        self.read_when = -1
        self.unread_text = String("")
        self.range_when = -1
        self.gates = List[SchemaGate]()
        self.refuse_conds = List[Int]()
        self.refuse_cond_texts = List[String]()
        self.forms = List[SchemaForm]()
        self.hook = 0
        self.length_rule = 0
        self.nonnegative_text = String("")
        self.sum_one_text = String("")
        self.empty_text = String("")
        self.element_text = String("")
        self.element_type_text = String("")
        self.item_text = String("")
        self.undefined_any = False
        self.tuple_items = 0
        self.list_one_text = String("")
        self.has_element_min = False
        self.element_min = 0.0
        self.element_min_inclusive = True
        self.element_min_text = String("")
        self.scalar_as_list = 0
        self.scalar_from_size1 = False
        self.also_stage = -1
        self.cols_word = -1
        self.datetime_word = -1
        self.rank_word = -1
        self.dtype_word = -1
        self.rank_text = String("")
        self.flat_matrix = False
        self.dict_text_keys = False
        self.required = False
        self.positional = False
        self.keyword_only = False
        self.python_pending = False
        self.c_refuse_default_text = String("")
        self.rows_text = String("")
        self.fitted_rows_text = String("")
        self.width_text = String("")
        self.ndim_text = String("")
        self.fit_only = False
        self.call_ops = List[Int]()
        self.index2 = -1
        self.low_bits = 0
        self.none_flag_word = -1
        self.none_flag_value = 0.0
        self.none_flag_bit = -1
        self.fresh_word = -1
        self.packs2 = List[Int]()
        self.elem_low = 0.0
        self.elem_high = 0.0
        self.has_elem_range = False
        self.elem_nondecreasing = False
        self.elem_text = String("")
        self.elem_text_no_repr = String("")
        self.refuse_falsy = False
        self.refuse_differs = False
        self.also_word = List[Int]()
        self.also_cond = List[Int]()
        self.also_int = List[Bool]()
        self.refuse_first = List[Bool]()
        self.req_param = -1
        self.req_low = 0.0
        self.req_high = 0.0
        self.req_increasing = False
        self.req_text = String("")
        self.hook_default = False
        self.est_roles = List[Int]()
        self.est_role_text = String("")
        self.est_needs = List[String]()
        self.est_need_texts = List[String]()
        self.est_default_name = String("")
        self.est_default_keys = List[String]()
        self.est_default_values = List[SchemaValue]()
        self.est_prefit = False
        self.est_prefit_when = -1
        self.est_named = False
        self.est_allow_drop = False
        self.est_allow_passthrough = False
        self.grid_distributions = False
        self.scorer_multi = False
        self.tensor_list = False
        self.tensor_scalar_list = False
        self.est_fitted = SCHEMA_FITTED_CLONE
        self.path = SCHEMA_PATH_NONE
        self.takes_bytes = False
        self.one_text = False
        self.settable = False
        self.state_word = -1
        self.handle_option = -1
        self.delivered_by = -1
        self.est_family = -1
        self.est_kinds = List[String]()
        self.keep_value = True
        self.json_text = False
        self.tree_structure = False
        self.untyped_rule = -1
        self.untyped_parts = 0
        self.dict_lift = String("")
        self.positions = False
        self.numbers_tuple = False
        self.positions_text = String("")
        self.positions_keys = False

    def __init__(out self, var name: String, reads: Int, stage: Int, value_stage: Int):
        """A param with its stages (lane schema-compact: the generated tables write every param's stage and
        value_stage, so they come with the constructor instead of two lines per param)."""
        self = Self(name^, reads)
        self.stage = stage
        self.value_stage = value_stage


# THE KIND-TEXT ROW (lane schema-compact, 2026-12-10). The generated tables (tools/ops/gen_member_schema.py `Texts`)
# keep ONE pool of distinct texts (`_T<n>`) and write a param's kind texts as one call of `schema_kind_texts`. A pool
# entry may hold the two slots below, filled here with the param's own name and its estimator's (or function's) name;
# the generator proves, for every text, that this fill gives back the old text byte for byte (`Texts.prove`). Called
# while a table entry is BUILT (once per estimator per binary, core/member_schema_cache.mojo; once per function,
# core/function_route.mojo `function_plan_at`), never per call or per row.
comptime SCHEMA_PARAM_SLOT = "{@P}"
comptime SCHEMA_OWNER_SLOT = "{@E}"


def schema_kind_text_fill(mut p: SchemaParam, owner: String, k: Int, var s: String):
    """Kind text `k` of `p` (0 .. SCHEMA_VALUE_KINDS - 1: the caller's loop) from its pool entry `s` ("": none, the
    list keeps its ""), the slots filled. THE ONE BODY of the fill: the packed tables' decoder
    (core/member_schema_decode.mojo, lane w55-schema-tables: a pool entry read from a packed row) and
    `schema_kind_texts` below (a pool entry that is a string constant) both call it."""
    if s.byte_length() == 0:
        return
    if SCHEMA_PARAM_SLOT in s or SCHEMA_OWNER_SLOT in s:
        s = s.replace(SCHEMA_OWNER_SLOT, owner).replace(SCHEMA_PARAM_SLOT, p.name)
    p.kind_texts[k] = s^


@always_inline
def _schema_kind_text(mut p: SchemaParam, owner: String, k: Int, text: StaticString):
    """Kind text `k` of `p` from its pool entry ("": none, the list keeps its "")."""
    # (audit schema-compact: the tests run on a String, the form with precedent in the tree, member_host_surface.mojo
    # `"..." in text`; `in` / `byte_length` on a StaticString had none. The String is the one the old line made.)
    schema_kind_text_fill(p, owner, k, String(text))


@no_inline
def schema_kind_texts(mut p: SchemaParam, owner: String, t0: StaticString, t1: StaticString, t2: StaticString,
                      t3: StaticString, t4: StaticString, t5: StaticString, t6: StaticString, t7: StaticString,
                      t8: StaticString, t9: StaticString):
    """The SCHEMA_VALUE_KINDS (10) kind texts of `p` in SCHEMA_VALUE_* order ("": no text); `owner` the estimator's
    (or function's) name the `{@E}` slot stands for, `p.name` the `{@P}` slot's (module note above)."""
    _schema_kind_text(p, owner, 0, t0)
    _schema_kind_text(p, owner, 1, t1)
    _schema_kind_text(p, owner, 2, t2)
    _schema_kind_text(p, owner, 3, t3)
    _schema_kind_text(p, owner, 4, t4)
    _schema_kind_text(p, owner, 5, t5)
    _schema_kind_text(p, owner, 6, t6)
    _schema_kind_text(p, owner, 7, t7)
    _schema_kind_text(p, owner, 8, t8)
    _schema_kind_text(p, owner, 9, t9)


struct SchemaCheck(Copyable, Movable):
    """The CHECK-ONLY part of a parameter a union form (SchemaForm.check) or a "when" entry (SchemaGate.check)
    carries: its kind texts, None text (kind_texts[NONE]), range and number checks. Its fields have the NAMES of
    SchemaParam's (`f.check.has_low = True` reads the same as on a param); `SchemaCheck(p)` copies a SchemaParam's
    check fields (an EXPLICIT constructor: lane AUDIT-READER removed the `@implicit` form, which nothing in the tree
    compiled before, and the generator assigns the fields one by one). (Not a SchemaParam itself: a SchemaParam
    holds its forms and gates, and a struct may not hold itself.)"""
    var kind_texts: List[String]
    var truncate: Bool
    var nan_refused: Bool
    var has_low: Bool
    var low: Float64
    var low_inclusive: Bool
    var low_text: String
    var has_high: Bool
    var high: Float64
    var high_inclusive: Bool
    var high_text: String
    var finite_text: String
    var nan_text: String
    var integral_only: Bool
    var whole_text: String
    var excluded: List[Float64]
    var excluded_text: String

    def __init__(out self):
        self.kind_texts = List[String](length=SCHEMA_VALUE_KINDS, fill=String(""))
        self.truncate = False
        self.nan_refused = False
        self.has_low = False
        self.low = 0.0
        self.low_inclusive = True
        self.low_text = String("")
        self.has_high = False
        self.high = 0.0
        self.high_inclusive = True
        self.high_text = String("")
        self.finite_text = String("")
        self.nan_text = String("")
        self.integral_only = False
        self.whole_text = String("")
        self.excluded = List[Float64]()
        self.excluded_text = String("")

    def __init__(out self, p: SchemaParam):
        self.kind_texts = p.kind_texts.copy()
        self.truncate = p.truncate
        self.nan_refused = p.nan_refused
        self.has_low = p.has_low
        self.low = p.low
        self.low_inclusive = p.low_inclusive
        self.low_text = p.low_text.copy()
        self.has_high = p.has_high
        self.high = p.high
        self.high_inclusive = p.high_inclusive
        self.high_text = p.high_text.copy()
        self.finite_text = p.finite_text.copy()
        self.nan_text = p.nan_text.copy()
        self.integral_only = p.integral_only
        self.whole_text = p.whole_text.copy()
        self.excluded = p.excluded.copy()
        self.excluded_text = p.excluded_text.copy()


struct SchemaCond(Copyable, Movable):
    """One condition node (C10): `op` SCHEMA_COND_*, `param` the tested parameter's index (-1 none: ALL / ANY /
    INPUT_Y), `other` the *_PARAM test's second parameter, `texts` (IN / NOT_IN), `numbers` (CODES / NOT_CODES, the
    number of EQUALS ... GE), `children` (ALL / ANY: indexes into the estimator's `conds`)."""
    var op: Int
    var param: Int
    var other: Int
    var texts: List[String]
    var numbers: List[Float64]
    var children: List[Int]

    def __init__(out self):
        self.op = SCHEMA_COND_ALL
        self.param = -1
        self.other = -1
        self.texts = List[String]()
        self.numbers = List[Float64]()
        self.children = List[Int]()

    def __init__(out self, op: Int, param: Int):
        self.op = op
        self.param = param
        self.other = -1
        self.texts = List[String]()
        self.numbers = List[Float64]()
        self.children = List[Int]()

    def __init__(out self, op: Int, param: Int, other: Int):
        self.op = op
        self.param = param
        self.other = other
        self.texts = List[String]()
        self.numbers = List[Float64]()
        self.children = List[Int]()


struct SchemaForm(Copyable, Movable):
    """One form of a union (C15): what it accepts, its spellings and their codes (ACCEPT_SPELLING), its own range
    (`check`, when `has_check`), the words it writes (`word_index[k]` gets SCHEMA_FORM_WORD_* `word_what[k]`, a
    constant `word_const[k]`), a refusal `text` (an accepted value this form refuses), and a per-spelling fit flag."""
    var accept: Int
    var spellings: List[String]
    var codes: List[Float64]
    var enum_text: String
    var check: SchemaCheck
    var has_check: Bool
    var word_index: List[Int]
    var word_what: List[Int]
    var word_const: List[Float64]
    var text: String
    var fit_flag: Int
    # parity-large-c (G15 leftover): an ARRAY form that takes a vector only refuses a 2-D array (cols > 0) with this
    # text before it packs anything ("" = any rank); NearestCentroid priors' 'mojolearn: priors must be 1-D, got
    # {ndim}-D' (origin/main providers/python/member_xneighbors_boundary_door.mojo:644 `nc_check_priors_ndim`)
    var vector_text: String

    def __init__(out self):
        self.accept = SCHEMA_ACCEPT_NONE
        self.spellings = List[String]()
        self.codes = List[Float64]()
        self.enum_text = String("")
        self.check = SchemaCheck()
        self.has_check = False
        self.word_index = List[Int]()
        self.word_what = List[Int]()
        self.word_const = List[Float64]()
        self.text = String("")
        self.fit_flag = 0
        self.vector_text = String("")

    def __init__(out self, accept: Int):
        self.accept = accept
        self.spellings = List[String]()
        self.codes = List[Float64]()
        self.enum_text = String("")
        self.check = SchemaCheck()
        self.has_check = False
        self.word_index = List[Int]()
        self.word_what = List[Int]()
        self.word_const = List[Float64]()
        self.text = String("")
        self.fit_flag = 0
        self.vector_text = String("")


struct SchemaGate(Copyable, Movable):
    """One "when" entry (C10): when cond `cond` holds, the `check` (range / nan / kind texts / None text) applies,
    the words `words_index[k]` = `words_value[k]` are packed after the param's own pack, and a nonempty `text`
    refuses."""
    var cond: Int
    var check: SchemaCheck
    var words_index: List[Int]
    var words_value: List[Float64]
    var text: String

    def __init__(out self):
        self.cond = -1
        self.check = SchemaCheck()
        self.words_index = List[Int]()
        self.words_value = List[Float64]()
        self.text = String("")

    def __init__(out self, cond: Int):
        self.cond = cond
        self.check = SchemaCheck()
        self.words_index = List[Int]()
        self.words_value = List[Float64]()
        self.text = String("")


#: lane thin2-core (row 23; SchemaMethod.x_vector): the form a method gives a rank-1 X
comptime METHOD_X_VECTOR_ROW = 1
comptime METHOD_X_VECTOR_COLUMN = 2
#: lane thin4-core (D1 a; was python_capi `_lead_rows` / `_flat_column` and `_shape_of` / `_in_shape`): an X of ANY
#: rank (..., d) taken as its (prod(leading), d) rows ("x_lead_rows": LayerNorm, Generator.dropout), or as its values in
#: one column (size, 1) ("x_any_rank": VariogramModel's lags); the answer in X's shape (capi `_x_answer_extents`)
comptime METHOD_X_LEAD_ROWS = 3
comptime METHOD_X_ANY_RANK = 4
#: lane thin7-core (item 1 X4; was python_capi `_x_in`'s reshape and MATLAB's rank-4 refusal / reorder): a CNN method's
#: images (n, c, h, w) ("x_rank4", MOJOLEARN_INPUT_X4) taken as n rows of c * h * w C-order columns (core/admission_array
#: .mojo's rows / cols of a rank-4 descriptor, converted once to C order when it is not); a rank-2 X as it is. The C
#: root's `_strided_in` admits rank 4 for it (capi; FOR dev-cpu-audit in thin7-core-RESULT.md)
comptime METHOD_X_IMAGES = 5
#: lane fix-convc-audit (THE FIELD FORM; was the old package's spherical transforms, bindings/mojolearn/fft.py: Python's
#: field is X's TRAILING k axes, its leading axes the batch): "x_field_axes": k (2 a scalar field (nlat, nlon) /
#: (lmax, mmax), 3 a vector one (2, ., .)) on a method whose X is real (FIELD2 / FIELD3) or complex (_COMPLEX: a REAL
#: X given for it carries one more trailing axis, its (re, im) pairs). An X of rank 2 .. 8 is taken as its
#: (prod(leading), prod(trailing)) rows (capi `_x_form_rows`), the answer's rows axis given back as X's leading axes
#: (capi `_x_answer_result`); a rank-2 X (and the dense C form, rows x cols) is the plain matrix: the member reads its
#: rows as fields, or a matrix whose rows hold ONE field together as that field (x_fft/sht_member.mojo `batch_of`)
comptime METHOD_X_FIELD2 = 6
comptime METHOD_X_FIELD3 = 7
comptime METHOD_X_FIELD2_COMPLEX = 8
comptime METHOD_X_FIELD3_COMPLEX = 9
#: lane fix-round2b: the bit of a record's presented-form word (core/member_host_door.mojo `_made_record`, read by
#: core/member_present_entry.mojo) that marks a field-form method: its output is presented as a RESULT (the sizing
#: entries take no keywords, and its dtype follows pairs=True and its shape X's leading axes)
comptime PRESENT_WORD_FIELD_SHIFT = 60


@always_inline
def method_x_field_axes(x_vector: Int, real_x: Bool) -> Int:
    """The trailing axes one field of X spans under the field form `x_vector` (0: not a field form). Two compares."""
    if x_vector < METHOD_X_FIELD2 or x_vector > METHOD_X_FIELD3_COMPLEX:
        return 0
    var k = 2 if (x_vector == METHOD_X_FIELD2 or x_vector == METHOD_X_FIELD2_COMPLEX) else 3
    if x_vector >= METHOD_X_FIELD2_COMPLEX and real_x:
        k += 1  # the (re, im) pairs' axis of 2
    return k


struct SchemaMethod(Copyable, Movable):
    """One public method: its member operation (MEMBER_OP_*), the operation whose training-row output a fit also
    writes (`fit_output`, 0 none), its inputs (SCHEMA_INPUT_* mask), its output form (SCHEMA_OUTPUT_*), dtype
    (MEMBER_F32 ... ; -1 for SCHEMA_OUTPUT_SELF) and role (SCHEMA_ROLE_*). `params`: its KEYWORD parameters
    (RandomForest's `fit(..., feature_importances=False)`; lane CORE-ADMIT), read and checked as a constructor's
    (stage, kind texts, reading) and packed into `options` option words (SCHEMA_PACK_WORD into them), which a fit
    hands the member with MEMBER_FIT_OPTIONS (core/member_host_door.mojo `member_host_fit` of a state made by name)."""
    var name: String
    #: the arguments the method takes by position, in its reference's order (tools/ops/gen_member_schema.py
    #: `member_signature_text`): what a Session's call of it is bound by (lane w897), and after "|" the flags that select
    #: another method of the class (lane w907)
    var signature: String
    var op: Int
    var fit_output: Int
    var inputs: Int
    var output: Int
    var output_dtype: Int
    var role: Int
    var params: List[SchemaParam]
    var options: Int
    var query: Int             # C24: -1 none; else the op runs with MEMBER_FAMILY_QUERY and call.block = query
    var score: Int             # C25: SCHEMA_SCORE_*
    var c_pending: String      # C27: the C path refuses this method in these words ("" served)
    # ---- lane R1 READER-3 (C_LIBRARY_PASS3_SPEC.md 2.2 `available_when`, 2.6 several outputs)
    var available_when: Int    # a cond index of the estimator: the method exists only while it holds (LOF's
                               # predict with novelty=True); -1 always. Evaluated ONCE at construction
    var available_text: String # its refusal when the cond does not hold (Python's AttributeError words)
    #: lane wiring-rows (parity-main G20 edge; JSON "available_kept": true): a method available at the fit stays
    #: available on that fitted state after set_params makes the cond false (AgglomerativeClustering's predict over the
    #: prediction rows a fit with prediction_data=True kept, as origin/main kept them); the next fit decides again
    var available_kept: Bool
    #: lane wiring-rows (parity-main G12 W7; JSON "rename_block": "FAMILY+<k>"): an export block of TEXT pairs (old
    #: name, new name) the member answers per state; a RESULT field named old, or old + "__" + a column, takes the new
    #: name (MCMC's get_samples / summary of a UserModel with param_names). -1: none
    var rename_block: Int
    # every output of the method when it has more than one, or one RESULT (output SCHEMA_OUTPUT_RESULT); empty: the
    # one output `output` / `output_dtype` (every method before ABI 9). Output 0 is written into the call's dst,
    # output 1 into its second dst (the member's `call.y`, the form its queries already write: kneighbors' indices,
    # GP's std); a RESULT output k is the member's export block `out_blocks[k]` after the call
    var out_names: List[String]
    var out_dtypes: List[Int]  # MEMBER_* (SCHEMA_DTYPE_TEXT for a text output)
    var out_ranks: List[Int]   # 0 scalar, 1 vector, 2 matrix
    var out_blocks: List[Int]  # a RESULT output's export block (-1: a dst output)
    # lane P3-W1B: how a QUERY method's output is sized before the call (mojolearn_member_outputs with the query's
    # flags): SCHEMA_SIZE_BASE (the same shape as the base operation's method: predict_log_proba as predict_proba),
    # SCHEMA_SIZE_SCALAR (one number), SCHEMA_SIZE_UNKNOWN (a shape the inputs do not give: refused in words, the
    # caller sizes it from the call's RESULT or the method waits for its member). Written by the generator for query
    # methods only; read once per sizing call
    var size_rule: Int
    # lane AUDIT-W1B: with SCHEMA_SIZE_BASE, the MEMBER_OP_* whose OUTPUTS sizes the query (the schema's "size_as":
    # NB / LDA / QDA predict_log_proba, of op PREDICT, sized as predict_proba); -1: the method's own op
    var size_op: Int
    # lane AUDIT-W1B: Python's TypeError for a fit called without its required y when the class INHERITS fit (Python
    # names the defining class: "_GLMBase.fit()", and its argument: 'Y' for _PLS); "" (every other method): the door
    # says "<Estimator>.<method>() missing 1 required positional argument: 'y'". Read only by a fit given no y
    var missing_y: String
    # (2026-12-16: `defined_in` deleted, the class that defined an inherited method, which named its keyword view:
    # "_Croston.predict() missing ...". Every refusal names the estimator the caller made:
    # core/member_schema_cache.mojo `schema_method_view`)
    # audit-p3-m-xdec S2: a method reading y with two outputs whose second the member writes into `call.weights` under
    # MEMBER_PAIRED (PLS transform's y_scores): the host door lends the second output there, not in `call.y`
    var second_in_weights: Bool
    # decision (a), the NAMES form (lane W1C-CORE): a method of op SCHEMA_OP_NAMES (get_feature_names_out) answered by
    # the core, no member call: `names_attribute` the attribute whose shape gives the count (axis `names_axis`: 0 rows,
    # 1 cols; a scalar attribute its value), `names_prefix` the names' prefix ("" the class name lower-cased)
    var names_attribute: Int
    var names_axis: Int
    var names_prefix: String
    # grammar C60 (lane sparse, C_LIBRARY_SPARSE_INPUT.md 2.4): the method's SPARSE RULE (SCHEMA_SPARSE_*; UNSET in a
    # table written before C60), the form a KERNEL member reads, the hook of a KERNEL_OR_DENSIFY rule, whether the
    # kernel needs strictly ascending columns per row (`sorted`: else the X is densified), and the output form
    var sparse_rule: Int
    var sparse_form: Int
    var sparse_hook: Int
    var sparse_sorted: Bool
    var sparse_output: Int
    # THE ONE names RULE (lane lack-b's field; lane wire-core folded lane lack-a's `names_rule` into it, FOLLOWUPS
    # "DUPLICATE MECHANISM"): core/member_names_rules.mojo NAMES_KIND_* (0 one-to-one, 1 prefixed (the default,
    # core/member_names.mojo), 2 masked (RFE and the selectors too), 5 spline, 3/4/6/7/8/12/13 lack-b2's) and
    # SCHEMA_NAMES_VOTING 9 / SCHEMA_NAMES_TREES_EMBEDDING 11 (lane lack-a's); the old package's
    # bindings/mojolearn/_feature_names.py numbers
    var names_kind: Int
    # lane lack-b2: the member EXPORT BLOCK a names rule reads in place of an attribute (-1: the attribute): the
    # selectors' support mask (SelectorMixin's `_get_support_mask`, x_prep/select_member.mojo SELECT_BLOCK_SUPPORT),
    # which Python keeps as no public attribute
    var names_block: Int
    # lane lack-b2: the NEW word a names rule reads (-1: none): the count of a PREFIXED rule taken from a parameter
    # (PolynomialCountSketch's n_components, SparseCoder's dictionary rows: its matrix header's rows word),
    # AdditiveChi2Sampler's sample_steps; `names_unfitted`: Python answers before any fit (SparseCoder: stateless)
    var names_word: Int
    var names_unfitted: Bool
    # leftovers2 (audit-lack W-A): Python's names never read input_features (KernelPCA's `_kpca_names`,
    # SkewedChi2Sampler's `_prefixed`: bindings/neighbors_feature_names_pyapi_door.mojo:167-170), so no length check
    var names_ignores_input: Bool
    # ---- lane wire-core (2026-12-07, interface version 13; docs/plans/WIRE_WAVE1_CONTRACT.md A4; grammar C54, C55,
    # C59). Empty / False / -1 for every method that has none: today's meaning everywhere.
    var admit: Bool            # C59: the reader's finals and the array / dst blocks go to the member as they are
    var arrays: List[SchemaArray]  # C54: the method's array block, in its declared order (a variadic list last)
    var arrays_named: Bool     # C54 "named": true: the caller names the arrays (state_dict names)
    var arrays_unknown_text: String  # the refusal of an unknown array name ("" the reader's own words)
    var out_kinds: List[Int]   # C55: SCHEMA_OUT_* per output (empty: every output SCHEMA_OUT_DST)
    var out_state_index: List[Int]  # the schema estimator a STATE output makes (-1 otherwise)
    var out_holds: List[Int]   # SCHEMA_HOLDS_SELF bits of a STATE output
    var out_hold_params: List[String]  # the estimator params whose states it holds, joined by "," ("" none)
    # C55 "when" (contract B5 5 / 12): the METHOD KEYWORD index whose truthy final makes the output exist; -2 - index
    # when its FALSY final does (nn-scvi W7: SCVI.get_elbo's scalar under return_mean, its per-cell field otherwise:
    # one name twice); -1 always. An admit method's member writes (or not) each output itself. An ORDINARY method's
    # (kneighbors' and radius_neighbors' distances under return_distance) is read by the core on the call's keyword
    # finals (core/member_schema.mojo `schema_output_active`): the output gets no buffer and no RESULT field, and the
    # RESULT's "@present" marks it absent (core/member_host_door.mojo `member_present_mark`). Empty: every output always
    var out_when: List[Int]
    # lane nn3b W2 (lane wire-core2; GEN's `mK.out_absent_when_empty = <mask>`): bit k set: data output k is LEFT OUT
    # of the RESULT when its block is empty (rows * cols 0 or no data), as Python's state_dict omits an absent tensor
    var out_absent_when_empty: Int
    # lane lm3c (2) (wired by lane integ2): a STATE output's family when it is not the calling state's (CausalLM.blocks
    # makes NN_BLOCK states: its kind by `call.out_state_kind`); -1 the calling family. GEN writes one per output of a
    # method with C55 outputs (`mK.out_state_family.append(<family>)`); empty: every state output in the calling family
    var out_state_family: List[Int]
    # lane core-state (2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md row 31): the index (in `params`) of the call
    # param holding the SETTINGS a restore carries (a param with "settings": true: SCVI.set_state's init_params), which
    # the C library applies to the state by set_params BEFORE the call (core/member_construct_steps.mojo); -1 none. The
    # generator writes `mK.settings_param = <index>` (WIRING W-CS2)
    var settings_param: Int
    # lane core-labels-out (docs/plans/NOT_IN_CORE_2026-12-07.md rows 5-7): THE PRESENTED FORM of the method's outputs,
    # decided once in core so no adapter decides it. `out_roles[k]` output k's SCHEMA_ROLE_* (empty: output 0 has the
    # method's `role`, every other SCHEMA_ROLE_VALUES; GEN writes `mK.out_roles.append(<role>)` per output: the
    # MultiLabelBinarizer.inverse_transform "labels" field is class codes the core writes as the fit's labels).
    # `shape_form` the rank rule of a rows output (SCHEMA_SHAPE_FORM_*: "[n]" a vector, "[n,k]" a matrix, "[n,t]" a
    # vector or a matrix by the fit's y, "[n,t,f]" X's rank 3; GEN writes `mK.shape_form = <form>` from the output's
    # shape; UNSET for a table written before it: core/member_present.mojo answers a matrix unless one column)
    var out_roles: List[Int]
    var shape_form: Int
    # lane runtime-decisions (SCHEMA_SHAPE_FORM_STAGES; the schema's "stages": {"count": k} / {"param": name}): the
    # stage count of a staged output, fixed (`stages_count` > 0: a single tree's 1) or the value of construction param
    # `stages_param` (its index in e.params; -1 none). GEN writes them only for a method with "stages"
    var stages_count: Int
    var stages_param: Int
    # lane runtime-decisions (an output's "shape_block"; was python_capi `_shaped`): RESULT output `shape_output` is laid
    # out at the extents the member's export block `shape_block` holds (core/member_result.mojo
    # `member_result_shaped_by`; -1 none: one compare per RESULT call)
    var shape_output: Int
    var shape_block: Int
    # lane runtime-decisions (an output's "none_negative"; was python_capi `_ordered_answer`'s none_negative): bit k set:
    # RESULT output k, one integer element, is Python's None (a MEMBER_NONE field) when negative (a schedule's
    # total_steps -1). 0 none: one compare per RESULT call
    var out_none_negative: Int
    # audit runtime-decisions (was python_capi `_columns`; the schema's "input_names" {"X": [names]}): the names of X's
    # columns when the method takes X column by column (NonlinearMixedEffects.fit(ID, TIME, DV)), in order; empty
    # otherwise. Read only by core/member_call_forms.mojo `member_call_columns` for its refusal words
    var x_columns: List[String]
    # audit runtime-decisions (an output's "list_by": THE LIST-OF-ARRAYS RESULT FORM, core/member_result.mojo): RESULT
    # output `list_output` is answered as the list of its parts "<name>.<j>" (with "@nesting"), sized by the integers
    # export block `list_sizes_block` holds, by columns (or by rows: `list_by_rows`); -1 none: one compare per field
    var list_output: Int
    var list_sizes_block: Int
    var list_by_rows: Bool
    # lane adapters-thin (row 1; capi MOJOLEARN_CALL_FORM_LIST): the method's "split_by_attribute", the index in the
    # estimator's attributes of the fitted per-output counts (a multi-output classifier's n_classes_per_output_); -1
    # none. Not None: the fit has several outputs and the method answers ONE ARRAY PER OUTPUT (the list form), cut by
    # the core; GEN writes `mK.list_attribute = <index>`
    var list_attribute: Int
    # nested_result (lane adapters-thin, row 10): the separator of the method's RESULT field names ("__" for bayes'
    # summary) the core answers as dotted names ("a.b"), so every adapter reads them nested; "" none
    var nested_separator: String
    # lane thin2-core (THE PAIRS FORM, core/member_result.mojo `member_result_pairs`): the method's "pairs" (an
    # "iterated" window method: LeavePOut.split_window): its outputs are [first, first_ends, second, second_ends] and
    # its RESULT answers the LIST of (first, second) pairs; GEN writes `mK.fold_pairs = True`. False: one Bool test
    var fold_pairs: Bool
    # lane thin2-core (row 32; core/member_result.mojo `member_result_text_value`): bit k set: RESULT output k, U8 bytes
    # the schema marks "text" "utf8" / "json" (`out_text_string`: answered as ONE TEXT value, its trailing NULs dropped)
    # or "bool" (`out_text_bool`: the same bytes as MOJOLEARN_DTYPE_BOOL). 0 none: one compare per RESULT call
    var out_text_string: Int
    var out_text_bool: Int
    # lane thin2-core (row 23; capi `_strided_in`): a rank-1 X (a strided descriptor of rank 1) this method admits:
    # METHOD_X_VECTOR_ROW ("x_vector_row": one row of d values, the copulas' logpdf), METHOD_X_VECTOR_COLUMN
    # ("x_vector_column": n rows of one value, Cholesky.solve's B); 0 none (refused as every rank-1 X). Lane thin4-core:
    # METHOD_X_LEAD_ROWS / METHOD_X_ANY_RANK, an X of any rank (the strided descriptor's rank read by the core)
    var x_vector: Int
    # lane w10-python (the schema's method "keyword_sized"): the output's width or dtype follows the call's keywords
    # (ImportedTreeModel.predict(pred_leaf=True): int32 rows x trees, else float32 rows x outputs), which the keyword-free
    # sizing entries cannot answer: presented as PRESENT_CALL_KEYWORDS, as a field-form method is (a call with keywords
    # is sized by its keywords in a RESULT; one without writes the caller's dst as before)
    var keyword_sized: Bool
    # lane fix-convc-audit (THE FIELD FORM; the schema's method "field_block"): the member's export block holding ONE
    # FIELD's answer extents (Python's trailing output axes: a spherical transform's (lmax, mmax) / (2, nlat, nlon));
    # a RESULT answer of this method is laid out as (rows, *extents) with a last axis of 2 when it holds twice their
    # words (pairs=True), its rows axis dropped when X's rows held ONE field together (core/member_host_door.mojo
    # `member_host_call_result`). -1 none: one compare per RESULT call of a sized method
    var field_block: Int
    # lane thin3-core (row 31, THE RAGGED X; core/member_call_forms.mojo `member_call_ragged`): a "ragged" {"X": "y"}
    # method's item dtype (MEMBER_U8 4 for "x_dtype" U8, MEMBER_I64 3 for I64); its X may come as an ARRAY LIST (the
    # array block's entries named "X", one per item), joined by the core with y their lengths. 0 none: one compare
    var ragged_x: Int
    # lane core10 (item 4; thin8-g2 FOR core): "x_dtype" I64 on a method whose X is NOT ragged (a tokenizer's decode /
    # decode_bytes ids): X is int64 ids, so float64 / float32 / int32 whole values are cast once by the core
    # (core/member_call_forms.mojo `member_call_ids_x`), a non-whole one refused in words. False: one compare
    var x_ids: Bool
    # lane core12 (last-g2 FOR core 3; was Julia `_x_arg`, R `.check_x(table =)`, MATLAB Model.m `isfield(mi,
    # 'x_table')`): the method takes a TABLE X (MOJOLEARN_X_TABLE). False for a method whose X has a stated element type
    # ("x_dtype") or an admit method (the adapter plan's `x_table` rule, tools/ops/adapter_templates/plan.py): the core
    # refuses a table X there in words (capi `_x_table_refuse`). Read only for a call given a table X
    var x_table: Bool
    # lane core12 (last-py N1): the name of the method's PER-OUTPUT output (schema "per_output": one RESULT field per
    # program output, written by the member as "output<k>"), "" none: answered as the LIST "<name>" of "<name>.<k>"
    var per_output: String
    # lane thin4-core (D1 f; was python_capi `_ordered_answer`, the schedules' config()): the RESULT outputs the core
    # answers from what it was GIVEN, not from an export block (an output's "given": {"text": <the class's constant>}
    # or {"param": <a construction parameter's value as given, None when not given>}), at their place among the
    # outputs, so a dict answer is the fields in the core's order. Aligned lists, one entry per such output: its
    # output index, the parameter's name ("" a constant), the constant's text. Empty for every other method: a
    # RESULT call pays one length test
    var out_given_at: List[Int]
    var out_given_param: List[String]
    var out_given_text: List[String]
    # lane core-forms (B2; was Julia `_result_object`, R `.ml_result_object`, Go / C++ result_object records: one
    # attribute read per field after the call): the method answers Python's result object (STL.fit's DecomposeResult):
    # its class and the attributes it holds, read after the call by the core into the call's RESULT (capi
    # mojolearn_member_call_named; mojolearn_member_call_form answers MOJOLEARN_CALL_FORM_RESULT for it). Empty for every
    # other method. GEN: the method's "result_object" {"class", "attributes"}
    var result_object_class: String
    var result_object_attributes: List[String]
    # lane core-forms (T1; the triton audit's ask, behind-c-CORE-ENTRIES.md): every output ROW of this method is a
    # function of its own input row and the fitted state alone, so the answer for two X stacked is the two answers
    # stacked, bit for bit (a serving batch may join requests into one call). False unless the schema states it for
    # the algorithm (a wrong true gives wrong answers). GEN: the method's "rows_independent": true
    var rows_independent: Bool
    # lane w937a: a call of this method changes its estimator, so what a later call answers depends on it: a fit, a
    # method that answers its estimator, or one the schema says so of (load_state_dict's keys, train_step's loss, a
    # stream's draws). A Session's node of it takes the state over and answers it (autograd/member_node.mojo). GEN:
    # tools/ops/gen_member_schema.py `method_changes_state` ("changes_state" of the method, or of its name in the file)
    var changes_state: Bool
    # lane w1439 (lane w1438's "changes_state_when"): a call of this method changes its estimator UNDER ONE SETTING of the
    # estimator alone (IterativeImputer.transform draws on under sample_posterior): `changes_when_param` the construction
    # parameter ("" none: every method but such a one), `changes_when_not_in` the values of it that leave the estimator as
    # it was, each as its text (false / true, null, a whole number, a text as it is). `changes_state` stays False for
    # such a method. mojolearn_estimator_method answers MOJOLEARN_INPUT_CHANGES_STATE_WHEN for it and
    # mojolearn_estimator_method_output (index -2) the two; a Session reads the state's own setting once, at the node's
    # admission (autograd/member_node.mojo). GEN: the method's "changes_state_when" {"param", "not_in"}
    var changes_when_param: String
    var changes_when_not_in: List[String]
    # lane core-forms (B3; was Julia `_grid_candidate`, R / MATLAB / Lean the raw positions): a ParameterGrid /
    # ParameterSampler method whose RESULT answers each candidate as its VALUES (capi `_grid_candidate_values`), never
    # its positions: SCHEMA_GRID_CANDIDATES_ONE (__getitem__: one candidate's FIELDS), _LIST (__iter__: a LIST of
    # them), 0 none. GEN: the method's "grid_candidates": "one" / "list"
    var grid_candidates: Int
    # lane thin4-core (D1 f; was python_capi `_shaped`'s key): a method answered as the PAIR (first, {name: value})
    # (schema "answer_pair"; core/member_result.mojo `member_result_pair_dict`): the first output's name ("" none: one
    # length test per RESULT call) and the outputs of the dict, in its key order
    var pair_first: String
    var pair_dict: List[String]
    # lane thin4-core (D1 g; was python_capi `_Estimator._ragged_out`, schema "python_ragged_output"): the values output
    # cut by the per-row counts output into the list of their tuples (core/member_result.mojo `member_result_cut_by`);
    # "" none: one length test per RESULT call
    var cut_values: String
    var cut_counts: String
    # lane thin5-core (D3; was python_capi `_contain` / `.one` over a METHOD output): RESULT output `container_output`
    # answered as its tuple / list (`container_form` SCHEMA_CONTAINER_TUPLE / _LIST) of rank-0 items in
    # `container_types` (SCHEMA_ITEM_*, cycled; empty: as read), one container per row with `container_rows`
    # (core/member_container_result.mojo `member_result_container`; Session.shape, Session.learning_rates). -1 none:
    # one compare per RESULT call
    var container_output: Int
    var container_form: Int
    var container_types: List[Int]
    var container_rows: Bool
    # ---- lane core-params W1 (applied by lane wire5-core, interface version 14; WIRE_MOVE_CONTRACT.md A4): the call
    # forms the core decides (core/member_call_forms.mojo). Every list empty for a method without the schema key: a call
    # of it pays one length test.
    # "python_flags": a flag keyword that selects another method (GaussianProcessRegressor.predict's return_std):
    # `flag_names[k]`, `flag_methods[k]` its method's index in e.methods (-1: this library has none), `flag_exclusive`
    # the refusal of two flags set ("" none)
    var flag_names: List[String]
    var flag_methods: List[Int]
    var flag_exclusive: String
    # "python_input_alias" {alias: target}: a second keyword of an input (PLS's Y for y)
    var alias_names: List[String]
    var alias_targets: List[String]
    # "python_block_keywords" [{name, flag, count}]: keyword arrays of the block; the param named by `block_flags[k]`
    # is set to whether item k was given, the one by `block_counts[k]` to its count ("" none)
    var block_items: List[String]
    var block_flags: List[String]
    var block_counts: List[String]
    # lane wiring-core (parity-main G01 W1, "fit_keywords_of"): the index (in the ESTIMATOR's params) of the nested
    # estimator param whose own fit keywords this fit method also takes (RFE.fit(**fit_params)): a keyword the method
    # does not declare is read and packed by that estimator's fit view (its words refuse an unknown one), and its
    # option words follow the method's own `options` words as [count, words...] (core/member_host_door.mojo
    # `_forwarded_fit_words`); -1 none (one compare per fit given keywords)
    var fit_keywords_of: Int
    # lane wiring-core (no adapter shifts an index): bit k set: output k holds 0-based positions (bit 0 the method's one
    # output), to which the C library adds the state's index base where it writes them; 0 none
    var out_positions: Int
    # lane core9 (schema "x_not_features"): the method's X is not a feature matrix (Cholesky's solve takes right-hand
    # sides B), so a call given feature names matches none of them (src/capi/mojolearn_core_capi.mojo `_feature_names_x`)
    var x_not_features: Bool
    # lane core9 (nn-gaps2 FOR orchestrator 2; JSON "unknown_text"): the method's own refusal of an unknown keyword,
    # "{key}" the keyword ("" Python's generic words); its keyword view's SchemaEstimator.unknown_text
    var unknown_text: String

    def __init__(out self, var name: String, op: Int, fit_output: Int, inputs: Int, output: Int, output_dtype: Int,
                 role: Int):
        self.name = name^
        self.signature = String("")
        self.op = op
        self.fit_output = fit_output
        self.inputs = inputs
        self.output = output
        self.output_dtype = output_dtype
        self.role = role
        self.params = List[SchemaParam]()
        self.options = 0
        self.query = -1
        self.score = SCHEMA_SCORE_MEMBER
        self.c_pending = String("")
        self.available_when = -1
        self.available_text = String("")
        self.available_kept = False
        self.rename_block = -1
        self.out_names = List[String]()
        self.out_dtypes = List[Int]()
        self.out_ranks = List[Int]()
        self.out_blocks = List[Int]()
        self.size_rule = SCHEMA_SIZE_UNKNOWN
        self.size_op = -1
        self.missing_y = String("")
        self.second_in_weights = False
        self.names_attribute = -1
        self.names_axis = 0
        self.names_prefix = String("")
        self.sparse_rule = SCHEMA_SPARSE_UNSET
        self.sparse_form = SCHEMA_SPARSE_FORM_DESCRIPTOR
        self.sparse_hook = SCHEMA_SPARSE_HOOK_NONE
        self.sparse_sorted = False
        self.sparse_output = SCHEMA_SPARSE_OUTPUT_DENSE
        self.names_kind = 1
        self.names_block = -1
        self.names_word = -1
        self.names_unfitted = False
        self.names_ignores_input = False
        self.admit = False
        self.arrays = List[SchemaArray]()
        self.arrays_named = False
        self.arrays_unknown_text = String("")
        self.out_kinds = List[Int]()
        self.out_state_index = List[Int]()
        self.out_holds = List[Int]()
        self.out_hold_params = List[String]()
        self.out_when = List[Int]()
        self.out_absent_when_empty = 0
        self.out_state_family = List[Int]()
        self.settings_param = -1
        self.out_roles = List[Int]()
        self.shape_form = SCHEMA_SHAPE_FORM_UNSET
        self.stages_count = 0
        self.stages_param = -1
        self.shape_output = -1
        self.shape_block = -1
        self.out_none_negative = 0
        self.x_columns = List[String]()
        self.list_output = -1
        self.list_sizes_block = -1
        self.list_by_rows = False
        self.list_attribute = -1
        self.nested_separator = String("")
        self.fold_pairs = False
        self.out_text_string = 0
        self.out_text_bool = 0
        self.x_vector = 0
        self.keyword_sized = False
        self.field_block = -1
        self.ragged_x = 0
        self.x_ids = False
        self.x_table = True
        self.per_output = String("")
        self.out_given_at = List[Int]()
        self.out_given_param = List[String]()
        self.result_object_class = String("")
        self.result_object_attributes = List[String]()
        self.rows_independent = False
        self.changes_state = False
        self.changes_when_param = String("")
        self.changes_when_not_in = List[String]()
        self.grid_candidates = 0
        self.out_given_text = List[String]()
        self.pair_first = String("")
        self.pair_dict = List[String]()
        self.cut_values = String("")
        self.cut_counts = String("")
        self.container_output = -1
        self.container_form = 0
        self.container_types = List[Int]()
        self.container_rows = False
        self.flag_names = List[String]()
        self.flag_methods = List[Int]()
        self.flag_exclusive = String("")
        self.alias_names = List[String]()
        self.alias_targets = List[String]()
        self.block_items = List[String]()
        self.block_flags = List[String]()
        self.block_counts = List[String]()
        self.fit_keywords_of = -1
        self.out_positions = 0
        self.x_not_features = False
        self.unknown_text = String("")

    def out_role(self, k: Int) -> Int:
        """Output k's SCHEMA_ROLE_* (lane core-labels-out): `out_roles[k]` when GEN wrote them, else the method's
        `role` for output 0 and SCHEMA_ROLE_VALUES for any other. One compare per output."""
        if k < len(self.out_roles):
            return self.out_roles[k]
        return self.role if k == 0 else SCHEMA_ROLE_VALUES

    def out_kind(self, k: Int) -> Int:
        """Output k's C55 kind (SCHEMA_OUT_DST when the generator wrote none: today's meaning)."""
        return self.out_kinds[k] if k < len(self.out_kinds) else SCHEMA_OUT_DST

    def has_state_output(self) -> Bool:
        """Whether an output of this method is a new state (one compare per output, small)."""
        for k in range(len(self.out_kinds)):  # small-loop(the outputs of one method)
            if self.out_kinds[k] == SCHEMA_OUT_STATE:
                return True
        return False


struct SchemaArray(Copyable, Movable):
    """One array of a method's ARRAY BLOCK (grammar C54; lane wire-core, docs/plans/WIRE_WAVE1_CONTRACT.md A4): its
    Python parameter name, role (SCHEMA_ARRAY_INPUT / _OUTPUT / _INOUT), the dtypes it takes (a mask of 1 << MEMBER
    dtype code, SCHEMA_ARRAY_SPARSE_BIT for a sparse descriptor), its ranks, and whether it may be absent or is the
    `*args` list. `same_count_as` / `shape_of` index another array (-1 none; `shape_of` -2: the call's X input, a
    "rows_of:X" of a method whose X is an input, genfix 2026-12-07); `shape_rule` 0 none, 1 rows_of, 2 like."""
    var name: String
    var role: Int
    var dtypes: Int
    var rank_lo: Int
    var rank_hi: Int
    var optional: Bool
    var variadic: Bool
    var same_count_as: Int
    var shape_rule: Int
    var shape_of: Int
    # lane wire-core2 (contract B7's fill): the schema's symbolic extents ("shape": ["2*d_inner", "d_model"]), one text
    # per dimension, read ONLY by the core verify's fill (core/core_verify.mojo `_fill_shape`); empty: none stated.
    # GEN writes `mK.arrays[j].shape.append(String(<extent>))` per extent
    var shape: List[String]
    # lane leftovers-a (rt-classical Q; JSON "rank_text"): the reference's own words for a wrong rank (BatchFeed's
    # "ValueError: BatchFeed requires int32[steps,logical_shards,batch,length+1]"); empty: the core's generic words.
    # GEN writes `mK.arrays[j].rank_text = String(<text>)`
    var rank_text: String
    # (2026-12-16) JSON "positions": true: the array holds positions the caller gives in the state's index base
    # (SCVI's gene_list); a 1-based caller's integer entry is taken to the core's 0 once, before the member reads it
    # (core/member_array_block.mojo `member_array_block_from_base`). GEN writes `mK.arrays[j].positions = True`
    var positions: Bool
    # (2026-12-16, w408a) JSON "positions_mask": true, with "positions": the array also takes a 0 / 1 mask (U8 / BOOL:
    # SCVI's gene_list), passed as given in every base. Without it a 1-based caller's positions in any dtype but
    # int32 / int64 are refused in words (a graph layer's edge_index of uint8 would else go unshifted). GEN writes
    # `mK.arrays[j].positions_mask = True`
    var positions_mask: Bool
    # (audit w1090b) JSON "device_read": ["F32", "I32"]: the dtypes in which the member reads this input array where it
    # lies on a device (a mask of 1 << MEMBER dtype code, as `dtypes`; of a SPARSE array: its parts'; 0: on the host). The
    # ONE place that says so: capi/mojolearn_core_capi.mojo `_member_reads_inside` answers a Session from it, and the
    # manifest carries it to the adapters. GEN writes `mK.arrays[j].device_read = <mask>`
    var device_read: Int

    def __init__(out self, var name: String, role: Int, dtypes: Int, rank_lo: Int, rank_hi: Int, optional: Bool,
                 variadic: Bool):
        self.name = name^
        self.role = role
        self.dtypes = dtypes
        self.rank_lo = rank_lo
        self.rank_hi = rank_hi
        self.optional = optional
        self.variadic = variadic
        self.same_count_as = -1
        self.shape_rule = 0
        self.shape_of = -1
        self.shape = List[String]()
        self.rank_text = String("")
        self.positions = False
        self.positions_mask = False
        self.device_read = 0

    def f32_only(self) -> Bool:
        """The array is declared float32 only (bit 0): a model's weights or state. Another dtype is refused by the
        array's name, never rounded to float32; a column-major float32 layout is copied once into C order by the core
        before the member reads it (core/member_array_block.mojo `_array_check`, lane w65-f32-weights)."""
        return self.dtypes == 1


struct SchemaAttribute(Copyable, Movable):
    """One fitted attribute: where it is stored (SCHEMA_ATTR_*: the export `block` and its row / element `index`,
    or the fitted-shape entry `index`), its rank (0 scalar, 1 vector, 2 matrix) and dtype (MEMBER_*)."""
    var name: String
    var source: Int
    var block: Int
    var index: Int
    var rank: Int
    var dtype: Int
    var as_dtype: Int          # C26: -1, MEMBER_I64 or SCHEMA_AS_BOOL (-2): a float64 word given as an int / a bool;
                               # MEMBER_I32: a float32 block's int32 words, relabelled (lane AUDIT-RSCE)
    var negate: Bool           # C26
    var arg0: Int              # C26: the column / offset / part i / SCALARS k / block_dim (0 rows, 1 cols)
    var arg1: Int              # C26: the step / part count n
    var text: String           # C26: constant_text, the c_pending text, or refuse_unless_zero's text
    var constant: Float64      # C26
    var zero_at: Int           # C26: refuse_unless_zero's element (-1 none)
    # ---- lane R1 READER-3 (C_LIBRARY_PASS3_SPEC.md 2.6): SCHEMA_ATTR_LIST's item count and blocks, SCHEMA_ATTR_TEXT_
    # CODES' texts (see the two constants)
    var list_count: Int        # > 0 a fixed item count; 0: the float64 word SCALARS[list_count_at]
    var list_count_at: Int
    var list_step: Int         # item i is block `block + i * list_step`
    var list_dtypes: List[Int] # item i's dtype (empty: `dtype` for every item)
    var texts: List[String]    # SCHEMA_ATTR_TEXT_CODES: the text of code k
    # lane AUDIT-RSCE ("when_word"): the attribute exists only when the state's NEW word `when_at` is one of `when_in`
    # (-1: always); else the reader refuses it in Python's AttributeError words
    var when_at: Int
    var when_in: List[Int]
    # decision (f) (audit-p3-m-mix S1, "shape_by_word"): the attribute's rank follows the state's NEW word `rank_at`
    # (-1: the static `rank`): `rank_by[words[rank_at]]` when that word is a valid index (GaussianMixture
    # covariances_ by covariance_type); core/member_schema_run.mojo `schema_attribute_rank` / `schema_attribute_shape`
    var rank_at: Int
    var rank_by: List[Int]
    # ---- pass 3 second wiring (lane W2-CORE; GEN's keys, wiring-contracts.md W2-GEN B)
    # the block's OWN dtype (F64 / I64, or U8 = TEXT values NUL-ended), not the schema's (audit-p3-n-mixbayes R1-G:
    # mixed models' groups_ in the labels' dtype)
    var dtype_from_block: Bool
    # list_dtypes repeat: item i's dtype is list_dtypes[i % len] (a dict's name, value items; audit-p3-n-prophet X5)
    var list_cycle: Bool
    # a SCHEMA_ATTR_STATE attribute whose new states are of ANOTHER family (-1: the state's own): its item's block
    # holds the new state's kind and NEW words, then `state_fitted` fitted blocks imported into it (audit-p3-n-surv
    # SN-STATE: CoxPHFitter's fitters_ of a survival model)
    var state_family: Int
    var state_fitted: Int
    # lane LM1 G5 (contract B5.3, lane wire-core): a U8 attribute that is a list of byte strings, split by the I64 lengths
    # export block `ragged_block` (-1 none)
    var ragged_block: Int
    # (lane lack-a3, W14) a SCHEMA_ATTR_STATE attribute whose fitted blocks are NOT consecutive: the import block name
    # of fitted block i (empty: SCALARS, then FAMILY + i - 1, as before). GaussianProcessClassifier.estimators_ (one
    # binary classifier per pair: its pi_ / W_sr_ sit at FAMILY+9 / +10 of the binary GP member, past its other blocks)
    var state_blocks: List[Int]
    # (lane lack-a3) the NONE form of an integer attribute (Python's int-or-None): a SCHEMA_ATTR_BLOCK_AT word below
    # zero is Python's None (rows 0, cols 0, as SCHEMA_ATTR_NONE); GradientBoosting best_iteration_ of a loaded model
    # whose file saved None as -1 (bindings/host_archive_native_door.mojo:2301 `None if best < 0`)
    var none_negative: Bool
    # lane core-labels-out (NOT_IN_CORE row 9; the schema's "none_sentinel", lack-b2 W9: OneHotEncoder.drop_idx_): an
    # integer vector whose `none_sentinel` entries are Python's None and whose EMPTY value is None. The core answers it
    # in that form (core/member_present.mojo: an empty one as MOJOLEARN_DTYPE_NONE, one holding the sentinel as an
    # OPTIONAL list whose sentinel items read as MOJOLEARN_DTYPE_NONE); GEN writes `aK.has_none_sentinel = True` and
    # `aK.none_sentinel = <int>`
    var has_none_sentinel: Bool
    var none_sentinel: Int
    # ---- lane parity-wiring (wave 3; parity-main G04 / G09 / G10 / G11 / G12 / G15 W rows): THE PRESENTED FORM the core
    # answers (core/member_present.mojo), SCHEMA_PRESENT_* bits: a one-element read a scalar; the target axis dropped
    # when the fit's y was a vector; an unmet when_word read as None (not AttributeError); an empty read as None
    var present_bits: Int
    # a rank-3 attribute's extents (SCHEMA_RANK3_*; -1 / 0: the state's n_features_in_ splits the columns): the NEW word
    # `rank3_at` whose value is the LEADING extent (ElasticNetCV mse_path_ over an l1_ratio list), or attribute
    # `rank3_at` whose scalar v makes the MIDDLE extent 2**v (IVFPQIndex codebooks_ by pq_bits_)
    var rank3_at: Int
    var rank3_kind: Int
    # (round 2, parity-main G11 W2) a SECOND when_word condition OR-ed with the first (-1 none): StandardScaler mean_
    # exists unless both with_mean and with_std are False
    var when2_at: Int
    var when2_in: List[Int]
    # lane parity-large-c (G18, the rank-4 CNN attributes): the export block whose float64 words are this attribute's
    # FULL shape for this state (-1: the static rank's answer). Conv2d weight_ (out, in / groups, kh, kw), a pool's
    # indices_ in the last forward's shape: core/member_schema_run.mojo `schema_attribute_shape` answers [rank, e0 ..]
    # with up to eight extents (the C entry copies the ones its ABI holds). GEN: "shape_block" (WIRING)
    var shape_block: Int
    # lane wiring-core (no adapter shifts an index): the read holds 0-based positions; the C library adds the state's
    # index base (MemberStateEntry.index_base) where it writes the caller's dst
    var positions: Bool
    # lane leftovers-b (parity-main G07 W2, moved from the Python adapter's `_SpellingOf` into the core): a text-codes
    # attribute that answers the named parameter AS GIVEN when the two are one word up to case (RadiusNeighbors*
    # effective_metric_ 'L2' for metric='L2', origin/main bindings/radius_estimators_door.mojo `_effective_metric`);
    # "" none. GEN: "spelling_of"
    var spelling_of: String
    # lane thin4-core (D1 d; was python_capi `_SplitFields`, schema "split_fields": [values, lengths]): a RESULT
    # attribute whose values field the core cuts by its lengths field into the list of per-item arrays
    # (MultiOutputClassifier.classes_ by class_counts; core/member_result.mojo `member_result_cut_by`); "" none
    var split_values: String
    var split_lengths: String
    # lane adapters-thin (rows 3-5; capi MOJOLEARN_PRESENT_RESULT, core/member_container_result.mojo): THE CONTAINER the
    # core answers the read in (SCHEMA_CONTAINER_*; 0 none: a plain read), each item's type (SCHEMA_ITEM_*, cycled;
    # empty: as read), one container per row (`container_rows`, its width `container_width`, 0: the read's columns or
    # pairs), and a CSR record's shape sources (`csr_rows_at` / `csr_cols_at`: an attribute's index, -1 the row count
    # indptr gives). GEN: "container", "item_types", "container_rows", "width", "csr_shape"
    var container: Int
    var item_types: List[Int]
    var container_rows: Bool
    var container_width: Int
    var csr_rows_at: Int
    var csr_cols_at: Int
    # lane thin4-core (D1 e; was python_capi `_contain_more` / `_Contained`): the names of a "records" / "named"
    # container's items (GEN "item_keys") and the attribute a "ragged" container's ends are read from (GEN "keys_from":
    # its index, -1 none)
    var item_keys: List[String]
    var keys_from_at: Int
    # lane thin7-core (item 2; the old package's IncrementalPCA / KernelPCA took an assigned components_ /
    # eigenvectors_ into the next call): a whole-block attribute the caller may ASSIGN on a fitted state
    # (core/member_schema_run.mojo `schema_attribute_assign`, capi mojolearn_estimator_set_attribute): the new values,
    # the attribute's own shape, are imported into the state's block. GEN: "assignable"
    var assignable: Bool
    # lane thin7-core (item 1, `_DictAttribute` typing; was python_capi `_DictAttribute.types_of`, Julia
    # `_dict_attribute`, MATLAB dict_names, R attribute()): a "mapping" container's item k takes the type of the
    # construction parameter named item_types_of[k] (its given value, else its default: an int value makes an int
    # item, else a float); "" none (the item_types rule). GEN: "item_types_of" {key: param}
    var item_types_of: List[String]
    # lane thin7-core (item 1, shapes_from; was python_capi `_MethodAttribute`'s reshape by "item_shapes_from"): the
    # index of the list attribute whose item i is THIS list's item i's shape (core/member_schema_run.mojo
    # `schema_attribute_item_shape`); -1 none. GEN: "item_shapes_from" (an attribute name)
    var item_shapes_at: Int
    # lane core-forms (B1, mojolearn_estimator_present: every attribute ANSWER the manifest assembled, answered by the
    # core; was Julia `attribute` / `_compose` / `_text_value`, R `.ml_compose` / `.ml_text_value`, MATLAB Model.m
    # `compose` / `keyed_map` / `text_value`, Lean `containDict`, Go / C++ / Rust compose records and keyed states):
    #   compose_names / compose_sources / compose_params: Python's composed object (monitor_): field k named
    #     compose_names[k], the attribute (compose_params[k] False) or construction parameter (True) compose_sources[k];
    #     compose_class its Python class ("" unstated). GEN: "compose" {"class", "fields", "params"}
    #   text_form: the U8 bytes' form, SCHEMA_TEXT_FORM_* (0 none). GEN: "text" utf8 / json / bool / uint8
    #   keyed_from_at: a STATE attribute keyed by another attribute's values (its index; -1 none). GEN: "container"
    #     "dict" with "state" and "keys_from"
    #   answer_param: the attribute is the construction's value of the same name (get_params). GEN: "param"
    #   class_value / has_class_value: the class's constant text. GEN: "class_value"
    var compose_names: List[String]
    var compose_sources: List[String]
    var compose_params: List[Bool]
    var compose_class: String
    var text_form: Int
    var keyed_from_at: Int
    var answer_param: Bool
    var class_value: String
    var has_class_value: Bool
    # lane w520-s1a (LogisticRegressionCV.coefs_paths_): a "labels_dict" container whose kept labels each hold THEIR
    # OWN table, not one shared table: the index of the attribute whose (rows, cols) are each table's first two
    # extents (scores_: folds x Cs), the read's columns the last (n_dof), the read's rows the kept labels' tables in
    # label order (core/member_container_result.mojo `_labels_dict`); -1 the shared table. GEN: "label_tables_like"
    var label_table_at: Int

    def __init__(out self, var name: String, source: Int, block: Int, index: Int, rank: Int, dtype: Int):
        self.name = name^
        self.label_table_at = -1
        self.compose_names = List[String]()
        self.compose_sources = List[String]()
        self.compose_params = List[Bool]()
        self.compose_class = String("")
        self.text_form = 0
        self.keyed_from_at = -1
        self.answer_param = False
        self.class_value = String("")
        self.has_class_value = False
        self.assignable = False
        self.item_types_of = List[String]()
        self.item_shapes_at = -1
        self.source = source
        self.block = block
        self.index = index
        self.rank = rank
        self.dtype = dtype
        self.container = 0
        self.item_types = List[Int]()
        self.container_rows = False
        self.container_width = 0
        self.csr_rows_at = -1
        self.item_keys = List[String]()
        self.keys_from_at = -1
        self.csr_cols_at = -1
        self.as_dtype = -1
        self.negate = False
        self.arg0 = 0
        self.arg1 = 0
        self.text = String("")
        self.constant = 0.0
        self.zero_at = -1
        self.list_count = 0
        self.list_count_at = 0
        self.list_step = 1
        self.list_dtypes = List[Int]()
        self.texts = List[String]()
        self.when_at = -1
        self.when_in = List[Int]()
        self.rank_at = -1
        self.rank_by = List[Int]()
        self.dtype_from_block = False
        self.list_cycle = False
        self.state_family = -1
        self.state_fitted = 0
        self.ragged_block = -1
        self.state_blocks = List[Int]()
        self.none_negative = False
        self.has_none_sentinel = False
        self.none_sentinel = -1
        self.present_bits = 0
        self.rank3_at = -1
        self.rank3_kind = 0
        self.when2_at = -1
        self.when2_in = List[Int]()
        self.shape_block = -1
        self.positions = False
        self.spelling_of = String("")
        self.split_values = String("")
        self.split_lengths = String("")


#: SchemaAttribute.present_bits (lane parity-wiring; tools/ops/gen_member_schema.py ATTRIBUTE_KEYS of the same names)
comptime SCHEMA_PRESENT_SCALAR_WHEN_ONE = 1   # "scalar_when_one": a read of one element is a scalar
comptime SCHEMA_PRESENT_RANK_BY_Y = 2         # "rank_by_y": [t,...] loses its t axis when the fit's y was a vector
comptime SCHEMA_PRESENT_NONE_UNLESS_WORD = 4  # "none_unless_word": an unmet when_word reads as None
comptime SCHEMA_PRESENT_NONE_WHEN_EMPTY = 8   # "none_when_empty": an empty read is None
comptime SCHEMA_PRESENT_RANK_BY_Y_LAST = 16   # "rank_by_y_last": [n,t] loses its t axis (the LAST) when y was a vector
# lane w708b (scikit-learn 1.9.1 _ridge.py: coef_ raveled for one target whatever y's rank; cv_results_ (n, A) for a y of
# shape (n,) and (n, 1, A) for one of shape (n, 1)); both applied in core/member_schema_run.mojo `schema_attribute_shape`
comptime SCHEMA_PRESENT_VECTOR_WHEN_ONE_ROW = 32  # "vector_when_one_row": [t,d] of one row is that row, a vector
comptime SCHEMA_PRESENT_RANK_BY_Y_MIDDLE = 64  # "rank_by_y_middle": [n,t,a] loses its t axis when y was a vector
#: SchemaAttribute.container (lane adapters-thin; tools/ops/gen_member_schema.py CONTAINER_CODES)
comptime SCHEMA_CONTAINER_NONE = 0
comptime SCHEMA_CONTAINER_TUPLE = 1
comptime SCHEMA_CONTAINER_LIST = 2
comptime SCHEMA_CONTAINER_CSR = 3
# lane thin4-core (D1 e; was python_capi `_contain_more` / `_Contained`): the containers that were Python's only
# 4 (SCHEMA_CONTAINER_RECORDS, one mapping per row over item_keys: the retired parallel query holder.last_shards_) is RETIRED with its one
# attribute (audit w540-p4a; tools/ops/gen_member_schema.py CONTAINER_CODES skips it), never reused
comptime SCHEMA_CONTAINER_NAMED = 5       # a list read's items as one mapping over item_keys
comptime SCHEMA_CONTAINER_RAGGED = 6      # a tuple of tuples, the read cut by the ends attribute keys_from
comptime SCHEMA_CONTAINER_ROWS_TUPLE = 7  # a rank-2 read as the tuple of its rows; any other rank as read
# lane thin7-core (item 1; was the "dict_keys" attribute every adapter mapped by hand): a vector read's elements as ONE
# mapping over item_keys (element k under key k; item k's type by item_types_of / item_types); no values: an empty one
comptime SCHEMA_CONTAINER_MAPPING = 8
# lane core-asks (item 3; was python_capi `_contain_more` / `_Contained`, Python's only container left): the read as
# ONE MAPPING over the label VALUES the attribute `keys_from_at` holds (classes_), each key's field the whole read, the
# first label left out for two labels (LogisticRegressionCV.scores_: {label: the table})
comptime SCHEMA_CONTAINER_LABELS_DICT = 9
#: SchemaParam.untyped_parts (lane core-forms, B5; tools/ops/gen_member_schema.py UNTYPED_PARTS): the container words of a
#: parameter's stated value type an UNTYPED container is read by
comptime SCHEMA_UNTYPED_ARRAY = 1
comptime SCHEMA_UNTYPED_LIST = 2
comptime SCHEMA_UNTYPED_TUPLE = 4
comptime SCHEMA_UNTYPED_INTEGERS = 8
comptime SCHEMA_UNTYPED_BOOLS_MASK = 16
comptime SCHEMA_UNTYPED_TEXTS = 32
comptime SCHEMA_UNTYPED_STR = 64
#: lane core-asks (item 2; was python_capi `_pack`'s reads of the parameter's value type): a byte string given untyped
#: is ONE BYTES value where the type takes "bytes"; a function / a type given untyped is the TEXT of its name where the
#: parameter states "callable_by_name" / "type_as_name"; a dict given untyped stays a dict where the type takes "dict"
comptime SCHEMA_UNTYPED_BYTES = 128
comptime SCHEMA_UNTYPED_FUNCTION_NAME = 256
comptime SCHEMA_UNTYPED_TYPE_NAME = 512
comptime SCHEMA_UNTYPED_DICT = 1024
#: SchemaAttribute.text_form (lane core-forms, B1; tools/ops/gen_member_schema.py TEXT_FORMS): a U8 attribute's bytes
#: answered as one text (NULs at the end cut; "json" the JSON text itself, never parsed), as booleans, or as the bytes
comptime SCHEMA_TEXT_FORM_NONE = 0
comptime SCHEMA_TEXT_FORM_UTF8 = 1
comptime SCHEMA_TEXT_FORM_JSON = 2
comptime SCHEMA_TEXT_FORM_BOOL = 3
comptime SCHEMA_TEXT_FORM_UINT8 = 4
#: SchemaAttribute.item_types (the manifest's item type names)
comptime SCHEMA_ITEM_INT = 0
comptime SCHEMA_ITEM_FLOAT = 1
comptime SCHEMA_ITEM_BOOL = 2
comptime SCHEMA_ITEM_STR = 3
#: SchemaAttribute.rank3_kind
comptime SCHEMA_RANK3_FEATURES = 0            # cols / n_features_in_ (as before)
comptime SCHEMA_RANK3_LEAD_WORD = 1           # (words[rank3_at], rows / it, cols)
comptime SCHEMA_RANK3_MIDDLE_POW2 = 2         # (rows / 2**v, 2**v, cols), v attribute rank3_at's scalar


# TOMBSTONE (lane W1C-CORE, M-DIGEST's owed deletion): spec C45's schema digest (SCHEMA_DIGEST_*, SchemaDigestItem,
# SchemaDigestMember, SchemaDigestGuard, SchemaEstimator.digest*) is gone: the digest is the core's one rule
# (core/member_digest.mojo, Andrew's decision of 2026-12-06 in lane M-DIGEST), and the generator no longer writes
# them (lane W1C-GEN). Code recoverable at ab450870a9.


struct SchemaEstimator(Movable):
    """One public estimator: its member family and kind, the NEW word count, the words no parameter writes
    (`fixed_*`), the forest slot block (`slot_head` / `slot_count` / `count_word`; slot_count 0: none), its
    parameters in the order the Python door checks them, its methods and its fitted attributes. `function` is the
    callable a refusal of an unknown keyword names (`__init__`; a method's keyword view: its name)."""
    var name: String
    var function: String
    #: the settings its construction takes by position, in order, "," between them (lane w897, as SchemaMethod's); after "|"
    #: what else its reference's call needs (tools/ops/gen_member_schema.py `class_signature_text`, lane w907)
    var signature: String
    var family: Int
    var kind: Int
    var words: Int
    var fixed_index: List[Int]
    var fixed_value: List[Float64]
    var slot_head: Int
    var slot_count: Int
    var count_word: Int
    var fixed_slot_index: List[Int]
    var fixed_slot_value: List[Int]
    var params: List[SchemaParam]
    var methods: List[SchemaMethod]
    var attributes: List[SchemaAttribute]
    # THE RUN'S MODE WORD (lane CAPI-DEVICES, ABI 7; JSON "mode_word"): the NEW word the member reads the numeric
    # mode of its run from (-1: none), and its value in each mode. The staged path (C, Mojo API) writes it from the
    # library's mode (core/member_schema.mojo `schema_words_staged`), as the Python door writes it from the mode it
    # admitted (StandardScaler / MinMaxScaler word 5, the forests' fit tier word 8).
    var mode_word: Int
    var mode_identical: Float64
    var mode_fast: Float64
    # THE COLUMNS AND MODES ITS FAMILY HAS KERNELS FOR (ABI 7; JSON "devices" / "modes": the manifest's data): bits
    # 1 << DEVICE_* and 1 << mode (1 identical, 0 fast).
    var devices: Int
    var modes: Int
    # leftovers3 (audit-wire): some param is "keep": false (SchemaParam.keep_value False), the generator's precomputed
    # answer; True (the scan runs) until the generator writes False for an estimator with none
    var drops_values: Bool
    # lane wire5-core (CARE for lane core-params, interface version 14; WIRE_MOVE_CONTRACT.md A4): some param of the
    # estimator OR OF ONE OF ITS METHODS takes a STRUCTURED value the core rewrites before the reader
    # (SchemaParam.json_text, .dict_lift, or a param_grid reading: a TREE grid). The generator's precomputed answer, as
    # drops_values: True (the passes run) until the generator writes `eN.tree_params = False` for an estimator with none,
    # so a plain construction or set_params pays one Bool test and no pass over its params (a function's params: set
    # once per plan by core/function_call.mojo `function_plan_make`, no generator line)
    var tree_params: Bool
    # lane wiring-rows (parity-main G14 W10; JSON "unknown_kept": true): a keyword the estimator has no param of is KEPT
    # in the state's named values, not refused at construction (make_scorer(**kwargs): origin/main kept them and the
    # search refused an unread one, core/msel_scorer_spec.mojo); packs nothing
    var unknown_kept: Bool
    # lane core9 (nn-gaps2 FOR orchestrator 2; JSON "unknown_text", on an estimator, a method or a function): the
    # family's own refusal of a keyword it has no param of, "{key}" the keyword ("" Python's generic "<callable>() got
    # an unexpected keyword argument 'x'"). Read on the refusal path only (core/member_schema.mojo `_given`,
    # core/function_call.mojo); a method's keyword view takes its method's (core/member_schema_cache.mojo)
    var unknown_text: String
    # docs/plans/SCHEMA_READER_SPEC.md section 2.2 (lane SCHEMA-READER)
    var role: Int              # C23: SCHEMA_ESTIMATOR_*
    var conds: List[SchemaCond]  # C10: every cond node of the estimator (children before parents)
    var finish: Int            # C18: the table's schema_finish code (0 none)
    var fit_flags: Int         # C19: OR-ed into every fit's call.flags
    var routed: Bool           # C31: its family has a route row in this library
    var c_pending: String      # C27: the C path refuses the estimator in these words ("" served)
    # lane core12 (last-g1 (a)): the class's words after close (schema "closed_text"; "" takes the core's one default,
    # `schema_closed_text`). Read on an adapter's refusal path only (mojolearn_estimator_closed_text).
    var closed_text: String
    var route_words: List[Int] # C20: words the route row writes (pass 2)
    var fixture: Int           # C29: 0 shared, 1 counts
    var fit_options: Int       # C21: the option words the constructor's fit_option params fill
    var call_options: Int      # C22: the option words the call-stage params fill
    var derived_index: List[Int]  # C33: word derived_index[k] = 1 when cond derived_cond[k] holds, else 0
    var derived_cond: List[Int]
    # ---- after the spec (lane AUDIT-READER; spec C41-C43)
    var y_by_param: Int        # C41 (C32's y_by_param): -1, or the param whose final spelling chooses y's form:
    var y_labels_spellings: List[String]  # these spellings take y as labels (the rest as float32 targets)
    var classes_option: Int    # C42 (C33's data_words): -1, or the fit option word the staged fit writes the class
                               # count of a labelled fit into (HighlyVariableGenes' batch count)
    var unlabeled: Bool        # C43: a label -1 is "unlabeled" (LabelPropagation / LabelSpreading): pass 2
    # lane labels-2d (JSON "y_outputs": true): a classifier whose fit y may be rows x outputs labels (scikit-learn's
    # k-NN classifiers); the core encodes each output's column (core/member_labels.mojo `member_labels_encode_columns`)
    var y_outputs: Bool
    # lane R1 READER-3 (C_LIBRARY_PASS3_SPEC.md 2.5): the estimator's member reads the C path's aux lending (JSON
    # "aux_lent": true, set by the member's lane with its reading): its array parameters packed {"aux": k} are copied
    # into the state once and lent at every fit (core/member_host_door.mojo `_aux_lend`); False: such a value is
    # refused at construction, as before
    var aux_lent: Bool
    # M-MANI SN3 (JSON "aux_slot": "eval_x"): the aux words are lent in `call.eval_x` though the estimator is
    # unsupervised (UMAP's init array: its member reads y as the categorical target); False: by the role (`_aux_lend`)
    var aux_eval_x: Bool
    # lane w15-audit (item 1): False for a class that needs no fit (scikit-learn's tag requires_fit False, JSON
    # "sklearn_tags": {"requires_fit": false}: SparseCoder, AdditiveChi2Sampler): a call that carries nothing on such a
    # state is never refused as not fitted (core/member_host_door.mojo `member_host_unfitted_first`); its member answers
    var requires_fit: Bool
    # a FUNCTION's params (lane W2-CORE, audit-p3-f1b ONE LIST row 6 / F1 S4 / F2a's extension): words 0 .. int_words - 1
    # are the request's INT slots, so a union form's word written there holds the Int64 BITS of its value (an INT
    # value's exact integer, a spelling's code, a constant), as every {"int": k} pack does; 0 (every estimator): every
    # form word is a plain float64, as before. core/function_call.mojo `function_plan_make` sets it to the layout's
    # ints once per plan (lane AUDIT-W2-CORE: no generator line; a table that emits it gets the same value)
    var int_words: Int
    # ---- lane wire-core (2026-12-07, interface version 13; docs/plans/WIRE_WAVE1_CONTRACT.md A4)
    var constructs: Int        # C56: the index of the estimator a named constructor makes (-1 none)
    var admit: String          # C59: the admit function's text (documentation; the core dispatches by family)
    # ---- lane core-state (2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md row 28): the manifest's "construct_input"
    # (WaveletPacket(data, ...), BatchFeed(batches)): the index of the FIT method the construction runs on its data
    # (-1: a construction that does not fit). The generator writes `eN.construct_fit = <method index>`
    # (tools/ops/gen_member_schema.py, WIRING W-CS3); core/member_construct_steps.mojo reads it
    var construct_fit: Int
    # ---- lane old-python-core r2 F7 (JSON "check_fit"; the old package's `_mojolearn_check_fit`,
    # bindings/mojolearn/_check_both.py:862-882): a class whose check answer IS its fit (IPWEstimator,
    # NearestNeighborMatch). check_fit_method: the index of the method that fits it (-1: none, every other class: check
    # answers predict / transform / forward); check_fit_arguments: that method's positional names, the order of check's
    # fit tuple (X and y are its inputs, any other a number_list keyword); check_fit_fields: the compared attributes'
    # indexes. Read once per check by core/check_entry.mojo `_check_fitted`
    var check_fit_method: Int
    var check_fit_arguments: List[String]
    var check_fit_fields: List[Int]
    # ---- lane w1057 (JSON a param's "aliases" and the estimator's "refused_names"; core/member_param_aliases.mojo): the
    # other names a constructor parameter is taken under, alias_names[k] standing for params[alias_params[k]], and the
    # names of other libraries that mean something else, each with its whole refusal. Empty for a class without them:
    # two length tests per construction or set_params
    var alias_names: List[String]
    var alias_params: List[Int]
    var refused_names: List[String]
    var refused_texts: List[String]
    # THE CLASS'S SCHEMA WORD (tools/ops/gen_member_schema.py `give_class_words`): the hash of what a
    # saved state of this class means, which moves with no other class's. What a saved state is held to
    # (core/saved_class_words.mojo). 0 for a
    # method's keyword view and a function's params, which no state is saved by
    var schema_word: Int

    def __init__(out self, var name: String, family: Int, kind: Int, words: Int):
        self.name = name^
        self.function = String("__init__")
        self.signature = String("")
        self.family = family
        self.kind = kind
        self.words = words
        self.fixed_index = List[Int]()
        self.fixed_value = List[Float64]()
        self.slot_head = 0
        self.slot_count = 0
        self.count_word = 0
        self.fixed_slot_index = List[Int]()
        self.fixed_slot_value = List[Int]()
        self.params = List[SchemaParam]()
        self.methods = List[SchemaMethod]()
        self.attributes = List[SchemaAttribute]()
        self.mode_word = -1
        self.mode_identical = 0.0
        self.mode_fast = 0.0
        self.devices = 0
        self.drops_values = True
        self.tree_params = True
        self.unknown_kept = False
        self.unknown_text = String("")
        self.modes = 0
        self.role = SCHEMA_ESTIMATOR_TRANSFORMER
        self.conds = List[SchemaCond]()
        self.finish = 0
        self.fit_flags = 0
        self.routed = True
        self.c_pending = String("")
        self.closed_text = String("")
        self.route_words = List[Int]()
        self.fixture = 0
        self.fit_options = 0
        self.call_options = 0
        self.derived_index = List[Int]()
        self.derived_cond = List[Int]()
        self.y_by_param = -1
        self.y_labels_spellings = List[String]()
        self.classes_option = -1
        self.unlabeled = False
        self.y_outputs = False
        self.aux_lent = False
        self.aux_eval_x = False
        self.requires_fit = True
        self.int_words = 0
        self.constructs = -1
        self.admit = String("")
        self.construct_fit = -1
        self.check_fit_method = -1
        self.check_fit_arguments = List[String]()
        self.check_fit_fields = List[Int]()
        self.alias_names = List[String]()
        self.alias_params = List[Int]()
        self.refused_names = List[String]()
        self.refused_texts = List[String]()
        self.schema_word = 0


# lane core12 (last-g1 (a); lane brief item 3): THE WORDS AFTER CLOSE, ONE DEFAULT. The old package's closeable classes
# refused a call after close() as "RuntimeError: this <Class> has been closed" (216b2387dc bindings/trees_import_door.
# mojo:413; TreeExplainer the same); a class whose schema states other words ("closed_text": the retired layer-placed causal LM class's
# "RuntimeError: the retired layer-placed causal LM class is closed") keeps them. Answered by capi mojolearn_estimator_closed_text.
comptime SCHEMA_CLOSED_TEXT = "RuntimeError: this {class} has been closed"


def schema_closed_text(e: SchemaEstimator) -> String:
    """The words a call on a closed model of class `e` is refused in: its schema "closed_text", else
    SCHEMA_CLOSED_TEXT with its name. Read on a refusal path only."""
    if e.closed_text.byte_length() > 0:
        return e.closed_text.copy()
    return String(SCHEMA_CLOSED_TEXT).replace("{class}", e.name)
