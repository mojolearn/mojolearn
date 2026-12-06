# SPDX-License-Identifier: Apache-2.0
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
comptime SCHEMA_VALUE_NUMBERS = 5          # a tuple of numbers (Python's tuple / list of floats); lane AUDIT-GEN
comptime SCHEMA_VALUE_KINDS = 6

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

#: WHEN the Python surface raises a parameter's checks (core/schema/<family>.json "stage"; every adapter follows
#: the same stages: core/member_schema.mojo `schema_check_stage`). An unknown parameter name is always refused at
#: construction.
comptime SCHEMA_STAGE_CONSTRUCT = 0        # the constructor
comptime SCHEMA_STAGE_FIT = 1              # fit, before any data is read
comptime SCHEMA_STAGE_FIT_XY = 2           # fit, after X and y were admitted, before the sample weights
comptime SCHEMA_STAGE_FIT_DATA = 3         # fit, after every data check (labels, weights, finiteness)

#: Where it lands in the NEW words.
comptime SCHEMA_PACK_NONE = 0
comptime SCHEMA_PACK_WORD = 1              # words[index] = value
comptime SCHEMA_PACK_WORD_BITS = 2         # words[index] = the bits of Int64(value) (a seed)
comptime SCHEMA_PACK_SLOT = 3              # forest slot `index`: (int bits, value, 0) at slot_head + 3 * index
comptime SCHEMA_PACK_APPEND_SLOT = 4       # a forest slot appended when the value is not 0 (count word + 1)
comptime SCHEMA_PACK_WORDS = 5             # a tuple: words[index + k] = element k (rounded to float32 with `round32`)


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
comptime SCHEMA_OUTPUT_SELF = 0            # the method returns the estimator (fit, partial_fit)
comptime SCHEMA_OUTPUT_ROWS = 1            # rows x (mojolearn_member_outputs columns) of the output dtype
comptime SCHEMA_OUTPUT_SCALAR = 2          # one float64 (the call's value: score)
comptime SCHEMA_ROLE_VALUES = 0            # numbers as they are
comptime SCHEMA_ROLE_CLASS_CODES = 1       # class codes 0 .. classes-1: the adapter maps them back to its labels
comptime SCHEMA_ROLE_CLUSTER_LABELS = 2    # cluster numbers from 0 (an adapter numbering from 1 adds 1)

#: Where a fitted ATTRIBUTE is stored (core/member_schema_run.mojo `schema_attribute_read`).
comptime SCHEMA_ATTR_BLOCK = 0             # a whole export block (MEMBER_BLOCK_*)
comptime SCHEMA_ATTR_BLOCK_ROW = 1         # row `index` of an export block
comptime SCHEMA_ATTR_BLOCK_AT = 2          # element `index` (row-major) of an export block
comptime SCHEMA_ATTR_SHAPE = 3             # entry `index` of the fitted shape (0 features, 1 outputs, 2 classes)
comptime SCHEMA_ATTR_BLOCK_LEAD = 4        # the first `outputs` elements (the fitted shape's) of an export block, from
                                           # element `index`: one per target (Ridge's intercept_ of a 2-D y; lane
                                           # CORE-ADMIT: "at 0" read the first target's only)
comptime SCHEMA_ATTR_LABELS = 5            # the classes of a fit on numeric labels (core/member_labels.mojo), in
                                           # their own dtype (float64 or int64: `dtype` -1); lane CORE-ADMIT


struct SchemaValue(Copyable, Movable):
    """A named value. `integer` is the EXACT value of an INT (and the 0 / 1 of a BOOL): an int64 travels whole
    (lane ADAPTER-GEN item 2: a float64 alone rounds a whole number above 2**53); `number` is its float64 view.
    `numbers` holds a NUMBERS value's elements (empty for every other kind: an empty List allocates nothing)."""
    var kind: Int
    var number: Float64
    var integer: Int64
    var text: String
    var numbers: List[Float64]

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

    def __init__(out self, kind: Int, number: Float64, integer: Int64, var text: String):
        """A value with its exact integer: an INT's `number` is set to the float64 view of `integer` here."""
        self.kind = kind
        self.number = Float64(Int(integer)) if kind == SCHEMA_VALUE_INT else number
        self.integer = integer
        self.text = text^
        self.numbers = List[Float64]()

    def __init__(out self, var numbers: List[Float64]):
        """A NUMBERS value (a tuple of numbers), owning its elements."""
        self.kind = SCHEMA_VALUE_NUMBERS
        self.number = 0.0
        self.integer = Int64(0)
        self.text = String("")
        self.numbers = numbers^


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


struct SchemaMethod(Copyable, Movable):
    """One public method: its member operation (MEMBER_OP_*), the operation whose training-row output a fit also
    writes (`fit_output`, 0 none), its inputs (SCHEMA_INPUT_* mask), its output form (SCHEMA_OUTPUT_*), dtype
    (MEMBER_F32 ... ; -1 for SCHEMA_OUTPUT_SELF) and role (SCHEMA_ROLE_*). `params`: its KEYWORD parameters
    (RandomForest's `fit(..., feature_importances=False)`; lane CORE-ADMIT), read and checked as a constructor's
    (stage, kind texts, reading) and packed into `options` option words (SCHEMA_PACK_WORD into them), which a fit
    hands the member with MEMBER_FIT_OPTIONS (core/member_host_door.mojo `member_host_fit_named`)."""
    var name: String
    var op: Int
    var fit_output: Int
    var inputs: Int
    var output: Int
    var output_dtype: Int
    var role: Int
    var params: List[SchemaParam]
    var options: Int

    def __init__(out self, var name: String, op: Int, fit_output: Int, inputs: Int, output: Int, output_dtype: Int,
                 role: Int):
        self.name = name^
        self.op = op
        self.fit_output = fit_output
        self.inputs = inputs
        self.output = output
        self.output_dtype = output_dtype
        self.role = role
        self.params = List[SchemaParam]()
        self.options = 0


struct SchemaAttribute(Copyable, Movable):
    """One fitted attribute: where it is stored (SCHEMA_ATTR_*: the export `block` and its row / element `index`,
    or the fitted-shape entry `index`), its rank (0 scalar, 1 vector, 2 matrix) and dtype (MEMBER_*)."""
    var name: String
    var source: Int
    var block: Int
    var index: Int
    var rank: Int
    var dtype: Int

    def __init__(out self, var name: String, source: Int, block: Int, index: Int, rank: Int, dtype: Int):
        self.name = name^
        self.source = source
        self.block = block
        self.index = index
        self.rank = rank
        self.dtype = dtype


struct SchemaEstimator(Movable):
    """One public estimator: its member family and kind, the NEW word count, the words no parameter writes
    (`fixed_*`), the forest slot block (`slot_head` / `slot_count` / `count_word`; slot_count 0: none), its
    parameters in the order the Python door checks them, its methods and its fitted attributes. `function` is the
    callable a refusal of an unknown keyword names (`__init__`; a method's keyword view: its name)."""
    var name: String
    var function: String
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

    def __init__(out self, var name: String, family: Int, kind: Int, words: Int):
        self.name = name^
        self.function = String("__init__")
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
        self.modes = 0
