# SPDX-License-Identifier: Apache-2.0
"""THE ESTIMATOR SCHEMA'S TYPES (lane CAPI, 2026-12-05): the language-neutral description of a public estimator's
hyperparameters, read by core/member_schema.mojo (validate + pack named values into a member's NEW words) and
filled by core/member_schema_table.mojo, which tools/ops/gen_member_schema.py WRITES from core/schema/<family>.json
(the single source of truth; `--check` in tools/ops/merge_checks.sh as `schema`). Nothing here is edited per
estimator: a family lane writes a JSON file and runs the generator.

A VALUE crosses from a caller as (kind, number, text): SCHEMA_VALUE_INT / _FLOAT / _BOOL use `number` (a bool is
0 / 1), _TEXT uses `text`, _NONE neither (capi/mojolearn_core.h MOJOLEARN_VALUE_* mirror these).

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
comptime SCHEMA_VALUE_KINDS = 5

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


struct SchemaValue(Copyable, Movable):
    var kind: Int
    var number: Float64
    var text: String

    def __init__(out self, kind: Int, number: Float64, var text: String):
        self.kind = kind
        self.number = number
        self.text = text^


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


struct SchemaEstimator(Movable):
    """One public estimator: its member family and kind, the NEW word count, the words no parameter writes
    (`fixed_*`), the forest slot block (`slot_head` / `slot_count` / `count_word`; slot_count 0: none) and its
    parameters in the order the Python door checks them."""
    var name: String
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

    def __init__(out self, var name: String, family: Int, kind: Int, words: Int):
        self.name = name^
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
