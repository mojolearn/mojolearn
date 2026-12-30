# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A trained model, written to a file and read back exactly.

NO REFERENCE FILE, AND THE ONLY HONEST WAY TO SAY IT. CatBoost serializes a model
with flatbuffers (`catboost/libs/model/flatbuffers/model.fbs`, written by
`libs/model/model.cpp`) and exports JSON, CoreML, ONNX, PMML, C++ and Python
from `libs/model/model_export/`. None of that is implemented here and none of it
is followed. This file writes a format of our own, and that is DEVIATION 49.
What IS taken from them is the CONTENT
list: an applied model needs the trees, the leaf values in leaf order, and
the quantization borders, which is why their `TModelTrees` carries
`FloatFeatures` (borders included) beside `TreeSplits` and `LeafValues`.
Our `TrainedModel` carries the same things and so does this file.

Before this file there was NO model persistence in this repository at all --
`grep "open(" gbdt/` returned nothing -- so a trained model could not leave
the process.

## WHY TEXT, AND WHY EVERY FLOAT CARRIES ITS BITS

Text, because every fixture in this repository is text (`bench/oracle.txt`,
`bench/minentropy_oracle.txt`) and because a format you can `diff`, `grep`
and read in an error message is worth more here than a compact one. The
record-per-line, keyword-first shape is `bench/oracle.txt`'s.

Bits, because they load with no parsing at all and cannot be misread. The
decimals are exact too: the shortest digits that name the value, by the
core's own integer writer (`core/float_text.mojo`), the same on every
machine, since the whole text is saved and digested
(`checks/model_io_check.mojo` reads both halves back). They were not always:
the runtime's `String(x)`, which wrote them first, was MEASURED over 200,000
random bit patterns per width:

    Float32   917 of 199,223 finite patterns wrong  (0.46%)
    Float64   212 of 199,907 finite patterns wrong  (0.11%)

every one of them off by exactly one ULP, plus a whole class that loses
everything: `String(Float32(1.4e-45))` is `"0.0"`. (CatBoost's own JSON
export sets `FloatNDigits = 9` and `DoubleNDigits = 17` in
`WriteJsonWithCatBoostPrecision`, `libs/helpers/json_helpers.h:22-32`, the
round-trip digit counts.)

So every float is written as TWO halves joined by `/`:

    -0.41702934/bed5834f
     ^ what a human reads   ^ the IEEE-754 bits, which is what is loaded

The loader reads the bits and ignores the decimal for the VALUE, then checks
the decimal agrees with the bits to within one ULP, so a hand-edit of the
readable half cannot diverge from the authoritative half unnoticed. The
one-ULP slack is for files the earlier writer above made; it is not a
tolerance on the model.

## THE RECORDS

    format mojolearn-model 2
    features <n_features> <n_one_hot_flags>
    trees <n_trees>
    losses <n_losses>
    ctr_columns <n>                        (only when n is non-zero)
    feature <f> folds <k> one_hot <0|1> type <float|cat|ctr|tree_ctr>
            nan <as_is|as_false|as_true> borders <n> <tok>...
    ctr_table <column> source <f> type <name> prior_num <tok> prior_denom <tok>
              shift <tok> scale <tok> denom <int> classes <int>
              target_border <int> entries <n>
    ctr_entry <column> <category> <count> [<count> ...]
    combination ... / combination_member ... / combination_group ...
                                           (the combination maps of the tree
                                           CTRs: `gbdt/models/combination_map.mojo`,
                                           `TCombinationMapReader`)
    combination_table <column> source <map ordinal> ...   (the `ctr_table`
                                           fields; its entries are `ctr_entry`
                                           records, one per group of the map.
                                           Tree-CTR columns are the model's
                                           LAST columns, typed `tree_ctr`, and
                                           are not counted in `ctr_columns`)
    tree <t> depth <d> dim <k> weights <0|1>
    split <t> <level> <feature_id> <bin_idx>
    split <t> <level> <feature_id> <bin_idx> split_type take_bin
    leaf <t> <leaf_index> <tok>
    weight <t> <leaf_index> <tok>          (only when weights is 1)
    ntree <t> nodes <n> dim <k> weights <0|1>
    node <t> <i> <feature_id> <bin> <left_subtree> <right_subtree>
    node <t> <i> <feature_id> <bin> <left_subtree> <right_subtree> split_type take_bin
    node <t> <i> <feature_id> <set> <left_subtree> <right_subtree> split_type take_set <w0> ... <w7>
                                           (lane w1070, a category-set node:
                                           <set> is its set's index in the
                                           tree; bit c of the eight 32-bit
                                           words says that category code c
                                           goes LEFT. A reader from before the
                                           record refuses its field count)
    leaf <t> <bin_index> <tok>             (n + 1 leaves x dim values)
    weight <t> <bin_index> <tok64>         (only when weights is 1)
    loss <iteration> <tok64>

`tree`/`split` is the OBLIVIOUS shape and `ntree`/`node` the NON-SYMMETRIC
one (Depthwise and Lossguide, DEVIATION 259); one file holds one shape,
which is their `TModelTrees::IsOblivious()` -- `NonSymmetricStepNodes`
empty or not (`libs/model/model.h:271-273`) -- and a file mixing the two
is refused. A `node` record is one pre-order `TTreeNode`
(`gpu_data/gpu_structures.mojo`): `left_subtree` / `right_subtree` are LEAF
COUNTS, a subtree of 1 is a leaf, the left child's node is `i + 1` and the
right child's `i + left_subtree`, which is the walk `visit_bins` and
`compute_non_symmetric_decision_tree_bins_kernel` both take. A leaf's
`bin_index` is the number of leaves to its left -- their
`NonSymmetricNodeIdToLeafId` numbering, recovered by the walk rather than
written as a second table. The `weight` token is 64-bit on this shape
because `TNonSymmetricTree::LeafWeights` is `TVector<double>`
(`non_symmetric_tree.h:120`). **An oblivious model's bytes do not move**:
no record above this paragraph changed, and an older reader meets `ntree`
as an unknown keyword and REFUSES, which is the right failure for a shape
it cannot apply.

The four header records come first and in that order. Every indexed record
must arrive in ascending, gap-free index order and the counts must add up:
`features`, `trees` and `losses` are declared in the header so a section that
was never written is a load error rather than a shorter model. `depth` is
declared so a tree missing a leaf is a load error rather than a tree with a
hole in it. **An unknown record keyword is an ERROR, not a skipped line**,
which is what keeps a future writer's records from being silently dropped by
an older reader.

`n_one_hot_flags` is 0 or `n_features`, because `TrainedModel.one_hot` is
either empty or one flag per feature and `build_layout` distinguishes the
two by length. The per-feature `one_hot` token is written as 0 when the
vector is absent and read only when the header says the vector is there.

## THE LEAF ORDER IS THE MODEL AND IT IS WRITTEN DOWN

`leaf <t> <i> <tok>` carries `i` explicitly rather than relying on line
order. An oblivious tree's leaf index is `sum over levels of bit_l << l`
with level 0 the LEAST significant bit (see `oblivious_model.mojo`), and
reading the bits the other way round is a PERMUTATION of the right answer:
every total is preserved and every individual prediction is wrong. A
permutation is invisible to any check that sums, so the index is in the file
where a diff can see it, and the loader requires it to be exactly the
position it lands in.

========================== THE CTR SEAM, BUILT =========================
A trained CATEGORICAL model scores raw data through these records. Written
as a plan in this block; this is what landed, and the plan is replaced
rather than annotated.

* The `feature` record's `type` token is `float` for a numeric column,
  `cat` for a one-hot categorical one (its values ARE its bins and its
  splits are equality tests) and `ctr` for a CTR-valued column. A reader
  REFUSES an unknown type by name, so an old reader never half-loads a
  categorical model. `type cat` and the `one_hot` flag must agree, and the
  loader raises if they do not: two spellings of one fact are two chances
  to be wrong.
* The CTR tables go in their own records AFTER the `feature` block and
  before the first `tree`. `ctr_table` matches the reference `TCtrFeature`'s
  `prior_numerator` / `prior_denomerator` (`json_model_helpers.cpp:104-114`)
  plus the `shift`, `scale` and `target_border` of their `TModelCtr`
  (`online_ctr.h:260-266`) and the `CounterDenominator` and
  `TargetClassesCount` of their `TCtrValueTable` (`ctr_value_table.h:104-105`);
  `ctr_entry` is their `ctr_data.hash_map`
  (`json_model_helpers.cpp:440-482`), which for a `FeatureFreq` or
  `Counter` table stores ONE INTEGER per category and not a value. The
  value is formed at apply time by `TModelCtr::Calc`; see
  `gbdt/models/ctr_value_table.mojo` for why the counts and not the values
  are what travels.
* **`ctr_entry` CARRIES THE TARGET-CLASS AXIS, ONE RECORD PER CATEGORY.**
  A `Borders` table's blob is `int[uniqueCategories * TargetClassesCount]`
  (`online_ctr.cpp:910`), so its record carries `classes` counts and
  `entries` stays the CATEGORY count -- the number of `ctr_entry` records,
  not the blob length. `classes` is 0 on a `FeatureFreq` table, where their
  own `TargetClassesCount` default stands, and one count per record. A
  reader that dropped the axis would read a two-class histogram as twice as
  many categories, which is why `entries * max(classes, 1)` is checked
  against the blob it assembled rather than assumed.
* **`ctr_borders` was in the plan and is NOT written**, because in this
  format it would be the same numbers twice. Their `TCtrFeature::Borders`
  exists because a CTR feature is not a `TFloatFeature` in their model and
  carries its own binarization; here a CTR column IS a column of the
  feature table, so its `feature` record already carries exactly those
  borders -- `train()` gives it its own grid
  (`batch_binarized_ctr_calcer.cpp:57-63`, MinEntropy-15 for FeatureFreq)
  and stores it there. A second copy would be a second thing to corrupt.
* A model with no categorical features writes NONE of these records and no
  `split_type` token. That used to come with a byte-identity claim and a
  `format` version pinned at 1; **the version is 2 as of 2026-08-21 and the
  claim is retired**, because the `feature` record grew a mandatory `nan`
  field. It is mandatory rather than trailing-and-conditional on purpose:
  the alternative is a file whose absent field means `AsIs`, and `AsIs` is
  the treatment that REFUSES a NaN. A reader that guessed it would turn a
  model that should reject a NaN row into one that silently scores it in
  the bottom bin.
* `split` grows a TRAILING `split_type take_bin` pair, and only on a
  one-hot split. Their `TBinarySplit` carries `EBinSplitType` as a member
  (`cuda/data/feature.h:38`) and their `ToSplit` sets it from
  `manager.IsCat` (`cuda/methods/helpers.cpp:164-170`); it is trailing and
  conditional here for exactly the byte-identity rule above. The loader
  cross-checks it against the feature's own type, which is their
  `CB_ENSURE(dataSet.IsOneHot(split.FeatureId))`
  (`add_oblivious_tree_model_doc_parallel.cpp:43`).
* `ctr_columns` is the SAFETY field and it predates the tables: a model
  that carries CTR columns and no tables must load as one that still
  REFUSES to score. The refusal lifts because the tables are PRESENT and
  cover every declared CTR column, never because the count went missing.
======================================================================
"""

from std.memory import bitcast
from core.float_text import decimal_float64, numpy_float32_str, schema_float_repr

from gbdt.models.ctr_value_table import (
    TCtrValueTable,
    ctr_type_from_name,
)
from gbdt.models.combination_map import (
    TCombinationCtrs,
    TCombinationMapReader,
    combination_maps_text,
)
from gbdt.models.tensor_ctr_value_table import (
    TFeatureFreqTensorTable,
    TTensorCtrRegistry,
    parse_feature_freq_tensor_table,
)
from gbdt.ctrs.ctr import ctr_type_name
from gbdt.data.quantization import (
    NAN_TREATMENT_AS_FALSE,
    NAN_TREATMENT_AS_IS,
    NAN_TREATMENT_AS_TRUE,
)
from gbdt.models.oblivious_model import (
    BIN_SPLIT_TAKE_BIN,
    BIN_SPLIT_TAKE_GREATER,
    BIN_SPLIT_TAKE_SET,
    SET_SPLIT_WORDS,
    TAdditiveModel,
    TBinarySplit,
    TObliviousTreeModel,
    TObliviousTreeStructure,
)
from gbdt.gpu_data.gpu_structures import TTreeNode
from gbdt.models.non_symmetric_tree import (
    TNonSymmetricTree,
    TNonSymmetricTreeStructure,
)
from gbdt.models.trained_model import TrainedModel


#: The name in the `format` record. A file that does not start with this is
#: not ours and is refused rather than guessed at.
comptime MODEL_TEXT_NAME = "mojolearn-model"

#: Bumped only when a record an OLDER reader needs changes meaning. Adding
#: the CTR records above does not bump it; see THE CTR SEAM.
comptime MODEL_TEXT_VERSION = 2


def nan_treatment_token(treatment: Int) raises -> String:
    """Their `ENanValueTreatment` spellings, lowercased for this format.

    Written for every column including the ones that cannot have NaNs, so
    the field is positional and a reader never has to decide what an absent
    one meant."""
    if treatment == NAN_TREATMENT_AS_IS:
        return String("as_is")
    if treatment == NAN_TREATMENT_AS_FALSE:
        return String("as_false")
    if treatment == NAN_TREATMENT_AS_TRUE:
        return String("as_true")
    raise Error("unknown nan treatment " + String(treatment))


def nan_treatment_from_token(tok: StringSlice) raises -> Int:
    if tok == String("as_is"):
        return NAN_TREATMENT_AS_IS
    if tok == String("as_false"):
        return NAN_TREATMENT_AS_FALSE
    if tok == String("as_true"):
        return NAN_TREATMENT_AS_TRUE
    raise Error(
        "unknown nan treatment '" + String(tok)
        + "'; this reader knows as_is, as_false and as_true and REFUSES"
        " one it does not, because guessing would turn a model that"
        " rejects a NaN into one that scores it"
    )


# ---------------------------------------------------------------------------
# Fixed-width hex, so the columns line up in a diff and a truncated token is
# a length error rather than a different number.
# ---------------------------------------------------------------------------


def _hex_fixed(v: UInt64, digits: Int) -> String:
    var table = String("0123456789abcdef")
    var out = String("")
    for i in range(digits):
        var nib = Int((v >> UInt64((digits - 1 - i) * 4)) & UInt64(0xF))
        out += String(table[byte=nib])
    return out^


def _hex_value(code: Int) raises -> Int:
    if code >= 48 and code <= 57:
        return code - 48
    if code >= 97 and code <= 102:
        return code - 87
    if code >= 65 and code <= 70:
        return code - 55
    raise Error("not a hex digit: byte value " + String(code))


def _parse_hex(s: String, digits: Int) raises -> UInt64:
    if s.byte_length() != digits:
        raise Error(
            "expected " + String(digits) + " hex digits, got '" + s + "'"
        )
    var v = UInt64(0)
    for i in range(digits):
        v = (v << UInt64(4)) | UInt64(_hex_value(ord(String(s[byte=i]))))
    return v


# ---------------------------------------------------------------------------
# Float tokens: `<decimal>/<hex bits>`.
# ---------------------------------------------------------------------------


def f32_token(v: Float32) -> String:
    """`<decimal>/<8 hex digits>`. The decimal is for the reader's eyes: the
    shortest digits that name the float32, the same on every machine (the
    text is saved and digested; core/float_text.mojo)."""
    return (
        numpy_float32_str(v) + "/" + _hex_fixed(UInt64(bitcast[DType.uint32](v)), 8)
    )


def f64_token(v: Float64) -> String:
    """`<decimal>/<16 hex digits>`."""
    return schema_float_repr(v) + "/" + _hex_fixed(bitcast[DType.uint64](v), 16)


def _decimal_agrees_32(text: String, bits: UInt32) raises:
    """The readable half must be the SAME number as the authoritative half,
    to within one ULP (a file written before the decimals were exact may be
    that far off). Non-finite values are skipped: their bits say it all."""
    if ((bits >> UInt32(23)) & UInt32(0xFF)) == UInt32(0xFF):
        return
    var reparsed = bitcast[DType.uint32](Float32(decimal_float64(text)))
    var d = bits - reparsed if bits > reparsed else reparsed - bits
    if d > UInt32(1):
        raise Error(
            "the readable half '" + text + "' and the bits "
            + _hex_fixed(UInt64(bits), 8) + " are different numbers ("
            + String(d) + " ULP apart)"
        )


def _decimal_agrees_64(text: String, bits: UInt64) raises:
    if ((bits >> UInt64(52)) & UInt64(0x7FF)) == UInt64(0x7FF):
        return
    var reparsed = bitcast[DType.uint64](decimal_float64(text))
    var d = bits - reparsed if bits > reparsed else reparsed - bits
    if d > UInt64(1):
        raise Error(
            "the readable half '" + text + "' and the bits "
            + _hex_fixed(bits, 16) + " are different numbers ("
            + String(d) + " ULP apart)"
        )


def parse_f32(tok: String) raises -> Float32:
    var parts = tok.split("/")
    if len(parts) != 2:
        raise Error(
            "malformed float token '" + tok
            + "', want <decimal>/<8 hex digits>"
        )
    var bits = UInt32(_parse_hex(String(parts[1]), 8))
    _decimal_agrees_32(String(parts[0]), bits)
    return bitcast[DType.float32](bits)


def parse_f64(tok: String) raises -> Float64:
    var parts = tok.split("/")
    if len(parts) != 2:
        raise Error(
            "malformed float token '" + tok
            + "', want <decimal>/<16 hex digits>"
        )
    var bits = _parse_hex(String(parts[1]), 16)
    _decimal_agrees_64(String(parts[0]), bits)
    return bitcast[DType.float64](bits)


# ---------------------------------------------------------------------------
# Writing.
# ---------------------------------------------------------------------------


def _ctr_table_records(
    keyword: String, f: Int, tab: TCtrValueTable
) raises -> String:
    """One table's header record under `keyword` (`ctr_table`, or
    `combination_table` for a tree CTR) and its `ctr_entry` records, for
    model column `f`."""
    var out = String("")
    # the TARGET-CLASS AXIS of their blob. 0 on a FeatureFreq table,
    # where their own `TargetClassesCount` default stands; on a Borders
    # table it is the width of every `ctr_entry` record.
    var classes = tab.target_classes_count
    var per_entry = classes if classes > 0 else 1
    if classes < 0:
        raise Error(
            "a CTR table for column " + String(f)
            + " declares a negative target class count"
        )
    if len(tab.counts) % per_entry != 0:
        raise Error(
            "the CTR table for column " + String(f) + " carries "
            + String(len(tab.counts)) + " counts, which is not a whole"
            " number of " + String(per_entry) + "-class histograms"
        )
    var entries = len(tab.counts) // per_entry
    out += (
        keyword + " " + String(f)
        + " source " + String(tab.source_feature)
        + " type " + ctr_type_name(tab.ctr_type)
        + " prior_num " + f32_token(tab.prior_num)
        + " prior_denom " + f32_token(tab.prior_denom)
        + " shift " + f32_token(tab.shift)
        + " scale " + f32_token(tab.scale)
        + " denom " + String(tab.counter_denominator)
        + " classes " + String(classes)
        + " target_border " + String(tab.target_border_idx)
        + " entries " + String(entries) + "\n"
    )
    for c in range(entries):
        var line = (
            String("ctr_entry ") + String(f) + " " + String(c)
        )
        for k in range(per_entry):
            line += " " + String(tab.counts[c * per_entry + k])
        out += line + "\n"
    return out^


def model_text(tm: TrainedModel) raises -> String:
    """The whole file as one String. Split out from `save_model` so a check
    can look at the bytes without touching the filesystem."""
    var n_features = len(tm.fold_counts)
    if len(tm.borders) != n_features:
        raise Error(
            "TrainedModel has " + String(n_features) + " fold counts and "
            + String(len(tm.borders)) + " border lists"
        )
    if len(tm.one_hot) != 0 and len(tm.one_hot) != n_features:
        raise Error(
            "one_hot flags must be empty or one per feature: got "
            + String(len(tm.one_hot)) + " for " + String(n_features)
        )

    var out = String("")
    out += "# mojolearn model. One record per line, keyword first.\n"
    out += "# Every float is <decimal>/<IEEE-754 bits in hex>; the BITS are\n"
    out += "# what is loaded; the decimal is the shortest that names the\n"
    out += "# same value, for a person to read.\n"
    out += "# Format and CTR seam: gbdt/models/model_text.mojo.\n"
    out += (
        String("format ") + String(MODEL_TEXT_NAME) + " "
        + String(MODEL_TEXT_VERSION) + "\n"
    )
    out += (
        String("features ") + String(n_features) + " "
        + String(len(tm.one_hot)) + "\n"
    )
    out += String("trees ") + String(tm.model.size()) + "\n"
    out += String("losses ") + String(len(tm.losses)) + "\n"
    # the model's bias (their `SetBias`, set under `boost_from_average`).
    # Written ONLY when non-zero, the `ctr_columns` rule: a zero-bias
    # model's file stays byte-identical to what this format wrote before
    # the field existed. "Non-zero" is BY BITS (lane/catboost-parity,
    # 2026-09-19): their MAPE constant can be -0.0 (a median landing on a
    # -0.0 target), a bias CatBoost reports and `!= 0.0` would drop.
    # (lane w707b) one token more for every output column past the first
    # where the columns start apart (`bias_rest`).
    if bitcast[DType.uint64](tm.model.bias) != UInt64(0) or len(tm.model.bias_rest) > 0:
        out += String("bias ") + f64_token(tm.model.bias)
        for d in range(len(tm.model.bias_rest)):  # small-loop(the output columns)
            out += " " + f64_token(tm.model.bias_rest[d])
        out += "\n"
    # CTR COLUMN COUNT. Written ONLY when non-zero, so a float-only model's
    # file is byte-identical to what this format wrote before the field
    # existed and the version stays 1 -- the rule THE CTR SEAM sets out.
    #
    # It must travel, and not merely for completeness: `predict_floats`
    # REFUSES a model carrying CTR columns, because a CTR value is a
    # statistic of the learn pool and scoring a new row needs the final CTR
    # tables. A round trip that dropped the count would turn a model that
    # correctly refuses into one that silently scores rows against a grid
    # built for different values. Losing a safety refusal in serialization
    # is worse than losing a leaf.
    if tm.ctr_column_count != 0:
        out += String("ctr_columns ") + String(tm.ctr_column_count) + "\n"
    if len(tm.tensor_ctr_registry.features) != 0:
        if tm.tensor_ctr_registry.first_model_column + len(
            tm.tensor_ctr_registry.features
        ) > n_features:
            raise Error("tensor CTR registry exceeds model feature columns")
        out += (
            String("tensor_ctr_registry ")
            + String(tm.tensor_ctr_registry.first_model_column) + " "
            + String(len(tm.tensor_ctr_registry.features)) + "\n"
        )
        for i in range(len(tm.tensor_ctr_registry.features)):
            out += tm.tensor_ctr_registry.features[i].table.to_text() + "\n"

    # which columns a CTR table stands behind, so the `type` token can say
    # so. A column is `ctr` iff a table names it; the count in the header is
    # a SEPARATE, older field and the two are cross-checked on load.
    var table_of_column = List[Int]()
    for _ in range(n_features):
        table_of_column.append(-1)
    for i in range(len(tm.ctr_tables)):
        var c = tm.ctr_tables[i].column
        if c < 0 or c >= n_features:
            raise Error(
                "a CTR table names column " + String(c) + " of "
                + String(n_features)
            )
        if table_of_column[c] != -1:
            raise Error("two CTR tables name column " + String(c))
        table_of_column[c] = i
    # the tree-CTR columns (feature combinations): the model's last columns
    var n_comb = len(tm.combination_ctrs.tables)
    if n_comb != 0:
        if len(tm.tensor_ctr_registry.features) != 0:
            raise Error(
                "a model carries either a tensor CTR registry or combination"
                " maps, never both"
            )
        tm.combination_ctrs.check(n_features, n_features)
    var first_comb = n_features - n_comb

    for f in range(n_features):
        var is_one_hot = len(tm.one_hot) != 0 and tm.one_hot[f]
        var flag = 1 if is_one_hot else 0
        var kind = String("float")
        var is_tensor_ctr = (
            len(tm.tensor_ctr_registry.features) != 0
            and f >= tm.tensor_ctr_registry.first_model_column
            and f < tm.tensor_ctr_registry.first_model_column
                + len(tm.tensor_ctr_registry.features)
        )
        if is_tensor_ctr:
            if is_one_hot:
                raise Error("a tensor CTR feature cannot be one-hot")
            kind = String("tensor_ctr")
        elif f >= first_comb:
            if is_one_hot or table_of_column[f] >= 0:
                raise Error(
                    "tree-CTR column " + String(f) + " is also flagged"
                    " one-hot or carries a simple CTR table"
                )
            kind = String("tree_ctr")
        elif table_of_column[f] >= 0:
            if is_one_hot:
                raise Error(
                    "column " + String(f) + " is flagged one-hot AND carries"
                    " a CTR table; a one-hot feature has no CTRs, so the"
                    " model text is damaged"
                )
            kind = String("ctr")
        elif is_one_hot:
            kind = String("cat")
        var line = (
            String("feature ") + String(f) + " folds "
            + String(tm.fold_counts[f]) + " one_hot " + String(flag)
            + " type " + kind
            + " nan " + nan_treatment_token(tm.nan_treatment[f])
            + " borders " + String(len(tm.borders[f]))
        )
        for b in range(len(tm.borders[f])):
            line += " " + f32_token(tm.borders[f][b])
        out += line + "\n"

    # the tables, in COLUMN order, each followed by its own entries. Their
    # `ctr_data` is a map keyed by the ctr's identity; ours is keyed by the
    # column, because a column is what this model applies.
    for f in range(n_features):
        var ti = table_of_column[f]
        if ti < 0:
            continue
        out += _ctr_table_records(String("ctr_table"), f, tm.ctr_tables[ti])
    # the tree CTRs: the maps, then one table per tree-CTR column in column
    # order. A model without them writes nothing here, so its file is
    # byte-identical to what this format wrote before they existed.
    if n_comb != 0:
        out += combination_maps_text(tm.combination_ctrs.maps)
        for i in range(n_comb):
            out += _ctr_table_records(
                String("combination_table"), first_comb + i,
                tm.combination_ctrs.tables[i],
            )

    # ---- the NON-SYMMETRIC shape (DEVIATION 259) ----
    for t in range(
        0 if tm.model.is_oblivious() else tm.model.size()
    ):
        ref ns = tm.model.non_symmetric_models[t]
        var n_nodes = len(ns.model_structure.nodes)
        var n_bins = ns.bin_count()
        if len(ns.model_structure.split_types) != n_nodes:
            raise Error(
                "non-symmetric tree " + String(t) + " has " + String(n_nodes)
                + " nodes and " + String(len(ns.model_structure.split_types))
                + " split types"
            )
        if ns.dim < 1:
            raise Error(
                "non-symmetric tree " + String(t) + " has dim "
                + String(ns.dim)
            )
        if len(ns.leaf_values) != n_bins * ns.dim:
            raise Error(
                "non-symmetric tree " + String(t) + " has " + String(n_bins)
                + " bins, dim " + String(ns.dim) + " and "
                + String(len(ns.leaf_values)) + " leaf values"
            )
        var ns_has_weights = 1 if len(ns.leaf_weights) != 0 else 0
        if ns_has_weights == 1 and len(ns.leaf_weights) != n_bins:
            raise Error(
                "non-symmetric tree " + String(t) + " has "
                + String(len(ns.leaf_weights)) + " leaf weights, not "
                + String(n_bins)
            )
        out += (
            String("ntree ") + String(t) + " nodes " + String(n_nodes)
            + " dim " + String(ns.dim) + " weights " + String(ns_has_weights)
            + "\n"
        )
        for i in range(n_nodes):
            ref node = ns.model_structure.nodes[i]
            var line = (
                String("node ") + String(t) + " " + String(i) + " "
                + String(Int(node.feature_id)) + " " + String(Int(node.bin))
                + " " + String(Int(node.left_subtree)) + " "
                + String(Int(node.right_subtree))
            )
            var st = Int(ns.model_structure.split_types[i])
            if st == BIN_SPLIT_TAKE_BIN:
                line += " split_type take_bin"
            elif st == BIN_SPLIT_TAKE_SET:
                # (lane w1070) a category-set node: its `bin` is the index
                # of its set, and the set's eight words follow on the record
                # itself, so every tool that copies a `node` record whole
                # carries the set
                var first = Int(node.bin) * SET_SPLIT_WORDS
                if first + SET_SPLIT_WORDS > len(ns.model_structure.set_words):
                    raise Error(
                        "non-symmetric tree " + String(t) + " node " + String(i)
                        + " names category set " + String(Int(node.bin)) + " of "
                        + String(len(ns.model_structure.set_words) // SET_SPLIT_WORDS)
                    )
                line += " split_type take_set"
                for w in range(SET_SPLIT_WORDS):  # small-loop(the eight words of one set)
                    line += " " + String(Int(ns.model_structure.set_words[first + w]))
            elif st != BIN_SPLIT_TAKE_GREATER:
                raise Error(
                    "non-symmetric tree " + String(t) + " node " + String(i)
                    + " has split type " + String(st)
                    + ", which is neither TakeBin, TakeGreater nor TakeSet"
                )
            out += line + "\n"
        for i in range(n_bins * ns.dim):
            out += (
                String("leaf ") + String(t) + " " + String(i) + " "
                + f32_token(ns.leaf_values[i]) + "\n"
            )
        if ns_has_weights == 1:
            for i in range(n_bins):
                out += (
                    String("weight ") + String(t) + " " + String(i) + " "
                    + f64_token(ns.leaf_weights[i]) + "\n"
                )

    for t in range(tm.model.size() if tm.model.is_oblivious() else 0):
        ref weak = tm.model.weak_models[t]
        var depth = weak.structure.get_depth()
        var n_leaves = 1 << depth
        # A LEAF CARRIES `dim` VALUES, NOT ONE. `dim` is their
        # `OutputDim()` (`oblivious_model.h:130-133`) -- 1 for every
        # single-dimensional loss and `numClasses - 1` for MultiClass --
        # and the values are BIN-MAJOR, `[leaf * dim + d]`, which is the
        # layout `MakeEstimationResult` produces and both apply kernels
        # read. The record index below is that flat index, so a
        # one-dimensional model's bytes do not move.
        if weak.dim < 1:
            raise Error(
                "tree " + String(t) + " has dim " + String(weak.dim)
            )
        var n_values = n_leaves * weak.dim
        var has_weights = 1 if len(weak.leaf_weights) != 0 else 0
        if len(weak.leaf_values) != n_values:
            raise Error(
                "tree " + String(t) + " has depth " + String(depth)
                + ", dim " + String(weak.dim) + " and "
                + String(len(weak.leaf_values))
                + " leaf values, not " + String(n_values)
            )
        if has_weights == 1 and len(weak.leaf_weights) != n_leaves:
            raise Error(
                "tree " + String(t) + " has " + String(len(weak.leaf_weights))
                + " leaf weights, not " + String(n_leaves)
            )
        out += (
            String("tree ") + String(t) + " depth " + String(depth)
            + " dim " + String(weak.dim) + " weights " + String(has_weights)
            + "\n"
        )
        for level in range(depth):
            var line = (
                String("split ") + String(t) + " " + String(level) + " "
                + String(Int(weak.structure.splits[level].feature_id)) + " "
                + String(Int(weak.structure.splits[level].bin_idx))
            )
            # TRAILING AND CONDITIONAL, so a float-only model's bytes do not
            # move. TakeGreater is the absent case because it is every split
            # this format could carry before one-hot splits existed.
            var st = Int(weak.structure.splits[level].split_type)
            if st == BIN_SPLIT_TAKE_BIN:
                line += " split_type take_bin"
            elif st != BIN_SPLIT_TAKE_GREATER:
                raise Error(
                    "tree " + String(t) + " level " + String(level)
                    + " has split type " + String(st)
                    + ", which is neither TakeBin nor TakeGreater"
                )
            out += line + "\n"
        for i in range(n_values):
            out += (
                String("leaf ") + String(t) + " " + String(i) + " "
                + f32_token(weak.leaf_values[i]) + "\n"
            )
        if has_weights == 1:
            for i in range(n_leaves):
                out += (
                    String("weight ") + String(t) + " " + String(i) + " "
                    + f32_token(weak.leaf_weights[i]) + "\n"
                )

    for i in range(len(tm.losses)):
        out += (
            String("loss ") + String(i) + " " + f64_token(tm.losses[i]) + "\n"
        )
    return out^


def save_model(path: String, tm: TrainedModel) raises:
    """Write the model. One `write`, because the file is small and a partial
    file is worse than no file."""
    var text = model_text(tm)
    with open(path, "w") as f:
        f.write(text)


# ---------------------------------------------------------------------------
# Reading.
# ---------------------------------------------------------------------------


def _fields(line: String) raises -> List[String]:
    """Split on spaces, dropping empty pieces (`bench/oracle.txt`'s reader
    does the same, and for the same reason: a doubled space is not a field).
    """
    var out = List[String]()
    for piece in line.split(" "):
        var s = String(piece)
        if s.byte_length() > 0:
            out.append(s)
    return out^


def _expect(t: List[String], i: Int, word: String, kind: String) raises:
    if i >= len(t) or t[i] != word:
        raise Error(
            "a `" + kind + "` record wants '" + word + "' at position "
            + String(i)
        )


def load_model_text(text: String) raises -> TrainedModel:
    """Parse the format above. Strict on purpose: every count in the header
    must be met exactly, every index must be the position it lands in, and
    an unrecognized keyword raises rather than being skipped."""
    var n_features = -1
    var n_flags = -1
    var n_trees = -1
    var n_losses = -1
    var ctr_column_count = 0
    var header_seen = 0

    var fold_counts = List[Int]()
    var one_hot = List[Bool]()
    var borders = List[List[Float32]]()
    var nan_treatment = List[Int]()
    var losses = List[Float64]()
    var model = TAdditiveModel()

    var depths = List[Int]()
    var splits_seen = List[Int]()
    var leaves_seen = List[Int]()
    var weights_seen = List[Int]()
    var weights_declared = List[Int]()
    # the NON-SYMMETRIC shape: one `ntree` per tree, `nodes` declared;
    # `depths`/`splits_seen` hold -1/0 for such a tree so the per-tree
    # lists stay parallel across both shapes
    var ns_nodes_declared = List[Int]()
    var ns_nodes_seen = List[Int]()
    var is_ns = List[Bool]()
    var features_seen = 0
    var trees_seen = 0
    var losses_seen = 0
    var line_no = 0

    # the CTR half
    var feature_kinds = List[String]()
    var ctr_tables = List[TCtrValueTable]()
    var ctr_columns = List[Int]()
    var ctr_sources = List[Int]()
    var ctr_types = List[Int]()
    var ctr_prior_num = List[Float32]()
    var ctr_prior_denom = List[Float32]()
    var ctr_shift = List[Float32]()
    var ctr_scale = List[Float32]()
    var ctr_denom = List[Int]()
    var ctr_classes = List[Int]()
    var ctr_border_idx = List[Int]()
    var ctr_declared = List[Int]()
    var ctr_entries_seen = List[Int]()
    var ctr_counts = List[List[Int]]()
    # the tree CTRs: True for a table read from a `combination_table` record
    var ctr_is_combination = List[Bool]()
    var combination_reader = TCombinationMapReader()
    var tensor_registry_first = -1
    var tensor_registry_declared = 0
    var tensor_tables = List[TFeatureFreqTensorTable]()

    for raw in text.split("\n"):
        line_no += 1
        var line = String(raw)
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var t = _fields(line)
        if len(t) == 0:
            continue
        var kind = t[0]

        try:
            if kind == String("format"):
                if header_seen != 0:
                    raise Error("a second `format` record")
                if len(t) != 3 or t[1] != String(MODEL_TEXT_NAME):
                    raise Error(
                        "not a " + String(MODEL_TEXT_NAME) + " file"
                    )
                if Int(t[2]) != MODEL_TEXT_VERSION:
                    raise Error(
                        "format version " + String(t[2]) + ", this reader"
                        " is version " + String(MODEL_TEXT_VERSION)
                    )
                header_seen = 1
            elif kind == String("features"):
                if header_seen != 1:
                    raise Error("`features` must follow `format`")
                # SAFE INPUT (w463): every record's field count is proven by
                # one compare before its first field is read (a short line
                # read past the end of its field list)
                if len(t) != 3:
                    raise Error("a `features` record has 3 fields")
                n_features = Int(t[1])
                n_flags = Int(t[2])
                if n_features < 0:
                    raise Error("negative feature count")
                if n_flags != 0 and n_flags != n_features:
                    raise Error(
                        "one_hot flag count " + String(n_flags)
                        + " is neither 0 nor " + String(n_features)
                    )
                header_seen = 2
            elif kind == String("trees"):
                if header_seen != 2:
                    raise Error("`trees` must follow `features`")
                if len(t) != 2:
                    raise Error("a `trees` record has 2 fields")
                n_trees = Int(t[1])
                header_seen = 3
            elif kind == String("losses"):
                if header_seen != 3:
                    raise Error("`losses` must follow `trees`")
                if len(t) != 2:
                    raise Error("a `losses` record has 2 fields")
                n_losses = Int(t[1])
                header_seen = 4
            elif kind == String("bias"):
                # their `SetBias` value (`doc_parallel_boosting.h:434`),
                # written only when non-zero -- the same
                # absent-means-default rule as `ctr_columns`, so every
                # file written before boost_from_average landed reads
                # unchanged. A model that carries one and lost it in a
                # round trip would predict the residual, which is why
                # `model_io_check` round-trips a biased model per cell.
                if header_seen != 4:
                    raise Error("`bias` must follow `losses`")
                if len(t) < 2:
                    raise Error("`bias` takes one float token, or one an output column")
                model.bias = parse_f64(String(t[1]))
                model.bias_rest = List[Float64]()
                for d in range(2, len(t)):  # small-loop(the output columns)
                    model.bias_rest.append(parse_f64(String(t[d])))
            elif kind == String("ctr_columns"):
                if header_seen != 4:
                    raise Error("`ctr_columns` must follow `losses`")
                if len(t) != 2:
                    raise Error("a `ctr_columns` record has 2 fields")
                ctr_column_count = Int(t[1])
            elif kind == String("tensor_ctr_registry"):
                if len(t) != 3 or tensor_registry_first != -1:
                    raise Error("malformed or duplicate tensor_ctr_registry")
                tensor_registry_first = Int(t[1])
                tensor_registry_declared = Int(t[2])
                if tensor_registry_first < 0 or tensor_registry_declared < 0:
                    raise Error("negative tensor CTR registry field")
            elif kind == String("feature_freq_tensor"):
                if tensor_registry_first < 0:
                    raise Error("tensor table appears before its registry")
                tensor_tables.append(parse_feature_freq_tensor_table(line))
            elif kind == String("feature"):
                if header_seen != 4:
                    raise Error("a `feature` record before the header ended")
                if len(t) < 12:
                    raise Error("a `feature` record has at least 12 fields")
                if Int(t[1]) != features_seen:
                    raise Error(
                        "features must arrive in order: expected "
                        + String(features_seen) + ", got " + String(t[1])
                    )
                _expect(t, 2, String("folds"), String("feature"))
                _expect(t, 4, String("one_hot"), String("feature"))
                _expect(t, 6, String("type"), String("feature"))
                if (
                    t[7] != String("float")
                    and t[7] != String("cat")
                    and t[7] != String("ctr")
                    and t[7] != String("tensor_ctr")
                    and t[7] != String("tree_ctr")
                ):
                    raise Error(
                        "feature " + String(t[1]) + " has type '" + t[7]
                        + "'. This reader knows float, cat, ctr and tree_ctr, and"
                        " REFUSES a type it does not understand rather than"
                        " guessing at the predicate it implies"
                    )
                var flag_here = Int(t[5]) != 0
                if (t[7] == String("cat")) != flag_here:
                    raise Error(
                        "feature " + String(t[1]) + " says type '" + t[7]
                        + "' and one_hot " + String(t[5])
                        + "; a one-hot column is exactly a `cat` column and"
                        " the two spellings must agree"
                    )
                _expect(t, 8, String("nan"), String("feature"))
                _expect(t, 10, String("borders"), String("feature"))
                fold_counts.append(Int(t[3]))
                if n_flags != 0:
                    one_hot.append(Int(t[5]) != 0)
                feature_kinds.append(t[7])
                nan_treatment.append(nan_treatment_from_token(t[9]))
                var n_b = Int(t[11])
                if len(t) != 12 + n_b:
                    raise Error(
                        "feature " + String(t[1]) + " declares " + String(n_b)
                        + " borders and carries " + String(len(t) - 12)
                    )
                var bs = List[Float32]()
                for i in range(n_b):
                    bs.append(parse_f32(t[12 + i]))
                borders.append(bs^)
                features_seen += 1
            elif (
                kind == String("combination")
                or kind == String("combination_member")
                or kind == String("combination_group")
            ):
                if features_seen != n_features or trees_seen != 0:
                    raise Error(
                        "a `" + kind + "` record belongs between the feature"
                        " block and the first `tree`"
                    )
                _ = combination_reader.feed(t)
            elif kind == String("ctr_table") or kind == String(
                "combination_table"
            ):
                var is_combination = kind == String("combination_table")
                if not is_combination and len(ctr_is_combination) != 0 and (
                    ctr_is_combination[len(ctr_is_combination) - 1]
                ):
                    raise Error(
                        "a `ctr_table` after a `combination_table`: the"
                        " tree-CTR columns are the model's last columns"
                    )
                ctr_is_combination.append(is_combination)
                if features_seen != n_features:
                    raise Error(
                        "a `ctr_table` before the feature block ended: "
                        + String(features_seen) + " of "
                        + String(n_features) + " features so far"
                    )
                if trees_seen != 0:
                    raise Error("a `ctr_table` after the first `tree`")
                _expect(t, 2, String("source"), String("ctr_table"))
                _expect(t, 4, String("type"), String("ctr_table"))
                _expect(t, 6, String("prior_num"), String("ctr_table"))
                _expect(t, 8, String("prior_denom"), String("ctr_table"))
                _expect(t, 10, String("shift"), String("ctr_table"))
                _expect(t, 12, String("scale"), String("ctr_table"))
                _expect(t, 14, String("denom"), String("ctr_table"))
                _expect(t, 16, String("classes"), String("ctr_table"))
                _expect(t, 18, String("target_border"), String("ctr_table"))
                _expect(t, 20, String("entries"), String("ctr_table"))
                if len(t) != 22:
                    raise Error(
                        "a `ctr_table` record has 22 fields, this one has "
                        + String(len(t))
                    )
                var col = Int(t[1])
                if col < 0 or col >= n_features:
                    raise Error(
                        "ctr_table names column " + String(col) + " of "
                        + String(n_features)
                    )
                for k in range(len(ctr_columns)):
                    if ctr_columns[k] == col:
                        raise Error(
                            "two `ctr_table` records for column "
                            + String(col)
                        )
                if len(ctr_columns) != 0 and col <= ctr_columns[
                    len(ctr_columns) - 1
                ]:
                    raise Error(
                        "ctr_table records must arrive in ascending column"
                        " order: " + String(col) + " after "
                        + String(ctr_columns[len(ctr_columns) - 1])
                    )
                ctr_columns.append(col)
                ctr_sources.append(Int(t[3]))
                ctr_types.append(ctr_type_from_name(t[5]))
                ctr_prior_num.append(parse_f32(t[7]))
                ctr_prior_denom.append(parse_f32(t[9]))
                ctr_shift.append(parse_f32(t[11]))
                ctr_scale.append(parse_f32(t[13]))
                ctr_denom.append(Int(t[15]))
                var n_classes = Int(t[17])
                if n_classes < 0 or n_classes == 1:
                    raise Error(
                        "ctr_table declares " + String(n_classes)
                        + " target classes; it is 0 on a FeatureFreq table"
                        " and at least 2 on a Borders one; the model text is"
                        " damaged"
                    )
                ctr_classes.append(n_classes)
                var border_idx = Int(t[19])
                if border_idx < 0:
                    raise Error(
                        "ctr_table declares a negative target_border"
                    )
                ctr_border_idx.append(border_idx)
                var n_entries = Int(t[21])
                if n_entries < 0:
                    raise Error("ctr_table declares a negative entry count")
                ctr_declared.append(n_entries)
                ctr_counts.append(List[Int]())
                ctr_entries_seen.append(0)
            elif kind == String("ctr_entry"):
                if len(ctr_columns) == 0:
                    raise Error("a `ctr_entry` before any `ctr_table`")
                if len(t) < 3:
                    raise Error("a `ctr_entry` record has at least 3 fields")
                var last = len(ctr_columns) - 1
                if Int(t[1]) != ctr_columns[last]:
                    raise Error(
                        "a `ctr_entry` for column " + String(t[1])
                        + " under the `ctr_table` for column "
                        + String(ctr_columns[last])
                    )
                var per_entry = ctr_classes[last] if (
                    ctr_classes[last] > 0
                ) else 1
                if len(t) != 3 + per_entry:
                    raise Error(
                        "a `ctr_entry` record under a table declaring "
                        + String(ctr_classes[last]) + " target classes has "
                        + String(3 + per_entry) + " fields, this one has "
                        + String(len(t))
                    )
                if Int(t[2]) != ctr_entries_seen[last]:
                    raise Error(
                        "column " + String(ctr_columns[last])
                        + " categories must arrive in order: expected "
                        + String(ctr_entries_seen[last]) + ", got "
                        + String(t[2])
                    )
                for k in range(per_entry):
                    ctr_counts[last].append(Int(t[3 + k]))
                ctr_entries_seen[last] += 1
            elif kind == String("tree"):
                if len(t) != 8:
                    raise Error("a `tree` record has 8 fields")
                if Int(t[1]) != trees_seen:
                    raise Error(
                        "trees must arrive in order: expected "
                        + String(trees_seen) + ", got " + String(t[1])
                    )
                _expect(t, 2, String("depth"), String("tree"))
                _expect(t, 4, String("dim"), String("tree"))
                _expect(t, 6, String("weights"), String("tree"))
                var depth = Int(t[3])
                if depth < 0 or depth > 16:
                    raise Error("tree depth " + String(depth) + " is not sane")
                var st = TObliviousTreeStructure()
                var weak = TObliviousTreeModel(st^)
                weak.dim = Int(t[5])
                model.add_weak_model(weak^)
                depths.append(depth)
                splits_seen.append(0)
                leaves_seen.append(0)
                weights_seen.append(0)
                weights_declared.append(Int(t[7]))
                ns_nodes_declared.append(-1)
                ns_nodes_seen.append(0)
                is_ns.append(False)
                trees_seen += 1
            elif kind == String("ntree"):
                # the NON-SYMMETRIC shape (DEVIATION 259). `add_non_symmetric_
                # model` is what refuses a file that mixes the two shapes.
                # (w463) the field count first: `t[1]` was read before it
                if len(t) != 8:
                    raise Error("an `ntree` record has 8 fields")
                if Int(t[1]) != trees_seen:
                    raise Error(
                        "trees must arrive in order: expected "
                        + String(trees_seen) + ", got " + String(t[1])
                    )
                _expect(t, 2, String("nodes"), String("ntree"))
                _expect(t, 4, String("dim"), String("ntree"))
                _expect(t, 6, String("weights"), String("ntree"))
                var n_nodes = Int(t[3])
                # (lane w1089b) the bound is the 32-bit subtree size of a node
                # record (`gpu_structures.mojo`), no longer CatBoost's 65,536
                # leaves: the count allocates nothing here, the node records
                # that must follow it do
                if n_nodes < 0 or n_nodes > 2147483646:
                    raise Error(
                        "non-symmetric tree node count " + String(n_nodes)
                        + " is not sane"
                    )
                var ns = TNonSymmetricTree(
                    TNonSymmetricTreeStructure(), List[Float32](),
                    List[Float64](), Int(t[5]),
                )
                model.add_non_symmetric_model(ns^)
                depths.append(-1)
                splits_seen.append(0)
                leaves_seen.append(0)
                weights_seen.append(0)
                weights_declared.append(Int(t[7]))
                ns_nodes_declared.append(n_nodes)
                ns_nodes_seen.append(0)
                is_ns.append(True)
                trees_seen += 1
            elif kind == String("node"):
                # (w463) the field count before any field, and a tree index
                # below 0 refused as one past the trees (it indexed the
                # per-tree lists from their end)
                if len(t) != 7 and len(t) != 9 and len(t) != 9 + SET_SPLIT_WORDS:
                    raise Error(
                        "a `node` record has 7 fields, 9 with"
                        " `split_type take_bin`, or 17 with `split_type"
                        " take_set` and its eight set words; this one has "
                        + String(len(t))
                    )
                var ti = Int(t[1])
                if ti < 0 or ti >= trees_seen:
                    raise Error("a `node` for tree " + String(ti)
                                + " before its `ntree` record")
                if not is_ns[ti]:
                    raise Error(
                        "tree " + String(ti) + " is oblivious and carries"
                        " a `node` record"
                    )
                if Int(t[2]) != ns_nodes_seen[ti]:
                    raise Error(
                        "tree " + String(ti) + " nodes must arrive in"
                        " pre-order: expected " + String(ns_nodes_seen[ti])
                        + ", got " + String(t[2])
                    )
                var st = BIN_SPLIT_TAKE_GREATER
                if len(t) == 9:
                    _expect(t, 7, String("split_type"), String("node"))
                    if t[8] != String("take_bin"):
                        raise Error(
                            "a `node` record's split_type is `take_bin` or"
                            " nothing at all (TakeGreater); got '" + t[8]
                            + "'"
                        )
                    st = BIN_SPLIT_TAKE_BIN
                elif len(t) == 9 + SET_SPLIT_WORDS:
                    # (lane w1070) a category-set node: `<bin>` is its set's
                    # index in the tree, the eight words follow. The sets
                    # arrive in the nodes' pre-order, one a set node, so an
                    # index is at most the node count
                    _expect(t, 7, String("split_type"), String("node"))
                    if t[8] != String("take_set"):
                        raise Error(
                            "a `node` record of 17 fields has split_type"
                            " `take_set`; got '" + t[8] + "'"
                        )
                    st = BIN_SPLIT_TAKE_SET
                    var set_at = Int(t[4])
                    if set_at < 0 or set_at > ns_nodes_seen[ti]:
                        raise Error(
                            "a `take_set` node names set " + String(t[4])
                            + ": a tree's sets are numbered from 0 in the"
                            " order of its nodes"
                        )
                    ref sets = model.non_symmetric_models[ti].model_structure.set_words
                    while len(sets) < (set_at + 1) * SET_SPLIT_WORDS:  # small-loop(the eight words of one new set)
                        sets.append(UInt32(0))
                    for w in range(SET_SPLIT_WORDS):  # small-loop(the eight words of one set)
                        var word = Int(t[9 + w])
                        if word < 0 or word > 4294967295:
                            raise Error("a `take_set` node's set word is outside 32 bits")
                        sets[set_at * SET_SPLIT_WORDS + w] = UInt32(word)
                # (w463) the 7-, 9- or 17-field count is proven at the record's head
                var fid = Int(t[3])
                var bin = Int(t[4])
                var ls = Int(t[5])
                var rs = Int(t[6])
                if fid < 0 or fid > 65535 or bin < 0 or bin > 65535:
                    raise Error(
                        "node " + String(ns_nodes_seen[ti]) + " of tree "
                        + String(ti) + " has feature/bin outside ui16"
                    )
                # `CB_ENSURE(LeftSubtree >= 1 && RightSubtree >= 1)`
                # (`non_symmetric_tree.h:67`), at load rather than at the
                # first apply
                if ls < 1 or rs < 1 or ls > 2147483647 or rs > 2147483647:
                    raise Error(
                        "node " + String(ns_nodes_seen[ti]) + " of tree "
                        + String(ti) + " has subtree sizes " + String(ls)
                        + "/" + String(rs) + "; each is at least 1 and"
                        " at most 2147483647"
                    )
                model.non_symmetric_models[ti].model_structure.nodes.append(
                    TTreeNode(
                        UInt16(fid), UInt16(bin), UInt32(ls), UInt32(rs)
                    )
                )
                model.non_symmetric_models[
                    ti
                ].model_structure.split_types.append(Int32(st))
                ns_nodes_seen[ti] += 1
            elif kind == String("split"):
                if len(t) != 5 and len(t) != 7:
                    raise Error(
                        "a `split` record has 5 fields, or 7 with"
                        " `split_type take_bin`; this one has "
                        + String(len(t))
                    )
                var ti = Int(t[1])
                if ti < 0 or ti >= trees_seen:
                    raise Error("a `split` for tree " + String(ti)
                                + " before its `tree` record")
                if is_ns[ti]:
                    raise Error(
                        "tree " + String(ti) + " is non-symmetric and"
                        " carries a `split` record"
                    )
                if Int(t[2]) != splits_seen[ti]:
                    raise Error(
                        "tree " + String(ti) + " levels must arrive in"
                        " order: expected " + String(splits_seen[ti])
                        + ", got " + String(t[2])
                    )
                var st = BIN_SPLIT_TAKE_GREATER
                if len(t) == 7:
                    _expect(t, 5, String("split_type"), String("split"))
                    if t[6] != String("take_bin"):
                        raise Error(
                            "a `split` record's split_type is `take_bin` or"
                            " nothing at all (TakeGreater); got '" + t[6]
                            + "'"
                        )
                    st = BIN_SPLIT_TAKE_BIN
                # (w463) the 5-or-7 field count is proven at the record's head
                model.weak_models[ti].structure.splits.append(
                    TBinarySplit(
                        Int32(Int(t[3])), Int32(Int(t[4])), Int32(st)
                    )
                )
                splits_seen[ti] += 1
            elif kind == String("leaf"):
                if len(t) != 4:
                    raise Error("a `leaf` record has 4 fields")
                var ti = Int(t[1])
                if ti < 0 or ti >= trees_seen:
                    raise Error("a `leaf` for tree " + String(ti)
                                + " before its `tree` record")
                if Int(t[2]) != leaves_seen[ti]:
                    raise Error(
                        "tree " + String(ti) + " leaves must arrive in leaf"
                        " order: expected " + String(leaves_seen[ti])
                        + ", got " + String(t[2])
                    )
                if is_ns[ti]:
                    model.non_symmetric_models[ti].leaf_values.append(
                        parse_f32(t[3])
                    )
                else:
                    model.weak_models[ti].leaf_values.append(parse_f32(t[3]))
                leaves_seen[ti] += 1
            elif kind == String("weight"):
                if len(t) != 4:
                    raise Error("a `weight` record has 4 fields")
                var ti = Int(t[1])
                if ti < 0 or ti >= trees_seen:
                    raise Error("a `weight` for tree " + String(ti)
                                + " before its `tree` record")
                if weights_declared[ti] == 0:
                    raise Error(
                        "tree " + String(ti) + " declared no weights and"
                        " carries a `weight` record"
                    )
                if Int(t[2]) != weights_seen[ti]:
                    raise Error(
                        "tree " + String(ti) + " weights must arrive in leaf"
                        " order: expected " + String(weights_seen[ti])
                        + ", got " + String(t[2])
                    )
                if is_ns[ti]:
                    # `TVector<double>` on this shape; a 64-bit token
                    model.non_symmetric_models[ti].leaf_weights.append(
                        parse_f64(t[3])
                    )
                else:
                    model.weak_models[ti].leaf_weights.append(parse_f32(t[3]))
                weights_seen[ti] += 1
            elif kind == String("loss"):
                if len(t) != 3:
                    raise Error("a `loss` record has 3 fields")
                if Int(t[1]) != losses_seen:
                    raise Error(
                        "losses must arrive in order: expected "
                        + String(losses_seen) + ", got " + String(t[1])
                    )
                losses.append(parse_f64(t[2]))
                losses_seen += 1
            else:
                raise Error(
                    "unknown record `" + kind + "`. This reader refuses a"
                    " record it does not understand rather than skipping it,"
                    " so that a newer writer's data is never silently lost"
                )
        except e:
            raise Error("line " + String(line_no) + ": " + String(e))

    if header_seen != 4:
        raise Error(
            "the header is incomplete: a model file needs `format`,"
            " `features`, `trees` and `losses` in that order"
        )
    if features_seen != n_features:
        raise Error(
            "declared " + String(n_features) + " features and carries "
            + String(features_seen)
        )
    if trees_seen != n_trees:
        raise Error(
            "declared " + String(n_trees) + " trees and carries "
            + String(trees_seen)
        )
    if losses_seen != n_losses:
        raise Error(
            "declared " + String(n_losses) + " losses and carries "
            + String(losses_seen)
        )
    for t in range(trees_seen):
        if is_ns[t]:
            ref ns = model.non_symmetric_models[t]
            if ns.dim < 1:
                raise Error(
                    "non-symmetric tree " + String(t) + " declared dim "
                    + String(ns.dim)
                )
            if ns_nodes_seen[t] != ns_nodes_declared[t]:
                raise Error(
                    "non-symmetric tree " + String(t) + " declared "
                    + String(ns_nodes_declared[t]) + " nodes and carries "
                    + String(ns_nodes_seen[t])
                )
            var ns_bins = ns.bin_count()
            # (w463) a declared dim whose leaf count cannot be formed (the
            # product wrapped round to the count the file carries) is refused
            # here, before the dim sizes any prediction buffer
            if ns_bins > 0 and ns.dim > Int.MAX // ns_bins:
                raise Error(
                    "non-symmetric tree " + String(t) + " declared dim "
                    + String(ns.dim) + ", more leaf values than a model holds"
                )
            if leaves_seen[t] != ns_bins * ns.dim:
                raise Error(
                    "non-symmetric tree " + String(t) + " needs "
                    + String(ns_bins * ns.dim) + " leaf values and carries "
                    + String(leaves_seen[t])
                )
            var ns_want_w = ns_bins if weights_declared[t] == 1 else 0
            if weights_seen[t] != ns_want_w:
                raise Error(
                    "non-symmetric tree " + String(t) + " needs "
                    + String(ns_want_w) + " leaf weights and carries "
                    + String(weights_seen[t])
                )
            # THE WALK IS THE STRUCTURAL CHECK: their `VisitBins` raises on
            # a missing subtree and numbers exactly `LeavesCount()` bins
            # when the subtree sizes are consistent, so a node array whose
            # sizes do not add up is caught here and not at apply time
            var visited = ns.model_structure.visit_bins()
            if len(visited) != ns_bins:
                raise Error(
                    "non-symmetric tree " + String(t) + " declares "
                    + String(ns_bins) + " leaves and its node walk visits "
                    + String(len(visited))
                    + "; the subtree sizes are inconsistent"
                )
            continue
        # `dim` values per leaf; see the writer's note on the layout
        # (w463) the dim is proven inside the leaf count's range before the
        # product is formed (a dim near 2**63 >> depth wrapped it round)
        if model.weak_models[t].dim > (Int.MAX >> depths[t]):
            raise Error(
                "tree " + String(t) + " declared dim "
                + String(model.weak_models[t].dim)
                + ", more leaf values than a model holds"
            )
        var want_leaves = (1 << depths[t]) * model.weak_models[t].dim
        if model.weak_models[t].dim < 1:
            raise Error(
                "tree " + String(t) + " declared dim "
                + String(model.weak_models[t].dim)
            )
        if splits_seen[t] != depths[t]:
            raise Error(
                "tree " + String(t) + " declared depth " + String(depths[t])
                + " and carries " + String(splits_seen[t]) + " splits"
            )
        if leaves_seen[t] != want_leaves:
            raise Error(
                "tree " + String(t) + " needs " + String(want_leaves)
                + " leaves and carries " + String(leaves_seen[t])
            )
        # LEAF WEIGHTS ARE PER LEAF, NOT PER VALUE: their `LeafWeights` is
        # `BinCount()` long whatever `Dim` is
        # (`doc_parallel_leaves_estimator.cpp:21-23` CB_ENSUREs exactly
        # that), because a leaf has one weight and `dim` values.
        var want_weights = (
            (1 << depths[t]) if weights_declared[t] == 1 else 0
        )
        if weights_seen[t] != want_weights:
            raise Error(
                "tree " + String(t) + " needs " + String(want_weights)
                + " leaf weights and carries " + String(weights_seen[t])
            )

    # ---- the CTR half, checked as a whole because it is cross-referenced
    var combination_tables = List[TCtrValueTable]()
    for k in range(len(ctr_columns)):
        if ctr_entries_seen[k] != ctr_declared[k]:
            raise Error(
                "ctr_table for column " + String(ctr_columns[k])
                + " declares " + String(ctr_declared[k])
                + " entries and carries " + String(ctr_entries_seen[k])
            )
        # the blob length is entries x the TARGET-CLASS AXIS, checked
        # rather than assumed: a reader that dropped the axis would see a
        # two-class histogram as twice as many categories and every value
        # it produced afterwards would be a different category's
        var per_entry = ctr_classes[k] if ctr_classes[k] > 0 else 1
        if len(ctr_counts[k]) != ctr_declared[k] * per_entry:
            raise Error(
                "ctr_table for column " + String(ctr_columns[k])
                + " declares " + String(ctr_declared[k]) + " entries x "
                + String(per_entry) + " target classes = "
                + String(ctr_declared[k] * per_entry)
                + " counts and carries " + String(len(ctr_counts[k]))
            )
        var want_kind = String("ctr")
        if ctr_is_combination[k]:
            want_kind = String("tree_ctr")
        if feature_kinds[ctr_columns[k]] != want_kind:
            raise Error(
                "column " + String(ctr_columns[k]) + " carries a "
                + want_kind + " table and its `feature` record says type '"
                + feature_kinds[ctr_columns[k]] + "'"
            )
        if ctr_is_combination[k]:
            combination_tables.append(
                TCtrValueTable(
                    ctr_columns[k],
                    ctr_sources[k],
                    ctr_types[k],
                    ctr_prior_num[k],
                    ctr_prior_denom[k],
                    ctr_shift[k],
                    ctr_scale[k],
                    ctr_denom[k],
                    ctr_classes[k],
                    ctr_border_idx[k],
                    ctr_counts[k].copy(),
                )
            )
            continue
        ctr_tables.append(
            TCtrValueTable(
                ctr_columns[k],
                ctr_sources[k],
                ctr_types[k],
                ctr_prior_num[k],
                ctr_prior_denom[k],
                ctr_shift[k],
                ctr_scale[k],
                ctr_denom[k],
                ctr_classes[k],
                ctr_border_idx[k],
                ctr_counts[k].copy(),
            )
        )
    for f in range(features_seen):
        # a table under the wrong keyword was refused above, so a column
        # found here is found under its own kind
        if feature_kinds[f] == String("ctr") or feature_kinds[f] == String(
            "tree_ctr"
        ):
            var found = False
            for k in range(len(ctr_columns)):
                if ctr_columns[k] == f:
                    found = True
            if not found:
                raise Error(
                    "column " + String(f) + " says type " + feature_kinds[f]
                    + " and no table record names it. A CTR column without its"
                    " table cannot score a raw row"
                )
    # `ctr_columns` in the header is the SAFETY count and it is older than
    # the tables. It may exceed the table count -- that is a model which
    # still refuses to score, and refusing is the point -- but it must never
    # be SHORT of it, which would be a file claiming fewer CTR columns than
    # it carries.
    if len(ctr_tables) > ctr_column_count:
        raise Error(
            "the header declares " + String(ctr_column_count)
            + " CTR columns and the file carries " + String(len(ctr_tables))
            + " CTR tables"
        )

    # the tree CTRs: the maps and their tables, checked as one section (the
    # tables fill the model's last columns in order, every table names a map
    # of its own group count). The raw input width is not in the text; the
    # members' features are checked against it where the model is applied.
    var combination_ctrs = TCombinationCtrs()
    combination_ctrs.maps = combination_reader.finish()
    combination_ctrs.tables = combination_tables^
    if len(combination_ctrs.maps) != 0 or len(combination_ctrs.tables) != 0:
        if tensor_registry_first >= 0:
            raise Error(
                "a model carries either a tensor CTR registry or combination"
                " maps, never both"
            )
        # driver-loop: over the model's combination maps (model structure)
        var widest = 0
        for i in range(len(combination_ctrs.maps)):
            widest = max(widest, combination_ctrs.maps[i].max_feature())
        combination_ctrs.check(widest + 1, n_features)
        # driver-loop: over the model's combination maps: every map is used
        for i in range(len(combination_ctrs.maps)):
            var used = False
            for k in range(len(combination_ctrs.tables)):
                if combination_ctrs.tables[k].source_feature == i:
                    used = True
            if not used:
                raise Error(
                    "combination " + String(i) + " has no `combination_table`"
                )

    # their `CB_ENSURE(dataSet.IsOneHot(split.FeatureId))` for a TakeBin
    # split and `CB_ENSURE(!dataSet.IsOneHot(...))` for the other arm
    # (`add_oblivious_tree_model_doc_parallel.cpp:43-47`), run against the
    # feature table this file carries instead of against a live layout.
    for t in range(trees_seen):
        if is_ns[t]:
            ref nsm = model.non_symmetric_models[t]
            for i in range(len(nsm.model_structure.nodes)):
                var nfid = Int(nsm.model_structure.nodes[i].feature_id)
                if nfid < 0 or nfid >= features_seen:
                    raise Error(
                        "non-symmetric tree " + String(t) + " node "
                        + String(i) + " splits on feature " + String(nfid)
                        + " of " + String(features_seen)
                    )
                var n_type = Int(nsm.model_structure.split_types[i])
                var n_is_bin = n_type == BIN_SPLIT_TAKE_BIN
                # a category-set node is on a categorical feature, as a TakeBin one (`ns_node_take_kind`'s rule against
                # a layout): read as TakeGreater it refused every model of a fit with category sets
                var n_is_set = n_type == BIN_SPLIT_TAKE_SET
                if (n_is_bin or n_is_set) != (feature_kinds[nfid] == String("cat")):
                    raise Error(
                        "non-symmetric tree " + String(t) + " node "
                        + String(i) + " is a "
                        + String("TakeBin" if n_is_bin else ("TakeSet" if n_is_set else "TakeGreater"))
                        + " split on feature " + String(nfid)
                        + ", whose type is '" + feature_kinds[nfid] + "'"
                    )
            continue
        ref w = model.weak_models[t]
        for lvl in range(len(w.structure.splits)):
            var fid = Int(w.structure.splits[lvl].feature_id)
            if fid < 0 or fid >= features_seen:
                raise Error(
                    "tree " + String(t) + " level " + String(lvl)
                    + " splits on feature " + String(fid) + " of "
                    + String(features_seen)
                )
            var is_bin = (
                Int(w.structure.splits[lvl].split_type) == BIN_SPLIT_TAKE_BIN
            )
            if is_bin != (feature_kinds[fid] == String("cat")):
                raise Error(
                    "tree " + String(t) + " level " + String(lvl)
                    + " is a "
                    + String("TakeBin" if is_bin else "TakeGreater")
                    + " split on feature " + String(fid)
                    + ", whose type is '" + feature_kinds[fid] + "'"
                )

    # No fit writes both sections (the two-level FeatureFreq trainer writes the registry and no simple CTR; every other
    # trainer the reverse), so a text with both was put together by hand. Refused here, once, for every reader of a
    # model text: the appliers hold no test of their own (lane w1089c).
    if tensor_registry_declared > 0 and len(ctr_tables) != 0:
        raise Error(
            "a model carries either a tensor CTR registry or one-feature CTR"
            " tables, never both"
        )
    if len(tensor_tables) != tensor_registry_declared:
        raise Error(
            "tensor CTR registry declares " + String(tensor_registry_declared)
            + " tables and carries " + String(len(tensor_tables))
        )
    if tensor_registry_first >= 0 and (
        tensor_registry_first + tensor_registry_declared > n_features
    ):
        raise Error("tensor CTR registry exceeds model feature columns")
    var tensor_registry = TTensorCtrRegistry(
        n_features if tensor_registry_first < 0 else tensor_registry_first
    )
    for i in range(len(tensor_tables)):
        var column = tensor_registry.register(tensor_tables[i].copy())
        if column != tensor_registry_first + i:
            raise Error("tensor CTR registry column order is not canonical")
        if feature_kinds[column] != String("tensor_ctr"):
            raise Error("tensor CTR registry column lacks tensor_ctr feature type")
    for f in range(n_features):
        if feature_kinds[f] == String("tensor_ctr") and (
            tensor_registry_first < 0 or f < tensor_registry_first or (
                f >= tensor_registry_first + tensor_registry_declared
            )
        ):
            raise Error("tensor_ctr feature has no registry table")

    # THE HELD-OUT FIELDS ARE NOT IN THE TEXT AND ARE NOT INVENTED HERE.
    # `test_losses` is empty, `stopped_early` is False and
    # `best_iteration` is -1 meaning NOT RECORDED -- a loaded model has no
    # eval set behind it, and deriving a "best iteration" from the learn
    # curve the text does carry would answer a question about held-out
    # loss with a number that never saw a held-out row. Their model file
    # carries no training history either.
    return TrainedModel(
        model^, fold_counts^, one_hot^, borders^, nan_treatment^, losses^,
        List[Float64](), -1, False, ctr_column_count,
        ctr_tables^, tensor_registry^, combination_ctrs^,
    )


def load_model(path: String) raises -> TrainedModel:
    var text: String
    with open(path, "r") as f:
        text = f.read()
    return load_model_text(text)
