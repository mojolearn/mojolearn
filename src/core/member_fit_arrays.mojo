# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT'S KEYWORD ARRAYS (lane lack-a2, 2026-12-07; the brief's GradientBoosting `fit(eval_set, group_id, ...)`):
the arrays a fit method takes BY NAME besides X, y and sample_weight, handed to the member in the MemberCall fields
it already reads. The C caller gives them in the array block of mojolearn_member_call_named (`n_arrays`,
`array_keys`, `arrays`, `ranks`, `shapes`, `array_dtypes`; the WIRE lane's capi change, lack-a2-RESULT.md WIRING W9),
one entry per array, a TUPLE of arrays as its key repeated once per item in order (Python's `eval_set=(X_eval,
y_eval, eval_group_id)`: three entries keyed "eval_set").

  member_fit_arrays(record, keys, views, call, held)    each array checked and put into `call`, in Python's words;
                                                         a cast or a coding lands in `held`, which the caller keeps
                                                         alive until the member's FIT returns

GradientBoosting (gbdt/gbdt_member.mojo, the booster kind) reads:
  eval_set      (X_eval, y_eval) or, for a query-wise loss, (X_eval, y_eval, eval_group_id): `call.eval_x` (float32
                rows x features, cast once from float64 / integers as X is), `call.eval_y` (float32 rows x 1),
                `call.eval_groups` (the held-out rows' query ids); the tuple's length refused in the fit door's words
                (bindings/trees_public_gbdt_fit_door.mojo `_eval_set`), by the loss; with `eval_metric='PFound'` a
                fourth item may name each held-out row's subgroup: `call.eval_subgroups` (`_subgroup_codes`)
  group_id      `call.groups`: int32 / int64 ids as given; TEXT ids coded once by their spelling (equal spellings,
                equal ids: Python's `_group_id_key`), a split group refused here naming its text, as the door names
                it; a float id refused in the door's words (`_group_key`: "... is unsuitable")
  pairs         `call.pairs`: int32 / int64 pairs x 2 as given (the member checks them in the door's words)
  pairs_weight  `call.pairs_weight`: float32 pairs x 1 (cast once from float64)
  subgroup_id   refused in words (the training rows': no loss reads it)
`eval_at` is a number keyword of the fit method (its option word 0; core/schema/gbdt.json), not an array.
GradientBoostingClassifier / GradientBoostingRegressor (lane parity-classic) read eval_set only, one (X_eval, y_eval)
pair (`_adapter_eval_set`). HistGradientBoostingClassifier / HistGradientBoostingRegressor read the same pair as X_val
and y_val, and sample_weight_val, `call.eval_weights` (float32 rows x 1, cast once; a number: nothing;
`_hist_eval_arrays`).
A Pipeline reads stepname__keyword for each step (core/member_fit_keyword.mojo), a step's key by the step's rules, each
step's held-out set its own; a search hands its candidates' fits theirs. Under either a recurrent network's
validation_data goes as held-out rows too (`_validation_data`).
Every other class, or another key, is refused as Python refuses an unexpected keyword.

Python-free. Cost: once per fit given arrays: one compare chain per array, the casts the door makes (once), one pass
over TEXT ids (a hash of each spelling). A fit given none never calls this.
"""
from std.collections import Dict
from std.math import isfinite
from core.abi.abi_core import MemberCall, MemberMatrix
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_core import MEMBER_OP_FIT  # lane capi-root2: the fit that forwards its keywords (RFE)
from core.member_families import MEMBER_FAMILY_SEQUENCE
from core.member_schema_state import MemberSchemaRecord
from core.label_words_impl import id_words_coded  # lane w1068: integer subgroup ids as words
from core.host_parallel import host_parallelize  # lane w1086a2: `_subgroup_codes`, a task over the queries of its rows
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_schema_types import SCHEMA_DTYPE_TEXT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT
from core.member_schema_types import SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_NUMBERS  # lane nf-pa: member_fit_value_arrays
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_NONE  # lane w726
from core.member_schema_types import SCHEMA_VALUE_FLOAT  # audit w726a: a number given as sample_weight_val
from core.admitted_f32_plan import admitted_weight_shape  # lane w726: the one weights-shape refusal
from core.admitted_weights import admitted_weight_number  # audit w726a: the one refusal of a number as a weight
from core.member_lent import lent_owned
from core.member_schema_types import SchemaValue, SCHEMA_ESTIMATOR_CLASSIFIER  # lane capi-root2 (RFE's estimator)
from core.member_schema_cache import schema_estimator_ref  # lane capi-root2 (RFE's estimator's class)
from core.member_schema_text import schema_repr_text, schema_float_repr
from core.member_host_cast import member_host_cast
from core.abi.abi_core import MEMBER_FIT_OPTIONS
# lane w1034: Pipeline.fit's stepname__keyword
from core.member_fit_keyword import (
    member_hands_keywords, member_pipe_array_words, member_pipe_fit_keyword, step_keyword_form, fit_array_key, StepKeyword,
    StepViews, FIT_KEYWORD_OWN, STEP_KEYWORD_VIEW,
)
from core.member_fit_handed import MemberFitViews  # lane w1087: a further step's held-out set, told in words
from core.meta_words import MetaStepWeights, meta_steps_words  # lane w1086a2: `FitArraysHeld.step_given`
# lane old-python-core r2 F8: an eval_set X given as a table (capi/mojolearn_core.h MOJOLEARN_X_TABLE), admitted as X is
from core.admission_table import table_admit, TABLE_X, TABLE_INFO_WORDS
# lane caps-behind-c: the fit's other keyword arrays given as tables of Arrow number columns
from core.arrow_table_plan import table_numeric_array

#: the query-wise losses, whose held-out set carries its query ids (the door's `grouped`)
comptime _GROUPED: StaticString = "QueryRMSE,PairLogit,YetiRank,lambdarank,rank_xendcg"

#: `cols` of a keyword array's view that holds ONE NUMBER (rank 0; rows 1), never a vector of one value (cols 1): only a
#: key `fit_array_takes_number` names is handed one (audit w726a)
comptime FIT_ARRAY_NUMBER = -1


@always_inline
def fit_array_takes_number(key: String) -> Bool:
    """The fit keyword array `key` may be one number, every row's value: the held-out rows' weights, as scikit-learn's
    `_check_sample_weight` takes one (sample_weight itself: capi `_strided_in`)."""
    return key == "sample_weight_val"


struct FitArraysHeld(Movable):
    """What a fit's keyword arrays needed converted (float32 casts, coded TEXT ids): owned here, read by the member
    through `call`'s views during FIT; the caller names it again after FIT returns."""
    var eval_x: List[Float32]
    var eval_y: List[Float32]
    var eval_weights: List[Float32]
    var pairs_weight: List[Float32]
    var groups: List[Int64]
    var eval_groups: List[Int64]
    var eval_subgroups: List[Float32]
    #: an eval_set X given as a table: its dense float32 X, keys and info rows (core/admission_table.mojo)
    var eval_table: List[UInt64]
    #: lane caps-behind-c: the other keyword arrays given as tables of Arrow number columns, admitted
    #: (core/arrow_table_plan.mojo `table_numeric_array`); empty for every other fit
    var tables: List[List[UInt64]]
    #: lane nf-pa: the fit keyword arrays given as keyword VALUES (`member_fit_value_arrays`): integer ids / pairs
    #: and the float64 words of each other one, owned here until the member's FIT returns; empty otherwise
    var value_ints: List[List[Int64]]
    var value_words: List[List[Float64]]
    #: lane w726: the NUL-ended UTF-8 values of each one given as a list of str (y_val's labels, text ids)
    var value_texts: List[List[UInt8]]
    #: lane w1086a2: the keywords of a Pipeline's or a search's steps given as arrays by name, whose row weights, group
    #: ids and (the merge with lane w1087) arrays' words the member reads where this keeps them (core/meta_words.mojo THE
    #: WEIGHTS GO BY VIEW; core/member_fit_handed.mojo THEY GO BY VIEW); empty for every other fit
    var step_given: MetaStepWeights
    #: lane w1087: the float32 words of the held-out sets of a Pipeline's further steps (`keep`; their ids are in
    #: `value_ints`, their tables in `tables`); empty for every other fit
    var step_words: List[List[Float32]]

    def __init__(out self):
        self.step_given = MetaStepWeights()
        self.tables = List[List[UInt64]]()
        self.value_ints = List[List[Int64]]()
        self.value_words = List[List[Float64]]()
        self.value_texts = List[List[UInt8]]()
        self.eval_x = List[Float32]()
        self.eval_y = List[Float32]()
        self.eval_weights = List[Float32]()
        self.pairs_weight = List[Float32]()
        self.groups = List[Int64]()
        self.eval_groups = List[Int64]()
        self.eval_subgroups = List[Float32]()
        self.eval_table = List[UInt64]()
        self.step_words = List[List[Float32]]()

    def keep(mut self, mut other: Self):
        """What a further step's arrays needed converted, kept with this fit's: the words' buffers do not move."""
        _kept(self.step_words, other.eval_x)
        _kept(self.step_words, other.eval_y)
        _kept(self.step_words, other.eval_weights)
        _kept(self.step_words, other.pairs_weight)
        _kept(self.step_words, other.eval_subgroups)
        var groups = List[Int64]()
        swap(groups, other.groups)
        self.value_ints.append(groups^)
        var eval_groups = List[Int64]()
        swap(eval_groups, other.eval_groups)
        self.value_ints.append(eval_groups^)
        var table = List[UInt64]()
        swap(table, other.eval_table)
        self.tables.append(table^)


def _kept(mut kept: List[List[Float32]], mut words: List[Float32]):
    var taken = List[Float32]()
    swap(taken, words)
    kept.append(taken^)


def _eval_x(view: MemberMatrix, mut call: MemberCall, mut held: FitArraysHeld) raises:
    """The held-out X into `call.eval_x`: cast once as X is (`member_host_cast`), or, given as a table (lane
    old-python-core r2 F8), admitted as the call's X is (`table_admit`, named "eval_set X" as the old fit door named
    it): its dense float32 X, and its non-numeric columns' keys for the member (`call.eval_x_text` / `_info`)."""
    if (view.dtype & TABLE_X) == 0:
        call.eval_x = member_host_cast(view, True, held.eval_x)
        return
    var t = table_admit("eval_set X", view.data, held.eval_table)
    call.eval_x = MemberMatrix(t.dense, t.rows, t.cols, MEMBER_F32)
    if t.keyed > 0 and t.rows > 0:
        call.eval_x_text = MemberMatrix(t.keys, t.keyed, t.rows, MEMBER_I64)
        call.eval_x_text_info = MemberMatrix(t.info, t.keyed, TABLE_INFO_WORDS, MEMBER_I64)


def _eval_first(keys: List[String], i: Int) -> Bool:
    """Array `i` is the first item of an eval_set (a Pipeline's steps may each be given one: lane w1087)."""
    if not keys[i].endswith("eval_set"):
        return False
    for j in range(i):  # small-loop(the keyword arrays before it)
        if keys[j] == keys[i]:
            return False
    return True


def _tables_given(keys: List[String], views: List[MemberMatrix]) -> Bool:
    """Some keyword array other than eval_set's X (its first item, admitted as X is: `_eval_x`) is given as a table.
    One bit test per array, once per fit given arrays."""
    for i in range(len(keys)):  # small-loop(the keyword arrays of one fit)
        if (views[i].dtype & TABLE_X) != 0 and not _eval_first(keys, i):
            return True
    return False


def _tables_admitted(keys: List[String], views: List[MemberMatrix], mut held: FitArraysHeld) raises -> List[MemberMatrix]:
    """The keyword arrays with each one given as a table (other than eval_set's X) admitted as Arrow number columns
    (lane caps-behind-c: core/arrow_table_plan.mojo `table_numeric_array`, the old door's pyarrow / Polars array read;
    was refused by name here): eval_set's y, group_id, pairs, pairs_weight as the C-order array the member's own
    casts read; every other view as given. Only for a fit that gives such a table (`_tables_given`)."""
    var admitted = List[MemberMatrix]()
    for i in range(len(keys)):  # small-loop(the keyword arrays of one fit)
        if (views[i].dtype & TABLE_X) != 0 and views[i].data != 0 and not _eval_first(keys, i):
            var words = List[UInt64]()
            var t = table_numeric_array(keys[i], views[i].data, 0, words)
            held.tables.append(words^)  # the elements' buffer does not move with the list that holds it
            admitted.append(MemberMatrix(t.address, t.rows, t.cols, t.dtype))
        else:
            admitted.append(views[i])
    return admitted^


def _loss_of(keys: List[String], values: List[SchemaValue]) -> String:
    """The loss of the GradientBoosting made by name with named values `keys` / `values` (the state's own, or a META's
    nested estimator's as its record keeps them): the name in its `loss_function` text, before any ':'; the schema
    default 'RMSE' when not given."""
    for k in range(len(keys)):  # small-loop(the named values of one state, once per fit given arrays)
        if keys[k] == "loss_function" and values[k].kind == SCHEMA_VALUE_TEXT:
            return String(values[k].text.split(":")[0])
    return String("RMSE")


def _metric_given(keys: List[String], values: List[SchemaValue]) -> Bool:
    """(lane w1068) Whether the GradientBoosting made by name with these values has an `eval_metric` (PFound: the
    constructor refuses any other)."""
    for i in range(len(keys)):  # small-loop(the named values of one state)
        if keys[i] == "eval_metric":
            return values[i].kind == SCHEMA_VALUE_TEXT
    return False


def _grouped(loss: String) -> Bool:
    var names = String(_GROUPED).split(",")
    for k in range(len(names)):  # small-loop(the five query-wise losses)
        if String(names[k]) == loss:
            return True
    return False


def _text_values(view: MemberMatrix) raises -> List[String]:
    """The `rows` NUL-ended UTF-8 values of a TEXT view, in order (each copied once)."""
    var count = view.rows * (view.cols if view.cols > 0 else 1)
    var values = List[String](capacity=count)
    var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=view.data)
    var at = 0
    for _ in range(count):  # small-loop(the ids of one keyword array, once per fit)
        var stop = at
        while src[unsafe_offset=stop] != 0:  # small-loop(the bytes of one id)
            stop += 1
        values.append(String(from_utf8=Span(unsafe_ptr=src.unsafe_offset(at), length=stop - at)))
        at = stop + 1
    return values^


def _ids(view: MemberMatrix, mut held: List[Int64]) raises -> MemberMatrix:
    """A query-id array as the member reads it (`_group_sizes`: int32 / int64, rows x 1): integers as given (their
    decimal spellings are equal exactly when they are); TEXT ids coded by spelling, a split group refused here naming
    its text (the door's words); a float id refused as the door's `_group_key` refuses it."""
    var dtype = view.dtype & 255
    if not view.given():
        return view
    if dtype == MEMBER_I32 or dtype == MEMBER_I64:
        return view
    if dtype == MEMBER_F32 or dtype == MEMBER_F64:
        var first = Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data)[]) if (
            dtype == MEMBER_F32) else MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)[]
        raise Error("mojolearn: group_id[0] object (" + schema_float_repr(first) + ") is unsuitable "
            + "(should be string or integral type)")
    if dtype != SCHEMA_DTYPE_TEXT:
        raise Error("TypeError: mojolearn core: a query id array is int32, int64 or TEXT, got dtype " + String(dtype))
    var values = _text_values(view)
    var codes = Dict[String, Int]()
    var ended = List[Bool]()
    held = List[Int64](capacity=len(values))
    var last = -1
    for i in range(len(values)):  # small-loop(the ids of one keyword array, once per fit)
        var code = codes.get(values[i], -1)
        if code < 0:
            code = len(ended)
            codes[values[i]] = code
            ended.append(False)
        elif code != last and ended[code]:
            raise Error("mojolearn: group Ids are not consecutive: the rows of group " + schema_repr_text(values[i])
                + " are split into more than one run (row " + String(i) + "); CatBoost requires every group's rows "
                + "to be contiguous")
        if last >= 0 and code != last:
            ended[last] = True
        last = code
        held.append(Int64(code))
    return MemberMatrix(Int(held.unsafe_ptr()), len(held), 1, MEMBER_I64)


def _subgroup_codes(groups: MemberMatrix, view: MemberMatrix, mut held: List[Float32]) raises -> MemberMatrix:
    """(lane w1068) The held-out rows' subgroup ids (integers or strings, as CatBoost's; rows x 1) as each row's number
    within its query (`groups`: the query ids, already read by `_ids`): 0 for the first subgroup met in a query, 1 for
    the next. Two rows of one query have the same number when their ids are equal, which is all the PFound metric reads.
    Once per fit given them: one hash a row, a query's rows in order (a query's numbers follow its rows), the queries
    across the host's cores. (Text ids are first coded in row order, one table for the array, as `_ids` codes them.)"""
    var dtype = view.dtype & 255
    var n = view.rows * max(view.cols, 1)
    if not view.given() or n != groups.rows * max(groups.cols, 1):
        raise Error("mojolearn: Length of eval_subgroup_id=" + String(n if view.given() else 0)
            + " and length of eval_group_id=" + String(groups.rows * max(groups.cols, 1)) + " are different.")
    var ids: List[Int]
    if dtype == MEMBER_I32 or dtype == MEMBER_I64:
        ids = id_words_coded(view.data, 0 if dtype == MEMBER_I64 else 1, n)
    elif dtype == SCHEMA_DTYPE_TEXT:
        var values = _text_values(view)
        var codes = Dict[String, Int]()
        ids = List[Int](capacity=n)
        for i in range(n):  # small-loop(the ids of one keyword array, once per fit)
            var code = codes.get(values[i], -1)
            if code < 0:
                code = len(codes)
                codes[values[i]] = code
            ids.append(code)
    else:
        raise Error("mojolearn: eval_subgroup_id must hold strings or integers")
    var queries = id_words_coded(groups.data, 0 if (groups.dtype & 255) == MEMBER_I64 else 1, n)
    # THE QUERIES ARE THE UNITS (lane w1086a2; one pass over every row in turn before): a subgroup's number is its order of
    # first appearance within its query, a chain over that query's rows, and no query reads another's. The rows are split
    # into contiguous tasks over the host's cores; each numbers the queries that BEGIN in its rows, to their ends, so every
    # row is written once and the numbers are the ones a pass in row order writes.
    held = List[Float32](length=n, fill=Float32(0.0))
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var over = List[Int32](length=max(tasks, 1), fill=Int32(0))  # (a task's own word: a query of too many subgroups)
    var over_at = Int(over.unsafe_ptr())
    var held_at = Int(held.unsafe_ptr())

    def _numbered(t: Int) {imm ids, imm queries, imm n, imm chunk, imm held_at, imm over_at}:
        var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=held_at)
        var i = t * chunk
        var hi = min(i + chunk, n)
        while i < hi and i > 0 and queries[i] == queries[i - 1]:  # driver-loop: the rest of a query that began in an earlier task's rows (that task's)
            i += 1
        while i < hi:  # driver-loop: over the queries that begin in this task's rows
            var met = Dict[Int, Int]()
            var query = queries[i]
            while i < n and queries[i] == query:  # driver-loop: one query's rows in order (the chain)
                var code = met.get(ids[i], -1)
                if code < 0:
                    code = len(met)
                    if code >= 16777216:
                        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=over_at)[unsafe_offset=t] = Int32(1)
                        return
                    met[ids[i]] = code
                dst[unsafe_offset=i] = Float32(code)
                i += 1

    if tasks <= 1:
        _numbered(0)
    else:
        host_parallelize(_numbered, tasks)
    for t in range(len(over)):  # small-loop(one word a task)
        if over[t] != 0:
            raise Error("mojolearn: a held-out query holds more than 16777216 subgroups")
    _ = len(over)  # written through `over_at` above
    return MemberMatrix(Int(held.unsafe_ptr()), n, 1, MEMBER_F32)


def _adapter_eval_set(cls: String, y_labels: Bool, keys: List[String], views: List[MemberMatrix],
                      mut call: MemberCall, mut held: FitArraysHeld) raises:
    """GradientBoostingClassifier / GradientBoostingRegressor.fit(X, y, sample_weight=None, eval_set=None) (lane
    parity-classic; bindings/trees_public_gbdt_fit_door.mojo `adapter_classifier_fit` / `adapter_regressor_fit` and
    `_adapter_eval`): ONE (X_eval, y_eval) pair (two entries keyed "eval_set"; a one-pair list arrives as its pair).
    The classifier's y_eval labels are handed RAW in `call.eval_y`; the fit's label step maps them onto the training
    classes right after its one encode of y (core/member_host_door.mojo `_eval_label_codes`: a label outside them, or
    labels of another kind, refused in the door's words; int32 codes, as the member reads the fit's own). The
    regressor's y_eval is checked as the door's `_regression_target` checks it (nonempty, one column, finite). Once per
    fit given eval_set: no pass over the training labels here (lane parity-classic2 W4 removed the extra encode); the
    regressor one finiteness pass over y_eval."""
    var items = List[Int]()
    for i in range(len(keys)):  # small-loop(the keyword arrays of one fit)
        if keys[i] != "eval_set":
            raise Error("TypeError: " + cls + ".fit() got an unexpected keyword argument '" + keys[i] + "'")
        items.append(i)
    if len(items) != 2:
        raise Error("eval_set must be (X_eval, y_eval) or a one-pair list")
    var y = views[items[1]]
    if y.given() and y.cols <= 0:
        y.cols = 1
    if y_labels:
        # the RAW eval labels, as given: the fit's own label step maps them onto THIS fit's classes right after its one
        # encode of y (core/member_host_door.mojo `_eval_label_codes`, lane parity-classic2 W4: the training labels
        # are encoded once per fit, never a second time here)
        if not y.given():
            raise Error("eval_set contains labels outside the training vocabulary")
        call.eval_y = y
    else:
        if not y.given() or y.rows == 0 or y.cols != 1:
            raise Error("eval_set y must be nonempty one-dimensional targets")
        call.eval_y = member_host_cast(y, True, held.eval_y)
        var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call.eval_y.data)
        for i in range(call.eval_y.rows):  # native input marshaling: the door's finiteness pass, once per fit
            if not isfinite(p[unsafe_offset=i]):
                raise Error("eval_set y must be finite")
    if views[items[0]].rows == 0:
        # (lane w726) as GradientBoosting's (`_fit_arrays_of`): a zero-row X_eval is never read as "no eval_set"
        raise Error("mojolearn: eval_set X has no rows")
    _eval_x(views[items[0]], call, held)


def _hist_eval_arrays(cls: String, y_labels: Bool, rkeys: List[String], rvalues: List[SchemaValue],
                      keys: List[String], views: List[MemberMatrix], mut call: MemberCall,
                      mut held: FitArraysHeld) raises:
    """The HistGradientBoosting pair's fit(X, y, sample_weight=None, *, X_val=None, y_val=None,
    sample_weight_val=None) (lane w520-s4a): scikit-learn's keyword-only X_val / y_val are the held-out pair, checked as
    eval_set's, and sample_weight_val (lane w726; it was refused) the held-out rows' weights: one per row of X_val, in
    scikit-learn's words (`_check_sample_weight`), cast once to float32 into `call.eval_weights`; that they are finite,
    non-negative and not all zero is checked where they are summed (gbdt/gbdt_member.mojo `_fit_body`,
    `gbdt_weights_check`: one pass). Without them every held-out row counts alike, whatever the training rows' weights,
    as in scikit-learn; one NUMBER (audit w726a) weighs every held-out row alike, so their weighted average is the plain
    one: it is checked as an array of it is and nothing is filled or handed on. sample_weight_val without X_val is
    refused where scikit-learn ignores it in silence, and the pair with early_stopping=False in scikit-learn's words.
    Once per fit given one of the three."""
    var x_at = -1
    var y_at = -1
    var w_at = -1
    for i in range(len(keys)):  # small-loop(the keyword arrays of one fit)
        if keys[i] == "X_val":
            x_at = i
        elif keys[i] == "y_val":
            y_at = i
        elif keys[i] == "sample_weight_val":
            w_at = i
        else:
            raise Error("TypeError: " + cls + ".fit() got an unexpected keyword argument '" + keys[i] + "'")
    if x_at < 0:
        raise Error("ValueError: " + String("y_val" if y_at >= 0 else "sample_weight_val")
            + " is provided, but X_val was not provided.")
    if y_at < 0:
        raise Error("ValueError: X_val is provided, but y_val was not provided.")
    var pair_keys: List[String] = ["eval_set", "eval_set"]
    var pair_views: List[MemberMatrix] = [views[x_at], views[y_at]]
    _adapter_eval_set(cls, y_labels, pair_keys, pair_views, call, held)
    if w_at >= 0 and views[w_at].cols == FIT_ARRAY_NUMBER:
        var one = member_host_cast(MemberMatrix(views[w_at].data, 1, 1, views[w_at].dtype), True, held.eval_weights)
        if one.dtype != MEMBER_F32:
            raise Error("TypeError: " + cls + ".fit(): sample_weight_val is a number or an array of numbers")
        admitted_weight_number("sample_weight_val",
                               MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=one.data)[])
        _ = len(held.eval_weights)  # read through `one` above
    elif w_at >= 0:
        var w = views[w_at]
        # (a vector is n x 1; an array with no address or no column holds no weight)
        _ = admitted_weight_shape(2 if w.cols > 1 else 1, w.rows if w.data != 0 and w.cols == 1 else 0,
                                  call.eval_x.rows)
        call.eval_weights = member_host_cast(w, True, held.eval_weights)
    for k in range(len(rkeys)):  # small-loop(the named values of one state, once per such fit)
        if rkeys[k] == "early_stopping" and rvalues[k].kind == SCHEMA_VALUE_BOOL and rvalues[k].number == 0.0:
            raise Error("ValueError: X_val and y_val are passed to fit while at the same time early_stopping is "
                + "False. When passing X_val and y_val to fit,early_stopping should be set to either 'auto' or True.")


def _validation_data(y_labels: Bool, views: List[MemberMatrix], mut call: MemberCall, mut held: FitArraysHeld) raises:
    """The validation_data of a recurrent network that a Pipeline or a search fits (lane w1087; the network's own fit reads
    it in its array block): (X_val, y_val) or (X_val, y_val, lengths_val) in the call's views of held-out rows, which the
    member reads as that block (sequence/sequence_member.mojo `_fit_c_views`): X_val and the lengths as float32, a
    classifier's y_val as given, coded by the fit's classes as an eval_set's is, a regressor's as float32. Once per fit
    given it."""
    if len(views) != 2 and len(views) != 3:
        raise Error("ValueError: validation_data must be (X_val, y_val) or (X_val, y_val, lengths_val)")
    if not views[0].given() or not views[1].given():
        raise Error("ValueError: validation_data's X_val and y_val hold no sequence")
    call.eval_x = member_host_cast(views[0], True, held.eval_x)
    var y = views[1]
    if y.cols <= 0:
        y.cols = 1
    if y_labels and y.cols > 1 and (y.dtype & 256) == 0:
        y = MemberMatrix(y.data, y.rows * y.cols, 1, y.dtype)  # (a label a step: a vector of them, row after row)
    call.eval_y = y if y_labels else member_host_cast(y, True, held.eval_y)
    if len(views) == 3:
        if views[2].rows != views[0].rows or max(views[2].cols, 1) != 1:
            raise Error("ValueError: lengths must hold one length per sequence (" + String(views[0].rows) + ")")
        call.eval_weights = member_host_cast(views[2], True, held.eval_weights)


def member_fit_arrays(record: MemberSchemaRecord, keys: List[String], views: List[MemberMatrix],
                      mut call: MemberCall, mut held: FitArraysHeld) raises:
    """The fit's keyword arrays `keys[i]` / `views[i]` into `call` (module note), refused in Python's words. Called
    once per fit given arrays, after X, y and the weights are in `call`; `held` stays alive past the member's FIT."""
    if len(keys) == 0:
        return
    if _tables_given(keys, views):
        var admitted = _tables_admitted(keys, views, held)
        _member_fit_arrays_admitted(record, keys, admitted, call, held)
        return
    _member_fit_arrays_admitted(record, keys, views, call, held)


def member_fit_value_arrays(record: MemberSchemaRecord, x_cols: Int, mut keys: List[String],
                            mut values: List[SchemaValue], mut fit_keys: List[String],
                            mut fit_views: List[MemberMatrix], mut held: FitArraysHeld) raises:
    """A FIT'S KEYWORD ARRAYS GIVEN AS KEYWORD VALUES (lane nf-pa, wave 4; box run 0083 parity_a inputs row 2): an
    adapter that hands group_id / pairs / pairs_weight / subgroup_id as a named ARRAY or NUMBERS value (the generated
    Mojo adapter's `fit(group_id=...)`) had them read by the schema as the "ignored" array-block params they are, so
    the grouping was silently dropped (a group_id under RMSE was fitted, never refused). Each such value leaves `keys`
    / `values` and joins the fit's keyword arrays (`fit_keys` / `fit_views`), read by `member_fit_arrays` exactly as
    the C array block is: ids and pairs given as numbers are the integers they spell (a non-integral id keeps its
    float64 view, which `_ids` refuses in CatBoost's words), pairs_weight, X_val and sample_weight_val their float64
    words, a list of str (y_val's labels, text ids) its texts, a number given as sample_weight_val a view of cols
    FIT_ARRAY_NUMBER. eval_set is a tuple of arrays, which one value cannot carry: refused by name, never dropped; so is
    any other value that is no array (a None is not given). One compare chain per keyword, once per fit; nothing for a
    fit with no such keyword. The class is the state's (`record`), or the estimator's an RFE forwards its keywords to
    (`_forwarded_to`; audit w726a: a group_id given to RFE.fit as a value was still dropped); only the GradientBoosting
    and (lane w726: their X_val, y_val and sample_weight_val were dropped here) HistGradientBoosting classes declare
    array-block params (core/schema/gbdt.json), so every other class returns at once (its keywords are its own).
    `x_cols`: the fit's features, the width of an X_val given flat (the Mojo adapter's List[Float64])."""
    var nested = _forwarded_to(record)
    var cls = schema_estimator_ref(record.nested_index[nested])[].name.copy() if nested >= 0 else record.name.copy()
    var piped = record.index >= 0 and member_hands_keywords(schema_estimator_ref(record.index)[].family,
                                                            schema_estimator_ref(record.index)[].kind)
    if not (piped or cls.startswith("GradientBoosting") or cls.startswith("HistGradientBoosting")):
        return
    var j = 0
    while j < len(keys):  # small-loop(the fit's keywords)
        var whole = keys[j].copy()
        var key = whole.copy()
        if piped:  # (lane w1034a: Pipeline.fit's stepname__X_val, .. of a gradient boosting)
            var cut = whole.rfind("__")
            key = String(whole[byte=cut + 2:]) if cut >= 0 else String("")
        var kind = values[j].kind
        if kind == SCHEMA_VALUE_NONE or not fit_array_key(key):
            j += 1
            continue
        if piped:
            var path = List[Int]()
            var own = StepKeyword()
            var place = 0
            if (member_pipe_fit_keyword(record, whole, path, own) != FIT_KEYWORD_OWN
                    or step_keyword_form(own, place) != STEP_KEYWORD_VIEW):
                j += 1
                continue
            cls = schema_estimator_ref(own.index)[].name.copy()
        if key == "eval_set":
            raise Error("TypeError: mojolearn core: eval_set is a tuple of arrays (X_eval, y_eval[, eval_group_id]); "
                + "give its arrays as the fit's keyword arrays, each keyed \"eval_set\", not as one keyword value")
        if key == "validation_data":
            raise Error("TypeError: mojolearn core: validation_data is a tuple of arrays (X_val, y_val[, lengths_val]); "
                + "give its arrays as the fit's keyword arrays, each keyed \"" + whole + "\", not as one keyword value")
        if kind == SCHEMA_VALUE_TEXT and len(values[j].texts) > 0:
            var rows = len(values[j].texts)
            var bytes = List[UInt8]()
            for k in range(rows):  # small-loop(the texts of one keyword value, once per fit)
                var spelled = values[j].texts[k].as_bytes()
                for b in range(len(spelled)):  # small-loop(the bytes of one text)
                    bytes.append(spelled[b])
                bytes.append(UInt8(0))
            fit_views.append(MemberMatrix(Int(bytes.unsafe_ptr()), rows, 1, SCHEMA_DTYPE_TEXT))
            held.value_texts.append(bytes^)  # the elements' buffer does not move with the list that holds it
            fit_keys.append(whole^)
            _ = keys.pop(j)
            _ = values.pop(j)
            continue
        if fit_array_takes_number(key) and (kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_INT
                                            or kind == SCHEMA_VALUE_BOOL):
            var number = List[Float64](length=1, fill=values[j].number)
            fit_views.append(MemberMatrix(Int(number.unsafe_ptr()), 1, FIT_ARRAY_NUMBER, MEMBER_F64))
            held.value_words.append(number^)  # the element's buffer does not move with the list that holds it
            fit_keys.append(whole^)
            _ = keys.pop(j)
            _ = values.pop(j)
            continue
        if kind != SCHEMA_VALUE_ARRAY and kind != SCHEMA_VALUE_NUMBERS:
            raise Error("TypeError: " + cls + ".fit(): " + key + " is an array, not one value")
        var owned = lent_owned(values[j])  # float64 words, once per fit (a float32 view widened exactly)
        var count = len(owned.numbers)
        var cols = owned.cols if owned.cols > 0 else 1
        if key == "pairs" and owned.cols <= 0:
            cols = 2  # a flat list of (winner, loser) pairs
        elif key == "X_val" and owned.cols <= 0:
            cols = max(x_cols, 1)  # a flat list of rows as wide as the fit's X
        if count % cols != 0:
            raise Error("ValueError: mojolearn: " + key + " holds " + String(count) + " values, not whole rows of "
                + String(cols))
        var integral = key != "pairs_weight" and key != "X_val" and key != "sample_weight_val"
        # an INTEGERS value's own int64 elements (audit w726a: ids and labels above 2^53 were read through their float64
        # views, where neighbours are equal), taken as they are
        var exact = integral and count > 0 and len(owned.exact) == count
        if integral and not exact:
            for k in range(count):  # small-loop(the ids of one keyword value, once per fit)
                var v = owned.numbers[k]
                if not isfinite(v) or v != Float64(Int64(v)):
                    integral = False
                    break
        if exact:
            var ids = owned.exact.copy()
            fit_views.append(MemberMatrix(Int(ids.unsafe_ptr()), count // cols, cols, MEMBER_I64))
            held.value_ints.append(ids^)  # the elements' buffer does not move with the list that holds it
        elif integral:
            var ints = List[Int64](capacity=count)
            for k in range(count):  # small-loop(the ids of one keyword value, once per fit)
                ints.append(Int64(owned.numbers[k]))
            fit_views.append(MemberMatrix(Int(ints.unsafe_ptr()), count // cols, cols, MEMBER_I64))
            held.value_ints.append(ints^)  # the elements' buffer does not move with the list that holds it
        else:
            var words = owned.numbers.copy()
            fit_views.append(MemberMatrix(Int(words.unsafe_ptr()), count // cols, cols, MEMBER_F64))
            held.value_words.append(words^)
        fit_keys.append(whole^)
        _ = keys.pop(j)
        _ = values.pop(j)


def _member_fit_arrays_admitted(record: MemberSchemaRecord, keys: List[String], views: List[MemberMatrix],
                                mut call: MemberCall, mut held: FitArraysHeld) raises:
    """`member_fit_arrays` after its keyword tables are admitted."""
    if record.index >= 0 and member_hands_keywords(schema_estimator_ref(record.index)[].family,
                                                   schema_estimator_ref(record.index)[].kind):
        # Pipeline.fit's stepname__keyword (lane w1034), and a search's (lane w1069): the first option words of its
        # member's fit; a gradient boosting's held-out set, group ids and pairs in this call's views, by that
        # step's rules, which the Pipeline hands it. Lane w1087: scikit-learn hands every step what it is named. The call
        # holds the held-out set of the first classifier given one, whose labels the fit's own encoding of y codes
        # (core/member_host_door.mojo `member_held_out_codes`); every other step's, laid out the same way in a call of its
        # own, is told in words (`MemberFitViews.words`). Once per step given some
        var stepped = List[StepViews]()
        var given = member_pipe_array_words(record, keys, views, call.x.rows, stepped)
        var coded = False
        for s in range(len(stepped)):  # small-loop(the steps given some: one or two)
            ref step = stepped[s].step
            ref se = schema_estimator_ref(step.index)[]
            var classifies = se.role == SCHEMA_ESTIMATOR_CLASSIFIER
            if classifies and not coded and stepped[s].held_out():
                coded = True
                var splitter = call.groups
                _fit_arrays_of(se.name, classifies, step.index, step.keys, step.values, stepped[s].keys, stepped[s].views,
                               call, held)
                if "group_id" in stepped[s].keys:  # (audit w1069a: the step's, never the groups a search's own splitter reads)
                    call.group_ids = call.groups
                    call.groups = splitter
                continue
            var own = MemberCall(call.route)
            var own_held = FitArraysHeld()
            _fit_arrays_of(se.name, classifies, step.index, step.keys, step.values, stepped[s].keys, stepped[s].views, own,
                           own_held)
            own.group_ids = own.groups
            var at = stepped[s].at
            given.words[at] = MemberFitViews(own, len(given.words[at]) > 0).words(classifies and own.eval_y.given())
            held.keep(own_held)
        # (the merge of lanes w1086a2 and w1087) `given` OWNS the row weights, the group ids and the arrays' words that the
        # option words made of it name by address (core/meta_words.mojo THE WORDS OF ONE KEYWORD): it is kept with this
        # fit's other buffers BEFORE the words are made, and their keeper names it after the member's FIT (capi
        # `fit_held.step_given`). Their buffers do not move with it
        held.step_given = given^
        var told = meta_steps_words(held.step_given) if held.step_given.count() > 0 else List[Float64]()
        held.value_words.append(told^)
        ref words = held.value_words[len(held.value_words) - 1]
        if len(words) > 0:
            call.flags |= MEMBER_FIT_OPTIONS
            call.params = Int(words.unsafe_ptr())
            call.param_count = len(words)
        return
    var nested = _forwarded_to(record)
    if nested >= 0:
        # lane capi-root2 (checks-a gap 3): RFE.fit(**fit_params) hands its estimator's fit-keyword ARRAYS to the
        # estimator, as the old package did (bindings/member_rfe_boundary_door.mojo `rfe_fit_keywords`; its test
        # test_rfe_gbdt_fit_params.py): checked and laid out by THE NESTED ESTIMATOR'S rules and words (its class, its
        # loss, a classifier's raw labels), put into this META call's views; the META's fit lends them to every
        # round's fit and the final fit, the held-out X restricted to the round's columns
        # (x_prep/prep_select_run.mojo `rfe_member_fit` -> core/member_set_run.mojo `member_fit_extras_apply`)
        var ni = record.nested_index[nested]
        ref ne = schema_estimator_ref(ni)[]
        _fit_arrays_of(ne.name, ne.role == SCHEMA_ESTIMATOR_CLASSIFIER, ni, record.nested_keys[nested],
                       record.nested_values[nested], keys, views, call, held)
        return
    _fit_arrays_of(record.name, record.y_labels, record.index, record.keys, record.values, keys, views, call, held)


def _forwarded_to(record: MemberSchemaRecord) raises -> Int:
    """The position (in the META record's `nested_index`) of the estimator a fit forwards its keywords to (the fit
    method's `fit_keywords_of`: RFE's `estimator`, its one nested estimator), -1 for every other state. A few
    compares once per fit given arrays."""
    if record.index < 0 or len(record.nested_index) != 1:
        return -1
    ref e = schema_estimator_ref(record.index)[]
    if member_hands_keywords(e.family, e.kind):
        return -1  # (a Pipeline of one step: its keywords name the step; a search's go by the same rules)
    for i in range(len(e.methods)):  # small-loop(the estimator's methods, once per fit given arrays)
        if e.methods[i].op == MEMBER_OP_FIT and e.methods[i].fit_keywords_of >= 0:
            return 0
    return -1


def _fit_arrays_of(cls: String, y_labels: Bool, index: Int, rkeys: List[String], rvalues: List[SchemaValue],
                   keys: List[String], views: List[MemberMatrix], mut call: MemberCall,
                   mut held: FitArraysHeld) raises:
    """The fit's keyword arrays checked by the rules of class `cls` (its named values `rkeys` / `rvalues`, schema
    estimator `index`; `y_labels` its y is labels) and put into `call` (module note). Once per fit given arrays."""
    if cls == "GradientBoostingClassifier" or cls == "GradientBoostingRegressor":
        _adapter_eval_set(cls, y_labels, keys, views, call, held)
        return
    if cls == "HistGradientBoostingClassifier" or cls == "HistGradientBoostingRegressor":
        _hist_eval_arrays(cls, y_labels, rkeys, rvalues, keys, views, call, held)
        return
    if keys[0] == "validation_data" and schema_estimator_ref(index)[].family == MEMBER_FAMILY_SEQUENCE:
        _validation_data(y_labels, views, call, held)
        return
    if cls != "GradientBoosting":
        raise Error("TypeError: " + cls + ".fit() got an unexpected keyword argument '" + keys[0] + "'")
    var eval_items = List[Int]()
    for i in range(len(keys)):  # small-loop(the keyword arrays of one fit)
        ref key = keys[i]
        if key == "eval_set":
            eval_items.append(i)
        elif key == "group_id":
            call.groups = _ids(views[i], held.groups)
        elif key == "pairs":
            # a key is an array the caller passed: an empty one is refused, never read as "no pairs" (the door's
            # words, bindings/trees_public_gbdt_fit_door.mojo:1077); once per fit
            if views[i].rows == 0:
                raise Error("mojolearn: pairs is empty")
            call.pairs = views[i]
        elif key == "pairs_weight":
            call.pairs_weight = member_host_cast(views[i], True, held.pairs_weight)
        elif key == "subgroup_id":
            # (lane w1049) CatBoost's subgroup ids are read by its PFound metric alone (a document counts only when
            # its subgroup has not appeared earlier in the query's ranking), which this library computes on the held-out
            # rows (lane w1068: the eval_set's fourth item); the words of core/schema/gbdt.json
            raise Error("NotImplementedError: mojolearn: subgroup_id is read by no training loss, only by the PFound "
                + "metric: with eval_metric='PFound' give the held-out rows' subgroups in "
                + "eval_set=(X_eval, y_eval, eval_group_id, eval_subgroup_id)")
        else:
            raise Error("TypeError: GradientBoosting.fit() got an unexpected keyword argument '" + key + "'")
    if len(eval_items) == 0:
        return
    var grouped = _grouped(_loss_of(rkeys, rvalues))
    if grouped and len(eval_items) == 4 and not _metric_given(rkeys, rvalues):
        raise Error("NotImplementedError: mojolearn: eval_set's fourth item, eval_subgroup_id, is read by the PFound "
            + "metric only: pass eval_metric='PFound', or eval_set=(X_eval, y_eval, eval_group_id)")
    if grouped and len(eval_items) != 3 and len(eval_items) != 4:
        raise Error("mojolearn: grouped validation needs eval_set=(X_eval, y_eval, eval_group_id)")
    if not grouped and len(eval_items) != 2:
        raise Error("mojolearn: eval_set must be (X_eval, y_eval)")
    if views[eval_items[0]].rows == 0:
        # a zero-row X_eval is refused, never read as "no eval_set" (gbdt/gbdt_member.mojo tests eval_x.rows > 0);
        # the door's words, bindings/trees_public_gbdt_fit_door.mojo:1215 (its feature-count check, :1211, stays the
        # member's, gbdt/gbdt_member.mojo `eval_set X has ... features`); once per fit
        raise Error("mojolearn: eval_set X has no rows")
    _eval_x(views[eval_items[0]], call, held)
    var y = views[eval_items[1]]
    if y.given() and y.cols <= 0:
        y.cols = 1
    call.eval_y = member_host_cast(y, True, held.eval_y)
    if grouped:
        call.eval_groups = _ids(views[eval_items[2]], held.eval_groups)
        if len(eval_items) == 4:
            call.eval_subgroups = _subgroup_codes(call.eval_groups, views[eval_items[3]], held.eval_subgroups)
