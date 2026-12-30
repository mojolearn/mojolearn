# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE UNION KIND'S RUN (lane w25-pipeline, 2026-12-12): scikit-learn's FeatureUnion (core/meta_words.mojo
META_UNION 19) and the body ColumnTransformer shares (META_COLUMNS 20: the same entries, each over its own columns,
plus the remainder entry). The nested members are the entries that are estimators (not 'drop' / 'passthrough'), in
entry order, in the META state's own `plans` / `states`, so export, import, the restore walk, digest, archive, clone
and `name__param` get / set_params are the META machinery's. Imports no META member.

THE WORDS (the plan entry's settings words): [0] the entry count S, then per entry five words and its payload:
[code, weight, selection, payload count, payload...]. code: the entry's nested plan index, UNION_DROP (-1) or
UNION_PASSTHROUGH (-2); weight: its transformer_weights value (1.0: none given; scikit-learn multiplies only when one
is given, and 1.0 multiplies to the same bits); selection: UNION_SEL_ALL (every column: FeatureUnion's every entry),
UNION_SEL_INDICES (payload: the column indices as given, a negative one counted from the end), UNION_SEL_SLICE
(payload: start, stop, step, each UNION_NONE for None), UNION_SEL_MASK (payload: one 0 / 1 word per column) or
UNION_SEL_REMAINDER (ColumnTransformer's remainder: every column no other entry selects, ascending). The selections
are resolved against X's column count once per fit or call (`union_columns`), never per row.

FIT: the entries are INDEPENDENT UNITS: fitted as ONE member set over the caller's X (core/member_set_run.mojo
`member_set_fit`: the GIL-free kinds on host workers, every core), each entry drawing its columns (the set's column
draw; ensemble/ensemble_member.mojo `_fit_union`). AN EMPTY SELECTION (lane w35-core; `_entry_empty`): an entry that
selects no column is left unfitted (nested state 0) and gives no column to transform or OUTPUTS, as scikit-learn's
`_iter(skip_empty_columns=True)`. TRANSFORM (`union_transform`): each entry's columns (X itself for
every column), its transform in its own dtype (a passthrough entry: the selected columns as float32), multiplied by
its weight in that dtype (scikit-learn's `_transform_one`: `res * weight`), then placed side by side in the caller's
dst in its dtype (scikit-learn's hstack: float32 when every block is float32, else float64; `union_out_dtype`). The
entries run on host tasks, one per entry, when every estimator entry's kind is GIL-free (else one after the other on
the calling thread, as the member set runs such kinds); a failed entry is run again on the calling thread to raise
its own words. THE DEVICE HAND-OFF (lane w29-device-io, `_union_device`): with a hand-off X or dst (handed only when
every estimator entry transforms on the device: `union_mask`'s MEMBER_DEVICE_X_TRANSFORM | _DST_TRANSFORM) the column
gathers, the entries' transforms and the side-by-side placement with the weights run on the device (core/
member_device_io.mojo `member_handoff_columns`): FeatureUnion's concatenation and ColumnTransformer's column gather
never visit the host.

A SPARSE ANSWER (lane w1108; `union_transform_csr`): where an entry answers a sparse matrix, scikit-learn's hstack is one. A
FeatureUnion's always; a ColumnTransformer's where its fit found the share of stored entries under sparse_threshold
(`union_sparse_decided`), and a dense matrix otherwise. The entries' blocks are then joined as ONE CSR, a sparse one by its
entries and a dense one by its values that are not zero, on the device where the entries leave their blocks there, and it
stays there for a next step that reads a CSR there. No dense block of the joined width is made.

A TABLE X WITH COLUMNS OF TEXTS (lane w938a; `MemberCall.x_text`, core/admission_table.mojo): an entry that takes them
(MEMBER_X_TEXTS: an encoder, or a composition that holds one) is handed its own columns' keys beside its gathered block,
even an entry over every column (each encoder writes its codes into its block, so no two entries share one); a column of
texts selected by an entry that reads numbers, or by 'passthrough' (the answer is one matrix of numbers), is refused in
words, and one no entry selects, or 'drop' does, is not read. The variant of the fit and of the transform that does this
(`texts`) is chosen once per fit or call: a table of numbers, and any other X, compiles to the statements it had.
"""
from std.memory import unsafe_memcpy
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_call_staged, member_outputs,
    member_output_dtype, member_unsupported, member_dtype_bytes,
    MEMBER_F32, MEMBER_F64, MEMBER_OP_TRANSFORM, MEMBER_COLS_ZERO_WIDTH,
    MEMBER_CAN_FIT, MEMBER_CAN_TRANSFORM, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_NOTICES,
    MEMBER_BORROWS_FIT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_IGNORES_Y, MEMBER_Y_OPTIONAL,
)
from core.member_abi import (
    member_said_sparse, MEMBER_DEVICE_DST_CSR, MEMBER_OUTPUTS_ENTRIES, MEMBER_OUTPUTS_ENTRIES_F32, MEMBER_OUTPUTS_SPARSE,
)
from core.member_chain import member_step_dtype, member_step_width  # ONE BODY: what a fitted member's answer is
from core.member_chain import STEP_ENTRIES, member_entries_said, member_step_csr, member_step_texts, member_step_through
from ensemble.csr_join import CsrPart, csr_dense_part, csr_join_host, csr_join_slots, csr_part, csr_slots_fields
from core.member_chain import member_step_answer  # an entry's rows in its own type
from core.member_csr_x import CsrSlots, CsrStep, csr_in_slots, csr_own_asked, csr_slots_asked
from core.member_convert import member_convert
from core.sparse_result import dense_nonzeros  # a sparse block's stored entries
from core.result_array import ResultArray  # an entry's own training output (`union_transform_held`)
from core.host_parallel import host_parallelize
from core.member_abi import MEMBER_DEVICE_X_TRANSFORM, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_HOME_HANDOFF
from core.member_abi import MEMBER_X_TEXTS  # lane w938a: a table X with columns of texts
from core.member_abi import member_x_told  # what an entry that asks trees of its own is told of X
from core.member_abi import MEMBER_X_DOCUMENTS  # audit w1095a: a union of text vectorizers
from core.member_csr_x import member_documents_given
from core.member_abi import MEMBER_CAN_CLASSIFIER, MEMBER_I32  # an entry that reads y as classes
from core.admission_table import TableColumns, table_select, table_columns_numbers
from core.device_route import DeviceRoute
from core.member_device_io import (
    MemberHandoff, member_is_handoff, member_handoff_route, member_handoff_new, member_handoff_input,
    member_handoff_columns, member_identity_columns, member_handoff_read_view, member_handoffs_free,
    member_handoff_put, member_device_x, member_handoff_home, member_handoff_routes_match,
)

comptime UNION_ENTRIES = 0
comptime UNION_HEAD = 1
comptime UNION_ENTRY_WORDS = 4
comptime UNION_DROP = -1
comptime UNION_PASSTHROUGH = -2
comptime UNION_SEL_ALL = 0
comptime UNION_SEL_INDICES = 1
comptime UNION_SEL_SLICE = 2
comptime UNION_SEL_MASK = 3
comptime UNION_SEL_REMAINDER = 4
#: lane w28-compose: columns by NAME (a DataFrame's): payload [first, count, then count resolved column indices], `first`
#: / `count` the names' place in the transformers value's names table (its `texts`), the indices written by the fit's
#: admission from the fit's feature names (ensemble/meta_admit_union.mojo `meta_columns_renew`; -1: not resolved)
comptime UNION_SEL_NAMES = 5
#: a ColumnTransformer's words end in two more: [sparse_threshold, 1 when its fit decided on a sparse answer]
#: (`union_sparse_decided`; sparse_output_, saved and loaded with the words)
comptime UNION_TAIL_WORDS = 2
#: a slice bound given as None
comptime UNION_NONE = -9.0e18

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


struct UnionPlan(Movable):
    """A union's entries read once from its words (`union_parse`): each entry's code, weight, selection and
    payload."""
    var codes: List[Int]
    var weights: List[Float64]
    var sels: List[Int]
    var payloads: List[List[Float64]]
    var sparse: Bool  # a ColumnTransformer whose fit decided on a sparse answer (its tail words; False for FeatureUnion)
    var tailed: Bool  # the words end in a ColumnTransformer's two tail words

    def __init__(out self):
        self.sparse = False
        self.tailed = False
        self.codes = List[Int]()
        self.weights = List[Float64]()
        self.sels = List[Int]()
        self.payloads = List[List[Float64]]()

    def count(self) -> Int:
        return len(self.codes)


def union_parse(words: List[Float64]) raises -> UnionPlan:
    """The entries of a union's words (module note), refused in the ABI's words when malformed. Once per fit, call or
    sizing (a handful of words per entry)."""
    var bad = String("mojolearn: internal error (please report it): a FeatureUnion / ColumnTransformer member's entry words are malformed")
    if len(words) < UNION_HEAD:
        raise Error(bad)
    var count = Int(words[UNION_ENTRIES])
    var out = UnionPlan()
    var at = UNION_HEAD
    for _ in range(count):  # small-loop(the union's entries)
        if at + UNION_ENTRY_WORDS > len(words):
            raise Error(bad)
        var k = Int(words[at + 3])
        if k < 0 or at + UNION_ENTRY_WORDS + k > len(words):
            raise Error(bad)
        out.codes.append(Int(words[at]))
        out.weights.append(words[at + 1])
        out.sels.append(Int(words[at + 2]))
        var payload = List[Float64](capacity=k)
        for j in range(k):  # small-loop(one entry's payload words)
            payload.append(words[at + UNION_ENTRY_WORDS + j])
        out.payloads.append(payload^)
        at += UNION_ENTRY_WORDS + k
    if at + UNION_TAIL_WORDS == len(words):
        out.tailed = True
        out.sparse = words[at + 1] != 0.0
    elif at != len(words):
        raise Error(bad)
    return out^


def union_sparse_decided(plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                         x: MemberMatrix, given: MemberCall) raises -> List[Float64]:
    """THE SPARSE ANSWER OF A ColumnTransformer, decided by its fit on the fit's rows `x` (scikit-learn's
    `fit_transform`: sparse_output_ is whether the share of stored entries, every entry of a dense block and the nonzero
    ones of a sparse block, is under sparse_threshold): `words` with the decision in the tail. No sparse block, or a
    dense share that already reaches the threshold, decides without a transform; else the sparse blocks are transformed
    once and counted by the entries they store (`_stored_in_parts`; an entry whose member writes its sparse answer as dense
    rows by those that are not zero, core/sparse_result.mojo `dense_nonzeros`). The weights do not matter: a stored entry
    is counted whatever it is multiplied by. `given`: the fit's call (its table's columns of texts, when it has some). Once per
    fit."""
    var out = words.copy()
    var u = union_parse(words)
    if not u.tailed:
        return out^
    var decision = len(out) - 1
    out[decision] = 0.0
    var threshold = words[decision - 1]
    var only = words.copy()  # the sparse entries alone, unweighted
    var dense_cols = 0
    var sparse_cols = 0
    var entries = True  # every sparse entry writes its entries itself
    var at = UNION_HEAD
    for e in range(u.count()):  # small-loop(the entries)
        var code = u.codes[e]
        var held = 0
        var answers = False
        if code != UNION_DROP:
            var cols = union_columns(u, e, x.cols)
            if not _entry_empty(u, e, cols, states):
                if code == UNION_PASSTHROUGH:
                    held = len(cols)
                else:
                    var asked = member_call_of(plans[code], states[code])
                    held = member_step_width(plans[code], asked, MEMBER_OP_TRANSFORM)
                    answers = member_said_sparse(plans[code], asked)
                    entries = entries and (not answers or member_entries_said(plans[code], masks[code], asked, STEP_ENTRIES))
        only[at + 1] = 1.0
        if answers:
            sparse_cols += held
        else:
            dense_cols += held
            only[at] = Float64(UNION_DROP)
        at += UNION_ENTRY_WORDS + len(u.payloads[e])
    var total = Float64(x.rows * (dense_cols + sparse_cols))
    var stored = x.rows * dense_cols
    if sparse_cols == 0 or x.rows <= 0 or Float64(stored) / total >= threshold:
        return out^
    if entries:
        stored += _stored_in_parts(plans, masks, states, only, x, given)
    elif member_is_handoff(x):
        stored += _stored_entries[DType.float32](plans, masks, states, only, x, given, sparse_cols, MEMBER_F32)
    else:
        stored += _stored_entries[DType.float64](plans, masks, states, only, x, given, sparse_cols, MEMBER_F64)
    out[decision] = 1.0 if Float64(stored) / total < threshold else 0.0
    return out^


def _stored_entries[D: DType](plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                              x: MemberMatrix, given: MemberCall, cols: Int, word: Int) raises -> Int:
    """The nonzero entries of the union `words` names over `x` (`cols` columns wide), its rows written once in the
    type `word` (a hand-off X's come home as float32)."""
    var call = MemberCall(plans[0].route, 0)
    call.x = x
    var block = List[Scalar[D]](length=x.rows * cols, fill=Scalar[D](0))
    call.dst = MemberMatrix(Int(block.unsafe_ptr()), x.rows, cols, word)  # (the member ABI's one form of an output)
    if given.x_text.rows > 0:
        # (lane w938a: a table's rows are given whole, never by an index: `x` is the fit's X)
        call.x_text = given.x_text
        call.x_text_info = given.x_text_info
        union_transform[True](plans, masks, states, words, call)
    else:
        union_transform[False](plans, masks, states, words, call)
    return dense_nonzeros(block, x.rows, cols, 0, cols)


def union_words_ok(words: List[Float64], plans: Int) -> Bool:
    """The words parse and name every nested plan once, in entry order."""
    try:
        var u = union_parse(words)
        var next = 0
        for e in range(u.count()):  # small-loop(the entries)
            var code = u.codes[e]
            if code < 0:
                if code != UNION_DROP and code != UNION_PASSTHROUGH:
                    return False
                continue
            if code != next:
                return False
            next += 1
        return next == plans
    except:
        return False


def _own_columns(u: UnionPlan, e: Int, d: Int) raises -> List[Int32]:
    """Entry `e`'s columns of X (d columns), not a remainder: scikit-learn's `_get_column_indices` for an int list,
    a slice and a boolean mask (an index out of range refused in its words)."""
    var sel = u.sels[e]
    ref p = u.payloads[e]
    var out = List[Int32]()
    if sel == UNION_SEL_ALL:
        out = List[Int32](capacity=d)
        for j in range(d):  # small-loop(X's columns, once per fit or call)
            out.append(Int32(j))
        return out^
    if sel == UNION_SEL_INDICES:
        for j in range(len(p)):  # small-loop(the entry's listed columns)
            var c = Int(p[j])
            if c < -d or c >= d:
                raise Error("IndexError: index " + String(c) + " is out of bounds for axis 1 with size " + String(d))
            out.append(Int32(c + d if c < 0 else c))
        return out^
    if sel == UNION_SEL_SLICE:
        if len(p) != 3:
            raise Error("mojolearn: internal error (please report it): a column slice holds start, stop and step")
        var step = 1 if p[2] == UNION_NONE else Int(p[2])
        if step == 0:
            raise Error("ValueError: slice step cannot be zero")
        # Python's slice.indices(d)
        var start: Int
        var stop: Int
        if step > 0:
            start = 0 if p[0] == UNION_NONE else Int(p[0])
            stop = d if p[1] == UNION_NONE else Int(p[1])
            if start < 0:
                start = max(start + d, 0)
            start = min(start, d)
            if stop < 0:
                stop = max(stop + d, 0)
            stop = min(stop, d)
            var j = start
            while j < stop:  # small-loop(the slice's columns)
                out.append(Int32(j))
                j += step
        else:
            start = d - 1 if p[0] == UNION_NONE else Int(p[0])
            stop = -1 if p[1] == UNION_NONE else Int(p[1])
            if p[0] != UNION_NONE and start < 0:
                start = max(start + d, -1)
            start = min(start, d - 1)
            if p[1] != UNION_NONE and stop < 0:
                stop = max(stop + d, -1)
            var j = start
            while j > stop:  # small-loop(the slice's columns)
                out.append(Int32(j))
                j += step
        return out^
    if sel == UNION_SEL_NAMES:
        # lane w28-compose: the columns the fit's feature names gave these names (written before the fit)
        var count = Int(p[1]) if len(p) >= 2 else -1
        if count < 0 or len(p) != 2 + count:
            raise Error("mojolearn: internal error (please report it): a columns-by-name selection holds its names' place and their resolved columns")
        for j in range(count):  # small-loop(the entry's named columns)
            var c = Int(p[2 + j])
            if c < 0:
                raise Error("ValueError: Specifying the columns using strings is only supported for dataframes.")
            if c >= d:
                raise Error("IndexError: index " + String(c) + " is out of bounds for axis 1 with size " + String(d))
            out.append(Int32(c))
        return out^
    if sel == UNION_SEL_MASK:
        if len(p) != d:
            raise Error("IndexError: boolean index did not match indexed array along axis 1; size of axis is "
                        + String(d) + " but size of corresponding boolean axis is " + String(len(p)))
        for j in range(d):  # small-loop(the mask's columns)
            if p[j] != 0.0:
                out.append(Int32(j))
        return out^
    raise Error("mojolearn: internal error (please report it): unknown column selection " + String(sel))


def union_columns(u: UnionPlan, e: Int, d: Int) raises -> List[Int32]:
    """Entry `e`'s columns over X's `d` columns; the remainder: every column no other entry selects, ascending
    (scikit-learn's `_remainder`). Once per entry per fit or call."""
    if u.sels[e] != UNION_SEL_REMAINDER:
        return _own_columns(u, e, d)
    var taken = List[Bool](length=max(d, 1), fill=False)
    for f in range(u.count()):  # small-loop(the other entries)
        if f == e or u.sels[f] == UNION_SEL_REMAINDER:
            continue
        var cols = _own_columns(u, f, d)
        for j in range(len(cols)):  # small-loop(one entry's columns)
            taken[Int(cols[j])] = True
    var out = List[Int32]()
    for j in range(d):  # small-loop(X's columns)
        if not taken[j]:
            out.append(Int32(j))
    return out^


def meta_reads_classes(masks: List[Int]) -> Bool:
    """Of the estimators `masks`, one or more read y, and each that does reads it as classes (SelectKBest(f_classif), a
    SelectFromModel over a classifier, LinearDiscriminantAnalysis): a composition of them reads y as classes too, texts
    included, as each of them does alone. Once per construction or question of a state: a compare an estimator."""
    var any_reads = False
    for u in range(len(masks)):  # small-loop(the estimators of one composition)
        if (masks[u] & MEMBER_IGNORES_Y) != 0:
            continue
        if (masks[u] & MEMBER_CAN_CLASSIFIER) == 0:
            return False
        any_reads = True
    return any_reads


def _documents_union(masks: List[Int], words: List[Float64]) -> Bool:
    """A FeatureUnion of text vectorizers alone (audit w1095a; MEMBER_X_DOCUMENTS): its X is a list of documents, which every
    entry is handed as it is, no column gathered. A few compares an entry, once a capability question and once a call given
    documents."""
    for k in range(len(masks)):  # small-loop(the estimator entries)
        if (masks[k] & MEMBER_X_DOCUMENTS) == 0:
            return False
    try:
        var u = union_parse(words)
        for e in range(u.count()):  # small-loop(the entries)
            if u.sels[e] != UNION_SEL_ALL or u.codes[e] == UNION_PASSTHROUGH:
                return False
        return not u.tailed and len(masks) > 0
    except:
        return False


def union_mask(masks: List[Int], words: List[Float64], numbers: Bool = False) -> Int:
    """The kind-exact capability mask of a union state: fit and transform, export and import; MEMBER_IGNORES_Y when no
    entry reads y; the GIL bits every entry's kind has; no predict (scikit-learn's FeatureUnion / ColumnTransformer are
    transformers). MEMBER_CAN_CLASSIFIER, y is class codes, when every entry that reads y reads classes
    (`meta_reads_classes`), as a SelectKBest(f_classif) says it; `numbers`: one of them hands y on to an estimator that
    reads it as numbers, so the union is given the numbers (ensemble/ensemble_member.mojo `_union_numbers`)."""
    var mask = MEMBER_CAN_FIT | MEMBER_CAN_TRANSFORM | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT
    if not numbers and meta_reads_classes(masks):
        mask |= MEMBER_CAN_CLASSIFIER
    var ignores = True
    var optional = True
    var free = True
    var either = True
    # THE DEVICE HAND-OFF (lane w29-device-io): the union's transform reads and writes hand-off views when EVERY
    # estimator entry transforms a hand-off X into a hand-off dst (`_union_device`)
    var device = len(masks) > 0
    for u in range(len(masks)):  # driver-loop: over the estimator entries (one mask each)
        var m = masks[u]
        if (m & (MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM)) != (
                MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM):
            device = False
        if (m & MEMBER_IGNORES_Y) == 0:
            ignores = False
            optional = optional and (m & MEMBER_Y_OPTIONAL) != 0
        if (m & MEMBER_GIL_FREE) == 0:
            free = False
        if (m & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) == 0:
            either = False
        if (m & MEMBER_CAN_NOTICES) != 0:
            mask |= MEMBER_CAN_NOTICES
    mask |= MEMBER_X_TEXTS  # each entry is handed its own columns: one that reads numbers refuses a column of texts
    if _documents_union(masks, words):
        mask |= MEMBER_X_DOCUMENTS
    if ignores:
        mask |= MEMBER_IGNORES_Y
    elif optional:
        mask |= MEMBER_Y_OPTIONAL
    if free:
        mask |= MEMBER_GIL_FREE
    elif either:
        mask |= MEMBER_GIL_DOOR
    if device:
        mask |= MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM
    return mask


def union_fit_check(masks: List[Int], call: MemberCall, name: String) raises:
    """A union FIT's y and weights checks before anything is fitted (CHECK FIRST): y optional (FeatureUnion.fit(X,
    y=None)), its rows X's, one column when given: class codes with their count (`union_mask`'s MEMBER_CAN_CLASSIFIER), or
    float32 targets, whose classes an entry that reads classes is given; no sample weights (scikit-learn routes fit
    parameters to the entries by name)."""
    if call.y.given():
        if call.y.rows != call.x.rows:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: ["
                        + String(call.x.rows) + ", " + String(call.y.rows) + "]")
        # (lane w1143: or a slot of them beside X's, for entries that read it there: ensemble_member.mojo `_fit_targets_stay`)
        var there = member_is_handoff(call.y)
        if call.classes > 0:
            if ((not call.y.dense_host(MEMBER_I32) and not (there and call.y.dtype == MEMBER_I32)) or call.y.cols != 1
                    or not meta_reads_classes(masks)):
                raise Error("TypeError: a " + name + " member reads y as one dense host column of int32 class codes")
        elif (not call.y.dense_host(MEMBER_F32) and not (there and call.y.dtype == MEMBER_F32)) or call.y.cols != 1:
            raise Error("TypeError: a " + name + " member reads y as one dense host column of float32 targets")
    if call.weights.given():
        raise Error("TypeError: " + name + ".fit() got an unexpected keyword argument 'sample_weight'")


def union_out_dtype(dtypes: List[Int]) -> Int:
    """scikit-learn's hstack of the entries' blocks: float32 when every block is float32, else float64."""
    for i in range(len(dtypes)):  # small-loop(the entries' block dtypes)
        if dtypes[i] != MEMBER_F32:
            return MEMBER_F64
    return MEMBER_F32


def _weighted(block: Int, dtype: Int, count: Int, weight: Float64):
    """`res * weight` in the block's own dtype (scikit-learn's `_transform_one`), in place; weight 1.0 changes no
    bit and is skipped. Row-independent; the caller's host block."""
    if weight == 1.0 or count <= 0:
        return
    var single = dtype == MEMBER_F32
    var tasks = max(1, min((count + 65535) // 65536, 64))
    var per = (count + tasks - 1) // tasks

    def _part(t: Int) {imm block, imm single, imm weight, imm count, imm per}:
        if single:
            var p = _F32P(unsafe_from_address=block)
            var w = Float32(weight)
            for i in range(t * per, min(count, t * per + per)):
                p[unsafe_offset=i] = p[unsafe_offset=i] * w
        else:
            var q = _F64P(unsafe_from_address=block)
            for i in range(t * per, min(count, t * per + per)):
                q[unsafe_offset=i] = q[unsafe_offset=i] * weight

    host_parallelize(_part, tasks, count)


def _place_rows(src: Int, dst: Int, n: Int, k: Int, total: Int, offset: Int, bytes: Int):
    """Each row's k words of the dense block at `src` into the dst's row at column `offset` (row stride `total`),
    row tasks across the host cores."""
    if n <= 0 or k <= 0:
        return
    var tasks = max(1, min(n, 64))
    var per = (n + tasks - 1) // tasks

    def _part(t: Int) {imm src, imm dst, imm n, imm k, imm total, imm offset, imm bytes, imm per}:
        for i in range(t * per, min(n, t * per + per)):
            unsafe_memcpy(dest=_U8P(unsafe_from_address=dst + (i * total + offset) * bytes),
                          src=_U8P(unsafe_from_address=src + i * k * bytes), count=k * bytes)

    host_parallelize(_part, tasks, n * (k + 4))


def _gather_columns(x: MemberMatrix, cols: List[Int32]) -> List[Float32]:
    """X's selected columns as a dense float32 block (rows x len(cols)), row tasks across the host cores."""
    var n = x.rows
    var d = x.cols
    var k = len(cols)
    var block = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
    var src = x.data
    var dst = Int(block.unsafe_ptr())
    var at = Int(cols.unsafe_ptr())
    var tasks = max(1, min(n, 64))
    var per = (n + tasks - 1) // tasks

    def _part(t: Int) {imm src, imm dst, imm at, imm n, imm d, imm k, imm per}:
        var s = _F32P(unsafe_from_address=src)
        var o = _F32P(unsafe_from_address=dst)
        var c = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)
        for i in range(t * per, min(n, t * per + per)):
            for j in range(k):
                o[unsafe_offset=i * k + j] = s[unsafe_offset=i * d + Int(c[unsafe_offset=j])]

    host_parallelize(_part, tasks, 2 * n * k)
    _ = len(cols)  # read by the tasks above
    return block^


#: `UnionBlocks.failed`'s mark of AN EMPTY SELECTION (lane w35-core): the entry is skipped by the run and the placement
comptime _EMPTY = UInt8(2)
#: ... of an entry whose training output its fit answered (`union_transform`'s `own`): placed, never run
comptime _HELD = UInt8(3)


def _entry_empty(u: UnionPlan, e: Int, cols: List[Int32], states: List[Int]) raises -> Bool:
    """AN EMPTY SELECTION (lane w35-core; ensemble/ensemble_member.mojo `_fit_union`, scikit-learn's
    `_iter(skip_empty_columns=True)`): entry `e` selects none of X's columns (`cols`), so it gives no output column and,
    as an estimator, was left unfitted (its nested state 0). An estimator entry whose fit and call disagree (fitted but
    selecting nothing now, or unfitted but selecting columns now: X has another column count than the fit's) is refused
    in words. An every-column entry (FeatureUnion's, `UNION_SEL_ALL`) is never empty: the fit always fits it. Two
    compares per entry, once per call."""
    if u.sels[e] == UNION_SEL_ALL:
        return False
    var code = u.codes[e]
    var empty = len(cols) == 0
    if code >= 0 and code < len(states) and (states[code] == 0) != empty:
        raise Error("ValueError: entry " + String(e) + " of this FeatureUnion / ColumnTransformer selects "
            + String(len(cols)) + " columns of X, and it was " + ("fitted on columns" if states[code] != 0
                                                               else "left unfitted (it selected no column)")
            + " at fit: X has another number of features than during fit")
    return empty


struct UnionBlocks(Movable):
    """One call's entry blocks: each entry's output words (8-byte storage, any dtype), its width and dtype, its input
    block (a gathered selection; empty: X itself) and whether its run failed (run again to raise its words)."""
    var outs: List[List[Int64]]
    var widths: List[Int]
    var dtypes: List[Int]
    var inputs: List[List[Float32]]
    var failed: List[UInt8]

    def __init__(out self, count: Int):
        self.outs = List[List[Int64]](length=count, fill=List[Int64]())
        self.widths = List[Int](length=count, fill=0)
        self.dtypes = List[Int](length=count, fill=MEMBER_F32)
        self.inputs = List[List[Float32]](length=count, fill=List[Float32]())
        self.failed = List[UInt8](length=count, fill=UInt8(0))


def _entry_run[texts: Bool](plan: MemberPlan, state: Int, x: Int, n: Int, k_in: Int, dst: Int, k_out: Int, dtype: Int,
                            picks: Int, e: Int, x_dtype: Int, told: Int) raises:
    """One estimator entry's TRANSFORM of its input block into its output words. `texts`: entry `e`'s columns of texts in
    the list of TableColumns at `picks`, lent beside the block. `x_dtype`: float32 rows, or a list of documents'
    (`_documents_union`). `told`: what the union's call was told of its X (core/member_abi.mojo `member_x_told`)."""
    var t = member_call_staged(plan, state)
    t.x = MemberMatrix(x, n, k_in, x_dtype)
    t.flags |= told
    comptime if texts:
        MutPointer[List[TableColumns], MutUntrackedOrigin](unsafe_from_address=picks)[][e].lend(t)
    t.dst = MemberMatrix(dst, n, k_out, dtype)
    _ = member_call(plan.member, MEMBER_OP_TRANSFORM, t)


#: `own_at`'s word of an entry whose fit left its training output in a hand-off slot (lane w1042): the slot, below -1
#: (-1: none; from 0 on: the block of `own` its fit answered as a result)
comptime _UNION_OWN_SLOT = -2


@always_inline
def union_own_word(slot: Int) -> Int:
    """`own_at`'s word of the slot `slot`; `union_own_slot` turned back."""
    return _UNION_OWN_SLOT - slot


@always_inline
def union_own_slot(word: Int) -> Int:
    """The slot an `own_at` word names, -1 for any other word."""
    return _UNION_OWN_SLOT - word if word <= _UNION_OWN_SLOT else -1


def _union_device(plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                  own: List[ResultArray], own_at: List[Int], mut call: MemberCall) raises:
    """THE DEVICE HAND-OFF of a union's transform (lane w29-device-io; core/member_abi.mojo, core/member_device_io.mojo):
    X or dst a hand-off slot, every estimator entry reading a hand-off X and writing a hand-off dst (`union_mask`'s
    bits, which a carrier asked before handing one). On the device: a host X is put ONCE into a slot (the upload each
    entry would make, made once for all); each entry's selected columns gathered into a slot (XP_DEV_COLUMNS; X itself
    for every column), its transform written into a slot of its width, then placed with its weight in float32 into the
    output's column range (the host route's `_weighted` then `_place_rows`, the same bits); a passthrough entry's
    columns gathered straight into place. Every block is float32 here (a union whose hstack dtype is float64 answers
    that dtype at OUTPUTS, and a carrier hands a float32 slot only for float32). A host dst gets the output slot's words
    home once (counted: the next step reads host words, and the carrier names it). The entries run one after the other
    on the one device (each one's work is parallel on it); every slot is freed when this returns or raises. An entry whose
    fit left its own training output in a slot (`own_at`: `union_own_word`; lane w1042) is placed from that slot, the
    caller's, and not run; X goes up only when another entry reads it."""
    var u = union_parse(words)
    var count = u.count()
    var n = call.x.rows
    var d = call.x.cols
    var route = DeviceRoute(0)
    var found = False
    for e in range(count):  # small-loop(the entries: the first estimator's route)
        if u.codes[e] >= 0:
            route = plans[u.codes[e]].route
            found = True
            break
    if not found or not member_handoff_route(route):
        raise Error("TypeError: a FeatureUnion / ColumnTransformer member reads and writes hand-off views only with "
                    + "an estimator entry on a GPU route")
    for c in range(len(masks)):  # small-loop(the estimator entries: the bits `union_mask` gave the carrier)
        if (masks[c] & (MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM)) != (
                MEMBER_DEVICE_X_TRANSFORM | MEMBER_DEVICE_DST_TRANSFORM):
            raise Error("TypeError: a FeatureUnion / ColumnTransformer member's entry " + String(c)
                        + " has no device transform; a hand-off view is handed to a union whose entries all have one")
    var widths = List[Int](length=count, fill=0)
    var empty = List[Bool](length=count, fill=False)  # lane w35-core: AN EMPTY SELECTION, placed as nothing
    var total = 0
    var reads = False  # whether an entry reads X in this call
    for e in range(count):  # small-loop(the entries' widths, once per call)
        var code = u.codes[e]
        if code == UNION_DROP:
            continue
        if _entry_empty(u, e, union_columns(u, e, d), states):
            empty[e] = True
            continue
        reads = reads or code < 0 or code >= len(own_at) or own_at[code] == -1
        if code == UNION_PASSTHROUGH:
            widths[e] = len(union_columns(u, e, d))
        else:
            var asked = member_call_of(plans[code], states[code])  # OUTPUTS reads NEW-word params
            widths[e] = member_step_width(plans[code], asked, MEMBER_OP_TRANSFORM)
            var dtype = member_step_dtype(asked)
            if dtype != MEMBER_F32:
                raise Error("TypeError: a FeatureUnion / ColumnTransformer member writes a float32 hand-off view; "
                            + "entry " + String(e) + " is not float32")
        total += widths[e]
    if call.dst.rows != n or call.dst.cols != total or (not member_is_handoff(call.dst)
                                                        and not call.dst.dense_host(MEMBER_F32)):
        raise Error("TypeError: a FeatureUnion / ColumnTransformer member writes transform as rows of its "
                    + String(total) + " float32 columns")
    var slots = List[MemberHandoff]()
    var failure = String("")
    try:
        var xs = call.x
        if reads and not member_is_handoff(xs):
            if not xs.dense_host(MEMBER_F32):
                raise Error("TypeError: a FeatureUnion / ColumnTransformer member reads X as dense float32 rows")
            slots.append(member_handoff_input(route, xs.data, n, d))
            xs = slots[len(slots) - 1].view()
            xs.steps = call.x.steps  # (lane w1178: epochs x channels x times)
        var out = call.dst
        if not member_is_handoff(out):
            slots.append(member_handoff_new(route, n, total))
            out = slots[len(slots) - 1].view()
        var offset = 0
        for e in range(count):  # driver-loop: over the entries (one gather, transform and placement each)
            var code = u.codes[e]
            if code == UNION_DROP or empty[e]:
                continue
            var k = widths[e]
            var cols = union_columns(u, e, d)
            if code == UNION_PASSTHROUGH:
                member_handoff_columns(route, xs, cols, out, offset, u.weights[e])
                offset += k
                continue
            var kept = union_own_slot(own_at[code]) if code < len(own_at) else -1
            if kept >= 0:  # (what the entry's fit answered of these rows, in the caller's slot)
                var answered = MemberMatrix(kept, n, k)
                answered.home = MEMBER_HOME_HANDOFF
                member_handoff_columns(route, answered, member_identity_columns(k), out, offset, u.weights[e])
                offset += k
                continue
            if code < len(own_at) and own_at[code] >= 0:
                # (audit w1042a: X in a slot, but this entry's fit answered a host result: it goes up once, counted, and is
                # placed; it was passed over, and the entry's transform of the training rows placed in its stead)
                ref home = own[own_at[code]]  # (the caller's list holds its words through the upload below)
                if home.dtype != MEMBER_F32 or home.cols != k:
                    raise Error("TypeError: a FeatureUnion / ColumnTransformer member places a float32 training output; "
                                + "entry " + String(e) + " kept another")
                slots.append(member_handoff_put(route, Int(home.data.unsafe_ptr()), n, k))
                member_handoff_columns(route, slots[len(slots) - 1].view(), member_identity_columns(k), out, offset,
                                       u.weights[e])
                offset += k
                continue
            var src = xs
            if u.sels[e] != UNION_SEL_ALL:
                slots.append(member_handoff_new(route, n, len(cols)))
                src = slots[len(slots) - 1].view()
                member_handoff_columns(route, xs, cols, src, 0, 1.0)
            slots.append(member_handoff_new(route, n, k))
            var part = slots[len(slots) - 1].view()
            var t = member_call_staged(plans[code], states[code])
            t.x = src
            t.flags |= member_x_told(call.flags)
            t.dst = part
            _ = member_call(plans[code].member, MEMBER_OP_TRANSFORM, t)
            if k == 0:
                continue  # lane w696b: an entry that kept no column places nothing
            member_handoff_columns(route, part, member_identity_columns(k), out, offset, u.weights[e])
            offset += k
        if not member_is_handoff(call.dst):
            member_handoff_read_view(route, out, call.dst.data)  # THE FALLBACK to a host dst, counted
        call.out_cols = total
    except error:
        failure = String(error)
    var freed = member_handoffs_free(slots)  # every call that read a slot has returned
    if failure.byte_length() > 0:
        raise Error(failure)
    if freed.byte_length() > 0:
        raise Error("RuntimeError: a FeatureUnion / ColumnTransformer member's hand-off slot was not freed: " + freed)


def union_transform[texts: Bool](plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                                 mut call: MemberCall) raises:
    """`union_transform_held` of a union none of whose entries kept a training output: every transform."""
    var none = List[ResultArray]()
    union_transform_held[texts](plans, masks, states, words, none, List[Int](), call)


def union_transform_held[texts: Bool](plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                                      mut own: List[ResultArray], own_at: List[Int], mut call: MemberCall) raises:
    """FeatureUnion.transform / ColumnTransformer.transform of a fitted union (module note) into the caller's dst (its
    dtype the one OUTPUTS answered: `union_out_dtype`). `texts`: X is a table with columns of texts (module note), on the
    host, and so is the dst (no carrier hands a slot for such an X: core/member_chain.mojo `member_step_texts`).
    `own`, `own_at` (by nested index, -1 none; fit_transform's): the block an entry's fit answered for its training rows,
    placed in the transform's stead, as scikit-learn's fit_transform joins what each entry's fit_transform answers."""
    comptime if not texts:
        if member_is_handoff(call.x) or member_is_handoff(call.dst):
            _union_device(plans, masks, states, words, own, own_at, call)  # THE DEVICE HAND-OFF (lane w29-device-io)
            return
    var x_dtype = call.x.dtype
    if not call.x.dense_host(MEMBER_F32) and not (member_documents_given(call.x) and _documents_union(masks, words)):
        raise Error("TypeError: a FeatureUnion / ColumnTransformer member reads X as a dense host float32 view")
    var u = union_parse(words)
    var count = u.count()
    var n = call.x.rows
    var d = call.x.cols
    var blocks = UnionBlocks(count)
    var picks = List[TableColumns]()  # `texts` only: each entry's columns of texts (no allocation otherwise)
    comptime if texts:
        picks = List[TableColumns](length=count, fill=TableColumns())
    var all_free = True
    # once per call, on the calling thread: each entry's columns, input block, width and dtype (metadata and the
    # gathers; the entries' transforms below)
    for e in range(count):  # driver-loop: over the entries (their selections and widths)
        var code = u.codes[e]
        if code == UNION_DROP:
            continue
        var cols = union_columns(u, e, d)
        if _entry_empty(u, e, cols, states):
            # AN EMPTY SELECTION (lane w35-core; ensemble/ensemble_member.mojo `_fit_union`): no column, an estimator
            # entry left unfitted; nothing gathered, run or placed (width 0, the dropped mark)
            blocks.failed[e] = _EMPTY
            continue
        if code >= 0 and code < len(own_at) and own_at[code] >= 0:
            blocks.failed[e] = _HELD
            blocks.widths[e] = own[own_at[code]].cols
            blocks.dtypes[e] = own[own_at[code]].dtype
            continue
        comptime if texts:
            if code >= 0 and (masks[code] & MEMBER_X_TEXTS) != 0:
                picks[e] = table_select(call.x_text, call.x_text_info, cols)
            else:
                table_columns_numbers(call.x_text_info, cols)
            if u.sels[e] == UNION_SEL_ALL and picks[e].keyed > 0:
                u.sels[e] = UNION_SEL_INDICES  # (its columns listed in `cols`: a block of its own, gathered below)
        if u.sels[e] != UNION_SEL_ALL:
            blocks.inputs[e] = _gather_columns(call.x, cols)
        if code == UNION_PASSTHROUGH:
            blocks.widths[e] = len(cols)
            blocks.dtypes[e] = MEMBER_F32
            continue
        var asked = member_call_of(plans[code], states[code])  # OUTPUTS reads NEW-word params
        blocks.widths[e] = member_step_width(plans[code], asked, MEMBER_OP_TRANSFORM)
        blocks.dtypes[e] = member_step_dtype(asked)
        blocks.outs[e] = List[Int64](length=max(n * blocks.widths[e], 1), fill=Int64(0))
        if (masks[code] & MEMBER_GIL_FREE) == 0:
            all_free = False
    var plans_at = Int(Pointer(to=plans))
    var states_at = Int(states.unsafe_ptr())
    var blocks_at = Int(Pointer(to=blocks))
    var codes_at = Int(u.codes.unsafe_ptr())
    var sels_at = Int(u.sels.unsafe_ptr())
    var x_at = call.x.data
    var picks_at = Int(Pointer(to=picks))
    var told = member_x_told(call.flags)

    def _one(e: Int) {imm plans_at, imm states_at, imm blocks_at, imm codes_at, imm sels_at, imm x_at, imm n, imm d,
                      imm picks_at, imm x_dtype, imm told}:
        var code = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=codes_at)[unsafe_offset=e]
        if code < 0:
            return
        var b = MutPointer[UnionBlocks, MutUntrackedOrigin](unsafe_from_address=blocks_at)
        if b[].failed[e] == _EMPTY or b[].failed[e] == _HELD:
            return  # AN EMPTY SELECTION: unfitted, nothing to run (lane w35-core); or its fit answered the block
        var ps = MutPointer[List[MemberPlan], MutUntrackedOrigin](unsafe_from_address=plans_at)
        var st = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=states_at)
        var whole = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=sels_at)[unsafe_offset=e] == UNION_SEL_ALL
        var src = x_at if whole else Int(b[].inputs[e].unsafe_ptr())
        var k_in = d if whole else len(b[].inputs[e])  // max(n, 1)
        try:
            _entry_run[texts](ps[][code], st[unsafe_offset=code], src, n, k_in, Int(b[].outs[e].unsafe_ptr()), b[].widths[e],
                              b[].dtypes[e], picks_at, e, x_dtype if whole else MEMBER_F32, told)
        except:
            b[].failed[e] = UInt8(1)

    if all_free and count > 1:
        # an entry's transform reads its own columns and writes its own: a cell of either is a few tens of operations
        var columns = 0
        for e in range(count):  # driver-loop: over the entries (their widths)
            columns += blocks.widths[e] + (d if u.sels[e] == UNION_SEL_ALL else len(blocks.inputs[e]) // max(n, 1))
        host_parallelize(_one, count, 32 * n * columns)
    else:
        for e in range(count):  # driver-loop: over the entries (kinds that must run on the calling thread)
            _one(e)
    for e in range(count):  # driver-loop: over the entries (a failed one run again here to raise its words)
        var code = u.codes[e]
        if blocks.failed[e] == UInt8(1) and code >= 0:
            var whole = u.sels[e] == UNION_SEL_ALL
            var src = x_at if whole else Int(blocks.inputs[e].unsafe_ptr())
            var k_in = d if whole else len(blocks.inputs[e]) // max(n, 1)
            _entry_run[texts](plans[code], states[code], src, n, k_in, Int(blocks.outs[e].unsafe_ptr()), blocks.widths[e],
                              blocks.dtypes[e], picks_at, e, x_dtype if whole else MEMBER_F32, told)
            raise Error("RuntimeError: mojolearn: a FeatureUnion / ColumnTransformer entry refused its transform")
    _ = len(picks)  # lent to the entries' calls above
    # placement: each entry's block weighted in its own dtype, then written side by side in the dst's dtype
    var total = 0
    for e in range(count):  # small-loop(the entries' widths)
        if u.codes[e] != UNION_DROP:
            total += blocks.widths[e]
    if not call.dst.dense_host(call.dst.dtype) or call.dst.rows != n or call.dst.cols != total:
        raise Error("TypeError: a FeatureUnion / ColumnTransformer member writes transform as dense host rows of its "
                    + String(total) + " columns")
    var out_bytes = member_dtype_bytes(call.dst.dtype)
    var offset = 0
    for e in range(count):  # driver-loop: over the entries (one weighting and one placement each)
        var code = u.codes[e]
        if code == UNION_DROP or blocks.failed[e] == _EMPTY:
            continue  # (lane w35-core: AN EMPTY SELECTION places nothing)
        var k = blocks.widths[e]
        var src = 0
        var src_dtype = blocks.dtypes[e]
        var weighted = List[Float32]()
        if code == UNION_PASSTHROUGH:
            # the selected columns as float32; a weight multiplies a copy (X itself is the caller's)
            src = call.x.data if u.sels[e] == UNION_SEL_ALL else Int(blocks.inputs[e].unsafe_ptr())
            if u.weights[e] != 1.0:
                weighted = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
                unsafe_memcpy(dest=weighted.unsafe_ptr(), src=_F32P(unsafe_from_address=src), count=n * k)
                src = Int(weighted.unsafe_ptr())
        elif blocks.failed[e] == _HELD:
            src = Int(own[own_at[code]].data.unsafe_ptr())
        else:
            src = Int(blocks.outs[e].unsafe_ptr())
        var numbers = List[Float64]()
        if u.weights[e] != 1.0 and src_dtype != MEMBER_F32 and src_dtype != MEMBER_F64:
            # (audit w1108a) integer codes with a weight are float64, as NumPy's product is: `_weighted` multiplies floating
            # words in place, and read the integers' as such
            numbers = List[Float64](length=max(n * k, 1), fill=0.0)
            member_convert(src, src_dtype, k, Int(numbers.unsafe_ptr()), MEMBER_F64, n, k, False)
            src = Int(numbers.unsafe_ptr())
            src_dtype = MEMBER_F64
        _weighted(src, src_dtype, n * k, u.weights[e])
        # into a dense block of the dst's dtype where the entry wrote another, then each row's k words at the entry's offset
        var conv = List[Int64]()
        if src_dtype != call.dst.dtype:
            conv = List[Int64](length=max(n * k, 1), fill=Int64(0))
            member_convert(src, src_dtype, k, Int(conv.unsafe_ptr()), call.dst.dtype, n, k, False)
            src = Int(conv.unsafe_ptr())
        _place_rows(src, call.dst.data, n, k, total, offset, out_bytes)
        _ = len(numbers)  # read by the conversion or the placement above
        _ = len(conv)
        _ = len(weighted)
        offset += k
    _ = len(blocks.outs)  # read by the placements above
    call.out_cols = total


struct UnionParts(Movable):
    """The blocks a union's sparse answer is joined from (`_union_parts`), held until they are joined: each entry's CSR,
    or its dense rows, in host memory or in hand-off slots."""
    var parts: List[CsrPart]
    var rows: List[CsrStep]
    var raised: List[CsrSlots]  # the CSRs made on the host, put up once for the join on the device
    var blocks: List[List[Float32]]
    var wides: List[List[Float64]]  # integer rows as the float64 ones of a float64 answer
    var answers: List[ResultArray]  # dense rows of another type than float32, as their member wrote them
    var slots: List[MemberHandoff]
    var cols: Int
    var homes: Bool  # one of them was made in host memory
    var wide: Bool  # a part is float64 itself: the join is float64 (`union_transform_csr`, asked in its own type)

    def __init__(out self):
        self.parts = List[CsrPart]()
        self.rows = List[CsrStep]()
        self.raised = List[CsrSlots]()
        self.blocks = List[List[Float32]]()
        self.wides = List[List[Float64]]()
        self.answers = List[ResultArray]()
        self.slots = List[MemberHandoff]()
        self.cols = 0
        self.homes = False
        self.wide = False

    def dense(mut self, route: DeviceRoute, at: Int, dtype: Int, n: Int, k: Int, weight: Float64, own: Bool,
              raise_up: Bool) raises:
        """The n x k rows of `dtype` at the host address `at` as a part: float32 ones where they are, or put up once with
        `raise_up`; others rounded to float32, or with `own` float64 (which holds an integer code exactly)."""
        var address = at
        var word = MEMBER_F32
        if dtype != MEMBER_F32 and own:
            self.wide = True
            word = MEMBER_F64
            if dtype != MEMBER_F64:
                self.wides.append(List[Float64](length=max(n * k, 1), fill=0.0))
                address = Int(self.wides[len(self.wides) - 1].unsafe_ptr())
                member_convert(at, dtype, k, address, MEMBER_F64, n, k, False)
        elif dtype != MEMBER_F32:
            self.blocks.append(List[Float32](length=max(n * k, 1), fill=Float32(0.0)))
            address = Int(self.blocks[len(self.blocks) - 1].unsafe_ptr())
            member_convert(at, dtype, k, address, MEMBER_F32, n, k, False)
        self.homes = True
        if raise_up:  # (never beside `own`: a float64 join is the host's)
            self.slots.append(member_handoff_put(route, address, n, k))
            address = self.slots[len(self.slots) - 1].view().data
        self.parts.append(csr_dense_part(address, k, weight, word))


def _joins_entry(plan: MemberPlan, mask: Int, asked: MemberCall, weight: Float64) -> Bool:
    """After its OUTPUTS ask: this entry's block, of float32 values, may be a part of a float32 join that is the union's
    answer to a caller. A dense block of another type is not (its own type is the answer's), nor is a sparse one of another
    type with a weight, which scikit-learn multiplies in that type: those are joined in float64 for a caller
    (`union_transform_csr`), in float32 for a next step (`union_outputs_fitted`, `rounds`). A few compares an entry."""
    if not member_said_sparse(plan, asked):
        return member_step_dtype(asked) == MEMBER_F32
    return member_entries_said(plan, mask, asked) and (weight == 1.0 or member_step_dtype(asked) == MEMBER_F32)


def union_on_device(plans: List[MemberPlan]) -> Bool:
    """Every estimator entry runs on one GPU image whose hand-off store is there: the join can be made on the device. Once
    a question."""
    if len(plans) == 0 or not member_handoff_route(plans[0].route):
        return False
    for v in range(1, len(plans)):  # small-loop(the entries)
        if not member_handoff_routes_match(plans[0].route, plans[v].route):
            return False
    return True


def _union_parts(plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                 answered: List[ResultArray], own_at: List[Int], given: MemberCall, there: Bool, raise_up: Bool, typed: Bool,
                 mut held: UnionParts) raises:
    """Every entry's block of the rows of the call `given` (its X, dense host rows, a hand-off slot or documents, and the
    keys of a table's columns of texts), each made once, by its own transform: a sparse entry's entries alone
    (core/member_chain.mojo `member_step_csr`), a dense entry's rows. With `there` (`union_on_device`) each stays on the
    device where its member leaves it there; a block made on the host goes up once with `raise_up` (a join on the device
    follows), and a host X that several entries read on the device goes up once for all of them. The entries run one after
    another, each one's work on every core or on the device. `answered`, `own_at` (audit w1108a; as `union_transform_held`'s,
    empty lists for a transform): the rows an entry's own fit answered, in the transform's stead, a host block or a slot
    (which only a union asked in slots holds: `there`). `typed` (never beside `there`): a block of another type than
    float32 stays in it, and is weighed in float64."""
    var u = union_parse(words)
    var x = given.x
    var n = x.rows
    var texts = given.x_text.rows > 0
    var lies = member_is_handoff(x)  # X was given in a slot
    var documents = member_documents_given(x)
    if not lies and not x.dense_host(MEMBER_F32) and not (documents and _documents_union(masks, words)):
        raise Error("TypeError: a FeatureUnion / ColumnTransformer member reads X as a dense host float32 view")
    var up = x  # X in a slot, once an entry reads it there
    for e in range(u.count()):  # driver-loop: over the entries (one transform each)
        var code = u.codes[e]
        if code == UNION_DROP:
            continue
        var cols = union_columns(u, e, x.cols)
        if _entry_empty(u, e, cols, states):
            continue  # AN EMPTY SELECTION: no column
        if code >= 0 and code < len(own_at) and own_at[code] != -1:
            var kept = union_own_slot(own_at[code])
            var width: Int
            if kept >= 0:
                var own = member_call_of(plans[code], states[code])
                width = member_step_width(plans[code], own, MEMBER_OP_TRANSFORM)
                if width > 0:
                    held.parts.append(csr_dense_part(kept, width, u.weights[e]))
            else:
                ref block = answered[own_at[code]]
                width = block.cols
                if width > 0:
                    held.dense(plans[code].route, Int(block.data.unsafe_ptr()), block.dtype, n, width, u.weights[e], typed,
                               raise_up)
            held.cols += width
            continue
        var whole = u.sels[e] == UNION_SEL_ALL
        var keys = TableColumns()
        if texts:
            if code >= 0 and (masks[code] & MEMBER_X_TEXTS) != 0:
                keys = table_select(given.x_text, given.x_text_info, cols)
                whole = whole and keys.keyed == 0  # (an encoder writes its codes into its block: one of its own)
            else:
                table_columns_numbers(given.x_text_info, cols)
        # the entry's rows: in a slot where X is in one or the entry reads them there, else in host memory
        var on_slot = lies or (there and not documents and keys.keyed == 0 and (
            code == UNION_PASSTHROUGH or member_device_x(masks[code], MEMBER_OP_TRANSFORM)))
        var source = x
        if on_slot:
            if not member_is_handoff(up):
                held.slots.append(member_handoff_input(plans[0].route, x.data, n, x.cols))
                up = held.slots[len(held.slots) - 1].view()
                up.steps = x.steps  # (lane w1178)
            source = up
            if not whole:
                held.slots.append(member_handoff_new(plans[0].route, n, len(cols)))
                source = held.slots[len(held.slots) - 1].view()
                member_handoff_columns(plans[0].route, up, cols, source, 0, 1.0)
        elif not whole:
            held.blocks.append(_gather_columns(x, cols))
            source = MemberMatrix(Int(held.blocks[len(held.blocks) - 1].unsafe_ptr()), n, len(cols))
        if code == UNION_PASSTHROUGH:
            if on_slot and not there:  # (X in a slot, and a join on the host: an entry's block is made there)
                held.blocks.append(member_handoff_home(plans[0].route, source))
                source = MemberMatrix(Int(held.blocks[len(held.blocks) - 1].unsafe_ptr()), n, len(cols))
            held.parts.append(csr_dense_part(source.data, len(cols), u.weights[e]))
            held.cols += len(cols)
            continue
        var asked = member_call_of(plans[code], states[code])  # OUTPUTS reads NEW-word params
        var k = member_step_width(plans[code], asked, MEMBER_OP_TRANSFORM)
        if k == 0:
            continue  # (an entry that kept no column)
        var rows = MemberCall(plans[code].route, 0)
        rows.x = source
        rows.flags = member_x_told(given.flags)
        keys.lend(rows)  # (none for an entry of numbers)
        if member_said_sparse(plans[code], asked):
            var leaves = there and (masks[code] & MEMBER_DEVICE_DST_CSR) != 0
            var wide = typed and member_step_dtype(asked) != MEMBER_F32
            var block = member_step_csr(plans[code], states[code], masks[code], rows, leaves, held.rows, 0, wide).data
            if wide:
                # its values as float32 where its member writes them so (each is exact), or a composition's own float64 ones
                var part = csr_part(block, k, u.weights[e])
                ref fields = held.rows[len(held.rows) - 1].fields
                if fields[0].dtype == MEMBER_F64:
                    part.values = Int(fields[0].data.unsafe_ptr())
                    part.word = MEMBER_F64
                part.own = MEMBER_F64
                held.parts.append(part)
                held.wide = True
                held.homes = True
                held.cols += k
                _ = keys.keyed  # lent to the entry's call above
                continue
            if not csr_in_slots(block):
                held.homes = True
                if raise_up:
                    held.raised.append(CsrSlots(plans[0].route))
                    held.raised[len(held.raised) - 1].put(block, n)
                    block = held.raised[len(held.raised) - 1].address()
            held.parts.append(csr_part(block, k, u.weights[e]))
        elif typed and member_step_dtype(asked) != MEMBER_F32:
            var answer = List[ResultArray]()
            _ = member_step_answer(plans[code], states[code], masks[code], rows, Int(MutPointer(to=answer)))
            # (`held` owns the rows before their address is taken, and until the join has read them; they do not move with it)
            held.answers.append(answer.pop())
            var last = len(held.answers) - 1
            var dtype = held.answers[last].dtype
            var at = Int(held.answers[last].data.unsafe_ptr())
            held.dense(plans[code].route, at, dtype, n, k, u.weights[e], True, False)
        else:
            var dense: MemberMatrix
            if keys.keyed > 0:
                dense = member_step_texts(plans[code], states[code], rows, held.blocks)
            else:
                dense = member_step_through(plans[code], states[code], masks[code], MEMBER_OP_TRANSFORM, source, there,
                                            held.blocks, held.slots, 0, rows.flags)
            if not member_is_handoff(dense):
                held.homes = True
                if raise_up:
                    held.slots.append(member_handoff_put(plans[0].route, dense.data, n, k))
                    dense = held.slots[len(held.slots) - 1].view()
            held.parts.append(csr_dense_part(dense.data, k, u.weights[e]))
        _ = keys.keyed  # lent to the entry's call above
        held.cols += k


def _joined_there(plans: List[MemberPlan], masks: List[Int]) -> Bool:
    """A join whose answer the caller reads in host memory is made on the device: every estimator entry leaves its block
    there. Where one makes its block on the host (a CountVectorizer's counts), going up to come back is no gain."""
    if not union_on_device(plans):
        return False
    for v in range(len(plans)):  # small-loop(the entries)
        if (masks[v] & (MEMBER_DEVICE_DST_CSR if plans[v].answers_sparse else MEMBER_DEVICE_DST_TRANSFORM)) == 0:
            return False
    return True


def union_transform_csr(plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                        answered: List[ResultArray], own_at: List[Int], mut call: MemberCall) raises:
    """THE SPARSE ANSWER OF A UNION (lane w1108; where `union_outputs_fitted` said MEMBER_OUTPUTS_ENTRIES, _F32): the entries'
    blocks side by side as one CSR, never rows x columns words (ensemble/csr_join.mojo). Asked in slots (core/member_csr_x.mojo
    `CsrSlots.dst`: a Pipeline whose next step reads a CSR on the device), it is joined on the device and stays there; else
    its four fields are the caller's result list's. Before: every entry's block was written dense, and the joined rows were
    searched for the entries, or handed to the next step as they were. Asked in its own type (`csr_own_dst`, audit w1108a: a
    caller of a union with a float64 block, or a weighted sparse one of another type than float32), it is joined on the
    host, whose float64 every column has, each block weighed in its own type as scikit-learn weighs it. `answered`,
    `own_at`: the entries' own training outputs, of a fit_transform (`_union_parts`); empty for a transform. Once a call."""
    var slotted = csr_slots_asked(call.dst)
    var typed = csr_own_asked(call.dst)
    var there = union_on_device(plans) if slotted else (not typed and len(answered) == 0 and _joined_there(plans, masks))
    if call.dst.given() or (not slotted and call.result_sink == 0) or (slotted and not there):
        raise Error("TypeError: a FeatureUnion / ColumnTransformer member answers a sparse matrix in a result, or in slots "
                    + "of its own route's device")
    var held = UnionParts()
    var failure = String("")
    try:
        _union_parts(plans, masks, states, words, answered, own_at, call, there, there, typed, held)
        if held.wide:
            csr_join_host[DType.float64](held.parts, call.x.rows, call.result_sink)
        elif not there:
            csr_join_host(held.parts, call.x.rows, call.result_sink)
        elif len(held.parts) == 0 or call.x.rows < 1:  # (nothing to join: a matrix with no entry, as every step gives it)
            csr_join_host(List[CsrPart](), call.x.rows, call.result_sink)
        else:
            var joined = CsrSlots(plans[0].route)
            csr_join_slots(plans[0].route, held.parts, call.x.rows, joined.block)
            if slotted:
                joined.given_to(call.dst)
            else:
                csr_slots_fields(plans[0].route, joined.block, call.x.rows, held.cols, call.result_sink)
        call.out_cols = held.cols
        if held.homes:
            call.came_home()  # (nothing on a CPU route)
    except error:
        failure = String(error)
    var freed = member_handoffs_free(held.slots)  # every call that read a slot has returned
    _ = len(held.blocks) + len(held.rows) + len(held.raised)  # read through the parts' addresses above
    _ = len(held.wides) + len(held.answers) + len(answered)
    if failure.byte_length() > 0:
        raise Error(failure)
    if freed.byte_length() > 0:
        raise Error("RuntimeError: a FeatureUnion / ColumnTransformer member's hand-off slot was not freed: " + freed)


def _stored_in_parts(plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64],
                     x: MemberMatrix, given: MemberCall) raises -> Int:
    """The stored entries of the sparse entries the union `words` names (no other), over the rows `x`: each block made once
    and counted by its own number of entries, on the device where its member leaves it there. A stored zero is one, as in
    scikit-learn's count. Before: rows x columns words, searched for the values that are not zero, and home for an X in a
    slot."""
    var call = MemberCall(plans[0].route, 0)
    call.x = x
    call.x_text = given.x_text
    call.x_text_info = given.x_text_info
    var held = UnionParts()
    var failure = String("")
    var stored = 0
    try:
        _union_parts(plans, masks, states, words, List[ResultArray](), List[Int](), call, union_on_device(plans), False,
                     False, held)
        for j in range(len(held.parts)):  # small-loop(the sparse entries)
            stored += held.parts[j].stored
    except error:
        failure = String(error)
    var freed = member_handoffs_free(held.slots)
    if failure.byte_length() > 0:
        raise Error(failure)
    if freed.byte_length() > 0:
        raise Error("RuntimeError: a ColumnTransformer member's hand-off slot was not freed: " + freed)
    return stored


def union_outputs_fitted(plans: List[MemberPlan], masks: List[Int], states: List[Int], words: List[Float64], features: Int,
                         mut call: MemberCall) raises:
    """OUTPUTS of TRANSFORM of a fitted union over the caller's X width: the entries' widths summed, the hstack dtype.
    A caller that asks a fitted state with no X width (a Pipeline's step read between its fit and the next step,
    core/member_chain.mojo `member_step_through`; a nested union's entry; a search sizing its best) gets the widths over
    the `features` columns the union was fitted on, as scikit-learn's fitted ColumnTransformer resolved its columns at
    fit (`_columns`, n_features_in_)."""
    if call.flags != MEMBER_OP_TRANSFORM:
        member_unsupported(String("FeatureUnion"), call.flags)
    var u = union_parse(words)
    # lane w63-compose-ct (box job cpc1-0006, w28_compose case 10): was max(call.x.cols, 0), so a Pipeline's
    # ColumnTransformer step asked by `member_step_through` (member_call_of: x.cols 0) resolved its by-name / index columns over 0
    # columns and refused 'IndexError: index 0 is out of bounds for axis 1 with size 0'. Once per OUTPUTS call.
    var d = call.x.cols if call.x.cols > 0 else max(features, 0)
    var total = 0
    var sparse = False  # an entry's block is a sparse matrix: scikit-learn's FeatureUnion then answers one
    var joins = True  # and every entry's block may be a part of its CSR (`union_transform_csr`)
    var rounds = True  # ... of the CSR a step that reads float32 is handed, each block of another type rounded to it and
    # weighed in it, and of a caller's in float64
    var dtypes = List[Int]()
    for e in range(u.count()):  # small-loop(the entries)
        var code = u.codes[e]
        if code == UNION_DROP:
            continue
        var cols = union_columns(u, e, d)
        if _entry_empty(u, e, cols, states):
            continue  # lane w35-core: AN EMPTY SELECTION gives no column and no block dtype (scikit-learn's hstack)
        if code == UNION_PASSTHROUGH:
            total += len(cols)
            dtypes.append(MEMBER_F32)
            continue
        var asked = member_call_of(plans[code], states[code])
        total += member_step_width(plans[code], asked, MEMBER_OP_TRANSFORM)
        dtypes.append(member_step_dtype(asked))
        sparse = sparse or member_said_sparse(plans[code], asked)
        joins = joins and _joins_entry(plans[code], masks[code], asked, u.weights[e])
        rounds = rounds and (not member_said_sparse(plans[code], asked)
                             or member_entries_said(plans[code], masks[code], asked, STEP_ENTRIES))
    if (u.tailed and u.sparse) or (sparse and not u.tailed):
        call.dst.dtype |= MEMBER_OUTPUTS_SPARSE
        if joins:
            call.dst.dtype |= MEMBER_OUTPUTS_ENTRIES
        elif rounds:
            call.dst.dtype |= MEMBER_OUTPUTS_ENTRIES_F32
    # (lane w696b: a fitted union of no column answers scikit-learn's n x 0, a size; 0 is "not sized" and was refused)
    call.out_cols = total if total > 0 else MEMBER_COLS_ZERO_WIDTH
    call.out_dtype = union_out_dtype(dtypes)
    call.classes = 0


def union_output_bounds(plans: List[MemberPlan], states: List[Int], words: List[Float64], features: Int) raises -> List[Int]:
    """ColumnTransformer.output_indices_ (lane w520-s5; scikit-learn's): for every entry in entry order (the remainder
    last, 'drop' and an empty selection included with no column), the [start, stop) of its columns in transform's
    output, as start then stop: the widths `union_outputs_fitted` sums, over the `features` columns of the fit. Once per
    attribute read; a few entries."""
    var u = union_parse(words)
    var d = max(features, 0)
    var bounds = List[Int](capacity=2 * u.count())
    var at = 0
    for e in range(u.count()):  # small-loop(the entries)
        var code = u.codes[e]
        var width = 0
        if code != UNION_DROP:
            var cols = union_columns(u, e, d)
            if not _entry_empty(u, e, cols, states):
                if code == UNION_PASSTHROUGH:
                    width = len(cols)
                else:
                    var asked = member_call_of(plans[code], states[code])
                    width = member_step_width(plans[code], asked, MEMBER_OP_TRANSFORM)
        bounds.append(at)
        bounds.append(at + width)
        at += width
    return bounds^


def union_outputs_plan(plans: List[MemberPlan], words: List[Float64], mut call: MemberCall) raises:
    """OUTPUTS of TRANSFORM of a union before its fit (a fit_transform's sizing): each entry's plan asked its width over
    the entry's columns (a kind that cannot say it before a fit refuses in its own words)."""
    if call.flags != MEMBER_OP_TRANSFORM:
        member_unsupported(String("FeatureUnion"), call.flags)
    var u = union_parse(words)
    var d = max(call.x.cols, 0)
    var total = 0
    var dtypes = List[Int]()
    var by_name = False
    for e in range(u.count()):  # small-loop(the entries)
        by_name = by_name or u.sels[e] == UNION_SEL_NAMES
    for e in range(u.count()):  # small-loop(the entries)
        var code = u.codes[e]
        if code == UNION_DROP:
            continue
        # (lanes w935, w933a: a fit finds the columns given by name among its own feature names, so before it their
        # indices are not known: an entry's width is asked of their count, and the remainder's of the fit. Read here,
        # fit_transform of such a ColumnTransformer was refused "Specifying the columns using strings ...")
        if by_name and u.sels[e] == UNION_SEL_REMAINDER:
            raise Error("NotFittedError: This ColumnTransformer instance is not fitted yet (its output width is known after its fit)")
        var k: Int
        if u.sels[e] == UNION_SEL_NAMES:
            k = max(len(u.payloads[e]) - 2, 0)
        else:
            k = len(union_columns(u, e, d))
        if k == 0 and u.sels[e] != UNION_SEL_ALL:
            continue  # lane w35-core: AN EMPTY SELECTION gives no column (its estimator is left unfitted by the fit)
        if code == UNION_PASSTHROUGH:
            total += k
            dtypes.append(MEMBER_F32)
            continue
        # (lane w696c: the zero-width word is 0 columns here too, `member_step_width`'s rule; a union of none is a size)
        total += max(member_outputs(plans[code], MEMBER_OP_TRANSFORM, max(k, 1), 1), 0)
        var dtype = member_output_dtype(plans[code], MEMBER_OP_TRANSFORM, max(k, 1), 1, MEMBER_F32)
        dtypes.append(dtype)
    call.out_cols = total if total > 0 else MEMBER_COLS_ZERO_WIDTH
    call.out_dtype = union_out_dtype(dtypes)
    call.classes = 0
