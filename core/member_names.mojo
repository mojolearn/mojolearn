# SPDX-License-Identifier: Apache-2.0
"""get_feature_names_out IN CORE, ONE PORT FOR EVERY ESTIMATOR (lane W1C-CORE, orchestrator's decision (a), 2026-12-06).
Python-free.

The Python package answers get_feature_names_out from bindings/feature_names_pack.mojo; its PREFIXED rule
(`_prefixed`, :345-363) serves every transformer whose output columns are numbered components: the names are
`<type(self).__name__.lower()><i>` for i in 0 .. count-1, where count is a fitted attribute's extent (components_
rows: PCA, NMF, FastICA, ...; cluster_centers_ rows: KMeans, MiniBatchKMeans, BisectingKMeans; embedding_ columns:
Isomap; x_rotations_ columns: PLS; random_offset_ rows: RBFSampler), or an int attribute's value (n_components_ of the
random projections), or one name (NAMES_AXIS_ONE). `input_features`, when given, is checked by scikit-learn's
`_check_feature_names_in` (`_input_names` :300-327) and not used: its length must be n_features_in_. A state with no
fit is refused in `check_is_fitted`'s words. Per class rule: audit-p3-m-xdec S3, audit-p3-m-xcl section 6, lane M-SVM
SN5 (~/mojolearn-evidence/briefs-20261206/).

THE C FORM: a schema method of op SCHEMA_OP_NAMES (no member call) with `names_attribute` / `names_axis` /
`names_prefix` (core/member_schema_types.mojo SchemaMethod), called through mojolearn_member_call_named
(core/member_host_door.mojo `member_host_call`); its keyword `input_features` is a TEXT value (the names joined by
"\\x1f", or a TEXTS value) or None; the answer is ONE TEXT field "names" of a RESULT (core/result_store.mojo: rows the
name count, the NUL-ended UTF-8 names back to back). The C path has no feature_names_in_ (it never sees a
DataFrame's columns), so the "input_features is not equal to feature_names_in_" check never applies.

Cost: one attribute read (an export view, or the fitted shape) and count short strings, once per call. Serial by
nature (a handful of names).
"""
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_FAMILY, MEMBER_F32, MEMBER_F64,
    MEMBER_I32, MEMBER_I64,
)
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaEstimator, SchemaValue, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_DTYPE_TEXT, SCHEMA_NAMES_MASKED,
    SCHEMA_NAMES_TREES_EMBEDDING, SCHEMA_NAMES_VOTING, SCHEMA_HANDLE_DROP, SCHEMA_ESTIMATOR_CLASSIFIER,
    SCHEMA_NAMES_STACKING, SCHEMA_NAMES_KEEP_INDICATOR, SCHEMA_VALUE_BOOL,
)
from core.member_schema_run import schema_attribute_read, schema_attribute_rank, SchemaAttributeRead
from core.member_host_surface import member_host_shape
from core.result_store import ResultArray
from core.member_names_rules import member_names_by_rule, NAMES_KIND_PREFIXED

#: names_axis: one name (Python's NAMES_AXIS_ONE, bindings/feature_names_pack.mojo:87).
comptime MEMBER_NAMES_AXIS_ONE = -2
comptime _UNIT_SEPARATOR = UInt8(31)


def _given_count(value: SchemaValue) -> Int:
    """The number of names in an input_features TEXT value: its `texts` (a TEXTS value) or its "\\x1f"-joined
    parts. Once per call that gives them."""
    if len(value.texts) > 0:
        return len(value.texts)
    var bytes = value.text.as_bytes()
    var count = 1
    for b in range(len(bytes)):  # small-loop(the bytes of the given names)
        if bytes[b] == _UNIT_SEPARATOR:
            count += 1
    return count


def _scalar_value(attr: SchemaAttributeRead, est: String, method: String) raises -> Int:
    """The one word of a scalar attribute's view as an int (Python's int of it), by its dtype. Once per call."""
    var at = attr.data
    if at == 0 and len(attr.owned) > 0:
        at = Int(attr.owned.unsafe_ptr())
    if at == 0 or attr.rows * attr.cols < 1:
        raise Error("RuntimeError: mojolearn core: " + est + "." + method + " reads an empty scalar attribute")
    if attr.dtype == MEMBER_F64:
        return Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[])
    if attr.dtype == MEMBER_F32:
        return Int(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[])
    if attr.dtype == MEMBER_I64:
        return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[])
    if attr.dtype == MEMBER_I32:
        return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[])
    raise Error("RuntimeError: mojolearn core: " + est + "." + method + " counts its names by a scalar of dtype "
        + String(attr.dtype))


def member_feature_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                         method: Int, keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """The names of method `method` of `e` (op SCHEMA_OP_NAMES) for the state whose owner holds `record` (module
    note): Python's order: the fitted check, the count, `input_features` checked, the names."""
    ref m = e.methods[method]
    if m.names_kind != NAMES_KIND_PREFIXED:
        # lane lack-b: scikit-learn's other names rules (one-to-one, masked, spline): core/member_names_rules.mojo
        return member_names_by_rule(plan, record, state, e, method, keys, values)
    # check_is_fitted(self, attribute): a state no fit reached (record.fitted: a fit, a partial step, a load); a
    # stateless class Python answers unfitted (SparseCoder, lane lack-b2: `names_unfitted`) skips it
    if not record.fitted and not m.names_unfitted:
        raise Error("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    if m.names_rule == SCHEMA_NAMES_MASKED:
        return _masked_names(plan, record, state, e, method, keys, values)
    if m.names_rule == SCHEMA_NAMES_TREES_EMBEDDING:
        return _trees_embedding_names(plan, record, state, e, method, keys, values)
    if m.names_rule == SCHEMA_NAMES_VOTING:
        return _voting_names(plan, record, state, e, method, keys, values)
    if m.names_rule == SCHEMA_NAMES_STACKING:
        return _stacking_names(plan, record, state, e, method, keys, values)
    if m.names_rule == SCHEMA_NAMES_KEEP_INDICATOR:
        return _keep_indicator_names(plan, record, state, e, method, keys, values)
    var count = 1
    var width = -1  # the input width a stateless class checks input_features against (its parameter's columns)
    if m.names_word >= 0:
        # lane lack-b2: the count is a NEW word (a parameter: PolynomialCountSketch's n_components, SparseCoder's
        # dictionary rows, its matrix header's rows word; the next word its columns), as Python's `_n_features_out`
        if m.names_word >= len(record.words):
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " reads NEW word "
                + String(m.names_word) + " of " + String(len(record.words)))
        count = Int(record.words[m.names_word])
        if m.names_unfitted and m.names_word + 1 < len(record.words):
            width = Int(record.words[m.names_word + 1])
    elif m.names_axis != MEMBER_NAMES_AXIS_ONE:
        if m.names_attribute < 0 or m.names_attribute >= len(e.attributes):
            raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " names no attribute to count")
        var got = schema_attribute_read(plan, record, state, e, m.names_attribute)
        var rank = schema_attribute_rank(record, e.attributes[m.names_attribute])
        if got.held:
            count = Int(got.value)  # a held fitted-shape int
        elif rank == 0:
            # a SCALAR attribute's VALUE (n_components_ of the random projections, a SCALARS word: Python's
            # `_prefixed` reads `self.n_components_`, bindings/feature_names_pack.mojo). Lane SFIX-RESTORE: before,
            # its 1 x 1 view fell to the axis rule below and answered ONE name (capi smoke fam2d:72, p3xdec:494)
            count = _scalar_value(got, e.name, m.name)
        elif rank == 1:
            # a VECTOR attribute (RBFSampler's random_offset_, a 1 x q row of its block): Python's shape[0] of a 1-D
            # array is its length, rows * cols of the view whichever way it lies (`schema_attribute_shape`'s rank-1
            # extent); its shape has no axis 1. Lane SFIX-RESTORE2: before, the 1 x q view's rows answered ONE name
            if m.names_axis != 0:
                raise Error("IndexError: tuple index out of range")
            count = got.rows * got.cols
        elif m.names_axis == 0:
            count = got.rows
        elif m.names_axis == 1:
            count = got.cols
        else:
            raise Error("IndexError: tuple index out of range")
    # input_features (scikit-learn's `_check_feature_names_in`): checked against n_features_in_, not used
    for k in range(len(keys)):  # small-loop(the call's keywords: one)
        if keys[k] != "input_features":
            raise Error("TypeError: " + e.name + "." + m.name + "() got an unexpected keyword argument '" + keys[k] + "'")
        if values[k].kind == SCHEMA_VALUE_NONE:
            continue
        if values[k].kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: mojolearn core C API: " + e.name + "." + m.name + " takes input_features as TEXT "
                + "names (joined by the unit separator \\x1f) or None")
        var given = _given_count(values[k])
        var d = width if (width >= 0 and not record.fitted) else member_host_shape(
            plan, state, record.mask, record.kind, record.fitted_shape)[0]
        if d >= 0 and given != d:
            raise Error("ValueError: input_features should have length equal to number of features (" + String(d)
                + "), got " + String(given))
    # type(self).__name__.lower() (the class names are ASCII)
    var base = m.names_prefix.copy() if m.names_prefix.byte_length() > 0 else e.name.lower()
    var shown = List[UInt8]()
    for i in range(max(count, 0)):  # small-loop(the output's names, once per call)
        var one = base + String(i)
        var bytes = one.as_bytes()
        for b in range(len(bytes)):  # small-loop(the bytes of one name)
            shown.append(bytes[b])
        shown.append(UInt8(0))
    return ResultArray(String("names"), SCHEMA_DTYPE_TEXT, 1, max(count, 0), 0, shown^)


# ---- the other names rules (lane lack-a, 2026-12-07): MASKED (RFE) and TREES_EMBEDDING (RandomTreesEmbedding), as
# bindings/feature_names_pack.mojo `_masked` (:366) and `_trees_embedding` (:580) make them. One rule per method
# (SchemaMethod.names_rule, decided by the schema); each runs once per call, over the fitted metadata (the input
# columns, the forest's nodes): no loop of any other operation sees it.


def _given_names(value: SchemaValue) -> List[String]:
    """The input_features names of a TEXT value: its `texts`, or its "\\x1f"-joined parts. Once per call."""
    if len(value.texts) > 0:
        return value.texts.copy()
    var out = List[String]()
    var bytes = value.text.as_bytes()
    var start = 0
    for b in range(len(bytes) + 1):  # small-loop(the bytes of the given names)
        if b == len(bytes) or bytes[b] == _UNIT_SEPARATOR:
            out.append(String(StringSlice(unsafe_from_utf8=bytes[start:b])))
            start = b + 1
    return out^


def _input_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, method: Int,
                 keys: List[String], values: List[SchemaValue], generate: Bool) raises -> List[String]:
    """scikit-learn's `_check_feature_names_in(self, input_features, generate_names=generate)` on the C path (which
    has no feature_names_in_): the given names, their count checked against n_features_in_; else x0 .. x{d-1}, or
    none when `generate` is False (bindings/feature_names_pack.mojo `_input_names` :300-338)."""
    ref m = e.methods[method]
    var d = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[0]
    for k in range(len(keys)):  # small-loop(the call's keywords: one)
        if keys[k] != "input_features":
            raise Error("TypeError: " + e.name + "." + m.name + "() got an unexpected keyword argument '" + keys[k] + "'")
        if values[k].kind == SCHEMA_VALUE_NONE:
            continue
        if values[k].kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: mojolearn core C API: " + e.name + "." + m.name + " takes input_features as TEXT "
                + "names (joined by the unit separator \\x1f) or None")
        var given = _given_names(values[k])
        if d >= 0 and len(given) != d:
            raise Error("ValueError: input_features should have length equal to number of features (" + String(d)
                + "), got " + String(len(given)))
        return given^
    var names = List[String]()
    if not generate:
        return names^
    for i in range(max(d, 0)):  # small-loop(the input columns' names, once per call)
        names.append("x" + String(i))
    return names^


def _element(attr: SchemaAttributeRead, i: Int) raises -> Float64:
    """Element i of a contiguous 1 x n (or n x 1) attribute view, by its dtype. Once per element, once per call."""
    var at = attr.data
    if at == 0 and len(attr.owned) > 0:
        at = Int(attr.owned.unsafe_ptr())
    if attr.dtype == MEMBER_F32:
        return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=at)[i])
    if attr.dtype == MEMBER_F64:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)[i]
    if attr.dtype == MEMBER_I32:
        return Float64(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)[i])
    if attr.dtype == MEMBER_I64:
        return Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[i])
    raise Error("RuntimeError: mojolearn core: a names mask of dtype " + String(attr.dtype))


def _shown(names: List[String]) -> ResultArray:
    """ONE TEXT field "names": the NUL-ended UTF-8 names back to back (the PREFIXED form's layout)."""
    var shown = List[UInt8]()
    for i in range(len(names)):  # small-loop(the output's names, once per call)
        var bytes = names[i].as_bytes()
        for b in range(len(bytes)):  # small-loop(the bytes of one name)
            shown.append(bytes[b])
        shown.append(UInt8(0))
    return ResultArray(String("names"), SCHEMA_DTYPE_TEXT, 1, len(names), 0, shown^)


def _masked_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, method: Int,
                  keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """MASKED (`_masked`): the input names (given, else x0 ..) of the columns the fitted mask (`names_attribute`,
    RFE's support_) keeps, in column order; a mask of another length than the names is numpy's IndexError."""
    ref m = e.methods[method]
    if m.names_attribute < 0 or m.names_attribute >= len(e.attributes):
        raise Error("RuntimeError: mojolearn core: " + e.name + "." + m.name + " names no mask attribute")
    var mask = schema_attribute_read(plan, record, state, e, m.names_attribute)
    var names = _input_names(plan, record, state, e, method, keys, values, True)
    var count = mask.rows * mask.cols
    if count != len(names):
        raise Error("IndexError: boolean index did not match indexed array along axis 0; size of axis is "
            + String(len(names)) + " but size of corresponding boolean axis is " + String(count))
    var out = List[String]()
    for i in range(count):  # small-loop(the input columns, once per call)
        if _element(mask, i) != 0.0:
            out.append(names[i])
    _ = mask.data  # the view is read above
    return _shown(out)


def _export_view(plan: MemberPlan, state: Int, block: Int) raises -> MemberMatrix:
    """Block `block` of the fitted state as the member exports it (a view the state owns; no copy)."""
    var call = MemberCall(plan.route, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _trees_embedding_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                           method: Int, keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """TREES_EMBEDDING (`_trees_embedding`): `randomtreesembedding_<tree>_<node within the tree>` for each output
    column, from the forest member's leaf numbering (core/forest_member_run.mojo FM_BLOCK_RTE_NODE_COL: each node's
    output column, -1 a split node; FM_BLOCK_RTE_TREE_BASE: each tree's first node; FM_BLOCK_RTE_WIDTH: the width,
    n_output_features_); input_features is checked, not used."""
    var width_view = _export_view(plan, state, MEMBER_BLOCK_FAMILY + 19)
    var bases_view = _export_view(plan, state, MEMBER_BLOCK_FAMILY + 18)
    var columns_view = _export_view(plan, state, MEMBER_BLOCK_FAMILY + 17)
    _ = _input_names(plan, record, state, e, method, keys, values, False)
    var width = Int(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=width_view.data)[0])
    var trees = bases_view.rows * bases_view.cols
    var nodes = columns_view.rows * columns_view.cols
    var bases = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=bases_view.data)
    var columns = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=columns_view.data)
    var out = List[String](length=max(width, 0), fill=String(""))
    var tree = 0
    for g in range(nodes):  # driver-loop: over the forest's nodes (model structure), once per call
        while tree + 1 < trees and g >= Int(bases[tree + 1]):
            tree += 1
        var column = Int(columns[g])
        if column < 0:
            continue
        if column >= width or trees == 0:
            raise Error("ValueError: the fitted leaf numbering does not match n_output_features_")
        out[column] = "randomtreesembedding_" + String(tree) + "_" + String(g - Int(bases[tree]))
    return _shown(out)


def _voting_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, method: Int,
                  keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """VOTING (`_voting`, bindings/feature_names_pack.mojo:537): `<class name lower>_<estimator name>` for each
    estimator of `estimators` that is not 'drop' (its names are the ESTIMATOR_LIST value's `keys`, a 'drop' entry
    the handle SCHEMA_HANDLE_DROP), or, for VotingClassifier(voting='soft'), `<...>_<name><k>` for each fitted class
    k (transform flattens every member's probabilities). input_features is checked, not used."""
    _ = _input_names(plan, record, state, e, method, keys, values, False)
    var base = e.name.lower()
    var at = -1
    var soft = False
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per call)
        if record.keys[k] == "estimators":
            at = k
        elif record.keys[k] == "voting":
            ref v = record.values[k]
            soft = (v.text == "soft") if v.kind == SCHEMA_VALUE_TEXT else v.number == 1.0
    if at < 0:
        raise Error("TypeError: estimators must be a list of (name, estimator) pairs")
    ref members = record.values[at]
    var classes = 0
    if soft and e.role == SCHEMA_ESTIMATOR_CLASSIFIER:
        classes = member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[2]
    var out = List[String]()
    for i in range(len(members.keys)):  # driver-loop: over the ensemble's members (model structure), once per call
        if i < len(members.handles) and members.handles[i] == Int64(SCHEMA_HANDLE_DROP):
            continue
        if classes == 0:
            out.append(base + "_" + members.keys[i])
        else:
            for c in range(classes):  # small-loop(the fitted classes)
                out.append(base + "_" + members.keys[i] + String(c))
    return _shown(out)


# ---- lane lack-a2 (2026-12-07): STACKING (StackingClassifier / StackingRegressor) and KEEP_INDICATOR
# (IterativeImputer), as bindings/feature_names_pack.mojo `_stacking` (:557) and `_keep_indicator` (:484) make them;
# each once per call over fitted metadata (the members, the input columns).


def _named_bool(record: MemberSchemaRecord, name: String) -> Bool:
    """A Bool named value of the state (`passthrough`), False when not given (its schema default)."""
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per call)
        if record.keys[k] == name:
            ref v = record.values[k]
            if v.kind == SCHEMA_VALUE_BOOL or v.kind == SCHEMA_VALUE_TEXT:
                return v.number != 0.0
            return v.kind != SCHEMA_VALUE_NONE and v.number != 0.0
    return False


def _stacking_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, method: Int,
                    keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """STACKING (`_stacking`): `<class name lower>_<estimator name>` for each estimator that is not 'drop' whose
    fitted width is 1, else `<...>_<name><k>` for k < its width (the meta features each member feeds the final
    estimator: core/ensemble_member.mojo META_BLOCK_WIDTHS, int64 1 x stacked members), then, with
    passthrough=True, the input names (given, else x0 ..)."""
    var passthrough = _named_bool(record, String("passthrough"))
    var names = _input_names(plan, record, state, e, method, keys, values, passthrough)
    var base = e.name.lower()
    var at = -1
    for k in range(len(record.keys)):  # small-loop(the state's named values, once per call)
        if record.keys[k] == "estimators":
            at = k
    if at < 0:
        raise Error("TypeError: estimators must be a list of (name, estimator) pairs")
    ref members = record.values[at]
    var widths_view = _export_view(plan, state, MEMBER_BLOCK_FAMILY + 1)  # META_BLOCK_WIDTHS
    var count = widths_view.rows * widths_view.cols
    if widths_view.dtype != MEMBER_I64:
        raise Error("RuntimeError: mojolearn core: " + e.name + "'s member widths are not int64 words")
    var widths = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=widths_view.data)
    var active = List[String]()
    for i in range(len(members.keys)):  # driver-loop: over the ensemble's members (model structure), once per call
        if i < len(members.handles) and members.handles[i] == Int64(SCHEMA_HANDLE_DROP):
            continue
        active.append(members.keys[i])
    if count != len(active):
        raise Error("ValueError: the fitted member widths must be one per active estimator")
    var out = List[String]()
    for i in range(len(active)):  # driver-loop: over the active members (model structure)
        var width = Int(widths[i])
        if width == 1:
            out.append(base + "_" + active[i])
        else:
            for k in range(width):  # small-loop(one member's output columns, metadata)
                out.append(base + "_" + active[i] + String(k))
    if passthrough:
        for i in range(len(names)):  # small-loop(the input columns' names)
            out.append(names[i])
    return _shown(out)


def _index_list(view: MemberMatrix) -> List[Int]:
    """A float32 1 x n index view (the IterativeImputer owner's) as ints, copied once (the next export of the same
    owner may reuse the words)."""
    var count = view.rows * view.cols
    var out = List[Int](capacity=count)
    if count > 0:
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data)
        for i in range(count):  # small-loop(the columns of one index list, once per call)
            out.append(Int(src[i]))
    return out^


def _keep_indicator_names(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator,
                          method: Int, keys: List[String], values: List[SchemaValue]) raises -> ResultArray:
    """KEEP_INDICATOR (`_keep_indicator`): the input names (given, else x0 ..) of the kept columns, then
    `missingindicator_<name>` of each indicator column. The kept and indicator column indices are the IterativeImputer
    owner's float32 export blocks MEMBER_BLOCK_FAMILY + 14 and + 16 (core/meta_iterimp_owner.mojo II_BLOCK_INITIAL + 4
    and + 6); an index outside the names is numpy's IndexError, as Python's."""
    var keep = _index_list(_export_view(plan, state, MEMBER_BLOCK_FAMILY + 14))
    var indicator = _index_list(_export_view(plan, state, MEMBER_BLOCK_FAMILY + 16))
    var names = _input_names(plan, record, state, e, method, keys, values, True)
    var out = List[String](capacity=len(keep) + len(indicator))
    for i in range(len(keep)):  # small-loop(the kept columns, once per call)
        if keep[i] < 0 or keep[i] >= len(names):
            raise Error("IndexError: index out of range")
        out.append(names[keep[i]])
    for i in range(len(indicator)):  # small-loop(the indicator columns, once per call)
        if indicator[i] < 0 or indicator[i] >= len(names):
            raise Error("IndexError: index out of range")
        out.append("missingindicator_" + names[indicator[i]])
    return _shown(out)
