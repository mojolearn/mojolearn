# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ATTRIBUTES THAT ARE AN ESTIMATOR MADE AT THE READ (lane w1107, 2026-12-29): scikit-learn's attributes that hold another
estimator, which a fitted state of this library does not hold as one but can say from what it holds. Each is a RESULT
attribute of the schema ("result": true), answered as every handle-valued attribute is (ensemble/meta_admit_result.mojo's
module note): an int64 field of a NEW state that the caller owns, beside its family; nothing is cached, so read it once
and keep it. By class (`made_attribute`):

  estimator_        a forest's, an IsolationForest's: the unfitted tree that every tree is a copy of
                    RANSACRegressor's: the regressor of the final fit (its coefficients put in a LinearRegression; another
                    regressor fitted again on the inliers the state keeps, the final fit itself)
  indicator_        SimpleImputer, KNNImputer: the MissingIndicator of the columns that had a missing value in the fit; None
                    without add_indicator
  le_               VotingClassifier: the LabelEncoder of its classes
  named_estimators  the voting and stacking classes: the estimators as given, by name (a NEW unfitted state each)
  max_features_     SelectFromModel: the number, only when max_features was given
  nbrs_             Isomap: a NearestNeighbors over the training rows
  kernel_pca_       Isomap: a KernelPCA of the kernel -d^2 / 2 of the kept geodesic distances
  tree_             KernelDensity: the KDTree or BallTree of the training rows
  random_state_     LatentDirichletAllocation: a RandomStream of the fit's seed
  base_estimator_   GaussianProcessClassifier of two classes: the binary model

COST: nothing on any fit; a construction, and for the fitted ones that estimator's own fit, once per read, on the column the
state runs on (its `device` is handed on). No state."""
from std.math import nan
from core.answer_fields import answer_texts
from core.archive_member_common import archive_value_bool, archive_value_int, archive_value_text
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.abi.abi_core import (
    MemberCall, MemberMatrix, member_block_view, member_call, MEMBER_BLOCK_COEF, MEMBER_BLOCK_FAMILY,
    MEMBER_BLOCK_INTERCEPT, MEMBER_BLOCK_SCALARS, MEMBER_IMPORT_DONE, MEMBER_OP_FIT, MEMBER_OP_IMPORT,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.host_door_make_api import member_host_attribute_state
from core.member_host_make import member_host_new_named
from core.member_host_surface import member_host_shape
from core.member_labels_types import MEMBER_LABELS_TEXT
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
from core.member_schema_run import schema_attribute_find, schema_attribute_items
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_TEXT, SchemaValue,
)
from core.member_state_drop import member_state_free_made, member_state_mint_or_free, member_state_unmade
from core.member_state_entry import MemberStatePtr, member_state_find, member_state_find_held
from core.member_state_ops import member_state_fit, member_state_mint_words, member_state_new_named
from core.result_store import ResultArray
from core.seed_stream import seed_marked

comptime _FAM = MEMBER_BLOCK_FAMILY
#: the blocks read (each file's own names): x_prep/prep_member.mojo PREP_BLOCK_ANCHOR, cluster/xneighbors_member.mojo
#: IM_BLOCK_MISSING, decomposition/xdecomp_member.mojo _ISO_DIST and _ISO_FITX, dbscan/density_member.mojo _BLOCK_TRAIN and
#: _BLOCK_WEIGHTS, x_linear/linext_member.mojo LX_BLOCK_MSE_PATH (a RANSACRegressor's inliers)
comptime _SIMPLE_MISSING = _FAM + 3
comptime _KNN_MISSING = _FAM + 2
comptime _ISO_DISTANCES = _FAM
comptime _ISO_ROWS = _FAM + 8
comptime _KDE_ROWS = _FAM + 4
comptime _KDE_WEIGHTS = _FAM + 5
comptime _RANSAC_INLIERS = _FAM + 1

comptime _F32H = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64H = MutPointer[Float64, MutUntrackedOrigin]


def made_attribute_names(estimator: String, name: String) -> Bool:
    """Whether attribute `name` of class `estimator` is made here (module note). A few compares, once per read of a
    RESULT attribute."""
    if name == "estimator_":
        return _template(estimator).byte_length() > 0 or estimator == "RANSACRegressor"
    if name == "named_estimators":
        return (estimator == "VotingClassifier" or estimator == "VotingRegressor" or estimator == "StackingClassifier"
                or estimator == "StackingRegressor")
    return ((name == "indicator_" and (estimator == "SimpleImputer" or estimator == "KNNImputer"))
            or (name == "le_" and estimator == "VotingClassifier")
            or (name == "max_features_" and estimator == "SelectFromModel")
            or ((name == "nbrs_" or name == "kernel_pca_") and estimator == "Isomap")
            or (name == "tree_" and estimator == "KernelDensity")
            or (name == "random_state_" and estimator == "LatentDirichletAllocation")
            or (name == "base_estimator_" and estimator == "GaussianProcessClassifier"))


def _template(estimator: String) -> String:
    """The class of the tree that a forest class copies; empty for any other class."""
    if estimator == "RandomForestClassifier":
        return String("DecisionTreeClassifier")
    if estimator == "RandomForestRegressor":
        return String("DecisionTreeRegressor")
    if estimator == "ExtraTreesClassifier":
        return String("ExtraTreeClassifier")
    if estimator == "ExtraTreesRegressor" or estimator == "RandomTreesEmbedding" or estimator == "IsolationForest":
        return String("ExtraTreeRegressor")
    return String("")


struct _Named(Movable):
    """The class and the named values of a state to make."""
    var index: Int
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self, name: String) raises:
        self.index = schema_find(name)
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        if self.index < 0:
            raise Error("NotImplementedError: mojolearn: this library has no " + name)

    def put(mut self, name: String, var value: SchemaValue):
        self.keys.append(name)
        self.values.append(value^)

    def has(self, name: String) raises -> Bool:
        """Whether the class has the parameter `name`."""
        ref e = schema_estimator_ref(self.index)[]
        for p in range(len(e.params)):  # small-loop(the new class's parameters)
            if e.params[p].name == name:
                return True
        return False

    def carry(mut self, record: MemberSchemaRecord, name: String, given: String) raises:
        """The value of `given` in `record` as the new state's `name`: when it was given, and the new class has it."""
        for k in range(len(record.keys)):  # small-loop(the state's named values)
            if record.keys[k] == given:
                if self.has(name):
                    self.put(name, record.values[k].copy())
                return

    def seed(mut self, var value: SchemaValue) raises:
        """`value` for random_state, over the one it has (scikit-learn's `set_params(random_state=)`); nothing for a class
        without it."""
        if not self.has(String("random_state")):
            return
        for k in range(len(self.keys)):  # small-loop(the named values)
            if self.keys[k] == "random_state":
                self.values[k] = value^
                return
        self.put(String("random_state"), value^)

    def host(mut self, record: MemberSchemaRecord) raises:
        """Where and in which numeric mode the state runs."""
        self.carry(record, String("device"), String("device"))
        self.carry(record, String("numeric_mode"), String("numeric_mode"))

    def made(self) raises -> Int:
        return member_state_new_named(self.index, self.keys, self.values)

    def fitted(self, x: MemberMatrix, y: MemberMatrix, weights: MemberMatrix) raises -> Int:
        """The state made and fitted on host rows, which its fit copies where it reads them later (core/member_abi.mojo THE
        LIFETIME RULE): the C library's own fit. A refused fit frees it."""
        var handle = self.made()
        try:
            var entry = member_state_find(handle)
            var call = MemberCall(entry[].plan.route, entry[].state)
            call.x = x
            call.y = y
            call.weights = weights
            member_state_fit(entry, call, 0, x.rows, x.cols, List[String](), List[SchemaValue]())
        except error:
            member_state_free_made(handle)
            raise error^
        return handle


def _value(record: MemberSchemaRecord, name: String) -> SchemaValue:
    """The named value `name` of `record`; None when it was not given."""
    for k in range(len(record.keys)):  # small-loop(the state's named values)
        if record.keys[k] == name:
            return record.values[k].copy()
    return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def _fit_seed(record: MemberSchemaRecord) -> SchemaValue:
    """The seed of the state's fit, a number: random_state as given, 0 for None (every fit's own), and for a RandomStream
    given as random_state the seed the fit drew from it (core/seed_stream.mojo: the value's integer), not the stream,
    from which another estimator's fit would draw again."""
    var seed = _value(record, String("random_state"))
    if seed.kind == SCHEMA_VALUE_NONE:
        return archive_value_int(0)
    if seed_marked(seed):
        return archive_value_int(Int(seed.integer))
    return seed^


def _words(var name: String, values: List[Int], rank: Int) -> ResultArray:
    var data = List[UInt8](length=8 * len(values), fill=UInt8(0))
    var at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))
    for k in range(len(values)):  # small-loop(one attribute's handles)
        at[unsafe_offset=k] = Int64(values[k])
    return ResultArray(name^, MEMBER_I64, rank, len(values), 0, data^)


def _absent(record: MemberSchemaRecord, name: String, why: String) -> Error:
    return Error("AttributeError: '" + record.name + "' object has no attribute '" + name + "'" + why)


def made_attribute(entry: MemberStatePtr, name: String) raises -> List[ResultArray]:
    """Attribute `name` of the state `entry`, which `made_attribute_names` knows (module note). Once per read."""
    ref record = entry[].record
    if name == "named_estimators":
        return _named_estimators(record)
    if not record.fitted:
        raise Error("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with appropriate "
                    + "arguments before using this estimator.")
    if name == "max_features_":
        var given = _value(record, String("max_features"))
        if given.kind == SCHEMA_VALUE_NONE:
            raise _absent(record, name, String(" (max_features is None)"))
        var number = List[ResultArray]()
        number.append(_words(name.copy(), [Int(given.integer)], 0))
        return number^
    var handle = 0
    if name == "estimator_" and record.name == "RANSACRegressor":
        handle = _consensus(entry)
    elif name == "estimator_":
        var tree = _Named(_template(record.name))
        if record.name == "IsolationForest":
            tree.put(String("max_features"), archive_value_int(1))
            tree.put(String("splitter"), archive_value_text(String("random")))
            tree.carry(record, String("random_state"), String("random_state"))
        tree.host(record)
        handle = tree.made()
    elif name == "indicator_":
        handle = _indicator(entry)
    elif name == "le_":
        handle = _encoder(record)
    elif name == "nbrs_":
        handle = _neighbours(entry)
    elif name == "kernel_pca_":
        handle = _kernel_pca(entry)
    elif name == "tree_":
        handle = _density_tree(entry)
    elif name == "random_state_":
        var stream = _Named(String("RandomStream"))
        stream.put(String("seed"), _fit_seed(record))
        stream.host(record)
        handle = stream.made()
    else:
        handle = _binary_model(entry)
    var fields = List[ResultArray]()
    fields.append(_words(name.copy(), [handle], 0))
    var family = -1
    if handle != 0:
        family = member_state_find(handle)[].plan.family
    fields.append(_words(String("family"), [family], 0))
    return fields^


def _named_estimators(record: MemberSchemaRecord) raises -> List[ResultArray]:
    """scikit-learn's `Bunch(**dict(self.estimators))`: a NEW state of each entry's class and settings, by name; none (0)
    for 'drop' and 'passthrough'. It needs no fit."""
    var listed = _value(record, String("estimators"))
    var handles = List[Int]()
    var families = List[Int]()
    var u = 0
    try:
        for j in range(len(listed.handles)):  # small-loop(the entries)
            var h = Int(listed.handles[j])
            if h == SCHEMA_HANDLE_DROP or h == SCHEMA_HANDLE_PASSTHROUGH:
                handles.append(0)
                families.append(-1)
                continue
            handles.append(member_state_new_named(record.nested_index[u], record.nested_keys[u], record.nested_values[u]))
            families.append(schema_estimator_ref(record.nested_index[u])[].family)
            u += 1
    except error:
        for k in range(len(handles)):  # small-loop(the states made before the refusal)
            member_state_free_made(handles[k])
        raise error^
    var fields = List[ResultArray]()
    fields.append(_words(String("named_estimators"), handles, 1))
    fields.append(_words(String("family"), families, 1))
    if len(listed.keys) == len(handles):
        fields.append(answer_texts(String("names"), listed.keys))
    return fields^


def _consensus(entry: MemberStatePtr) raises -> Int:
    """RANSACRegressor.estimator_. The least squares keep the final coefficients: they are put in a LinearRegression of the
    given one's settings. Another regressor's final fit is made again on the inliers the state keeps ([X, y, weights],
    rows x (d + targets [+ 1]) float32 words, x_linear/linext_member.mojo `_ransac_nested`): the same fit."""
    ref record = entry[].record
    var given = _value(record, String("estimator"))
    var least = given.kind != SCHEMA_VALUE_ESTIMATOR
    var made = _Named(String("LinearRegression"))
    if not least:
        var held = member_state_find_held(Int(given.integer))
        least = held[].record.name == "LinearRegression"
        made = _Named(held[].record.name)
        made.keys = held[].record.keys.copy()
        made.values = held[].record.values.copy()
    else:
        made.host(record)
    if not least:
        made.seed(_fit_seed(record))  # the regressor of every trial has the RANSACRegressor's (ensemble/nested_regressor_entry.mojo)
        var scalars = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_SCALARS)
        var s = _F64H(unsafe_from_address=scalars.data)
        var rows = Int(s[unsafe_offset=7])
        var weighted = s[unsafe_offset=8] != 0.0
        var words = member_block_view(entry[].plan, entry[].state, _RANSAC_INLIERS)
        var d = Int(s[unsafe_offset=6])
        var targets = Int(s[unsafe_offset=4])
        if words.rows * words.cols != rows * (d + targets + (1 if weighted else 0)):
            raise Error("ValueError: mojolearn: a RANSACRegressor's inlier rows do not have the size its scalars say")
        var y = words.data + 4 * rows * d
        var weights = MemberMatrix()
        if weighted:
            weights = MemberMatrix(y + 4 * rows * targets, rows, 1)
        return made.fitted(MemberMatrix(words.data, rows, d), MemberMatrix(y, rows, targets), weights)
    var coef = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_COEF)
    var intercept = member_block_view(entry[].plan, entry[].state, MEMBER_BLOCK_INTERCEPT)
    var targets = max(coef.rows, 1)
    var line = member_host_new_named(made.index, made.keys, made.values)
    try:
        var scalars = List[Float64](capacity=targets + 1)
        for t in range(targets):  # small-loop(the targets' intercepts)
            scalars.append(Float64(_F32H(unsafe_from_address=intercept.data)[unsafe_offset=t]))
        scalars.append(0.0)  # the y mean, which no prediction reads
        var put = MemberCall(line.plan.route, line.state)
        put.block = MEMBER_BLOCK_COEF
        put.x = coef
        _ = member_call(line.plan.member, MEMBER_OP_IMPORT, put)
        var rest = MemberCall(line.plan.route, line.state)
        rest.block = MEMBER_BLOCK_SCALARS
        rest.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, targets + 1, MEMBER_F64)
        rest.flags = MEMBER_IMPORT_DONE
        _ = member_call(line.plan.member, MEMBER_OP_IMPORT, rest)
        _ = len(scalars)  # read by the import through its address
        line.record.fitted = True
        line.record.y_matrix = record.y_matrix
        line.record.fitted_shape = record.fitted_shape.copy()
    except error:
        member_state_unmade(line.plan, line.state)
        raise error^
    var kept = MemberSchemaRecord()
    swap(kept, line.record)
    return member_state_mint_or_free(line.plan, line.state, kept^)


def _indicator(entry: MemberStatePtr) raises -> Int:
    """The imputers' indicator_: a MissingIndicator fitted on one row that is missing where the fit saw a missing value, so
    its features_ are those columns. 0 (None) without add_indicator."""
    ref record = entry[].record
    var asked = _value(record, String("add_indicator"))
    if asked.integer == 0 and asked.number == 0.0:
        return 0
    var simple = record.name == "SimpleImputer"
    var columns = member_block_view(entry[].plan, entry[].state, _SIMPLE_MISSING if simple else _KNN_MISSING)
    var d = member_host_shape(entry[].plan, entry[].state, record.mask, record.kind, record.fitted_shape)[0]
    var marker = _value(record, String("missing_values"))
    var missing = nan[DType.float32]()
    if marker.kind != SCHEMA_VALUE_NONE and marker.number == marker.number:
        missing = Float32(marker.number)
    var row = List[Float32](length=d, fill=Float32(1.0) if missing == Float32(0.0) else Float32(0.0))
    for k in range(columns.rows * columns.cols):  # small-loop(the columns that had a missing value)
        var c = 0
        if simple:
            c = Int(_F32H(unsafe_from_address=columns.data)[unsafe_offset=k])
        else:
            c = Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=columns.data)[unsafe_offset=k])
        if c < 0 or c >= d:
            raise Error("ValueError: mojolearn: the " + record.name + "'s missing columns name one that its fit had not")
        row[c] = missing
    var made = _Named(String("MissingIndicator"))
    made.carry(record, String("missing_values"), String("missing_values"))
    made.put(String("error_on_new"), archive_value_bool(False))
    made.host(record)
    var handle = made.fitted(MemberMatrix(Int(row.unsafe_ptr()), 1, d), MemberMatrix(), MemberMatrix())
    _ = len(row)  # read by the fit through its address
    return handle


def _encoder(record: MemberSchemaRecord) raises -> Int:
    """VotingClassifier.le_: a LabelEncoder fitted on one code a class, then given the vote's classes (the form of
    OneVsRestClassifier's label_binarizer_, ensemble/meta_admit_result.mojo)."""
    var k = 0
    if len(record.labels) > 0:
        k = record.labels[0].count()
    elif len(record.fitted_shape) == 3:
        k = record.fitted_shape[2]
    if k < 1:
        raise _absent(record, String("le_"), String(""))
    var named = _Named(String("LabelEncoder"))
    named.host(record)
    var made = member_host_new_named(named.index, named.keys, named.values)
    try:
        var codes = List[Int32](capacity=k)
        for c in range(k):  # small-loop(the classes)
            codes.append(Int32(c))
        var fit = MemberCall(made.plan.route, made.state)
        fit.y = MemberMatrix(Int(codes.unsafe_ptr()), k, 1, MEMBER_I32)
        fit.classes = k
        _ = member_call(made.plan.member, MEMBER_OP_FIT, fit)
        _ = len(codes)  # read by the fit through its address
        if len(record.labels) > 0:
            if record.labels[0].dtype == MEMBER_LABELS_TEXT:
                made.record.y_dtype = record.y_dtype
            made.record.keep_labels(record.labels[0].copy())
        made.record.fitted = True
    except error:
        member_state_unmade(made.plan, made.state)
        raise error^
    var kept = MemberSchemaRecord()
    swap(kept, made.record)
    return member_state_mint_or_free(made.plan, made.state, kept^)


def _neighbours(entry: MemberStatePtr) raises -> Int:
    """Isomap.nbrs_: a NearestNeighbors of its settings over the training rows it keeps."""
    ref record = entry[].record
    var made = _Named(String("NearestNeighbors"))
    var by_radius = _value(record, String("radius"))
    if by_radius.kind != SCHEMA_VALUE_NONE:
        made.carry(record, String("radius"), String("radius"))
    else:
        made.carry(record, String("n_neighbors"), String("n_neighbors"))
    made.carry(record, String("algorithm"), String("neighbors_algorithm"))
    made.carry(record, String("metric"), String("metric"))
    made.carry(record, String("p"), String("p"))
    made.carry(record, String("metric_params"), String("metric_params"))
    made.host(record)
    return made.fitted(member_block_view(entry[].plan, entry[].state, _ISO_ROWS), MemberMatrix(), MemberMatrix())


def _kernel_pca(entry: MemberStatePtr) raises -> Int:
    """Isomap.kernel_pca_: scikit-learn's KernelPCA(kernel='precomputed') of G = -1/2 dist_matrix_^2, fitted again on the
    distances the state keeps."""
    ref record = entry[].record
    var d = member_block_view(entry[].plan, entry[].state, _ISO_DISTANCES)
    var n = d.rows
    var kernel = List[Float32](unsafe_uninit_length=n * d.cols)
    var src = _F32H(unsafe_from_address=d.data)
    var dst = _F32H(unsafe_from_address=Int(kernel.unsafe_ptr()))
    var words = n * d.cols
    var tasks = host_predict_task_count_work(words, words)
    var chunk = host_predict_chunk(words, tasks)

    def task(unit: Int) {imm src, imm dst, imm chunk, imm words}:
        for i in range(unit * chunk, min((unit + 1) * chunk, words)):  # native data loop (one host task's words)
            var square = src[unsafe_offset=i] * src[unsafe_offset=i]
            dst[unsafe_offset=i] = Float32(-0.5) * square

    host_parallelize(task, tasks)
    var made = _Named(String("KernelPCA"))
    made.carry(record, String("n_components"), String("n_components"))
    if _value(record, String("n_components")).kind == SCHEMA_VALUE_NONE:
        made.put(String("n_components"), archive_value_int(2))  # Isomap's default; KernelPCA's keeps every component
    made.put(String("kernel"), archive_value_text(String("precomputed")))
    made.carry(record, String("eigen_solver"), String("eigen_solver"))
    made.carry(record, String("tol"), String("tol"))
    made.carry(record, String("max_iter"), String("max_iter"))
    made.host(record)
    var handle = made.fitted(MemberMatrix(Int(kernel.unsafe_ptr()), n, d.cols), MemberMatrix(), MemberMatrix())
    _ = len(kernel)  # read by the fit through its address
    return handle


def _density_tree(entry: MemberStatePtr) raises -> Int:
    """KernelDensity.tree_: the tree its algorithm names over the training rows; under 'auto' the KDTree, or the BallTree
    for a metric that a KDTree does not take (scikit-learn's `_choose_algorithm`)."""
    ref record = entry[].record
    var algorithm = _value(record, String("algorithm")).text.copy()
    var metric = _value(record, String("metric"))
    var planar = metric.kind != SCHEMA_VALUE_TEXT or (
        metric.text == "euclidean" or metric.text == "l2" or metric.text == "minkowski" or metric.text == "p"
        or metric.text == "manhattan" or metric.text == "cityblock" or metric.text == "l1" or metric.text == "chebyshev"
        or metric.text == "infinity")
    var made = _Named(String("BallTree") if algorithm == "ball_tree" or (algorithm != "kd_tree" and not planar)
                      else String("KDTree"))
    made.carry(record, String("leaf_size"), String("leaf_size"))
    made.carry(record, String("metric"), String("metric"))
    made.carry(record, String("metric_params"), String("metric_params"))
    made.host(record)
    var weights = member_block_view(entry[].plan, entry[].state, _KDE_WEIGHTS)
    var count = weights.rows * weights.cols
    if count > 0:
        var words = List[Float64](capacity=count)
        for i in range(count):  # small-loop(one weight a training row, once per read)
            words.append(Float64(_F32H(unsafe_from_address=weights.data)[unsafe_offset=i]))
        made.put(String("sample_weight"), SchemaValue(SCHEMA_VALUE_ARRAY, words^, 0, List[String]()))
    return made.fitted(member_block_view(entry[].plan, entry[].state, _KDE_ROWS), MemberMatrix(), MemberMatrix())


def _binary_model(entry: MemberStatePtr) raises -> Int:
    """GaussianProcessClassifier.base_estimator_ of two classes: the one binary Laplace model, estimators_' first item. Of
    more classes scikit-learn holds a OneVsRestClassifier or OneVsOneClassifier around them, which this classifier does not:
    refused, naming where the models are."""
    ref record = entry[].record
    ref e = schema_estimator_ref(record.index)[]
    var which = schema_attribute_find(e, String("estimators_"))
    var items = schema_attribute_items(entry[].plan, record, entry[].state, e, which)
    if items != 1:
        raise _absent(record, String("base_estimator_"), String(" past two classes: scikit-learn's is the multi-class wrapper ")
                      + "of its binary models, which are here in estimators_")
    var made = member_host_attribute_state(entry[].plan, record, entry[].state, e, which, 0)
    return member_state_mint_words(made^)
