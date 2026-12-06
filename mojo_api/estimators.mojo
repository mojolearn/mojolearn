# SPDX-License-Identifier: Apache-2.0
"""THE MOJO ADAPTER'S TYPED ESTIMATORS, FIRST SLICE (lane MOJOAPI, 2026-12-05): StandardScaler, MinMaxScaler,
KMeans, LinearRegression, Ridge, RandomForestClassifier and RandomForestRegressor for Mojo (and MAX) programs,
each a thin typed shell over one `Member` (mojo_api/member.mojo) on the host column: the same member route,
admission, refusal texts, defaults and lifetime rule as the Python package and the C API. No arithmetic here.

Data: row-major `List[Float32]` with its (rows, cols), the form the native package's own tests pass
(packaging/native/tests/cpu.mojo `host_gemm_identical(a, b, OP_NN, 2, 2, 3)`); class codes `List[Int32]`
(0 .. classes-1, encoded by the caller: the C API's convention); results are new Lists. A caller holding its own
memory (an UnsafePointer, a MAX host buffer's address) uses `.member` with `host_matrix` (no copy).

Defaults: the Python constructors' (core/member_host_surface.mojo `member_host_defaults`), then the arguments
given here written into the family's documented word positions (core/scaler_member.mojo, core/kmeans_member.mojo,
glm/linear_member.mojo, core/forest_member_run.mojo). Hyperparameter CHECKS of the Python constructors live in
Python (bindings/mojolearn/*.py) and are not repeated here: a value the member or kernel refuses is refused in
its words; MOJOAPI-RESULT.md lists this gap.

One public call is one member operation (serial by nature; the member's RUN is parallel inside).
"""
from std.memory import bitcast
from core.member_abi import (
    MemberMatrix, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM,
    MEMBER_F32, MEMBER_I32, MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
)
from core.member_families import MEMBER_FAMILY_SCALER, MEMBER_FAMILY_KMEANS, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_FOREST
from core.member_host_surface import member_host_defaults, MEMBER_HOST_DEPTH_UNLIMITED
from core.forest_member_run import FM_HEAD
from mojo_api.member import Member, f32_matrix, i32_matrix, mojo_api_error


# ---- shared shells


def _f32_out(rows: Int, cols: Int) -> List[Float32]:
    return List[Float32](length=rows * cols, fill=0.0)


def _apply_f32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
    """`operation` into a new float32 rows x (its OUTPUTS width) List."""
    var view = f32_matrix(x, rows, cols, "X")
    var width = member.outputs(operation, cols, 1)[0]
    var out = _f32_out(rows, width)
    _ = member.apply(operation, view, MemberMatrix(Int(out.unsafe_ptr()) if len(out) > 0 else 0, rows, width, MEMBER_F32))
    return out^


def _apply_i32(mut member: Member, operation: Int, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:
    """`operation` (one int32 a row) into a new List."""
    var view = f32_matrix(x, rows, cols, "X")
    var out = List[Int32](length=rows, fill=-1)
    _ = member.apply(operation, view, MemberMatrix(Int(out.unsafe_ptr()) if len(out) > 0 else 0, rows, 1, MEMBER_I32))
    return out^


def _no_matrix() -> MemberMatrix:
    return MemberMatrix()


def _weights(w: List[Float32], rows: Int) raises -> MemberMatrix:
    """sample_weight: empty = not given, else one float32 a row."""
    if len(w) == 0:
        return MemberMatrix()
    if len(w) != rows:
        raise mojo_api_error("sample_weight holds " + String(len(w)) + " values; X has " + String(rows) + " rows")
    return MemberMatrix(Int(w.unsafe_ptr()), rows, 1, MEMBER_F32)


def _row(block: List[Float32], row: Int, cols: Int) -> List[Float32]:
    var out = List[Float32](capacity=cols)
    for j in range(cols):  # small-loop(one fitted row of features)
        out.append(block[row * cols + j])
    return out^


# ---- StandardScaler / MinMaxScaler (family 34)


struct StandardScaler(Movable):
    """sklearn's StandardScaler(with_mean=True, with_std=True). NaN in X is data (ignored by the statistics,
    kept by transform), as the Python estimator; sample weights at fit."""

    var member: Member

    def __init__(out self, with_mean: Bool = True, with_std: Bool = True) raises:
        var words = member_host_defaults(MEMBER_FAMILY_SCALER, 0)
        words[1] = 1.0 if with_mean else 0.0
        words[2] = 1.0 if with_std else 0.0
        self.member = Member(MEMBER_FAMILY_SCALER, words)

    def fit(mut self, x: List[Float32], rows: Int, cols: Int, sample_weight: List[Float32] = List[Float32]()) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), _no_matrix(), _weights(sample_weight, rows), 0)

    def transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return _apply_f32(self.member, MEMBER_OP_TRANSFORM, x, rows, cols)

    def inverse_transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return _apply_f32(self.member, MEMBER_OP_INVERSE_TRANSFORM, x, rows, cols)

    def fit_transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        self.fit(x, rows, cols)
        return self.transform(x, rows, cols)

    def mean_(self) raises -> List[Float32]:
        """Row 0 of the stats block (3 x features: mean_, var_, scale_; core/scaler_member.mojo)."""
        var stats = self.member.export_f32(MEMBER_BLOCK_FAMILY)
        return _row(stats, 0, len(stats) // 3)

    def var_(self) raises -> List[Float32]:
        var stats = self.member.export_f32(MEMBER_BLOCK_FAMILY)
        return _row(stats, 1, len(stats) // 3)

    def scale_(self) raises -> List[Float32]:
        var stats = self.member.export_f32(MEMBER_BLOCK_FAMILY)
        return _row(stats, 2, len(stats) // 3)


struct MinMaxScaler(Movable):
    """sklearn's MinMaxScaler(feature_range=(0, 1), clip=False)."""

    var member: Member

    def __init__(out self, lower: Float64 = 0.0, upper: Float64 = 1.0, clip: Bool = False) raises:
        var words = member_host_defaults(MEMBER_FAMILY_SCALER, 1)
        words[1] = 1.0 if clip else 0.0
        words[3] = lower
        words[4] = upper
        self.member = Member(MEMBER_FAMILY_SCALER, words)

    def fit(mut self, x: List[Float32], rows: Int, cols: Int) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), _no_matrix(), _no_matrix(), 0)

    def transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return _apply_f32(self.member, MEMBER_OP_TRANSFORM, x, rows, cols)

    def inverse_transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return _apply_f32(self.member, MEMBER_OP_INVERSE_TRANSFORM, x, rows, cols)


# ---- KMeans (family 24)


struct KMeans(Movable):
    """sklearn's KMeans(n_clusters=8, init='k-means++', n_init=1, max_iter=300, tol=1e-4, random_state=0) with
    the euclidean metric and oversampling factor 2 (the Python constructor's defaults)."""

    var member: Member

    def __init__(out self, n_clusters: Int = 8, n_init: Int = 1, max_iter: Int = 300, tol: Float64 = 1e-4,
                 random_state: Int = 0) raises:
        var words = member_host_defaults(MEMBER_FAMILY_KMEANS, 0)
        words[0] = Float64(n_clusters)
        words[2] = Float64(n_init)
        words[3] = Float64(max_iter)
        words[4] = tol
        words[5] = bitcast[DType.float64](Int64(random_state))
        self.member = Member(MEMBER_FAMILY_KMEANS, words)

    def fit(mut self, x: List[Float32], rows: Int, cols: Int) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), _no_matrix(), _no_matrix(), 0)

    def fit_predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:
        """The training labels, written by the fit itself (fit_output PREDICT)."""
        var labels = List[Int32](length=rows, fill=-1)
        self.member.fit_output(f32_matrix(x, rows, cols, "X"), _no_matrix(), _no_matrix(), 0, MEMBER_OP_PREDICT,
                               MemberMatrix(Int(labels.unsafe_ptr()) if rows > 0 else 0, rows, 1, MEMBER_I32))
        return labels^

    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:
        return _apply_i32(self.member, MEMBER_OP_PREDICT, x, rows, cols)

    def transform(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        """Distances to the centers (rows x n_clusters)."""
        return _apply_f32(self.member, MEMBER_OP_TRANSFORM, x, rows, cols)

    def cluster_centers_(self) raises -> List[Float32]:
        """n_clusters x features, row-major (the FAMILY block)."""
        return self.member.export_f32(MEMBER_BLOCK_FAMILY)


# ---- LinearRegression / Ridge (family 0)


struct LinearRegression(Movable):
    """sklearn's LinearRegression(fit_intercept=True), one target."""

    var member: Member

    def __init__(out self, fit_intercept: Bool = True) raises:
        var words = member_host_defaults(MEMBER_FAMILY_LINEAR, 0)
        words[1] = 1.0 if fit_intercept else 0.0
        self.member = Member(MEMBER_FAMILY_LINEAR, words)

    def fit(mut self, x: List[Float32], y: List[Float32], rows: Int, cols: Int,
            sample_weight: List[Float32] = List[Float32]()) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), f32_matrix(y, rows, 1, "y"), _weights(sample_weight, rows), 0)

    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return _apply_f32(self.member, MEMBER_OP_PREDICT, x, rows, cols)

    def coef_(self) raises -> List[Float32]:
        """1 x features (the COEF block)."""
        return self.member.export_f32(MEMBER_BLOCK_COEF)

    def intercept_(self) raises -> Float64:
        """SCALARS[0] (glm/linear_member.mojo: [intercept, y mean])."""
        return self.member.export_f64(MEMBER_BLOCK_SCALARS)[0]


struct Ridge(Movable):
    """sklearn's Ridge(alpha=1.0, fit_intercept=True), one target."""

    var member: Member

    def __init__(out self, alpha: Float64 = 1.0, fit_intercept: Bool = True) raises:
        var words = member_host_defaults(MEMBER_FAMILY_LINEAR, 1)
        words[1] = 1.0 if fit_intercept else 0.0
        words[2] = alpha
        self.member = Member(MEMBER_FAMILY_LINEAR, words)

    def fit(mut self, x: List[Float32], y: List[Float32], rows: Int, cols: Int,
            sample_weight: List[Float32] = List[Float32]()) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), f32_matrix(y, rows, 1, "y"), _weights(sample_weight, rows), 0)

    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return _apply_f32(self.member, MEMBER_OP_PREDICT, x, rows, cols)

    def coef_(self) raises -> List[Float32]:
        return self.member.export_f32(MEMBER_BLOCK_COEF)

    def intercept_(self) raises -> Float64:
        return self.member.export_f64(MEMBER_BLOCK_SCALARS)[0]


# ---- RandomForestClassifier / RandomForestRegressor (family 14)

#: RF parameter slots (core/member_host_surface.mojo `member_host_defaults`: FM_HEAD + 3 * slot holds the int
#: bits, the next word the float, the third the flag).
comptime _SLOT_N_ESTIMATORS = 3
comptime _SLOT_MAX_DEPTH = 4
comptime _SLOT_MIN_SAMPLES_LEAF = 8
comptime _SLOT_MIN_SAMPLES_SPLIT = 9
comptime _SLOT_BOOTSTRAP = 11
comptime _SLOT_RANDOM_STATE = 13


def _slot(mut words: List[Float64], slot: Int, value: Int):
    var at = FM_HEAD + 3 * slot
    words[at] = bitcast[DType.float64](Int64(value))
    words[at + 1] = Float64(value)
    words[at + 2] = 0.0


def _forest_words(kind: Int, n_estimators: Int, max_depth: Int, min_samples_split: Int, min_samples_leaf: Int,
                  bootstrap: Bool, random_state: Int) raises -> List[Float64]:
    """The constructor defaults of `kind` (0 classifier, 1 regressor), the given arguments written in;
    max_depth -1 is sklearn's None."""
    var words = member_host_defaults(MEMBER_FAMILY_FOREST, kind)
    _slot(words, _SLOT_N_ESTIMATORS, n_estimators)
    _slot(words, _SLOT_MAX_DEPTH, MEMBER_HOST_DEPTH_UNLIMITED if max_depth == -1 else max_depth)
    _slot(words, _SLOT_MIN_SAMPLES_SPLIT, min_samples_split)
    _slot(words, _SLOT_MIN_SAMPLES_LEAF, min_samples_leaf)
    _slot(words, _SLOT_BOOTSTRAP, 1 if bootstrap else 0)
    _slot(words, _SLOT_RANDOM_STATE, random_state)
    return words^


struct RandomForestClassifier(Movable):
    """sklearn's RandomForestClassifier with the Python package's defaults (100 trees, gini, max_features
    'sqrt', max_depth None, bootstrap, random_state None = seed 0). y: class codes 0 .. classes-1."""

    var member: Member

    def __init__(out self, n_estimators: Int = 100, max_depth: Int = -1, min_samples_split: Int = 2,
                 min_samples_leaf: Int = 1, bootstrap: Bool = True, random_state: Int = 0) raises:
        var words = _forest_words(0, n_estimators, max_depth, min_samples_split, min_samples_leaf, bootstrap,
                                  random_state)
        self.member = Member(MEMBER_FAMILY_FOREST, words)

    def fit(mut self, x: List[Float32], y: List[Int32], rows: Int, cols: Int, classes: Int,
            sample_weight: List[Float32] = List[Float32]()) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), i32_matrix(y, rows, "y"), _weights(sample_weight, rows),
                        classes)

    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Int32]:
        return _apply_i32(self.member, MEMBER_OP_PREDICT, x, rows, cols)

    def predict_proba(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        """rows x classes."""
        return _apply_f32(self.member, MEMBER_OP_PREDICT_PROBA, x, rows, cols)


struct RandomForestRegressor(Movable):
    """sklearn's RandomForestRegressor with the Python package's defaults (100 trees, squared_error,
    max_features 1.0, max_depth None, bootstrap, random_state None = seed 0)."""

    var member: Member

    def __init__(out self, n_estimators: Int = 100, max_depth: Int = -1, min_samples_split: Int = 2,
                 min_samples_leaf: Int = 1, bootstrap: Bool = True, random_state: Int = 0) raises:
        var words = _forest_words(1, n_estimators, max_depth, min_samples_split, min_samples_leaf, bootstrap,
                                  random_state)
        self.member = Member(MEMBER_FAMILY_FOREST, words)

    def fit(mut self, x: List[Float32], y: List[Float32], rows: Int, cols: Int,
            sample_weight: List[Float32] = List[Float32]()) raises:
        self.member.fit(f32_matrix(x, rows, cols, "X"), f32_matrix(y, rows, 1, "y"), _weights(sample_weight, rows), 0)

    def predict(mut self, x: List[Float32], rows: Int, cols: Int) raises -> List[Float32]:
        return _apply_f32(self.member, MEMBER_OP_PREDICT, x, rows, cols)
