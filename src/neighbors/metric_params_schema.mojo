# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE `metric_params` HOOK OF THE NEIGHBOURS ESTIMATORS AND DBSCAN (lane w709; spec C16): the one reader of the dict for
NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor, RadiusNeighborsClassifier, RadiusNeighborsRegressor
(core/schema/neighbors.json), KDTree and BallTree (core/schema/cluster_ext.json) and DBSCAN
(core/schema/density.json), called by core/member_schema_hooks.mojo
`schema_hooks_dispatch` at the parameter's value stage with the hook signature `(e, at, finals, mut words, validate)`
(`validate` False: pack only, never raise).

  the metric                what scikit-learn 1.9.1's DistanceMetric takes (sklearn/metrics/_dist_metrics.pyx.tp)
  'minkowski' ('lp')        'p', the exponent (it wins over the estimator's own p, sklearn/neighbors/_base.py:533), and
                            'w', one non-negative weight per feature
  'seuclidean'              'V', one variance per feature
  'mahalanobis'             'V', the covariance matrix, or 'VI', its inverse (given both, VI is used)
  any other                 no keyword: any key is refused

THE FORMS. A dict of the caller's language arrives as a TREE (core/member_param_tree.mojo) whose values are numbers,
lists of numbers and lists of rows; a language whose dicts hold single numbers names each element: 'w.0', 'w.1', ... and
'VI.0.0', 'VI.0.1', ..., in order (the dotted form core/member_schema.mojo `_tree_dict` makes of a dict of tuples). None
as a value is the key left out.

THE WORDS. 'p' goes into the word the estimator's own p packs (3), so `metric_params` stands after `p`, `metric` and
`algorithm` in both schemas. DBSCAN's minkowski power, the dict's or the estimator's own p, is read here only: it is
the metric word (3) and settles the algorithm word (4). The rest is the tail neighbors/metric_space.mojo describes. None
or an empty dict packs no tail: the words, and what the member does with them, are the words of before.

Once per construction and once per stage check, over the metric's own values. Serial: one pass over a parameter.
"""
from std.math import isfinite
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SCHEMA_VALUE_DICT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT,
    SCHEMA_VALUE_NONE,
)
from core.member_schema_text import (
    schema_param_index, schema_word_put, schema_hook_refuse, schema_repr_text, schema_float_repr, schema_number_of,
    schema_parse_int,
)
from neighbors.minkowski_cells import dbscan_minkowski_metric
from neighbors.metric_space import (
    MetricSpace, MSPACE_FORM_NONE, MSPACE_FORM_W, MSPACE_FORM_V, MSPACE_FORM_COV, MSPACE_FORM_VI, MSPACE_TAIL,
    MSPACE_TAIL_VALUES, MSPACE_TEXT_NO_V, MSPACE_TEXT_NO_VI,
)
from neighbors.impl.distance.detail.distance_cells import (
    PD_CITYBLOCK, PD_COSINE, PD_EUCLIDEAN, PD_MAHALANOBIS, PD_MINKOWSKI, PD_SEUCLIDEAN, pd_metric_takes_weights,
)
from core.pairwise_ask import PAIRWISE_TAIL_HEAD

#: core/member_param_tree.mojo SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT (restated, as core/member_schema.mojo
#: restates them: that module imports the host door, which imports the schema and so this one)
comptime _TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
comptime _TREE_DICT = 22
#: the words both schemas give: the neighbours' p; DBSCAN's metric (0 L2, 1 L1, else a power's word) and algorithm
#: (0 brute, 1 ball cover)
comptime _P_WORD = 3
comptime _DBSCAN_METRIC_WORD = 3
comptime _DBSCAN_ALGORITHM_WORD = 4
#: HDBSCAN's tail stands after its own fifteen NEW words (lane w997): THE WORDS' [8 ..] at [15 ..]
comptime _HDBSCAN_TAIL_SHIFT = 7
#: HDBSCAN's metric word, and its words of the euclidean and the manhattan distance (hdbscan/hdbscan_metric.mojo)
comptime _HDBSCAN_METRIC_WORD = 6
comptime _HDBSCAN_EUCLIDEAN = 1.0
comptime _HDBSCAN_MANHATTAN = 102.0
#: float32's smallest normal and largest value
comptime _F32_MIN = 1.1754943508222875e-38
comptime _F32_MAX = 3.4028234663852886e38


struct _Entry(Copyable, Movable):
    """One key of the dict: its values row by row, `rank` 0 a number, 1 a list, 2 a list of equal rows (`cols`)."""
    var name: String
    var rank: Int
    var cols: Int
    var values: List[Float64]

    def __init__(out self, var name: String, rank: Int):
        self.name = name^
        self.rank = rank
        self.cols = 0
        self.values = List[Float64]()


def _dotted(given: SchemaValue, mut entries: List[_Entry]) -> String:
    """The entries of a flat DICT value (module note THE FORMS); "" or the refusal."""
    if len(given.keys) != len(given.numbers):
        return String("TypeError: metric_params keywords must be strings")
    for k in range(len(given.keys)):  # small-loop(the keys of one metric_params dict)
        if k < len(given.texts) and given.texts[k].byte_length() > 0:
            return "TypeError: metric_params[" + schema_repr_text(given.keys[k]) + "] takes numbers, not a str"
        var parts = given.keys[k].split(".")
        var stem = String(parts[0])
        var rank = len(parts) - 1
        var x = given.numbers[k]
        if rank == 0 and x != x:
            continue  # None: the key left out
        if rank > 2:
            return "ValueError: metric_params[" + schema_repr_text(given.keys[k]) + "] names no element of a matrix"
        var at = len(entries) - 1
        if at < 0 or entries[at].name != stem:
            entries.append(_Entry(stem^, rank))
            at += 1
        ref entry = entries[at]
        var held = len(entry.values)
        var in_order = entry.rank == rank
        if rank == 1:
            var i = schema_parse_int(String(parts[1]))
            in_order = in_order and i.ok and Int(i.integer) == held
        elif rank == 2:
            var i = schema_parse_int(String(parts[1]))
            var j = schema_parse_int(String(parts[2]))
            in_order = in_order and i.ok and j.ok
            if in_order and Int(i.integer) == 0 and Int(j.integer) == held:
                entry.cols = held + 1  # the first row gives the width
            else:
                in_order = in_order and entry.cols > 0 and (
                    Int(i.integer) * entry.cols + Int(j.integer) == held and Int(j.integer) < entry.cols)
        elif held > 0:
            in_order = False
        if not in_order:
            return ("ValueError: metric_params[" + schema_repr_text(given.keys[k]) + "] is out of order: a list is "
                + "'w.0', 'w.1', ..., a matrix 'VI.0.0', 'VI.0.1', ... row by row")
        entry.values.append(x)
    for e in range(len(entries)):  # small-loop(the keys: a handful)
        if entries[e].rank == 2 and len(entries[e].values) % entries[e].cols != 0:
            return "ValueError: metric_params[" + schema_repr_text(entries[e].name) + "] has rows of unequal length"
    return String("")


def _node(given: SchemaValue, j: Int) -> Int:
    """The kind of TREE node `j`, -1 past the end."""
    return Int(given.exact[2 * j]) & 255 if j >= 0 and 2 * j + 1 < len(given.exact) else -1


def _number(given: SchemaValue, j: Int, mut values: List[Float64]) -> Bool:
    """Number node `j` appended; False for a node that is no number (a bool included)."""
    var kind = _node(given, j)
    if kind == SCHEMA_VALUE_INT:
        values.append(Float64(Int(given.exact[2 * j + 1])))
        return True
    if kind == SCHEMA_VALUE_FLOAT and j < len(given.numbers):
        values.append(given.numbers[j])
        return True
    return False


def _tree(given: SchemaValue, mut entries: List[_Entry]) -> String:
    """The entries of a dict given as a TREE; "" or the refusal."""
    if _node(given, 0) != _TREE_DICT:
        return String("TypeError: metric_params must be a dict or None")
    var j = 1
    for _ in range(Int(given.exact[0]) >> 8):  # small-loop(the keys of one metric_params dict)
        if _node(given, j) != SCHEMA_VALUE_TEXT or j >= len(given.texts):
            return String("TypeError: metric_params keywords must be strings")
        var entry = _Entry(given.texts[j].copy(), 0)
        var wrong = ("TypeError: metric_params[" + schema_repr_text(entry.name)
            + "] takes a number, a list of numbers or a list of rows of numbers")
        j += 1
        var kind = _node(given, j)
        if kind == SCHEMA_VALUE_NONE:
            j += 1
            continue  # None: the key left out
        if kind != _TREE_LIST and kind != _TREE_TUPLE:
            if not _number(given, j, entry.values):
                return wrong
            j += 1
            entries.append(entry^)
            continue
        var items = Int(given.exact[2 * j]) >> 8
        j += 1
        var nested = _node(given, j) == _TREE_LIST or _node(given, j) == _TREE_TUPLE
        entry.rank = 2 if nested and items > 0 else 1
        for r in range(items):  # small-loop(the elements or rows of one value)
            if not nested:
                if not _number(given, j, entry.values):
                    return wrong
                j += 1
                continue
            var row = _node(given, j)
            if row != _TREE_LIST and row != _TREE_TUPLE:
                return wrong
            var cols = Int(given.exact[2 * j]) >> 8
            if r == 0:
                entry.cols = cols
            elif cols != entry.cols:
                return "ValueError: metric_params[" + schema_repr_text(entry.name) + "] has rows of unequal length"
            j += 1
            for _ in range(cols):  # small-loop(one row)
                if not _number(given, j, entry.values):
                    return wrong
                j += 1
        entries.append(entry^)
    return String("")


def _vector_refused(entry: _Entry) -> String:
    """The refusal of a 'w' or a variance 'V' that is no vector of finite numbers in range; "" when it is one (a single
    number is the vector of one feature: a language whose one-element vector is a scalar)."""
    if entry.rank > 1 or len(entry.values) == 0:
        return "ValueError: metric_params['" + entry.name + "'] must be one number per feature"
    for k in range(len(entry.values)):  # small-loop(one number a feature)
        var x = entry.values[k]
        if not isfinite(x):
            return "ValueError: Input " + entry.name + " contains NaN or infinity."
        if entry.name == "w" and x < 0.0:
            return String("ValueError: w cannot contain negative weights")
        if entry.name == "V" and not (x > 0.0):
            return "ValueError: metric 'seuclidean' needs variances above 0, got V=" + schema_float_repr(x)
    return String("")


def _matrix_refused(entry: _Entry) -> String:
    """The refusal of mahalanobis' matrix; "" when it is square, finite and (V, which is inverted) symmetric."""
    var d = entry.cols
    if entry.rank != 2 or d < 1 or len(entry.values) != d * d:
        return String("ValueError: V/VI must be square")
    for k in range(d * d):  # small-loop(the metric's own matrix)
        if not isfinite(entry.values[k]):
            return "ValueError: Input " + entry.name + " contains NaN or infinity."
    if entry.name == "V":
        for i in range(d):  # small-loop(the metric's own matrix)
            for j in range(i):  # small-loop(one row of it)
                var a = entry.values[i * d + j]
                var b = entry.values[j * d + i]
                if abs(a - b) > 1e-8 * (abs(a) + abs(b)):
                    return String("ValueError: metric 'mahalanobis' needs a symmetric covariance matrix V")
    return String("")


def _put(mut words: List[Float64], form: Int, size: Int, p: Float64, values: List[Float64]):
    """The tail (neighbors/metric_space.mojo THE WORDS); `p` the dict's, 0 when it gave none."""
    schema_word_put(words, MSPACE_TAIL, Float64(form))
    schema_word_put(words, MSPACE_TAIL + 1, Float64(size))
    schema_word_put(words, MSPACE_TAIL + 2, p)
    for k in range(len(values)):  # small-loop(the metric's own values)
        schema_word_put(words, MSPACE_TAIL_VALUES + k, values[k])


def _dbscan_p(e: SchemaEstimator, finals: List[SchemaValue], p: Float64, mut words: List[Float64]) -> String:
    """DBSCAN's Minkowski power (the dict's, else the estimator's p; `_p_refused` passed it) in its metric and algorithm
    words: the manhattan and euclidean arms at 1 and 2, else the power's own word (neighbors/minkowski_cells.mojo); "" or
    the refusal of a power the named algorithm cannot search by."""
    var at = schema_param_index(e, "algorithm")
    var cover = True
    var tree = False
    if at >= 0 and at < len(finals) and finals[at].kind == SCHEMA_VALUE_TEXT:
        cover = finals[at].text != "brute"
        # lane w749b: 'kd_tree' and 'ball_tree' keep their own algorithm word (2 / 3: the tree searches every power)
        tree = finals[at].text == "kd_tree" or finals[at].text == "ball_tree"
        if finals[at].text == "rbc" and p != 2.0:
            return ("ValueError: mojolearn DBSCAN: metric='minkowski' with p=" + schema_float_repr(p)
                + " and algorithm='rbc' is refused: the ball cover serves the euclidean distance only. Pass "
                + "algorithm='brute', which serves this metric.")
    schema_word_put(words, _DBSCAN_METRIC_WORD, 1.0 if p == 1.0 else (
        0.0 if p == 2.0 else Float64(dbscan_minkowski_metric(p))))
    if not tree:
        schema_word_put(words, _DBSCAN_ALGORITHM_WORD, 1.0 if cover and p == 2.0 else 0.0)
    return String("")


def _hdbscan_p(p: Float64) -> Float64:
    """HDBSCAN's metric word of minkowski's power `p` (`_p_refused` passed it): the euclidean and the manhattan words at 2
    and 1, else the power's own word (neighbors/minkowski_cells.mojo), which float64 holds exactly."""
    if p == 2.0:
        return _HDBSCAN_EUCLIDEAN
    if p == 1.0:
        return _HDBSCAN_MANHATTAN
    return Float64(dbscan_minkowski_metric(p))


def _asks_tree(e: SchemaEstimator, finals: List[SchemaValue]) -> Bool:
    """Whether the estimator's `algorithm` names a tree, which searches powers of at least 1 only."""
    var at = schema_param_index(e, "algorithm")
    return (at >= 0 and at < len(finals) and finals[at].kind == SCHEMA_VALUE_TEXT
            and (finals[at].text == "kd_tree" or finals[at].text == "ball_tree"))


def _p_refused(owner: String, cover: Bool, p: Float64, given: String) -> String:
    """The range of a power, `given` as the caller spelled it ("metric_params['p']", or "p" for DBSCAN's own), in the
    words of the neighbours' own p; "" when it is in range. `owner` the class or function named, `cover` its search
    admits p >= 1 only (the ball cover)."""
    var shown = schema_float_repr(p)
    var least = "p >= 1" if cover else "p > 0"
    if not (p > 0.0) or p > _F32_MAX or (cover and p < 1.0):
        var reason = "ValueError: mojolearn " + owner + ": metric='minkowski' needs a finite " + String(least) + ", got "
        reason += given + "=" + shown
        # DBSCAN has no chebyshev kernel to point at
        return reason + ("." if owner == "DBSCAN" else ". p = infinity is metric='chebyshev'.")
    if p < _F32_MIN:
        return ("mojolearn " + owner + ": metric='minkowski' p=" + shown + " is subnormal in float32; the flush policy "
            + "differs by vendor so this cannot be one arithmetic; pass a larger p")
    return String("")


def _missing(metric: String) -> String:
    """The refusal of a metric whose matrix or variances were not given; "" for a metric that needs none."""
    if metric == "seuclidean":
        return String(MSPACE_TEXT_NO_V)
    if metric == "mahalanobis":
        return String(MSPACE_TEXT_NO_VI)
    return String("")


struct _Params(Movable):
    """One metric_params dict read for one metric: the refusal ("": none), minkowski's p, the space's form and the
    entry that holds its values (-1: none)."""
    var refusal: String
    var p: Float64
    var p_given: Bool
    var form: Int
    var kept: Int
    var entries: List[_Entry]

    def __init__(out self):
        self.refusal = String("")
        self.p = 0.0
        self.p_given = False
        self.form = MSPACE_FORM_NONE
        self.kept = -1
        self.entries = List[_Entry]()

    def put_tail(self, mut words: List[Float64]):
        """The tail words; none for a dict that gave nothing."""
        if self.kept >= 0:
            ref entry = self.entries[self.kept]
            _put(words, self.form, entry.cols if entry.rank == 2 else len(entry.values), self.p, entry.values)
        elif self.p_given:
            _put(words, self.form, 0, self.p, List[Float64]())


@always_inline
def _is_minkowski(metric: String) -> Bool:
    return metric == "minkowski" or metric == "lp" or metric == "p"  # 'p': KDTree's and BallTree's spelling


def _params_read(owner: String, cover: Bool, metric: String, given: SchemaValue) -> _Params:
    """The dict `given` for `metric`. None is the empty dict: it refuses a metric that cannot do without its matrix."""
    var minkowski = _is_minkowski(metric)
    var got = _Params()
    if given.kind == _TREE:
        got.refusal = _tree(given, got.entries)
    elif given.kind == SCHEMA_VALUE_DICT:
        got.refusal = _dotted(given, got.entries)
    for k in range(len(got.entries) if got.refusal.byte_length() == 0 else 0):  # small-loop(the keys: a handful)
        var name = got.entries[k].name.copy()
        if minkowski and name == "p":
            if got.entries[k].rank != 0:
                got.refusal = String("TypeError: metric_params['p'] takes one number")
                break
            got.p = got.entries[k].values[0]
            got.p_given = True
            got.refusal = _p_refused(owner, cover, got.p, String("metric_params['p']"))
        elif minkowski and name == "w":
            got.refusal = _vector_refused(got.entries[k])
            got.form = MSPACE_FORM_W
            got.kept = k
        elif metric == "seuclidean" and name == "V":
            got.refusal = _vector_refused(got.entries[k])
            got.form = MSPACE_FORM_V
            got.kept = k
        elif metric == "mahalanobis" and (name == "V" or name == "VI"):
            if name == "V" and got.form == MSPACE_FORM_VI:
                continue  # VI is given: V is not referenced
            got.refusal = _matrix_refused(got.entries[k])
            got.form = MSPACE_FORM_VI if name == "VI" else MSPACE_FORM_COV
            got.kept = k
        else:
            got.refusal = ("TypeError: metric " + schema_repr_text(metric) + " got an unexpected keyword argument "
                + schema_repr_text(name) + " in metric_params")
        if got.refusal.byte_length() > 0:
            break
    if got.refusal.byte_length() == 0 and got.kept < 0:
        got.refusal = _missing(metric)
    return got^


def metric_params_words(owner: String, cover: Bool, metric: String, given: SchemaValue, mut words: List[Float64],
                        own_p: Bool = True) raises:
    """metric_params of a FUNCTION over a member of the same eight NEW words (lane w849: neighbors.kneighbors_graph and
    radius_neighbors_graph, x_neighbors/graph_fn_entry.mojo): the classes' reading, their p word and their tail. Raises
    the classes' refusals. `own_p` False: the member's words hold no p of its own, the tail's is the only one
    (KernelDensity, dbscan/density_schema.mojo). Once per call."""
    var got = _params_read(owner, cover, metric, given)
    if got.refusal.byte_length() > 0:
        raise Error(got.refusal)
    if got.p_given and own_p:
        schema_word_put(words, _P_WORD, got.p)
    got.put_tail(words)


def pairwise_params_words(code: Int, metric: String, given: SchemaValue, own_p: Float64, derived: Bool,
                          mut words: List[Float64], tail: Int, covariance: Bool = False) raises -> Float64:
    """metric_params of an estimator that hands them to scikit-learn's `pairwise_distances` (lane w1050: TSNE, MDS,
    ClassicalMDS, Isomap, OPTICS): the keywords `pairwise_distances(X, metric=..., **metric_params)` takes for the PD_* code
    `code` spelled `metric`: 'p' (minkowski; `own_p` where the dict gives none), 'w' (one weight a feature: the metrics SciPy
    weighs; euclidean, manhattan and cosine are scikit-learn's own functions and take none), 'V' (seuclidean) and 'VI'
    (mahalanobis). Values become the tail from word `tail` (core/pairwise_ask.mojo THE NEW WORDS); without any no word is
    written. `derived`: a missing V or VI is X's own (pairwise_distances' default); otherwise it is refused, where the
    reference searches neighbours by the metric and cannot do without. `covariance`: a ball tree reads the keywords
    (Isomap), so mahalanobis takes its covariance 'V' too, unread where 'VI' is given. Returns minkowski's power. Raises
    the refusal. Once per construction and stage check."""
    var got = _Params()
    if given.kind == _TREE:
        got.refusal = _tree(given, got.entries)
    elif given.kind == SCHEMA_VALUE_DICT:
        got.refusal = _dotted(given, got.entries)
    var weighed = pd_metric_takes_weights(code) and code != PD_EUCLIDEAN and code != PD_CITYBLOCK and code != PD_COSINE
    var p = own_p
    for k in range(len(got.entries) if got.refusal.byte_length() == 0 else 0):  # small-loop(the keys: a handful)
        var name = got.entries[k].name.copy()
        if code == PD_MINKOWSKI and name == "p":
            if got.entries[k].rank != 0:
                got.refusal = String("TypeError: metric_params['p'] takes one number")
            else:
                p = got.entries[k].values[0]
        elif weighed and name == "w":
            got.refusal = _vector_refused(got.entries[k])
            got.form = MSPACE_FORM_W
            got.kept = k
        elif code == PD_SEUCLIDEAN and name == "V":
            got.refusal = _vector_refused(got.entries[k])
            got.form = MSPACE_FORM_V
            got.kept = k
        elif code == PD_MAHALANOBIS and (name == "VI" or (covariance and name == "V")):
            if name == "V" and got.form == MSPACE_FORM_VI:
                continue  # VI is given: V is not referenced
            got.refusal = _matrix_refused(got.entries[k])
            got.form = MSPACE_FORM_VI if name == "VI" else MSPACE_FORM_COV
            got.kept = k
        else:
            got.refusal = ("TypeError: metric " + schema_repr_text(metric) + " got an unexpected keyword argument "
                + schema_repr_text(name) + " in metric_params")
        if got.refusal.byte_length() > 0:
            break
    if got.refusal.byte_length() == 0 and code == PD_MINKOWSKI:
        if not (p > 0.0):
            got.refusal = String("ValueError: p must be greater than 0")
        elif p < _F32_MIN:
            got.refusal = ("ValueError: metric 'minkowski' p=" + schema_float_repr(p) + " is subnormal in float32; the "
                + "flush policy differs by vendor so this cannot be one arithmetic; pass a larger p")
    if got.refusal.byte_length() == 0 and got.kept < 0 and not derived:
        # (pairwise_distances takes no covariance 'V' for mahalanobis, which the neighbours' own words offer: audit w1050a)
        got.refusal = String("ValueError: The 'VI' parameter is required for the mahalanobis metric: pass "
            + "metric_params={'VI': the inverse covariance matrix}") if (
                code == PD_MAHALANOBIS and not covariance) else _missing(metric)
    if got.refusal.byte_length() > 0:
        raise Error(got.refusal)
    if got.kept >= 0:
        ref entry = got.entries[got.kept]
        schema_word_put(words, tail, Float64(got.form))
        schema_word_put(words, tail + 1, Float64(entry.cols if entry.rank == 2 else len(entry.values)))
        schema_word_put(words, tail + 2, 0.0)  # (minkowski's power is the estimator's own word)
        for k in range(len(entry.values)):  # small-loop(the metric's own values)
            schema_word_put(words, tail + PAIRWISE_TAIL_HEAD + k, entry.values[k])
    return p


def metric_params_hook(e: SchemaEstimator, at: Int, finals: List[SchemaValue], mut words: List[Float64],
                       validate: Bool) raises:
    """metric_params of the eight classes (module note)."""
    var metric = String("")
    var metric_at = schema_param_index(e, "metric")
    if metric_at >= 0 and metric_at < len(finals) and finals[metric_at].kind == SCHEMA_VALUE_TEXT:
        metric = finals[metric_at].text.lower()
    var dbscan = e.name == "DBSCAN"
    var cover = (e.name == "RadiusNeighborsClassifier" or e.name == "RadiusNeighborsRegressor"
                 or (e.name == "HDBSCAN" and _asks_tree(e, finals)))
    var got = _params_read(e.name, cover, metric, finals[at])
    if got.refusal.byte_length() == 0 and dbscan and _is_minkowski(metric):
        # the schema runs this hook on the default too: DBSCAN's minkowski then takes the estimator's own p
        var power = got.p
        if not got.p_given:
            var p_at = schema_param_index(e, "p")
            power = schema_number_of(finals[p_at], 2.0) if p_at >= 0 and p_at < len(finals) else 2.0
            got.refusal = _p_refused(e.name, cover, power, String("p"))
        if got.refusal.byte_length() == 0:
            got.refusal = _dbscan_p(e, finals, power, words)
    if got.refusal.byte_length() > 0:
        _ = schema_hook_refuse(validate, got.refusal)
        return
    if e.name == "HDBSCAN":
        # its own fifteen words stand first (hdbscan/hdbscan_member.mojo HDBSCAN_MEMBER_WORDS_C): the tail [8 ..] of THE
        # WORDS goes to [15 ..], and minkowski's power is the metric word. No dict: no tail, and minkowski is p = 2.
        if _is_minkowski(metric) and got.p_given:
            schema_word_put(words, _HDBSCAN_METRIC_WORD, _hdbscan_p(got.p))
        var hdb_tail = List[Float64]()
        got.put_tail(hdb_tail)
        for k in range(MSPACE_TAIL, len(hdb_tail)):  # small-loop(the metric's own values)
            schema_word_put(words, k + _HDBSCAN_TAIL_SHIFT, hdb_tail[k])
        return
    if e.name == "LocalOutlierFactor":
        # lane w849: its own seven words stand first, so p is word 8 and the tail one word further
        # (cluster/xneighbors_member.mojo THE METRIC'S SEARCH)
        if got.p_given:
            schema_word_put(words, MSPACE_TAIL, got.p)
        var tail = List[Float64]()
        got.put_tail(tail)
        for k in range(MSPACE_TAIL, len(tail)):  # small-loop(the metric's own values)
            schema_word_put(words, k + 1, tail[k])
        return
    if got.p_given and not dbscan:
        schema_word_put(words, _P_WORD, got.p)
    got.put_tail(words)


def metric_params_packed(space: MetricSpace, p: Float64, minkowski: Bool) -> List[Float64]:
    """`effective_metric_params_` of a state with metric_params, laid out for the "mapping" container whose keys are
    'p', 'w', 'V', 'VI' (core/member_container_result.mojo `_packed_mapping`): per entry its key's place, its rank, its
    rows and columns, then its values. scikit-learn's dict (sklearn/neighbors/_base.py:528-552): the keywords as given,
    and minkowski's p. `minkowski` False leaves p out (a p of 1 or 2 without weights is the manhattan or euclidean
    distance, which has none). Once per NEW."""
    var packed = List[Float64]()
    if minkowski:
        packed.append(0.0)
        packed.append(0.0)
        packed.append(1.0)
        packed.append(0.0)
        packed.append(p)
    if space.form < MSPACE_FORM_W:
        return packed^
    var d = Float64(space.size)
    var key = 1.0 if space.form == MSPACE_FORM_W else (3.0 if space.form == MSPACE_FORM_VI else 2.0)
    var matrix = space.form == MSPACE_FORM_COV or space.form == MSPACE_FORM_VI
    packed.append(key)
    packed.append(2.0 if matrix else 1.0)
    packed.append(d)
    packed.append(d if matrix else 0.0)
    for k in range(len(space.given)):  # small-loop(the metric's own values, once per construction)
        packed.append(space.given[k])
    return packed^


# ---- the model file (neighbors/archive_member_neighbors.mojo): metric_params as float64 words and back


def metric_params_saved(words: List[Float64], first: Int = MSPACE_TAIL) -> List[Float64]:
    """The words a k-NN, DBSCAN or HDBSCAN model file keeps of metric_params, the tail itself: [the form, the size, the
    dict's p or 0], then the values as given; empty when the state was made without any. `words` the state's NEW words,
    `first` the tail's place in them (HDBSCAN: 15, after its own). Once per save."""
    var saved = List[Float64]()
    if len(words) < first + (MSPACE_TAIL_VALUES - MSPACE_TAIL):
        return saved^
    for k in range(first, len(words)):  # small-loop(the metric's own values)
        saved.append(words[k])
    return saved^


def metric_params_loaded(saved: List[Float64]) raises -> SchemaValue:
    """The dict `metric_params_saved` wrote, as the TREE a caller's dict arrives as: {'p': p, 'w': [...]} or a matrix as
    the list of its rows. The words come from a file: their layout is checked here, their values by the import that makes
    the map. Once per load."""
    var malformed = String("ValueError: mojolearn: the model bytes are malformed: metric_params")
    if len(saved) < 3:
        raise Error(malformed)
    var form = saved[0]
    if not (form == 0.0 or form == 1.0 or form == 2.0 or form == 3.0 or form == 4.0) or not (
            saved[1] >= 0.0 and saved[1] <= Float64(len(saved))) or not (saved[2] >= 0.0):
        raise Error(malformed)
    var matrix = Int(form) == MSPACE_FORM_COV or Int(form) == MSPACE_FORM_VI
    var d = Int(saved[1])
    var given_p = saved[2] != 0.0
    if len(saved) != 3 + (d * d if matrix else d) or (Int(form) == MSPACE_FORM_NONE) != (d == 0) or (
            form == 0.0 and not given_p):
        raise Error(malformed)
    var tree = SchemaValue(_TREE, 0.0, String(""))
    _node_put(tree, _TREE_DICT, (1 if given_p else 0) + (1 if d > 0 else 0), 0.0, String(""))
    if given_p:
        _node_put(tree, SCHEMA_VALUE_TEXT, 0, 0.0, String("p"))
        _node_put(tree, SCHEMA_VALUE_FLOAT, 0, saved[2], String(""))
    if d > 0:
        var key = String("w") if Int(form) == MSPACE_FORM_W else (
            String("VI") if Int(form) == MSPACE_FORM_VI else String("V"))
        _node_put(tree, SCHEMA_VALUE_TEXT, 0, 0.0, key^)
        _node_put(tree, _TREE_LIST, d, 0.0, String(""))
        for i in range(d):  # small-loop(the metric's own values)
            if matrix:
                _node_put(tree, _TREE_LIST, d, 0.0, String(""))
            for j in range(d if matrix else 1):  # small-loop(one row of a matrix)
                _node_put(tree, SCHEMA_VALUE_FLOAT, 0, saved[3 + (i * d + j if matrix else i)], String(""))
    tree.integer = Int64(len(tree.numbers))
    tree.number = Float64(len(tree.numbers))
    return tree^


def _node_put(mut tree: SchemaValue, kind: Int, count: Int, number: Float64, var text: String):
    """One node of a TREE value (core/member_param_tree.mojo's layout), after the nodes before it."""
    tree.exact.append(Int64(kind | (count << 8)))
    tree.exact.append(0)
    tree.numbers.append(number)
    tree.texts.append(text^)
