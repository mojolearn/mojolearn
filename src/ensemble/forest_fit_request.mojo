# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The native request of a forest fit and the forest binding ABI (lane
calltable-forest, 2026-11-11).

`ForestFitArgs` is what the forest fit Python entries' arguments held, as
plain Mojo values: the X and y addresses, the `params` list as an int view
and a float view of equal length (with a flag byte per position for a value
that has no integer or no float reading, so a read of a missing view refuses
as the former `Int(py=)` / `Float64(py=)` did), the split criterion and the
trailing words (row weights, global tree-ID start, OOB / score / importance
outputs, the largest weight, a DART or data session and class, an AdaBoost
round's words).

THE ABI (one `abi("C")` entry per forest image; descriptor shape of
`core/native_descriptor_abi.mojo`):

  XF_CAPS             returns the image's capability bits (XF_CAP_*).
  XF_NUMERIC_MODE     returns the compiled tier (0 fast, 1 identical).
  XF_DT_DEFAULT_BINS  returns the bin count a DecisionTreeRegressor left at
                      n_bins=None fits with (128 in an image without one).
  XF_FIT              addrs XF_FIT_WORDS (below); ints/floats = the params
  XF_FIT_DART         views. Returns an export handle owned by the image
                      until XF_EXPORT_RELEASE. XF_FIT_DART is the rf images'
                      DART member fit on a DART session (x = bag rows, y =
                      sampled columns, `session`, `cls`). `loop` (XF_W_LOOP,
                      0: not asked) is the address of two Int words the
                      XF_FIT image writes after the fit: the trees its loop
                      built and the loop region's nanoseconds
                      (core/fit_loop_clock.mojo; the estimator's `fit_loop_`).
  XF_EXPORT_SIZES     addrs [handle, out (Int, 5 + XF_META_MAX)]: writes
                      [trees, nodes, outputs, n_meta, meta...] and, last,
                      1 when the fit's X held a NaN (its nodes have sides).
  XF_EXPORT_INTO      addrs [handle, offsets, colid, quesval, left, leaves]
                      and optionally a seventh, counts; ints [trees,
                      nodes, outputs]: the model into the caller's five
                      arrays (int32/float32) and, when given, each node's
                      training row count into `counts` (int32 per node:
                      the fitted tree's `InstanceCount`, copied from the
                      kept fit as the other arrays are; no pass over the
                      data).
  XF_EXPORT_RELEASE   addrs [handle].
  XF_PREDICT          addrs [offsets, colid, quesval, left, leaves, x, out];
                      ints [rows, cols, trees, outputs, regression]: the
                      sequential vote (`rf_predict_proba` / `rf_predict_reg`
                      / `et_predict`); returns rows written.
  XF_RESIDENT_PREPARE addrs [offsets, colid, quesval, left, leaves]; ints
                      [features, trees, outputs, ordered (-1 default)].
  XF_RESIDENT_PREDICT addrs [handle, x, out]; ints [rows, cols, outputs].
  XF_RESIDENT_LABELS  as XF_RESIDENT_PREDICT, int32 class codes out. An
                      optional fourth int (lane trees-multi2, v7): the
                      output groups of a multi-output classifier, its vote
                      `groups` blocks of `outputs / groups` columns a row,
                      one code per output out (rows x groups), the argmax on
                      the device; an image serving one output refuses it.
  XF_RESIDENT_RELEASE ints [handle] (the resident table's native release).
  XF_STRICT_PREPARE   as XF_RESIDENT_PREPARE without `ordered` (host images).
  XF_STRICT_PREDICT   as XF_RESIDENT_PREDICT.
  XF_STRICT_RELEASE   ints [handle].
  XF_SESSION_OPEN     addrs [x]; ints [rows, cols, row_major, share_tables]:
                      X (float32) kept in the image for the member fits of
                      one ensemble (XF_CAP_SESSION); returns the session
                      handle. A non-finite cell is refused in the image's
                      words.
  XF_SESSION_CLOSE    ints [handle].
  XF_FIT_SESSION      addrs XF_FIT_WORDS with `session`; a member fit on the
                      session's X. Classifier (shape bit 0): y = int32 class
                      codes, `weights` = float32 row weights (required).
                      Regressor: x = int32 row ids of the session's X
                      (params[0] of them, repeats allowed), y = their float32
                      targets. Returns an export handle as XF_FIT.
  XF_ADA_OPEN         addrs [w (float64 start weights), y (int32 codes when
                      k >= 2, float32 targets when k = 0), cw (float32
                      class_weight rows or 0)]; ints [session, n, k]: an
                      AdaBoost fit's state kept on the session's device
                      (XF_CAP_ADA).
  XF_FIT_ADA_ROUND    addrs XF_FIT_WORDS with `session` and the round words
                      (`stats`: float64[4] = [status, alpha, error, total];
                      `rate`, `last`; the regressor's `round_seed`, `round`,
                      `loss`): one SAMME (classifier) or AdaBoost.R2 round
                      on the device. Returns the member's export handle.
  XF_STAGE_INPUT      addrs [x]; ints [rows, cols]: stage the borrowed C-order
                      float32 rows once as the image's shared resident input
                      (core/forest_inference_model.mojo `resident_stage_input`)
                      for the member predictions that follow on this thread;
                      returns 1 when staged, 0 when not (a host image, several
                      devices, no live snapshot: each member uploads as
                      before). The caller keeps the rows alive and unchanged
                      until XF_UNSTAGE_INPUT (lane mf-meta3c, 2026-11-23: the
                      Bagging META member's predict, which the door staged
                      through the Python entry `forest_stage_input_gpu`).
  XF_UNSTAGE_INPUT    no words: end the staged input. Returns 0.
  XF_FIT_ROWS         (lane vdf-scope-trees, 2026-11-24; XF_CAP_DEV_ROWS)
                      addrs XF_FIT_WORDS: x = int64 row ids (host,
                      params[0] of them, repeats allowed), `session` = the
                      slot id in the image's DEVICE STORE of the WHOLE X
                      (row-major float32, params[1] words a row, put by the
                      store transport entry), y / weights the fit rows' own
                      (host, in the ids' order). The rows are taken on the
                      device (DeviceStore.take_rows), transposed there as
                      XF_FIT's row-major upload is, and fitted by the same
                      body: the bytes `fit_forest` reads equal XF_FIT's on
                      the host-gathered rows. Returns an export handle.
  XF_RESIDENT_ROWS    (lane vdf-scope-trees2a, 2026-11-24; XF_CAP_DEV_ROWS)
                      addrs [handle, idx, out], ints [rows, cols, outputs,
                      store id, mode]: XF_RESIDENT_PREDICT (mode 0,
                      float32 out) or XF_RESIDENT_LABELS (mode 1, int32
                      codes); mode 2 (lane vdf-scope-trees3, a classifier's
                      score): `out` holds the rows' int32 true codes, read
                      on the device against the codes, and the call
                      returns the matching row count; on rows `idx` (host int64, `rows` of them) of
                      the image's DEVICE STORE slot `store id` (the WHOLE X,
                      row-major, `cols` words a row), taken on the device and
                      read there by the snapshot (the store, the fits and
                      the snapshots share the image's one context). A
                      snapshot on several devices takes them device to
                      device (lane vdf-scope-trees3). Returns rows written.
                      An optional sixth int (lane trees-multi2, v7): the
                      output groups of modes 1 and 2, as XF_RESIDENT_LABELS'
                      fourth (mode 2 counts a row when every output agrees).

THE ET CLASSIFIER'S INT32 CODES (lane vdf-scope-trees3, 2026-11-24): shape bit
2 (`XF_SHAPE_Y_CODES`, sent only to an image answering XF_CAP_ET_CODES) says an
ExtraTrees classifier fit's y is int32 class codes 0..classes-1 instead of the
estimator's float32 codes; the image uploads them as they are and checks their
range on the device (no host cast). The same class ids, so the same bits.

The caller owns every buffer until the synchronous call returns.
"""
from std.memory import bitcast, unsafe_memcpy
from core.fit_loop_clock import FitLoop

# The XF_W_OUTPUTS word also carries a multi-output regressor's targets and the ExtraTrees images' multi-output fits.
# Shape bit XF_SHAPE_X_MISSING: the caller's scan of X found a NaN and no infinity.
comptime XF_CAPS = 0
comptime XF_NUMERIC_MODE = 1
comptime XF_DT_DEFAULT_BINS = 2
comptime XF_FIT = 3
comptime XF_FIT_DART = 4
comptime XF_EXPORT_SIZES = 5
comptime XF_EXPORT_INTO = 6
# 7 is unused: it was XF_EXPORT_VERIFY, a diagnostic no caller set; the others keep their numbers.
comptime XF_EXPORT_RELEASE = 8
comptime XF_PREDICT = 9
comptime XF_RESIDENT_PREPARE = 10
comptime XF_RESIDENT_PREDICT = 11
comptime XF_RESIDENT_LABELS = 12
comptime XF_RESIDENT_RELEASE = 13
comptime XF_STRICT_PREPARE = 14
comptime XF_STRICT_PREDICT = 15
comptime XF_STRICT_RELEASE = 16
comptime XF_SESSION_OPEN = 17
comptime XF_SESSION_CLOSE = 18
comptime XF_FIT_SESSION = 19
comptime XF_ADA_OPEN = 20
comptime XF_FIT_ADA_ROUND = 21
comptime XF_STAGE_INPUT = 22
comptime XF_UNSTAGE_INPUT = 23
comptime XF_FIT_ROWS = 24
comptime XF_RESIDENT_ROWS = 25
#: (lane w1443; XF_CAP_MEMBERS) addrs [a `ForestMembers`, ensemble/forest_members_types.mojo]: several fits grown in the
#: same rounds. Returns 0, each member's status and export handle written there, or 1: not served, nothing written
comptime XF_FIT_MEMBERS = 26
#: (lane w1448; XF_CAP_DEV_ROWS) addrs [a `ForestAnswers`, ensemble/forest_members_types.mojo]: what several snapshots say of
#: one set of rows, read once, in one queue. Returns 0, each model's status written there, or 1: not served
comptime XF_ANSWER_MEMBERS = 27
comptime XF_OP_COUNT = 28

#: capability bits (XF_CAPS)
comptime XF_CAP_DEVICE_SCAN = 1      # the fits refuse a non-finite X cell on the device
comptime XF_CAP_ORDERED_RESIDENT = 2  # the resident snapshot takes the `ordered` word
comptime XF_CAP_FUSED_LABELS = 4      # IDENTICAL resident fused labels (T38)
comptime XF_CAP_RESIDENT_LABELS = 8   # XF_RESIDENT_LABELS is served
comptime XF_CAP_STRICT = 16           # the host strict snapshot (XF_STRICT_*)
comptime XF_CAP_DART = 32             # XF_FIT_DART is served
comptime XF_CAP_SESSION = 64          # XF_SESSION_* and XF_FIT_SESSION are served
comptime XF_CAP_ADA = 128             # XF_ADA_OPEN and XF_FIT_ADA_ROUND are served
comptime XF_CAP_DEV_ROWS = 256        # XF_FIT_ROWS, XF_RESIDENT_ROWS and the store transport entry (forest_store_transport_ref)
comptime XF_CAP_ET_CODES = 512        # the ET classifier fits take int32 codes (XF_SHAPE_Y_CODES)
comptime XF_CAP_MEMBERS = 1024        # XF_FIT_MEMBERS is served

#: XF_FIT request words: addrs[k]
comptime XF_W_X = 0
comptime XF_W_Y = 1
comptime XF_W_FLAGS = 2
comptime XF_W_SHAPE = 3      # bit 0 classifier, bit 1 row-major X, bit 2 int32 ET codes
comptime XF_W_CRITERION = 4  # -1: the ET fits, whose criterion is params[21]
comptime XF_W_WEIGHTS = 5
comptime XF_W_TREE_START = 6
comptime XF_W_OOB = 7
comptime XF_W_SCORE = 8
comptime XF_W_IMPORTANCE = 9
comptime XF_W_WEIGHT_MAX = 10  # the Float64 bits of the largest weight
comptime XF_W_SESSION = 11
comptime XF_W_CLS = 12
#: the AdaBoost round words (XF_FIT_ADA_ROUND; 0 in every other fit)
comptime XF_W_STATS = 13       # float64[4]: [status, alpha, error, total]
comptime XF_W_RATE = 14        # the Float64 bits of the learning rate
comptime XF_W_LAST = 15        # 1: the fit's last round
comptime XF_W_ROUND_SEED = 16  # AdaBoost.R2: the ensemble's seed,
comptime XF_W_ROUND = 17       # the round (the draw's stream)
comptime XF_W_LOSS = 18        # and the loss code
#: the fit loop words (XF_FIT; 0 in every other fit and when not asked):
#: Int[2] = [iterations, loop nanoseconds], written by the image
comptime XF_W_LOOP = 19
#: THE OUTPUTS WORD (lane trees-multioutput, XF_FIT; 0 in every other fit): 0 or 1 a one-output fit (y one int32 code
#: or float32 target a row, as before); n >= 2 a MULTI-OUTPUT CLASSIFIER fit: y holds n int32 codes a row (row-major,
#: output o's code in 0 .. params[2] - 1), params[2] (FOREST_SLOT_CLASSES) is the LARGEST class count over the outputs
#: (the leaf's stride), and the image fits one tree per draw over every output (ensemble/decisiontree/
#: batched_levelalgo/multi_output_objective.mojo; the host column ensemble/host/rf_oracle.mojo). Read once per fit.
comptime XF_W_OUTPUTS = 20
#: THE MONOTONIC CONSTRAINTS WORD (lane w652, XF_FIT / XF_FIT_ROWS; 0 in every other fit and every fit without
#: scikit-learn's `monotonic_cst`): the address of the fit's `n_cols` constraint words (Int32 -1 / 0 / 1, a
#: classifier's signs already flipped: ensemble/forest_member_run.mojo `_monotonic_words`), which the RF images read
#: once per fit (ensemble/mojolearn_rf_run.mojo, ensemble/mojolearn_rf_host_run.mojo), and the ExtraTrees images
#: (lane w707: extratrees/config_request.mojo `et_config_from`).
#: (Lane w707a) a constrained binary classifier's exported leaf holds [the clipped class-0 probability, the UNCLIPPED
#: one]; the forest member writes 1 - p0 over the second word right after the export (`_mono_finish`).
comptime XF_W_MONOTONIC = 21
#: THE TREES' OWN ROWS (lane w1397, XF_FIT of an RF image's regressor without a bootstrap; 0 in every other fit): the
#: address of int32 row numbers of X (host words, or a hand-off slot's word), XF_W_ROWS_STRIDE of them a tree, tree after
#: tree, of which each tree is grown on its first XF_W_ROWS_EACH, each row once. The caller drew them (a causal
#: forest's subsamples, causalx/forest.mojo); every tree of the fit then grows in the fit's own launches. The row
#: weights enter the bins as they do without a bootstrap, and a row of weight 0 stays a row. Read once per fit
comptime XF_W_ROWS = 22
comptime XF_W_ROWS_EACH = 23
comptime XF_W_ROWS_STRIDE = 24
comptime XF_FIT_WORDS = 25

#: the params slot holding the fit's tree count in both layouts (the RF
#: list of `_RandomForestBase._fit_params` and the ET list of
#: `extratrees._fit_params`): a tree-ID shard's request overwrites it
comptime XF_P_TREES = 3

comptime XF_SHAPE_CLASSIFIER = 1
comptime XF_SHAPE_ROWMAJOR = 2
comptime XF_SHAPE_Y_CODES = 4
#: lane w4-core-owed: with XF_W_IMPORTANCE, each tree's own normalized importances follow the forest's in that buffer
#: (features x (1 + n_trees) float32: the forest's vector, then tree after tree; the importance bodies' `per_tree`).
#: Asked by a Bagging's batched forest only (its member trees' feature_importances_)
comptime XF_SHAPE_TREE_IMPORTANCE = 8
#: (lane w1101b) THE CALLER TESTED X: its one scan of the host words the fit reads found a NaN and no infinity
#: (ensemble/forest_member_run.mojo `_fit_x_test`). An image that makes no scan of its own (the ExtraTrees images:
#: the random-threshold builder's missing-value form, extratrees/impl/decisiontree/batched_levelalgo/missing_draw.mojo)
#: fits by its missing-value form on this word and scans nothing; an image that scans X itself (the RF images)
#: does not read it. Never set for an X the caller did not test.
comptime XF_SHAPE_X_MISSING = 16
#: class_weight='balanced_subsample' of a classifier fit with a bootstrap (XF_FIT / XF_FIT_ROWS): every tree
#: weighs its own draws (ensemble/tree_class_weight.mojo). Read once per fit; a fit without a bootstrap ignores it
comptime XF_SHAPE_TREE_BALANCED = 32

#: the most export metadata words an image reports (ET: six)
comptime XF_META_MAX = 8

#: flag bits of `ForestFitArgs.bad`
comptime FOREST_ARG_NO_INT = 1
comptime FOREST_ARG_NO_FLOAT = 2


struct TreesRows(Copyable, ImplicitlyCopyable, Movable):
    """THE TREES' OWN ROWS of a fit (XF_W_ROWS): where they lie, how many a tree is grown on and how far apart two trees'
    stand. `at` 0: none were given."""

    var at: Int
    var each: Int
    var stride: Int

    def __init__(out self):
        self.at = 0
        self.each = 0
        self.stride = 0

    def given(self) -> Bool:
        return self.at != 0

    def refuse(self, regressor: Bool, bootstrap: Bool, oob: Bool) raises:
        """Once per fit that was given them: what they are not served with."""
        if not regressor or bootstrap or oob or self.each < 1 or self.stride < self.each:
            raise Error("mojolearn: internal error (please report it): the trees' own rows are a regressor's without a "
                + "bootstrap or an out-of-bag score, one row or more a tree")


struct ForestFitArgs(Movable, Sized):
    """One forest fit's request as plain values (see the module docstring).
    `len(args)` and `args.i(k)` / `args.f(k)` read the params list."""

    var x: Int
    var y: Int
    var ints: List[Int]
    var floats: List[Float64]
    var bad: List[UInt8]
    var criterion: Int
    var weights: Int
    var tree_start: Int
    var oob: Int
    var score: Int
    var importance: Int
    var weight_max: Float64
    var session: Int
    var cls: Int
    var stats: Int
    var rate: Float64
    var last: Int
    var round_seed: Int
    var round: Int
    var loss: Int
    #: XF_W_LOOP: the address of the caller's two fit loop words, 0 when the
    #: caller does not ask (`fit_loop_put`).
    var loop: Int
    #: XF_SHAPE_Y_CODES (module note): an ET classifier fit's y is int32
    #: class codes. Crosses in the shape word (`forest_fit_words` callers OR it
    #: in, `forest_fit_args_at` reads it back).
    var y_codes: Bool
    #: XF_W_OUTPUTS: the classifier's label outputs, 0 (or 1) for one; n >= 2 a
    #: multi-output fit (lane trees-multioutput; the word's note above).
    var outputs: Int
    #: XF_SHAPE_TREE_IMPORTANCE: the importance buffer also takes each tree's vector after the forest's
    var tree_importance: Bool
    #: XF_W_MONOTONIC (lane w652): the address of the fit's n_cols Int32 constraint words, 0 for none
    var monotonic: Int
    #: XF_SHAPE_X_MISSING (lane w1101b): the caller's scan of X found a NaN and no infinity
    var x_missing: Bool
    #: XF_SHAPE_TREE_BALANCED: every tree weighs its own draws by their classes
    var tree_balanced: Bool
    #: XF_W_ROWS: each tree's own rows (lane w1397)
    var rows: TreesRows

    def __init__(out self, x: Int, y: Int, var ints: List[Int], var floats: List[Float64], var bad: List[UInt8],
                 criterion: Int) raises:
        if len(ints) != len(floats) or len(bad) != len(ints):
            raise Error("forest fit: parameter views differ in length")
        self.x = x
        self.y = y
        self.ints = ints^
        self.floats = floats^
        self.bad = bad^
        self.criterion = criterion
        self.weights = 0
        self.tree_start = 0
        self.oob = 0
        self.score = 0
        self.importance = 0
        self.weight_max = 0.0
        self.session = 0
        self.cls = 0
        self.stats = 0
        self.rate = 0.0
        self.last = 0
        self.round_seed = 0
        self.round = 0
        self.loss = 0
        self.loop = 0
        self.y_codes = False
        self.outputs = 0
        self.tree_importance = False
        self.monotonic = 0
        self.x_missing = False
        self.tree_balanced = False
        self.rows = TreesRows()

    def __len__(self) -> Int:
        return len(self.ints)

    def i(self, k: Int) raises -> Int:
        """Slot k as an integer (the former `Int(py=params[k])`)."""
        if k < 0 or k >= len(self.ints):
            raise Error("forest fit: params index " + String(k) + " out of range")
        if self.bad[k] & UInt8(FOREST_ARG_NO_INT):
            raise Error("forest fit: params[" + String(k) + "] must be an integer")
        return self.ints[k]

    def f(self, k: Int) raises -> Float64:
        """Slot k as a float (the former `Float64(py=params[k])`)."""
        if k < 0 or k >= len(self.floats):
            raise Error("forest fit: params index " + String(k) + " out of range")
        if self.bad[k] & UInt8(FOREST_ARG_NO_FLOAT):
            raise Error("forest fit: params[" + String(k) + "] must be a number")
        return self.floats[k]


def forest_set_trees(mut args: ForestFitArgs, trees: Int) raises:
    """A tree-ID shard's tree count in params slot XF_P_TREES (both views,
    an integer reading, so its flag clears)."""
    if len(args.ints) <= XF_P_TREES:
        raise Error("forest fit: the request has no tree-count slot")
    args.ints[XF_P_TREES] = trees
    args.floats[XF_P_TREES] = Float64(trees)
    args.bad[XF_P_TREES] = UInt8(0)


def forest_f64_word(value: Float64) -> Int:
    """A Float64 carried in an address word (XF_W_WEIGHT_MAX)."""
    return Int(bitcast[DType.int64](value))


def forest_word_f64(word: Int) -> Float64:
    return bitcast[DType.float64](Int64(word))


def forest_fit_words(args: ForestFitArgs, shape: Int) -> List[Int]:
    """The XF_FIT address words of a request (the flags at its `bad` list,
    which the caller keeps alive through the call)."""
    var words = List[Int](length=XF_FIT_WORDS, fill=0)
    words[XF_W_X] = args.x
    words[XF_W_Y] = args.y
    words[XF_W_FLAGS] = Int(args.bad.unsafe_ptr()) if len(args.bad) else 0
    words[XF_W_SHAPE] = (shape | (XF_SHAPE_Y_CODES if args.y_codes else 0)
                         | (XF_SHAPE_TREE_IMPORTANCE if args.tree_importance else 0)
                         | (XF_SHAPE_X_MISSING if args.x_missing else 0)
                         | (XF_SHAPE_TREE_BALANCED if args.tree_balanced else 0))
    words[XF_W_CRITERION] = args.criterion
    words[XF_W_WEIGHTS] = args.weights
    words[XF_W_TREE_START] = args.tree_start
    words[XF_W_OOB] = args.oob
    words[XF_W_SCORE] = args.score
    words[XF_W_IMPORTANCE] = args.importance
    words[XF_W_WEIGHT_MAX] = forest_f64_word(args.weight_max)
    words[XF_W_SESSION] = args.session
    words[XF_W_CLS] = args.cls
    words[XF_W_STATS] = args.stats
    words[XF_W_RATE] = forest_f64_word(args.rate)
    words[XF_W_LAST] = args.last
    words[XF_W_ROUND_SEED] = args.round_seed
    words[XF_W_ROUND] = args.round
    words[XF_W_LOSS] = args.loss
    words[XF_W_LOOP] = args.loop
    words[XF_W_OUTPUTS] = args.outputs
    words[XF_W_MONOTONIC] = args.monotonic
    words[XF_W_ROWS] = args.rows.at
    words[XF_W_ROWS_EACH] = args.rows.each
    words[XF_W_ROWS_STRIDE] = args.rows.stride
    return words^


def forest_fit_args_at(aa: Int, na: Int, pp: Int, np: Int, ff: Int) raises -> ForestFitArgs:
    """The request spans as `ForestFitArgs` (the image side of XF_FIT)."""
    if na != XF_FIT_WORDS:
        raise Error("forest fit: the request needs " + String(XF_FIT_WORDS) + " words")
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var ints = List[Int](capacity=np)
    var floats = List[Float64](capacity=np)
    var bad = List[UInt8](length=np, fill=0)
    var ip = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
    var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
    var flags = a[unsafe_offset=XF_W_FLAGS]
    for k in range(np):  # small-loop(the fit's parameter slots): request words, not row data
        ints.append(ip[unsafe_offset=k])
        floats.append(fp[unsafe_offset=k])
        if flags:
            bad[k] = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=flags)[unsafe_offset=k]
    var args = ForestFitArgs(a[unsafe_offset=XF_W_X], a[unsafe_offset=XF_W_Y], ints^, floats^, bad^, a[unsafe_offset=XF_W_CRITERION])
    args.weights = a[unsafe_offset=XF_W_WEIGHTS]
    args.tree_start = a[unsafe_offset=XF_W_TREE_START]
    args.oob = a[unsafe_offset=XF_W_OOB]
    args.score = a[unsafe_offset=XF_W_SCORE]
    args.importance = a[unsafe_offset=XF_W_IMPORTANCE]
    args.weight_max = forest_word_f64(a[unsafe_offset=XF_W_WEIGHT_MAX])
    args.session = a[unsafe_offset=XF_W_SESSION]
    args.cls = a[unsafe_offset=XF_W_CLS]
    args.stats = a[unsafe_offset=XF_W_STATS]
    args.rate = forest_word_f64(a[unsafe_offset=XF_W_RATE])
    args.last = a[unsafe_offset=XF_W_LAST]
    args.round_seed = a[unsafe_offset=XF_W_ROUND_SEED]
    args.round = a[unsafe_offset=XF_W_ROUND]
    args.loss = a[unsafe_offset=XF_W_LOSS]
    args.loop = a[unsafe_offset=XF_W_LOOP]
    args.y_codes = (a[unsafe_offset=XF_W_SHAPE] & XF_SHAPE_Y_CODES) != 0
    args.tree_importance = (a[unsafe_offset=XF_W_SHAPE] & XF_SHAPE_TREE_IMPORTANCE) != 0
    args.x_missing = (a[unsafe_offset=XF_W_SHAPE] & XF_SHAPE_X_MISSING) != 0
    args.tree_balanced = (a[unsafe_offset=XF_W_SHAPE] & XF_SHAPE_TREE_BALANCED) != 0
    args.outputs = a[unsafe_offset=XF_W_OUTPUTS]
    args.monotonic = a[unsafe_offset=XF_W_MONOTONIC]
    var rows = TreesRows()
    rows.at = a[unsafe_offset=XF_W_ROWS]
    rows.each = a[unsafe_offset=XF_W_ROWS_EACH]
    rows.stride = a[unsafe_offset=XF_W_ROWS_STRIDE]
    args.rows = rows
    return args^


def xf_importance_put(args: ForestFitArgs, n_cols: Int, forest_imp: List[Float32], tree_imp: List[Float32]) raises:
    """The device forest's importances into the caller's XF_W_IMPORTANCE buffer (`args.importance` nonzero): the
    forest's n_cols words, then (XF_SHAPE_TREE_IMPORTANCE) each tree's, n_cols x trees, checked against the tree count
    the buffer was sized for (`args.ints[XF_P_TREES]`). w7-audit: the one body of the four device fits' copies
    (ensemble/mojolearn_rf_run.mojo classifier / regressor, mojolearn_rf_multi_run.mojo classifier / regressor), which
    copied the per-tree words unchecked. Once per fit."""
    if len(forest_imp) != n_cols:
        raise Error("RF feature importance output does not match feature count")
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=args.importance),
                  src=forest_imp.unsafe_ptr(), count=n_cols)
    if args.tree_importance:
        if len(args.ints) <= XF_P_TREES or len(tree_imp) != n_cols * args.ints[XF_P_TREES]:
            raise Error("RF per-tree feature importances do not match the tree and feature counts")
        unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=args.importance + 4 * n_cols),
                      src=tree_imp.unsafe_ptr(), count=len(tree_imp))


def fit_loop_put(address: Int, loop: FitLoop):
    """The fit loop words a caller asked for (`address` nonzero: XF_W_LOOP,
    or the iforest run's loop address): `[iterations, loop nanoseconds]`.
    A loop that was not recorded (no fit ran) leaves the caller's words as
    they are. Called once after the fit, never inside its loop."""
    if address == 0 or not loop.recorded:
        return
    var words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=address)
    words[unsafe_offset=0] = loop.iterations
    words[unsafe_offset=1] = loop.loop_ns


def forest_export_sizes_into(out_addr: Int, trees: Int, nodes: Int, outputs: Int, meta: List[Int64],
                             missing: Bool = False) raises:
    """XF_EXPORT_SIZES' words: [trees, nodes, outputs, n_meta, meta...], and at 4 + XF_META_MAX whether the fit's X held a
    NaN."""
    if len(meta) > XF_META_MAX:
        raise Error("forest export: more metadata words than the ABI carries")
    var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=out_addr)
    dst[unsafe_offset=0] = trees
    dst[unsafe_offset=1] = nodes
    dst[unsafe_offset=2] = outputs
    dst[unsafe_offset=3] = len(meta)
    dst[unsafe_offset=4 + XF_META_MAX] = 1 if missing else 0
    for k in range(len(meta)):  # small-loop(meta: at most XF_META_MAX export metadata words)
        dst[unsafe_offset=4 + k] = Int(meta[k])

