# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest's typed table "mojolearn.survx_rsf.v3" (v2: the missing values below; v3: a fit's rows a node, a prediction's one read
of x and the resident prediction's column words; lane nf-portfolio-rsf, 2026-12-01): its
operations, word layouts and count checks, shared word for word by the device table (survx/rsf_native.mojo) and the
host one (survx/rsf_host_native.mojo). No GPU import, no Python.

    op  operation   addresses                                                    ints
    0   numeric     -                                                            -
    1   grid        time, event, times_out, codes_out, info_out                  GW_LEN
        (the distinct event times and the class codes; host arithmetic on both columns: label encoding, like a
         classifier's classes_; survx/rsf_grid.mojo)
    2   fit         x, codes, offsets_out, colid_out, quesval_out, left_out,     FW_LEN   (floats FF_LEN)
                    curves_out, info_out, rows_out                               -> 1 when X held a NaN, else 0
        (1: colid_out holds the MISSING model's words, MISSING VALUES below; rows_out, read after an answer of 0 alone: each node's training rows, int32,
         a row a bootstrap drew twice counted twice)
    3   predict     x, offsets, colid, quesval, left, curves, chf_out, surv_out, PW_LEN
                    risk_out                                                     -> 1 when x holds a NaN, else 0
        (PW_OUTPUTS: the outputs the caller reads, RSF_OUT_* bits; the device column downloads only those)
    4   resident    offsets, colid, quesval, left, curves                       RW_LEN   -> the handle (result word)
    5   predict_r   x, chf_out, surv_out, risk_out, colid                        QW_LEN   -> 1 when x holds a NaN, else 0
        (device image only, lane care-2-trees 2026-12-02: the fitted model uploaded ONCE into the image's resident
         store, then predictions from its handle with only X going up; the binding's `x_survx_rsf_release(handle)`
         frees it. The host image refuses both: its predict reads the host arrays in place.)
    6   oob         x, offsets, colid, quesval, left, curves, pred_out, counts_out OW_LEN   (floats OF_LEN)
        (task T17: RandomSurvivalForest(oob_score=True)'s out-of-bag prediction after the fit, on the host and the
         device image alike: each tree's bootstrap draw regenerated from the fit's seed by the fit's own draw (the
         forest builder's Philox `uniformInt` under the tree's fnv1a32 seed; the host builder's `host_sampled_rows`),
         each leaf's risk (survx/rsf_body.mojo F7), then the random forest's out-of-bag walk with one word a node:
         pred_out the binary64 mean of the out-of-bag trees' risks per row (0 where no tree left the row out),
         counts_out the number of those trees (int32). Nothing of it is kept or run at a fit without oob_score.)

MISSING VALUES (a NaN in x; survx/rsf_body.mojo F8). A fit whose X held one answers 1 and its column array holds the
MISSING model's words, 4 * column + side at a split node (ensemble/missing_side.mojo). PW_MISSING / QW_MISSING /
OW_MISSING say that the column array handed holds them (operation 5: its `colid`, uploaded by such a call; the resident
model keeps the plain columns, and 0 leaves `colid` unread): the walk is then its missing form.
A prediction asked with 0 reads x once: the plain walk answers an x that is finite; an infinity is refused
(RSF_PREDICT_INFINITY); an x with a NaN answers 1 and writes no output, and the caller asks again with the words, which
it makes once a model (survx/survx_member.mojo `_rsf_make_words`: a node's stored side, or of a fit without a NaN its
child with more training rows). That second call reads nothing more. On a device the one read is a launch queued before
the walk, its flags read in the walk's own wait.

x is row-major float32 (n x d). The fit's node arrays are written up to the forest's node count (info_out[0]); the
door allocates them at the bound `rsf_node_bound` and keeps the written prefix. A node's curves are 2 * slots words
(slots = T + 1, T the event times): the cumulative hazard then the survival at slots 0 .. T (zero for an internal
node).
"""

comptime RSF_OP_NUMERIC_MODE = 0
comptime RSF_OP_GRID = 1
comptime RSF_OP_FIT = 2
comptime RSF_OP_PREDICT = 3
comptime RSF_OP_RESIDENT = 4
comptime RSF_OP_PREDICT_RESIDENT = 5
comptime RSF_OP_OOB = 6
comptime RSF_OPERATIONS = 7

comptime RSF_NATIVE_MAX_FLOATS = 4
#: a fit's X that holds an infinity beside a NaN, on both columns (its quantiles are read from the numbers alone)
comptime RSF_INFINITY_REFUSAL = ("ValueError: mojolearn.survx.RandomSurvivalForest.fit: X contains infinity beside NaN"
                                 " (a NaN is a missing value, an infinity is not)")
#: a prediction's x that holds an infinity, on both columns
comptime RSF_PREDICT_INFINITY = ("ValueError: mojolearn.survx.RandomSurvivalForest: X contains infinity"
                                 " (a NaN is a missing value, an infinity is not)")

# ------------------------------------------------------------------------------------------------ grid
comptime GW_N = 0
comptime GW_LEN = 1
#: info_out of the grid: the number of distinct event times T.
comptime GI_T = 0
comptime GI_LEN = 1

# the grid and the codes of a y in a device slot (lane w1179): a request of the survx GPU image's one operation
# (survx/survx_device.mojo `survx_run_device`; survx/rsf_grid_device.mojo), whose code is beside RUN_AJ_FIT's
comptime RUN_RSF_GRID = 8
comptime RGW_N = 1
comptime RGW_Y = 2  # the slot's word: n rows of (event, time), float32
comptime RGW_CODES = 3  # the word of a slot of n int32 codes, written
comptime RGW_TIMES = 4  # host room for n float32 times, the first T written
comptime RGW_INFO = 5  # a host word: T, or one of the two below
comptime RGW_LEN = 6
#: a row's event is not 0 or 1, or its time is not finite
comptime RSF_GRID_REFUSED = -1
#: no subject had the event
comptime RSF_GRID_CENSORED = -2

# ------------------------------------------------------------------------------------------------ fit
comptime FW_N = 0
comptime FW_D = 1
comptime FW_SLOTS = 2
comptime FW_TREES = 3
comptime FW_MAX_DEPTH = 4
comptime FW_MAX_LEAVES = 5
comptime FW_N_BINS = 6
comptime FW_MIN_LEAF = 7
comptime FW_MIN_SPLIT = 8
comptime FW_BOOTSTRAP = 9
comptime FW_SEED = 10
comptime FW_STREAMS = 11
comptime FW_BATCH = 12
comptime FW_NODE_BOUND = 13
#: (lane w1289b) the trees of the forest these ones are added to (warm_start): tree k of this fit draws as tree
#: FW_TREE_START + k of a forest grown at once
comptime FW_TREE_START = 14
#: 1 (low_memory): curves_out takes RSF_LOW_WORDS words a node, `rsf_leaf_low`'s, the curves of a grid of two slots
comptime FW_LOW = 15
comptime FW_LEN = 16
comptime RSF_LOW_SLOTS = 2
comptime RSF_LOW_WORDS = 4

comptime FF_MAX_FEATURES = 0
comptime FF_MAX_SAMPLES = 1
comptime FF_MIN_IMPURITY = 2
comptime FF_LEN = 3

#: info_out of the fit: the forest's node count.
comptime FI_NODES = 0
comptime FI_LEN = 1

# ------------------------------------------------------------------------------------------------ predict
comptime PW_N = 0
comptime PW_D = 1
comptime PW_TREES = 2
comptime PW_SLOTS = 3
comptime PW_NODES = 4
#: The outputs the caller reads (lane care-review-trees, 2026-12-02): bits RSF_OUT_RISK | RSF_OUT_CHF | RSF_OUT_SURV.
#: The device column downloads only these; the walk still computes all three on the device (one body), so every
#: word it returns is the word it returned before. Before, every predict call downloaded the two (n, T) curve arrays
#: even for `predict` (risk only, n words): 2 n T words device-to-host per call that nothing read.
comptime PW_OUTPUTS = 5
#: 1: the columns handed are the MISSING model's words and x is known to hold a NaN and no infinity; 0: the plain
#: columns, and x is read (module note, MISSING VALUES)
comptime PW_MISSING = 6
comptime PW_LEN = 7
comptime RW_TREES = 0
comptime RW_SLOTS = 1
comptime RW_NODES = 2
comptime RW_LEN = 3

comptime QW_N = 0
comptime QW_D = 1
comptime QW_TREES = 2
comptime QW_SLOTS = 3
comptime QW_NODES = 4
comptime QW_OUTPUTS = 5
comptime QW_HANDLE = 6
comptime QW_MISSING = 7
comptime QW_LEN = 8

# ------------------------------------------------------------------------------------------------ oob (task T17)
comptime OW_N = 0
comptime OW_D = 1
comptime OW_TREES = 2
comptime OW_SLOTS = 3
comptime OW_NODES = 4
#: the fit's seed word (FW_SEED's value): the trees' draws are regenerated from it
comptime OW_SEED = 5
comptime OW_MISSING = 6
comptime OW_LEN = 7
#: the fit's max_samples fraction (FF_MAX_SAMPLES's value): the draw's row count is the fit's own rounding of it
comptime OF_MAX_SAMPLES = 0
comptime OF_LEN = 1

comptime RSF_OUT_RISK = 1
comptime RSF_OUT_CHF = 2
comptime RSF_OUT_SURV = 4
comptime RSF_OUT_ALL = 7

#: The host builder's criterion code for the log-rank statistic (survx/registration/rf_oracle_logrank.patch adds it
#: to ensemble/host/rf_oracle.mojo beside RF_GINI .. RF_CRITERION_END = 7).
comptime RSF_HOST_LOGRANK = 8


def rsf_node_bound(n: Int, max_depth: Int, max_leaves: Int, min_leaf: Int, bootstrap: Bool,
                   max_samples: Float64) -> Int:
    """The most nodes one tree can hold: every leaf holds at least min_samples_leaf of the tree's rows (n, or the
    bootstrap's ceil(max_samples * n) draws), a tree of depth D at most 2^(D+1) - 1 nodes, and max_leaves leaves at
    most 2 max_leaves - 1."""
    var rows = n
    if bootstrap:
        rows = Int(max_samples * Float64(n))
        if Float64(rows) < max_samples * Float64(n):
            rows += 1
    var leaves = max(1, rows // max(min_leaf, 1))
    if max_leaves > 0:
        leaves = min(leaves, max_leaves)
    var nodes = 2 * leaves - 1
    if max_depth < 30:
        nodes = min(nodes, (1 << (max_depth + 1)) - 1)
    return max(nodes, 1)


def rsf_native_words(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Every operation's address, int and float counts, no null address, the shape words in range."""
    var na = 0
    var np = 0
    var nf = 0
    if op == RSF_OP_GRID:
        na = 5
        np = GW_LEN
    elif op == RSF_OP_FIT:
        na = 9
        np = FW_LEN
        nf = FF_LEN
    elif op == RSF_OP_PREDICT:
        na = 9
        np = PW_LEN
    elif op == RSF_OP_RESIDENT:
        na = 5
        np = RW_LEN
    elif op == RSF_OP_PREDICT_RESIDENT:
        na = 5
        np = QW_LEN
    elif op == RSF_OP_OOB:
        na = 8
        np = OW_LEN
        nf = OF_LEN
    else:
        raise Error("survx rsf native ABI: unknown operation " + String(op))
    if len(a) != na or len(p) != np or len(f) != nf:
        raise Error("survx rsf native ABI: operation " + String(op) + " takes " + String(na) + " addresses, "
                    + String(np) + " ints and " + String(nf) + " floats, got " + String(len(a)) + ", "
                    + String(len(p)) + " and " + String(len(f)))
    for i in range(na):  # small-loop(at most nine addresses)
        if a[i] == 0:
            raise Error("survx rsf native ABI: null address " + String(i))
    for i in range(np):  # small-loop(at most sixteen plan words)
        if p[i] < 0 or p[i] > 2147483647:
            raise Error("survx rsf native ABI: plan word " + String(i) + " out of range: " + String(p[i]))
    if p[0] < 1:
        # the row count (grid, fit, predict) or the tree count (resident)
        raise Error("survx rsf native ABI: the row count must be at least 1")
    if op == RSF_OP_PREDICT and (p[PW_OUTPUTS] < 1 or p[PW_OUTPUTS] > RSF_OUT_ALL):
        raise Error("survx rsf native ABI: predict outputs word out of range: " + String(p[PW_OUTPUTS]))
    if op == RSF_OP_PREDICT_RESIDENT and (p[QW_OUTPUTS] < 1 or p[QW_OUTPUTS] > RSF_OUT_ALL):
        raise Error("survx rsf native ABI: predict outputs word out of range: " + String(p[QW_OUTPUTS]))
    if op == RSF_OP_RESIDENT and (p[RW_SLOTS] < 1 or p[RW_NODES] < 1):
        raise Error("survx rsf native ABI: a resident model needs at least one slot and one node")
    if op == RSF_OP_OOB:
        if p[OW_TREES] < 1 or p[OW_SLOTS] < 1 or p[OW_NODES] < 1:
            raise Error("survx rsf native ABI: the out-of-bag pass needs a fitted forest (a tree, a slot, a node)")
        if not (f[OF_MAX_SAMPLES] > 0.0 and f[OF_MAX_SAMPLES] <= 1.0):
            raise Error("survx rsf native ABI: the out-of-bag pass's max_samples fraction is outside (0, 1]")
