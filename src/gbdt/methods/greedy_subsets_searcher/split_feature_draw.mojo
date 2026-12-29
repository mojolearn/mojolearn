# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CatBoost's `rsm` (alias `colsample_bylevel`): the features drawn anew at
each split selection (lane w1074, 2026-12-28).

CatBoost's parameter reference: "The percentage of features to use at each
split selection, when features are selected over again at random." What it
draws from and how is not documented; the draw below is ours, and a fit with
the same seed is not promised CatBoost's trees.

GPU-free: no `max.gpu`, no `DeviceContext`, no kernel. ONE body for the device
driver (`greedy_search_helper_depthwise.mojo`, which stages a leaf's row of
drawn features for its score kernel) and the CPU driver
(`gbdt/host/gbdt_oracle_depthwise.mojo`, which reads it).

THE RULE
- A split selection is one leaf of a Depthwise or Lossguide tree: each leaf
  takes its own draw before it is scored. A SYMMETRIC tree (CatBoost's
  default grow policy, and the trees of the pointwise searcher, of Ordered
  boosting, of OrderedRMSE and of the feature-frequency model) selects one
  split a LEVEL, the same for every leaf of the level, so its split selection
  is the level: one draw a level, keyed as leaf 0 at that depth
  (`draw_level`), which every leaf of the level shares. The searches of such
  trees read it as a mask over the level's candidates: the device's score
  kernels through their per-cell skip bytes (`level_draw_device.mojo`), the
  CPU searches by taking the cells of the features not drawn out of the
  level's winner (`mask_level_gains`).
- Eligible are the tree's features with borders (a fold count above 0), in
  feature order: under `feature_fraction` below 1, the features the tree
  itself drew. K = max(1, floor(rsm x eligible + 1/2)) of them are drawn
  without replacement, the count and rounding of the once-a-tree draw
  (`gbdt/gpu_data/feature_sampling.mojo` `sample_tree_folds`), so the two
  parameters agree at their ends. K = eligible draws nothing.
- The stream is the draw's own and is a counter, never the device, the launch
  or the block:
      n     = tree x 2^32 + depth x 2^16 + leaf
      key   = (random_seed XOR 0x52534D53504C4954)
              + 0x9E3779B97F4A7C15 x n                        (mod 2^64)
      state = AdvanceSeed applied 4 times to key
      draw i (0 .. K - 1): state = AdvanceSeed(state);
              word = ((state >> 32) << 16) + (state and 0xFFFFFFFF), mod 2^32;
              j = i + floor(word x (eligible - i) / 2^32);
              the eligible list's entries i and j change places, and entry i
              is drawn
  `AdvanceSeed` is CatBoost's device generator, the one that draws the score
  noise (`gbdt/gpu_util/kernel/random_gen.mojo` `advance_seed`: two 16-bit
  multiply-with-carry halves, v' = 36969 (v and 0xFFFF) + (v >> 16) on the
  high word and u' = 18000 (u and 0xFFFF) + (u >> 16) on the low one), and
  `word` is its uniform draw's mixed word (`next_uniform_f`). `tree` is the
  tree's number in the fit: the trees this fit's draw has begun before it
  (`TSplitDraw.begin_tree` counts them; the draw is built once per fit and
  begun once per tree, by both columns, so no caller hands the number in).
  `depth` is the leaf's depth (the root 0) and `leaf` its id in the tree (the
  root 0; a split's left side keeps the id, its right side takes the next
  free one). The odd multiplier (2^64 over the golden ratio) gives every leaf
  its own key in both words: a word's top bits come from the high half, which
  a counter added to the low half alone would leave the same for every leaf
  of a tree.
  The first constant keeps this stream apart from the others and is taken as
  the once-a-tree draw's is (`gbdt/gpu_data/feature_sampling.mojo`: the ASCII
  bytes of "FEATURES", 0x4645415455524553): the ASCII bytes of "RSMSPLIT".
- It moves no other stream: the bootstrap, the score noise and the
  once-a-tree draw read their own seeds, so a fit with rsm 1 or None is the
  fit without the word.

THE COMBINATION COLUMNS (lane w1074c). With feature combinations
(`max_ctr_complexity` above 1) a level of a symmetric tree scores more than
the fit's own columns: the combinations the tree already split on (its
persist slots) and the combinations made for this level alone (its candidate
slots, minted from the tree's splits so far). CatBoost draws "at each split
selection, when features are selected over again", so the level's draw is
over the candidates of THAT level, combinations included: eligible are the
base columns with borders, the persist slots that hold a combination and
the candidate slots that hold one at this level, in the layout's column
order, and K is taken of that count. A combination's column made inside the
level that scores it is therefore drawn with its level (`level_slots`, then
`draw_level`); a slot that holds nothing is no candidate. The key is the
level's, as for every symmetric tree. The device's level driver stages the
level's skip bytes after the level's columns are made
(`level_draw_device.mojo` `TCombinationLevelDraw`), the CPU searches mask
the level's gains (`mask_level_gains`) or skip its candidates.

THE ONCE-A-TREE DRAW OVER CATEGORICAL FEATURES (`feature_fraction` below 1;
lane w1089b). A categorical input feature is ONE feature of the draw, however
many columns the learner makes of it: LightGBM's rule, whose answers with
`feature_fraction` 0.5 are the same feature sets for a categorical column as
for a numeric one. `source[c]` is the input feature column c comes from; the
columns of one feature stand side by side, so a feature is drawn by its first
column with borders (`tree_draw_heads`) and takes all of them along
(`tree_draw_take`). A search over a fixed layout (feature combinations,
Ordered boosting) does not repack the tree's columns: the columns the tree
left out are no candidates of any of its levels (`tree_left_out`,
`TSplitDraw.leave_out`), and neither is a combination made for a level from a
categorical feature the tree left out (`tree_slot_source`). The splits a
combination is made of are the tree's own, so they are drawn features.

Host integers over the features of one leaf, once per leaf: model structure,
never rows.
"""
from std.math import fma

from gbdt.gpu_util.kernel.random_gen import advance_seed, advance_seed_k

#: the draw's own stream: the ASCII bytes of "RSMSPLIT" (the once-a-tree
#: draw's is "FEATURES", 0x4645415455524553)
comptime SPLIT_DRAW_STREAM = UInt64(0x52534D53504C4954)
#: the key's step from one leaf to the next: 2^64 over the golden ratio, odd,
#: so no two (tree, depth, leaf) share a key
comptime SPLIT_DRAW_STEP = UInt64(0x9E3779B97F4A7C15)


def split_draw_count(n_eligible: Int, rsm: Float64) -> Int:
    """K: `sample_tree_folds`' count, its own statement."""
    return max(1, Int(fma(Float64(n_eligible), rsm, 0.5)))


#: `source` of a slot column that holds a combination the tree already split on
comptime TREE_DRAW_PERSIST = -1


def tree_slot_source(feature: Int) -> Int:
    """`source` of a slot column whose candidates are made from categorical
    input feature `feature` at each level: below `TREE_DRAW_PERSIST`, one
    word a feature."""
    return TREE_DRAW_PERSIST - 1 - feature


def tree_draw_heads(folds: List[Int], source: List[Int]) -> List[Int]:
    """The features a tree's draw is over, one entry each, in feature order:
    the first column with borders of every input feature. `source` empty:
    every column is a feature of its own. A slot column is none."""
    var heads = List[Int]()
    var grouped = len(source) > 0
    for f in range(len(folds)):  # small-loop(folds: columns): lists the features with borders, a per-tree plan, no row data
        if folds[f] <= 0:
            continue
        if grouped:
            if source[f] < 0:
                continue
            if len(heads) > 0 and source[heads[len(heads) - 1]] == source[f]:
                continue
        heads.append(f)
    return heads^


def tree_draw_take(
    folds: List[Int], source: List[Int], head: Int, mut result: List[Int]
):
    """The columns of the drawn feature whose first column is `head` into
    `result`, their fold counts as they are."""
    result[head] = folds[head]
    if len(source) == 0:
        return
    var c = head + 1
    while c < len(folds) and source[c] == source[head]:  # small-loop(the columns one feature has)
        result[c] = folds[c]
        c += 1


def tree_left_out(
    folds: List[Int], tree_folds: List[Int], source: List[Int]
) -> List[Bool]:
    """One word a column of a FIXED layout: True for a column the tree's
    draw left out (`tree_folds`: the draw's answer), and for the slot column
    of a categorical feature it left out. Once per tree of a fit that draws
    and searches a fixed layout."""
    var n = len(folds)
    var left = List[Bool](length=n, fill=False)
    if len(source) == 0:
        for c in range(n):  # small-loop(folds: columns): one word a column, a per-tree plan, no row data
            left[c] = folds[c] > 0 and tree_folds[c] == 0
        return left^
    var most = -1
    for c in range(n):  # small-loop(folds: columns): the highest input feature
        most = max(most, source[c])
    # a feature without borders is not in the draw, so nothing left it out
    var taken = List[Bool](length=most + 1, fill=True)
    for c in range(n):  # small-loop(folds: columns): the input features the draw was over
        if source[c] >= 0 and folds[c] > 0:
            taken[source[c]] = False
    for c in range(n):  # small-loop(folds: columns): the drawn ones
        if source[c] >= 0 and tree_folds[c] > 0:
            taken[source[c]] = True
    for c in range(n):  # small-loop(folds: columns): one word a column
        var s = source[c]
        if s >= 0:
            left[c] = not taken[s]
        elif s != TREE_DRAW_PERSIST:
            left[c] = not taken[TREE_DRAW_PERSIST - 1 - s]
    return left^


struct TSplitDraw(Movable):
    """One fit's draw: its share and seed, and the last leaf's answer.
    `row[f]` is 1 for a drawn feature and 0 for every other (a feature
    without borders has no candidate). The two lists are kept, so a leaf
    allocates nothing once they are warm."""

    var rsm: Float64
    var seed: UInt64
    var tree: Int
    var folds: List[Int]
    var eligible: List[Int]
    var row: List[UInt8]
    #: (lane w1089b) the columns the tree itself left out (`tree_left_out`):
    #: never eligible. Empty for a fit whose trees leave none out or repack
    #: their layout
    var left_out: List[Bool]

    def __init__(out self, n_features: Int, rsm: Float64, seed: UInt64):
        self.rsm = rsm
        self.seed = seed
        self.tree = -1
        self.folds = List[Int](capacity=n_features)
        self.eligible = List[Int](capacity=n_features)
        self.row = List[UInt8](length=n_features, fill=UInt8(0))
        self.left_out = List[Bool]()

    def leave_out(mut self, var columns: List[Bool]):
        """The columns the next tree's own draw left out, one word a column
        of the layout its search scores: no candidate of any of its levels.
        Before the tree's first draw, by a fit with `feature_fraction` below
        1 over a fixed layout."""
        self.left_out = columns^

    def begin_tree(mut self, folds: List[Int]):
        """The next tree of the fit (the first is tree 0) and its fold
        counts, one a feature (a feature with borders has a count above 0):
        kept for the tree's leaves. Once per tree, by a fit that draws."""
        self.tree += 1
        self.folds.clear()
        for f in range(len(folds)):  # driver-loop: over features (the tree's fold counts)
            self.folds.append(folds[f])
        if len(self.row) < len(folds):
            self.row.resize(len(folds), UInt8(0))

    def draw(mut self, depth: Int, leaf: Int):
        """The drawn features of leaf `leaf` at `depth` of the tree, into
        `row` (the module note's rule)."""
        var n = len(self.folds)
        var tree = self.tree
        self.eligible.clear()
        for f in range(n):  # driver-loop: over features (the eligible list of one leaf)
            self.row[f] = UInt8(0)
            if self.folds[f] > 0:
                self.eligible.append(f)
        if len(self.left_out) > 0:
            # the tree's own draw first: this one is over what it kept
            var kept = 0
            for i in range(len(self.eligible)):  # driver-loop: over the eligible features (the tree's own draw)
                var f = self.eligible[i]
                if not self.left_out[f]:
                    self.eligible[kept] = f
                    kept += 1
            self.eligible.resize(kept, 0)
        var eligible = len(self.eligible)
        var count = split_draw_count(eligible, self.rsm)
        if count >= eligible:
            for i in range(eligible):  # driver-loop: over the eligible features (every one is taken)
                self.row[self.eligible[i]] = UInt8(1)
            return
        var counter = (
            (UInt64(tree) << 32) + (UInt64(depth) << 16) + UInt64(leaf)
        )
        var key = (self.seed ^ SPLIT_DRAW_STREAM) + SPLIT_DRAW_STEP * counter
        var state = advance_seed_k(key, 4)
        for i in range(count):  # driver-loop: over the drawn features of one leaf (partial Fisher-Yates)
            state = advance_seed(state)
            var high = UInt32(state >> 32)
            var low = UInt32(state & UInt64(0xFFFFFFFF))
            var word = (high << 16) + low
            var j = i + Int((UInt64(word) * UInt64(eligible - i)) >> 32)
            var drawn = self.eligible[j]
            self.eligible[j] = self.eligible[i]
            self.eligible[i] = drawn
            self.row[drawn] = UInt8(1)

    def draw_level(mut self, level: Int):
        """The drawn features of level `level` of a symmetric tree, into
        `row`: the one draw the whole level shares (the module note), keyed
        as leaf 0 at that depth. Once per level of a fit that draws."""
        self.draw(level, 0)

    def mask_level_gains(
        self, cell_feature: List[Int], mut gains: List[Float32], count: Int, lowest: Float32
    ):
        """The CPU searches' form of the level's mask, after `draw_level`:
        the gain of every candidate cell of a feature not drawn becomes
        `lowest` (the value no winner takes: the searches' winner is the
        first gain strictly above it), as the device's score kernel skips
        that cell. `cell_feature[c]` is cell c's feature, `count` the
        level's cells. One pass over the level's cells (model structure),
        by a fit that draws."""
        for cell in range(count):  # driver-loop: over the level's candidate cells (the features not drawn)
            if self.row[cell_feature[cell]] == UInt8(0):
                gains[cell] = lowest

    def fill_skip_bytes(
        self, first: List[Int], mut skip: List[UInt8], base: Int
    ):
        """The device's form, after `draw_level`: byte `base + c` of `skip`
        is 1 for every cell c of a feature not drawn and 0 for the cells of
        a drawn one. Feature f's cells are `first[f] .. first[f] +
        folds[f] - 1` (`begin_tree`'s fold counts). One pass over the
        features and their cells."""
        for f in range(len(self.folds)):  # driver-loop: over features (one level's skip bytes)
            var flag = UInt8(0) if self.row[f] != UInt8(0) else UInt8(1)
            for b in range(self.folds[f]):  # driver-loop: over one feature's cells
                skip[base + first[f] + b] = flag

    def level_slots(
        mut self, n_base: Int, max_depth: Int, held: Int, slot_live: List[Bool]
    ):
        """(lane w1074c) The candidate columns of the level about to be
        drawn, for a tree with FEATURE COMBINATIONS (the module note, THE
        COMBINATION COLUMNS). The layout's columns are `n_base` base columns,
        then `max_depth` persist slots, then the candidate slots. A base
        column keeps the count `begin_tree` gave it. Persist slot j is a
        candidate where the tree holds a combination in it (`j < held`), a
        candidate slot where a combination of this level sits in it
        (`slot_live`); every other slot is no candidate: it is not eligible,
        never drawn, and masked like a feature the level left out. Call
        after `begin_tree`, before each level's `draw_level`, once per level
        of a fit that draws."""
        for f in range(n_base, len(self.folds)):  # driver-loop: over the layout's slot columns (the level's candidates)
            var j = f - n_base
            var candidate = False
            if j < max_depth:
                candidate = j < held
            elif j - max_depth < len(slot_live):
                candidate = slot_live[j - max_depth]
            self.folds[f] = 1 if candidate else 0
