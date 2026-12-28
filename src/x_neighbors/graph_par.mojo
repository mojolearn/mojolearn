# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PageRank and Louvain as parallel items in a fixed order (lane hr-graph,
2026-10-02, plan HOST_ROUTE_REMOVAL (git history)).

Every stage is an item `t` of a launch; the device runs the items as threads
(x_neighbors/graph_dev.mojo), the host column runs the SAME items in
ascending t (x_neighbors/graph_host.mojo), and ONE driver (`pr_drive`,
`lv_drive`, generic over `GExec`) issues the stages in the same order with the
same control decisions on both. No item reads what another item of the same
launch writes (or reads a value that is the same whichever it sees), so the
two agree bit for bit by construction. Nothing here imports a GPU module.

Stage arguments: `GA` holds three arenas (float32, int32, int64), the layout
(the offset of every named array, `Lay`), the dense input and eight integer
and two float scalars. A stage's scalars are documented on its item.

PageRank (replaces lane neural-pass30's host scan): the dense
adjacency is read on the device, rows for the row sums (each row's nonzero
cells ascending, the dense item's chain with its zero terms left out),
columns for the transposed lists (column t's nonzero cells, rows
ascending), a fixed integer scan for the column offsets. Each step is one
item per node over its column list ascending (`pr_step_csr`, the dense
`pagerank_step_item` with its zero terms left out); the dangling mass and
the convergence sum |x' - x| are blocked folds (GP_FOLD_BLOCK elements per
item ascending from zero, then the partials ascending: the order of lane
neural-pass141's `absdiff_sum`).

Louvain (replaces the one sequential sweep, DEVIATION 5204): local moving
by a distance-1 graph colouring (Jones-Plassmann rounds, a fixed integer
hash priority, ties to the larger id); the vertices of one colour move
together (no two are adjacent, so each sees its neighbours' communities
exactly), each to the candidate community of strictly larger gain scanned
in ascending id (equal gains: the smallest id). Its k_i,in per community
is the fold of its edges to that community in ascending column order
(an in-thread heap sort of (community, column) keys). The community
totals are FIXED-POINT INTEGERS updated incrementally (lane gap-graph,
2026-10-08, plan gaps-2026-10-08 (git history) 5.1): every degree is quantized
once to an int64 at a power-of-two scale chosen from 2m (`_lv_shift`), a
community's total is the int64 sum of its members' quantized degrees held
as two int32 words, and after a colour's moves each mover adds +dq to its
new community and -dq to its old one with 32-bit integer atomics
(`_lv_tadd`: the low word's carry is folded into the high word). Integer
addition is associative and commutative, so the totals do not depend on
the order the atomics land in: the same bits on NVIDIA, AMD, Apple and
the host column, with no sort per colour. The float total a gain or the
modularity reads is the int64 converted once (`_lv_totf`: exact in
double below 2^52, rounded once to float32, scaled by the exact power of
two; on the Apple column the same two conversions run in software
binary64, core/soft_f64.mojo, because Metal has no float64: the same
float32 for every total below 2^53). NEW BITS versus the float segmented
folds (lane hr-graph).
CSR entries (`pr_drive_csr`, `lv_drive_csr`): the caller's indptr/indices
(and weights) go to the device as they are; PageRank sorts (column, entry)
keys once to build its column lists (rows ascending, the dense sweep's
order), Louvain fills its graph slot directly and checks the rows on the
device (columns strictly ascending, the mirror entry present with the same
weight) before the first level.
A sweep that lowers the modularity is undone and ends the level; one that
raises it by no more than `threshold` ends it. Aggregation sorts the edge
records by (community pair, edge index) and folds each pair's weights in
that order (each undirected edge once, an edge inside a community once as
its self-loop). Levels, the renumbering by ascending old id and the
`threshold` test on the level's modularity are networkx's
`louvain_partitions`. NEW BITS versus the sequential sweep (labels,
modularity and level count).

Leiden (DEVIATION 5220; Traag, Waltman & van Eck 2019, "From Louvain to Leiden"; lane
leiden-umap-1, 2026-11-28) runs on the same graph slots, colouring, move,
totals, renumbering and aggregation stages (`ld_drive`, `ld_drive_csr`,
`_ld_run`): per level local moving (`_lv_sweeps` from the level's
partition, no threshold), then the REFINEMENT Louvain lacks: every node
starts as a singleton refined community; one pass over the colours lets a
still-singleton node that is well connected to its community merge into
the well-connected refined community inside that community of the largest
strictly positive gain (ties: the smallest refined id), with the refined
totals and external weights as fixed-point two-word integers updated by
order-independent atomics after each colour (`ld_refine_item`,
`_ld_rapply`). The graph is aggregated on the refined partition and each
aggregate node starts the next level in its (non-refined) community, so
every community stays a union of connected refined communities. Quality
(GA.n7): modularity with resolution, or CPM (node weights are sizes, the
gain's denominator m, quality e_c / m - res * N_c^2 / (2m): igraph's
`community_leiden` CPM). Iterations repeat the whole multi-level pass
from the accepted labels while the quality of the original graph rises.
What differs from leidenalg (all for a partition that is the same bits on
every column): the colour classes move together in sweeps instead of the
random-order queue of the fast local move; the refinement merges greedily
(leidenalg's randomness theta -> 0) in one colour-ordered pass instead of
a random order; `random_state` seeds the colouring's priority hash
(`_prio`), not a random number stream; a sweep that lowers the quality is
undone, and an iteration that does not raise it is dropped.

Shared-nearest-neighbor graph (lane sc-graph-1, 2026-11-28; Seurat
`FindNeighbors`, `ComputeSNN`), `sn_drive`: the neighbor lists are a CSR
in PageRank's CSR-entry slots, transposed by PageRank's own stages (one
sort of the (column, entry) keys), and one item per row merges the sorted
transposed lists of its neighbors (`sn_row_item`): each node sharing a
neighbor comes out once, ascending, with the shared count, and the Jaccard
weight s / (|N(i)| + |N(j)| - s) is kept from the prune value up. Integer
work and one float32 quotient per kept entry: the same bits on every
column. The result is symmetric with sorted rows, the CSR form Louvain's
and Leiden's loaders take.

PAGA (lane sc-graph-1, 2026-11-28; Scanpy `tl.paga`, the v1.2
statistic), `pg_drive`: graph slot G0 from Louvain's loaders, the group
edge counts and sizes by 32-bit integer atomics (order-free), the
connectivity min(1, v / E) per pair of groups (`pg_stat_item`), and the
spanning tree of the edge counts by a widest-path closure over unique
integer keys (`_pg_fw`, one launch per group): integers to the last
conversion, so the same bits on every column.

PhenoGraph (lane sc-cyto-2, 2026-11-29; Levine et al. 2015, the
`phenograph` package's `jaccard_kernel` and `cluster`), `ph_drive`: the kNN
lists in the SNN slots, the SNN transpose, each row sorted in its item, then
one merge per row of its list with the rows that list it gives the
symmetrized Jaccard graph (`ph_row_item`: (W + W^T) / 2, or W .* W^T under
prune), integers and one float32 quotient per edge; Louvain or Leiden run on
it through their CSR loaders, and `sr_cut_drive` numbers the communities by
size and labels those of min_cluster_size members or fewer -1 (phenograph cluster.py:79-80).
jaccard=False (phenograph core.py `gaussian_kernel`, sigma fixed at 1 by cluster.py): each kNN edge weighs
exp(-d^2 / 2) / sqrt(2 pi) of its euclidean distance d (`_ph_gauss`, one statement for both directions), and the
rows are merged as the Jaccard ones (`ph_gauss_row_item`: the mean, the product under prune, or the rows as they
are under directed=True). directed=True with the Jaccard weights is `ph_row_item[True]`: row i lists N(i) only, at
the Jaccard index itself.

Directed graphs (an asymmetric adjacency; Leicht & Newman 2008, "Community structure in directed networks", Phys.
Rev. Lett. 100, 118703; Traag, Waltman & van Eck 2019 for the algorithm; leidenalg's directed qualities for the
meaning of each partition type). A directed graph A reaches the stages as its SYMMETRISED form S in graph slot G0
(`_ldd_symmetrize`, on the executor: the transposed lists by one sort of the (column, entry) keys, then one merge
per row): S_ij = A_ij + A_ji for i != j and S_ii = A_ii, so every directed edge's weight is counted once on its
pair, m of S is the total directed weight, the weight inside a community is the directed weight inside it, and a
node's degree on S is k_out + k_in. That is the graph PhenoGraph's Louvain reads from a directed edge list (the
Blondel `convert` program stores each line (i, j, w) on both ends), and it is all Louvain needs: the undirected
modularity of S.
Leiden's DIRECTED MODULARITY is Q = sum_c [ e_c / m - res * K_out,c * K_in,c / m^2 ] (the null model
k_out,i k_in,j / m). With K = K_out + K_in (the degree total on S) and D = K_out - K_in,
K_out K_in = (K^2 - D^2) / 4, so Q = sum_c [ e_c / m - res (K_c / 2m)^2 + res (D_c / 2m)^2 ]: the undirected
statements on S plus ONE term in the signed totals D. A node joining community c gains
k_u,c / m - res (K_c d_u - D_c delta_u) / (2 m^2), delta_u = k_out,u - k_in,u. D is held as the totals are (a
fixed-point two-word int64 at the totals' scale, signed, updated by the same order-independent atomics), a node's
delta is the fixed point of (its out-weights folded in ascending column order) - (its in-weights folded in
ascending row order) and an aggregate node's delta is the integer sum of its members' (`LDD_ACC`), so the same
bits on every column. The refinement's well-connectedness bound takes the same extra term
(res (w (W_C - w) - delta (D_C - delta)) / 2m: the merge of the set with the rest of its community does not lower
the quality). The other qualities need no new item on S: CPM's directed form sum_c (e_c - res N_c^2) is CPM on S
at twice the resolution; RBER's density m / (n (n - 1)) at that doubled resolution is the undirected RBER on S;
Surprise is the same number on S (m, the internal weight and the ratio of pair counts are the directed ones);
Significance's directed pair counts are twice the undirected ones, which is Significance on S / 2 with the quality
doubled (`_ldd_symmetrize`'s scale 0.5, `_ld_quality[LD_SIGD]`).
What is fixed where the references are random: the node order is the colouring's (a fixed integer hash of the
node id, the seed word mixed in), the nodes of one colour move together, a move goes to the strictly larger gain
and equal gains to the smallest community id, and the refinement merges greedily. Nothing reads a clock, entropy
or the order launches finish in.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632

from std.atomic import Atomic
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_log
from checks.numerics import identical_sqrt
from checks.numerics import identical_exp  # PhenoGraph's Gaussian kernel weights (`_ph_gauss`)
from core.fit_history import history_at  # lane w530-t11b: store_history of PageRank, Louvain and Leiden (the leaf)
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_APPLE
from core.soft_f64 import sf64_from_int, sf64_to_f32
from x_neighbors.items import FP, IP, _add, _sub

comptime LP = MutPointer[Int64, MutAnyOrigin]
comptime FPU = MutPointer[Float32, MutUntrackedOrigin]
comptime IPU = MutPointer[Int32, MutUntrackedOrigin]
comptime LPU = MutPointer[Int64, MutUntrackedOrigin]

comptime GP_FOLD_BLOCK = 2048
"""Elements per item of a blocked float fold (lane neural-pass141's
XN_FOLD_BLOCK: the same order as its `absdiff_sum`)."""
comptime GP_SCAN_BLOCK = 256
"""Elements per item of the integer scans."""
comptime GP_SORT_RUN = 16
"""Keys per item of the merge sort's first (insertion) pass."""
comptime LV_MAX_SWEEPS = 100
"""Sweeps per Louvain level at most (each must raise the modularity)."""
comptime LV_COLOR_CHUNK = 16
"""Colouring rounds launched between two reads of the uncoloured flag. A
greedy distance-1 colouring uses at most max-degree + 1 colours, and each
Jones-Plassmann round settles at least the local priority maxima, so a
graph whose degrees stay in the tens is done in one or two chunks of 16;
a spare round costs one O(nnz) launch, a read costs a host wait (a rule
from the degree bound, not from any dataset)."""


@always_inline
def gp_fold_blocks(count: Int) -> Int:
    return (count + GP_FOLD_BLOCK - 1) // GP_FOLD_BLOCK if count > 0 else 0


@always_inline
def gp_scan_blocks(count: Int) -> Int:
    return (count + GP_SCAN_BLOCK - 1) // GP_SCAN_BLOCK if count > 0 else 0


@fieldwise_init
struct GA(TrivialRegisterPassable):
    """One stage's arguments (module note): the arenas, the layout and the
    dense input as typed pointers. Never an integer address: on Metal a
    pointer rebuilt from an integer inside a kernel does not reach device
    memory (every load reads 0, every store is lost). And every function that
    takes a GA or a pointer from it is @always_inline: across a real call
    the pointer is a generic-address-space argument, which Metal's AIR has
    no lowering for (the metallib compiler crashes on any such stage)."""
    var f: FPU
    var i: IPU
    var l: LPU
    var lay: LPU
    var a: FPU
    var n0: Int
    var n1: Int
    var n2: Int
    var n3: Int
    var n4: Int
    var n5: Int
    var n6: Int
    var n7: Int
    var x0: Float32
    var x1: Float32


struct Lay(Movable):
    """The arenas' layout: slot -> offset in its arena, and the arena sizes."""
    var off: List[Int64]
    var nf: Int
    var ni: Int
    var nl: Int

    def __init__(out self, nslots: Int):
        self.off = List[Int64](length=nslots, fill=Int64(0))
        self.nf = 0
        self.ni = 0
        self.nl = 0

    def f(mut self, slot: Int, size: Int):
        self.off[slot] = Int64(self.nf)
        self.nf += max(size, 1)

    def i(mut self, slot: Int, size: Int):
        self.off[slot] = Int64(self.ni)
        self.ni += max(size, 1)

    def l(mut self, slot: Int, size: Int):
        self.off[slot] = Int64(self.nl)
        self.nl += max(size, 1)


trait GExec:
    """Where the stages run: the device (graph_dev.mojo) or the host column
    (graph_host.mojo). `alloc` replaces the arenas (the previous GA's
    pointers die with them)."""

    def alloc(mut self, lay: Lay) raises -> GA:
        ...

    def run(mut self, stage: Int, count: Int, g: GA) raises:
        ...

    def get_i(mut self, slot: Int, idx: Int) raises -> Int:
        ...

    def get_f(mut self, slot: Int, idx: Int) raises -> Float32:
        ...

    def get_is(mut self, slot: Int, count: Int) raises -> List[Int32]:
        ...

    def get_fs(mut self, slot: Int, count: Int) raises -> List[Float32]:
        ...

    def up_f(mut self, slot: Int, addr: Int, count: Int) raises:
        ...

    def up_i(mut self, slot: Int, addr: Int, count: Int) raises:
        ...

    def down_f(mut self, slot: Int, addr: Int, count: Int) raises:
        ...

    def down_i(mut self, slot: Int, addr: Int, count: Int) raises:
        ...


@always_inline
def _off(g: GA, slot: Int) -> Int:
    return Int(g.lay.unsafe_load(slot))


@always_inline
def _fs(g: GA, slot: Int) -> FP:
    return g.f.unsafe_offset(_off(g, slot)).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _is(g: GA, slot: Int) -> IP:
    return g.i.unsafe_offset(_off(g, slot)).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _ls(g: GA, slot: Int) -> LP:
    return g.l.unsafe_offset(_off(g, slot)).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _ain(g: GA) -> FP:
    return g.a.unsafe_origin_cast[MutAnyOrigin]()


# ------------------------------------------------------------------ stage ids
comptime GP_SCAN_PART = 0
comptime GP_SCAN_MID = 1
comptime GP_SCAN_FIN = 2
comptime GP_SORT_RUN_ST = 3
comptime GP_SORT_MERGE = 4
comptime GP_FPART = 5
comptime GP_FFIN = 6
comptime PR_ROWSUM = 7
comptime PR_COLCNT = 8
comptime PR_COLFILL = 9
comptime PR_DPART = 10
comptime PR_STEP = 11
comptime PR_APART = 12
comptime LV_ROWCNT = 13
comptime LV_FILL = 14
comptime LV_MROW = 15
comptime LV_DEG = 16
comptime LV_COL0 = 17
comptime LV_COLR = 18
comptime LV_ICZ = 19
comptime LV_UNCOL = 20
comptime LV_CKEY = 21
comptime LV_COFF = 22
comptime LV_COPYL = 23
comptime LV_SAVE = 24
comptime LV_MOVE = 25
comptime LV_APPLY = 26
comptime LV_TZERO = 27
comptime LV_QV = 28
comptime LV_RESTORE = 29
comptime LV_FLAGZ = 30
comptime LV_USED = 31
comptime LV_RENUM = 32
comptime LV_LAB = 33
comptime LV_EKEY = 34
comptime LV_HEAD = 35
comptime LV_AGG = 36
comptime LV_AIP = 37
comptime LV_COPYI = 38
comptime LV_TADD = 39
comptime LV_FLAGF = 40
comptime LV_CSRSRC = 41
comptime LV_CSRCHK = 42
comptime GP_FFIN2 = 43
comptime PR_UFILL = 44
comptime PR_CSR_ROW = 45
comptime PR_CSR_OFF = 46
comptime PR_CSR_FILL = 47
comptime PR_ADPART = 48
comptime GP_IZERO = 49
comptime LD_SZ1 = 50
comptime LD_IOTA = 51
comptime LD_COPYB = 52
comptime LD_KEEP = 53
comptime LD_RINIT = 54
comptime LD_REFINE = 55
comptime LD_RAPPLY = 56
comptime LD_PSAVE = 57
comptime LD_REFC = 58
comptime LD_PNEXT = 59
comptime LD_PCOPY = 60
comptime LD_LABP = 61
# lane sc-graph-1 (2026-11-28): the shared-nearest-neighbor graph and PAGA
comptime SN_KIP = 62
comptime SN_ROW = 63
comptime PG_LMAX = 64
comptime PG_EDGE = 65
comptime PG_ST_ES = 66
comptime PG_STAT = 67
comptime PG_FW = 68
comptime PG_ST_TREE = 69
comptime SR_SIZE = 70
comptime SR_KEY = 71
comptime SR_RANK = 72
comptime SR_APPLY = 73
# lane zero-cost-existing-1 (2026-11-28): Leiden's instantiations of the
# Louvain items that read the quality word (n7) or the seed word (n2).
# LV_DEG, LV_COLR, LV_MOVE and LV_QV are the release's bodies again; the
# Leiden drivers launch these ids instead, so only Leiden pays the reads.
comptime LD_DEG = 74
comptime LD_COLR = 75
comptime LD_MOVE = 76
comptime LD_QV = 77
# lane sc-cyto-2 (2026-11-29): PhenoGraph's Jaccard kNN graph and the
# min_cluster_size cut after the size relabel. After every older id, so the
# launch chains of `run` (graph_dev / graph_host) cost the older stages
# nothing.
comptime PH_SORT = 78
comptime PH_ROW = 79
comptime PH_CUTK = 80
comptime PH_CUT = 81
# lane spatial-3 (2026-11-29): the shared-neighbor merge with the cosine weight (spatial_neighbors'
# transform='cosine'), after every older id
comptime SN_ROW_COS = 82
# lane ref-gaps-3 (2026-11-29): leidenalg's SignificanceVertexPartition and SurpriseVertexPartition (the binary
# Kullback-Leibler qualities, module note "Leiden"): their own move, apply, quality and refinement items. After
# every older id (SN_ROW_COS included; merge-wave-12 moved them from 82..93 to 83..94), so the launch chains of
# `run` cost the older stages nothing; only the KL drivers launch them.
comptime LD_KMOVE = 83
comptime LD_KAPPLY = 84
comptime LD_KS2 = 85
comptime LD_KQV = 86
comptime LD_KGZ = 87
comptime LD_KMZ = 88
comptime LD_KMADD = 89
comptime LD_KS2ALL = 90
comptime LD_KRINIT = 91
comptime LD_KREFINE = 92
comptime LD_KRAPPLY = 93
comptime LD_KRS2 = 94
# fix-native-rest (2026-12-04): the Leiden move phase's communities split into connected parts (`_ld_split`, every
# quality), after every older id; only the Leiden drivers launch them
comptime LD_KCINIT = 95
comptime LD_KCPROP = 96
comptime LD_KCSET = 97
# A DIRECTED GRAPH (module note "Directed graphs"): PhenoGraph's directed Jaccard rows and its Gaussian kernel graph,
# the symmetrised form of an asymmetric adjacency (`_ldd_symmetrize`) and the items of Leiden's directed modularity.
# After every older id, so the launch chains of `run` cost the older stages nothing; only a fit that asks for a
# directed graph or the Gaussian kernel launches them.
comptime PH_ROW_DJ = 98
comptime PH_SORT_G = 99
comptime PH_TW_G = 100
comptime PH_ROW_G = 101
comptime LDD_ASRC = 102
comptime LDD_TOFF = 103
comptime LDD_TFILL = 104
comptime LDD_SROW = 105
comptime LDD_GCOPY = 106
comptime LDD_NODE = 107
comptime LDD_COPY2 = 108
comptime LDD_ACC = 109
comptime LDD_MOVE = 110
comptime LDD_APPLY = 111
comptime LDD_QV = 112
comptime LDD_REFINE = 113
comptime LDD_RAPPLY = 114
comptime GP_NST = 115

comptime SN_W_JACCARD = 0
"""`sn_row_item`'s weight: Seurat's Jaccard index s / (|N(t)| + |N(j)| - s)."""
comptime SN_W_COSINE = 1
"""`sn_row_item`'s weight: the cosine s / sqrt(|N(t)| |N(j)|) of two unit-weight rows (scikit-learn's
`cosine_similarity` of the rows of a 0 / 1 matrix)."""


# ------------------------------------------------------------------ generic stages
@always_inline
def _scan_part(t: Int, g: GA):
    """Integer exclusive scan, stage 1 of 3, one item per GP_SCAN_BLOCK
    block: n0 count, n4 the array (count + 1 entries), n5 the parts (blocks
    + 1): parts[t] = the block's sum."""
    var x = _is(g, g.n4)
    var lo = t * GP_SCAN_BLOCK
    var hi = min(lo + GP_SCAN_BLOCK, g.n0)
    var s = 0
    for k in range(lo, hi):
        s += Int(x.unsafe_load(k))
    _is(g, g.n5).unsafe_store(t, Int32(s))


@always_inline
def _scan_mid(t: Int, g: GA):
    """Stage 2 of 3, ONE item: the parts scanned exclusively in place, the
    total into x[count]. n1 the number of blocks."""
    var p = _is(g, g.n5)
    var run = 0
    for b in range(g.n1):
        var v = Int(p.unsafe_load(b))
        p.unsafe_store(b, Int32(run))
        run += v
    _is(g, g.n4).unsafe_store(g.n0, Int32(run))


@always_inline
def _scan_fin(t: Int, g: GA):
    """Stage 3 of 3, one item per block: the block's exclusive prefix."""
    var x = _is(g, g.n4)
    var run = Int(_is(g, g.n5).unsafe_load(t))
    var lo = t * GP_SCAN_BLOCK
    var hi = min(lo + GP_SCAN_BLOCK, g.n0)
    for k in range(lo, hi):
        var v = Int(x.unsafe_load(k))
        x.unsafe_store(k, Int32(run))
        run += v


@always_inline
def _sort_run(t: Int, g: GA):
    """Merge sort of UNIQUE int64 keys, pass 0, one item per GP_SORT_RUN
    keys: an insertion sort of the run in place. n0 count, n4 the keys."""
    var k = _ls(g, g.n4)
    var lo = t * GP_SORT_RUN
    var hi = min(lo + GP_SORT_RUN, g.n0)
    for a in range(lo + 1, hi):
        var v = k.unsafe_load(a)
        var b = a
        while b > lo and k.unsafe_load(b - 1) > v:
            k.unsafe_store(b, k.unsafe_load(b - 1))
            b -= 1
        k.unsafe_store(b, v)


@always_inline
def _sort_merge(t: Int, g: GA):
    """One merge pass, one item per key: n0 count, n1 the run width, n4 the
    source, n5 the destination. A key's place in the merged pair is its
    index in its run plus the number of the other run's keys below it (the
    keys are unique, so every key lands on its own place)."""
    var src = _ls(g, g.n4)
    var dst = _ls(g, g.n5)
    var w = g.n1
    var key = src.unsafe_load(t)
    var run = t // w
    var lo = run * w
    var plo: Int
    var phi: Int
    var base: Int
    if run % 2 == 0:
        plo = lo + w
        phi = min(plo + w, g.n0)
        base = lo
    else:
        plo = lo - w
        phi = lo
        base = plo
    if phi < plo:
        phi = plo
    var a = plo
    var b = phi
    while a < b:
        var mid = (a + b) // 2
        if src.unsafe_load(mid) < key:
            a = mid + 1
        else:
            b = mid
    dst.unsafe_store(base + (t - lo) + (a - plo), key)


@always_inline
def _fpart(t: Int, g: GA):
    """Blocked float fold, stage 1: n0 count, n4 the values, n5 the parts:
    block t ascending from zero."""
    var x = _fs(g, g.n4)
    var lo = t * GP_FOLD_BLOCK
    var hi = min(lo + GP_FOLD_BLOCK, g.n0)
    var acc = Float32(0)
    for k in range(lo, hi):
        acc = _add(acc, x.unsafe_load(k))
    _fs(g, g.n5).unsafe_store(t, acc)


@always_inline
def _ffin(t: Int, g: GA):
    """Blocked float fold, stage 2, ONE item: n1 parts in slot n5 folded
    ascending from zero into slot n6 at index n7."""
    var p = _fs(g, g.n5)
    var acc = Float32(0)
    for b in range(g.n1):
        acc = _add(acc, p.unsafe_load(b))
    _fs(g, g.n6).unsafe_store(g.n7, acc)


@always_inline
def _izero(t: Int, g: GA):
    """int32 slot n4's entry t = 0 (the arenas are not zeroed on the
    device: every flag word is cleared by a stage before its writers)."""
    _is(g, g.n4).unsafe_store(t, Int32(0))


@always_inline
def _ffin2(t: Int, g: GA):
    """Two blocked folds' stage 2 in ONE item (lane gap-graph): n1 parts of
    slot n5 into slot n6 at index n7, and n1 parts of slot n4 into slot n6
    at index n2; each folded ascending from zero exactly as `_ffin` does,
    so the two sums are `_ffin`'s bits with one launch fewer."""
    var pa = _fs(g, g.n5)
    var pb = _fs(g, g.n4)
    var acc_a = Float32(0)
    var acc_b = Float32(0)
    for b in range(g.n1):
        acc_a = _add(acc_a, pa.unsafe_load(b))
        acc_b = _add(acc_b, pb.unsafe_load(b))
    _fs(g, g.n6).unsafe_store(g.n7, acc_a)
    _fs(g, g.n6).unsafe_store(g.n2, acc_b)


# ------------------------------------------------------------------ PageRank
comptime P_CNT = 0
comptime P_PART = 1
comptime P_RS = 2
comptime P_DG = 3
comptime P_ROWS = 4
comptime P_VALS = 5
comptime P_XA = 6
comptime P_XB = 7
comptime P_P = 8
comptime P_DW = 9
comptime P_FP = 10
comptime P_SUM = 11
# the CSR entry's slots (lane gap-graph): the caller's lists, the row of
# every entry, the sort keys, the dangling partials, the check flags
comptime P_IP = 12
comptime P_IDX = 13
comptime P_W = 14
comptime P_SRC = 15
comptime P_KA = 16
comptime P_KB = 17
comptime P_DP = 18
comptime P_IC = 19
comptime P_NSLOT = 20


@always_inline
def _pr_ufill(t: Int, g: GA):
    """Slot n4's entry t = x0 (the uniform 1/n the caller used to fill on
    the host; lane gap-graph: one stage inside the op)."""
    _fs(g, g.n4).unsafe_store(t, g.x0)


@always_inline
def _pr_csr_row(t: Int, g: GA):
    """Row t of the caller's CSR (P_IP, P_IDX, P_W): the row of every entry
    into P_SRC, the (column, entry) sort key into P_KA (an explicit zero
    weight is not an edge: its key lies past every column), the row sum
    over its edges in entry order (1.0 each when n1, the unweighted graph;
    the dense sweep's ascending-column order when the row's columns are
    ascending, which the flag checks) and the dangling flag. n0 = n, n2 =
    nnz, n3 = 1 when the caller gave weights. IC[0] = 1 when a row's
    columns are not strictly ascending, IC[1] = 1 when a column is out of
    range (every writer stores 1)."""
    var n = g.n0
    var nnz = Int64(g.n2)
    var ip = _is(g, P_IP)
    var idx = _is(g, P_IDX)
    var w = _fs(g, P_W)
    var src = _is(g, P_SRC)
    var ka = _ls(g, P_KA)
    var ic = _is(g, P_IC)
    var s = Float32(0)
    var c = 0
    var prev = -1
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var j = Int(idx.unsafe_load(e))
        if j < 0 or j >= n:
            ic.unsafe_store(1, Int32(1))
            j = 0
        if j <= prev:
            ic.unsafe_store(0, Int32(1))
        prev = j
        var v = w.unsafe_load(e) if g.n3 != 0 else Float32(1)
        src.unsafe_store(e, Int32(t))
        if v != Float32(0):
            c += 1
            s = _add(s, Float32(1) if g.n1 != 0 else v)
            ka.unsafe_store(e, Int64(j) * nnz + Int64(e))
        else:
            ka.unsafe_store(e, Int64(n) * nnz + Int64(e))
    _fs(g, P_RS).unsafe_store(t, s)
    _is(g, P_DG).unsafe_store(t, Int32(1 if c == 0 else 0))


@always_inline
def _pr_csr_off(t: Int, g: GA):
    """Column t's first position among the sorted keys (slot n4, n2 keys):
    P_CNT as the column offsets; t = n gives the number of edges (the
    zero-weight entries sort past it). n0 = n."""
    _is(g, P_CNT).unsafe_store(t, Int32(_lower_bound(_ls(g, g.n4), 0, g.n2, Int64(t) * Int64(g.n2))))


@always_inline
def _pr_csr_fill(t: Int, g: GA):
    """Sorted position t (slot n4, n2 keys): its entry's row into P_ROWS and
    its row-normalized value into P_VALS (`_pr_colfill`'s quotient: the
    flushed value over the row sum, 1 for an all-zero sum). Within a column
    the keys ascend by entry index, and a CSR's entries ascend by row, so
    the rows ascend: the dense sweep's order. n1 the unweighted flag, n3
    the weights flag."""
    var nnz = Int64(g.n2)
    var key = _ls(g, g.n4).unsafe_load(t)
    if key // nnz >= Int64(g.n0):
        return
    var e = Int(key % nnz)
    var i = Int(_is(g, P_SRC).unsafe_load(e))
    var v = _fs(g, P_W).unsafe_load(e) if g.n3 != 0 else Float32(1)
    var s = _fs(g, P_RS).unsafe_load(i)
    if s == Float32(0):
        s = Float32(1)
    _is(g, P_ROWS).unsafe_store(t, Int32(i))
    # TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    _fs(g, P_VALS).unsafe_store(t, ftz(identical_div(ftz(Float32(1) if g.n1 != 0 else v), s)))


@always_inline
def _pr_rowsum(t: Int, g: GA):
    """Row t's sum over its nonzero cells ascending (1.0 each when n1, the
    unweighted graph) and its dangling flag. n0 = n."""
    var n = g.n0
    var s = Float32(0)
    var c = 0
    for j in range(n):
        var v = _ain(g).unsafe_load(t * n + j)
        if v != Float32(0):
            c += 1
            s = _add(s, Float32(1) if g.n1 != 0 else v)
    _fs(g, P_RS).unsafe_store(t, s)
    _is(g, P_DG).unsafe_store(t, Int32(1 if c == 0 else 0))


@always_inline
def _pr_colcnt(t: Int, g: GA):
    """Column t's nonzero cells counted (consecutive items read consecutive
    words of a row)."""
    var n = g.n0
    var c = 0
    for i in range(n):
        if _ain(g).unsafe_load(i * n + t) != Float32(0):
            c += 1
    _is(g, P_CNT).unsafe_store(t, Int32(c))


@always_inline
def _pr_colfill(t: Int, g: GA):
    """Column t's list from its offset: the rows of its nonzero cells
    ascending and the row-normalized values: the flushed quotient by the
    row sum (by 1 for an all-zero sum)."""
    var n = g.n0
    var rows = _is(g, P_ROWS)
    var vals = _fs(g, P_VALS)
    var rs = _fs(g, P_RS)
    var w = Int(_is(g, P_CNT).unsafe_load(t))
    for i in range(n):
        var v = _ain(g).unsafe_load(i * n + t)
        if v != Float32(0):
            var s = rs.unsafe_load(i)
            if s == Float32(0):
                s = Float32(1)
            rows.unsafe_store(w, Int32(i))
            # TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
            # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
            vals.unsafe_store(w, ftz(identical_div(ftz(Float32(1) if g.n1 != 0 else v), s)))
            w += 1


@always_inline
def _pr_dpart(t: Int, g: GA):
    """The dangling mass, block t: the dangling nodes' x (slot n4)
    ascending from zero into P_FP."""
    var x = _fs(g, g.n4)
    var dg = _is(g, P_DG)
    var lo = t * GP_FOLD_BLOCK
    var hi = min(lo + GP_FOLD_BLOCK, g.n0)
    var acc = Float32(0)
    for i in range(lo, hi):
        if Int(dg.unsafe_load(i)) != 0:
            acc = _add(acc, x.unsafe_load(i))
    _fs(g, P_FP).unsafe_store(t, acc)


@always_inline
def pr_step_csr(
    t: Int, indptr: IP, rows: IP, vals: FP, x: FP, p: FP, dw: FP, dsum: Float32, res: FP, alpha: Float32,
):
    """The PageRank step (DEVIATION 5216; networkx `_pagerank_scipy`) for
    node t over column t's nonzero cells ascending: the dense step's chain
    (x_neighbors/checks/oracles.mojo `o_pagerank_step`, held by
    x_neighbors/checks/graph_check.mojo) with its zero terms left out (a zero
    cell adds x * 0 = +0.0 to a +0.0-seeded chain; a denormal cell is
    flushed to 0 in the item, and its stored quotient is flushed here)."""
    var acc = Float32(0)
    var lo = Int(indptr.unsafe_load(t))
    var hi = Int(indptr.unsafe_load(t + 1))
    for e in range(lo, hi):
        acc = ftz(identical_mul_add(ftz(x.unsafe_load(Int(rows.unsafe_load(e)))), ftz(vals.unsafe_load(e)), acc))
    var pt = ftz(p.unsafe_load(t))
    var inner = ftz(identical_mul_add(dsum, ftz(dw.unsafe_load(t)), acc))
    var teleport = ftz(identical_mul(_sub(Float32(1), alpha), pt))
    res.unsafe_store(t, ftz(identical_mul_add(alpha, inner, teleport)))


@always_inline
def _pr_step(t: Int, g: GA):
    """One node of a step: x in slot n4, the next iterate into slot n5,
    alpha x0, the dangling mass from P_SUM[0]."""
    # TOMBSTONE: MOJOLEARN_C43_RESIDENT_NORMALIZATION (unmeasured opt-in arm: raw affinity graph with resident row normalization; non-owner sites) deleted 2026-11-15 by lane/expdel2-15-cluster; code recoverable at 35bdee28db.
    # Restore: git apply experiments/removed/MOJOLEARN_C43_RESIDENT_NORMALIZATION.expdel2-15-cluster.patch; record in docs/TOMBSTONES.md.
    pr_step_csr(t, _is(g, P_CNT), _is(g, P_ROWS), _fs(g, P_VALS), _fs(g, g.n4), _fs(g, P_P), _fs(g, P_DW),
                _fs(g, P_SUM).unsafe_load(0), _fs(g, g.n5), g.x0)


@always_inline
def _pr_apart(t: Int, g: GA):
    """sum |x' - x|, block t (x' slot n5, x slot n4) ascending from zero
    into P_FP (neural-pass141's `_absdiff_block(x', x)`)."""
    var a = _fs(g, g.n5)
    var b = _fs(g, g.n4)
    var lo = t * GP_FOLD_BLOCK
    var hi = min(lo + GP_FOLD_BLOCK, g.n0)
    var acc = Float32(0)
    for i in range(lo, hi):
        acc = _add(acc, abs(_sub(a.unsafe_load(i), b.unsafe_load(i))))
    _fs(g, P_FP).unsafe_store(t, acc)


@always_inline
def _pr_adpart(t: Int, g: GA):
    """`_pr_apart` and the NEXT step's `_pr_dpart` in one item (lane
    gap-graph): block t of sum |x' - x| into P_FP and block t of the
    dangling nodes' x' into P_DP, each ascending from zero over the same
    GP_FOLD_BLOCK partition, so both partials are the separate stages'
    bits with one launch fewer per iteration."""
    var a = _fs(g, g.n5)
    var b = _fs(g, g.n4)
    var dg = _is(g, P_DG)
    var lo = t * GP_FOLD_BLOCK
    var hi = min(lo + GP_FOLD_BLOCK, g.n0)
    var acc = Float32(0)
    var dacc = Float32(0)
    for i in range(lo, hi):
        var xn = a.unsafe_load(i)
        acc = _add(acc, abs(_sub(xn, b.unsafe_load(i))))
        if Int(dg.unsafe_load(i)) != 0:
            dacc = _add(dacc, xn)
    _fs(g, P_FP).unsafe_store(t, acc)
    _fs(g, P_DP).unsafe_store(t, dacc)


# ------------------------------------------------------------------ Louvain
# A graph is four consecutive slots: indptr (int32, nodes + 1), the source
# row of every entry, the column, the weight (rows ascending, each row's
# columns ascending, both directions of an undirected edge stored).
comptime L_G0 = 0
comptime L_GA = 4
comptime L_GB = 8
comptime L_PART = 12
comptime L_COMM = 13
comptime L_SAVE = 14
comptime L_COLOR = 15
comptime L_LAB = 16
comptime L_FLAG = 17
comptime L_SEGH = 18
comptime L_COFF = 19
comptime L_IC = 20
comptime L_DEG = 21
comptime L_TLO = 22
comptime L_THI = 23
comptime L_VQ = 24
comptime L_FP = 25
comptime L_FV = 26
comptime L_KA = 27
comptime L_KB = 28
comptime L_EK = 29
comptime L_ORD = 30
comptime L_SLO = 31
comptime L_SHI = 32
comptime L_PREV = 33
comptime L_REF = 34
comptime L_JOIN = 35
comptime L_RTLO = 36
comptime L_RTHI = 37
comptime L_RXLO = 38
comptime L_RXHI = 39
comptime L_RPREV = 40
comptime L_PSAVE = 41
comptime L_PNEXT = 42
comptime L_SZ = 43
comptime L_SZN = 44
comptime L_BEST = 45
comptime L_KIN = 46
comptime L_KUS = 47
comptime L_MLO = 48
comptime L_MHI = 49
comptime L_GLO = 50
comptime L_GHI = 51
comptime L_NSLOT = 52
"""L_TLO/L_THI: a community's fixed-point total as the low and high int32
words of an int64 (module note); L_SLO/L_SHI their copy at a sweep's
start; L_PREV a node's community before the colour's move.
Leiden only (Louvain allocates none of them): L_REF a node's refined
community, L_JOIN 1 once a node has merged into a refined community,
L_RTLO/L_RTHI a refined community's node-weight total and L_RXLO/L_RXHI
its fixed-point edge weight to the rest of its community (two-word int64,
as the totals), L_RPREV a node's refined community before the colour's
refinement move, L_PSAVE a node's renumbered community, L_PNEXT the
community of an aggregate node, L_SZ / L_SZN the node sizes (original
nodes held) of this level and the next, L_BEST the accepted labels of the
last iteration; int64 slots L_KIN (a node's fixed-point edge weight to the
rest of its community) and L_KUS (to the refined community it joined).
Significance and Surprise only (lane ref-gaps-3; allocated with Leiden's
slots, written only by the KL items): L_MLO/L_MHI a community's fixed-point
internal edge weight M_c (two-word int64, as the totals: each internal edge
once, a self-loop once), L_GLO/L_GHI four two-word int64 globals: [0] the
fixed-point internal weight of the whole partition, [1] twice its pair count
sum_c N_c (N_c - 1), [2] and [3] the same of the refined partition. The KL
items also use int64 scratch the other Leiden items leave free while they
run: L_KIN / L_KUS (a mover's fixed-point edge weight to its old / new
community, self-loop included), L_KA / L_KB (the sizes of those communities at
the colour's start; the sort-key slots, idle between the colouring and the
aggregation), and in the refinement L_RXLO/L_RXHI as the refined communities'
internal weight (the well-connectedness weights are not used there)."""
comptime LD_MOD = 0
comptime LD_CPM = 1
"""The quality word of every Leiden stage (GA.n7; 0 on every Louvain stage,
so Louvain is LD_MOD): modularity with resolution (leidenalg's
RBConfigurationVertexPartition, networkx's modularity) or the Constant
Potts Model (igraph `community_leiden(objective_function="CPM")`)."""
#: leidenalg's RBERVertexPartition (lane ref-gaps-1): never a stage's word;
#: `_ld_run` runs it as LD_CPM with the density-scaled resolution.
comptime LD_RBER = 2
#: leidenalg's SignificanceVertexPartition and SurpriseVertexPartition (lane ref-gaps-3; VertexPartition.py:465-625):
#: stage words of their own items (n7), node weights are sizes, no resolution.
comptime LD_SIG = 3
comptime LD_SUR = 4
comptime LD_KL_MAX_N = 1 << 26
"""Nodes at most for Significance and Surprise: every pair count N (N - 1)
(at most n^2) stays below 2^52, exact in double and in the Apple column's
software binary64 before its one rounding to float32 (a bound from the
integer widths, not from any dataset)."""
comptime LD_MAX_ITER = 100
"""Leiden iterations at most when n_iterations is negative ("until
stable": each accepted iteration must raise the quality)."""
# The int64 total's quantization: the shift s rides in GA.n6 of every
# Louvain stage. Degrees are scaled by 2^s and truncated to int64; the
# bound 2m * 2^s < 2^52 (`_lv_shift`) keeps every total exact in double.
comptime LV_SHIFT_BITS = 51
comptime LV_SHIFT_MAX = 60
# ---- a directed graph's slots (module note "Directed graphs"): numbered after Louvain's and Leiden's and laid out
# by `_ldd_layout` in a directed fit only (PAGA numbers its own slots from L_NSLOT too: its layouts are other fits').
comptime D_F = L_NSLOT
"""float32 n: a node's delta = k_out - k_in on the input graph (`ldd_sym_row_item`)."""
comptime D_0 = L_NSLOT + 1
comptime D_N = L_NSLOT + 3
comptime D_X = L_NSLOT + 5
comptime D_T = L_NSLOT + 7
comptime D_S = L_NSLOT + 9
comptime D_R = L_NSLOT + 11
comptime LDD_NSLOT = L_NSLOT + 13
"""D_0 .. D_R are PAIRS of int32 slots (the low word at the slot, the high word at the next): SIGNED fixed-point
two-word int64s at the totals' scale, read and written by `_lv_tot_s` / `_lv_tset_s` / `_lv_tadd_s`. D_0 the delta of
the input graph's nodes, D_N of this level's nodes, D_X of the next level's aggregate nodes (the integer sum of its
members'), D_T the communities' signed totals D = K_out - K_in, D_S their copy at a sweep's start, D_R the refined
communities' totals. Allocated only for Leiden's directed modularity."""
#: The word an operation takes for an asymmetric adjacency (`lv_drive_csr`, `ld_drive`, `ld_drive_csr`): refused (the
#: word every caller sent before it existed); served with the directed null model (Leiden only); served on the
#: symmetrised weights with the undirected null model.
comptime LD_ASYM_REFUSE = 0
comptime LD_ASYM_DIRECTED = 1
comptime LD_ASYM_SYMMETRISED = 2
#: Compile-time variants of the Leiden drivers (`_ld_iterate[KQ]` and what it calls), never a stage's quality word
#: (the stages of both read LD_MOD / LD_SIG in n7): the directed modularity (the LDD items beside the modularity
#: ones) and Significance of a directed graph (Significance's own launches on S / 2, the quality doubled).
comptime LD_DMOD = 6
comptime LD_SIGD = 7


@always_inline
def _gip(g: GA, b: Int) -> IP:
    return _is(g, b)


@always_inline
def _gsrc(g: GA, b: Int) -> IP:
    return _is(g, b + 1)


@always_inline
def _gcol(g: GA, b: Int) -> IP:
    return _is(g, b + 2)


@always_inline
def _gval(g: GA, b: Int) -> FP:
    return _fs(g, b + 3)


# ---- the fixed-point community totals (module note; every helper is pure
# integer and power-of-two float work, the same on every column)
@always_inline
def _pow2(e: Int) -> Float32:
    """2^e as a float32 built from its bits (e in [-126, 127]): exact."""
    return bitcast[DType.float32](UInt32(127 + e) << UInt32(23))


def _lv_shift(m: Float32) -> Int:
    """The quantization shift from m (each undirected edge's weight once;
    the degree sum over any level is 2m): the largest s with
    2m * 2^s < 2^(LV_SHIFT_BITS + 1), so every community total, a sum of
    truncated non-negative terms bounded by 2m * 2^s, is below 2^52 and
    exact in double; clamped to [0, LV_SHIFT_MAX]. A driver control value
    read from the same fold on both columns."""
    if not (m > Float32(0)):
        return 0
    var e = Int((bitcast[DType.uint32](m) >> UInt32(23)) & UInt32(0xFF)) - 127
    # 2m has exponent e + 1; 2m * 2^s < 2^(e + 2 + s) <= 2^(LV_SHIFT_BITS + 1)
    var s = LV_SHIFT_BITS - 1 - e
    if s < 0:
        s = 0
    if s > LV_SHIFT_MAX:
        s = LV_SHIFT_MAX
    return s


@always_inline
def _lv_dq(deg: Float32, g: GA) -> Int64:
    """Node degree -> fixed-point int64: deg * 2^s (exact: a power of two)
    truncated toward zero (fptosi, the same on every target)."""
    return identical_mul(ftz(deg), _pow2(g.n6)).cast[DType.int64]()


@always_inline
def _lv_tot_s(g: GA, slo: Int, shi: Int, c: Int) -> Int64:
    """Entry c of the two-word int64 held in int32 slots slo / shi."""
    var lo = _is(g, slo).unsafe_load(c).cast[DType.uint32]().cast[DType.uint64]()
    var hi = _is(g, shi).unsafe_load(c).cast[DType.int64]()
    return (hi << Int64(32)) | lo.cast[DType.int64]()


@always_inline
def _lv_tot(g: GA, c: Int) -> Int64:
    """Community c's total: the two int32 words as one int64."""
    return _lv_tot_s(g, L_TLO, L_THI, c)


@always_inline
def _lv_tset_s(g: GA, slo: Int, shi: Int, c: Int, v: Int64):
    """Entry c of the two-word int64 in slots slo / shi = v (one writer per c)."""
    _is(g, slo).unsafe_store(c, v.cast[DType.int32]())
    _is(g, shi).unsafe_store(c, (v >> Int64(32)).cast[DType.int32]())


@always_inline
def _lv_tset(g: GA, c: Int, v: Int64):
    """Community c's total = v (a plain store: one writer per c)."""
    _lv_tset_s(g, L_TLO, L_THI, c, v)


@always_inline
def _lv_tadd(g: GA, c: Int, d: Int64):
    """Community c's total += d with 32-bit integer atomics (Metal has no
    64-bit atomic add; NVIDIA and AMD run the same two-word form): the low
    word takes d's low word, its unsigned carry (the new low word wrapped
    below the old one) and d's high word go to the high word. Every step
    is modular addition, so the int64 after the launch is the exact sum
    whatever order the atomics land in: bit-identical across vendors and
    equal to the host column's sequential adds."""
    _lv_tadd_s(g, L_TLO, L_THI, c, d)


@always_inline
def _lv_tadd_s(g: GA, slo: Int, shi: Int, c: Int, d: Int64):
    """`_lv_tadd` on the two-word int64 in slots slo / shi (the same
    order-independent 32-bit atomics)."""
    var dlo = d.cast[DType.int32]()
    var dhi = (d >> Int64(32)).cast[DType.int32]()
    var old = Atomic[Int32].fetch_add(_is(g, slo).unsafe_offset(c), dlo)
    var new_lo = (old + dlo).cast[DType.uint32]()
    var carry = Int32(1) if new_lo < old.cast[DType.uint32]() else Int32(0)
    _ = Atomic[Int32].fetch_add(_is(g, shi).unsafe_offset(c), dhi + carry)


@always_inline
def _lv_totf(g: GA, c: Int) -> Float32:
    """Community c's total as the float32 the gain and the modularity read:
    the int64 (below 2^52, exact in double) rounded once to float32, times
    the exact 2^-s. Both conversions are IEEE round-to-nearest on every
    target (cvt.rn / v_cvt), so the float is a pure function of the
    integer. Apple column (lane metal-graph-fp64, 2026-10-09): Metal has
    no float64 (`air.convert.f.f64.s.i64` and `air.convert.f.f32.f.f64`
    fail the Metal IR verifier), so the same two conversions run on the
    software binary64 of core/soft_f64.mojo (integer instructions only):
    `sf64_from_int` is exact for |v| < 2^53 and `sf64_to_f32` is the
    round-to-nearest-even narrowing, hence the same float32 as the
    hardware path for every total `_lv_shift` admits (below 2^52). The
    two paths could differ only for |v| >= 2^53 (the hardware path rounds
    twice there), which no total reaches. NVIDIA, AMD and the host column
    keep the hardware conversions: this branch is comptime-false there."""
    return _lv_q2f(_lv_tot(g, c), g)


@always_inline
def _lv_q2f(q: Int64, g: GA) -> Float32:
    """A fixed-point int64 (below 2^52) as float32: `_lv_totf`'s two
    conversions and the exact 2^-s."""
    var v: Float32
    comptime if TARGET_COLUMN == COLUMN_APPLE:
        v = sf64_to_f32(sf64_from_int(Int(q)))
    else:
        v = q.cast[DType.float64]().cast[DType.float32]()
    return ftz(identical_mul(v, _pow2(-g.n6)))


@always_inline
def _lv_rowcnt(t: Int, g: GA):
    """Row t of the dense n0 x n0 input: its nonzero cells counted into
    G0's indptr; labels[t] = t."""
    var n = g.n0
    var c = 0
    for j in range(n):
        if _ain(g).unsafe_load(t * n + j) != Float32(0):
            c += 1
    _gip(g, L_G0).unsafe_store(t, Int32(c))
    _is(g, L_LAB).unsafe_store(t, Int32(t))


@always_inline
def _lv_fill(t: Int, g: GA):
    """Row t's nonzero cells, columns ascending, into G0 from its offset."""
    var n = g.n0
    var w = Int(_gip(g, L_G0).unsafe_load(t))
    var src = _gsrc(g, L_G0)
    var col = _gcol(g, L_G0)
    var val = _gval(g, L_G0)
    for j in range(n):
        var v = _ain(g).unsafe_load(t * n + j)
        if v != Float32(0):
            src.unsafe_store(w, Int32(t))
            col.unsafe_store(w, Int32(j))
            val.unsafe_store(w, v)
            w += 1


@always_inline
def _lv_mrow(t: Int, g: GA):
    """Row t's share of m (each undirected edge once, a self-loop once):
    its weights at columns >= t ascending from zero, into VQ. n3 graph."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var s = Float32(0)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        if Int(col.unsafe_load(e)) >= t:
            s = _add(s, val.unsafe_load(e))
    _fs(g, L_VQ).unsafe_store(t, s)


@always_inline
def _lv_deg_sum(t: Int, g: GA) -> Float32:
    """Node t's degree on graph n3: its row ascending, then its self-loop
    once more (networkx's degree)."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var dg = Float32(0)
    var self_w = Float32(0)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var wv = val.unsafe_load(e)
        dg = _add(dg, wv)
        if Int(col.unsafe_load(e)) == t:
            self_w = wv
    return _add(dg, self_w)


@always_inline
def _lv_deg[LD: Bool](t: Int, g: GA):
    """Node t's degree on graph n3 (its row ascending, then its self-loop
    once more, networkx's degree); when n1: its own community (comm = t,
    stot = the degree). LD (Leiden's instantiation, stage LD_DEG) with the
    CPM quality (n7 == LD_CPM): the node weight is its size (the original
    nodes it holds, slot SZ) instead of its degree. LD = False (Louvain's
    LV_DEG) is the release body: no quality word read (lane
    zero-cost-existing-1, 2026-11-28). Significance and Surprise (lane
    ref-gaps-3, n7 LD_SIG / LD_SUR) weigh nodes by size too: the test is
    "not modularity", one compare as before."""
    var dg: Float32
    comptime if LD:
        if g.n7 != LD_MOD:
            dg = Float32(Int(_is(g, L_SZ).unsafe_load(t)))
        else:
            dg = _lv_deg_sum(t, g)
    else:
        dg = _lv_deg_sum(t, g)
    _fs(g, L_DEG).unsafe_store(t, dg)
    if g.n1 != 0:
        _is(g, L_COMM).unsafe_store(t, Int32(t))
        _lv_tset(g, t, _lv_dq(dg, g))


@always_inline
def _prio(u: Int) -> UInt32:
    """The colouring's fixed priority of node u (an integer hash): Louvain's
    priority, the release body."""
    var x = UInt32(u)
    x ^= x >> 16
    x *= UInt32(0x7FEB352D)
    x ^= x >> 15
    x *= UInt32(0x846CA68B)
    x ^= x >> 16
    return x


@always_inline
def _prio_mix(u: Int, mix: Int) -> UInt32:
    """`_prio` under the seed word `mix` (Leiden's `random_state` gives a
    different fixed colouring; `_prio_mix(u, 0)` = `_prio(u)`, so seed 0 is
    Louvain's colouring)."""
    return _prio(Int(UInt32(u) ^ UInt32(mix & 0xFFFFFFFF)))


@always_inline
def _beats(v: Int, u: Int) -> Bool:
    var pv = _prio(v)
    var pu = _prio(u)
    return pv > pu or (pv == pu and v > u)


@always_inline
def _beats_mix(v: Int, u: Int, mix: Int) -> Bool:
    var pv = _prio_mix(v, mix)
    var pu = _prio_mix(u, mix)
    return pv > pu or (pv == pu and v > u)


@always_inline
def _lv_col0(t: Int, g: GA):
    _is(g, L_COLOR).unsafe_store(t, Int32(-1))


@always_inline
def _lv_colr[LD: Bool](t: Int, g: GA):
    """Colouring round n1 on graph n3: an uncoloured node whose priority
    beats every neighbour uncoloured at the round's start takes colour n1.
    A neighbour coloured in this same round reads as uncoloured (its colour
    is n1), so the decision is the same whichever value is seen. LD
    (Leiden's LD_COLR): n2 the seed word of `_prio_mix`; LD = False
    (Louvain's LV_COLR) is the release body, `_prio` with no seed word."""
    var color = _is(g, L_COLOR)
    if Int(color.unsafe_load(t)) != -1:
        return
    var r = g.n1
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var v = Int(col.unsafe_load(e))
        if v == t:
            continue
        var cv = Int(color.unsafe_load(v))
        comptime if LD:
            if (cv == -1 or cv == r) and _beats_mix(v, t, g.n2):
                return
        else:
            if (cv == -1 or cv == r) and _beats(v, t):
                return
    color.unsafe_store(t, Int32(r))


@always_inline
def _lv_icz(t: Int, g: GA):
    _is(g, L_IC).unsafe_store(g.n1, Int32(0))


@always_inline
def _lv_uncol(t: Int, g: GA):
    """IC[1] = 1 when node t is uncoloured (every writer stores 1)."""
    if Int(_is(g, L_COLOR).unsafe_load(t)) == -1:
        _is(g, L_IC).unsafe_store(1, Int32(1))


@always_inline
def _lv_ckey(t: Int, g: GA):
    """The key (colour, node) of node t into KA. n0 nodes."""
    _ls(g, L_KA).unsafe_store(t, Int64(_is(g, L_COLOR).unsafe_load(t)) * Int64(g.n0) + Int64(t))


@always_inline
def _lower_bound(k: LP, lo: Int, hi: Int, key: Int64) -> Int:
    var a = lo
    var b = hi
    while a < b:
        var mid = (a + b) // 2
        if k.unsafe_load(mid) < key:
            a = mid + 1
        else:
            b = mid
    return a


@always_inline
def _lv_coff(t: Int, g: GA):
    """Colour t's first position among the sorted keys (slot n4, n0 nodes)."""
    _is(g, L_COFF).unsafe_store(t, Int32(_lower_bound(_ls(g, g.n4), 0, g.n0, Int64(t) * Int64(g.n0))))


@always_inline
def _lv_copyl(t: Int, g: GA):
    _ls(g, L_ORD).unsafe_store(t, _ls(g, g.n4).unsafe_load(t))


@always_inline
def _lv_save(t: Int, g: GA):
    _is(g, L_SAVE).unsafe_store(t, _is(g, L_COMM).unsafe_load(t))
    _is(g, L_SLO).unsafe_store(t, _is(g, L_TLO).unsafe_load(t))
    _is(g, L_SHI).unsafe_store(t, _is(g, L_THI).unsafe_load(t))


@always_inline
def _lv_restore(t: Int, g: GA):
    _is(g, L_COMM).unsafe_store(t, _is(g, L_SAVE).unsafe_load(t))
    _is(g, L_TLO).unsafe_store(t, _is(g, L_SLO).unsafe_load(t))
    _is(g, L_THI).unsafe_store(t, _is(g, L_SHI).unsafe_load(t))


@always_inline
def _heap_sift(k: LP, lo: Int, start: Int, end: Int):
    var root = start
    while True:
        var child = 2 * root + 1
        if child >= end:
            return
        if child + 1 < end and k.unsafe_load(lo + child) < k.unsafe_load(lo + child + 1):
            child += 1
        if k.unsafe_load(lo + root) < k.unsafe_load(lo + child):
            var tmp = k.unsafe_load(lo + root)
            k.unsafe_store(lo + root, k.unsafe_load(lo + child))
            k.unsafe_store(lo + child, tmp)
            root = child
        else:
            return


@always_inline
def _heap_sort(k: LP, lo: Int, cnt: Int):
    """k[lo .. lo + cnt) ascending (in-thread heap sort)."""
    var s = cnt // 2 - 1
    while s >= 0:
        _heap_sift(k, lo, s, cnt)
        s -= 1
    var end = cnt - 1
    while end > 0:
        var tmp = k.unsafe_load(lo)
        k.unsafe_store(lo, k.unsafe_load(lo + end))
        k.unsafe_store(lo + end, tmp)
        _heap_sift(k, lo, 0, end)
        end -= 1


@always_inline
def lv_move_item[LD: Bool, DIR: Bool = False](t: Int, g: GA):
    """DIR (Leiden's LDD_MOVE, the directed modularity; module note "Directed graphs"): the graph is the symmetrised
    form of a directed one and the gain takes the term in the signed totals, + res * D_c * delta_u / (2 m^2) (D of the
    node's own community without the node); DIR = False is every other instantiation's body, statement for statement.

    One node of the current colour moves (networkx `_one_level`'s step
    for one node): n0 nodes, n1 the colour's first position in ORD, n3 the
    graph, x0 the resolution; m in FV[0]. Its neighbours' (community,
    column) keys are heap-sorted in its own edge range of EK, so each
    community's k_i,in is its edges folded in ascending column order and
    the candidates come in ascending community id; a strictly larger gain
    moves (equal gains: the smallest id; no gain: stay). The community
    totals are the colour's start values (the colour's other movers are
    not neighbours, so k_i,in is exact; the totals change only in the
    apply stage after the colour). Writes comm[u] and prev[u] (the
    community before the move) only; IC[0] = 1 on a move."""
    var nn = g.n0
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(nn))
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var comm = _is(g, L_COMM)
    var ek = _ls(g, L_EK)
    var cu = Int(comm.unsafe_load(u))
    _is(g, L_PREV).unsafe_store(u, Int32(cu))
    var lo = Int(ip.unsafe_load(u))
    var d = Int(ip.unsafe_load(u + 1)) - lo
    var cnt = 0
    for j in range(d):
        var v = Int(col.unsafe_load(lo + j))
        if v != u and val.unsafe_load(lo + j) != Float32(0):
            ek.unsafe_store(lo + cnt, Int64(comm.unsafe_load(v)) * Int64(d) + Int64(j))
            cnt += 1
    if cnt == 0:
        return
    _heap_sort(ek, lo, cnt)
    var m = _fs(g, L_FV).unsafe_load(0)
    var res = g.x0
    # the gain's null-model denominator: 2m^2 for modularity; m for CPM
    # (LD, Leiden's LD_MOVE, with n7 == LD_CPM: gain = (k_i,c - res * n_i
    # * N_c) / m, igraph's CPM). LD = False (Louvain's LV_MOVE): the
    # release's 2m^2, no quality word read.
    var two_m2: Float32
    comptime if LD:
        two_m2 = _ld_denominator(m, g)
    else:
        two_m2 = ftz(identical_mul(Float32(2), ftz(identical_mul(m, m))))
    var du = _fs(g, L_DEG).unsafe_load(u)
    var stot_cu = _sub(_lv_totf(g, cu), du)
    # DIR: the node's delta and its own community's signed total without it, once per mover (the two words are
    # written and never read in every other instantiation: no load, no arithmetic)
    var dlt = Float32(0)
    var dtot_cu = Float32(0)
    comptime if DIR:
        dlt = _ldd_tot(g, D_N, u)
        dtot_cu = _sub(_ldd_tot(g, D_T, cu), dlt)
    # k_i,in of u's own community
    var kcu = Float32(0)
    var d64 = Int64(d)
    for r in range(cnt):
        var key = ek.unsafe_load(lo + r)
        if key // d64 == Int64(cu):
            kcu = _add(kcu, val.unsafe_load(lo + Int(key % d64)))
    var remove_cost = _add(
        -ftz(identical_div(kcu, m)),
        ftz(identical_div(ftz(identical_mul(res, ftz(identical_mul(stot_cu, du)))), two_m2)),
    )
    comptime if DIR:
        remove_cost = _sub(remove_cost, _ldd_null(dtot_cu, dlt, res, two_m2))
    var best = cu
    var best_gain = Float32(0)
    var r = 0
    while r < cnt:
        var c = Int(ek.unsafe_load(lo + r) // d64)
        var kc = Float32(0)
        while r < cnt and ek.unsafe_load(lo + r) // d64 == Int64(c):
            kc = _add(kc, val.unsafe_load(lo + Int(ek.unsafe_load(lo + r) % d64)))
            r += 1
        if kc == Float32(0):
            continue
        var sc = stot_cu if c == cu else _lv_totf(g, c)
        var gain = _sub(
            _add(remove_cost, ftz(identical_div(kc, m))),
            ftz(identical_div(ftz(identical_mul(res, ftz(identical_mul(sc, du)))), two_m2)),
        )
        comptime if DIR:
            gain = _add(gain, _ldd_null(dtot_cu if c == cu else _ldd_tot(g, D_T, c), dlt, res, two_m2))
        if gain > best_gain:
            best_gain = gain
            best = c
    if best != cu:
        comm.unsafe_store(u, Int32(best))
        _is(g, L_IC).unsafe_store(0, Int32(1))


@always_inline
def _lv_apply(t: Int, g: GA):
    """The totals after a colour's moves (one item per node of the colour,
    n1 its first position in ORD, as `lv_move_item`): a mover adds its
    quantized degree to its new community and takes it from its old one
    (`_lv_tadd`, order-independent integer atomics: two movers into one
    community land the same int64 whichever adds first). A node that
    stayed writes nothing."""
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var cu = Int(_is(g, L_COMM).unsafe_load(u))
    var pu = Int(_is(g, L_PREV).unsafe_load(u))
    if cu == pu:
        return
    var dq = _lv_dq(_fs(g, L_DEG).unsafe_load(u), g)
    _lv_tadd(g, cu, dq)
    _lv_tadd(g, pu, -dq)


@always_inline
def _lv_tzero(t: Int, g: GA):
    """Community t's total = 0."""
    _lv_tset(g, t, Int64(0))


@always_inline
def _lv_tadd_item(t: Int, g: GA):
    """Node t's quantized degree added to its community's total (every
    node, integer atomics after `_lv_tzero`): the totals of an arbitrary
    partition, order-independent."""
    _lv_tadd(g, Int(_is(g, L_COMM).unsafe_load(t)), _lv_dq(_fs(g, L_DEG).unsafe_load(t), g))


@always_inline
def _lv_flagf(t: Int, g: GA):
    """FV[2] = IC[0] as a float (ONE item): the sweep's move flag rides
    with the modularity in one read."""
    _fs(g, L_FV).unsafe_store(2, Float32(1) if Int(_is(g, L_IC).unsafe_load(0)) != 0 else Float32(0))


@always_inline
def _lv_csrsrc(t: Int, g: GA):
    """Row t of the caller's CSR, already in G0's indptr and column slots:
    the row of every entry into the source slot, 1.0 into the weight slot
    when n1 (no weights given); labels[t] = t. A column out of range sets
    IC[3] = 1 (every writer stores 1) and is clamped so the check stage
    can run."""
    var ip = _gip(g, L_G0)
    var col = _gcol(g, L_G0)
    var src = _gsrc(g, L_G0)
    var val = _gval(g, L_G0)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var j = Int(col.unsafe_load(e))
        if j < 0 or j >= g.n0:
            _is(g, L_IC).unsafe_store(3, Int32(1))
            col.unsafe_store(e, Int32(0))
        src.unsafe_store(e, Int32(t))
        if g.n1 != 0:
            val.unsafe_store(e, Float32(1))
    _is(g, L_LAB).unsafe_store(t, Int32(t))


@always_inline
def _lv_csrchk(t: Int, g: GA):
    """Row t of G0 checked on the device (no Python pass): IC[4] = 1 when
    its columns are not strictly ascending (the dense sweep's order, which
    the move and the aggregation keys assume), IC[5] = 1 when an entry
    (t, v, w) has no mirror (v, t, w) in row v (the graph is directed or
    the weights differ: `graph_symmetry`'s test on the lists), IC[6] = 1
    when the row has a nonzero weight (the no-edge test). Every writer
    stores 1; the driver reads the words once."""
    var ip = _gip(g, L_G0)
    var col = _gcol(g, L_G0)
    var val = _gval(g, L_G0)
    var ic = _is(g, L_IC)
    var prev = -1
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var v = Int(col.unsafe_load(e))
        var w = val.unsafe_load(e)
        if v <= prev:
            ic.unsafe_store(4, Int32(1))
        prev = v
        if w != Float32(0):
            ic.unsafe_store(6, Int32(1))
        # the mirror: a binary search of row v for column t (rows ascending)
        var a = Int(ip.unsafe_load(v))
        var b = Int(ip.unsafe_load(v + 1))
        while a < b:
            var mid = (a + b) // 2
            if Int(col.unsafe_load(mid)) < t:
                a = mid + 1
            else:
                b = mid
        if a >= Int(ip.unsafe_load(v + 1)) or Int(col.unsafe_load(a)) != t or val.unsafe_load(a) != w:
            ic.unsafe_store(5, Int32(1))


@always_inline
def _lv_qv[LD: Bool, DIR: Bool = False](t: Int, g: GA):
    """Index t's modularity term on graph n3 (x0 the resolution, m in
    FV[0]): node t's weight inside its community (its self-loop once, its
    edges to larger ids in its community, ascending) over m, minus the
    resolution times community t's (stot / 2m)^2. Their blocked fold is the
    modularity. LD (Leiden's LD_QV) reads the quality word n7 for CPM;
    LD = False (Louvain's LV_QV) is the release body. DIR (Leiden's LDD_QV,
    module note "Directed graphs"): plus the resolution times community t's
    (D / 2m)^2, the directed modularity on the symmetrised graph."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var comm = _is(g, L_COMM)
    var cu = Int(comm.unsafe_load(t))
    var inner = Float32(0)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var v = Int(col.unsafe_load(e))
        if v == t or (v > t and Int(comm.unsafe_load(v)) == cu):
            inner = _add(inner, val.unsafe_load(e))
    var m = _fs(g, L_FV).unsafe_load(0)
    var two_m = ftz(identical_mul(Float32(2), m))
    var lc = ftz(identical_div(inner, m))
    comptime if LD:
        if g.n7 == LD_CPM:
            # CPM (igraph's `community_leiden` quality): e_c / m - res * N_c^2 / (2m)
            var nc = _lv_totf(g, t)
            var pen = ftz(identical_div(ftz(identical_mul(nc, nc)), two_m))
            _fs(g, L_VQ).unsafe_store(t, _sub(lc, ftz(identical_mul(g.x0, pen))))
            return
    var fr = ftz(identical_div(_lv_totf(g, t), two_m))
    comptime if DIR:
        var dr = ftz(identical_div(_ldd_tot(g, D_T, t), two_m))
        _fs(g, L_VQ).unsafe_store(t, _add(_sub(lc, ftz(identical_mul(g.x0, ftz(identical_mul(fr, fr))))),
                                          ftz(identical_mul(g.x0, ftz(identical_mul(dr, dr))))))
    else:
        _fs(g, L_VQ).unsafe_store(t, _sub(lc, ftz(identical_mul(g.x0, ftz(identical_mul(fr, fr))))))


@always_inline
def _lv_flagz(t: Int, g: GA):
    _is(g, L_FLAG).unsafe_store(t, Int32(0))


@always_inline
def _lv_used(t: Int, g: GA):
    """FLAG[comm[t]] = 1 (every writer stores 1)."""
    _is(g, L_FLAG).unsafe_store(Int(_is(g, L_COMM).unsafe_load(t)), Int32(1))


@always_inline
def _lv_renum(t: Int, g: GA):
    """comm[t] -> its community's rank among the used ids (FLAG scanned)."""
    var comm = _is(g, L_COMM)
    comm.unsafe_store(t, _is(g, L_FLAG).unsafe_load(Int(comm.unsafe_load(t))))


@always_inline
def _lv_lab(t: Int, g: GA):
    """Original node t's label through this level's communities."""
    var lab = _is(g, L_LAB)
    lab.unsafe_store(t, _is(g, L_COMM).unsafe_load(Int(lab.unsafe_load(t))))


@always_inline
def _lv_ekey(t: Int, g: GA):
    """Aggregation key of entry t of graph n3 (n0 entries, n1 communities):
    (comm[u] * n1 + comm[v]) * n0 + t, an entry inside a community only from
    its u <= v direction (each internal edge once, a self-loop once); the
    other entries (and zero weights) get keys past every pair."""
    var nnz = g.n0
    var nc = g.n1
    var u = Int(_gsrc(g, g.n3).unsafe_load(t))
    var v = Int(_gcol(g, g.n3).unsafe_load(t))
    var comm = _is(g, L_COMM)
    var cu = Int(comm.unsafe_load(u))
    var cv = Int(comm.unsafe_load(v))
    var keep = (cu != cv or u <= v) and _gval(g, g.n3).unsafe_load(t) != Float32(0)
    # int64 throughout: the key exceeds 2^31 (Int is narrower on some GPUs)
    var pk = Int64(cu) * Int64(nc) + Int64(cv) if keep else Int64(nc) * Int64(nc)
    _ls(g, L_KA).unsafe_store(t, pk * Int64(nnz) + Int64(t))


@always_inline
def _ehead(k: LP, t: Int, nnz: Int, nc: Int) -> Bool:
    var pk = k.unsafe_load(t) // Int64(nnz)
    if pk >= Int64(nc) * Int64(nc):
        return False
    return t == 0 or k.unsafe_load(t - 1) // Int64(nnz) != pk


@always_inline
def _lv_head(t: Int, g: GA):
    """SEGH[t] = 1 at the first sorted key (slot n4) of a community pair."""
    _is(g, L_SEGH).unsafe_store(t, Int32(1 if _ehead(_ls(g, g.n4), t, g.n0, g.n1) else 0))


@always_inline
def _lv_agg(t: Int, g: GA):
    """At a pair's first sorted key: the pair's weights folded in ascending
    entry order into entry SEGH[t] (scanned) of graph n5: row c, column d."""
    var nnz = g.n0
    var nc = g.n1
    var k = _ls(g, g.n4)
    if not _ehead(k, t, nnz, nc):
        return
    var pk = k.unsafe_load(t) // Int64(nnz)
    var val = _gval(g, g.n3)
    var w = Float32(0)
    var r = t
    while r < nnz and k.unsafe_load(r) // Int64(nnz) == pk:
        w = _add(w, val.unsafe_load(Int(k.unsafe_load(r) % Int64(nnz))))
        r += 1
    var s = Int(_is(g, L_SEGH).unsafe_load(t))
    _gsrc(g, g.n5).unsafe_store(s, Int32(pk // Int64(nc)))
    _gcol(g, g.n5).unsafe_store(s, Int32(pk % Int64(nc)))
    _gval(g, g.n5).unsafe_store(s, w)


@always_inline
def _lv_aip(t: Int, g: GA):
    """Graph n5's indptr[t]: the first of its n2 entries whose row is >= t."""
    var src = _gsrc(g, g.n5)
    var a = 0
    var b = g.n2
    while a < b:
        var mid = (a + b) // 2
        if Int(src.unsafe_load(mid)) < t:
            a = mid + 1
        else:
            b = mid
    _gip(g, g.n5).unsafe_store(t, Int32(a))


@always_inline
def _lv_copyi(t: Int, g: GA):
    """comm[t] = labels[t] (the final modularity on the input graph)."""
    _is(g, L_COMM).unsafe_store(t, _is(g, L_LAB).unsafe_load(t))


# ------------------------------------------------------------------ Leiden
# Traag, Waltman & van Eck 2019 (module note "Leiden"): local moving (the
# Louvain items above), REFINEMENT (the items below) and aggregation on the
# refined partition with each aggregate node starting in its community.
@always_inline
def _ld_denominator(m: Float32, g: GA) -> Float32:
    """The null-model denominator of a gain: 2m^2 (modularity) or m (CPM)."""
    if g.n7 == LD_CPM:
        return m
    return ftz(identical_mul(Float32(2), ftz(identical_mul(m, m))))


@always_inline
def _ld_wc_rhs(w: Float32, wc: Float32, m: Float32, g: GA) -> Float32:
    """The well-connectedness bound of a set of node weight w inside a
    community of weight wc: res * w * (wc - w), over 2m for modularity
    (Traag et al. 2019, Algorithm A.2 `RefinePartition`)."""
    var r = ftz(identical_mul(g.x0, ftz(identical_mul(w, _sub(wc, w)))))
    if g.n7 == LD_CPM:
        return r
    return ftz(identical_div(r, ftz(identical_mul(Float32(2), m))))


@always_inline
def _ld_sz1(t: Int, g: GA):
    """Node t's size = 1 (the original graph)."""
    _is(g, L_SZ).unsafe_store(t, Int32(1))


@always_inline
def _ld_iota(t: Int, g: GA):
    """labels[t] = t (an iteration starts on the original nodes)."""
    _is(g, L_LAB).unsafe_store(t, Int32(t))


@always_inline
def _ld_copyb(t: Int, g: GA):
    """comm[t] = the accepted labels (an iteration starts from them)."""
    _is(g, L_COMM).unsafe_store(t, _is(g, L_BEST).unsafe_load(t))


@always_inline
def _ld_keep(t: Int, g: GA):
    """The accepted labels = this iteration's labels."""
    _is(g, L_BEST).unsafe_store(t, _is(g, L_LAB).unsafe_load(t))


@always_inline
def _ld_rinit(t: Int, g: GA):
    """The refinement's start for node t of graph n3 (after local moving,
    the totals current): a singleton refined community (ref = t, its node
    weight's fixed-point total, not joined) and its fixed-point edge weight
    to the rest of its community, ascending over its row, into KIN and as
    the singleton's external weight."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var comm = _is(g, L_COMM)
    var cu = Int(comm.unsafe_load(t))
    var kin = Int64(0)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var v = Int(col.unsafe_load(e))
        var w = val.unsafe_load(e)
        if v != t and w != Float32(0) and Int(comm.unsafe_load(v)) == cu:
            kin += _lv_dq(w, g)
    _is(g, L_REF).unsafe_store(t, Int32(t))
    _is(g, L_JOIN).unsafe_store(t, Int32(0))
    _ls(g, L_KIN).unsafe_store(t, kin)
    _ls(g, L_KUS).unsafe_store(t, Int64(0))
    _lv_tset_s(g, L_RTLO, L_RTHI, t, _lv_dq(_fs(g, L_DEG).unsafe_load(t), g))
    _lv_tset_s(g, L_RXLO, L_RXHI, t, kin)


@always_inline
def ld_refine_item[DIR: Bool = False](t: Int, g: GA):
    """DIR (LDD_REFINE, the directed modularity; module note "Directed graphs"): both well-connectedness bounds and
    the gain take their term in the signed totals (`_ldd_wc`, `_ldd_null`; D_R the refined communities'); DIR = False
    is the body as it was, statement for statement.

    One node of the current colour in the refinement (`lv_move_item`'s
    arguments: n0 nodes, n1 the colour's first position in ORD, n3 the
    graph, x0 the resolution, n7 the quality; m in FV[0]). A node that is
    still a singleton (ref = itself, nobody joined it) and well connected
    to its community C (KIN >= `_ld_wc_rhs`) merges into the refined
    community S inside C of the largest gain k_u,S / m - res * W_S * w_u /
    denominator among those that are themselves well connected (their
    external weight >= `_ld_wc_rhs(W_S, W_C)`); only a strictly positive
    gain merges, equal gains go to the smallest refined id. Candidates are
    its neighbours' refined communities in C, heap-sorted (refined id,
    column) keys in its own edge range of EK, each k_u,S folded in ascending
    column order (and as the fixed-point sum KUS for the apply stage).
    No two nodes of one colour are adjacent, so a mover's candidates hold
    no mover of the colour (a singleton {x} is a candidate only of x's
    neighbours) and the refined totals read are the colour's start values.
    Writes ref[u], RPREV[u], KUS[u] and JOIN[S] = 1 (every writer stores
    1; no item of the launch reads JOIN[S]: S holds a node of another
    colour, or was already joined)."""
    var nn = g.n0
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(nn))
    var refd = _is(g, L_REF)
    var ru = Int(refd.unsafe_load(u))
    _is(g, L_RPREV).unsafe_store(u, Int32(ru))
    if ru != u or Int(_is(g, L_JOIN).unsafe_load(u)) != 0:
        return
    var m = _fs(g, L_FV).unsafe_load(0)
    var comm = _is(g, L_COMM)
    var cu = Int(comm.unsafe_load(u))
    var wcu = _lv_totf(g, cu)
    var du = _fs(g, L_DEG).unsafe_load(u)
    # DIR: the node's delta, its community's signed total and a candidate's (written and never read otherwise)
    var dlt = Float32(0)
    var dcu = Float32(0)
    var ds = Float32(0)
    comptime if DIR:
        dlt = _ldd_tot(g, D_N, u)
        dcu = _ldd_tot(g, D_T, cu)
        if not (_lv_q2f(_ls(g, L_KIN).unsafe_load(u), g) >= _sub(_ld_wc_rhs(du, wcu, m, g), _ldd_wc(dlt, dcu, m, g))):
            return
    else:
        if not (_lv_q2f(_ls(g, L_KIN).unsafe_load(u), g) >= _ld_wc_rhs(du, wcu, m, g)):
            return
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var ek = _ls(g, L_EK)
    var lo = Int(ip.unsafe_load(u))
    var d = Int(ip.unsafe_load(u + 1)) - lo
    var cnt = 0
    for j in range(d):
        var v = Int(col.unsafe_load(lo + j))
        if v != u and val.unsafe_load(lo + j) != Float32(0) and Int(comm.unsafe_load(v)) == cu:
            ek.unsafe_store(lo + cnt, Int64(refd.unsafe_load(v)) * Int64(d) + Int64(j))
            cnt += 1
    if cnt == 0:
        return
    _heap_sort(ek, lo, cnt)
    var den = _ld_denominator(m, g)
    var d64 = Int64(d)
    var best = u
    var best_gain = Float32(0)
    var best_q = Int64(0)
    var r = 0
    while r < cnt:
        var c = Int(ek.unsafe_load(lo + r) // d64)
        var kc = Float32(0)
        var kq = Int64(0)
        while r < cnt and ek.unsafe_load(lo + r) // d64 == Int64(c):
            var w = val.unsafe_load(lo + Int(ek.unsafe_load(lo + r) % d64))
            kc = _add(kc, w)
            kq += _lv_dq(w, g)
            r += 1
        var ws = _lv_q2f(_lv_tot_s(g, L_RTLO, L_RTHI, c), g)
        comptime if DIR:
            ds = _ldd_tot(g, D_R, c)
            if not (_lv_q2f(_lv_tot_s(g, L_RXLO, L_RXHI, c), g)
                    >= _sub(_ld_wc_rhs(ws, wcu, m, g), _ldd_wc(ds, dcu, m, g))):
                continue
        else:
            if not (_lv_q2f(_lv_tot_s(g, L_RXLO, L_RXHI, c), g) >= _ld_wc_rhs(ws, wcu, m, g)):
                continue
        var gain = _sub(
            ftz(identical_div(kc, m)),
            ftz(identical_div(ftz(identical_mul(g.x0, ftz(identical_mul(ws, du)))), den)),
        )
        comptime if DIR:
            gain = _add(gain, _ldd_null(ds, dlt, g.x0, den))
        if gain > best_gain:
            best_gain = gain
            best = c
            best_q = kq
    if best != u:
        refd.unsafe_store(u, Int32(best))
        _ls(g, L_KUS).unsafe_store(u, best_q)
        _is(g, L_JOIN).unsafe_store(best, Int32(1))


@always_inline
def _ld_rapply(t: Int, g: GA):
    """The refined totals after a colour's merges (one item per node of the
    colour, as `ld_refine_item`): a node that merged into S adds its node
    weight to S's total and KIN - 2 KUS to S's external weight (its edges
    to S turn internal), with `_lv_tadd_s`'s order-independent atomics."""
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var s = Int(_is(g, L_REF).unsafe_load(u))
    if s == Int(_is(g, L_RPREV).unsafe_load(u)):
        return
    _lv_tadd_s(g, L_RTLO, L_RTHI, s, _lv_dq(_fs(g, L_DEG).unsafe_load(u), g))
    _lv_tadd_s(g, L_RXLO, L_RXHI, s, _ls(g, L_KIN).unsafe_load(u) - Int64(2) * _ls(g, L_KUS).unsafe_load(u))


@always_inline
def _ld_psave(t: Int, g: GA):
    """PSAVE[t] = comm[t] (the renumbered communities, before comm takes
    the refined partition)."""
    _is(g, L_PSAVE).unsafe_store(t, _is(g, L_COMM).unsafe_load(t))


@always_inline
def _ld_refc(t: Int, g: GA):
    """comm[t] = ref[t] (renumbering and aggregation run on comm)."""
    _is(g, L_COMM).unsafe_store(t, _is(g, L_REF).unsafe_load(t))


@always_inline
def _ld_pnext(t: Int, g: GA):
    """Node t's aggregate node comm[t] (renumbered refined id): its
    community PNEXT = PSAVE[t] (every member stores the same value: a
    refined community lies inside one community) and its size SZN +=
    SZ[t] (int32 atomics after SZN is zeroed: order-independent)."""
    var c = Int(_is(g, L_COMM).unsafe_load(t))
    _is(g, L_PNEXT).unsafe_store(c, _is(g, L_PSAVE).unsafe_load(t))
    _ = Atomic[Int32].fetch_add(_is(g, L_SZN).unsafe_offset(c), _is(g, L_SZ).unsafe_load(t))


@always_inline
def _ld_pcopy(t: Int, g: GA):
    """Aggregate node t starts the next level in its community, with its size."""
    _is(g, L_COMM).unsafe_store(t, _is(g, L_PNEXT).unsafe_load(t))
    _is(g, L_SZ).unsafe_store(t, _is(g, L_SZN).unsafe_load(t))


@always_inline
def _ld_labp(t: Int, g: GA):
    """Original node t's label through this (last) level's communities."""
    var lab = _is(g, L_LAB)
    lab.unsafe_store(t, _is(g, L_PSAVE).unsafe_load(Int(lab.unsafe_load(t))))


# ------------------------------------------------------------------ Leiden: Significance and Surprise
# Lane ref-gaps-3 (2026-11-29). leidenalg 0.12.0 VertexPartition.py:465-500 (Surprise) and :553-586
# (Significance):
#   Surprise      Q = m D(q || <q>),  q = sum_c m_c / m,  <q> = sum_c C(n_c, 2) / C(n, 2)
#   Significance  Q = sum_c C(n_c, 2) D(p_c || p),  p_c = m_c / C(n_c, 2),  p = m / C(n, 2)
#   D(x || y) = x ln(x / y) + (1 - x) ln((1 - x) / (1 - y)), the binary Kullback-Leibler divergence, taken with
#   the sign of x - y as libleidenalg's KLL (src/GraphHelper.cpp:58-68; the Python docstrings show the unsigned D),
# with m the edge weight (each undirected edge once, a self-loop once), m_c the weight inside community c, n_c its
# size (original nodes held) and C(k, 2) = k (k - 1) / 2: python_partition_interface.cpp:3-11 builds both graphs
# with correct_self_loops = false, so a community of k nodes has C(k, 2) possible edges. Significance takes no
# weights (:211-238 builds its graph without them). Neither takes a resolution.
# Every quantity a gain reads is an integer: sizes, pair counts and the fixed-point internal weights (the
# totals' scale 2^s, module note), updated by the order-independent two-word atomics after each colour; floats
# appear only in D's logarithms (identical_log), so a gain is the same float32 on every column. A move's gain is
# the exact quality difference of the move under the colour's start values (the colour's other movers are not
# neighbours, as in the modularity move); the pair-count sum of Surprise is kept exact across simultaneous movers
# (`_ld_kl_s2`). The refinement merges a singleton into the refined community inside its community of the largest
# strictly positive quality gain of the refined partition, without the resolution-based well-connectedness test
# (these qualities have no resolution).
@always_inline
def _ld_i2f(v: Int64) -> Float32:
    """A non-negative int64 below 2^53 as float32: exact in double, rounded once (`_lv_q2f`'s conversions without
    the scale; the Apple column in software binary64)."""
    comptime if TARGET_COLUMN == COLUMN_APPLE:
        return sf64_to_f32(sf64_from_int(Int(v)))
    else:
        return v.cast[DType.float64]().cast[DType.float32]()


@always_inline
def _ld_pairs(k: Int64) -> Int64:
    """C(k, 2) for k >= 0."""
    return k * (k - Int64(1)) // Int64(2) if k > Int64(1) else Int64(0)


@always_inline
def _ld_size(g: GA, slo: Int, shi: Int, c: Int) -> Int64:
    """A size total (node weights are integer sizes, quantized exactly) as its integer: the fixed point >> s."""
    return _lv_tot_s(g, slo, shi, c) >> Int64(g.n6)


@always_inline
def _ld_kl(x: Float32, y: Float32) -> Float32:
    """libleidenalg's signed divergence KLL(x, y) (src/GraphHelper.cpp:58-68, the form both qualities use:
    SignificanceVertexPartition.cpp diff_move / quality, SurpriseVertexPartition.cpp:101 and :138): D(x || y),
    each term only where its logarithm is finite (x > 0 and y > 0; x < 1 and y < 1), so an empty or a complete
    community contributes its one defined term, NEGATED when x < y (a community sparser than the reference
    lowers the quality). Final pass final-sc, 2026-11-29: the unsigned D was here (bits change for Significance
    and Surprise only)."""
    var r = Float32(0)
    if x > Float32(0) and y > Float32(0):
        r = ftz(identical_mul(x, ftz(identical_log(ftz(identical_div(x, y))))))
    if x < Float32(1) and y < Float32(1):
        var x1 = _sub(Float32(1), x)
        var y1 = _sub(Float32(1), y)
        r = _add(r, ftz(identical_mul(x1, ftz(identical_log(ftz(identical_div(x1, y1)))))))
    if x < y:
        r = -r
    return r


@always_inline
def _ld_sig_term(mq: Int64, k: Int64, g: GA) -> Float32:
    """Significance's term of one community of k nodes and fixed-point internal weight mq: C(k, 2) D(m_c /
    C(k, 2) || p), p the graph's density (x0); 0 when C(k, 2) is 0."""
    var pc = _ld_pairs(k)
    if pc <= Int64(0):
        return Float32(0)
    var pf = _ld_i2f(pc)
    var mf = _lv_q2f(mq, g)
    return ftz(identical_mul(pf, _ld_kl(ftz(identical_div(mf, pf)), g.x0)))


@always_inline
def _ld_sur_q(mq: Int64, s2x2: Int64, m: Float32, g: GA) -> Float32:
    """Surprise of a partition of fixed-point internal weight mq and pair-count sum s2x2 / 2: m D(mq / m ||
    (s2x2 / 2) / C(n, 2)), C(n, 2) in x1."""
    var qf = ftz(identical_div(_lv_q2f(mq, g), m))
    var eq = Float32(0)
    if g.x1 > Float32(0):
        eq = ftz(identical_div(_ld_i2f(s2x2), ftz(identical_mul(Float32(2), g.x1))))
    return ftz(identical_mul(m, _ld_kl(qf, eq)))


@always_inline
def _ld_self_q(t: Int, g: GA) -> Int64:
    """Node t's fixed-point self-loop weight on graph n3 (its diagonal entry; columns are strictly ascending, so
    there is at most one)."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        if Int(col.unsafe_load(e)) == t:
            return _lv_dq(val.unsafe_load(e), g)
    return Int64(0)


@always_inline
def ld_kl_move_item(t: Int, g: GA):
    """One node of the current colour moves under Significance or Surprise (n7; `lv_move_item`'s arguments: n0
    nodes, n1 the colour's first position in ORD, n3 the graph; m in FV[0], p in x0, C(n, 2) in x1). Candidates
    and their edge weights as `lv_move_item` (heap-sorted (community, column) keys, ascending ids); each weight is
    taken in fixed point, so a community's k_u,c is an exact integer. The gain is the quality after the move
    minus before, from the colour's start values: Significance the four community terms of the two communities,
    Surprise the whole quality with the moved internal weight and pair count. A strictly larger gain moves (equal
    gains: the smallest id). A mover writes comm[u], IC[0] = 1, KIN[u] / KUS[u] (its weight to the old / new
    community, self-loop included: the internal weights' updates) and KA[u] / KB[u] (their sizes at the colour's
    start: `_ld_kl_s2`); every node of the colour writes PREV[u]."""
    var nn = g.n0
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(nn))
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var comm = _is(g, L_COMM)
    var ek = _ls(g, L_EK)
    var cu = Int(comm.unsafe_load(u))
    _is(g, L_PREV).unsafe_store(u, Int32(cu))
    var lo = Int(ip.unsafe_load(u))
    var d = Int(ip.unsafe_load(u + 1)) - lo
    var cnt = 0
    var wq = Int64(0)
    # perf-audit-12: the weight to the node's own community is summed in the key pass (an exact Int64 sum, so its
    # order does not matter), not in a second pass over the sorted keys
    var kqa = Int64(0)
    for j in range(d):
        var v = Int(col.unsafe_load(lo + j))
        var w = val.unsafe_load(lo + j)
        if v == u:
            wq = _lv_dq(w, g)
        elif w != Float32(0):
            var cv = comm.unsafe_load(v)
            ek.unsafe_store(lo + cnt, Int64(cv) * Int64(d) + Int64(j))
            cnt += 1
            if Int(cv) == cu:
                kqa += _lv_dq(w, g)
    if cnt == 0:
        return
    _heap_sort(ek, lo, cnt)
    var d64 = Int64(d)
    var nu = Int64(_is(g, L_SZ).unsafe_load(u))
    var na = _ld_size(g, L_TLO, L_THI, cu)
    var ma = _lv_tot_s(g, L_MLO, L_MHI, cu)
    var sur = g.n7 == LD_SUR
    var m = _fs(g, L_FV).unsafe_load(0)
    # the old community's change (Significance) or the quality now (Surprise): once per mover
    var base = Float32(0)
    var mint = Int64(0)
    var s2 = Int64(0)
    if sur:
        mint = _lv_tot_s(g, L_GLO, L_GHI, 0)
        s2 = _lv_tot_s(g, L_GLO, L_GHI, 1)
        base = _ld_sur_q(mint, s2, m, g)
    else:
        base = _sub(_ld_sig_term(ma - kqa - wq, na - nu, g), _ld_sig_term(ma, na, g))
    var two = Int64(2)
    var da = two * (_ld_pairs(na - nu) - _ld_pairs(na))
    var best = cu
    var best_gain = Float32(0)
    var best_kq = Int64(0)
    var best_n = Int64(0)
    var r = 0
    while r < cnt:
        var c = Int(ek.unsafe_load(lo + r) // d64)
        var kq = Int64(0)
        while r < cnt and ek.unsafe_load(lo + r) // d64 == Int64(c):
            kq += _lv_dq(val.unsafe_load(lo + Int(ek.unsafe_load(lo + r) % d64)), g)
            r += 1
        if c == cu or kq == Int64(0):
            continue
        var nc = _ld_size(g, L_TLO, L_THI, c)
        var gain: Float32
        if sur:
            var s2n = s2 + da + two * (_ld_pairs(nc + nu) - _ld_pairs(nc))
            gain = _sub(_ld_sur_q(mint + kq - kqa, s2n, m, g), base)
        else:
            var mc = _lv_tot_s(g, L_MLO, L_MHI, c)
            gain = _add(base, _sub(_ld_sig_term(mc + kq + wq, nc + nu, g), _ld_sig_term(mc, nc, g)))
        if gain > best_gain:
            best_gain = gain
            best = c
            best_kq = kq
            best_n = nc
    if best != cu:
        comm.unsafe_store(u, Int32(best))
        _is(g, L_IC).unsafe_store(0, Int32(1))
        _ls(g, L_KIN).unsafe_store(u, kqa + wq)
        _ls(g, L_KUS).unsafe_store(u, best_kq + wq)
        _ls(g, L_KA).unsafe_store(u, na)
        _ls(g, L_KB).unsafe_store(u, best_n)


@always_inline
def _ld_kl_apply(t: Int, g: GA):
    """The totals after a colour's KL moves (`_lv_apply`'s items): the size totals as `_lv_apply`, then the
    mover's weight leaves its old community's internal weight and joins its new one's, and (Surprise) the
    partition's internal weight changes by k_u,new - k_u,old (the movers of a colour share no edge, so these
    sums are exact). Order-independent two-word atomics."""
    _lv_apply(t, g)
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var cu = Int(_is(g, L_COMM).unsafe_load(u))
    var pu = Int(_is(g, L_PREV).unsafe_load(u))
    if cu == pu:
        return
    var kin = _ls(g, L_KIN).unsafe_load(u)
    var kus = _ls(g, L_KUS).unsafe_load(u)
    _lv_tadd_s(g, L_MLO, L_MHI, pu, -kin)
    _lv_tadd_s(g, L_MLO, L_MHI, cu, kus)
    if g.n7 == LD_SUR:
        _lv_tadd_s(g, L_GLO, L_GHI, 0, kus - kin)


@always_inline
def _ld_kl_s2(t: Int, g: GA):
    """Surprise: the pair-count sum after a colour's moves (`_lv_apply`'s items, after the apply launch). A
    community c whose size moves from N to N + D, D = sum_i d_i over its movers (d_i = +n_i joining, -n_i
    leaving), gains 2 (C(N + D, 2) - C(N, 2)) = D (2N + D - 1) = sum_i d_i (N + (N + D) - 1): every mover adds
    d_i (start size + new size - 1) for its old and its new community (start sizes from the move, KA / KB; new
    sizes from the applied totals), so the sum is exact however many movers share a community."""
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var cu = Int(_is(g, L_COMM).unsafe_load(u))
    var pu = Int(_is(g, L_PREV).unsafe_load(u))
    if cu == pu:
        return
    var nu = Int64(_is(g, L_SZ).unsafe_load(u))
    var na_new = _ld_size(g, L_TLO, L_THI, pu)
    var nb_new = _ld_size(g, L_TLO, L_THI, cu)
    var one = Int64(1)
    var d = nu * (_ls(g, L_KB).unsafe_load(u) + nb_new - one) - nu * (_ls(g, L_KA).unsafe_load(u) + na_new - one)
    _lv_tadd_s(g, L_GLO, L_GHI, 1, d)


@always_inline
def _ld_kl_qv(t: Int, g: GA):
    """Index t's share of the quality on graph n3 (its blocked fold is the quality, as `_lv_qv`'s): Significance
    community t's term; Surprise the whole quality at index 0 (from the globals) and 0 elsewhere."""
    if g.n7 == LD_SUR:
        var v = Float32(0)
        if t == 0:
            v = _ld_sur_q(_lv_tot_s(g, L_GLO, L_GHI, 0), _lv_tot_s(g, L_GLO, L_GHI, 1),
                          _fs(g, L_FV).unsafe_load(0), g)
        _fs(g, L_VQ).unsafe_store(t, v)
        return
    _fs(g, L_VQ).unsafe_store(t, _ld_sig_term(_lv_tot_s(g, L_MLO, L_MHI, t), _ld_size(g, L_TLO, L_THI, t), g))


@always_inline
def _ld_kl_gz(t: Int, g: GA):
    """Globals n1 and n1 + 1 = 0 (ONE item)."""
    _lv_tset_s(g, L_GLO, L_GHI, g.n1, Int64(0))
    _lv_tset_s(g, L_GLO, L_GHI, g.n1 + 1, Int64(0))


@always_inline
def _ld_kl_mz(t: Int, g: GA):
    """Community t's internal weight = 0."""
    _lv_tset_s(g, L_MLO, L_MHI, t, Int64(0))


@always_inline
def _ld_kl_madd(t: Int, g: GA):
    """Node t's share of its community's internal weight on graph n3 (after `_ld_kl_mz`): its self-loop and its
    edges to larger ids in its community, each in fixed point, added to M[comm[t]] and to the partition's
    internal weight (global 0) with the two-word atomics: each internal edge once, order-independent."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var comm = _is(g, L_COMM)
    var cu = Int(comm.unsafe_load(t))
    var s = Int64(0)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var v = Int(col.unsafe_load(e))
        var w = val.unsafe_load(e)
        if w != Float32(0) and (v == t or (v > t and Int(comm.unsafe_load(v)) == cu)):
            s += _lv_dq(w, g)
    if s != Int64(0):
        _lv_tadd_s(g, L_MLO, L_MHI, cu, s)
        _lv_tadd_s(g, L_GLO, L_GHI, 0, s)


@always_inline
def _ld_kl_s2all(t: Int, g: GA):
    """Community t's pair count, twice, added to global 1 (after `_ld_kl_gz`; the size totals current)."""
    var k = _ld_size(g, L_TLO, L_THI, t)
    if k > Int64(1):
        _lv_tadd_s(g, L_GLO, L_GHI, 1, k * (k - Int64(1)))


@always_inline
def _ld_kl_rinit(t: Int, g: GA):
    """The KL refinement's start for node t of graph n3 (after `_ld_kl_gz` of globals 2 and 3): a singleton
    refined community (ref = t, not joined) with its size total and its self-loop as its internal weight (RX
    slots), KIN = the self-loop, KUS = 0; Surprise adds the singleton's internal weight and pair count to the
    refined partition's globals."""
    var wq = _ld_self_q(t, g)
    _is(g, L_REF).unsafe_store(t, Int32(t))
    _is(g, L_JOIN).unsafe_store(t, Int32(0))
    _ls(g, L_KIN).unsafe_store(t, wq)
    _ls(g, L_KUS).unsafe_store(t, Int64(0))
    _lv_tset_s(g, L_RTLO, L_RTHI, t, _lv_dq(_fs(g, L_DEG).unsafe_load(t), g))
    _lv_tset_s(g, L_RXLO, L_RXHI, t, wq)
    if g.n7 == LD_SUR:
        var k = Int64(_is(g, L_SZ).unsafe_load(t))
        if wq != Int64(0):
            _lv_tadd_s(g, L_GLO, L_GHI, 2, wq)
        if k > Int64(1):
            _lv_tadd_s(g, L_GLO, L_GHI, 3, k * (k - Int64(1)))


@always_inline
def ld_kl_refine_item(t: Int, g: GA):
    """One node of the current colour in the KL refinement (`ld_refine_item`'s arguments and candidates: a node
    still a singleton, nobody joined, looks at its neighbours' refined communities inside its community). The
    gain is the refined partition's quality after the merge minus before (Significance: S's term after, minus S's
    and the singleton's terms; Surprise: the refined globals with the merge), each k_u,S in fixed point; a
    strictly positive gain merges (equal gains: the smallest refined id). Writes ref[u], RPREV[u], KUS[u] (k_u,S),
    KA[u] (S's size at the colour's start) and JOIN[S] = 1."""
    var nn = g.n0
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(nn))
    var refd = _is(g, L_REF)
    var ru = Int(refd.unsafe_load(u))
    _is(g, L_RPREV).unsafe_store(u, Int32(ru))
    if ru != u or Int(_is(g, L_JOIN).unsafe_load(u)) != 0:
        return
    var comm = _is(g, L_COMM)
    var cu = Int(comm.unsafe_load(u))
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var ek = _ls(g, L_EK)
    var lo = Int(ip.unsafe_load(u))
    var d = Int(ip.unsafe_load(u + 1)) - lo
    var cnt = 0
    for j in range(d):
        var v = Int(col.unsafe_load(lo + j))
        if v != u and val.unsafe_load(lo + j) != Float32(0) and Int(comm.unsafe_load(v)) == cu:
            ek.unsafe_store(lo + cnt, Int64(refd.unsafe_load(v)) * Int64(d) + Int64(j))
            cnt += 1
    if cnt == 0:
        return
    _heap_sort(ek, lo, cnt)
    var d64 = Int64(d)
    var nu = Int64(_is(g, L_SZ).unsafe_load(u))
    var wq = _ls(g, L_KIN).unsafe_load(u)
    var sur = g.n7 == LD_SUR
    var m = _fs(g, L_FV).unsafe_load(0)
    var two = Int64(2)
    var base = Float32(0)
    var mint = Int64(0)
    var s2 = Int64(0)
    if sur:
        mint = _lv_tot_s(g, L_GLO, L_GHI, 2)
        s2 = _lv_tot_s(g, L_GLO, L_GHI, 3)
        base = _ld_sur_q(mint, s2, m, g)
    else:
        base = _ld_sig_term(wq, nu, g)
    var best = u
    var best_gain = Float32(0)
    var best_kq = Int64(0)
    var best_n = Int64(0)
    var r = 0
    while r < cnt:
        var c = Int(ek.unsafe_load(lo + r) // d64)
        var kq = Int64(0)
        while r < cnt and ek.unsafe_load(lo + r) // d64 == Int64(c):
            kq += _lv_dq(val.unsafe_load(lo + Int(ek.unsafe_load(lo + r) % d64)), g)
            r += 1
        if kq == Int64(0):
            continue
        var ns = _ld_size(g, L_RTLO, L_RTHI, c)
        var gain: Float32
        if sur:
            var s2n = s2 + two * (_ld_pairs(ns + nu) - _ld_pairs(ns) - _ld_pairs(nu))
            gain = _sub(_ld_sur_q(mint + kq, s2n, m, g), base)
        else:
            var ms = _lv_tot_s(g, L_RXLO, L_RXHI, c)
            gain = _sub(_sub(_ld_sig_term(ms + kq + wq, ns + nu, g), _ld_sig_term(ms, ns, g)), base)
        if gain > best_gain:
            best_gain = gain
            best = c
            best_kq = kq
            best_n = ns
    if best != u:
        refd.unsafe_store(u, Int32(best))
        _ls(g, L_KUS).unsafe_store(u, best_kq)
        _ls(g, L_KA).unsafe_store(u, best_n)
        _is(g, L_JOIN).unsafe_store(best, Int32(1))


@always_inline
def _ld_kl_rapply(t: Int, g: GA):
    """The refined totals after a colour's KL merges (`ld_refine_item`'s items): S's size total gains the node's
    size, S's internal weight its self-loop and k_u,S, and (Surprise) the refined partition's internal weight
    k_u,S. Order-independent two-word atomics."""
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var s = Int(_is(g, L_REF).unsafe_load(u))
    if s == Int(_is(g, L_RPREV).unsafe_load(u)):
        return
    var kus = _ls(g, L_KUS).unsafe_load(u)
    _lv_tadd_s(g, L_RTLO, L_RTHI, s, _lv_dq(_fs(g, L_DEG).unsafe_load(u), g))
    _lv_tadd_s(g, L_RXLO, L_RXHI, s, kus + _ls(g, L_KIN).unsafe_load(u))
    if g.n7 == LD_SUR:
        _lv_tadd_s(g, L_GLO, L_GHI, 2, kus)


@always_inline
def _ld_kl_rs2(t: Int, g: GA):
    """Surprise: the refined pair-count sum after a colour's merges (after `_ld_kl_rapply`'s launch), exact as
    `_ld_kl_s2`: the merged node adds n_u (S's start size + S's new size - 1) for S and -n_u (n_u + 0 - 1) for
    its singleton, which no node of the colour joins (a singleton is a candidate only of its neighbours)."""
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var s = Int(_is(g, L_REF).unsafe_load(u))
    if s == Int(_is(g, L_RPREV).unsafe_load(u)):
        return
    var nu = Int64(_is(g, L_SZ).unsafe_load(u))
    var one = Int64(1)
    var d = nu * (_ls(g, L_KA).unsafe_load(u) + _ld_size(g, L_RTLO, L_RTHI, s) - one) - nu * (nu - one)
    _lv_tadd_s(g, L_GLO, L_GHI, 3, d)


# fix-native-rest (2026-12-04): the Leiden move phase's communities split into their connected parts under every
# quality (`_ld_split`). L_PREV is the label: it is scratch once the sweeps end.
@always_inline
def _ld_kc_init(t: Int, g: GA):
    """Node t's component label = t."""
    _is(g, L_PREV).unsafe_store(t, Int32(t))


@always_inline
def _ld_kc_prop(t: Int, g: GA):
    """One round of minimum-label propagation inside the communities on graph n3: node t takes the smallest label
    of itself and of its neighbours (a nonzero edge) in its own community; a change sets IC[6] = 1. The labels fall
    monotonically to the smallest node id of each connected part of each community whatever order the items run
    in (a read may see a neighbour's label of this round or the last), so the fixed point is the same word on every
    column."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var val = _gval(g, g.n3)
    var comm = _is(g, L_COMM)
    var lab = _is(g, L_PREV)
    var cu = comm.unsafe_load(t)
    var own = lab.unsafe_load(t)
    var best = own
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var v = Int(col.unsafe_load(e))
        if v != t and val.unsafe_load(e) != Float32(0) and comm.unsafe_load(v) == cu:
            var lv = lab.unsafe_load(v)
            if lv < best:
                best = lv
    if best < own:
        lab.unsafe_store(t, best)
        _is(g, L_IC).unsafe_store(6, Int32(1))


@always_inline
def _ld_kc_set(t: Int, g: GA):
    """comm[t] = its connected part's label (the part's smallest node id: distinct parts, distinct ids < n0)."""
    _is(g, L_COMM).unsafe_store(t, _is(g, L_PREV).unsafe_load(t))


# ------------------------------------------------------------------ a directed graph
# Module note "Directed graphs". The symmetrised form of an asymmetric adjacency is built on the executor
# (`_ldd_symmetrize`); Leiden's directed modularity is the modularity items with DIR (`lv_move_item`, `_lv_qv`,
# `ld_refine_item`) and the small items below, which keep the signed totals D beside the totals.
@always_inline
def _ldd_tot(g: GA, slot: Int, c: Int) -> Float32:
    """Entry c of the signed two-word fixed-point totals at `slot` / `slot + 1` as the float32 a gain reads
    (`_lv_q2f`: below 2^52 in magnitude, exact in double, rounded once, the same word on every column)."""
    return _lv_q2f(_lv_tot_s(g, slot, slot + 1, c), g)


@always_inline
def _ldd_null(dc: Float32, dlt: Float32, res: Float32, den: Float32) -> Float32:
    """The directed term of a gain: res * D_c * delta_u / den (den 2 m^2), the statements of the null-model term
    beside it in `lv_move_item` and `ld_refine_item`."""
    return ftz(identical_div(ftz(identical_mul(res, ftz(identical_mul(dc, dlt)))), den))


@always_inline
def _ldd_wc(dl: Float32, dc: Float32, m: Float32, g: GA) -> Float32:
    """The directed term of the well-connectedness bound of a set of signed weight dl inside a community of signed
    total dc: res * dl * (dc - dl) / 2m (`_ld_wc_rhs`'s statements; the bound is that one minus this)."""
    return ftz(identical_div(ftz(identical_mul(g.x0, ftz(identical_mul(dl, _sub(dc, dl))))),
                             ftz(identical_mul(Float32(2), m))))


@always_inline
def _ldd_asrc(t: Int, g: GA):
    """Row t of the directed CSR held in graph n3 (its indptr and columns in place; n0 nodes, n2 entries): the row
    of every entry into the source slot, 1.0 into the weight slot when n1 (no weights given), and the entry's
    (column, entry) sort key into KA: sorted, the keys list each column's entries with their rows ascending. The
    rows were checked before (`_lv_csrchk`: columns in range and strictly ascending) or come from the dense rows."""
    var ip = _gip(g, g.n3)
    var col = _gcol(g, g.n3)
    var src = _gsrc(g, g.n3)
    var val = _gval(g, g.n3)
    var ka = _ls(g, L_KA)
    var nnz = Int64(g.n2)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):  # bound: the row's entries
        src.unsafe_store(e, Int32(t))
        if g.n1 != 0:
            val.unsafe_store(e, Float32(1))
        ka.unsafe_store(e, Int64(col.unsafe_load(e)) * nnz + Int64(e))


@always_inline
def _ldd_toff(t: Int, g: GA):
    """Column t's first position among the sorted keys (slot n4, n2 keys) into graph n5's indptr: the offsets of
    the transposed lists; t = n0 gives n2."""
    _gip(g, g.n5).unsafe_store(t, Int32(_lower_bound(_ls(g, g.n4), 0, g.n2, Int64(t) * Int64(g.n2))))


@always_inline
def _ldd_tfill(t: Int, g: GA):
    """Sorted position t (slot n4, n2 keys): its entry's row and weight from graph n3 into entry t of the
    transposed lists (graph n5's source and weight slots)."""
    var e = Int(_ls(g, g.n4).unsafe_load(t) % Int64(g.n2))
    _gsrc(g, g.n5).unsafe_store(t, _gsrc(g, g.n3).unsafe_load(e))
    _gval(g, g.n5).unsafe_store(t, _gval(g, g.n3).unsafe_load(e))


@always_inline
def ldd_sym_row_item(t: Int, g: GA):
    """Row t of the symmetrised graph S in G0 (module note "Directed graphs"): one merge of row t of the directed
    graph n3 (columns ascending) with the rows that point at t (graph n5's transposed list, rows ascending) gives
    every j of either direction once, ascending, at x0 * (A_tj + A_jt) (one of them alone when only that edge
    exists; the diagonal at x0 * A_tt, once). The sum is commutative, so row j's mirror entry is the same float32.
    n1 = 0 counts the entries into G0's indptr[t] and stores the node's delta x0 * (k_out - k_in) in D_F (the
    out-weights folded in ascending column order, the in-weights in ascending row order); n1 = 1 writes the entries
    from the scanned offset and labels[t] = t. The loop ends after at most (row t's entries + column t's entries)
    steps: every step takes one entry of one list at least."""
    var n = g.n0
    var aip = _gip(g, g.n3)
    var acol = _gcol(g, g.n3)
    var aval = _gval(g, g.n3)
    var tip = _gip(g, g.n5)
    var trow = _gsrc(g, g.n5)
    var tval = _gval(g, g.n5)
    var a = Int(aip.unsafe_load(t))
    var ah = Int(aip.unsafe_load(t + 1))
    var b = Int(tip.unsafe_load(t))
    var bh = Int(tip.unsafe_load(t + 1))
    var fill = g.n1 != 0
    var base = Int(_gip(g, L_G0).unsafe_load(t)) if fill else 0
    var kept = 0
    var kout = Float32(0)
    var kin = Float32(0)
    while True:
        var ja = Int(acol.unsafe_load(a)) if a < ah else n
        var jb = Int(trow.unsafe_load(b)) if b < bh else n
        var j = ja if ja < jb else jb
        if j >= n:
            break
        var w = Float32(0)
        if ja == j and jb == j:
            var wo = aval.unsafe_load(a)
            var wi = tval.unsafe_load(b)
            kout = _add(kout, wo)
            kin = _add(kin, wi)
            # the diagonal is one entry of the directed graph, seen from both lists
            w = wo if j == t else _add(wo, wi)
            a += 1
            b += 1
        elif ja == j:
            w = aval.unsafe_load(a)
            kout = _add(kout, w)
            a += 1
        else:
            w = tval.unsafe_load(b)
            kin = _add(kin, w)
            b += 1
        if fill:
            _gsrc(g, L_G0).unsafe_store(base + kept, Int32(t))
            _gcol(g, L_G0).unsafe_store(base + kept, Int32(j))
            _gval(g, L_G0).unsafe_store(base + kept, ftz(identical_mul(w, g.x0)))
        kept += 1
    if fill:
        _is(g, L_LAB).unsafe_store(t, Int32(t))
    else:
        _gip(g, L_G0).unsafe_store(t, Int32(kept))
        _fs(g, D_F).unsafe_store(t, ftz(identical_mul(_sub(kout, kin), g.x0)))


@always_inline
def _ldd_gcopy(t: Int, g: GA):
    """Graph n3 into graph n5 (n0 nodes, n2 entries; one item per index of the longer of the two lists): the
    directed rows a dense adjacency was read into (G0) step aside so that G0 can take their symmetrised form."""
    if t <= g.n0:
        _gip(g, g.n5).unsafe_store(t, _gip(g, g.n3).unsafe_load(t))
    if t < g.n2:
        _gsrc(g, g.n5).unsafe_store(t, _gsrc(g, g.n3).unsafe_load(t))
        _gcol(g, g.n5).unsafe_store(t, _gcol(g, g.n3).unsafe_load(t))
        _gval(g, g.n5).unsafe_store(t, _gval(g, g.n3).unsafe_load(t))


@always_inline
def _ldd_node(t: Int, g: GA):
    """D_0[t]: node t's delta on the input graph in fixed point at the totals' scale (`_lv_dq`: the float32 times
    the exact 2^s, truncated toward zero; negative values too)."""
    _lv_tset_s(g, D_0, D_0 + 1, t, _lv_dq(_fs(g, D_F).unsafe_load(t), g))


@always_inline
def _ldd_copy2(t: Int, g: GA):
    """Entry t of the pair of int32 slots n4 / n4 + 1 into the pair n5 / n5 + 1 (a two-word total copied whole)."""
    _is(g, g.n5).unsafe_store(t, _is(g, g.n4).unsafe_load(t))
    _is(g, g.n5 + 1).unsafe_store(t, _is(g, g.n4 + 1).unsafe_load(t))


@always_inline
def _ldd_acc(t: Int, g: GA):
    """Node t's delta (D_N) added to entry comm[t] of the pair n5 / n5 + 1 (zeroed before; `_lv_tadd_s`'s
    order-independent integer atomics): the communities' signed totals of an arbitrary partition (n5 = D_T), or
    the aggregate nodes' deltas (n5 = D_X, comm the renumbered refined partition)."""
    _lv_tadd_s(g, g.n5, g.n5 + 1, Int(_is(g, L_COMM).unsafe_load(t)), _lv_tot_s(g, D_N, D_N + 1, t))


@always_inline
def _ldd_apply(t: Int, g: GA):
    """The signed totals after a colour's moves (`_lv_apply`'s items, launched after it): a mover adds its delta
    to its new community's D and takes it from its old one's."""
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var cu = Int(_is(g, L_COMM).unsafe_load(u))
    var pu = Int(_is(g, L_PREV).unsafe_load(u))
    if cu == pu:
        return
    var dq = _lv_tot_s(g, D_N, D_N + 1, u)
    _lv_tadd_s(g, D_T, D_T + 1, cu, dq)
    _lv_tadd_s(g, D_T, D_T + 1, pu, -dq)


@always_inline
def _ldd_rapply(t: Int, g: GA):
    """The refined signed totals after a colour's merges (`_ld_rapply`'s items, launched after it): a node that
    merged into S adds its delta to S's."""
    var u = Int(_ls(g, L_ORD).unsafe_load(g.n1 + t) % Int64(g.n0))
    var s = Int(_is(g, L_REF).unsafe_load(u))
    if s == Int(_is(g, L_RPREV).unsafe_load(u)):
        return
    _lv_tadd_s(g, D_R, D_R + 1, s, _lv_tot_s(g, D_N, D_N + 1, u))


# ------------------------------------------------------------------ shared-nearest-neighbor graph
# (lane sc-graph-1, 2026-11-28; Seurat `FindNeighbors` / `ComputeSNN`). The
# neighbor lists are a CSR in PageRank's CSR-entry slots (P_IP, P_IDX), and
# their transpose (the rows that list each node) is built by PageRank's own
# stages: `_pr_csr_row` (the (column, entry) keys), `gp_sort`, `_pr_csr_off`
# (P_CNT: each node's first position) and `_pr_csr_fill` (P_ROWS: the
# listing rows, ascending). Then one item per row merges the transposed
# lists of its neighbors (`sn_row_item`).
comptime SN_PTR = P_NSLOT
"""int32 per input entry: the read position of the k-way merge in the
transposed list of that entry's neighbor (each row owns its entries)."""
comptime SN_OFF = P_NSLOT + 1
"""int32 n + 1: a row's kept-edge count, then (scanned) its offset."""
comptime SN_PART = P_NSLOT + 2
comptime SN_COL = P_NSLOT + 3
"""int32 cap: the output columns (each row ascending)."""
comptime SN_VAL = P_NSLOT + 4
"""float32 cap: the output Jaccard weights."""
comptime SN_NSLOT = P_NSLOT + 5


@always_inline
def _sn_kip(t: Int, g: GA):
    """Row offset t of an (n, k) neighbor-index array (n4 = k): P_IP[t] =
    t * k, so the array is a CSR without a host-built indptr."""
    _is(g, P_IP).unsafe_store(t, Int32(t * g.n4))


@always_inline
def _sn_weight[W: Int](jac: Float32, s: Int, deg: Int, dj: Int) -> Float32:
    """The stored weight of a merged pair: the Jaccard index as computed (SN_W_JACCARD), or the cosine
    s / sqrt(|N(t)| |N(j)|) (SN_W_COSINE, lane spatial-3)."""
    comptime if W == SN_W_COSINE:
        return ftz(identical_div(Float32(s), identical_sqrt(identical_mul(Float32(deg), Float32(dj)))))
    else:
        return jac


@always_inline
def sn_row_item[W: Int = SN_W_JACCARD](t: Int, g: GA):
    """Row t of the shared-nearest-neighbor graph (W = SN_W_COSINE, lane spatial-3: the same merge storing the
    cosine weight s / sqrt(|N(t)| |N(j)|) instead of the Jaccard index; with x0 = 0 the Jaccard test keeps
    every j, s >= 1). Every node j that shares
    a neighbor with t appears in the transposed lists of t's neighbors (the
    rows listing each, ascending); one k-way merge of those sorted lists
    yields the j ascending with s = |N(t) & N(j)| as the multiplicity, with
    no scratch beyond one read position per entry (SN_PTR). The weight is
    the Jaccard index s / (|N(t)| + |N(j)| - s) (Seurat's
    s / (k + (k - s)) when every row lists k), a float32 quotient of two
    exact integers; it is kept when it is at least the prune value x0
    (Seurat drops a weight below `prune.SNN`). n5 = 0 counts the kept
    entries into SN_OFF[t]; n5 = 1 writes them from the scanned offset:
    the columns ascending, so every row of the result is sorted and its
    mirror (s and the denominator are symmetric in t and j) holds the same
    float32. A node listed twice in one row would put the same j at the
    head twice in a row: IC[2] = 1 (every writer stores 1)."""
    var n = g.n0
    var ip = _is(g, P_IP)
    var idx = _is(g, P_IDX)
    var cnt = _is(g, P_CNT)
    var inv = _is(g, P_ROWS)
    var ptr = _is(g, SN_PTR)
    var lo = Int(ip.unsafe_load(t))
    var hi = Int(ip.unsafe_load(t + 1))
    var deg = hi - lo
    for e in range(lo, hi):
        ptr.unsafe_store(e, cnt.unsafe_load(Int(idx.unsafe_load(e))))
    var base = Int(_is(g, SN_OFF).unsafe_load(t)) if g.n5 != 0 else 0
    var kept = 0
    var prev = -1
    while True:
        var best = n
        for e in range(lo, hi):
            var v = Int(idx.unsafe_load(e))
            var p = Int(ptr.unsafe_load(e))
            if p < Int(cnt.unsafe_load(v + 1)):
                var r = Int(inv.unsafe_load(p))
                if r < best:
                    best = r
        if best == n:
            break
        var s = 0
        for e in range(lo, hi):
            var v = Int(idx.unsafe_load(e))
            var p = Int(ptr.unsafe_load(e))
            if p < Int(cnt.unsafe_load(v + 1)) and Int(inv.unsafe_load(p)) == best:
                s += 1
                ptr.unsafe_store(e, Int32(p + 1))
        if best == prev:
            _is(g, P_IC).unsafe_store(2, Int32(1))
        prev = best
        var dj = Int(ip.unsafe_load(best + 1)) - Int(ip.unsafe_load(best))
        var jac = ftz(identical_div(Float32(s), Float32(deg + dj - s)))
        if jac >= g.x0:
            if g.n5 != 0:
                _is(g, SN_COL).unsafe_store(base + kept, Int32(best))
                _fs(g, SN_VAL).unsafe_store(base + kept, _sn_weight[W](jac, s, deg, dj))
            kept += 1
    if g.n5 == 0:
        _is(g, SN_OFF).unsafe_store(t, Int32(kept))


# ------------------------------------------------------------------ PhenoGraph's Jaccard kNN graph
# (lane sc-cyto-2, 2026-11-29; Levine et al. 2015, the dpeerlab `phenograph`
# package's `jaccard_kernel` and `cluster`). The neighbor lists are a CSR in
# the SNN driver's slots (P_IP, P_IDX), transposed by PageRank's CSR stages
# as `sn_drive` does (P_CNT, P_ROWS: the rows listing each node, ascending).
# N(i) is row i without i itself (phenograph's kNN leaves the query out).
# Every kNN edge i -> j weighs the Jaccard index of the two lists,
# s / (|N(i)| + |N(j)| - s) with s = |N(i) & N(j)| (phenograph's
# s / (2k - s) for k neighbors per row); the graph is then symmetrized as
# phenograph's `cluster` does: prune=False keeps every edge of either
# direction at (W + W^T) / 2, prune=True keeps the mutual edges only at
# W .* W^T, and a weight of 0 is no edge (SciPy's sum and product store no
# zero). The Jaccard index is symmetric in i and j, so a mutual edge's two
# weights are equal: (w + w) / 2 is w exactly, W .* W^T is w * w, a one-sided
# edge is w / 2 (exact). Integer counts and one float32 quotient, then one
# exact halving or one pinned product: the same bits on every column.
comptime PH_SN = SN_NSLOT
"""int32 nnz: each row's neighbor list sorted ascending (`_ph_sort`)."""
comptime PH_DEG = SN_NSLOT + 1
"""int32 n: |N(i)|, row i's entries other than i."""
comptime PH_NSLOT = SN_NSLOT + 2
# jaccard=False (the Gaussian kernel graph; module note "PhenoGraph"): the distances ride in P_W (the caller's
# entry values), the transposed lists' kernel weights in P_VALS (written after PageRank's fill), and
comptime PH_W = SN_NSLOT + 2
"""float32 nnz: the kernel weight of every entry of the sorted rows (PH_SN's order; `_ph_sort[True]`)."""
comptime PH_NSLOT_G = SN_NSLOT + 3
#: How `ph_drive` forms the graph from the two directions of an edge (phenograph cluster.py: prune False, prune
#: True, directed True).
comptime PH_FORM_MEAN = 0
comptime PH_FORM_PRODUCT = 1
comptime PH_FORM_DIRECTED = 2


@always_inline
def _ph_gauss(d: Float32, g: GA) -> Float32:
    """phenograph's `gaussian_kernel` at sigma 1 (core.py; cluster.py fixes sigma = 1.0): exp(-d^2 / 2) / sqrt(2 pi)
    of the euclidean distance d. n7 != 0: `d` is already the squared distance (the exact kNN's own output). The
    constant is 1 / sqrt(2 pi) rounded to float32 once; the product, the pinned exponential and the product, each
    flushed: the same float32 on every column and for both directions of an edge."""
    var d2 = d
    if g.n7 == 0:
        d2 = ftz(identical_mul(d, d))
    return ftz(identical_mul(Float32(0.3989422804014327), ftz(identical_exp(ftz(identical_mul(Float32(-0.5), d2))))))


@always_inline
def _ph_tw_g(t: Int, g: GA):
    """Sorted position t of the transposed lists (slot n4, n2 keys, n0 nodes; after PageRank's fill): the kernel
    weight of its entry's distance (P_W) into P_VALS, beside the row in P_ROWS. Every entry is seen once here, so
    this is where a distance that is negative or not a number sets IC[3] = 1 (every writer stores 1)."""
    var nnz = Int64(g.n2)
    var key = _ls(g, g.n4).unsafe_load(t)
    if key // nnz >= Int64(g.n0):
        return
    var d = _fs(g, P_W).unsafe_load(Int(key % nnz))
    if not (d >= Float32(0)):
        _is(g, P_IC).unsafe_store(3, Int32(1))
    _fs(g, P_VALS).unsafe_store(t, _ph_gauss(d, g))


@always_inline
def _ph_sort[G: Bool = False](t: Int, g: GA):
    """Row t's list (P_IP, P_IDX) sorted ascending into PH_SN through the
    int64 scratch P_KA (free once the transpose is filled), its degree
    without the self entry into PH_DEG; a column listed twice in one row
    sets IC[2] = 1 (every writer stores 1). G (PH_SORT_G, the Gaussian kernel
    graph): the keys carry each entry's place in the row, and the kernel
    weight of its distance (P_W) lands beside its column, in PH_W."""
    var ip = _is(g, P_IP)
    var idx = _is(g, P_IDX)
    var ka = _ls(g, P_KA)
    var sn = _is(g, PH_SN)
    var lo = Int(ip.unsafe_load(t))
    var hi = Int(ip.unsafe_load(t + 1))
    for e in range(lo, hi):
        comptime if G:
            ka.unsafe_store(e, Int64(Int(idx.unsafe_load(e))) * Int64(hi - lo) + Int64(e - lo))
        else:
            ka.unsafe_store(e, Int64(Int(idx.unsafe_load(e))))
    _heap_sort(ka, lo, hi - lo)
    var deg = 0
    var prev = Int64(-1)
    for e in range(lo, hi):
        var v = ka.unsafe_load(e)
        comptime if G:
            _fs(g, PH_W).unsafe_store(e, _ph_gauss(_fs(g, P_W).unsafe_load(lo + Int(v % Int64(hi - lo))), g))
            v = v // Int64(hi - lo)
        if v == prev:
            _is(g, P_IC).unsafe_store(2, Int32(1))
        prev = v
        if Int(v) != t:
            deg += 1
        sn.unsafe_store(e, Int32(Int(v)))
    _is(g, PH_DEG).unsafe_store(t, Int32(deg))


@always_inline
def _ph_shared(sn: IP, ip: IP, t: Int, j: Int) -> Int:
    """|N(t) & N(j)|: one merge of the two sorted rows of PH_SN, a common
    node that is t or j left out (t is not in N(t), j is not in N(j))."""
    var a = Int(ip.unsafe_load(t))
    var ah = Int(ip.unsafe_load(t + 1))
    var b = Int(ip.unsafe_load(j))
    var bh = Int(ip.unsafe_load(j + 1))
    var s = 0
    while a < ah and b < bh:
        var x = Int(sn.unsafe_load(a))
        var y = Int(sn.unsafe_load(b))
        if x < y:
            a += 1
        elif y < x:
            b += 1
        else:
            if x != t and x != j:
                s += 1
            a += 1
            b += 1
    return s


@always_inline
def ph_row_item[DJ: Bool = False](t: Int, g: GA):
    """DJ (PH_ROW_DJ, directed=True with the Jaccard weights): row t keeps its own list only, each j of N(t) at the
    Jaccard index itself (no mean with the transpose: phenograph's `cluster` leaves the kernel's graph as it is);
    DJ = False is the body as it was.

    Row t of the symmetrized Jaccard graph (module note above): one merge
    of N(t) (PH_SN, ascending) with the rows that list t (P_ROWS from
    P_CNT[t], ascending), the self entries skipped, gives every j of either
    direction once, ascending, with its two direction flags. n6 = 1 keeps the
    mutual edges only (prune). n5 = 0 counts the kept entries into SN_OFF[t];
    n5 = 1 writes them from the scanned offset (SN_COL, SN_VAL): every row
    sorted, its mirror the same float32 (s, the degree sum and the two flags
    are symmetric in t and j)."""
    var n = g.n0
    var ip = _is(g, P_IP)
    var sn = _is(g, PH_SN)
    var cnt = _is(g, P_CNT)
    var inv = _is(g, P_ROWS)
    var deg = _is(g, PH_DEG)
    var prune = g.n6 != 0
    var a = Int(ip.unsafe_load(t))
    var ah = Int(ip.unsafe_load(t + 1))
    var b = Int(cnt.unsafe_load(t))
    var bh = Int(cnt.unsafe_load(t + 1))
    var dt = Int(deg.unsafe_load(t))
    var base = Int(_is(g, SN_OFF).unsafe_load(t)) if g.n5 != 0 else 0
    var kept = 0
    while True:
        while a < ah and Int(sn.unsafe_load(a)) == t:
            a += 1
        while b < bh and Int(inv.unsafe_load(b)) == t:
            b += 1
        var ja = Int(sn.unsafe_load(a)) if a < ah else n
        var jb = Int(inv.unsafe_load(b)) if b < bh else n
        var j = ja if ja < jb else jb
        if j >= n:
            break
        var out_edge = ja == j
        var in_edge = jb == j
        if out_edge:
            a += 1
        if in_edge:
            b += 1
        var mutual = out_edge and in_edge
        if prune and not mutual:
            continue
        comptime if DJ:
            if not out_edge:
                continue
        var s = _ph_shared(sn, ip, t, j)
        if s == 0:
            continue
        var w = ftz(identical_div(Float32(s), Float32(dt + Int(deg.unsafe_load(j)) - s)))
        var v = w
        if mutual:
            if prune:
                v = ftz(identical_mul(w, w))
        else:
            comptime if not DJ:
                v = ftz(identical_mul(w, Float32(0.5)))
        if v == Float32(0):
            continue
        if g.n5 != 0:
            _is(g, SN_COL).unsafe_store(base + kept, Int32(j))
            _fs(g, SN_VAL).unsafe_store(base + kept, v)
        kept += 1
    if g.n5 == 0:
        _is(g, SN_OFF).unsafe_store(t, Int32(kept))


@always_inline
def ph_gauss_row_item(t: Int, g: GA):
    """Row t of PhenoGraph's Gaussian kernel graph (module note "PhenoGraph"; `ph_row_item`'s merge and arguments:
    N(t) in PH_SN ascending with its kernel weights in PH_W, the rows that list t in P_ROWS ascending with theirs in
    P_VALS, the self entries skipped; n5 = 0 counts, n5 = 1 writes). It departs from `ph_row_item`'s body because the
    two directions of an edge carry two weights here (each row's own stored distance), where the Jaccard index is
    one number for both. n6 the form: PH_FORM_MEAN (x + y) / 2 with a missing direction as 0, PH_FORM_PRODUCT the
    mutual edges at x * y, PH_FORM_DIRECTED row t's own edges at x. Sum and product are commutative, so a
    symmetric form's mirror entry is the same float32. A weight of 0 is no edge. The loop ends after at most
    (|N(t)| + the rows listing t) steps."""
    var n = g.n0
    var ip = _is(g, P_IP)
    var sn = _is(g, PH_SN)
    var wout = _fs(g, PH_W)
    var cnt = _is(g, P_CNT)
    var inv = _is(g, P_ROWS)
    var win = _fs(g, P_VALS)
    var form = g.n6
    var a = Int(ip.unsafe_load(t))
    var ah = Int(ip.unsafe_load(t + 1))
    var b = Int(cnt.unsafe_load(t))
    var bh = Int(cnt.unsafe_load(t + 1))
    var base = Int(_is(g, SN_OFF).unsafe_load(t)) if g.n5 != 0 else 0
    var kept = 0
    while True:
        while a < ah and Int(sn.unsafe_load(a)) == t:
            a += 1
        while b < bh and Int(inv.unsafe_load(b)) == t:
            b += 1
        var ja = Int(sn.unsafe_load(a)) if a < ah else n
        var jb = Int(inv.unsafe_load(b)) if b < bh else n
        var j = ja if ja < jb else jb
        if j >= n:
            break
        var out_edge = ja == j
        var in_edge = jb == j
        var v = Float32(0)
        if out_edge and in_edge:
            var x = wout.unsafe_load(a)
            var y = win.unsafe_load(b)
            if form == PH_FORM_PRODUCT:
                v = ftz(identical_mul(x, y))
            elif form == PH_FORM_DIRECTED:
                v = x
            else:
                v = ftz(identical_mul(_add(x, y), Float32(0.5)))
        elif out_edge:
            if form == PH_FORM_DIRECTED:
                v = wout.unsafe_load(a)
            elif form == PH_FORM_MEAN:
                v = ftz(identical_mul(wout.unsafe_load(a), Float32(0.5)))
        elif form == PH_FORM_MEAN:
            v = ftz(identical_mul(win.unsafe_load(b), Float32(0.5)))
        if out_edge:
            a += 1
        if in_edge:
            b += 1
        if v == Float32(0):
            continue
        if g.n5 != 0:
            _is(g, SN_COL).unsafe_store(base + kept, Int32(j))
            _fs(g, SN_VAL).unsafe_store(base + kept, v)
        kept += 1
    if g.n5 == 0:
        _is(g, SN_OFF).unsafe_store(t, Int32(kept))


# ------------------------------------------------------------------ PAGA
# (lane sc-graph-1, 2026-11-28; Scanpy `tl.paga`, Wolf et al. 2019, the
# v1.2 statistic of `PAGA._compute_connectivities_v1_2`). The graph is
# Louvain's slot G0, filled by Louvain's loaders (`_lv_rowcnt` / `_lv_fill`
# for a dense input, `_lv_csrsrc` for a CSR); every stored edge counts once,
# in its stored direction (Scanpy reads the directed kNN distances with
# every entry set to one). c groups, the labels in PG_LAB.
comptime PG_LAB = L_NSLOT
"""int32 n: the caller's group labels."""
comptime PG_CNT = L_NSLOT + 1
"""int32 c x c: edges from group a to group b (the diagonal: inside a)."""
comptime PG_NS = L_NSLOT + 2
"""int32 c: the group sizes."""
comptime PG_ES = L_NSLOT + 3
"""int32 c: the edges leaving the nodes of each group (inside included)."""
comptime PG_EK = L_NSLOT + 4
"""int64 c x c: the inter-group edge key (0: no edge)."""
comptime PG_W = L_NSLOT + 5
"""int64 c x c: the widest-path closure of the keys."""
comptime PG_CON = L_NSLOT + 6
"""float32 c x c: the connectivities."""
comptime PG_TREE = L_NSLOT + 7
"""float32 c x c: the connectivities on the tree's edges."""
comptime PG_NSLOT = L_NSLOT + 8
comptime PG_INF = Int64(0x7FFFFFFFFFFFFFFF)


@always_inline
def _pg_lmax(t: Int, g: GA):
    """Node t's label: IC[0] = max label + 1 by an integer atomic max (the
    group count, order-free); a negative label sets IC[1] = 1."""
    var v = Int(_is(g, PG_LAB).unsafe_load(t))
    if v < 0:
        _is(g, L_IC).unsafe_store(1, Int32(1))
    else:
        _ = Atomic[Int32].max(_is(g, L_IC), Int32(v + 1))


@always_inline
def _pg_edge(t: Int, g: GA):
    """Node t (n1 = c): its group's size and, for each stored edge t -> u of
    G0, one more edge from group(t) to group(u), by 32-bit integer atomics:
    integer addition is order-free, so the counts are the same on every
    column (igraph's `subgraph(i).ecount()` on the diagonal and the summed
    `cluster_graph` off it)."""
    var c = g.n1
    var lab = _is(g, PG_LAB)
    var a = Int(lab.unsafe_load(t))
    _ = Atomic[Int32].fetch_add(_is(g, PG_NS).unsafe_offset(a), Int32(1))
    var ip = _gip(g, L_G0)
    var col = _gcol(g, L_G0)
    var cnt = _is(g, PG_CNT)
    for e in range(Int(ip.unsafe_load(t)), Int(ip.unsafe_load(t + 1))):
        var b = Int(lab.unsafe_load(Int(col.unsafe_load(e))))
        _ = Atomic[Int32].fetch_add(cnt.unsafe_offset(a * c + b), Int32(1))


@always_inline
def _pg_es(t: Int, g: GA):
    """Group t's edge total (Scanpy's es: its inner edges plus the edges it
    sends to other groups), the integer row sum of PG_CNT. n1 = c."""
    var c = g.n1
    var cnt = _is(g, PG_CNT)
    var s = 0
    for b in range(c):
        s += Int(cnt.unsafe_load(t * c + b))
    _is(g, PG_ES).unsafe_store(t, Int32(s))


@always_inline
def pg_stat_item(t: Int, g: GA):
    """Cell t = a * c + b of the c x c result (n0 = n nodes, n1 = c, n6 = 0
    for `_lv_q2f`): for a != b with v = edges(a, b) + edges(b, a) > 0, the
    PAGA v1.2 connectivity min(1, v / E) with E = (es_a n_b + es_b n_a) /
    (n - 1) the edge count expected between a and b when edges connect at
    random (1 when E is 0, as Scanpy sets it); 0 on the diagonal and where
    no edge joins the groups. The integers are exact in int64, converted
    once to float32 (`_lv_q2f`'s conversions, software binary64 on Apple)
    and divided through the pinned quotient. Then the spanning tree's edge
    key of the pair: v * c^2 + (c^2 - 1 - (lo * c + hi)) for lo < hi the
    pair, unique per pair and symmetric, so more edges win and, between
    equal counts, the pair of lower index (scipy's minimum_spanning_tree of
    1 / v leaves that tie to its sort). The closure starts from the keys,
    the diagonal +inf."""
    var c = g.n1
    var a = t // c
    var b = t % c
    var con = _fs(g, PG_CON)
    var ek = _ls(g, PG_EK)
    var w = _ls(g, PG_W)
    if a == b:
        con.unsafe_store(t, Float32(0))
        ek.unsafe_store(t, Int64(0))
        w.unsafe_store(t, PG_INF)
        return
    var cnt = _is(g, PG_CNT)
    var v = Int64(Int(cnt.unsafe_load(a * c + b))) + Int64(Int(cnt.unsafe_load(b * c + a)))
    if v == 0:
        con.unsafe_store(t, Float32(0))
        ek.unsafe_store(t, Int64(0))
        w.unsafe_store(t, Int64(0))
        return
    var ns = _is(g, PG_NS)
    var es = _is(g, PG_ES)
    var num = (Int64(Int(es.unsafe_load(a))) * Int64(Int(ns.unsafe_load(b)))
               + Int64(Int(es.unsafe_load(b))) * Int64(Int(ns.unsafe_load(a))))
    var r = Float32(1)
    if num != 0:
        var expected = ftz(identical_div(_lv_q2f(num, g), _lv_q2f(Int64(g.n0 - 1), g)))
        r = ftz(identical_div(_lv_q2f(v, g), expected))
        if r > Float32(1):
            r = Float32(1)
    con.unsafe_store(t, r)
    var lo = a if a < b else b
    var hi = b if a < b else a
    var cc = Int64(c) * Int64(c)
    var key = v * cc + (cc - Int64(1) - Int64(lo * c + hi))
    ek.unsafe_store(t, key)
    w.unsafe_store(t, key)


@always_inline
def _pg_fw(t: Int, g: GA):
    """One round of the widest-path closure through group n4 (n1 = c):
    W[a, b] = max(W[a, b], min(W[a, k], W[k, b])). Row k and column k do
    not change in round k (W[k, k] = +inf), so no item reads a word another
    item of the launch writes. After every round, W[a, b] is the largest
    bottleneck key over all paths; with unique keys an edge is on the
    maximum spanning tree exactly when its key is that bottleneck."""
    var c = g.n1
    var k = g.n4
    var a = t // c
    var b = t % c
    var w = _ls(g, PG_W)
    var x = w.unsafe_load(a * c + k)
    var y = w.unsafe_load(k * c + b)
    var via = x if x < y else y
    if via > w.unsafe_load(t):
        w.unsafe_store(t, via)


@always_inline
def _pg_tree(t: Int, g: GA):
    """Cell t of the tree: the connectivity where the pair's edge key is
    its widest-path bottleneck (an edge of the maximum spanning forest of
    the edge counts: Scanpy's minimum_spanning_tree of their inverses),
    else 0. Both directions are kept."""
    var k = _ls(g, PG_EK).unsafe_load(t)
    var tree = _fs(g, PG_TREE)
    if k > Int64(0) and k == _ls(g, PG_W).unsafe_load(t):
        tree.unsafe_store(t, _fs(g, PG_CON).unsafe_load(t))
    else:
        tree.unsafe_store(t, Float32(0))


# ------------------------------------------------------------------ labels by size
# (lane sc-graph-1, 2026-11-28: Scanpy numbers Louvain / Leiden clusters by
# size, the largest 0). Input: labels numbered by first occurrence (the
# fits' `p2m_relabel`), so community c's smallest member index increases
# with c and "ties by the smallest member index" is "ties by c".
comptime SR_LAB = 0
comptime SR_SZ = 1
comptime SR_KA = 2
comptime SR_KB = 3
comptime SR_RK = 4
comptime SR_NSLOT = 5


@always_inline
def _sr_size(t: Int, g: GA):
    """Node t adds one to its community's size (int32 atomics, order-free)."""
    _ = Atomic[Int32].fetch_add(_is(g, SR_SZ).unsafe_offset(Int(_is(g, SR_LAB).unsafe_load(t))), Int32(1))


@always_inline
def _sr_key(t: Int, g: GA):
    """Community t's unique sort key (n0 = n, n1 = c): (n - size) * c + t,
    so the keys ascend by size descending, then by first member."""
    var size = Int(_is(g, SR_SZ).unsafe_load(t))
    _ls(g, SR_KA).unsafe_store(t, Int64(g.n0 - size) * Int64(g.n1) + Int64(t))


@always_inline
def _sr_rank(t: Int, g: GA):
    """Sorted position t (keys in slot n4): its community's new label is t."""
    var key = _ls(g, g.n4).unsafe_load(t)
    _is(g, SR_RK).unsafe_store(Int(key % Int64(g.n1)), Int32(t))


@always_inline
def _sr_apply(t: Int, g: GA):
    """Node t takes its community's rank."""
    var lab = _is(g, SR_LAB)
    lab.unsafe_store(t, _is(g, SR_RK).unsafe_load(Int(lab.unsafe_load(t))))


@always_inline
def _ph_size_at(g: GA, r: Int) -> Int:
    """The size of the community at sorted position r of the size keys
    (slot n4): key = (n - size) * c + id (`_sr_key`), n0 = n, n1 = c."""
    return g.n0 - Int(_ls(g, g.n4).unsafe_load(r) // Int64(g.n1))


@always_inline
def _ph_cutk(t: Int, g: GA):
    """Sorted position t (lane sc-cyto-2, PhenoGraph's `sort_by_size`): the
    last community of more than min_cluster_size (n6) members writes the number
    kept, t + 1, into SR_RK[0] (cleared before; sizes descend, so at most one
    item writes). api-gaps-sc (2026-11-29): phenograph's code keeps
    `sizes[c] > min_size` and labels `sizes[c] <= min_size` -1 (phenograph
    cluster.py:79-80; its docstring's "smaller than" is not what it runs), so
    a community of exactly min_cluster_size members is now -1 too."""
    if _ph_size_at(g, t) > g.n6 and (t + 1 == g.n1 or _ph_size_at(g, t + 1) <= g.n6):
        _is(g, SR_RK).unsafe_store(0, Int32(t + 1))


@always_inline
def _ph_cut(t: Int, g: GA):
    """Node t: a label at or past the kept count (SR_RK[0]) becomes -1."""
    var lab = _is(g, SR_LAB)
    if Int(lab.unsafe_load(t)) >= Int(_is(g, SR_RK).unsafe_load(0)):
        lab.unsafe_store(t, Int32(-1))


@always_inline
def gp_item[S: Int](t: Int, g: GA):
    """Stage S's item t."""
    comptime if S == GP_SCAN_PART:
        _scan_part(t, g)
    elif S == GP_SCAN_MID:
        _scan_mid(t, g)
    elif S == GP_SCAN_FIN:
        _scan_fin(t, g)
    elif S == GP_SORT_RUN_ST:
        _sort_run(t, g)
    elif S == GP_SORT_MERGE:
        _sort_merge(t, g)
    elif S == GP_FPART:
        _fpart(t, g)
    elif S == GP_FFIN:
        _ffin(t, g)
    elif S == PR_ROWSUM:
        _pr_rowsum(t, g)
    elif S == PR_COLCNT:
        _pr_colcnt(t, g)
    elif S == PR_COLFILL:
        _pr_colfill(t, g)
    elif S == PR_DPART:
        _pr_dpart(t, g)
    elif S == PR_STEP:
        _pr_step(t, g)
    elif S == PR_APART:
        _pr_apart(t, g)
    elif S == LV_ROWCNT:
        _lv_rowcnt(t, g)
    elif S == LV_FILL:
        _lv_fill(t, g)
    elif S == LV_MROW:
        _lv_mrow(t, g)
    elif S == LV_DEG:
        _lv_deg[False](t, g)
    elif S == LV_COL0:
        _lv_col0(t, g)
    elif S == LV_COLR:
        _lv_colr[False](t, g)
    elif S == LV_ICZ:
        _lv_icz(t, g)
    elif S == LV_UNCOL:
        _lv_uncol(t, g)
    elif S == LV_CKEY:
        _lv_ckey(t, g)
    elif S == LV_COFF:
        _lv_coff(t, g)
    elif S == LV_COPYL:
        _lv_copyl(t, g)
    elif S == LV_SAVE:
        _lv_save(t, g)
    elif S == LV_MOVE:
        lv_move_item[False](t, g)
    elif S == LV_APPLY:
        _lv_apply(t, g)
    elif S == LV_TZERO:
        _lv_tzero(t, g)
    elif S == LV_QV:
        _lv_qv[False](t, g)
    elif S == LV_RESTORE:
        _lv_restore(t, g)
    elif S == LV_FLAGZ:
        _lv_flagz(t, g)
    elif S == LV_USED:
        _lv_used(t, g)
    elif S == LV_RENUM:
        _lv_renum(t, g)
    elif S == LV_LAB:
        _lv_lab(t, g)
    elif S == LV_EKEY:
        _lv_ekey(t, g)
    elif S == LV_HEAD:
        _lv_head(t, g)
    elif S == LV_AGG:
        _lv_agg(t, g)
    elif S == LV_AIP:
        _lv_aip(t, g)
    elif S == LV_COPYI:
        _lv_copyi(t, g)
    elif S == LV_TADD:
        _lv_tadd_item(t, g)
    elif S == LV_FLAGF:
        _lv_flagf(t, g)
    elif S == LV_CSRSRC:
        _lv_csrsrc(t, g)
    elif S == LV_CSRCHK:
        _lv_csrchk(t, g)
    elif S == GP_FFIN2:
        _ffin2(t, g)
    elif S == PR_UFILL:
        _pr_ufill(t, g)
    elif S == PR_CSR_ROW:
        _pr_csr_row(t, g)
    elif S == PR_CSR_OFF:
        _pr_csr_off(t, g)
    elif S == PR_CSR_FILL:
        _pr_csr_fill(t, g)
    elif S == PR_ADPART:
        _pr_adpart(t, g)
    elif S == GP_IZERO:
        _izero(t, g)
    elif S == LD_SZ1:
        _ld_sz1(t, g)
    elif S == LD_IOTA:
        _ld_iota(t, g)
    elif S == LD_COPYB:
        _ld_copyb(t, g)
    elif S == LD_KEEP:
        _ld_keep(t, g)
    elif S == LD_RINIT:
        _ld_rinit(t, g)
    elif S == LD_REFINE:
        ld_refine_item(t, g)
    elif S == LD_RAPPLY:
        _ld_rapply(t, g)
    elif S == LD_PSAVE:
        _ld_psave(t, g)
    elif S == LD_REFC:
        _ld_refc(t, g)
    elif S == LD_PNEXT:
        _ld_pnext(t, g)
    elif S == LD_PCOPY:
        _ld_pcopy(t, g)
    elif S == LD_LABP:
        _ld_labp(t, g)
    elif S == SN_KIP:
        _sn_kip(t, g)
    elif S == SN_ROW:
        sn_row_item(t, g)
    elif S == PG_LMAX:
        _pg_lmax(t, g)
    elif S == PG_EDGE:
        _pg_edge(t, g)
    elif S == PG_ST_ES:
        _pg_es(t, g)
    elif S == PG_STAT:
        pg_stat_item(t, g)
    elif S == PG_FW:
        _pg_fw(t, g)
    elif S == PG_ST_TREE:
        _pg_tree(t, g)
    elif S == SR_SIZE:
        _sr_size(t, g)
    elif S == SR_KEY:
        _sr_key(t, g)
    elif S == SR_RANK:
        _sr_rank(t, g)
    elif S == SR_APPLY:
        _sr_apply(t, g)
    elif S == LD_DEG:
        _lv_deg[True](t, g)
    elif S == LD_COLR:
        _lv_colr[True](t, g)
    elif S == LD_MOVE:
        lv_move_item[True](t, g)
    elif S == LD_QV:
        _lv_qv[True](t, g)
    elif S == PH_SORT:
        _ph_sort(t, g)
    elif S == PH_ROW:
        ph_row_item(t, g)
    elif S == PH_CUTK:
        _ph_cutk(t, g)
    elif S == PH_CUT:
        _ph_cut(t, g)
    elif S == SN_ROW_COS:
        sn_row_item[SN_W_COSINE](t, g)
    elif S == LD_KMOVE:
        ld_kl_move_item(t, g)
    elif S == LD_KAPPLY:
        _ld_kl_apply(t, g)
    elif S == LD_KS2:
        _ld_kl_s2(t, g)
    elif S == LD_KQV:
        _ld_kl_qv(t, g)
    elif S == LD_KGZ:
        _ld_kl_gz(t, g)
    elif S == LD_KMZ:
        _ld_kl_mz(t, g)
    elif S == LD_KMADD:
        _ld_kl_madd(t, g)
    elif S == LD_KS2ALL:
        _ld_kl_s2all(t, g)
    elif S == LD_KRINIT:
        _ld_kl_rinit(t, g)
    elif S == LD_KREFINE:
        ld_kl_refine_item(t, g)
    elif S == LD_KRAPPLY:
        _ld_kl_rapply(t, g)
    elif S == LD_KRS2:
        _ld_kl_rs2(t, g)
    elif S == LD_KCINIT:
        _ld_kc_init(t, g)
    elif S == LD_KCPROP:
        _ld_kc_prop(t, g)
    elif S == LD_KCSET:
        _ld_kc_set(t, g)
    elif S == PH_ROW_DJ:
        ph_row_item[True](t, g)
    elif S == PH_SORT_G:
        _ph_sort[True](t, g)
    elif S == PH_TW_G:
        _ph_tw_g(t, g)
    elif S == PH_ROW_G:
        ph_gauss_row_item(t, g)
    elif S == LDD_ASRC:
        _ldd_asrc(t, g)
    elif S == LDD_TOFF:
        _ldd_toff(t, g)
    elif S == LDD_TFILL:
        _ldd_tfill(t, g)
    elif S == LDD_SROW:
        ldd_sym_row_item(t, g)
    elif S == LDD_GCOPY:
        _ldd_gcopy(t, g)
    elif S == LDD_NODE:
        _ldd_node(t, g)
    elif S == LDD_COPY2:
        _ldd_copy2(t, g)
    elif S == LDD_ACC:
        _ldd_acc(t, g)
    elif S == LDD_MOVE:
        lv_move_item[True, True](t, g)
    elif S == LDD_APPLY:
        _ldd_apply(t, g)
    elif S == LDD_QV:
        _lv_qv[True, True](t, g)
    elif S == LDD_REFINE:
        ld_refine_item[True](t, g)
    elif S == LDD_RAPPLY:
        _ldd_rapply(t, g)


# ------------------------------------------------------------------ drivers (shared by both columns)
def gp_scan[E: GExec](mut ex: E, g: GA, xs: Int, ps: Int, count: Int) raises:
    """Exclusive scan of int32 slot xs (count entries; the total lands at
    xs[count]) with parts slot ps."""
    var nb = gp_scan_blocks(count)
    var q = g
    q.n0 = count
    q.n1 = nb
    q.n4 = xs
    q.n5 = ps
    ex.run(GP_SCAN_PART, nb, q)
    ex.run(GP_SCAN_MID, 1, q)
    ex.run(GP_SCAN_FIN, nb, q)


def gp_sort[E: GExec](mut ex: E, g: GA, ka: Int, kb: Int, count: Int) raises -> Int:
    """Sort the unique int64 keys of slot ka (count) using kb; returns the
    slot that holds them sorted."""
    var q = g
    q.n0 = count
    q.n4 = ka
    ex.run(GP_SORT_RUN_ST, (count + GP_SORT_RUN - 1) // GP_SORT_RUN, q)
    var src = ka
    var dst = kb
    var w = GP_SORT_RUN
    while w < count:
        q.n1 = w
        q.n4 = src
        q.n5 = dst
        ex.run(GP_SORT_MERGE, count, q)
        var tmp = src
        src = dst
        dst = tmp
        w *= 2
    return src


def gp_fold[E: GExec](mut ex: E, g: GA, xs: Int, ps: Int, count: Int, out_slot: Int, out_idx: Int) raises:
    """The blocked float fold of slot xs (count) into out_slot[out_idx]."""
    var nb = gp_fold_blocks(count)
    var q = g
    q.n0 = count
    q.n1 = nb
    q.n4 = xs
    q.n5 = ps
    q.n6 = out_slot
    q.n7 = out_idx
    ex.run(GP_FPART, nb, q)
    ex.run(GP_FFIN, 1, q)


def _pr_layout(mut lb: Lay, n: Int, nnz: Int):
    """The iteration's slots (both entries): the column lists, the vectors,
    the partials."""
    var nbs = gp_scan_blocks(n)
    var nbf = gp_fold_blocks(n)
    lb.i(P_CNT, n + 1)
    lb.i(P_PART, nbs + 1)
    lb.i(P_DG, n)
    lb.i(P_ROWS, nnz)
    lb.f(P_RS, n)
    lb.f(P_VALS, nnz)
    lb.f(P_XA, n)
    lb.f(P_XB, n)
    lb.f(P_P, n)
    lb.f(P_DW, n)
    lb.f(P_FP, nbf)
    lb.f(P_DP, nbf)
    lb.f(P_SUM, 2)


def _pr_vectors[E: GExec](mut ex: E, g: GA, n: Int, x: Int, p: Int, dw: Int, x_uniform: Int, p_uniform: Int,
                          dw_uniform: Int) raises:
    """The start vector, the personalization and the dangling weights: the
    caller's arrays uploaded, or [1/n] * n filled on the executor (1/n in
    IEEE double rounded once to float32, the value the caller's
    `p2m_fill` carried; lane gap-graph: no separate binding calls)."""
    var u = g
    u.x0 = Float32(1.0 / Float64(n)) if n > 0 else Float32(0)
    if x_uniform != 0:
        u.n4 = P_XA
        ex.run(PR_UFILL, n, u)
    else:
        ex.up_f(P_XA, x, n)
    if p_uniform != 0:
        u.n4 = P_P
        ex.run(PR_UFILL, n, u)
    else:
        ex.up_f(P_P, p, n)
    if dw_uniform != 0:
        u.n4 = P_DW
        ex.run(PR_UFILL, n, u)
    else:
        ex.up_f(P_DW, dw, n)


def _pr_iterate[E: GExec](mut ex: E, g: GA, n: Int, max_iter: Int, thr: Float64, alpha: Float32, x: Int,
                          info: Int, history: Int = 0) raises:
    """The power iteration over the column lists in the slots: the dangling
    fold of the start once, then per iteration the step, the fused
    |x' - x| and next-dangling partials and their one fold (`_pr_adpart`,
    `_ffin2`: the separate stages' bits, three launches instead of five);
    the sum is read back and compared in double against thr (Python's
    n * tol). `x` out: the last iterate. info (int32 x 2): iterations,
    converged.

    `history` (store_history, lane w530-t11b): the member's FitHistory
    address; each iteration adds [the sum |x' - x|], the word it already
    reads home to compare with thr; 0 keeps none (one compare an iteration
    beside the read it already waits for, both columns)."""
    var nbf = gp_fold_blocks(n)
    var cur = P_XA
    var nxt = P_XB
    var s = g
    s.n0 = n
    s.n4 = cur
    s.n5 = nxt
    s.x0 = alpha
    var f = g
    f.n1 = nbf
    f.n5 = P_FP
    f.n6 = P_SUM
    f.n7 = 1
    f.n4 = P_DP
    f.n2 = 0
    # the dangling mass of the start: P_DP partials, folded into P_SUM[0]
    var d0 = g
    d0.n0 = n
    d0.n4 = cur
    ex.run(PR_DPART, nbf, d0)
    var f0 = g
    f0.n1 = nbf
    f0.n5 = P_FP
    f0.n6 = P_SUM
    f0.n7 = 0
    ex.run(GP_FFIN, 1, f0)
    var n_iter = 0
    var converged = False
    for it in range(max_iter):
        s.n4 = cur
        s.n5 = nxt
        ex.run(PR_STEP, n, s)
        # |x' - x| -> P_FP -> P_SUM[1]; the dangling mass of x' -> P_DP -> P_SUM[0]
        ex.run(PR_ADPART, nbf, s)
        ex.run(GP_FFIN2, 1, f)
        var sm = ex.get_f(P_SUM, 1)
        if history != 0:
            history_at(history)[].add(Float64(sm))  # store_history: the word just read home (lane w530-t11b)
        var tmp = cur
        cur = nxt
        nxt = tmp
        n_iter = it + 1
        if Float64(sm) < thr:
            converged = True
            break
    ex.down_f(cur, x, n)
    var inf = IP(unsafe_from_address=info)
    inf.unsafe_store(0, Int32(n_iter))
    inf.unsafe_store(1, Int32(1 if converged else 0))


def pr_drive[E: GExec](
    mut ex: E, n: Int, max_iter: Int, thr: Float64, binary: Int, alpha: Float32,
    x: Int, p: Int, dw: Int, info: Int, history: Int = 0,
) raises:
    """PageRank's power iteration (`op_pr_iterate_sparse`'s contract): the
    column lists built from the dense adjacency on the executor, then the
    iteration (`_pr_iterate`). `x` in: the start, out: the last iterate.
    info (int32 x 2): iterations, converged."""
    var nbs = gp_scan_blocks(n)
    var la = Lay(P_NSLOT)
    la.i(P_CNT, n + 1)
    la.i(P_PART, nbs + 1)
    var g = ex.alloc(la)
    var q = g
    q.n0 = n
    ex.run(PR_COLCNT, n, q)
    gp_scan(ex, g, P_CNT, P_PART, n)
    var nnz = ex.get_i(P_CNT, n)
    var lb = Lay(P_NSLOT)
    _pr_layout(lb, n, nnz)
    g = ex.alloc(lb)
    q = g
    q.n0 = n
    q.n1 = binary
    ex.run(PR_COLCNT, n, q)
    gp_scan(ex, g, P_CNT, P_PART, n)
    ex.run(PR_ROWSUM, n, q)
    ex.run(PR_COLFILL, n, q)
    _pr_vectors(ex, g, n, x, p, dw, 0, 0, 0)
    _pr_iterate(ex, g, n, max_iter, thr, alpha, x, info, history)


def pr_drive_csr[E: GExec](
    mut ex: E, n: Int, nnz: Int, indptr: Int, indices: Int, vals: Int, has_vals: Int,
    max_iter: Int, thr: Float64, binary: Int, alpha: Float32,
    x: Int, p: Int, dw: Int, x_uniform: Int, p_uniform: Int, dw_uniform: Int, info: Int, history: Int = 0,
) raises:
    """PageRank from the caller's CSR (lane gap-graph, plan 5.2): indptr
    (n + 1), indices (nnz) and, when has_vals, the weights (nnz) go up as
    they are; the column lists are built by ONE sort of the (column, entry)
    keys (`_pr_csr_row`, `gp_sort`, `_pr_csr_off`, `_pr_csr_fill`: rows
    ascending within a column, the dense sweep's order), the row sums in
    entry order (the dense sweep's ascending-column order: the rows are
    checked ascending on the executor, IC[0]), then `_pr_iterate`. One
    arena allocation (nnz is known). Raises on an unsorted row or a column
    out of range; never sorts on the host."""
    var lb = Lay(P_NSLOT)
    _pr_layout(lb, n, nnz)
    lb.i(P_IP, n + 1)
    lb.i(P_IDX, nnz)
    lb.f(P_W, nnz if has_vals != 0 else 1)
    lb.i(P_SRC, nnz)
    lb.l(P_KA, nnz)
    lb.l(P_KB, nnz)
    lb.i(P_IC, 4)
    var g = ex.alloc(lb)
    ex.up_i(P_IP, indptr, n + 1)
    ex.up_i(P_IDX, indices, nnz)
    if has_vals != 0:
        ex.up_f(P_W, vals, nnz)
    var q = g
    q.n0 = n
    q.n1 = binary
    q.n2 = nnz
    q.n3 = has_vals
    var z = g
    z.n4 = P_IC
    ex.run(GP_IZERO, 4, z)
    ex.run(PR_CSR_ROW, n, q)
    var ic = ex.get_is(P_IC, 2)
    if Int(ic[1]) != 0:
        raise Error("PageRank: a column index of the CSR adjacency is outside [0, n)")
    if Int(ic[0]) != 0:
        raise Error("PageRank: the CSR adjacency's columns must be strictly ascending within every row "
                    "(scipy: A.sort_indices(), and no duplicate entries)")
    if nnz > 0:
        q.n4 = gp_sort(ex, g, P_KA, P_KB, nnz)
    else:
        q.n4 = P_KA
    ex.run(PR_CSR_OFF, n + 1, q)
    ex.run(PR_CSR_FILL, nnz, q)
    _pr_vectors(ex, g, n, x, p, dw, x_uniform, p_uniform, dw_uniform)
    _pr_iterate(ex, g, n, max_iter, thr, alpha, x, info, history)


def _lv_modularity[E: GExec, //, LD: Bool](mut ex: E, g: GA, gb: Int, nn: Int, res: Float32) raises -> Float32:
    """The modularity of comm on graph gb (stot current) into FV[1], read.
    LD: Leiden's quality stage (LD_QV), else Louvain's (LV_QV)."""
    var q = g
    q.n0 = nn
    q.n3 = gb
    q.x0 = res
    ex.run(LD_QV if LD else LV_QV, nn, q)
    gp_fold(ex, g, L_VQ, L_FP, nn, L_FV, 1)
    return ex.get_f(L_FV, 1)


def _lv_rebuild[E: GExec](mut ex: E, g: GA, nn: Int) raises:
    """The totals of the current comm from scratch: zeroed, then every
    node's quantized degree added (integer atomics, order-independent)."""
    var q = g
    q.n0 = nn
    ex.run(LV_TZERO, nn, q)
    ex.run(LV_TADD, nn, q)


def _lv_layout(mut lb: Lay, n: Int, nnz: Int):
    """Every Louvain slot for n nodes and nnz entries (both entries)."""
    var cap = max(n, nnz)
    for b in range(3):
        var gb = L_G0 + 4 * b
        lb.i(gb, n + 1)
        lb.i(gb + 1, nnz)
        lb.i(gb + 2, nnz)
        lb.f(gb + 3, nnz)
    lb.i(L_PART, gp_scan_blocks(cap) + 1)
    lb.i(L_COMM, n)
    lb.i(L_SAVE, n)
    lb.i(L_COLOR, n)
    lb.i(L_LAB, n)
    lb.i(L_FLAG, n + 1)
    lb.i(L_SEGH, nnz + 1)
    lb.i(L_COFF, n + LV_COLOR_CHUNK + 2)
    lb.i(L_IC, 8)
    lb.i(L_TLO, n)
    lb.i(L_THI, n)
    lb.i(L_SLO, n)
    lb.i(L_SHI, n)
    lb.i(L_PREV, n)
    lb.f(L_DEG, n)
    lb.f(L_VQ, n)
    lb.f(L_FP, gp_fold_blocks(n) + 1)
    lb.f(L_FV, 4)
    lb.l(L_KA, cap)
    lb.l(L_KB, cap)
    lb.l(L_EK, nnz)
    lb.l(L_ORD, n)


def _ld_layout(mut lb: Lay, n: Int, nnz: Int):
    """Louvain's slots and the refinement's (module note "Leiden")."""
    _lv_layout(lb, n, nnz)
    lb.i(L_REF, n)
    lb.i(L_JOIN, n)
    lb.i(L_RTLO, n)
    lb.i(L_RTHI, n)
    lb.i(L_RXLO, n)
    lb.i(L_RXHI, n)
    lb.i(L_RPREV, n)
    lb.i(L_PSAVE, n)
    lb.i(L_PNEXT, n)
    lb.i(L_SZ, n)
    lb.i(L_SZN, n)
    lb.i(L_BEST, n)
    lb.l(L_KIN, n)
    lb.l(L_KUS, n)
    # lane ref-gaps-3: Significance and Surprise's internal weights and globals (inside the one arena
    # allocation of the fit; no launch touches them under modularity, CPM or RBER)
    lb.i(L_MLO, n)
    lb.i(L_MHI, n)
    lb.i(L_GLO, 4)
    lb.i(L_GHI, 4)


def _lv_dense_load[E: GExec, //, LD: Bool](mut ex: E, n: Int, mut nnz: Int) raises -> GA:
    """Graph slot G0 from the dense symmetric n x n input (both methods):
    the rows counted, the arenas sized from the entry count (Leiden's with
    the refinement slots), the rows filled. nnz receives the entry count."""
    var la = Lay(L_NSLOT)
    la.i(L_G0, n + 1)
    la.i(L_PART, gp_scan_blocks(n) + 1)
    la.i(L_LAB, n)
    var g = ex.alloc(la)
    var q = g
    q.n0 = n
    ex.run(LV_ROWCNT, n, q)
    gp_scan(ex, g, L_G0, L_PART, n)
    nnz = ex.get_i(L_G0, n)
    var lb = Lay(L_NSLOT)
    comptime if LD:
        _ld_layout(lb, n, nnz)
    else:
        _lv_layout(lb, n, nnz)
    g = ex.alloc(lb)
    q = g
    q.n0 = n
    ex.run(LV_ROWCNT, n, q)
    gp_scan(ex, g, L_G0, L_PART, n)
    ex.run(LV_FILL, n, q)
    return g


def lv_drive[E: GExec](
    mut ex: E, n: Int, max_level: Int, res: Float32, thr: Float32, labels: Int, info: Int, history: Int = 0,
) raises:
    """Louvain on the dense symmetric n x n input (module note). labels[u]
    ends as original node u's community; info = [modularity, levels]."""
    var nnz = 0
    var g = _lv_dense_load[False](ex, n, nnz)
    _lv_run(ex, g, n, nnz, max_level, res, thr, labels, info, history)


def _lv_who[LD: Bool]() -> String:
    """The method's name for a refusal (built only where one is raised)."""
    comptime if LD:
        return String("Leiden")
    else:
        return String("Louvain")


def _lv_csr_load[E: GExec, //, LD: Bool](
    mut ex: E, n: Int, nnz: Int, indptr: Int, indices: Int, vals: Int, has_vals: Int, asym: Int,
    mut asymmetric: Bool,
) raises -> GA:
    """Graph slot G0 from the caller's CSR (both methods; LD: Leiden's
    arenas and name in the refusals, `_lv_who`): indptr, indices and the
    weights (1.0 each when has_vals is 0) fill G0 directly (no dense matrix,
    no `graph_symmetry` pass, one arena allocation); the rows are checked on
    the executor (`_lv_csrchk`: columns strictly ascending, every entry
    mirrored with its weight, an edge somewhere). `asym` other than
    LD_ASYM_REFUSE: an asymmetric adjacency is not refused here; it is
    reported in `asymmetric` (the flag word this function already reads) and
    the caller loads it again in its symmetrised form (`_ldd_csr_load`). A
    symmetric one is the graph of before, whatever the word."""
    var lb = Lay(L_NSLOT)
    comptime if LD:
        _ld_layout(lb, n, nnz)
    else:
        _lv_layout(lb, n, nnz)
    var g = ex.alloc(lb)
    ex.up_i(L_G0, indptr, n + 1)
    ex.up_i(L_G0 + 2, indices, nnz)
    if has_vals != 0:
        ex.up_f(L_G0 + 3, vals, nnz)
    var q = g
    q.n0 = n
    q.n1 = 0 if has_vals != 0 else 1
    q.n4 = L_IC
    ex.run(GP_IZERO, 8, q)
    ex.run(LV_CSRSRC, n, q)
    ex.run(LV_CSRCHK, n, q)
    var ic = ex.get_is(L_IC, 8)
    if Int(ic[3]) != 0:
        raise Error(_lv_who[LD]() + ": a column index of the CSR adjacency is outside [0, n)")
    if Int(ic[4]) != 0:
        raise Error(_lv_who[LD]() + ": the CSR adjacency's columns must be strictly ascending within every row "
                    "(scipy: A.sort_indices(), and no duplicate entries)")
    asymmetric = Int(ic[5]) != 0
    if asymmetric and asym == LD_ASYM_REFUSE:
        raise Error(_lv_who[LD]() + ": the adjacency matrix must be symmetric (an undirected graph)")
    if Int(ic[6]) == 0:
        raise Error(_lv_who[LD]() + ": the graph has no edges")
    return g


def _ldd_layout[LD: Bool](mut lb: Lay, n: Int, cap: Int, pairs: Bool):
    """A directed fit's slots: the method's own for n nodes and `cap` entries (the symmetrised graph holds at most
    two entries per entry of the directed one), the nodes' deltas, and with `pairs` (Leiden's directed modularity)
    the signed totals D_0 .. D_R, each a pair of int32 slots."""
    comptime if LD:
        _ld_layout(lb, n, cap)
    else:
        _lv_layout(lb, n, cap)
    lb.f(D_F, n)
    if pairs:
        for s in range(D_0, LDD_NSLOT):  # small-loop(the twelve int32 slots of the six signed totals)
            lb.i(s, n)


def _ldd_symmetrize[E: GExec](mut ex: E, g: GA, n: Int, nnz: Int, unit: Int, scale: Float32) raises -> Int:
    """G0 = the symmetrised form of the directed graph held in graph slot GA (indptr, columns and, unless `unit`,
    weights; module note "Directed graphs"), GB as the transposed lists: the rows of the entries and their
    (column, entry) keys (`_ldd_asrc`), one sort, the transposed offsets and entries, then the rows counted,
    scanned and filled (`ldd_sym_row_item`; every weight times `scale`). Returns S's entry count (at most 2 nnz).
    Launches only: nothing of the graph comes to the host but that count."""
    var q = g
    q.n0 = n
    q.n1 = unit
    q.n2 = nnz
    q.n3 = L_GA
    q.n5 = L_GB
    ex.run(LDD_ASRC, n, q)
    q.n4 = gp_sort(ex, g, L_KA, L_KB, nnz)
    ex.run(LDD_TOFF, n + 1, q)
    ex.run(LDD_TFILL, nnz, q)
    q.n1 = 0
    q.x0 = scale
    ex.run(LDD_SROW, n, q)
    gp_scan(ex, g, L_G0, L_PART, n)
    var total = ex.get_i(L_G0, n)
    q.n1 = 1
    ex.run(LDD_SROW, n, q)
    return total


def _ldd_csr_load[E: GExec, //, LD: Bool](
    mut ex: E, n: Int, mut nnz: Int, indptr: Int, indices: Int, vals: Int, has_vals: Int, scale: Float32,
    pairs: Bool,
) raises -> GA:
    """Graph slot G0 = the symmetrised form of the caller's ASYMMETRIC CSR (already checked by `_lv_csr_load`: its
    columns in range and strictly ascending, an edge somewhere): the directed lists go to graph slot GA as they
    are (weights 1.0 each when has_vals is 0) and `_ldd_symmetrize` builds S. nnz receives S's entry count."""
    var lb = Lay(LDD_NSLOT)
    _ldd_layout[LD](lb, n, 2 * nnz, pairs)
    var g = ex.alloc(lb)
    ex.up_i(L_GA, indptr, n + 1)
    ex.up_i(L_GA + 2, indices, nnz)
    if has_vals != 0:
        ex.up_f(L_GA + 3, vals, nnz)
    nnz = _ldd_symmetrize(ex, g, n, nnz, 0 if has_vals != 0 else 1, scale)
    return g


def _ldd_dense_load[E: GExec, //, LD: Bool](mut ex: E, n: Int, mut nnz: Int, scale: Float32, pairs: Bool) raises -> GA:
    """Graph slot G0 = the symmetrised form of the dense ASYMMETRIC n x n input: its nonzero cells counted and
    filled as `_lv_dense_load` does (into G0, columns ascending), copied to graph slot GA, then `_ldd_symmetrize`.
    nnz receives S's entry count."""
    var la = Lay(L_NSLOT)
    la.i(L_G0, n + 1)
    la.i(L_PART, gp_scan_blocks(n) + 1)
    la.i(L_LAB, n)
    var g = ex.alloc(la)
    var q = g
    q.n0 = n
    ex.run(LV_ROWCNT, n, q)
    gp_scan(ex, g, L_G0, L_PART, n)
    var na = ex.get_i(L_G0, n)
    var lb = Lay(LDD_NSLOT)
    _ldd_layout[LD](lb, n, 2 * na, pairs)
    g = ex.alloc(lb)
    q = g
    q.n0 = n
    ex.run(LV_ROWCNT, n, q)
    gp_scan(ex, g, L_G0, L_PART, n)
    ex.run(LV_FILL, n, q)
    var c = g
    c.n0 = n
    c.n2 = na
    c.n3 = L_G0
    c.n5 = L_GA
    ex.run(LDD_GCOPY, max(n + 1, na), c)
    nnz = _ldd_symmetrize(ex, g, n, na, 0, scale)
    return g


def lv_drive_csr[E: GExec](
    mut ex: E, n: Int, nnz: Int, indptr: Int, indices: Int, vals: Int, has_vals: Int,
    max_level: Int, res: Float32, thr: Float32, labels: Int, info: Int, history: Int = 0,
    asym: Int = LD_ASYM_REFUSE,
) raises:
    """Louvain from the caller's CSR (lane gap-graph, plan 5.1): G0 filled
    and checked by `_lv_csr_load`, the levels run as the dense entry's. The
    dense entry drops zero cells, this one keeps a zero-weight entry in the
    lists (it colours as an adjacency and moves nothing: `lv_move_item` and
    the aggregation skip zero weights), so a CSR with explicit zeros can
    colour differently from its dense twin; one without is the same graph.
    `asym` LD_ASYM_SYMMETRISED (PhenoGraph's directed=True, which hands the
    Blondel program a directed edge list that it reads as undirected): an
    asymmetric adjacency is clustered on its symmetrised weights
    A_ij + A_ji (`_ldd_csr_load`); Louvain has no directed null model here,
    so the word LD_ASYM_DIRECTED is refused."""
    var asymmetric = False
    var g = _lv_csr_load[False](ex, n, nnz, indptr, indices, vals, has_vals, asym, asymmetric)
    var entries = nnz
    if asymmetric:
        if asym != LD_ASYM_SYMMETRISED:
            raise Error("Louvain: an asymmetric adjacency is clustered on its symmetrised weights only; the "
                        "directed null model is Leiden's")
        g = _ldd_csr_load[False](ex, n, entries, indptr, indices, vals, has_vals, Float32(1), False)
    _lv_run(ex, g, n, entries, max_level, res, thr, labels, info, history)


def _lv_m_shift[E: GExec](mut ex: E, g: GA, n: Int) raises -> Float32:
    """m (each row's share at columns >= its own, blocked fold) into FV[0],
    read: a control value of both columns."""
    var q = g
    q.n0 = n
    q.n3 = L_G0
    ex.run(LV_MROW, n, q)
    gp_fold(ex, g, L_VQ, L_FP, n, L_FV, 0)
    return ex.get_f(L_FV, 0)


def _lv_colour[E: GExec, //, LD: Bool](mut ex: E, g: GA, q: GA, nn: Int) raises -> List[Int32]:
    """The level's distance-1 colouring of graph q.n3 (Jones-Plassmann
    rounds in chunks of LV_COLOR_CHUNK; LD: Leiden's LD_COLR, the seed word
    in q.n2; else Louvain's LV_COLR) and the
    nodes sorted by (colour, node) into ORD. Returns the colours' first
    positions (rounds + 1 entries)."""
    ex.run(LV_COL0, nn, q)
    var rounds = 0
    while True:
        for _ in range(LV_COLOR_CHUNK):
            var c = q
            c.n1 = rounds
            ex.run(LD_COLR if LD else LV_COLR, nn, c)
            rounds += 1
        var z = q
        z.n1 = 1
        ex.run(LV_ICZ, 1, z)
        ex.run(LV_UNCOL, nn, q)
        if ex.get_i(L_IC, 1) == 0:
            break
    ex.run(LV_CKEY, nn, q)
    var ks = q
    ks.n4 = gp_sort(ex, g, L_KA, L_KB, nn)
    ex.run(LV_COFF, rounds + 1, ks)
    ex.run(LV_COPYL, nn, ks)
    return ex.get_is(L_COFF, rounds + 1)


def _lv_sweeps[E: GExec, //, LD: Bool, KQ: Int = 0](
    mut ex: E, g: GA, q: GA, nn: Int, coff: List[Int32], qprev_in: Float32, thr: Float32,
) raises -> Tuple[Float32, Bool]:
    """Local moving, one colour at a time (per colour one move launch and
    one totals-apply launch; per sweep one read of the move flag and the
    quality together): a sweep that lowers the quality is undone and ends
    it, one that raises it by no more than thr ends it. q: n0 nodes, n3
    the graph, x0 the resolution. Returns (the quality, improved).
    KQ (lane ref-gaps-3, compile-time; 0 for Louvain and Leiden's modularity,
    CPM and RBER, whose launches are the ones before): LD_SIG / LD_SUR launch
    the KL move, apply and quality items, Surprise its pair-count launch per
    colour, and an undone sweep rebuilds the internal weights. LD_DMOD
    (Leiden's directed modularity, module note "Directed graphs"): the
    directed move and quality items, the signed totals saved, applied after
    each colour and restored with the totals."""
    var qprev = qprev_in
    var rounds = len(coff) - 1
    var improvement = False
    for _ in range(LV_MAX_SWEEPS):
        ex.run(LV_SAVE, nn, q)
        comptime if KQ == LD_DMOD:
            _ldd_pair(ex, q, D_T, D_S, nn)
        var z0 = q
        z0.n1 = 0
        ex.run(LV_ICZ, 1, z0)
        for k in range(rounds):
            var bk = Int(coff[k + 1]) - Int(coff[k])
            if bk == 0:
                continue
            var mv = q
            mv.n1 = Int(coff[k])
            comptime if KQ == LD_DMOD:
                ex.run(LDD_MOVE, bk, mv)
                ex.run(LV_APPLY, bk, mv)
                ex.run(LDD_APPLY, bk, mv)
            else:
                ex.run(LD_KMOVE if KQ != 0 else (LD_MOVE if LD else LV_MOVE), bk, mv)
                ex.run(LD_KAPPLY if KQ != 0 else LV_APPLY, bk, mv)
                comptime if KQ == LD_SUR:
                    ex.run(LD_KS2, bk, mv)
        # the move flag and the quality in one read: FV[1] the quality
        # (`_lv_modularity`'s stages), FV[2] the flag
        ex.run(LV_FLAGF, 1, q)
        comptime if KQ == LD_DMOD:
            ex.run(LDD_QV, nn, q)
        else:
            ex.run(LD_KQV if KQ != 0 else (LD_QV if LD else LV_QV), nn, q)
        gp_fold(ex, g, L_VQ, L_FP, nn, L_FV, 1)
        var fv = ex.get_fs(L_FV, 3)
        if fv[2] == Float32(0):
            break
        var qn = fv[1]
        if qn > qprev:
            improvement = True
            var gain = _sub(qn, qprev)
            qprev = qn
            if not (gain > thr):
                break
        else:
            ex.run(LV_RESTORE, nn, q)
            comptime if KQ == LD_DMOD:
                _ldd_pair(ex, q, D_S, D_T, nn)
            elif KQ != 0:
                _ld_kl_rebuild(ex, g, q, nn)
            break
    return (qprev, improvement)


def _ldd_pair[E: GExec](mut ex: E, g: GA, src: Int, dst: Int, count: Int) raises:
    """The two-word totals of the pair of slots `src` copied into the pair `dst` (`count` entries; LDD_COPY2)."""
    var q = g
    q.n4 = src
    q.n5 = dst
    ex.run(LDD_COPY2, count, q)


def _ldd_rebuild[E: GExec](mut ex: E, g: GA, nn: Int) raises:
    """The signed totals D of the current comm from scratch (`_lv_rebuild`'s twin, launched after it): zeroed,
    then every node's delta added with the order-independent integer atomics."""
    var z = g
    z.n4 = D_T
    ex.run(GP_IZERO, nn, z)
    z.n4 = D_T + 1
    ex.run(GP_IZERO, nn, z)
    var q = g
    q.n5 = D_T
    ex.run(LDD_ACC, nn, q)


def _ldd_modularity[E: GExec](mut ex: E, g: GA, gb: Int, nn: Int, res: Float32) raises -> Float32:
    """The directed modularity of comm on graph gb (the totals and the signed totals current) into FV[1], read:
    `_lv_modularity`'s fold over the directed quality items."""
    var q = g
    q.n0 = nn
    q.n3 = gb
    q.x0 = res
    ex.run(LDD_QV, nn, q)
    gp_fold(ex, g, L_VQ, L_FP, nn, L_FV, 1)
    return ex.get_f(L_FV, 1)


def _lv_renumber[E: GExec](mut ex: E, g: GA, q: GA, nn: Int) raises -> Int:
    """comm renumbered by ascending old id (FLAG marked, scanned); returns
    the community count."""
    ex.run(LV_FLAGZ, nn + 1, q)
    ex.run(LV_USED, nn, q)
    gp_scan(ex, g, L_FLAG, L_PART, nn)
    var nc = ex.get_i(L_FLAG, nn)
    ex.run(LV_RENUM, nn, q)
    return nc


def _lv_aggregate[E: GExec, //, LD: Bool](
    mut ex: E, g: GA, gcur: Int, gnext: Int, nnzc: Int, nc: Int,
) raises -> Int:
    """Graph gnext from graph gcur under comm (renumbered, nc communities):
    (pair, entry) keys sorted, each pair's weights folded in that order.
    Returns the new entry count. LD names Leiden in the refusal."""
    if nc > 0 and nc * nc + 1 > ((Int(1) << 62) // max(nnzc, 1)):
        raise Error(_lv_who[LD]() + ": the graph is too large for the aggregation keys")
    var qa = g
    qa.n0 = nnzc
    qa.n1 = nc
    qa.n3 = gcur
    qa.n5 = gnext
    ex.run(LV_EKEY, nnzc, qa)
    qa.n4 = gp_sort(ex, g, L_KA, L_KB, nnzc)
    ex.run(LV_HEAD, nnzc, qa)
    gp_scan(ex, g, L_SEGH, L_PART, nnzc)
    var nnz2 = ex.get_i(L_SEGH, nnzc)
    ex.run(LV_AGG, nnzc, qa)
    qa.n2 = nnz2
    ex.run(LV_AIP, nc + 1, qa)
    return nnz2


def _lv_run[E: GExec](
    mut ex: E, g_in: GA, n: Int, nnz: Int, max_level: Int, res: Float32, thr: Float32, labels: Int, info: Int,
    history: Int = 0,
) raises:
    """The levels over graph slot G0 (filled by either entry): m, the
    quantization shift, then per level the colouring, the sweeps, the
    renumbering and the aggregation. `history` (store_history, lane
    w530-t11b): each level adds [the modularity its local moving reached (the
    value compared with the last level's plus `threshold`), the level], the
    word the sweeps already read home; 0 keeps none."""
    var g = g_in
    # the fixed-point shift from m, a control value of both columns; it
    # rides in n6 of every stage from here on (the degree sum of every
    # level is 2m, so one shift serves them all)
    var shift = _lv_shift(_lv_m_shift(ex, g, n))
    g.n6 = shift
    var gcur = L_G0
    var gnext = L_GA
    var nn = n
    var nnzc = nnz
    var levels = 0
    var mod = Float32(0)
    var first = True
    var q = g
    while max_level <= 0 or levels < max_level:
        # ---- the level's start: singletons on the current graph
        q = g
        q.n0 = nn
        q.n1 = 1
        q.n3 = gcur
        q.x0 = res
        ex.run(LV_DEG, nn, q)
        var qprev = _lv_modularity[False](ex, g, gcur, nn, res)
        if first:
            mod = qprev
            first = False
        # ---- colouring, then local moving one colour at a time
        var coff = _lv_colour[False](ex, g, q, nn)
        var swept = _lv_sweeps[False](ex, g, q, nn, coff, qprev, thr)
        qprev = swept[0]
        if history != 0:
            history_at(history)[].add(Float64(qprev), Float64(levels))  # store_history (lane w530-t11b)
        if levels > 0 and not swept[1]:
            break
        # ---- renumber the communities by ascending old id
        var nc = _lv_renumber(ex, g, q, nn)
        var ql = g
        ql.n0 = n
        ex.run(LV_LAB, n, ql)
        levels += 1
        if not (_sub(qprev, mod) > thr):
            break
        mod = qprev
        # ---- aggregate
        var nnz2 = _lv_aggregate[False](ex, g, gcur, gnext, nnzc, nc)
        var tg = gnext
        gnext = L_GB if tg == L_GA else L_GA
        gcur = tg
        nn = nc
        nnzc = nnz2
    # ---- the report: the modularity of the input graph under the labels
    q = g
    q.n0 = n
    q.n1 = 1
    q.n3 = L_G0
    q.x0 = res
    ex.run(LV_DEG, n, q)
    ex.run(LV_COPYI, n, q)
    _lv_rebuild(ex, g, n)
    var qf = _lv_modularity[False](ex, g, L_G0, n, res)
    ex.down_i(L_LAB, labels, n)
    var inf = FP(unsafe_from_address=info)
    inf.unsafe_store(0, qf)
    inf.unsafe_store(1, Float32(levels))


# ------------------------------------------------------------------ Leiden drivers
def ld_drive[E: GExec](
    mut ex: E, n: Int, n_iterations: Int, quality: Int, seed: Int, res: Float32, labels: Int, info: Int,
    history: Int = 0, asym: Int = LD_ASYM_REFUSE,
) raises:
    """Leiden on the dense symmetric n x n input (module note "Leiden").
    labels[u] ends as original node u's community; info = [quality,
    iterations]. `history`: store_history's FitHistory (`_ld_iterate`).
    `asym` other than LD_ASYM_REFUSE (the caller found the input
    asymmetric: `graph_symmetry`): the input is a directed graph, loaded in
    its symmetrised form (`_ldd_dense_load`) and clustered with the
    directed null model (LD_ASYM_DIRECTED) or the undirected one."""
    var nnz = 0
    if asym != LD_ASYM_REFUSE:
        var directed = asym == LD_ASYM_DIRECTED
        var gd = _ldd_dense_load[True](ex, n, nnz, _ldd_scale(directed, quality), directed and quality == LD_MOD)
        _ld_run(ex, gd, n, nnz, n_iterations, quality, seed, res, labels, info, history, directed)
        return
    var g = _lv_dense_load[True](ex, n, nnz)
    _ld_run(ex, g, n, nnz, n_iterations, quality, seed, res, labels, info, history)


def _ldd_scale(directed: Bool, quality: Int) -> Float32:
    """The scale of the symmetrised weights: 1/2 (exact) for Significance with the directed null model, whose
    doubled pair counts are Significance's own on S / 2 (module note "Directed graphs"); else 1."""
    if directed and quality == LD_SIG:
        return Float32(0.5)
    return Float32(1)


def ld_drive_csr[E: GExec](
    mut ex: E, n: Int, nnz: Int, indptr: Int, indices: Int, vals: Int, has_vals: Int,
    n_iterations: Int, quality: Int, seed: Int, res: Float32, labels: Int, info: Int, history: Int = 0,
    asym: Int = LD_ASYM_REFUSE,
) raises:
    """Leiden from the caller's CSR (Louvain's loader and checks). `asym`
    other than LD_ASYM_REFUSE: an asymmetric adjacency (the loader's IC[5])
    is loaded again in its symmetrised form (`_ldd_csr_load`) and clustered
    with the directed null model (LD_ASYM_DIRECTED) or the undirected one
    (LD_ASYM_SYMMETRISED); a symmetric one runs as before, whatever the word."""
    var asymmetric = False
    var g = _lv_csr_load[True](ex, n, nnz, indptr, indices, vals, has_vals, asym, asymmetric)
    if asymmetric:
        var directed = asym == LD_ASYM_DIRECTED
        var entries = nnz
        var gd = _ldd_csr_load[True](ex, n, entries, indptr, indices, vals, has_vals, _ldd_scale(directed, quality),
                                     directed and quality == LD_MOD)
        _ld_run(ex, gd, n, entries, n_iterations, quality, seed, res, labels, info, history, directed)
        return
    _ld_run(ex, g, n, nnz, n_iterations, quality, seed, res, labels, info, history)


def ld_seed_word(seed: Int) -> Int:
    """The colouring's seed word from `random_state` (its low 32 bits
    hashed: 0 stays 0, Louvain's colouring)."""
    return Int(_prio(seed & 0xFFFFFFFF))


def _ld_kl_rebuild[E: GExec](mut ex: E, g: GA, q: GA, nn: Int) raises:
    """Significance / Surprise (lane ref-gaps-3): the internal weights of comm on graph q.n3 and the partition's
    globals 0 and 1 from scratch (the size totals current): zeroed, then each node's share added with the
    order-independent atomics; Surprise also the pair counts."""
    var z = g
    z.n1 = 0
    ex.run(LD_KGZ, 1, z)
    ex.run(LD_KMZ, nn, q)
    ex.run(LD_KMADD, nn, q)
    if g.n7 == LD_SUR:
        ex.run(LD_KS2ALL, nn, q)


def _ld_split[E: GExec, //, KQ: Int = 0](mut ex: E, g: GA, q: GA, nn: Int) raises:
    """Every Leiden quality (fix-native-rest, 2026-12-04; modularity, CPM and RBER joined the KL qualities the same
    day): every community of the moved partition on graph q.n3 becomes its connected parts, each labelled by its
    smallest node id, and the totals are rebuilt for the refinement (KQ != 0: also the internal weights and
    globals). The move phase takes neighbour communities only, so when a node that bridged two parts of its
    community leaves, the parts stay together with no edge between them; leidenalg's move also offers each node an
    empty community (Optimiser consider_empty_community, on by default), which a node with no edge into its
    community takes (its removal gain is positive under every quality here). Without it the 80-node Significance
    fixture ended with a 2-node community and no edge (x_neighbors_leiden_check kl_quality_of_labels). Splitting
    into connected parts gives the partition leidenalg's guarantee: every community connected; the refinement and
    the aggregation keep it so on the original graph. The propagation runs until a round changes no label (at most
    the largest part's diameter + 1 rounds)."""
    ex.run(LD_KCINIT, nn, q)
    var z = q
    z.n1 = 6
    while True:  # driver-loop: over the label-propagation rounds (each one launch and one flag read)
        ex.run(LV_ICZ, 1, z)
        ex.run(LD_KCPROP, nn, q)
        if ex.get_i(L_IC, 6) == 0:
            break
    ex.run(LD_KCSET, nn, q)
    _lv_rebuild(ex, g, nn)
    comptime if KQ == LD_DMOD:
        _ldd_rebuild(ex, g, nn)
    elif KQ != 0:
        _ld_kl_rebuild(ex, g, q, nn)


def _ld_kl_quality[E: GExec](mut ex: E, g: GA, gb: Int, nn: Int) raises -> Float32:
    """Significance / Surprise of comm on graph gb (totals, internal weights and globals current) into FV[1],
    read: `_lv_modularity`'s fold over the KL quality items."""
    var q = g
    q.n0 = nn
    q.n3 = gb
    ex.run(LD_KQV, nn, q)
    gp_fold(ex, g, L_VQ, L_FP, nn, L_FV, 1)
    return ex.get_f(L_FV, 1)


def _ld_quality[E: GExec, //, KQ: Int = 0](
    mut ex: E, g: GA, n: Int, res: Float32, labels_slot: Int,
) raises -> Float32:
    """The quality of the original graph under the labels in L_LAB
    (labels_slot == L_LAB) or L_BEST: sizes 1, node weights, the totals
    rebuilt, the blocked fold. KQ (lane ref-gaps-3): LD_SIG / LD_SUR also
    rebuild the internal weights and fold the KL quality; 0 is the code
    before. LD_DMOD: the input nodes' deltas, the signed totals rebuilt and
    the directed modularity. LD_SIGD (Significance of a directed graph, run
    on S / 2: module note "Directed graphs"): twice Significance's value,
    an exact doubling, so every comparison between two such values is the
    comparison of the halves."""
    comptime if KQ == LD_SIGD:
        return Float32(2) * _ld_quality[LD_SIG](ex, g, n, res, labels_slot)
    else:
        var q = g
        q.n0 = n
        q.n1 = 1
        q.n3 = L_G0
        q.x0 = res
        ex.run(LD_SZ1, n, q)
        ex.run(LD_DEG, n, q)
        if labels_slot == L_LAB:
            ex.run(LV_COPYI, n, q)
        else:
            ex.run(LD_COPYB, n, q)
        _lv_rebuild(ex, g, n)
        comptime if KQ == LD_DMOD:
            _ldd_pair(ex, g, D_0, D_N, n)
            _ldd_rebuild(ex, g, n)
            return _ldd_modularity(ex, g, L_G0, n, res)
        elif KQ != 0:
            _ld_kl_rebuild(ex, g, q, n)
            return _ld_kl_quality(ex, g, L_G0, n)
        else:
            return _lv_modularity[True](ex, g, L_G0, n, res)


def _ld_pass[E: GExec, //, KQ: Int = 0](mut ex: E, g: GA, n: Int, nnz: Int, res: Float32, mix: Int) raises:
    """One Leiden iteration (leidenalg `optimise_partition`) from the
    accepted labels (L_BEST) on G0; the labels of the original nodes end in
    L_LAB. Per level: the node weights and the totals of the current
    partition, the colouring, local moving (`_lv_sweeps`, no threshold),
    the refinement (one pass over the colours: `ld_refine_item` then
    `_ld_rapply`), the two renumberings; it stops when no refined
    community merged two nodes or every community is one refined
    community (leidenalg's `aggregate_further`), else the graph is
    aggregated on the refined partition (`_lv_aggregate`) and every
    aggregate node starts in its community, with its size."""
    var q = g
    q.n0 = n
    ex.run(LD_IOTA, n, q)
    ex.run(LD_SZ1, n, q)
    ex.run(LD_COPYB, n, q)
    comptime if KQ == LD_DMOD:
        # the directed modularity: the pass starts on the input graph's nodes, with their deltas
        _ldd_pair(ex, g, D_0, D_N, n)
    var gcur = L_G0
    var gnext = L_GA
    var nn = n
    var nnzc = nnz
    while True:
        q = g
        q.n0 = nn
        q.n1 = 0
        q.n3 = gcur
        q.x0 = res
        ex.run(LD_DEG, nn, q)
        _lv_rebuild(ex, g, nn)
        var qprev: Float32
        comptime if KQ == LD_DMOD:
            _ldd_rebuild(ex, g, nn)
            qprev = _ldd_modularity(ex, g, gcur, nn, res)
        elif KQ != 0:
            _ld_kl_rebuild(ex, g, q, nn)
            qprev = _ld_kl_quality(ex, g, gcur, nn)
        else:
            qprev = _lv_modularity[True](ex, g, gcur, nn, res)
        var cq = q
        cq.n2 = mix
        var coff = _lv_colour[True](ex, g, cq, nn)
        _ = _lv_sweeps[True, KQ](ex, g, q, nn, coff, qprev, Float32(0))
        # ---- the moved communities split into their connected parts (`_ld_split`, every quality), then the
        # refinement (the totals of the split partition are current)
        _ld_split[KQ](ex, g, q, nn)
        var rounds = len(coff) - 1
        comptime if KQ == LD_DMOD:
            # the directed modularity: the refinement's start and the refined signed totals (each a singleton's
            # delta), then per colour the directed merge item and the two applies
            ex.run(LD_RINIT, nn, q)
            _ldd_pair(ex, g, D_N, D_R, nn)
            for k in range(rounds):  # driver-loop: over the colours of the level's colouring
                var bk = Int(coff[k + 1]) - Int(coff[k])
                if bk == 0:
                    continue
                var mv = q
                mv.n1 = Int(coff[k])
                ex.run(LDD_REFINE, bk, mv)
                ex.run(LD_RAPPLY, bk, mv)
                ex.run(LDD_RAPPLY, bk, mv)
        elif KQ != 0:
            # lane ref-gaps-3: the KL refinement (its own items, the refined globals 2 and 3 zeroed first)
            var zr = g
            zr.n1 = 2
            ex.run(LD_KGZ, 1, zr)
            ex.run(LD_KRINIT, nn, q)
            for k in range(rounds):  # driver-loop: over the colours of the level's colouring
                var bk = Int(coff[k + 1]) - Int(coff[k])
                if bk == 0:
                    continue
                var mv = q
                mv.n1 = Int(coff[k])
                ex.run(LD_KREFINE, bk, mv)
                ex.run(LD_KRAPPLY, bk, mv)
                comptime if KQ == LD_SUR:
                    ex.run(LD_KRS2, bk, mv)
        else:
            ex.run(LD_RINIT, nn, q)
            for k in range(rounds):  # driver-loop: over the colours of the level's colouring
                var bk = Int(coff[k + 1]) - Int(coff[k])
                if bk == 0:
                    continue
                var mv = q
                mv.n1 = Int(coff[k])
                ex.run(LD_REFINE, bk, mv)
                ex.run(LD_RAPPLY, bk, mv)
        # ---- the communities renumbered, then the refined communities
        var ncp = _lv_renumber(ex, g, q, nn)
        ex.run(LD_PSAVE, nn, q)
        ex.run(LD_REFC, nn, q)
        var ncr = _lv_renumber(ex, g, q, nn)
        var ql = g
        ql.n0 = n
        if ncr == nn or ncp == ncr:
            ex.run(LD_LABP, n, ql)
            break
        ex.run(LV_LAB, n, ql)
        # ---- each aggregate node's community and size, then the graph
        var z = g
        z.n4 = L_SZN
        ex.run(GP_IZERO, ncr, z)
        ex.run(LD_PNEXT, nn, q)
        comptime if KQ == LD_DMOD:
            # each aggregate node's delta: the integer sum of its members' (comm is the renumbered refined partition)
            z.n4 = D_X
            ex.run(GP_IZERO, ncr, z)
            z.n4 = D_X + 1
            ex.run(GP_IZERO, ncr, z)
            var qx = g
            qx.n5 = D_X
            ex.run(LDD_ACC, nn, qx)
        var nnz2 = _lv_aggregate[True](ex, g, gcur, gnext, nnzc, ncr)
        var tg = gnext
        gnext = L_GB if tg == L_GA else L_GA
        gcur = tg
        nn = ncr
        nnzc = nnz2
        var qc = g
        qc.n0 = nn
        ex.run(LD_PCOPY, nn, qc)
        comptime if KQ == LD_DMOD:
            _ldd_pair(ex, g, D_X, D_N, nn)


def _ld_run[E: GExec](
    mut ex: E, g_in: GA, n: Int, nnz: Int, n_iterations: Int, quality: Int, seed: Int, res_in: Float32,
    labels: Int, info: Int, history: Int = 0, directed: Bool = False,
) raises:
    """`directed` (module note "Directed graphs"): G0 is the symmetrised form of a directed graph, loaded with the
    signed totals' slots when the quality is modularity and at half weights when it is Significance, and the
    quality named is its DIRECTED form: modularity runs `_ld_iterate[LD_DMOD]` after the input nodes' deltas are
    put in fixed point (the shift is known here), CPM runs at twice the resolution, RBER and Surprise run as they
    are, Significance runs `_ld_iterate[LD_SIGD]`. False is the run of before (two compares once per fit).

    Leiden's iterations over graph slot G0 (filled by either entry): m,
    the quantization shift (CPM: also bounded by the size total n), then
    iterations of `_ld_pass` from the accepted labels while the quality of
    the original graph rises (n_iterations < 0: until it does not, at most
    LD_MAX_ITER; else at most n_iterations). An iteration that does not
    raise it is dropped and ends the run.

    LD_RBER (lane ref-gaps-1): leidenalg's RBERVertexPartition,
    sum_c (e_c - res * p * C(N_c, 2)) with p = m / C(n, 2) the graph's
    density, is CPM with the resolution res * p (C(N_c, 2) and CPM's
    N_c^2 / 2 differ by N_c / 2, whose sum over the communities is the
    constant n / 2): the stages run as LD_CPM with that resolution, set
    once here from the m this function already reads. Every other quality
    word does the same work as before (one more compare, once per fit).

    LD_SIG / LD_SUR (lane ref-gaps-3): Significance and Surprise run their
    own compile-time variant of the iterations (`_ld_iterate[LD_SIG]` /
    `[LD_SUR]`: the KL items, module note "Leiden: Significance and
    Surprise"); sizes are their node weights (the shift bounded by n as
    CPM's), the density p = m / C(n, 2) rides in x0 and C(n, 2) in x1, set
    once here. Modularity, CPM and RBER run `_ld_iterate[0]`, the loop that
    was here, with two more compares once per fit."""
    var g = g_in
    var kl = quality == LD_SIG or quality == LD_SUR
    if kl and n >= LD_KL_MAX_N:
        raise Error("Leiden: Significance and Surprise take graphs of fewer than 2^26 nodes, got " + String(n))
    var cpm_like = quality == LD_CPM or quality == LD_RBER
    g.n7 = LD_CPM if cpm_like else quality
    var mtot = _lv_m_shift(ex, g, n)
    var shift = _lv_shift(mtot)
    if cpm_like or kl:
        shift = min(shift, _lv_shift(Float32(n) * Float32(0.5)))
    g.n6 = shift
    var res = res_in
    if quality == LD_RBER and n > 1:
        # the density in float64 on the host (IEEE: the same word on every column), rounded once
        res = Float32(Float64(res_in) * Float64(mtot) / (Float64(n) * Float64(n - 1) * 0.5))
    var mix = ld_seed_word(seed)
    var q = g
    q.n0 = n
    ex.run(LD_IOTA, n, q)
    ex.run(LD_KEEP, n, q)
    if directed and quality == LD_CPM:
        # sum_c (e_c - res N_c^2), the directed Constant Potts Model, is CPM on the symmetrised graph at 2 res
        res = Float32(2) * res
    if kl:
        # C(n, 2) and the density in float64 on the host (IEEE: the same words on every column), each rounded once;
        # p is x0, the slot the resolution takes under the other qualities (these have none)
        var pairs = Float64(n) * Float64(n - 1) * 0.5
        g.x1 = Float32(pairs)
        res = Float32(Float64(mtot) / pairs) if pairs > 0.0 else Float32(0)
        # on the base arguments too, so every stage built from g (the quality folds, the rebuilds) reads p
        g.x0 = res
        if quality == LD_SIG:
            if directed:
                _ld_iterate[LD_SIGD](ex, g, n, nnz, n_iterations, res, mix, labels, info, history)
            else:
                _ld_iterate[LD_SIG](ex, g, n, nnz, n_iterations, res, mix, labels, info, history)
        else:
            _ld_iterate[LD_SUR](ex, g, n, nnz, n_iterations, res, mix, labels, info, history)
        return
    if directed and quality == LD_MOD:
        # the input nodes' deltas in fixed point at the shift just set (g.n6), once per fit
        ex.run(LDD_NODE, n, q)
        _ld_iterate[LD_DMOD](ex, g, n, nnz, n_iterations, res, mix, labels, info, history)
        return
    _ld_iterate(ex, g, n, nnz, n_iterations, res, mix, labels, info, history)


def _ld_iterate[E: GExec, //, KQ: Int = 0](
    mut ex: E, g: GA, n: Int, nnz: Int, n_iterations: Int, res: Float32, mix: Int, labels: Int, info: Int,
    history: Int = 0,
) raises:
    """`_ld_run`'s iterations (moved here whole by lane ref-gaps-3 so the KL qualities get their compile-time
    variant; KQ = 0 is the loop as it was): the accepted labels' quality, then `_ld_pass` while the quality of
    the original graph rises; the accepted labels and [quality, iterations] out. `history` (store_history, lane
    w530-t11b): each iteration adds [the quality it reached (the value compared with the best so far), the
    iteration], the word `_ld_quality` already reads home; 0 keeps none."""
    var q = g
    q.n0 = n
    var qbest = _ld_quality[KQ](ex, g, n, res, L_BEST)
    var iters = 0
    var cap = n_iterations if n_iterations >= 0 else LD_MAX_ITER
    while iters < cap:
        comptime if KQ == LD_SIGD:
            # Significance of a directed graph: Significance's own pass on S / 2 (only the reported quality differs)
            _ld_pass[LD_SIG](ex, g, n, nnz, res, mix)
        else:
            _ld_pass[KQ](ex, g, n, nnz, res, mix)
        var qn = _ld_quality[KQ](ex, g, n, res, L_LAB)
        iters += 1
        if history != 0:
            history_at(history)[].add(Float64(qn), Float64(iters))  # store_history (lane w530-t11b)
        if not (qn > qbest):
            break
        qbest = qn
        ex.run(LD_KEEP, n, q)
    ex.down_i(L_BEST, labels, n)
    var inf = FP(unsafe_from_address=info)
    inf.unsafe_store(0, qbest)
    inf.unsafe_store(1, Float32(iters))


# ------------------------------------------------------------------ shared-nearest-neighbor driver
def sn_drive[E: GExec, W: Int = SN_W_JACCARD](
    mut ex: E, n: Int, nnz: Int, indptr: Int, indices: Int, k_uniform: Int, prune: Float32, cap: Int,
    out_indptr: Int, out_indices: Int, out_data: Int, info: Int,
) raises:
    """The shared-nearest-neighbor graph (module note at `sn_row_item`) of
    the neighbor lists: a CSR (indptr n + 1, indices nnz) or, when
    k_uniform > 0, an (n, k_uniform) index array whose row offsets are
    made on the executor (`_sn_kip`). The transpose is PageRank's CSR
    stages (one sort of the (column, entry) keys); the rows are counted,
    scanned and filled by `sn_row_item`. info (int32 x 2): [0] the number
    of entries of the result, [1] 1 when it exceeds `cap` (then nothing is
    written and the caller runs again with that room). The result is a
    symmetric CSR (out_indptr n + 1, out_indices / out_data info[0]) with
    every row's columns ascending and its diagonal (|N(i)| > 0) at 1. W (lane spatial-3) picks the weight
    at compile time (SN_W_COSINE: the cosine rows of spatial_neighbors' transform='cosine')."""
    comptime row_stage = SN_ROW_COS if W == SN_W_COSINE else SN_ROW
    var nbs = gp_scan_blocks(n)
    var lb = Lay(SN_NSLOT)
    lb.i(P_CNT, n + 1)
    lb.i(P_PART, nbs + 1)
    lb.i(P_DG, n)
    lb.i(P_ROWS, nnz)
    lb.f(P_RS, n)
    lb.f(P_VALS, nnz)
    lb.i(P_IP, n + 1)
    lb.i(P_IDX, nnz)
    lb.f(P_W, 1)
    lb.i(P_SRC, nnz)
    lb.l(P_KA, nnz)
    lb.l(P_KB, nnz)
    lb.i(P_IC, 4)
    lb.i(SN_PTR, nnz)
    lb.i(SN_OFF, n + 1)
    lb.i(SN_PART, nbs + 1)
    lb.i(SN_COL, cap)
    lb.f(SN_VAL, cap)
    var g = ex.alloc(lb)
    var q = g
    q.n0 = n
    if k_uniform > 0:
        q.n4 = k_uniform
        ex.run(SN_KIP, n + 1, q)
    else:
        ex.up_i(P_IP, indptr, n + 1)
    if nnz > 0:
        ex.up_i(P_IDX, indices, nnz)
    var z = g
    z.n4 = P_IC
    ex.run(GP_IZERO, 4, z)
    # the transpose: PageRank's CSR-entry stages, unweighted (n1 = 1, n3 = 0)
    var c = g
    c.n0 = n
    c.n1 = 1
    c.n2 = nnz
    c.n3 = 0
    ex.run(PR_CSR_ROW, n, c)
    var ic = ex.get_is(P_IC, 2)
    if Int(ic[1]) != 0:
        raise Error("shared_neighbors_graph: a neighbor index is outside [0, n)")
    if nnz > 0:
        c.n4 = gp_sort(ex, g, P_KA, P_KB, nnz)
    else:
        c.n4 = P_KA
    ex.run(PR_CSR_OFF, n + 1, c)
    ex.run(PR_CSR_FILL, nnz, c)
    # count, scan, fill
    var r = g
    r.n0 = n
    r.n5 = 0
    r.x0 = prune
    ex.run(row_stage, n, r)
    var dup = ex.get_is(P_IC, 3)
    if Int(dup[2]) != 0:
        raise Error("shared_neighbors_graph: a node appears twice among one node's neighbors")
    gp_scan(ex, g, SN_OFF, SN_PART, n)
    var total = ex.get_i(SN_OFF, n)
    var inf = IP(unsafe_from_address=info)
    inf.unsafe_store(0, Int32(total))
    if total > cap:
        inf.unsafe_store(1, Int32(1))
        return
    inf.unsafe_store(1, Int32(0))
    r.n5 = 1
    ex.run(row_stage, n, r)
    ex.down_i(SN_OFF, out_indptr, n + 1)
    if total > 0:
        ex.down_i(SN_COL, out_indices, total)
        ex.down_f(SN_VAL, out_data, total)


# ------------------------------------------------------------------ PhenoGraph graph driver
def ph_drive[E: GExec](
    mut ex: E, n: Int, nnz: Int, indptr: Int, indices: Int, k_uniform: Int, form: Int,
    out_indptr: Int, out_indices: Int, out_data: Int, info: Int, dist: Int = 0, squared: Int = 0,
) raises:
    """`form`: PH_FORM_MEAN (0) and PH_FORM_PRODUCT (1) are the `prune` word of before; PH_FORM_DIRECTED (2,
    directed=True) leaves every row as its own list, so the result is not symmetric. `dist` (an address, nnz
    float32, one per entry of the lists; 0: the Jaccard weights): jaccard=False, the Gaussian kernel of each
    entry's distance (`_ph_gauss`; `squared` 1 when the values are squared distances), merged by
    `ph_gauss_row_item`; a distance that is negative or not a number is refused.

    PhenoGraph's symmetrized Jaccard graph (module note at `ph_row_item`)
    of the neighbor lists: a CSR (indptr n + 1, indices nnz) or, when
    k_uniform > 0, an (n, k_uniform) index array (`_sn_kip` makes its
    offsets). The transpose is `sn_drive`'s (PageRank's CSR stages, one sort
    of the (column, entry) keys); then one item per row sorts its list
    (`_ph_sort`) and the rows are counted, scanned and filled
    (`ph_row_item`). Every entry of the result is an entry of N(i) or of
    N^T(i), so 2 * nnz entries always hold it (out_indices / out_data have
    that room). info (int32 x 1): the number of entries. The result is a
    symmetric CSR (out_indptr n + 1) with every row's columns ascending and
    no diagonal."""
    var nbs = gp_scan_blocks(n)
    var gauss = dist != 0
    var lb = Lay(PH_NSLOT_G)
    lb.i(P_CNT, n + 1)
    lb.i(P_PART, nbs + 1)
    lb.i(P_DG, n)
    lb.i(P_ROWS, nnz)
    lb.f(P_RS, n)
    lb.f(P_VALS, nnz)
    lb.i(P_IP, n + 1)
    lb.i(P_IDX, nnz)
    lb.f(P_W, nnz if gauss else 1)
    lb.i(P_SRC, nnz)
    lb.l(P_KA, nnz)
    lb.l(P_KB, nnz)
    lb.i(P_IC, 4)
    lb.i(SN_OFF, n + 1)
    lb.i(SN_PART, nbs + 1)
    lb.i(SN_COL, 2 * nnz)
    lb.f(SN_VAL, 2 * nnz)
    lb.i(PH_SN, nnz)
    lb.i(PH_DEG, n)
    if gauss:
        lb.f(PH_W, nnz)
    var g = ex.alloc(lb)
    var q = g
    q.n0 = n
    if k_uniform > 0:
        q.n4 = k_uniform
        ex.run(SN_KIP, n + 1, q)
    else:
        ex.up_i(P_IP, indptr, n + 1)
    if nnz > 0:
        ex.up_i(P_IDX, indices, nnz)
        if gauss:
            ex.up_f(P_W, dist, nnz)
    var z = g
    z.n4 = P_IC
    ex.run(GP_IZERO, 4, z)
    # the transpose: PageRank's CSR-entry stages, unweighted (n1 = 1, n3 = 0)
    var c = g
    c.n0 = n
    c.n1 = 1
    c.n2 = nnz
    c.n3 = 0
    ex.run(PR_CSR_ROW, n, c)
    var ic = ex.get_is(P_IC, 2)
    if Int(ic[1]) != 0:
        raise Error("PhenoGraph: a neighbor index is outside [0, n)")
    if nnz > 0:
        c.n4 = gp_sort(ex, g, P_KA, P_KB, nnz)
    else:
        c.n4 = P_KA
    ex.run(PR_CSR_OFF, n + 1, c)
    ex.run(PR_CSR_FILL, nnz, c)
    # each row's list sorted (P_KA is scratch from here), then count, scan, fill
    var row_stage = PH_ROW
    if gauss:
        # the kernel weights of the transposed lists while their sorted keys are still whole, then of the rows
        var w = c
        w.n7 = squared
        ex.run(PH_TW_G, nnz, w)
        ex.run(PH_SORT_G, n, w)
        row_stage = PH_ROW_G
    else:
        ex.run(PH_SORT, n, g)
    var dup = ex.get_is(P_IC, 4 if gauss else 3)
    if Int(dup[2]) != 0:
        raise Error("PhenoGraph: a node appears twice among one node's neighbors")
    if gauss and Int(dup[3]) != 0:
        raise Error("PhenoGraph: a distance of the neighbor graph is negative or not a number (jaccard=False "
                    "reads the stored distances)")
    var r = g
    r.n0 = n
    r.n5 = 0
    r.n6 = form
    if not gauss and form == PH_FORM_DIRECTED:
        # the Jaccard rows as they are (`ph_row_item[True]`): no prune word
        row_stage = PH_ROW_DJ
        r.n6 = 0
    ex.run(row_stage, n, r)
    gp_scan(ex, g, SN_OFF, SN_PART, n)
    var total = ex.get_i(SN_OFF, n)
    IP(unsafe_from_address=info).unsafe_store(0, Int32(total))
    r.n5 = 1
    ex.run(row_stage, n, r)
    ex.down_i(SN_OFF, out_indptr, n + 1)
    if total > 0:
        ex.down_i(SN_COL, out_indices, total)
        ex.down_f(SN_VAL, out_data, total)


# ------------------------------------------------------------------ PAGA driver
def _pg_layout(mut lb: Lay, n: Int, nnz: Int, c: Int):
    """PAGA's slots: graph G0 and the loaders' words, the labels, the c x c
    words."""
    lb.i(L_G0, n + 1)
    lb.i(L_G0 + 1, nnz)
    lb.i(L_G0 + 2, nnz)
    lb.f(L_G0 + 3, nnz)
    lb.i(L_PART, gp_scan_blocks(n) + 1)
    lb.i(L_LAB, n)
    lb.i(L_IC, 8)
    lb.i(PG_LAB, n)
    lb.i(PG_CNT, c * c)
    lb.i(PG_NS, c)
    lb.i(PG_ES, c)
    lb.l(PG_EK, c * c)
    lb.l(PG_W, c * c)
    lb.f(PG_CON, c * c)
    lb.f(PG_TREE, c * c)


def pg_drive[E: GExec](
    mut ex: E, n: Int, nnz: Int, csr: Bool, indptr: Int, indices: Int, labels: Int, cap: Int,
    conn: Int, tree: Int, sizes: Int, info: Int,
) raises:
    """PAGA (module note at `pg_stat_item`) of the graph (the dense n x n
    input held by the executor, or the caller's CSR: indptr n + 1, indices
    nnz) and the int32 labels (n). The group count c is the largest label
    plus one (an atomic max on the executor). info (int32 x 2): [0] c,
    [1] 1 when c * c exceeds `cap` (nothing else is done: the caller runs
    again with that room). Out: conn and tree (c x c float32, row-major,
    symmetric), sizes (c int32)."""
    var la = Lay(PG_NSLOT)
    la.i(PG_LAB, n)
    la.i(L_IC, 8)
    var g = ex.alloc(la)
    ex.up_i(PG_LAB, labels, n)
    var z = g
    z.n4 = L_IC
    ex.run(GP_IZERO, 8, z)
    ex.run(PG_LMAX, n, g)
    var ic = ex.get_is(L_IC, 2)
    if Int(ic[1]) != 0:
        raise Error("PAGA: a group label is negative")
    var c = Int(ic[0])
    var inf = IP(unsafe_from_address=info)
    inf.unsafe_store(0, Int32(c))
    if c * c > cap:
        inf.unsafe_store(1, Int32(1))
        return
    inf.unsafe_store(1, Int32(0))
    # graph slot G0 by Louvain's loaders, every stored edge once
    var m = nnz
    if csr:
        var lb = Lay(PG_NSLOT)
        _pg_layout(lb, n, nnz, c)
        g = ex.alloc(lb)
        ex.up_i(L_G0, indptr, n + 1)
        if nnz > 0:
            ex.up_i(L_G0 + 2, indices, nnz)
        var q = g
        q.n0 = n
        q.n1 = 1
        q.n4 = L_IC
        ex.run(GP_IZERO, 8, q)
        ex.run(LV_CSRSRC, n, q)
        var ck = ex.get_is(L_IC, 4)
        if Int(ck[3]) != 0:
            raise Error("PAGA: a column index of the CSR adjacency is outside [0, n)")
    else:
        var lc = Lay(PG_NSLOT)
        lc.i(L_G0, n + 1)
        lc.i(L_PART, gp_scan_blocks(n) + 1)
        lc.i(L_LAB, n)
        g = ex.alloc(lc)
        var q0 = g
        q0.n0 = n
        ex.run(LV_ROWCNT, n, q0)
        gp_scan(ex, g, L_G0, L_PART, n)
        m = ex.get_i(L_G0, n)
        var lb = Lay(PG_NSLOT)
        _pg_layout(lb, n, m, c)
        g = ex.alloc(lb)
        var q = g
        q.n0 = n
        ex.run(LV_ROWCNT, n, q)
        gp_scan(ex, g, L_G0, L_PART, n)
        ex.run(LV_FILL, n, q)
    ex.up_i(PG_LAB, labels, n)
    var zc = g
    zc.n4 = PG_CNT
    ex.run(GP_IZERO, c * c, zc)
    zc.n4 = PG_NS
    ex.run(GP_IZERO, c, zc)
    var s = g
    s.n0 = n
    s.n1 = c
    s.n6 = 0
    ex.run(PG_EDGE, n, s)
    ex.run(PG_ST_ES, c, s)
    ex.run(PG_STAT, c * c, s)
    for k in range(c):  # driver-loop: over the groups of the widest-path closure (one launch per round)
        var f = s
        f.n4 = k
        ex.run(PG_FW, c * c, f)
    ex.run(PG_ST_TREE, c * c, s)
    if c > 0:
        ex.down_f(PG_CON, conn, c * c)
        ex.down_f(PG_TREE, tree, c * c)
        ex.down_i(PG_NS, sizes, c)
    _ = m


# ------------------------------------------------------------------ labels by size driver
def sr_drive[E: GExec](mut ex: E, n: Int, c: Int, labels: Int) raises:
    """Renumber the labels (int32 n, in place; numbered 0 .. c - 1 by first
    occurrence) by community size, the largest 0, ties to the community
    whose first member comes first: sizes by atomics, one unique-key sort
    of the c communities, one gather."""
    if n <= 0 or c <= 0:
        return
    # lane sc-cyto-2: the stages moved into `_sr_ranked` (inlined; the same
    # launches in the same order), which the PhenoGraph cut shares.
    _ = _sr_ranked(ex, n, c, labels)
    ex.down_i(SR_LAB, labels, n)


def sr_cut_drive[E: GExec](mut ex: E, n: Int, c: Int, labels: Int, min_size: Int, info: Int) raises:
    """`sr_drive`, then PhenoGraph's `sort_by_size` cut (lane sc-cyto-2): a
    community of min_size members or fewer is labelled -1 (phenograph's code,
    cluster.py:79-80; api-gaps-sc, was "fewer than"). Sizes descend
    with the labels, so the kept communities are labels 0 .. kept - 1;
    info (int32 x 1) receives kept."""
    var inf = IP(unsafe_from_address=info)
    if n <= 0 or c <= 0:
        inf.unsafe_store(0, Int32(0))
        return
    var q = _sr_ranked(ex, n, c, labels)
    var z = q
    z.n4 = SR_RK
    ex.run(GP_IZERO, 1, z)
    q.n6 = min_size
    ex.run(PH_CUTK, c, q)
    ex.run(PH_CUT, n, q)
    var kept = ex.get_i(SR_RK, 0)
    ex.down_i(SR_LAB, labels, n)
    inf.unsafe_store(0, Int32(kept))


@always_inline
def _sr_ranked[E: GExec](mut ex: E, n: Int, c: Int, labels: Int) raises -> GA:
    """`sr_drive`'s stages up to the gather (n > 0, c > 0): the labels in
    SR_LAB renumbered by size on the executor; the returned stage arguments
    carry n0 = n, n1 = c and the sorted keys' slot in n4."""
    var lb = Lay(SR_NSLOT)
    lb.i(SR_LAB, n)
    lb.i(SR_SZ, c)
    lb.l(SR_KA, c)
    lb.l(SR_KB, c)
    lb.i(SR_RK, c)
    var g = ex.alloc(lb)
    ex.up_i(SR_LAB, labels, n)
    var q = g
    q.n0 = n
    q.n1 = c
    q.n4 = SR_SZ
    ex.run(GP_IZERO, c, q)
    ex.run(SR_SIZE, n, q)
    ex.run(SR_KEY, c, q)
    q.n4 = gp_sort(ex, g, SR_KA, SR_KB, c)
    ex.run(SR_RANK, c, q)
    ex.run(SR_APPLY, n, q)
    return q
