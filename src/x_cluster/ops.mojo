# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CLUSTER LANE'S TWO-COLUMN SEAM (lane/algos-cluster).

Every fit in `x_cluster/` is ONE generic driver over this trait. The GPU
binding instantiates it with `x_cluster.device_ops.DeviceOps` (buffers on the
device, each primitive one kernel); the CPU host binding with
`x_cluster.host.host_ops.HostOps` (the same bodies in plain loops). The driver
itself (sampling, sorting, the sequential loops) is host code compiled once per
binding from the same source. Arrays live in numbered SLOTS so the device keeps
them resident between primitives.
"""
from x_cluster.bodies import SplitMix64
from cluster.plus_plus_cells import KmeansPlusPlusOps


trait ClusterOps(KmeansPlusPlusOps):
    # lane w520-s3a: the k-means++ seeding's primitives (put, zeros_i, alloc, get_i, set_i, gather_rows, sqdist,
    # kpp_pot0, kpp_draw_search, kpp_choose) are declared by KmeansPlusPlusOps (cluster/plus_plus_cells.mojo, the one
    # seeding body KMeans, MiniBatchKMeans, BisectingKMeans, BGMM and kmeans_plusplus run), which this trait refines
    def sum_ff(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int) raises -> Float64:
        """The float-float fold (cluster/plus_plus_cells.mojo) of n elements of `mode` over
        slots a, b, c (-1 when unused), as a double."""
        ...

    def put_i(mut self, v: List[Int32]) raises -> Int:
        ...

    def zeros(mut self, n: Int) raises -> Int:
        ...

    def get(mut self, slot: Int, n: Int) raises -> List[Float32]:
        """The first `n` values of a float slot."""
        ...

    def emit(mut self, slot: Int, n: Int, word: Int) raises:
        """The first `n` values of a float slot into the hand-off slot the negative `word` names (core/fold_x_word.mojo),
        device to device, waited (audit w1025a). The host column makes no hand-off slot and refuses."""
        ...

    def emit_i(mut self, slot: Int, n: Int, word: Int) raises:
        """`emit` of an int slot: labels into a hand-off slot of int32 words, copied as integers (lane w1132b)."""
        ...

    def leave_to(mut self, word: Int):
        """THE LABELS OF A FIT_PREDICT (lane w1149): the negative word of the hand-off slot of int32 words this fit's labels
        are left in (`leave_i`), 0 none. Said once, by the entry, before the fit. The host column has no slot and none is
        named to it."""
        ...

    def leave_i(mut self, slot: Int, n: Int) raises:
        """The fit's `n` labels are final in the int slot `slot`: into the slot `leave_to` named, device to device. Beside the
        fit's read of them, which labels_ is. One compare for every other fit."""
        ...

    def leave_rows(mut self, n: Int, each: Bool) raises:
        """`leave_i` for a fit that ends before it has labels in a slot (an AffinityPropagation of equal similarities): each
        row its own number (`each`), or 0 for every row, made where they are left. One compare without such a slot."""
        ...

    def left(self) -> Bool:
        """Whether `leave_i` wrote the slot `leave_to` named."""
        ...

    def gets(mut self, slots: List[Int], ns: List[Int]) raises -> List[List[Float32]]:
        """The first ns[q] values of each float slot slots[q], read together
        (the device waits once)."""
        ...

    def get_if(
        mut self, islot: Int, ni: Int, fslot: Int, nf: Int, mut oi: List[Int32], mut of: List[Float32]
    ) raises:
        """`get_i(islot, ni)` and `get(fslot, nf)` read together."""
        ...

    def set(mut self, slot: Int, v: List[Float32]) raises:
        """Overwrite the first len(v) values of a float slot."""
        ...

    def nearest(mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, labels: Int, dist: Int) raises:
        """labels[i], dist[i] = nearest row of b to a[i] (`bodies.nearest_row`)."""
        ...

    def sqrt(mut self, x: Int, n: Int) raises:
        ...

    def sqrt_within(mut self, x: Int, n: Int, bound2: Float32) raises:
        """The first n squared distances rooted, infinite beyond `bound2` (`bodies.sqrt_within_cell`)."""
        ...

    def core_ties(mut self, dm: Int, n: Int, k: Int, max_eps: Float32, core: Int) raises:
        """The core distances that equal `max_eps`, settled by the n x n distances `dm` (`bodies.core_tie_cell`)."""
        ...

    def flush(mut self, x: Int, n: Int) raises:
        """x[i] = ftz(x[i]) for the first n values (`bodies.flush_cell`)."""
        ...

    def settle(mut self) raises:
        """Wait for every queued operation (the device column's one
        synchronization; nothing on the host column, whose operations
        complete when they return). Called once before a fit loop's clock so
        the loop region holds no queued setup work (lane alm-left)."""
        ...

    def kth(mut self, m: Int, n_rows: Int, n_cols: Int, k: Int, dst: Int) raises:
        """out[r] = k-th smallest of row r (an exact selection over the magnitude bits, DEVIATION 5103)."""
        ...

    def meanshift(
        mut self, x: Int, n: Int, d: Int, bw2: Float32, stop: Float32, max_iter: Int,
        centers: Int, ns: Int, scratch: Int, intensity: Int, iters: Int,
    ) raises:
        """`bodies.meanshift_seed` for every seed; `bw2` the SQUARED bandwidth."""
        ...

    def ap_r(mut self, s: Int, a: Int, r: Int, n: Int, damping: Float32) raises:
        ...

    def ap_a(mut self, r: Int, a: Int, n: Int, damping: Float32) raises:
        ...

    def ap_noise(mut self, s: Int, m: Int, seed: UInt64) raises:
        """The tie noise on the first m cells of S (`bodies.ap_noise_cell`)."""
        ...

    def ap_e(mut self, a: Int, r: Int, n: Int, e: Int) raises:
        """e[i] = A[i, i] + R[i, i] > 0 (`bodies.ap_exemplar_cell`)."""
        ...

    def descend(mut self, x: Int, n: Int, d: Int, centers: Int, nodes: Int, labels: Int) raises:
        """labels[i] = the leaf row i reaches (`bodies.tree_descend`)."""
        ...

    def kmeans(
        mut self, x: List[Float32], n: Int, d: Int, k: Int, max_iter: Int, tol: Float64,
        seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32], mut labels: List[Int32],
        weights: List[Float32] = List[Float32](),
    ) raises -> Float64:
        """The repository's k-means (cuVS's fit_predict): `cluster/estimator.mojo::
        kmeans_fit` on the device, `cluster/host/kmeans_oracle.mojo::
        host_kmeans_fit` on the host, the pair the kmeans identity lanes hold
        bit for bit. Returns the inertia; `centers` k x d and `labels` n."""
        ...

    def kmeans_slot(
        mut self, xs: Int, n: Int, d: Int, k: Int, max_iter: Int, tol: Float64,
        seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32], mut labels: List[Int32], ws: Int = -1,
    ) raises -> Float64:
        """`kmeans` over the n x d words of float slot `xs` (lane vdf-scope-cluster7: X already in
        the ops, a model-selection fold's or the caller's one upload): the same words in, the same result. `ws`: the
        float slot of the n sample weights (-1: unit weights)."""
        ...

    def center_cols(mut self, x: Int, n: Int, d: Int, mean: Int, dst: Int) raises:
        """mean (d) = each column's float32 mean of x (n x d row-major), the
        `post_bodies.ff_col_fold_host` float-float fold and `ff_mean_cell`;
        dst (n x d) = `post_bodies.center_cell`(x, mean) (lane
        fix-c1-cluster: BisectingKMeans' centering on the device)."""
        ...

    def kmeans_rows(
        mut self, sub: Int, x: List[Float32], rows: List[Int], d: Int, k: Int, max_iter: Int,
        tol: Float64, seed: UInt64, n_init: Int, init: Int, mut centers: List[Float32],
        mut labels: List[Int32],
    ) raises -> Float64:
        """`kmeans` (unit weights) of the rows `rows` of the host matrix `x`
        in that order, whose gathered copy is the slot `sub` (both columns
        fit that slot; `x` is only kept alive and may be a one-word
        placeholder). The same words as `kmeans` on the gathered list
        (lane/neural-pass108)."""
        ...

    def shrink(mut self, slot: Int) raises:
        """Releases a float slot's storage (its index stays valid, one word)."""
        ...

    def empty(mut self, n: Int) raises -> Int:
        """A float slot of n words with no defined contents (the caller
        writes every word before reading one)."""
        ...

    # lane w913b: a function's array read where its caller has it (x_cluster/lent_slots.mojo). Once per array of a call
    def lend(mut self, address: Int, n: Int, there: Bool) raises -> Int:
        """A float slot of the caller's n float32 words at `address`, which no primitive writes: the device words
        themselves (`there`), else a copy made by one upload."""
        ...

    def lend_i(mut self, address: Int, n: Int, there: Bool) raises -> Int:
        """`lend` of n int32 words."""
        ...

    def at(mut self, slot: Int) -> Int:
        """The address of a float slot's words, in the column's own memory."""
        ...

    def at_i(mut self, slot: Int) -> Int:
        """The same of an int slot."""
        ...

    def gauss_q(mut self, x: Int, n: Int, d: Int, means: Int, pchol: Int, kc: Int, dst: Int) raises:
        """dst (n x kc) = the Mahalanobis squares (`bodies.gauss_q_cell`)."""
        ...

    def resp(mut self, q: Int, c: Int, n: Int, kc: Int, lpn: Int) raises:
        """In place: q -> log responsibilities; lpn = the row log-sum-exp
        (`bodies.resp_row`)."""
        ...

    def exp(mut self, src: Int, dst: Int, n: Int) raises:
        ...

    # ---------------------------------------------------------------- Harmony (lane sc-stats-1, 2026-11-28)
    # One body each in x_cluster/harmony_bodies.mojo; the driver is x_cluster/harmony.mojo.

    def hm_codes(mut self, raw: Int, offsets: Int, n: Int, c: Int, dst: Int) raises:
        """Int slot dst (n x c) = the global level codes of the covariate-major int slot raw (`hm_codes_cell`)."""
        ...

    def hm_rownorm(mut self, src: Int, n: Int, d: Int, dst: Int) raises:
        """dst rows = src rows over their L2 norms (`hm_rownorm_row`); in place allowed."""
        ...

    def hm_counts(mut self, codes: Int, n: Int, c: Int, nb: Int, dst: Int, parts: Int) raises:
        """dst (nb floats) = the cells at each batch level of the int slot `codes` (n x c) (`hm_count_part`, then
        `hm_count_fold`). `parts`: a float slot of `hm_parts_words` words, scratch (here and below)."""
        ...

    def hm_scale(mut self, dist: Int, n: Int, k: Int, sigma: Float32, dst: Int, normalize: Bool) raises:
        """dst (n x k) = exp(-dist / sigma - row max), row-normalized with `normalize` (`hm_scale_row`)."""
        ...

    def hm_eo(
        mut self, r: Int, codes: Int, pr: Int, n: Int, k: Int, c: Int, nb: Int, e: Int, o: Int, parts: Int
    ) raises:
        """E, O (k x nb) of the soft assignments R (`hm_eo_part`, then `hm_eo_fold`)."""
        ...

    def hm_block_eo(
        mut self, r: Int, codes: Int, pr: Int, n: Int, k: Int, c: Int, nb: Int, a: Int, c0: Int, lo: Int, hi: Int,
        sign: Float32, e: Int, o: Int, parts: Int,
    ) raises:
        """E, O += sign times one update block's share (`hm_eo_part`, then `hm_block_eo_fold`)."""
        ...

    def hm_block_r(
        mut self, sd: Int, e: Int, o: Int, codes: Int, theta: Int, n: Int, k: Int, c: Int, nb: Int, a: Int,
        c0: Int, lo: Int, hi: Int, r: Int,
    ) raises:
        """R of one update block's cells with the diversity penalty (`hm_block_r_cell`)."""
        ...

    def hm_objective_cells(
        mut self, r: Int, dist: Int, e: Int, o: Int, codes: Int, theta: Int, n: Int, k: Int, c: Int, nb: Int,
        sigma: Float32, dst: Int,
    ) raises:
        """dst (n) = each cell's share of the objective (`hm_objective_row`)."""
        ...

    def hm_ridge(
        mut self, r: Int, z: Int, codes: Int, lamb: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, am: Int,
        rhs: Int, parts: Int,
    ) raises:
        """The per-cluster ridge systems: am (k x b1 x b1), rhs (k x b1 x d) (`hm_ridge_a_part` / `_fold`,
        `hm_ridge_rhs_part` / `_fold`)."""
        ...

    def hm_solve(mut self, am: Int, rhs: Int, k: Int, b1: Int, d: Int, w: Int, y: Int) raises:
        """am <- its Cholesky factors (`hm_chol_block`), then w (k x b1 x d) = the solutions and y (k x d) their
        intercept rows, the intercepts then zeroed in w (`hm_solve_cell`)."""
        ...

    def hm_correct(
        mut self, z: Int, r: Int, w: Int, codes: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, dst: Int
    ) raises:
        """dst (n x d) = Z minus the mixture of experts' batch terms (`hm_correct_cell`)."""
        ...

    def hm_reference(mut self, codes: Int, reflev: Int, n: Int, c: Int, moe: Int, refc: Int) raises:
        """Lane flowsom-1 (Harmony reference_values): the ridge design codes moe (int, n x c; a reference level -1)
        and the reference-cell flags refc (int, n) of the level codes and the reference levels reflev (int, nb)
        (`hm_reference_cell`). Called only by a fit given reference values."""
        ...

    def hm_ridge_ref(
        mut self, r: Int, z: Int, moe: Int, refc: Int, lamb: Int, n: Int, k: Int, d: Int, c: Int, b1: Int, am: Int,
        rhs: Int, parts: Int,
    ) raises:
        """`hm_ridge` of the design with reference values (lane flowsom-1): the same folds over `hm_ridge_a_part[True]`
        and `hm_ridge_rhs_part[True]` on the design codes moe and the flags refc. Called only by a fit given
        reference values."""
        ...

    # ---------------------------------------------------------------- FlowSOM (lane flowsom-1, 2026-11-29)
    # One body each in x_cluster/flowsom_bodies.mojo; the driver is x_cluster/flowsom.mojo. Methods only the
    # FlowSOM driver calls: no existing primitive changed.

    def fs_scale(mut self, src: Int, n: Int, d: Int, w: Int, divide: Bool, dst: Int) raises:
        """dst (n x d) = src times (divide: over) the column weights w (`fs_scale_cell`); in place allowed."""
        ...

    def fs_grid(mut self, xdim: Int, m: Int, dst: Int) raises:
        """dst (m x m) = the chebyshev distance of the units' grid positions (`fs_grid_cell`)."""
        ...

    def fs_online(
        mut self, x: Int, n: Int, d: Int, codes: Int, m: Int, nhbr: Int, distf: Int, gauss: Bool, s0: Int, s1: Int,
        niter: Int, seed: UInt64, a0: Float32, a1: Float32, r0: Float32, r1: Float32,
    ) raises:
        """Steps [s0, s1) of the online SOM (R FlowSOM's `som.c` order): step s draws row `fs_draw(seed, s, n)`,
        finds its nearest code (`fs_nearest`) and moves every code by `fs_hood` of its map distance to it at the
        radius and rate of `fs_sched(., ., s, niter)` (`fs_online_update`). Sequential in s by the algorithm;
        each step's codes in parallel."""
        ...

    def fs_assign(
        mut self, x: Int, n: Int, d: Int, codes: Int, m: Int, distf: Int, labels: Int, dist: Int, report: Bool
    ) raises:
        """labels (int, n), dist (n) = each row's nearest code and its distance (`fs_assign_row`)."""
        ...

    def fs_spread(mut self, x: Int, n: Int, d: Int, m: Int, first: Int, near: Int, picks: Int) raises:
        """picks (int, m) = m well-spread rows of x: `first`, then each time the row farthest from those picked
        (`fs_spread_row`); near: a float slot of n words."""
        ...

    def fs_code_sums(mut self, x: Int, n: Int, d: Int, labels: Int, m: Int, sums: Int, parts: Int) raises:
        """sums (m x (d + 1)) = each code's assigned rows' feature sums and count (`fs_sums_part`, then
        `fs_fold_cell`). `parts`: a float slot of `fs_sums_words(n, m, d)` words."""
        ...

    def fs_batch(mut self, sums: Int, m: Int, d: Int, nhbr: Int, thr: Float32, gauss: Bool, codes: Int) raises:
        """codes (m x d) = the neighbourhood means of the code sums (`fs_batch_cell`)."""
        ...

    def fs_moments(mut self, x: Int, n: Int, d: Int, mean: Int, cov: Int, parts: Int) raises:
        """mean (d) and the covariance cov (d x d, divisor n - 1) of x (`fs_colsum_part` / `fs_cov_part`, then
        `fs_scaled_fold_cell`). `parts`: a float slot of `fs_moment_words(n, d)` words."""
        ...

    def fs_pca_grid(mut self, cov: Int, mean: Int, d: Int, xdim: Int, ydim: Int, work: Int, codes: Int) raises:
        """codes (xdim ydim x d) = the PCA grid of the mean and the two leading axes of cov (FS_PCA_ITERS power
        iterations each, the second on the deflated matrix; `fs_pca_code_cell`). `work`: d * d + 4 * d + 8 words."""
        ...

    def fs_mst(mut self, codes: Int, m: Int, d: Int, parent: Int, order: Int, key: Int, intree: Int) raises:
        """Prim's minimum spanning tree of the codes from code 0 by euclidean distance in THE MST order (lane w530-t7:
        hierarchy/checks/edge_order.mojo `triple_less`, every MST arm's): order (int, m) the nodes
        as added (the lowest squared length, the lowest node on a tie), parent (int, m) each node's tree parent
        (-1 at node 0), key (m) its squared edge length (`fs_prim_relax`). Sequential in its m steps by the
        algorithm; each step's nodes in parallel. `intree`: an int slot of m words, scratch."""
        ...

    def fs_hops(mut self, parent: Int, m: Int, depth: Int, dst: Int) raises:
        """dst (m x m) = the tree edges between every two nodes of `parent` (`fs_depth_cell`, then
        `fs_hops_cell`); `depth`: an int slot of m words, scratch."""
        ...

    def fs_consensus(
        mut self, codes: Int, m: Int, d: Int, reps: Int, ms: Int, k: Int, linkage: Int, seed: UInt64, cons: Int,
        dist: Int,
    ) raises:
        """The consensus matrix cons (m x m) and dist = 1 - cons of `reps` repetitions, run in parallel, each an
        agglomerative clustering into k clusters of its own seeded sample of ms codes (`fs_cc_sample_rep`,
        `fs_cc_dist_cell`, `fs_cc_merge_rep`, then `fs_cc_consensus_cell`)."""
        ...

    def fs_gather_i(mut self, src: Int, idx: Int, n: Int, dst: Int) raises:
        """dst (int, n) = src[idx[i]] (`fs_gather_cell`)."""
        ...

    def argmax_rows(mut self, src: Int, n: Int, kc: Int, labels: Int) raises:
        """labels (int, n) = each row's `bodies.argmax_row` of src (n x kc)."""
        ...

    def moments(
        mut self, resp: Int, x: Int, n: Int, d: Int, kc: Int, reg: Float32, nk: Int, means: Int, cov: Int
    ) raises:
        """nk (kc), means (kc x d), cov (kc x d x d) of `resp` (n x kc)."""
        ...

    def pdist(
        mut self, a: Int, na: Int, b: Int, nb: Int, d: Int, metric: Int, p: Float32, dst: Int
    ) raises:
        """dst (na x nb) = the metric's distances (`bodies.pdist_cell`)."""
        ...

    def nearest_mask(mut self, ds: Int, n: Int, k: Int, dst: Int) raises:
        """dst (n x n) = 1 where the column is the row or one of its k - 1 nearest by `ds` (`bodies.nearest_mask_row`)."""
        ...

    def spectral_discretize(
        mut self, x_word: Int, n: Int, k: Int, seed: UInt64, max_svd_restarts: Int, n_iter_max: Int,
        mut n_iter: Int, labels_there: Int,
    ) raises -> List[Int32]:
        """SpectralClustering's discretize labels of the n x k embedding at
        `x_word` in float-float (x_cluster/spectral_df64.mojo): the device
        driver on the GPU binding, its host column on the host binding; n_iter
        set. (lane w1144) `x_word`: a host address, or the negative word of a
        slot (core/fold_x_word.mojo) on the GPU binding; `labels_there`: below 0
        the int32 slot the labels are left in, and the answer is empty."""
        ...

    def spectral_cluster_qr(mut self, x_word: Int, n: Int, k: Int, labels_there: Int) raises -> List[Int32]:
        """SpectralClustering's cluster_qr labels of the n x k embedding at
        `x_word` in float-float (x_cluster/spectral_df64.mojo): the device
        driver on the GPU binding, its host column on the host binding. The two
        words as `spectral_discretize`'s."""
        ...

    def fast_device(self) -> Bool:
        """True on the one column that takes the FAST device-round paths
        (lane cluster-apple3): the GPU binding built FAST. The host column
        and every IDENTICAL build answer False."""
        ...

    def kth_flat(mut self, m: Int, n: Int, k: Int) raises -> Float32:
        """The k-th smallest (1-based) of the first `n` values of slot `m`
        (non-negative), the value `kth` gives for one row of n columns. On
        the device a radix select over every block of the grid (lane
        cluster-apple3: `kth` runs a row on ONE block)."""
        ...

    def get_diag(mut self, slot: Int, n: Int) raises -> List[Float32]:
        """The n diagonal values of an n x n float slot."""
        ...

    def ap_a_split(mut self, r: Int, a: Int, n: Int, damping: Float32) raises:
        """FAST: `ap_a` with every column sum folded over row slices (another
        summation order than `bodies.ap_availability_col`)."""
        ...

    def dot_groups(mut self, a: Int, b: Int, n: Int, g: Int, parts: Int) raises:
        """FAST: parts[q] = the sum of a[t] * b[t] over the q-th run of `g`
        consecutive cells of the first n (ceil(n / g) values)."""
        ...

    def optics_order_fast(
        mut self, dm: Int, core: Int, n: Int, max_eps: Float32, ordering: Int, reach: Int, pred: Int, proc: Int
    ) raises:
        """FAST (lane cluster2): the OPTICS ordering loop over the resident
        n x n distances `dm` and core distances `core`: ordering (n ints),
        reachability (n floats, +inf unreached), predecessor (n ints, -1
        none); `proc` n ints of scratch. The host loop's picks and updates."""
        ...

    def minibatch_fast(
        mut self, xs: Int, n: Int, d: Int, k: Int, batch: Int, n_steps: Int, max_no_improvement: Int,
        ratio: Float64, seed: UInt64, mut rng: SplitMix64, mut c: List[Float32], mut w: List[Float32],
        mut steps_done: Int, tol: Float64, cum: Int,
    ) raises -> Bool:
        """FAST on Apple (lane/apple-fast-cluster): `minibatch_fit`'s step
        loop resident on the device (x_cluster/minibatch_fast.mojo); `c`,
        `w` in and out. False when the column does not take it (the host,
        every IDENTICAL build, a shape past its caps): the caller runs the
        step loop. `tol > 0` stops on the squared center shift; `cum` (the
        int slot of the cumulative sample weights, `mb_cum_weights`; -1:
        unit) draws the batch rows."""
        ...

    def mb_cum_weights(mut self, w: Int, n: Int, cum: Int) raises -> Float64:
        """The n rows' cumulative weights into the int slot `cum` (2 n words, `minibatch_cells.mb_cum_word`) from the
        float slot `w`, made in the column (lane w1011; `minibatch_cells` THE CUMULATIVE WEIGHTS). Answers their total,
        or -1 when a weight is negative, infinite or not a number: with that flag the only words of the pass that come
        home, once per call."""
        ...

    def mb_zero_at(mut self, w: Int, idx: Int, m: Int) raises:
        """w[idx[t]] = 0, t < m (`w` a float slot, `idx` an int slot): rows taken out of a weighted draw without
        replacement (lane w1011a)."""
        ...

    def mb_update(mut self, b: Int, batch: Int, labels: Int, c: Int, w: Int, k: Int, d: Int, bw: Int) raises:
        """MiniBatchKMeans' `update_center_dense` for every
        center, in place: the centers `c` (k x d) and counts `w` (k) from the
        batch rows `b` (batch x d) and their labels, each center's chain the
        cells' (`c * w`, `+ x` in batch order, `w += wsum`, `* (1 / w)`),
        a center without rows untouched (lane/neural-pass133). `bw` the float
        slot of the rows' weights, -1 unit (every step of a fit)."""
        ...

    def mb_assign(mut self, src: Int, d: Int, idx: Int, m: Int, c: Int, k: Int, labels: Int, dist: Int, dst: Int) raises:
        """`gather_rows(src, d, idx, m, dst)` then `nearest(dst, m, c, k, d,
        labels, dist)`: the device fuses them into one launch (the same words;
        lane/neural-pass133)."""
        ...

    def mb_draw(mut self, idx: Int, m: Int, n: Int, state: UInt64) raises:
        """idx[t] = draw t + 1 of the splitmix64 stream whose state is
        `state`, `% n`, t < m: `SplitMix64.below(n)` m times, by counter
        (fam2-cluster)."""
        ...

    def spread_squares(mut self, x: Int, n: Int, d: Int) raises -> List[Float32]:
        """Each feature's summed squares about its mean, of the n x d rows in the float slot `x`: k-means' relative
        tolerance's fold (cluster/impl/sum_scale_plan.mojo), read home. Once per fit that has a tolerance."""
        ...

    def mb_wdraw(mut self, idx: Int, m: Int, cum: Int, n: Int, state: UInt64) raises:
        """idx[t] = draw t + 1 of the splitmix64 stream whose state is
        `state`, weighted: `common.weighted_draw` over the n ascending Float64
        cumulative weights held as 2 n words in the int slot `cum`
        (`minibatch_cells.mb_cum_word`), t < m (lane n3: the weighted batch
        rows drawn where the data is; `minibatch_cells.mb_wdraw_cell`)."""
        ...

    def fold_sqdiff_at(
        mut self, a: Int, a_off: Int, b: Int, b_off: Int, n: Int, dst: Int, off: Int, th: Int, tl: Int
    ) raises:
        """The float-float fold (FM_SQDIFF) of (a[a_off + t] - b[b_off + t])^2,
        t < n, left in dst[off], dst[off + 1]; `th`, `tl` as `fold_at`
        (lane n3: MiniBatchKMeans' squared center shift on the device)."""
        ...

    def fold_at(mut self, a: Int, n: Int, mode: Int, dst: Int, off: Int, th: Int, tl: Int) raises:
        """`fold_into` of the one slot `a` (FM_VAL, FM_SQRT: the modes that
        read `a` alone) left in dst[off], dst[off + 1]; `th`, `tl` float
        slots of `minibatch.mb_fold_scratch(n)` words the device's levels
        use (the host ignores them)."""
        ...

    def copy_from(mut self, src: Int, off: Int, n: Int, dst: Int) raises:
        ...

    def copy_at(mut self, src: Int, n: Int, dst: Int, off: Int) raises:
        """dst[off + t] = src[t], t < n (float slots)."""
        ...

    def dist_sel(mut self, a: Int, n: Int, c: Int, d: Int, lab: Int, j: Int, dst: Int) raises:
        """dst[t] = distance_cells.mojo `sqeuclidean_rows` of row t of `a` to row lab[t] of
        `c` where j < 0 or lab[t] == j, else 0 (t < n; `lab` an int slot):
        each row's distance to its OWN center (fam2-cluster)."""
        ...

    def loop_check_every(self, n: Int, k: Int, d: Int) -> Int:
        """EM iterations a device loop enqueues between two reads of its
        stop word (lane n1-gmm-bgmm-loops): the GPU column's cost rule
        (core/em_loop_chunk.mojo); the host column answers 1 (its read is a
        pointer load, a chunk would only run discarded iterations)."""
        ...

    def agglo_on_device(self) -> Bool:
        """True on the GPU column: `agglo_merge` runs the unconstrained
        agglomerative merge loop on the device (lane hr2-mds-agglo). The
        host column answers False and `agglo.agglo_tree` runs its loop."""
        ...

    def agglo_mirror(mut self, x: Int, n: Int, dst: Int, condensed: Bool, square: Bool) raises:
        """dst (n x n) = the precomputed matrix x's UPPER triangle mirrored
        below the diagonal, a zero diagonal; raises unless every upper value
        is finite and non-negative. `condensed` (lane w530-t9): x is SciPy's
        condensed vector of the n (n - 1) / 2 upper distances instead;
        `square`: each distance squared (the squared linkages), raising when
        a square overflows."""
        ...

    def agglo_merge(
        mut self, dm: Int, adj: Int, n: Int, linkage: Int, n_merges: Int, mut children: List[Int32],
        mut dist: List[Float32], ch_slot: Int, h_slot: Int,
    ) raises:
        """The first n_merges merges of the unconstrained agglomerative loop
        (`agglo.agglo_tree`'s order: the live row with the lowest nearest
        value, the lowest row on a tie; its nearest partner, the lowest
        column on a tie; Lance-Williams by `bodies.lance_williams`) on the
        n x n dissimilarity slot `dm`, which it overwrites. `adj` >= 0: the
        int slot (n x n, 0/1) of a connectivity graph from `agglo_connect`
        (the constrained loop: only connected pairs merge; the
        Lance-Williams value of a pair neither child touched is kept unless
        ward; the merged cluster takes the union of the edges). `ch_slot` and
        `h_slot` (lane w1032; both -1: the merges come to `children` and
        `dist`): the int slot (n_merges x 2) and the float slot the merges
        and their values are left in, the lists then untouched; n_merges is
        at least 1 there."""
        ...

    def single_walk(mut self, dm: Int, n: Int, mut order: List[Int32], mut step: List[Float32]) raises:
        """Prim's walk from row 0 over the n x n distances in the float slot
        `dm` (n >= 2, only read), the lowest row on a tie (x_cluster/
        single_order.mojo, `single_walk_cell`): `order` takes the n rows as
        visited, step[i] the distance at which order[i + 1] was reached."""
        ...

    # ------------------------------------------------------------------
    # THE n-SIZED POST-PROCESSING (lane cgr2-cluster, 2026-10-03): the parts
    # of OPTICS, MeanShift, AffinityPropagation, the mixtures and k-means++
    # that ran on the host between device calls. Each is one primitive; the
    # host column runs the same decisions in loops (the bodies in
    # `x_cluster/post_bodies.mojo`), sums are its float-float fold.
    def agglo_connect(
        mut self, edges: Int, n_edges: Int, n: Int, dm: Int, linkage: Int, adj: Int, edge_mode: Int
    ) raises -> Int:
        """GPU column: adj (int slot, n x n) = the connectivity graph of the
        n_edges (row, col) float pairs in `edges` (edge_mode 0; 1: `edges` is
        the dense n x n matrix, n_edges = n * n; 2: the COO rows, columns and
        values concatenated, n_edges entries each; a nonzero entry is an edge),
        symmetrized, the diagonal
        dropped; with several components each pair of components joined at
        its closest pair (`agglo.agglo_tree`'s rule); returns the number of
        components. The host column runs agglo_tree's loop."""
        ...

    # ------------------------------------------------------------------
    # THE TREE CUT (lane apple-fast-py2mojo-cluster): the labels of an
    # agglomerative tree, which `_hierarchy_impl.py` computed in Python.
    def tree_parent(mut self, children: Int, n: Int, m: Int, parent: Int) raises:
        """Int slot `parent` (n + m) = each node's parent, a root its own:
        merge t of the int slot `children` (m x 2) is node n + t."""
        ...

    def merge_falls(mut self, hgt: Int, m: Int) raises -> Bool:
        """Whether a height of float slot `hgt` (m merges) is below the one
        before it (`tree_bodies.merge_falls_cell`)."""
        ...

    def merge_sort(mut self, children: Int, hgt: Int, n: Int, m: Int, dst: Int, dst_hgt: Int) raises:
        """The merges sorted by height, equal ones in their order, and their
        clusters numbered again as SciPy numbers them (`tree_bodies.
        merge_label`): children into int slot `dst` (m x 2), heights into
        float slot `dst_hgt`, neither one an input."""
        ...

    def merge_rows(mut self, children: Int, hgt: Int, sizes: Int, turned: Int, m: Int, dst: Int) raises:
        """Float slot `dst` (m x 4) = linkage's Z (`tree_bodies.merge_row_cell`);
        `turned` >= 0: the int slot of the merges whose clusters change places."""
        ...

    def tree_roots(mut self, parent: Int, total: Int, rank1: Int) raises -> Int:
        """Int slot `rank1` (total) = 1 + the number of roots below j for
        every root j (parent[j] == j), 0 elsewhere; returns the root count."""
        ...

    def tree_scatter(mut self, nodes: Int, c: Int, rank1: Int) raises:
        """rank1[nodes[i]] = i + 1 for the c ids of the int slot `nodes`."""
        ...

    def tree_leaf_label(mut self, parent: Int, rank1: Int, n: Int, labels: Int) raises:
        """Int slot `labels` (n): leaf t's first ancestor-or-self v with
        rank1[v] != 0 gives rank1[v] - 1."""
        ...

    def count_ge(mut self, x: Int, n: Int, thr: Float32) raises -> Int:
        """The number of the first n values that are >= thr."""
        ...

    # ------------------------------------------------------------------
    # THE MERGE TREE (lane w530-t9): cluster.hierarchy's cophenet,
    # inconsistent, leaves_list and fcluster over a linkage matrix
    # (hierarchy/linkage_fn.mojo), each a body of x_cluster/tree_bodies.mojo
    # per merge, leaf or pair: one thread each on the GPU column, the host's
    # cores on the CPU column. `children` is the int slot (m x 2) of the
    # merges, `parent` its `tree_parent` table, `hgt` the float slot of the
    # m heights.
    def tree_walk(
        mut self, kind: Int, children: Int, parent: Int, hgt: Int, val: Int, vstride: Int, voff: Int, n: Int,
        limit: Int, dsti: Int, dstf: Int,
    ) raises:
        """`tree_walk_cell[kind]` for every merge: kind TREE_WALK_SIZE the
        int slot dsti (m) of leaf counts; TREE_WALK_MAX the float slot dstf
        (m) of each subtree's largest val[u * vstride + voff]; TREE_WALK_STATS
        the float slot dstf (m x 4) of inconsistent's rows, at most `limit`
        levels below each merge. An unused slot argument names any slot of
        its kind (it is not read)."""
        ...

    def tree_order(
        mut self, children: Int, parent: Int, sizes: Int, n: Int, pos: Int, start: Int, order: Int
    ) raises:
        """Int slots: `order` (n) the leaves left to right (SciPy's
        prelist), `pos` (n) each leaf's place in it, `start` (m) each
        merge's first place; `sizes` (m) the leaf counts."""
        ...

    def tree_cophenet(
        mut self, children: Int, sizes: Int, pos: Int, start: Int, order: Int, hgt: Int, n: Int, dst: Int
    ) raises:
        """Float slot dst (n (n - 1) / 2): the condensed cophenetic
        distances, every pair i < j the height of the merge that joins it."""
        ...

    def tree_flat(
        mut self, children: Int, parent: Int, sizes: Int, mc: Int, thr: Float32, n: Int, labels: Int
    ) raises -> Int:
        """SciPy's `cluster_monocrit` with cutoff thr over the float slot mc
        (m): returns the number of flat clusters and, when labels >= 0,
        writes the int slot labels (n) with each leaf's cluster number
        (1 ..), numbered in SciPy's order."""
        ...

    def tree_leaders(
        mut self, children: Int, parent: Int, sizes: Int, start: Int, order: Int, numbers: Int, n: Int, nodes: Int,
        clusters: Int,
    ) raises -> Int:
        """SciPy's `leaders` (lane w809) for the flat cluster numbers of the
        int slot `numbers` (n): the count of leading nodes, and in the int
        slots nodes and clusters (n) each one and its number, in the order of
        SciPy's walk; `start` and `order` are `tree_order`'s."""
        ...

    def tree_cut(mut self, parent: Int, rank: Int, low: Int, applied: Int, n: Int, cols: Int, labels: Int) raises:
        """SciPy's `cut_tree` (lane w780): int slot labels (cols x n), column
        c's row the clusters after the first applied[c] merges (int slot
        `applied`, cols) of the order `rank` (m), numbered from 0 by their
        lowest leaf; `low` (m) each merge's lowest leaf."""
        ...

    def tree_optimal(
        mut self, children: Int, parent: Int, sizes: Int, start: Int, order: Int, d: Int, n: Int, turned: Int,
    ) raises:
        """SciPy's `optimal_leaf_ordering` (lane w780; x_cluster/
        tree_bodies.mojo `olo_*`): int slot turned (m) = 1 for a merge whose
        children change places. `d` the condensed distances; `children`,
        `parent`, `sizes`, `start`, `order` the tree's own slots."""
        ...

    # scipy.cluster.vq (lane w780; x_cluster/vq_fn.mojo over x_cluster/vq_bodies.mojo)
    def vq_means(mut self, sums: Int, k: Int, d: Int, codes: Int) raises:
        """codes (k x d) = each code's mean from `fs_code_sums`' sums and
        counts; a code without an observation keeps its value."""
        ...

    def vq_spread(mut self, z: Int, n: Int, d: Int, dst: Int) raises:
        """dst (2 d words) = the standard deviation (over n) of each column
        of the centered z, 1 for a column that does not vary; then 1 for
        each such column, else 0."""
        ...

    def check_nonneg(mut self, x: Int, n: Int) raises -> Bool:
        """Every one of the first n values is >= 0 (a NaN is not)."""
        ...

    def optics_order(
        mut self, dm: Int, core: Int, n: Int, max_eps: Float32, ordering: Int, reach: Int, pred: Int
    ) raises:
        """`core` > max_eps becomes +inf in place; then the OPTICS ordering
        over the n x n distances `dm`: each step the unprocessed row of the
        lowest reachability (the lowest index on a tie), whose unprocessed
        neighbours take `post_bodies.optics_relax_cell`. Int slots
        `ordering`, `pred`; float slot `reach`."""
        ...

    def optics_dbscan(mut self, ordering: Int, reach: Int, core: Int, n: Int, eps: Float32, labels: Int) raises:
        """`cluster_optics_dbscan` into the int slot `labels`."""
        ...

    def optics_xi(
        mut self, ordering: Int, reach: Int, pred: Int, n: Int, xc: Float32, min_samples: Int,
        min_cluster_size: Int, predecessor_correction: Bool, labels: Int,
    ) raises -> List[Int32]:
        """`_xi_cluster` + `_extract_xi_labels` over the fitted ordering,
        reachability and predecessors (slots): labels (point order) into the
        int slot `labels`; returns the clusters (start, end) flattened
        (`x_cluster/optics_xi_cells.mojo`, both columns)."""
        ...

    def fold_into(mut self, a: Int, b: Int, c: Int, n: Int, mode: Int, dst: Int) raises:
        """`sum_ff`'s fold left where it is: (hi, lo) into dst[0], dst[1]."""
        ...

    def bgmm_step(
        mut self, step: Int, kc: Int, d: Int, cfg: Int, aux: Int, w: Int, p1: Int, p2: Int, p3: Int
    ) raises:
        """One step of the mixtures' k-sized work on the workspace slot w
        (`x_cluster/bgmm_device.mojo`; p1..p3 -1 when unused)."""
        ...

    def bin_seeds(mut self, x: Int, n: Int, d: Int, bin_size: Float32, min_bin_freq: Int, dst: Int) raises -> Int:
        """sklearn `get_bin_seeds`: the kept bins (first-seen order) scaled
        back into `dst` (n x d); returns their count (n: use the rows)."""
        ...

    def ms_unique(
        mut self, centers: Int, inten: Int, iters: Int, ns: Int, d: Int, dst: Int, mut n_iter: Int
    ) raises -> Int:
        """MeanShift: the distinct centers with a nonzero intensity (the last
        seed's intensity each), sorted by (intensity, coordinates) descending,
        into `dst`; returns their count; n_iter = the most iterations."""
        ...

    def ms_suppress(mut self, sorted: Int, dd: Int, m: Int, d: Int, bw2: Float32, dst: Int) raises -> Int:
        """MeanShift's radius suppression over the m sorted centers (their
        SQUARED distances `dd`, m x m; `bw2` the squared bandwidth): the kept
        ones in order into `dst`; their count."""
        ...

    def ms_noise(mut self, labels: Int, dist: Int, n: Int, bw2: Float32) raises:
        """labels[r] = -1 where not dist[r] <= bw2 (both squared)."""
        ...

    def negate(mut self, src: Int, dst: Int, n: Int) raises:
        ...

    def count_neg(mut self, x: Int, n: Int) raises -> Int:
        """How many of the first n values are < 0."""
        ...

    def sign_side(mut self, src: Int, n: Int, neg: Bool, dst: Int) raises:
        """neg: dst = -v where v < 0, else +inf; not neg: dst = v where
        v >= 0, else +inf (the inputs of `kth_flat` on one side of zero)."""
        ...

    def ap_equal(mut self, s: Int, pref: Int, n: Int) raises -> Bool:
        """Every off-diagonal value of S equals the first one and every
        preference equals the first."""
        ...

    def set_diag(mut self, s: Int, v: Int, n: Int) raises:
        ...

    def ap_conv(mut self, e: Int, ring: Int, n: Int, conv_iter: Int, it: Int) raises -> Bool:
        """The convergence window: e into column it % conv_iter of ring
        (n x conv_iter); True when it >= conv_iter, every row's window is
        all ones or all zeros, and some e is 1."""
        ...

    def ap_loop(
        mut self, s: Int, a: Int, r: Int, e: Int, ring: Int, n: Int, damping: Float32, max_iter: Int,
        conv_iter: Int,
    ) raises -> Int:
        """The whole message loop (`ap_r`, `ap_a`, `ap_e`, `ap_conv` per
        iteration) with the convergence window decided where the data is
        (fam2-cluster): returns the iteration it converged at (the `it` of
        `affinity_fit`'s break), `max_iter` when it never did, or -1 when the
        column does not take it (the host, FAST, the `_OFF` define): the
        caller runs the loop."""
        ...

    def ap_exemplars(mut self, s: Int, e: Int, n: Int, centers: Int, labels: Int) raises -> Int:
        """AffinityPropagation's exemplar refinement and labels from the
        flags `e`; returns the number of centers (0: every label -1)."""
        ...

    def onehot(mut self, idx: Int, m: Int, kc: Int, by_row: Bool, dst: Int) raises:
        """by_row: dst[q * kc + idx[q]] = 1 (labels); else dst[idx[q] * kc
        + q] = 1 (picks); q < m; the rest of dst untouched."""
        ...

    def rand_resp(mut self, dst: Int, n: Int, kc: Int, state: UInt64) raises:
        """`post_bodies.rand_resp_row` for every row."""
        ...
