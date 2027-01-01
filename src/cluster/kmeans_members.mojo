# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KMEANS_FIT_MEMBERS on a device (lane w1443): the k-means fits of several members (cluster/kmeans_members_types.mojo
`KMeansMembers`; core/abi/abi_members.mojo): the values of n_clusters, of init or of the seed over a fold, and the folds.

EVERY MEMBER'S WORDS ARE ITS LONE FIT'S (cluster/estimator.mojo `kmeans_fit` / `kmeans_fit_device` and their
`_kmeans_fit_tail`, cluster/impl/detail/kmeans.mojo `kmeans_fit_main_traced`, cluster/impl/kmeans.mojo `predict`). A lone
fit, with the waits it takes in brackets:

    the rows and weights on the device, their finite words [wait]; the sums' scales [a wait each]; the rows' norms [wait];
    each restart (n_init): the seeding from the member's own random stream [its own waits];
        Lloyd iterations, KMEANS_CONV_CHUNK enqueued at a time, each launch a no-op once the device's own stopping test
        held [the loop's registers home; wait, a chunk];
        the assignment to the final centers and the inertia [home; wait]; the best restart's centers kept [wait];
    the assignment to the best centers [wait]; the centers and the labels home [wait].

WHAT IS MADE ONCE, per FOLD GROUP: everything of the first line. None of it reads a hyperparameter but the tolerance,
which enters after it (`spread_tolerance`). The lone fit makes the rows' norms twice, by one kernel over the same rows:
the group has one copy, which its members read and nothing writes.

A MEMBER IS A MACHINE (`_KMeans`): the lone fit's buffers and host words, its own random stream, its own iteration (the
lone fit's `LloydStep`) and registers. The members run their restarts number by number: each member's seeding, one behind
another (below); then ROUNDS: every live member's next chunk of iterations, ONE wait, each member's own registers say
whether its loop ended; then every member's assignment and inertia, ONE wait. A member's launches read its group's words
and its own buffers, never another member's, so its iterations, its count of them and its centers are its lone fit's
whatever the set.

THE SEEDING IS NOT SIDE BY SIDE: `init_scalable_kmeans_plus_plus` sizes each round's buffers by a count that the round
before it brought home, and ends in a k-means of its own. It runs as in the lone fit, on the member's stream.

WHICH MEMBERS: every KMeans fit with no stored history and no fit output. Answered KMEANS_MEMBER_ALONE, with nothing of
its result to be read: every member of a group whose rows or weights are not finite or whose index is out of range, and a
member whose settings the fit refuses (each lone fit says so in its own words).

NOT SERVED (the entry's capability word does not hold KMEANS_CAP_MEMBERS): a build whose Lloyd loop reads the centers'
shift home every iteration (Apple, and every `fast` build: cluster/impl/detail/kmeans.mojo IDN_KMEANS_DEVICE_CONV), where
a lone fit's waits are its iterations. The entry answers 1 under a plan of several devices and an identity trace.

THE ROOM (core/device_room.mojo): the groups go in queues that the device's free memory holds (one at least), each run
to its end before the next. A member reads its group's words and its own, so the queue moves no word.

LIFETIMES: a buffer a launch reads is in `groups` or `machines` before the launch is enqueued, and those lists are
released after a wait, whether the queue ran to its end or a step of it was refused. State: none."""
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from cluster.checks.reduce_by_key import SUM_MODE_PRODUCT, blocked_acc_table_cells, copy_f32_kernel
from cluster.estimator import plan_sum_scale, plan_weighted_sum_scale, spread_enqueue
from cluster.impl.detail.host_rng import HostRng
from cluster.impl.detail.kmeans import (
    IDN_KMEANS_DEVICE_CONV, KMEANS_CONV_CHUNK, LloydStep, _sum_device, init_random, init_scalable_kmeans_plus_plus,
    kmeans_plus_plus, kmeans_shift_threshold,
)
from cluster.impl.detail.min_cluster_distance_compute import compute_centroid_norms, min_cluster_and_distance_compute
from cluster.impl.kmeans_params import INIT_ARRAY, INIT_RANDOM, KMeansParams
from cluster.impl.sum_scale_plan import spread_asked, spread_tolerance
from cluster.kmeans_members_types import KMEANS_MEMBER_FITTED, KMeansMembers, KMeansScoreMembers
from cluster.kmeans_native_api import KMeansFitResult
from cluster.multi_gpu import assignment_device_count, kmeans_device_plan
from checks.fixed_point import choose_scale
from core.admitted_finite_status import enqueue_finite_word
from core.bounded_loop import LOOP_DONE, LOOP_STOP_ITER, LoopTimers
from core.bounded_loop_device import LoopRegisters
from core.device_plan import DevicePlan
from core.device_room import device_room
from core.device_zero import enqueue_fill
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.fold_x_device import fold_x_fill
from core.identity_trace import IdentityTrace
from core.row_norms import NORM_TPB, enqueue_row_norms, row_norm_kernel
from cluster.impl.detail.kmeans_common import centroid_norms_take_sqrt  # (`kmeans_score_members_device`)
from model_selection.msel_device_x import msel_device_x_f32

comptime _Request = MutPointer[KMeansMembers, MutUntrackedOrigin]
comptime _ScoreRequest = MutPointer[KMeansScoreMembers, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]

#: The image serves the request (the module note, NOT SERVED)
comptime KMEANS_MEMBERS_SERVED = IDN_KMEANS_DEVICE_CONV


struct _Group(Movable):
    """One fold group's rows, weights and what is made of them alone, kept to its queue's last wait."""
    var n: Int
    var d: Int
    var weighted: Bool
    var good: Bool  # its rows and weights are finite and its index in range
    var sum_scale: Float64
    var weight_scale: Float64
    var spread: List[Float32]
    var x: DeviceBuffer[DType.float32]
    var weights: DeviceBuffer[DType.float32]
    var x_norm: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, request: _Request, first: Int) raises:
        """The group's buffers, by its first member's request. No launch."""
        var n = request[].requests[first].rows
        var d = request[].requests[first].features
        self.n = n
        self.d = d
        self.weighted = request[].requests[first].weight_count != 0
        self.good = False
        self.sum_scale = 0.0
        self.weight_scale = choose_scale(Float64(n), n)
        self.spread = List[Float32]()
        self.x = ctx.enqueue_create_buffer[DType.float32](n * d)
        self.weights = ctx.enqueue_create_buffer[DType.float32](n)
        self.x_norm = ctx.enqueue_create_buffer[DType.float32](n)

    def settle(mut self, ctx: DeviceContext, request: _Request, first: Int, count: Int) raises -> Int:
        """The statements of `kmeans_fit` (host words or a hand-off slot) or of `kmeans_fit_fold` and
        `kmeans_fit_device` (the fold store's rows) before `_kmeans_fit_tail`, and the rows' norms. `good` says whether
        the rows may be fitted. Answers the waits it took."""
        var n = self.n
        var d = self.d
        var waits = 1
        # words 0 and 1: X's finite and range words; 2 and 3: the weights' (cluster/kmeans_fold.mojo)
        var status = ctx.enqueue_create_buffer[DType.int32](4)
        var words = List[Int32](length=4, fill=Int32(0))
        enqueue_fill[DType.int32](ctx, status, Int32(0))
        if request[].requests[first].fold.active():
            var base = request[].requests[first].fold.base
            var base_rows = request[].requests[first].fold.rows
            var index = request[].requests[first].fold.indices
            var weights_id = request[].requests[first].fold.weights
            msel_device_x_f32(ctx, base, base_rows, d, index, n, self.x, status.unsafe_ptr(), 0)
            if weights_id >= 0:
                msel_device_x_f32(ctx, weights_id, base_rows, 1, index, n, self.weights, status.unsafe_ptr(), 2)
        else:
            # (a copy of a slot too, never the slot read in place: the assignment's launch is chosen by the address of X)
            fold_x_fill(ctx, self.x, request[].requests[first].source, n * d)
            enqueue_finite_word(ctx, self.x.unsafe_ptr(), n * d, status, 0)
            if self.weighted:
                fold_x_fill(ctx, self.weights, request[].requests[first].weights, n)  # (the member tested them)
        ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=status)
        ctx.synchronize()
        _ = len(status)
        if words[0] != Int32(0) or words[1] != Int32(0) or words[2] != Int32(0):
            return waits
        # THE RELATIVE TOLERANCE's squares, once for every member that asks: no member's tolerance enters them
        var asked = False
        for m in range(first, first + count):  # driver-loop: over the group's members (whether one asks)
            asked = asked or spread_asked(request[].requests[m].tolerance)
        var held = List[DeviceBuffer[DType.float32]]()
        if asked:
            spread_enqueue(ctx, self.x, n, d, held, self.spread)
        self.sum_scale = plan_sum_scale(ctx, self.x, n, d)  # (its wait brings the squares home)
        waits += 1
        _ = len(held)
        if self.weighted:
            var cap = plan_weighted_sum_scale(ctx, self.x, self.weights, n, d)
            if cap < self.sum_scale:
                self.sum_scale = cap
            self.weight_scale = plan_sum_scale(ctx, self.weights, n, 1)
            waits += 2
        else:
            enqueue_fill[DType.float32](ctx, self.weights, Float32(1.0))
        enqueue_row_norms(ctx, self.x_norm, self.x, n, d)
        self.good = True
        return waits


struct _KMeans(Movable):
    """One member's fit: `kmeans_fit_main_traced`'s buffers and host words, and where its restart stands. `x`, `x_norm`
    and `weights` are handles of its group's buffers, which nothing writes."""
    var member: Int
    var n: Int
    var d: Int
    var k: Int
    var params: KMeansParams
    var rng: HostRng
    var restarts: Int
    var live: Bool  # its restart's Lloyd loop still runs
    var it: Int  # the next iteration to enqueue
    var ended_at: Int  # the lone fit's `n_current_iter`
    var best_inertia: Float64
    var best_iter: Int
    var iterations: Int
    var x: DeviceBuffer[DType.float32]
    var x_norm: DeviceBuffer[DType.float32]
    var weights: DeviceBuffer[DType.float32]
    var centroids: DeviceBuffer[DType.float32]
    var cur: DeviceBuffer[DType.float32]
    var centroid_norm: DeviceBuffer[DType.float32]
    var labels: DeviceBuffer[DType.uint32]
    var min_dist: DeviceBuffer[DType.float32]
    var partials: DeviceBuffer[DType.float32]
    var d_cost: DeviceBuffer[DType.float32]
    var unread: DeviceBuffer[DType.float32]  # the fused assignment's distance tile, which it does not touch
    var h_cost: HostBuffer[DType.float32]
    var registers: LoopRegisters
    var timers: LoopTimers
    var step: LloydStep[False]

    def __init__(out self, ctx: DeviceContext, request: _Request, member: Int, group: _Group) raises:
        """The member's buffers by the lone fit's sizes, its settings and its starting centers on their way. No wait.
        Raises the settings' refusal (`KMeansParams.validate`), which its lone fit says."""
        var n = group.n
        var d = group.d
        var k = request[].requests[member].clusters
        var cd = k * d
        var params = KMeansParams.default()
        params.n_clusters = k
        params.init = request[].requests[member].init
        params.metric = request[].requests[member].metric
        params.max_iter = request[].requests[member].max_iter
        params.tol = spread_tolerance(group.spread, n, request[].requests[member].tolerance)
        params.seed = UInt64(request[].requests[member].seed)
        params.n_init = request[].requests[member].n_init
        params.oversampling_factor = request[].requests[member].oversampling
        params.validate()
        self.member = member
        self.n = n
        self.d = d
        self.k = k
        self.params = params
        self.rng = HostRng(params.seed)
        self.restarts = 1 if params.init == INIT_ARRAY else params.n_init
        self.live = False
        self.it = 1
        self.ended_at = 0
        self.best_inertia = Float64(1.0e308)
        self.best_iter = 0
        self.iterations = 0
        self.x = group.x.copy()
        self.x_norm = group.x_norm.copy()
        self.weights = group.weights.copy()
        self.centroids = ctx.enqueue_create_buffer[DType.float32](cd)
        self.cur = ctx.enqueue_create_buffer[DType.float32](cd)
        self.centroid_norm = ctx.enqueue_create_buffer[DType.float32](k)
        self.labels = ctx.enqueue_create_buffer[DType.uint32](n)
        self.min_dist = ctx.enqueue_create_buffer[DType.float32](n)
        self.partials = ctx.enqueue_create_buffer[DType.float32](256)
        self.d_cost = ctx.enqueue_create_buffer[DType.float32](1)
        self.unread = ctx.enqueue_create_buffer[DType.float32](1)
        self.h_cost = ctx.enqueue_create_host_buffer[DType.float32](1)
        self.registers = LoopRegisters(ctx)
        self.timers = LoopTimers(String("kmeans.members"))
        # (held by the step alone: its fields are handles of them)
        var sums = ctx.enqueue_create_buffer[DType.int32](cd)
        var counts = ctx.enqueue_create_buffer[DType.int32](k)
        var table = ctx.enqueue_create_buffer[DType.int32](blocked_acc_table_cells(n, d, k))
        var table_w = ctx.enqueue_create_buffer[DType.int32](blocked_acc_table_cells(n, 1, k))
        var moved = ctx.enqueue_create_buffer[DType.float32](cd)
        var shift = ctx.enqueue_create_buffer[DType.float32](1)
        self.step = LloydStep[False](
            self.x, self.x_norm, self.cur, self.centroid_norm, self.labels, self.min_dist, sums, table, self.weights,
            counts, table_w, moved, self.partials, shift, n, d, k, params.metric, Float32(group.sum_scale),
            Float32(group.weight_scale), kmeans_shift_threshold(params.tol), False, params.max_iter, shift,
        )
        if params.init == INIT_ARRAY:
            ctx.enqueue_copy(dst_buf=self.centroids, src_ptr=_F32P(unsafe_from_address=request[].requests[member].centers))

    def begin(mut self, ctx: DeviceContext, dplan: DevicePlan, mut trace: IdentityTrace) raises:
        """A restart's seeding, as `kmeans_fit_main_traced` chooses it (its own waits), and its Lloyd loop at its
        start."""
        var cd = self.k * self.d
        if self.params.init == INIT_ARRAY:
            ctx.enqueue_function[copy_f32_kernel](
                self.cur.unsafe_ptr(), self.centroids.unsafe_ptr(), Int32(cd), grid_dim=((cd + 255) // 256, 1, 1),
                block_dim=(256, 1, 1),
            )
        elif self.params.init == INIT_RANDOM:
            init_random(ctx, self.x, self.cur, self.n, self.d, self.k, self.rng)
        elif self.params.uses_scalable_plus_plus():
            init_scalable_kmeans_plus_plus(
                dplan, ctx, self.x, self.x_norm, self.cur, self.unread, self.min_dist, self.labels, self.partials,
                self.params, self.n, self.d, self.rng, trace, String(""),
            )
        else:
            kmeans_plus_plus(ctx, self.x, self.cur, self.params, self.n, self.d, self.rng)
        self.registers.reset(ctx)
        self.it = 1
        self.ended_at = self.params.max_iter + 1
        self.live = self.it <= self.params.max_iter

    def queue(mut self, ctx: DeviceContext) raises:
        """The next chunk of iterations (`bounded_device_loop`'s, for one member of several) and the registers' copy
        home: enqueued, NO wait."""
        var last = min(self.it + KMEANS_CONV_CHUNK - 1, self.params.max_iter)
        while self.it <= last:  # driver-loop: over the iterations enqueued between two waits
            self.step.enqueue_step(ctx, self.registers, self.it, self.timers)
            self.it += 1
        ctx.enqueue_copy(dst_ptr=self.registers.host.unsafe_ptr(), src_buf=self.registers.words)

    def collect(mut self):
        """After the wait that ends `queue`'s launches: whether the member's own loop ended, and where."""
        if self.registers.word(LOOP_DONE) != 0:
            self.ended_at = self.registers.word(LOOP_STOP_ITER)
            self.live = False
        elif self.it > self.params.max_iter:
            self.live = False

    def cost(mut self, ctx: DeviceContext, dplan: DevicePlan) raises:
        """The restart's fresh assignment to its final centers and their weighted cost, on its way home: NO wait."""
        self.iterations += min(self.ended_at, self.params.max_iter)
        compute_centroid_norms(ctx, self.cur, self.centroid_norm, self.k, self.d, self.params.metric)
        min_cluster_and_distance_compute(
            dplan, ctx, self.x, self.x_norm, self.cur, self.centroid_norm, self.unread, self.labels, self.min_dist,
            self.n, self.d, self.k, self.params.metric, self.params.batch_samples, self.params.batch_centroids,
        )
        _sum_device(ctx, self.min_dist, self.weights, self.partials, self.d_cost, self.n, SUM_MODE_PRODUCT)
        ctx.enqueue_copy(dst_ptr=self.h_cost.unsafe_ptr(), src_buf=self.d_cost)

    def keep(mut self, ctx: DeviceContext) raises:
        """After the wait that ends `cost`: the restart is kept where it is the best so far (the queue orders the copy
        before the next restart's seeding)."""
        var cost = Float64(self.h_cost.unsafe_ptr().unsafe_load(0))
        if not (cost < self.best_inertia):
            return
        var cd = self.k * self.d
        self.best_inertia = cost
        self.best_iter = self.ended_at
        ctx.enqueue_function[copy_f32_kernel](
            self.centroids.unsafe_ptr(), self.cur.unsafe_ptr(), Int32(cd), grid_dim=((cd + 255) // 256, 1, 1),
            block_dim=(256, 1, 1),
        )

    def finish(mut self, ctx: DeviceContext, dplan: DevicePlan, centers: Int, labels: Int) raises:
        """`predict` against the best centers, and the centers and the labels on their way to the member's own host
        words: NO wait."""
        compute_centroid_norms(ctx, self.centroids, self.centroid_norm, self.k, self.d, self.params.metric)
        min_cluster_and_distance_compute(
            dplan, ctx, self.x, self.x_norm, self.centroids, self.centroid_norm, self.unread, self.labels, self.min_dist,
            self.n, self.d, self.k, self.params.metric, self.params.batch_samples, self.params.batch_centroids,
        )
        ctx.enqueue_copy(dst_ptr=_F32P(unsafe_from_address=centers), src_buf=self.centroids)
        ctx.enqueue_copy(dst_ptr=_U32P(unsafe_from_address=labels), src_buf=self.labels)


def kmeans_score_members_device(ctx: DeviceContext, request: _ScoreRequest) raises -> Int:
    """KMEANS_SCORE_MEMBERS (lane w1445): the scores of several models over one set of rows. 0, every inertia written (or the
    words that say the rows are refused); 1, nothing written, where it is not served (as `kmeans_fit_members_device`).

    EACH INERTIA IS ITS LONE SCORE'S (cluster/estimator.mojo `kmeans_score` / kmeans_fold.mojo `kmeans_score_fold`, then
    `kmeans_score_device`): the rows, the weights, their finite words and the rows' norms are there once, and no model's words
    enter them; a model has the lone launches over them (`compute_centroid_norms`, the assignment, `_sum_device`) and its
    own buffers. One wait for the models the device's room holds at once; that count changes no word."""
    comptime if not KMEANS_MEMBERS_SERVED:
        return 1
    var dplan = kmeans_device_plan()
    if assignment_device_count(dplan) != 1:
        return 1
    var n = request[].shared.rows
    var d = request[].shared.features
    var count = len(request[].centers)
    var metric = request[].shared.metric
    if n < 1 or d < 1 or count < 1:
        raise Error("kmeans_score_members needs n_samples, n_features and a model")
    var item = 0
    for m in range(count):  # small-loop(the models: their settings, as the lone score tests them, and their sizes)
        var asked = KMeansParams.default()
        asked.n_clusters = request[].clusters[m]
        asked.metric = metric
        asked.validate()
        item = max(item, 4 * (2 * n + request[].clusters[m] * (d + 1) + 260))
    var x = ctx.enqueue_create_buffer[DType.float32](n * d)
    var weights = ctx.enqueue_create_buffer[DType.float32](n)
    var x_norm = ctx.enqueue_create_buffer[DType.float32](n)
    var status = ctx.enqueue_create_buffer[DType.int32](4)  # (words as `_Group.settle`'s)
    var words = List[Int32](length=4, fill=Int32(0))
    enqueue_fill[DType.int32](ctx, status, Int32(0))
    var weighted = request[].shared.weight_count != 0
    if request[].shared.fold.active():
        var fold = request[].shared.fold
        msel_device_x_f32(ctx, fold.base, fold.rows, d, fold.indices, n, x, status.unsafe_ptr(), 0)
        if fold.weights >= 0:
            msel_device_x_f32(ctx, fold.weights, fold.rows, 1, fold.indices, n, weights, status.unsafe_ptr(), 2)
    else:
        fold_x_fill(ctx, x, request[].shared.source, n * d)
        enqueue_finite_word(ctx, x.unsafe_ptr(), n * d, status, 0)
        if weighted:
            fold_x_fill(ctx, weights, request[].shared.weights, n)  # (the member tested them)
    if not weighted:
        enqueue_fill[DType.float32](ctx, weights, Float32(1.0))
    ctx.enqueue_function[row_norm_kernel](
        x_norm.unsafe_ptr(), x.unsafe_ptr(), Int32(d), Int32(1) if centroid_norms_take_sqrt(metric) else Int32(0),
        grid_dim=(n, 1, 1), block_dim=(NORM_TPB, 1, 1),
    )
    var unread = ctx.enqueue_create_buffer[DType.float32](1)  # the fused assignment's distance tile, which it does not touch
    var costs = ctx.enqueue_create_buffer[DType.float32](count)
    var home = List[Float32](length=count, fill=Float32(0.0))
    var per = max(device_room(ctx, count, item), 1)
    var first = 0
    while first < count:  # driver-loop: over the runs of models the device's room holds
        var last = min(first + per, count)
        var held = List[DeviceBuffer[DType.float32]](capacity=5 * (last - first))
        var labelled = List[DeviceBuffer[DType.uint32]](capacity=last - first)
        try:
            for m in range(first, last):  # driver-loop: over the run's models (each its own launches, no wait)
                var k = request[].clusters[m]
                # (every buffer of the model before its first launch: a device without room for one refuses with nothing
                # queued over those this block releases)
                var centers = ctx.enqueue_create_buffer[DType.float32](k * d)
                var centroid_norm = ctx.enqueue_create_buffer[DType.float32](k)
                var labels = ctx.enqueue_create_buffer[DType.uint32](n)
                var min_dist = ctx.enqueue_create_buffer[DType.float32](n)
                var partials = ctx.enqueue_create_buffer[DType.float32](256)
                var d_cost = ctx.enqueue_create_buffer[DType.float32](1)
                ctx.enqueue_copy(dst_buf=centers, src_ptr=_F32P(unsafe_from_address=request[].centers[m]))
                compute_centroid_norms(ctx, centers, centroid_norm, k, d, metric)
                var params = KMeansParams.default()
                min_cluster_and_distance_compute(
                    dplan, ctx, x, x_norm, centers, centroid_norm, unread, labels, min_dist, n, d, k, metric,
                    params.batch_samples, params.batch_centroids,
                )
                _sum_device(ctx, min_dist, weights, partials, d_cost, n, SUM_MODE_PRODUCT)
                var place = costs.create_sub_buffer[DType.float32](m, 1)
                ctx.enqueue_copy(dst_buf=place, src_buf=d_cost)
                held.append(centers^)
                held.append(centroid_norm^)
                held.append(min_dist^)
                held.append(partials^)
                held.append(d_cost^)
                labelled.append(labels^)
            if last == count:
                ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=status)
                ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=costs)
            ctx.synchronize()
        except error:
            # what is queued ends before the buffers it reads are released
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(held)
            _ = len(labelled)
            _ = len(x)
            _ = len(weights)
            _ = len(x_norm)
            _ = len(status)
            _ = len(costs)
            _ = len(unread)
            raise error^
        request[].waits += 1
        _ = len(held)  # read by the launches above
        _ = len(labelled)
        first = last
    request[].finite = Int(words[0])
    request[].range_error = Int(words[1])
    request[].weights_finite = Int(words[2])
    for m in range(count):  # small-loop(the models' costs, widened as the lone score's)
        request[].inertias[m] = Float64(home[m])
    _ = x^
    _ = weights^
    _ = x_norm^
    _ = status^
    _ = unread^
    _ = costs^
    return 0


def _served(request: _Request, first: Int, m: Int) -> Bool:
    """Whether member `m` of the group of `first` is fitted here (the module note, WHICH MEMBERS). A few compares."""
    var k = request[].requests[m].clusters
    return (k >= 1 and k <= request[].requests[first].rows and request[].requests[m].history == 0
        and request[].requests[m].distances == 0 and request[].requests[m].labels_there == 0
        and request[].requests[m].fold.active() == request[].requests[0].fold.active())


def _group_bytes(request: _Request, f: Int) -> Int:
    """The device bytes fold group `f` and its members take in a queue (the room's item), by the lone fit's buffers. The
    seeding's own are one member's at a time: twice its rows' words and the candidates of its rounds."""
    var first = request[].fold_first[f]
    var n = request[].requests[first].rows
    var d = request[].requests[first].features
    var words = n * d + 8 * n
    for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (their sizes)
        var k = request[].requests[m].clusters
        words += 2 * n + 5 * k * d + 2 * k + 512 + blocked_acc_table_cells(n, d, k) + blocked_acc_table_cells(n, 1, k)
    return 4 * words


def kmeans_fit_members_device(ctx: DeviceContext, request: _Request) raises -> Int:
    """The entry (the module note): 0 with every member's status written; 1, with nothing written, where the request is
    not served. Raised: no member is fitted, and nothing of the request is read any more. `ctx`: the fold store's where
    the groups name its rows, else the KMeans entry's own."""
    comptime if not KMEANS_MEMBERS_SERVED:
        return 1
    var groups = len(request[].fold_first)
    if groups == 0:
        return 0
    var dplan = kmeans_device_plan()
    var trace = IdentityTrace()
    if trace.enabled or assignment_device_count(dplan) != 1:
        return 1
    var item = 1
    for f in range(groups):  # driver-loop: over the fold groups (their sizes, for the room)
        var first = request[].fold_first[f]
        if request[].requests[first].rows < 1 or request[].requests[first].features < 1:
            raise Error("kmeans_fit_members needs n_samples and n_features >= 1")
        item = max(item, _group_bytes(request, f))
    # THE ROOM (the module note): `per` groups a queue, one at least. Once a request
    var per = max(device_room(ctx, groups, item), 1)
    var f0 = 0
    while f0 < groups:  # driver-loop: over the queues of fold groups that the device's room holds
        var f1 = min(groups, f0 + per)
        var held = List[_Group](capacity=f1 - f0)
        var machines = List[_KMeans]()
        try:
            for f in range(f0, f1):  # driver-loop: over this queue's fold groups (their rows, then their members)
                var first = request[].fold_first[f]
                var count = request[].fold_count[f]
                held.append(_Group(ctx, request, first))
                var g = len(held) - 1
                try:
                    request[].waits += held[g].settle(ctx, request, first, count)
                except:
                    # (a column whose scale is out of range: each lone fit says so)
                    ctx.synchronize()
                if not held[g].good:
                    continue
                for m in range(first, first + count):  # driver-loop: over the group's members (their machines)
                    if not _served(request, first, m):
                        continue
                    try:
                        machines.append(_KMeans(ctx, request, m, held[g]))
                    except:
                        ctx.synchronize()  # (its settings, or its buffers, refused: its lone fit)
            request[].queued = max(request[].queued, len(machines))
            var most = 0
            for q in range(len(machines)):  # driver-loop: over the queue's members (the most restarts)
                most = max(most, machines[q].restarts)
            var started = fit_loop_start()
            for r in range(most):  # driver-loop: over the restarts
                var live = 0
                for q in range(len(machines)):  # driver-loop: over the queue's members (their seedings)
                    if r < machines[q].restarts:
                        machines[q].begin(ctx, dplan, trace)
                        if machines[q].live:
                            live += 1
                while live > 0:  # driver-loop: over the rounds (their number is the longest member's loop)
                    for q in range(len(machines)):  # driver-loop: over the queue's members (the live ones' iterations)
                        if machines[q].live:
                            machines[q].queue(ctx)
                    ctx.synchronize()  # every live member's registers are home
                    request[].waits += 1
                    live = 0
                    for q in range(len(machines)):  # driver-loop: over the queue's members (the live ones' verdicts)
                        if machines[q].live:
                            machines[q].collect()
                            if machines[q].live:
                                live += 1
                for q in range(len(machines)):  # driver-loop: over the queue's members (their restarts' costs)
                    if r < machines[q].restarts:
                        machines[q].cost(ctx, dplan)
                ctx.synchronize()  # every cost is home
                request[].waits += 1
                for q in range(len(machines)):  # driver-loop: over the queue's members (the best restart kept)
                    if r < machines[q].restarts:
                        machines[q].keep(ctx)
            for q in range(len(machines)):  # driver-loop: over the queue's members (their answers)
                var m = machines[q].member
                machines[q].finish(ctx, dplan, request[].requests[m].centers, request[].requests[m].labels)
            ctx.synchronize()  # every member's centers and labels are home
            request[].waits += 1
            for q in range(len(machines)):  # driver-loop: over the queue's members (their result words)
                var m = machines[q].member
                var g = 0
                while request[].fold_first[f0 + g] + request[].fold_count[f0 + g] <= m:  # small-loop(the member's group)
                    g += 1
                request[].results[m] = KMeansFitResult(
                    machines[q].best_inertia, machines[q].best_iter, held[g].sum_scale, held[g].weight_scale, 0, 0,
                    # (the set's loop region: its members ran in it together)
                    fit_loop_stop(started, machines[q].iterations))
                request[].status[m] = KMEANS_MEMBER_FITTED
        except error:
            # a step refused (the device's memory): what is queued ends before the buffers it reads are released here
            try:
                ctx.synchronize()
            except:
                pass  # (the step's own refusal stands)
            _ = len(machines)
            _ = len(held)
            raise error^
        # the launches above read these to the last wait
        _ = len(machines)
        _ = len(held)
        f0 = f1
    return 0
