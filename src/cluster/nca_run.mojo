# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NEIGHBORHOOD COMPONENTS ANALYSIS: the start and the fit on either column (lane w738, 2026-12-23; scikit-learn 1.9.1
sklearn/neighbors/_nca.py `fit`, `_initialize`).

THE START (`nca_start`): 'identity' the first rows of the identity, 'random' standard normal draws of the library's
counter-based stream (x_decomp/cells.mojo `rand_cell`, the generator of randomized_svd; one draw a parameter), 'pca'
PCA's own exact fit through its table (x_decomp/decomp_entry_table_pca.mojo `pca_fit_owned_call`, as TSNE's 'pca'
start), 'lda' LinearDiscriminantAnalysis' own 'svd' fit program (x_prep/prep_classify_prog_run.mojo
`cls_lda_svd_program`, run as its member runs it): the leading columns of its scalings_, one a row, a row past their
rank zero (scikit-learn's "the rest of the components will be zero"). 'auto' chooses as the reference does.

THE FIT minimises the objective of cluster/nca_objective.mojo with the library's one L-BFGS: x_linear/lbfgs.mojo on
the host, x_linear/lbfgs_device.mojo on a GPU, the same statements. It ends as scikit-learn's minimize(method=
'L-BFGS-B', tol=tol) does: when the largest absolute gradient is at most `tol`, when a step lowered the objective by at
most tol * max(|F before|, |F after|, 1) (NCA_DECREASE), or after max_iter iterations; and when no step lowers the
objective in float32. SciPy's line search is another one, so the two can take different steps to the same optimum.

COST: once per fit. No module state."""
from checks.numerics import ftz
from core.entry_table import EntryRef
from core.device_route import DeviceRoute
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import MEMBER_SCOPE_NONE
from cluster.nca_device import nca_fit_device, nca_transform_device
from cluster.nca_objective import NCA_DECREASE, nca_host_scratch, nca_map_cell, nca_objective_host
from naive_bayes.da_mode_words import DA_MODE_STATS_BLOCKED, DA_MODE_CLASS_ONEPASS, DA_MODE_GRAM
from naive_bayes.nb_route_rows import (
    NB_ROUTE_DEV_STORE, NB_ROUTE_OUT, NB_ROUTE_RANGES, NB_ROUTE_SCRATCH, NB_ROUTE_TAKE_ROWS, _plain,
)
from x_decomp.cells import rand_cell
from x_decomp.decomp_entry_table_pca import pca_fit_owned_call
from x_decomp.ops import FP, IP
from x_linear.lbfgs import lbfgs, lbfgs_work
from x_linear.team import team_at, team_work
from x_prep.cls_run_seam import cls_borrowed_run
from x_prep.prep_classify_prog_run import ClsBorrowed, ClsDaMode, ClsProgram, ClsRunPlan, cls_lda_svd_program

comptime NCA_INIT_AUTO = 0
comptime NCA_INIT_PCA = 1
comptime NCA_INIT_LDA = 2
comptime NCA_INIT_IDENTITY = 3
comptime NCA_INIT_RANDOM = 4
comptime NCA_INIT_ARRAY = 5
#: the draws' stream number (x_decomp/pca_randomized.mojo's is 30)
comptime _NCA_STREAM = UInt32(38)
#: LinearDiscriminantAnalysis' tol
comptime _LDA_TOL = 1e-4


def _lda_start(route: DeviceRoute, x: Int, codes: List[Int32], n: Int, d: Int, classes: Int, nc: Int,
               mut start: List[Float32]) raises:
    """scalings_[:, :nc]' of LinearDiscriminantAnalysis(n_components=nc).fit(X, y), its refusals in its words."""
    if nc > min(classes - 1, d):
        raise Error("ValueError: n_components cannot be larger than min(n_features, n_classes - 1).")
    if n <= classes:
        raise Error("ValueError: The number of samples must be more than the number of classes.")
    var flags = route.flags
    var dev_store = (flags & NB_ROUTE_DEV_STORE) != 0
    var plan = ClsRunPlan(route.entry, (flags & NB_ROUTE_OUT) != 0, (flags & NB_ROUTE_SCRATCH) != 0,
                          (flags & NB_ROUTE_RANGES) != 0, dev_store, dev_store and (flags & NB_ROUTE_TAKE_ROWS) != 0)
    var program = ClsProgram(True)
    var mode = ClsDaMode(DA_MODE_STATS_BLOCKED, DA_MODE_CLASS_ONEPASS, DA_MODE_GRAM)
    var fit = cls_lda_svd_program(program, mode, n, d, classes, _LDA_TOL, List[Float64](), False)
    var sources = List[ClsBorrowed](capacity=2)
    sources.append(_plain(x, n * d))
    sources.append(_plain(Int(codes.unsafe_ptr()), n))
    var kept = 0
    var done = cls_borrowed_run(plan, program, sources, MEMBER_SCOPE_NONE, kept)
    _ = len(codes)  # read by the run
    # the arena's d x d scalings, feature by row, component by column; the start stays zero past their rank
    var rank = Int(done.arena.f32(fit.meta + 2)[unsafe_offset=0])
    var scalings = done.arena.f32(fit.scal)
    for r in range(min(nc, rank)):  # small-loop(the parameters of the start, once per fit)
        for c in range(d):  # small-loop(one row of them)
            start[r * d + c] = scalings[unsafe_offset=c * d + r]
    _ = done^  # `scalings` points into its arena


def _pca_start(entry: EntryRef, x: Int, n: Int, d: Int, nc: Int, mut start: List[Float32]) raises:
    """components_ of PCA(n_components=nc).fit(X), its exact route."""
    if nc > min(n, d):
        raise Error("ValueError: n_components=" + String(nc) + " must be between 0 and min(n_samples, n_features)="
            + String(min(n, d)) + " with svd_solver='full'")
    var mean = List[Float32](length=d, fill=Float32(0.0))
    var variance = List[Float32](length=nc, fill=Float32(0.0))
    var ratio = List[Float32](length=nc, fill=Float32(0.0))
    var singular = List[Float32](length=nc, fill=Float32(0.0))
    var noise = List[Float64](length=1, fill=0.0)
    _ = pca_fit_owned_call(entry.call, x, Int(start.unsafe_ptr()), Int(mean.unsafe_ptr()),
                           Int(variance.unsafe_ptr()), Int(ratio.unsafe_ptr()), Int(singular.unsafe_ptr()), 0,
                           Int(noise.unsafe_ptr()), 0, n, d, nc, False, 0, False, 0.0)
    # written through their addresses: named again past the fit
    _ = len(mean) + len(variance) + len(ratio) + len(singular) + len(noise)


def nca_start(route: DeviceRoute, x: Int, codes: List[Int32], n: Int, d: Int, classes: Int, nc: Int, init: Int,
              seed: UInt32) raises -> List[Float32]:
    """The nc x d start of `init` (not NCA_INIT_ARRAY: the caller holds that one)."""
    var chosen = init
    if init == NCA_INIT_AUTO:
        if nc <= min(d, classes - 1):
            chosen = NCA_INIT_LDA
        elif nc < min(d, n):
            chosen = NCA_INIT_PCA
        else:
            chosen = NCA_INIT_IDENTITY
    var start = List[Float32](length=nc * d, fill=Float32(0.0))
    if chosen == NCA_INIT_LDA:
        _lda_start(route, x, codes, n, d, classes, nc, start)
    elif chosen == NCA_INIT_PCA:
        _pca_start(route.second, x, n, d, nc, start)
    elif chosen == NCA_INIT_IDENTITY:
        for r in range(nc):  # small-loop(the parameters of the start, once per fit)
            start[r * d + r] = Float32(1.0)
    else:
        for u in range(nc * d):  # small-loop(the parameters of the start, once per fit)
            start[u] = ftz(rand_cell(u, seed, _NCA_STREAM, 1))
    return start^


def nca_fit[DEVICE: Bool](x: Int, codes: List[Int32], n: Int, d: Int, nc: Int, max_iter: Int, tol: Float32,
                          mut theta: List[Float32]) raises -> Int:
    """The fit from the start in `theta`, which holds components_ at the end; returns the iterations run."""
    var run: Int
    comptime if DEVICE:
        run = nca_fit_device(x, codes, n, d, nc, max_iter, tol, theta)
    else:
        var p = nc * d
        var words = List[Int32](capacity=n + 1)
        words.append(Int32(nc))
        words.extend(Span(codes))
        # the L-BFGS' own words, then the objective's
        var work = List[Float32](length=lbfgs_work(p) + nca_host_scratch(n, d, nc), fill=Float32(0.0))
        var slots = List[Float32](length=team_work(0, 0, 0), fill=Float32(0.0))
        var fw = rebind[FP](host_list_ptr(work))
        var th = rebind[FP](host_list_ptr(theta))
        var xp = FP(unsafe_from_address=x)
        var ip = IP(unsafe_from_address=Int(words.unsafe_ptr()))
        var team = team_at(0, 1, rebind[FP](host_list_ptr(slots)), 0, 0, 0)
        run = lbfgs[nca_objective_host, NCA_DECREASE](team, xp, xp, n, d, ip, fw, th, 0, p, max_iter, tol, fw, 0,
                                                      fw.unsafe_offset(lbfgs_work(p)))
        _ = len(work) + len(words) + len(slots) + len(theta)  # read and written through the pointers above
    return run if run >= 0 else -run


def nca_transform[DEVICE: Bool](x: Int, components: List[Float32], n: Int, d: Int, nc: Int, dst: Int) raises:
    """X components' into the caller's n x nc float32 words at `dst`: the objective's own map cell."""
    if n == 0:
        return
    comptime if DEVICE:
        nca_transform_device(x, components, n, d, nc, dst)
    else:
        var xp = FP(unsafe_from_address=x)
        var ap = rebind[FP](host_list_ptr(components))
        var yp = FP(unsafe_from_address=dst)
        var tasks = max(host_predict_task_count_work(n, n * d * nc), 1)
        var chunk = host_predict_chunk(n, tasks)

        def _rows(c: Int) {imm xp, imm ap, imm yp, imm n, imm d, imm nc, imm chunk}:
            for u in range(c * chunk * nc, min((c + 1) * chunk, n) * nc):  # native data loop (this task's rows)
                nca_map_cell(xp, ap, 0, d, nc, u, yp)

        host_parallelize(_rows, tasks)
        _ = len(components)  # read through `ap`
