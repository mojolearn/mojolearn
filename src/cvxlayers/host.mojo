# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONVEX LAYERS ON THE HOST COLUMN: a batch's problems split over the host's cores, each problem whole in one task with its own words, or
(cvxlayers/words.mojo `cv_spread`) one large problem after another, its stages across the cores. The bodies are the device's. HOST ONLY."""
from core.d64_words import dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from cvxlayers.adjoint_body import CvPulled, adjoint_problem
from cvxlayers.cone_body import CvAnswer, cone_problem
from cvxlayers.nearest_cells import bounded, simplex_line
from cvxlayers.request import CvArray, CvRequest, G_A, G_B, G_C, G_G, G_GS, G_GX, G_GY, G_H, G_P, G_S, G_X, G_Y
from cvxlayers.system_cells import CvProgram
from cvxlayers.words import CvLayout, cv_spread
from optimize.simplex_body import VF, VI, VW


@always_inline
def _singles(a: CvArray, none: Int) -> VF:
    """The array's numbers, or a word that is never read."""
    return VF(MutPointer[Float32, MutAnyOrigin](unsafe_from_address=a.address if a.address != 0 else none))


@always_inline
def _wholes(a: CvArray) -> VI:
    return VI(MutPointer[Int32, MutAnyOrigin](unsafe_from_address=a.address))


def programs_on_host[ADJOINT: Bool](r: CvRequest) raises:
    """Every problem of the call: the solve, or its gradient. The answers are the call's own fields; each word is written."""
    var L = CvLayout(r.g, ADJOINT)
    var per = L.total
    var work = L.nr * L.nr * L.nr // 3 + r.g.n * r.g.n * r.g.m // 2 + 64
    if not ADJOINT:
        work *= 16  # (about the iterations of a solve: it sizes the tasks, and no word depends on it)
    var spread = cv_spread(r.g, L.nr, r.batch, r.iterations)
    var tasks = 1 if spread else max(host_predict_task_count_work(r.batch, r.batch * work), 1)
    var chunk = host_predict_chunk(r.batch, tasks)
    var words = List[UInt64](length=tasks * per, fill=UInt64(0))
    var one = List[Float32](length=1, fill=Float32(0))  # what stands for an array that is not given
    var none = Int(one.unsafe_ptr())
    var pi = VI(MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(r.plan.unsafe_ptr())))
    var base = VW(MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(words.unsafe_ptr())))
    var C = CvProgram(_singles(r.given[G_P], none), _singles(r.given[G_C], none), _singles(r.given[G_A], none), _singles(r.given[G_B], none),
                      _singles(r.given[G_G], none), _singles(r.given[G_H], none), dw(r.weight))
    var batch = r.batch
    comptime if ADJOINT:
        var R = CvPulled(_singles(r.given[G_X], none), _singles(r.given[G_Y], none), _singles(r.given[G_S], none), _singles(r.given[G_GX], none),
                         _singles(r.given[G_GY], none), _singles(r.given[G_GS], none), _singles(r.answers[0], none), _singles(r.answers[1], none),
                         _singles(r.answers[2], none), _singles(r.answers[3], none), _wholes(r.answers[4]))
        if spread:
            for b in range(batch):  # native data loop (over the problems, each on every core)
                adjoint_problem[True](b, C, R, pi, base)
        else:
            def pull(t: Int) {imm C, imm R, imm pi, imm base, imm per, imm chunk, imm batch}:
                for b in range(t * chunk, min((t + 1) * chunk, batch)):  # native data loop (this task's problems)
                    adjoint_problem[False](b, C, R, pi, base.words_from(t * per))

            host_parallelize(pull, tasks, batch * work)
    else:
        var eps = dw(r.eps)
        var R = CvAnswer(_singles(r.answers[0], none), _singles(r.answers[1], none), _singles(r.answers[2], none), _singles(r.answers[3], none),
                         _singles(r.answers[4], none), _wholes(r.answers[5]), _wholes(r.answers[6]), _wholes(r.answers[7]))
        if spread:
            for b in range(batch):  # native data loop (over the problems, each on every core)
                cone_problem[True](b, C, R, pi, base, eps)
        else:
            def solve(t: Int) {imm C, imm R, imm pi, imm base, imm per, imm chunk, imm batch, imm eps}:
                for b in range(t * chunk, min((t + 1) * chunk, batch)):  # native data loop (this task's problems)
                    cone_problem[False](b, C, R, pi, base.words_from(t * per), eps)

            host_parallelize(solve, tasks, batch * work)
    _ = words^  # read by the tasks through their addresses
    _ = one^


def simplex_on_host(v: CvArray, x: CvArray, step: Int, count: Int, radius: Float64) raises:
    """Every line of `count` numbers, `step` apart."""
    var lines = v.count // count
    var tasks = max(host_predict_task_count_work(lines, 4 * v.count), 1)
    var chunk = host_predict_chunk(lines, tasks)
    var src = _singles(v, 0)
    var dst = _singles(x, 0)
    var r = dw(radius)

    def task(t: Int) {imm src, imm dst, imm step, imm count, imm r, imm lines, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, lines)):  # native data loop (this task's lines)
            simplex_line(src, dst, i // step * step * count + i % step, step, count, r)

    host_parallelize(task, tasks, 4 * v.count)


def box_on_host(v: CvArray, lower: CvArray, upper: CvArray, x: CvArray) raises:
    var count = v.count
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var src = _singles(v, 0)
    var lo = _singles(lower, 0)
    var hi = _singles(upper, 0)
    var dst = _singles(x, 0)
    var lows = lower.count
    var highs = upper.count

    def task(t: Int) {imm src, imm lo, imm hi, imm dst, imm lows, imm highs, imm count, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's numbers)
            dst[i] = bounded(src[i], lo[i % lows], hi[i % highs])

    host_parallelize(task, tasks, count)
