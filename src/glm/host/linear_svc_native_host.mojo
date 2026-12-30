# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LinearSVC's one-vs-rest fit on the host column: the host QN solver (glm/host/qn_oracle.mojo) a class, behind the typed
LinearSVC requests.

ONE X A FIT. The solver's X (the dense rows, or the CSR and its CSC) is made once and every class's solve reads it.
THE CLASSES ACROSS THE CORES. A class's solve reads X, its own 0 / 1 targets and the row weights, and writes its own
words, so the classes run at once (`_classes_across`) and the words are those of one after another."""
from std.memory import ArcPointer, unsafe_memcpy
from core.fit_history import history_at
from core.host_parallel import host_parallelize
from core.host_predict_threads import HOST_MIN_TASK_WORK, host_predict_workers
from core.hostptr import i32_ptr, read_f32
from core.native_descriptor_abi import NativeDescriptorError
from core.request_words import request_int
from glm.estimators_host_positive import _positive
from glm.host.logistic_native_host import QnHostKernels
from glm.host.qn_oracle import host_qn_fit
from glm.host.qn_sparse_host import HostQnX
from glm.linear_svc_native_api import (
    LinearSvcFitRequest, LinearSvcFitState, LinearSvcOvrKernels, linear_svc_dispatch,
)

#: a row's loss and its derivative, in scalar operations
comptime _LOSS_WORK = 32
#: the objective evaluations a solve is counted as at the least when the classes' work is stated, unless max_iter is less
comptime _EVALUATIONS = 16


def _class_fit(x: ArcPointer[HostQnX], r: LinearSvcFitRequest, fit: Int, history: Int, coefficients: Int, info: Int,
               iterations: Int) raises:
    """Machine `fit`: class first_class + fit against the rest. Its width weights go to `coefficients`, its [objective,
    retcode, iterations] to `info` and its iteration count, an integer, to `iterations`, each at the machine's own place."""
    ref o = r.options
    var width = o.features + Int(o.intercept)
    var codes = i32_ptr(r.codes)
    var selected = Int32(o.first_class + fit)
    var target = List[Float32](length=o.rows, fill=Float32(0.0))
    for row in range(o.rows):  # native data loop (one class's targets, beside a solve of many passes over the rows)
        if codes[unsafe_offset=row] == selected:
            target[row] = Float32(1.0)
    var weights = read_f32(r.weights, o.rows) if r.weights != 0 else List[Float32]()
    var solved = List[Float32]()
    var answer = host_qn_fit(
        x, target^, o.rows, o.features, 2, o.l1, o.l2, o.gradient_tolerance, o.change_tolerance, o.max_iter,
        o.linesearch_max_iter, o.memory, o.intercept, o.normalized, r.weights != 0, o.loss, weights^, solved, 0.0, False,
        history, o.intercept_scaling,
    )
    unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=coefficients).unsafe_offset(fit * width),
                  src=solved.unsafe_ptr(), count=width)
    var words = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=info)
    words[unsafe_offset=3 * fit] = answer.fx
    words[unsafe_offset=3 * fit + 1] = Float32(answer.retcode)
    words[unsafe_offset=3 * fit + 2] = Float32(answer.n_iter)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=iterations)[unsafe_offset=fit] = answer.n_iter


def _classes_across(fits: Int, product: Int, passes: Int, whole: Int) -> Bool:
    """Whether the classes run at once, each on one core, or one after another with their passes over the cores: the form
    that costs an evaluation of every class less. `product`: the operations of one product with X, of which an evaluation
    has `passes` that the cores share (each when it clears the pool's grain); `whole`: the rest of an evaluation."""
    if fits <= 1:
        return False
    var workers = host_predict_workers()
    var threads = 1 if product < 2 * HOST_MIN_TASK_WORK else min(workers, product // HOST_MIN_TASK_WORK)
    return ((fits + workers - 1) // workers) * (passes * product + whole) <= fits * (passes * product // threads + whole)


struct LinearSvcHostKernels(LinearSvcOvrKernels):
    @staticmethod
    def fit(r: LinearSvcFitRequest, mut state: LinearSvcFitState) raises:
        ref o = r.options
        _positive(o.rows, "n_rows")
        _positive(o.features, "n_features")
        var fits = o.fits
        var x = ArcPointer[HostQnX](HostQnX(r.source, o.rows, o.features, o.csr))
        var iterations = List[Int](length=max(fits, 1), fill=0)
        var refused = List[String](length=max(fits, 1), fill=String(""))
        var coefficients_at = Int(state.coefficients.unsafe_ptr())
        var info_at = Int(state.info.unsafe_ptr())
        var iterations_at = Int(iterations.unsafe_ptr())
        var refused_at = Int(refused.unsafe_ptr())
        # an evaluation: X w and X' dz (of a sparse X both split, of a dense one X w), and each row's loss
        var product = 4 * request_int(r.source, 3) if o.csr else 2 * o.rows * o.features
        var passes = 2 if o.csr else 1
        var whole = _LOSS_WORK * o.rows + (0 if o.csr else product)
        if state.history == 0 and _classes_across(fits, product, passes, whole):

            def one(fit: Int) {imm x, imm r, imm coefficients_at, imm info_at, imm iterations_at, imm refused_at}:
                try:
                    _class_fit(x, r, fit, 0, coefficients_at, info_at, iterations_at)
                except problem:
                    MutPointer[String, MutUntrackedOrigin](unsafe_from_address=refused_at)[unsafe_offset=fit] = String(problem)

            host_parallelize(one, fits, max(min(o.max_iter, _EVALUATIONS), 1) * fits * (passes * product + whole))
            for fit in range(fits):  # small-loop(the classes: the first refusal)
                if refused[fit].byte_length() > 0:
                    raise Error(refused[fit])
        else:
            # one after another: their passes take the cores, or store_history keeps each solve's rows in class order
            for fit in range(fits):  # driver-loop: over the one-vs-rest machines
                _class_fit(x, r, fit, state.history, coefficients_at, info_at, iterations_at)
                if state.history != 0:
                    history_at(state.history)[].end_group()  # store_history: this machine's rows end here
        for fit in range(fits):  # small-loop(the classes' iteration counts)
            state.max_iterations = max(state.max_iterations, iterations[fit])


def linear_svc_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return linear_svc_dispatch[QnHostKernels, LinearSvcHostKernels](
        operation, aa, na, pp, np, ff, nf, result, context, sink)
