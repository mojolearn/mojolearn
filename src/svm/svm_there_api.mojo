# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A KERNEL SVM'S FIT WHOSE LABELS (OR TARGETS) AND BOUNDS LIE IN DEVICE SLOTS (lane w1090f; core/member_abi.mojo
MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT): the typed calls of operations 2 to 4 of the SVC device table
(svm/svc_native_api.mojo), whose bodies are svm/svm_there_device.mojo's. Words only: no device code, no numbers here.

Every array of a row's length such a fit makes (a pair's row numbers, labels and bounds, Platt's shuffle, folds and
held-out decisions) is a slot of the hand-off store, named by THE FOLD X WORD (negative, core/fold_x_word.mojo); what comes
home is a count, a model's own words, and Platt's two parameters. A fit on host words never comes here: it runs the
operations and the statements it ran."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from svm.svc_native_api import SvcFitRequest
from svm.svr_native_api import SvrFitRequest

#: one binary solve: a [x, labels, dual, support, vectors, info (8), bounds (0: none)], x, labels and bounds slots' words
comptime SVM_THERE_FIT = 2
#: one regression solve: a [x, targets, dual, support, vectors, info (6), bounds (0: none)]
comptime SVM_THERE_FIT_SVR = 3
#: the row work around the solves; its first integer is one of SVM_GLUE_*
comptime SVM_THERE_GLUE = 4

comptime SVM_THERE_FIT_ADDRESSES = 7
comptime SVM_THERE_FIT_INTS = 7  # n_rows, n_features, kernel, max_iter, nochange_steps, degree, scale_gamma
comptime SVM_THERE_FIT_FLOATS = 6  # gamma, C, epsilon, tol, coef0, nu
comptime SVM_THERE_GLUE_ADDRESSES = 6
comptime SVM_THERE_GLUE_INTS = 5
comptime SVM_THERE_GLUE_FLOATS = 1

#: the rows of class ci or cj in row order: a [codes, bounds or 0, row numbers, labels, the pair's bounds or 0], p [n, ci,
#: cj] -> how many
comptime SVM_GLUE_SELECT = 0
#: rows of a slot by row numbers [first, first + count) of another: a [src, row numbers, dst, columns or 0],
#: p [first, count, width, rows]; with a slot of column numbers `src` is a kernel matrix, rows x rows
comptime SVM_GLUE_TAKE = 1
#: the row numbers at a model's host positions, into host words: a [row numbers, positions int32, dst int32], p [n, count]
comptime SVM_GLUE_PICK = 2
#: Platt's shuffle of [0, n), and zeroed decisions: a [order, decisions], p [n, the key's low and high 32 bits]
comptime SVM_GLUE_ORDER = 3
#: one fold: a [row numbers, order, labels, the fold's row numbers (training, then held), its training labels], p [n,
#: begin, end] -> the training rows of class i
comptime SVM_GLUE_FOLD = 4
#: a fold's decisions into the pair's: a [src, decisions], p [at, count]
comptime SVM_GLUE_PLACE = 5
#: the decisions back in row order, their signs, and libsvm's sigmoid: a [decisions, order, labels, the folds' constants
#: (10 host float32), dst (2 host float64)], p [n]
comptime SVM_GLUE_PLATT = 6
#: the per-row bounds C * class_weight[y_i] * sample_weight_i: a [sample weights (0 none; a slot of float32, or host
#: float64), codes (0 without class weights), class weights (k host float64, or 0), dst], p [n, k], f [C]
comptime SVM_GLUE_BOUNDS = 7


@fieldwise_init
struct SvmThere(Copyable, Movable):
    """The calls, through the device table's entry the caller holds. Each waits for its work."""
    var device: NativeDescriptorCall

    def fit(self, r: SvcFitRequest) raises -> Int:
        """n_support; `info` receives the eight words of the device form."""
        var a: Array[Int, 7] = [r.x, r.labels, r.dual, r.support, r.vectors, r.info, r.bounds]
        var p: Array[Int, 7] = [r.rows, r.features, r.kernel, r.max_iter, r.nochange_steps, r.degree,
                                Int(r.scale_gamma)]
        var f: Array[Float64, 6] = [r.gamma, r.c, 0.0, r.tol, r.coef0, r.nu]
        return native_descriptor_call_fixed(self.device, SVM_THERE_FIT, a, p, f)

    def fit_svr(self, r: SvrFitRequest) raises -> Int:
        """n_support; `info` receives the six words of the device form."""
        var a: Array[Int, 7] = [r.x, r.target, r.dual, r.support, r.vectors, r.info, r.bounds]
        var p: Array[Int, 7] = [r.rows, r.features, r.kernel, r.max_iter, r.nochange_steps, r.degree,
                                Int(r.scale_gamma)]
        var f: Array[Float64, 6] = [r.gamma, r.c, r.epsilon, r.tolerance, r.coef0, r.nu]
        return native_descriptor_call_fixed(self.device, SVM_THERE_FIT_SVR, a, p, f)

    def _glue(self, what: Int, a0: Int, a1: Int, a2: Int, a3: Int, a4: Int, p1: Int, p2: Int = 0, p3: Int = 0,
              p4: Int = 0, c: Float64 = 0.0) raises -> Int:
        var a: Array[Int, 6] = [a0, a1, a2, a3, a4, 0]
        var p: Array[Int, 5] = [what, p1, p2, p3, p4]
        var f: Array[Float64, 1] = [c]
        return native_descriptor_call_fixed(self.device, SVM_THERE_GLUE, a, p, f)

    def select(self, codes: Int, bounds: Int, n: Int, ci: Int, cj: Int, index: Int, labels: Int,
               pair_bounds: Int) raises -> Int:
        return self._glue(SVM_GLUE_SELECT, codes, bounds, index, labels, pair_bounds, n, ci, cj)

    def take(self, src: Int, rows: Int, width: Int, index: Int, first: Int, count: Int, dst: Int,
             columns: Int = 0) raises:
        _ = self._glue(SVM_GLUE_TAKE, src, index, dst, columns, 0, first, count, width, rows)

    def pick(self, index: Int, n: Int, positions: Int, count: Int, dst: Int) raises:
        _ = self._glue(SVM_GLUE_PICK, index, positions, dst, 0, 0, n, count)

    def order(self, dst: Int, decisions: Int, n: Int, key_lo: Int, key_hi: Int) raises:
        _ = self._glue(SVM_GLUE_ORDER, dst, decisions, 0, 0, 0, n, key_lo, key_hi)

    def fold(self, index: Int, order: Int, labels: Int, n: Int, begin: Int, end: Int, rows: Int,
             fold_labels: Int) raises -> Int:
        return self._glue(SVM_GLUE_FOLD, index, order, labels, rows, fold_labels, n, begin, end)

    def place(self, src: Int, decisions: Int, at: Int, count: Int) raises:
        _ = self._glue(SVM_GLUE_PLACE, src, decisions, 0, 0, 0, at, count)

    def platt(self, decisions: Int, order: Int, labels: Int, consts: Int, n: Int, dst: Int) raises:
        _ = self._glue(SVM_GLUE_PLATT, decisions, order, labels, consts, dst, n)

    def bounds(self, sample_weights: Int, codes: Int, class_weights: Int, n: Int, k: Int, c: Float64,
               dst: Int) raises:
        _ = self._glue(SVM_GLUE_BOUNDS, sample_weights, codes, class_weights, dst, 0, n, k, c=c)
