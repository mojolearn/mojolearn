# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN piece of the native dictionary-learning owner (DictionaryLearning,
MiniBatchDictionaryLearning, SparseCoder, SparsePCA, MiniBatchSparsePCA and
`sparse_encode`; bindings/dict_learning_native.mojo is UNPACK and PACK):
`_dict_learning`, `_sparse_encode`, the mini-batch loop and the SparsePCA
ridge projection over the typed kit (bindings/decomp_kit_run.mojo). Same
x_decomp operations, same words, same order: the bits do not move. Every
option arrives as a typed word from UNPACK; no Python (lane
entangled-decompkit, 2026-11-12).

The Gram `G = D D^T` of a query's fitted components is served from the
model's resident record by UNPACK (`g_held`, -1 on a miss); RUN computes it
on a miss and reports the matrix (`gram`) so PACK can keep it for the next
query (N339, N333). The words are the ones this gemm computes, so no bit
changes.

Typed core (lane typed-core-L7 wave 2, 2026-12-04; docs/plans/TYPED_CORE.md): every decision the door
(bindings/dict_learning_native_unpack.mojo, _pack.mojo) and the native member (core/xdecomp_member.mojo) each made
is one function here, called by both. Old site -> new site (the same expression on the same words: no value
changes):

| decision | old | new |
|---|---|---|
| lars / omp nonzero budget int(min(max(m / 10, 1), kc)) | door `_encode_words`, member `_encode` | `dl_encode_budget` |
| whether a query's encode reads a Gram (not threshold) | door `_gram` (`algorithm == 4`), member `words.algorithm != 4` | `dl_needs_gram` |
| n_components default (X's width when None) | door DL / MBDL / SPCA fits, member `_fit_dl` / `_fit_spca` | `dl_fit_components` |
| fit_transform's sign split | door `project and split_sign` | `dl_fit_split` |
| batch = min(batch_size, n), its zero refusal, per_pass = ceil(n / batch) | door `_minibatch_words`, member `_fit_dl` / `_fit_spca` | `dl_batch_plan` |
| n_iter_ = ceil(n_steps / per_pass) | door MBDL / MBSPCA PACK, member `_fit_dl` / `_fit_spca` | `dl_minibatch_iters` |
| SparseCoder's dictionary / X width refusal | door `sparse_coder` fit, member `_fit_coder` | `dl_coder_check_width` |
"""
from std.memory import unsafe_memcpy
from x_decomp.decomp_kit_run import (
    DKit, DK_SUB, DK_ADD, DK_MUL, DK_DIV, DK_MAXS, DK_MINS, DK_SCALE, DK_SOFT, DK_SQ, DK_SQRT, DK_SELECT,
)
from x_decomp.descriptor_schema import XD_DICT_LEARNING, XD_DICT_MINIBATCH, XD_DICT_MB_PARTIAL


struct EncodeWords(Copyable, Movable):
    """`_sparse_encode`'s options, read once by UNPACK: `algorithm` the
    position in `_SPARSE_ALGOS` (0 lasso_lars, 1 lasso_cd, 2 lars, 3 omp,
    4 threshold), `count` the nonzero budget (lars, omp), `reg` the alpha,
    `max_iter` and `positive` (lasso), `positive_flag` (threshold; lars and omp refuse it)."""
    var algorithm: Int
    var count: Int
    var reg: Float64
    var max_iter: Int
    var positive: Int
    var positive_flag: Bool
    var split_sign: Bool

    def __init__(out self, algorithm: Int, count: Int, reg: Float64, max_iter: Int, positive: Int,
                 positive_flag: Bool, split_sign: Bool):
        self.algorithm = algorithm
        self.count = count
        self.reg = reg
        self.max_iter = max_iter
        self.positive = positive
        self.positive_flag = positive_flag
        self.split_sign = split_sign


struct Gram(Copyable, Movable):
    """The Gram a query's encode used: `served` the record's matrix (-1 on a
    miss), `computed` the one RUN made (-1 when served or not needed)."""
    var served: Int
    var computed: Int

    def __init__(out self, served: Int):
        self.served = served
        self.computed = -1


#: `_SPARSE_ALGOS` position of "threshold", the one encode that reads no Gram.
comptime DL_ALGO_THRESHOLD = 4


@always_inline
def dl_encode_budget(has_given: Bool, given: Int, m: Int, kc: Int) -> Int:
    """The lars / omp nonzero budget: the given n_nonzero_coefs, else int(min(max(m / 10, 1), kc)) for the code's
    input width m and kc atoms."""
    if has_given:
        return given
    return Int(min(max(Float64(m) / 10.0, Float64(1.0)), Float64(kc)))


@always_inline
def dl_needs_gram(words: EncodeWords) -> Bool:
    """Whether the encode reads the Gram D D^T (every algorithm but threshold)."""
    return words.algorithm != DL_ALGO_THRESHOLD


@always_inline
def dl_fit_components(cols: Int, has_requested: Bool, requested: Int) -> Int:
    """The atom count: n_components when given, else X's width."""
    return requested if has_requested else cols


@always_inline
def dl_fit_split(project: Bool, split_sign: Bool) -> Bool:
    """DictionaryLearning fit_transform's code is split by sign when asked; a plain fit never splits."""
    return project and split_sign


@fieldwise_init
struct DlBatchPlan(ImplicitlyCopyable, Movable):
    """The mini-batch loop's batch (min(batch_size, n), positive) and the batches per pass ceil(n / batch)."""
    var batch: Int
    var per_pass: Int


def dl_batch_plan(batch_size: Int, n: Int) raises -> DlBatchPlan:
    """The batch and passes of the mini-batch loop over n rows; a batch below one is refused in Python's words."""
    var batch = min(batch_size, n)
    if batch <= 0:
        raise Error("integer division or modulo by zero")
    return DlBatchPlan(batch, -((-n) // batch))


@always_inline
def dl_minibatch_iters(steps: Int, per_pass: Int) -> Int:
    """n_iter_ of a mini-batch fit: ceil(steps / per_pass)."""
    return -((-steps) // per_pass)


def dl_coder_check_width(rows: Int, cols: Int, x_rows: Int, x_cols: Int) raises:
    """SparseCoder's fit refusal of an X whose width is not the dictionary's (rows x cols)."""
    if x_cols != cols:
        raise Error("Dictionary and X have different numbers of features:dictionary.shape: ("
                    + String(rows) + ", " + String(cols) + ") X.shape: (" + String(x_rows) + ", "
                    + String(x_cols) + ")")


def dl_gram(mut kit: DKit, d: Int, mut gram: Gram) raises -> Int:
    if gram.served >= 0:
        return gram.served
    var g = kit.mm(d, d, tb=True)
    gram.computed = g
    return g


def dl_split_sign(mut kit: DKit, code: Int) raises -> Int:
    # [max(code, 0), -min(code, 0)] side by side.
    var positive = kit.ew(DK_MAXS, code, scalar=0.0)
    var low = kit.ew(DK_MINS, code, scalar=0.0)
    var negative = kit.ew(DK_SCALE, low, scalar=-1.0)
    return kit.hstack([positive, negative])


def dl_sparse_encode(mut kit: DKit, x: Int, d: Int, words: EncodeWords, init: Int, mut gram: Gram,
                     cov: Int = -1) raises -> Int:
    # `_expansion_decomp._sparse_encode`. `cov` (-1: none): the caller's D X^T, read in place of the product by every
    # algorithm but lasso_cd (1), which forms its own in scikit-learn too.
    var index = words.algorithm
    var n = kit.nrows(x)
    var m = kit.ncols(x)
    var kc = kit.nrows(d)
    # lane w849: scikit-learn's _check_positive_coding (the flag was dropped for these two)
    if (index == 2 or index == 3) and words.positive_flag:
        raise Error("ValueError: Positive constraint not supported for '" + ("lars" if index == 2 else "omp")
                    + "' coding method.")
    if index == 2:
        var g = dl_gram(kit, d, gram)
        var q = kit.transpose(cov) if cov >= 0 else kit.mm(x, d, tb=True)
        return kit.lars_rows(g, q, m, words.count)
    var q = kit.transpose(cov) if cov >= 0 and index != 1 else kit.mm(x, d, tb=True)
    if index == 4:
        var code = kit.ew(DK_SOFT, q, scalar=words.reg)
        if words.positive_flag:
            return kit.ew(DK_MAXS, code, scalar=0.0)
        return code
    var g = dl_gram(kit, d, gram)
    if index == 3:
        return kit.omp_rows(g, q, words.count)
    var w = -1
    if index == 1 and init >= 0:
        # (an init from the device is the kit's own copy already, `DKit.lend`, updated in place: lane w910)
        w = init if kit.matrices[init].device >= 0 else kit.copy_host(init)
    else:
        w = kit.zeros(n, kc)
    return kit.lasso_rows(g, q, w, words.reg, words.max_iter, 1e-8, words.positive)


def dl_encode_run(mut kit: DKit, x: Int, d: Int, words: EncodeWords, mut gram: Gram) raises -> Int:
    # `_SparseCoding._encode`: the code, split by sign when asked.
    var code = dl_sparse_encode(kit, x, d, words, -1, gram)
    if words.split_sign:
        return dl_split_sign(kit, code)
    return code


def dl_inverse_run(mut kit: DKit, c: Int, d: Int, split_sign: Bool) raises -> Int:
    # `_SparseCoding.inverse_transform`: code @ components_.
    var code = c
    if split_sign:
        var h = kit.nrows(d)
        var plus = kit.cols_of(code, 0, h)
        var minus = kit.cols_of(code, h, 2 * h)
        code = kit.ew(DK_SUB, plus, minus)
    return kit.mm(code, d)


struct DictWords(Copyable, Movable):
    """`_dict_learning`'s options, read once by UNPACK."""
    var components: Int
    var alpha: Float64
    var max_iter: Int
    var tol: Float64
    var method: Int
    var seed: Int           # masked to 32 bits
    var positive_dict: Bool
    var positive_code: Bool
    var method_max_iter: Int

    def __init__(out self, components: Int, alpha: Float64, max_iter: Int, tol: Float64, method: Int, seed: Int,
                 positive_dict: Bool, positive_code: Bool, method_max_iter: Int):
        self.components = components
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.method = method
        self.seed = seed
        self.positive_dict = positive_dict
        self.positive_code = positive_code
        self.method_max_iter = method_max_iter


struct DictFit(Movable):
    """`_dict_learning`'s (code, D, errors, n_iter)."""
    var code: Int
    var d: Int
    var errors: List[Float64]
    var done: Int

    def __init__(out self):
        self.code = -1
        self.d = -1
        self.errors = List[Float64]()
        self.done = 0


def dl_dict_learning(mut kit: DKit, x: Int, words: DictWords, ci: Int, di: Int, keep_code: Bool = False) raises -> DictFit:
    # `_expansion_decomp._dict_learning`. `keep_code` (lane w1042): the caller hands the code on to a device step, so on a
    # GPU image the loop leaves it in a device matrix of the kit instead of the host words its start came in.
    var nc = words.components
    var code: Int
    var d: Int
    if ci >= 0 and di >= 0:
        code = ci
        d = di
    else:
        var usv = kit.thin_svd(x, min(kit.nrows(x), kit.ncols(x)), True)
        code = usv[0]
        var st = kit.transpose(usv[1])
        d = kit.ew(DK_MUL, usv[2], st)
    var r = kit.nrows(d)
    if nc <= r:
        code = kit.cols_of(code, 0, nc)
        d = kit.rows_of(d, 0, nc)
    else:
        var code_pad = kit.zeros(kit.nrows(code), nc - r)
        code = kit.hstack([code, code_pad])
        var d_pad = kit.zeros(nc - r, kit.ncols(d))
        d = kit.vstack([d, d_pad])
    # The loop (encode, atom update, cost, stopping test) is ONE call on host
    # copies of the code and the dictionary, written in place.
    code = kit.copy_host(code)
    d = kit.copy_host(d)
    var slots = max(words.max_iter, 1)
    var store = List[Float64](length=slots, fill=0.0)
    var kept = kit.device_output(kit.nrows(x), nc) if keep_code and kit.resident else -1
    # X where it is (lane w1042; before: a device X came home here and the loop uploaded it again): its pool id, or -1
    var x_id = kit.matrices[x].device
    var params: List[Int] = [kit.nrows(x), kit.ncols(x), nc, words.method, words.max_iter, words.method_max_iter,
                             Int(words.positive_dict), Int(words.positive_code), words.seed, -1, -1,
                             x_id, kit.matrices[kept].device if kept >= 0 else -1]
    var floats: List[Float64] = [words.alpha, words.tol]
    # ii is the result, the count of recorded errors comes back in `written`.
    var written = List[Int](length=1, fill=0)
    # (beside a pool id X's address word is not read: the dictionary's, which is never null)
    var addresses: List[Int] = [kit.at(d if x_id >= 0 else x), kit.at(code), kit.at(d), Int(store.unsafe_ptr()),
                                Int(written.unsafe_ptr())]
    var done = kit.xd(XD_DICT_LEARNING, addresses, params, floats)
    if kept >= 0:
        code = kept
    else:
        kit.wrote_host(code)
    kit.wrote_host(d)
    var recorded = max(min(written[0], slots), 0)
    _ = written^
    var result = DictFit()
    result.errors = List[Float64](length=recorded, fill=0.0)
    if recorded > 0:
        unsafe_memcpy(dest=result.errors.unsafe_ptr(), src=store.unsafe_ptr(), count=recorded)
    _ = store^  # keep the error store alive through the call above
    result.code = code
    result.d = d
    result.done = done
    return result^


struct MiniBatchWords(Copyable, Movable):
    """The mini-batch loop's options, read once by UNPACK (`batch` already
    min(batch_size, n) and positive, `steps` max_iter * per_pass)."""
    var batch: Int
    var seed: Int           # masked to 32 bits
    var shuffle: Bool
    var steps: Int
    var patience: Int       # -1: no limit
    var method: Int
    var transform_max_iter: Int
    var positive_dict: Bool
    var positive_code: Bool
    var alpha: Float64
    var tol: Float64

    def __init__(out self, batch: Int, seed: Int, shuffle: Bool, steps: Int, patience: Int, method: Int,
                 transform_max_iter: Int, positive_dict: Bool, positive_code: Bool, alpha: Float64, tol: Float64):
        self.batch = batch
        self.seed = seed
        self.shuffle = shuffle
        self.steps = steps
        self.patience = patience
        self.method = method
        self.transform_max_iter = transform_max_iter
        self.positive_dict = positive_dict
        self.positive_code = positive_code
        self.alpha = alpha
        self.tol = tol


struct MiniBatchFit(Movable):
    """A mini-batch dictionary fit (lane w520-s3, 2026-12-20): the dictionary and the steps taken, and with `stats`
    asked the inner statistics A (nc x nc) and B (m x nc) as host kit matrices and the resample count the fit ends
    with (scikit-learn's `_A`, `_B`, which `partial_fit` continues from); a, b -1 and counter 0 when not asked."""
    var d: Int
    var steps: Int
    var a: Int
    var b: Int
    var counter: Int

    def __init__(out self, d: Int, steps: Int, a: Int, b: Int, counter: Int):
        self.d = d
        self.steps = steps
        self.a = a
        self.b = b
        self.counter = counter


def dl_minibatch_fit(mut kit: DKit, x: Int, nc: Int, dict_init: Int, words: MiniBatchWords) raises -> Tuple[Int, Int]:
    # MiniBatchDictionaryLearning.fit's steps on X (n x m): (D, n_steps_), no inner statistics kept (MiniBatchSparsePCA)
    var fit = dl_minibatch_fit_stats(kit, x, nc, dict_init, words, False)
    return (fit.d, fit.steps)


def dl_minibatch_start(mut kit: DKit, x: Int, nc: Int, dict_init: Int) raises -> Int:
    """The starting dictionary (nc x m) of a mini-batch dictionary fit and of a first partial_fit (scikit-learn's
    `_initialize_dict`): dict_init when given, else S V^T of the thin SVD of X, cut to nc rows or padded with zero
    rows (lane w520-s3: moved out of the fit so both run one body)."""
    var n = kit.nrows(x)
    var m = kit.ncols(x)
    var d: Int
    if dict_init >= 0:
        d = dict_init
    else:
        var usv = kit.thin_svd(x, min(n, m), True)
        var st = kit.transpose(usv[1])
        d = kit.ew(DK_MUL, usv[2], st)
    if nc <= kit.nrows(d):
        d = kit.rows_of(d, 0, nc)
    else:
        var pad = kit.zeros(nc - kit.nrows(d), m)
        d = kit.vstack([d, pad])
    return d


def dl_minibatch_fit_stats(mut kit: DKit, x: Int, nc: Int, dict_init: Int, words: MiniBatchWords,
                           stats: Bool) raises -> MiniBatchFit:
    # MiniBatchDictionaryLearning.fit's steps on X (n x m); with `stats` the inner statistics and the resample count
    # come back too (one more nc x nc and m x nc host matrix, written by the same step loop, read by nobody else)
    var n = kit.nrows(x)
    var m = kit.ncols(x)
    var d = dl_minibatch_start(kit, x, nc, dict_init)
    var xt = x
    if words.shuffle:
        var draws = kit.rand(1, n, words.seed, 50, 0)
        var order = kit.order(draws)
        xt = kit.take_rows(x, order)
    # The step loop is ONE call on a host copy of the dictionary.
    d = kit.copy_host(d)
    var params: List[Int] = [n, m, nc, words.method, 0, words.transform_max_iter, Int(words.positive_dict),
                             Int(words.positive_code), words.seed, -1, words.patience, words.batch, words.steps]
    var floats: List[Float64] = [words.alpha, words.tol]
    var a = -1
    var b = -1
    var counter_word = List[Int](length=1, fill=0)
    var addresses: List[Int] = [kit.at(xt), kit.at(d)]
    if stats:
        a = kit.zeros(nc, nc)
        b = kit.zeros(m, nc)
        addresses.append(kit.at(a))
        addresses.append(kit.at(b))
        addresses.append(Int(counter_word.unsafe_ptr()))
    else:
        addresses.append(0)
        addresses.append(0)
        addresses.append(0)
    var step = kit.xd(XD_DICT_MINIBATCH, addresses, params, floats) - 1
    kit.wrote_host(d)
    if stats:
        kit.wrote_host(a)
        kit.wrote_host(b)
    return MiniBatchFit(d, step + 1, a, b, counter_word[0])


def dl_minibatch_partial(mut kit: DKit, x: Int, d: Int, a: Int, b: Int, counter: Int, step: Int,
                         words: MiniBatchWords) raises -> MiniBatchFit:
    """MiniBatchDictionaryLearning.partial_fit's step (lane w520-s3, 2026-12-20): the whole of X (n x m, in order)
    one batch at step `step` (n_steps_ before the call) from the dictionary d (nc x m) and the inner statistics a
    (nc x nc), b (m x nc) with resample count `counter`; the new ones come back as host kit matrices (steps 1). ONE
    owner call (XD_DICT_MB_PARTIAL), the fit's step statements (x_decomp/dictl.mojo `minibatch_step`). Once per
    partial_fit."""
    var n = kit.nrows(x)
    var m = kit.ncols(x)
    var nc = kit.nrows(d)
    var dh = kit.copy_host(d)
    var ah = kit.copy_host(a)
    var bh = kit.copy_host(b)
    var counter_word = List[Int](length=1, fill=counter)
    var params: List[Int] = [n, m, nc, words.method, 0, words.transform_max_iter, Int(words.positive_dict),
                             Int(words.positive_code), words.seed, -1, words.patience, step]
    var floats: List[Float64] = [words.alpha, words.tol]
    var addresses: List[Int] = [kit.at(x), kit.at(dh), kit.at(ah), kit.at(bh), Int(counter_word.unsafe_ptr())]
    _ = kit.xd(XD_DICT_MB_PARTIAL, addresses, params, floats)
    kit.wrote_host(dh)
    kit.wrote_host(ah)
    kit.wrote_host(bh)
    return MiniBatchFit(dh, 1, ah, bh, counter_word[0])


def dl_normalize(mut kit: DKit, c: Int) raises -> Int:
    # `_BaseSparsePCA._normalize`: each row over its norm (a zero row kept).
    var squares = kit.ew(DK_SQ, c)
    var sums = kit.rowsum(squares)
    var norms = kit.ew(DK_SQRT, sums)
    var one = kit.const(1.0)
    var safe = kit.ew(DK_SELECT, norms, norms, one, 0.0)
    return kit.ew(DK_DIV, c, safe)


def dl_spca_project(mut kit: DKit, x: Int, mean: Int, comps: Int, ridge_alpha: Float32,
                    mut gram: Gram) raises -> Int:
    # `_BaseSparsePCA.transform`: ridge regression of the centered rows (the
    # ridge diagonal and the factor depend on ridge_alpha too and are formed
    # per call).
    var xc = kit.ew(DK_SUB, x, mean)
    var g0 = dl_gram(kit, comps, gram)
    var alpha = kit.const(ridge_alpha)
    var g = kit.diag_add(g0, alpha)
    var factor = kit.lu(g)
    var rhs = kit.mm(comps, xc, tb=True)
    var solved = kit.lu_solve(factor[0], factor[1], rhs)
    return kit.transpose(solved)


def dl_spca_inverse(mut kit: DKit, x: Int, mean: Int, comps: Int) raises -> Int:
    var product = kit.mm(x, comps)
    return kit.ew(DK_ADD, product, mean)


struct SpcaFit(Movable):
    """SparsePCA / MiniBatchSparsePCA fit's results for PACK."""
    var mean: Int
    var comps: Int
    var errors: List[Float64]
    var done: Int           # SparsePCA's n_iter_
    var steps: Int          # MiniBatchSparsePCA's n_steps
    var projected: Int      # fit_transform's projection, -1 when not asked

    def __init__(out self):
        self.mean = -1
        self.comps = -1
        self.errors = List[Float64]()
        self.done = 0
        self.steps = 0
        self.projected = -1


def dl_spca_fit_run(mut kit: DKit, x: Int, vi: Int, ui: Int, minibatch: Bool, dict_words: DictWords,
                    mb_words: MiniBatchWords, encode: EncodeWords, project: Bool,
                    ridge_alpha: Float32) raises -> SpcaFit:
    """SparsePCA / MiniBatchSparsePCA fit (and fit_transform's ridge
    projection of the X, mean and components the fit holds). `vi` / `ui`
    the admitted V_init / U_init (-1 when absent)."""
    var result = SpcaFit()
    var nc = dict_words.components
    var mean = kit.colmean(x)
    var xc = kit.ew(DK_SUB, x, mean)
    var comps: Int
    if not minibatch:
        var ci = -1
        if vi >= 0:
            ci = kit.transpose(vi)
        var di = -1
        if ui >= 0:
            di = kit.transpose(ui)
        var xct = kit.transpose(xc)
        var fit = dl_dict_learning(kit, xct, dict_words, ci, di)
        var code_t = kit.transpose(fit.code)
        comps = dl_normalize(kit, code_t)
        swap(result.errors, fit.errors)  # take the words, leave `fit` whole
        result.done = fit.done
    else:
        # MiniBatchDictionaryLearning(n_components=nc, fit_algorithm=method,
        # transform_algorithm="lasso_lars", transform_alpha=alpha, ...) on X^T.
        var xt = kit.transpose(xc)
        var fit = dl_minibatch_fit(kit, xt, nc, -1, mb_words)
        var gram = Gram(-1)
        var code = dl_sparse_encode(kit, xt, fit[0], encode, -1, gram)
        var code_t = kit.transpose(code)
        comps = dl_normalize(kit, code_t)
        result.steps = fit[1]
    result.mean = mean
    result.comps = comps
    if project:
        var gram = Gram(-1)
        result.projected = dl_spca_project(kit, x, mean, comps, ridge_alpha, gram)
    return result^
