# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST'S SPLITS BY STAGE, FOR THE GRAIN CHECK (lane w969, 2026-12-27; suite module, no `main`:
checks/native_tests/host_grain_check.mojo runs each function at every worker ceiling from 1 to 7 and compares the words). Each function
makes one call large enough to split and gives its answer's words: sampler chains, AutoARIMA's orders, the state-space filters,
causal's folds and predictions, a batch source's reads, the spatial stages, a tokenizer's batch.

TWO WAYS A SPLIT CAN BE WRONG. Where the ceiling sets how many tasks there are, a wrong cut gives other words at another ceiling,
which the caller compares. Where the tasks are the call's own units whatever the ceiling (a block of filters, a chunk of points,
a record), a wrong cut gives the same wrong words at every ceiling: those functions hold their answer to another way of making
it, one filter at a time or the values known by hand, and raise in words.

FAULT ARMS (tools/identity_lanes/native_faults.checks, lane w969): one a function; the comment there says which comparison fails."""
from std.memory import bitcast
from arima.arima_entry_table import ARIMA_OP_FLAGS, ARIMA_OPERATION_COUNT
from arima.arima_ops_host import arima_ops_host_v1
from arima.impl.css_body import ARIMA_METHOD_MLE
from autograd.batch_source import BS_FIELD_LENGTHS, BS_FIELD_STEPS, batch_source_open
from bayes.models import MODEL_MAX_SITES, MODEL_MVN
from bayes.run import McmcRequest, run_host
from bayes.samplers import (
    ALGO_RWM, EF_COUNT, EI_COUNT, PL_ALGO, PL_CHAINS, PL_D, PL_EPS0, PL_KEPT, PL_KIND, PL_P, PL_SAMPLES, PL_SCALE, PL_SEED_LO,
    PL_STRIDE, PL_TARGET, PL_THIN, word_of, workspace_stride,
)
from causal.common import fixed_prefix, fixed_sum, ptr32, ptr64, rows_where
from causal.nuisance import linear_predict, logit_proba
from checks.native_tests.parity_a_batch_source_check_suite import _dir, _npy, _put, _text_bytes
from checks.native_tests.testsuite_cases import require
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.batch_source_spec import BatchSourceSpec
from core.device_route import DEVICE_CPU, DeviceRoute
from core.entry_table import EntryRef, entry_ref_call, entry_ref_word
from statespace.host_run import SS_PART_FILTERS, ss_host_run
from statespace.request import KalmanRequest, SS_OP_FILTER
from tokenizer.encoding import BpeTokenizer
from tokenizer.impl.ranks import parse_rank_table
from tokenizer.impl.tokenizer_host_shell_impl import (
    BpeHandle, BpeTrainedHandle, bpe_encode_batch_into, bpe_train_corpus_fill,
)
from tokenizer.impl.unicode_class import builtin_unicode_classes
from tokenizer.train.emit import render_ranks
from tsa.auto_arima_search import (
    AutoArimaOptions, autoarima_arima_member, autoarima_fit_run, autoarima_free_models, autoarima_predict_run, autoarima_search_run,
)
from x_neighbors.spatial_autocorr import AutocorrRequest
from x_neighbors.spatial_host import op_spatial_autocorr, op_spatial_graph
from x_neighbors.spatial_par import SP_INFO_WORDS, SP_SOURCE_RADIUS, SP_TRANSFORM_NONE, SpatialRequest
from x_neighbors.spatial_stats_words import SA_ALT_SQUIDPY, SA_CORR_NONE, SA_INFO_WORDS, SA_MORAN, SA_R_COLS


def _word(value: Float32) -> UInt64:
    return UInt64(bitcast[DType.uint32](value))


def _take32(mut words: List[UInt64], values: List[Float32]):
    for i in range(len(values)):
        words.append(_word(values[i]))


def _take_ids(mut words: List[UInt64], values: List[Int32]):
    for i in range(len(values)):
        words.append(UInt64(bitcast[DType.uint32](values[i])))


def _values(count: Int, seed: Int) -> List[Float32]:
    """Values in (-2, 2) by a small integer recurrence."""
    var made = List[Float32](capacity=count)
    var state = UInt32(seed) * UInt32(2654435761) + UInt32(12345)
    for _ in range(count):
        state = state * UInt32(1664525) + UInt32(1013904223)
        made.append(Float32(Int(state >> 12)) / Float32(262144.0) - Float32(2.0))
    return made^


# ================================================================ sampler chains


def chain_words() raises -> List[UInt64]:
    """Five random-walk chains of 3,300 draws of a normal law in 64 dimensions (bayes/run.mojo `run_host`): a task a chain for the
    start, each segment and the end; and the 16,500 draws laid out as 1,056,000 words of the one named output, two tasks."""
    comptime CHAINS = 5
    comptime KEPT = 3300
    comptime D = 64
    comptime DRAWS = CHAINS * KEPT
    var mean = _values(D, 101)
    var cov = List[Float32](length=D * D, fill=Float32(0.0))
    for i in range(D):
        cov[i * D + i] = Float32(1.0 + 0.125 * Float64(i % 5))
    var q = McmcRequest()
    q.plan[PL_ALGO] = Int64(ALGO_RWM)
    q.plan[PL_KIND] = Int64(MODEL_MVN)
    q.plan[PL_P] = Int64(D)
    q.plan[PL_D] = Int64(D)
    q.plan[PL_CHAINS] = Int64(CHAINS)
    q.plan[PL_SAMPLES] = Int64(KEPT)
    q.plan[PL_THIN] = Int64(1)
    q.plan[PL_KEPT] = Int64(KEPT)
    q.plan[PL_SEED_LO] = Int64(7)
    q.plan[PL_EPS0] = word_of(Float32(1.0))
    q.plan[PL_TARGET] = word_of(Float32(0.8))
    q.plan[PL_SCALE] = word_of(Float32(0.25))
    q.plan[PL_STRIDE] = Int64(workspace_stride(D, 0))
    q.a = Int(mean.unsafe_ptr())
    q.b = Int(cov.unsafe_ptr())
    var site = List[Float32](length=DRAWS * D, fill=Float32(0.0))
    q.site[0] = Int(site.unsafe_ptr())
    q.size[0] = D
    var ef = List[Float32](length=EF_COUNT * DRAWS, fill=Float32(0.0))
    var ei = List[Int64](length=EI_COUNT * DRAWS, fill=Int64(0))
    for k in range(EF_COUNT):
        q.ef[k] = Int(ef.unsafe_ptr()) + 4 * k * DRAWS
    for k in range(EI_COUNT):
        q.ei[k] = Int(ei.unsafe_ptr()) + 8 * k * DRAWS
    var pos = List[Float32](length=CHAINS * D, fill=Float32(0.0))
    var step = List[Float32](length=CHAINS, fill=Float32(0.0))
    var invm = List[Float32](length=CHAINS * D, fill=Float32(0.0))
    q.out_pos = Int(pos.unsafe_ptr())
    q.out_step = Int(step.unsafe_ptr())
    q.out_invm = Int(invm.unsafe_ptr())
    var request = q.write()
    run_host(request.address(), request.count())
    _ = request.count()
    var moved = False
    for i in range(D):  # a chain's last draw is its last position
        require(site[(KEPT - 1) * D + i] == pos[i], "the first chain's last draw is its state")
        moved = moved or site[i] != pos[i]
    require(moved, "the first chain moved")
    var words = List[UInt64]()
    _take32(words, site)
    _take32(words, ef)
    _take32(words, pos)
    # read or written through their addresses above
    _ = len(mean)
    _ = len(cov)
    _ = len(site)
    _ = len(ei)
    _ = len(step)
    _ = len(invm)
    return words^


# ================================================================ AutoARIMA


def order_search_words() raises -> List[UInt64]:
    """AutoARIMA over four orders of 64 series of 420 observations, the fits of the orders it chose and five steps ahead
    (tsa/auto_arima_search.mojo): below five workers the orders are the tasks, above it each fit deals its series; a filter pass over
    them is 1.1 million operations, two tasks (arima/host/arima_oracle.mojo)."""
    comptime SERIES = 64
    comptime OBS = 420
    comptime AHEAD = 5
    var route = DeviceRoute(DEVICE_CPU)
    route.mode = Int(GLOBAL_NUMERIC_MODE)
    route.vendor = 0
    route.entry = EntryRef(arima_ops_host_v1, entry_ref_word(route.mode, 0, ARIMA_OPERATION_COUNT))
    route.flags = entry_ref_call(route.entry, ARIMA_OP_FLAGS, List[Int](), List[Int](), List[Float64]())
    var shocks = _values(SERIES * OBS, 102)
    var y = List[Float32](length=SERIES * OBS, fill=Float32(0.0))
    for s in range(SERIES):
        var before = Float32(0.0)
        for t in range(OBS):
            var value = Float32(0.5) * before + shocks[s * OBS + t] * Float32(1.0 + 0.25 * Float64(s % 3))
            y[s * OBS + t] = value
            before = value
    var options = AutoArimaOptions()
    options.maxiter = 4
    options.ds = [0]
    options.ps = [1, 2]
    options.qs = [0, 1]
    options.seasonal_ps = [0]
    options.seasonal_qs = [0]
    options.auto_k = False
    options.ks = [0]
    options.trace = True
    var member = autoarima_arima_member()
    var found = autoarima_search_run(route, member, Int(y.unsafe_ptr()), SERIES, OBS, options)
    var words = List[UInt64]()
    for i in range(len(found.order)):
        words.append(bitcast[DType.uint64](found.order[i]))
    for i in range(len(found.ic)):
        words.append(bitcast[DType.uint64](found.ic[i]))
    for i in range(len(found.trace)):
        words.append(bitcast[DType.uint64](found.trace[i]))
    require(len(found.ic) == SERIES and len(found.trace) == 4 * SERIES * 10, "a criterion for every order of every series")
    var handles = autoarima_fit_run(route, member, Int(y.unsafe_ptr()), found, 4, ARIMA_METHOD_MLE)
    var ahead = List[Float32](length=SERIES * AHEAD, fill=Float32(0.0))
    autoarima_predict_run(route, member, found, handles, Int(ahead.unsafe_ptr()), 0, AHEAD, False)
    autoarima_free_models(route, member, handles)
    _take32(words, ahead)
    _ = len(y)  # read through its address above
    _ = len(ahead)
    return words^


# ================================================================ the state-space filters


struct _Filters(Movable):
    """`count` filters of a constant-velocity model (two states, one observation) and their outputs."""
    var x: List[Float32]
    var f: List[Float32]
    var h: List[Float32]
    var q: List[Float32]
    var r: List[Float32]
    var bo: List[Float32]
    var dof: List[Float32]
    var x0: List[Float32]
    var p0: List[Float32]
    var mean: List[Float32]
    var cov: List[Float32]
    var terms: List[Float32]
    var status: List[Int32]
    var count: Int
    var steps: Int

    def __init__(out self, var x: List[Float32], count: Int, steps: Int):
        self.x = x^
        self.f = [Float32(1.0), Float32(1.0), Float32(0.0), Float32(1.0)]
        self.h = [Float32(1.0), Float32(0.0)]
        self.q = [Float32(0.0625), Float32(0.0), Float32(0.0), Float32(0.0625)]
        self.r = List[Float32](length=1, fill=Float32(0.5))
        self.bo = List[Float32](length=2, fill=Float32(0.0))
        self.dof = List[Float32](length=1, fill=Float32(0.0))
        self.x0 = List[Float32](length=2, fill=Float32(0.0))
        self.p0 = [Float32(1.0), Float32(0.0), Float32(0.0), Float32(1.0)]
        self.mean = List[Float32](length=2 * count * steps, fill=Float32(0.0))
        self.cov = List[Float32](length=4 * count * steps, fill=Float32(0.0))
        self.terms = List[Float32](length=count * steps, fill=Float32(0.0))
        self.status = List[Int32](length=count, fill=Int32(-1))
        self.count = count
        self.steps = steps

    def run(mut self) raises:
        var request = KalmanRequest()
        request.op = SS_OP_FILTER
        request.nf = self.count
        request.nt = self.steps
        request.n = 2
        request.m = 1
        request.x = Int(self.x.unsafe_ptr())
        request.f = Int(self.f.unsafe_ptr())
        request.h = Int(self.h.unsafe_ptr())
        request.q = Int(self.q.unsafe_ptr())
        request.r = Int(self.r.unsafe_ptr())
        request.bo = Int(self.bo.unsafe_ptr())
        request.dof = Int(self.dof.unsafe_ptr())
        request.x0 = Int(self.x0.unsafe_ptr())
        request.p0 = Int(self.p0.unsafe_ptr())
        request.out_mean = Int(self.mean.unsafe_ptr())
        request.out_cov = Int(self.cov.unsafe_ptr())
        request.out_llt = Int(self.terms.unsafe_ptr())
        request.out_status = Int(self.status.unsafe_ptr())
        ss_host_run[4, SS_PART_FILTERS](request)
        for b in range(self.count):
            require(self.status[b] == 0, "filter " + String(b) + "'s status")


def filter_words() raises -> List[UInt64]:
    """300 Kalman filters of 60 steps (statespace/host_run.mojo): 2.7 million operations in tasks of two filters, whatever the
    ceiling. Filters 0, 1, 2, 151 and 299 are the words of a request of that filter alone, which has one task."""
    comptime FILTERS = 300
    comptime STEPS = 60
    var x = _values(FILTERS * STEPS, 103)
    var many = _Filters(x.copy(), FILTERS, STEPS)
    many.run()
    for b in [0, 1, 2, 151, 299]:
        var row = List[Float32](capacity=STEPS)
        for t in range(STEPS):
            row.append(x[b * STEPS + t])
        var one = _Filters(row^, 1, STEPS)
        one.run()
        for t in range(STEPS):
            require(_word(one.terms[t]) == _word(many.terms[b * STEPS + t])
                    and _word(one.mean[2 * t]) == _word(many.mean[2 * (b * STEPS + t)])
                    and _word(one.cov[4 * t]) == _word(many.cov[4 * (b * STEPS + t)]),
                    "filter " + String(b) + " alone and among 300, step " + String(t))
    var words = List[UInt64]()
    _take32(words, many.mean)
    _take32(words, many.cov)
    _take32(words, many.terms)
    return words^


# ================================================================ causal


def causal_words() raises -> List[UInt64]:
    """Causal's fixed fold and its running sums over 2,200,000 words, the rows of one value among them (causal/common.mojo), and
    the propensity and the linear prediction of 300,000 rows of four columns (causal/nuisance.mojo): four tasks at most."""
    comptime N = 2200000
    comptime ROWS = 300000
    comptime D = 4
    var wave = _values(N, 104)
    var values = List[Float64](length=N, fill=0.0)
    var marks = List[Float64](length=N, fill=0.0)
    for i in range(N):
        values[i] = Float64(wave[i]) * 0.1
        marks[i] = 1.0 if i % 3 == 0 else 0.0
    var words = List[UInt64]()
    var total = fixed_sum(ptr64(values), N)
    words.append(bitcast[DType.uint64](total))
    var sums = List[Float64](length=N, fill=0.0)
    fixed_prefix(ptr64(values), N, ptr64(sums))
    for i in range(0, N, 97):
        words.append(bitcast[DType.uint64](sums[i]))
    # (the last chunk is added to its offset term by term, and to the fold as one total: the last places may differ)
    require(sums[0] == values[0] and abs(sums[N - 1] - total) < 1e-6, "the running sums end at the fold")
    var rows = rows_where(ptr64(marks), N, 1.0)
    require(len(rows) == (N + 2) // 3, "every third row")
    for i in range(len(rows)):
        require(rows[i] == 3 * i, "the rows in their order")
    var coef: List[Float32] = [Float32(0.5), Float32(-0.25), Float32(1.0), Float32(0.125), Float32(0.75)]
    var answer = List[Float64](length=ROWS, fill=0.0)
    logit_proba(ptr32(wave), ptr32(coef), ROWS, D, True, ptr64(answer))
    for i in range(ROWS):
        require(answer[i] > 0.0 and answer[i] < 1.0, "a probability in row " + String(i))
        words.append(bitcast[DType.uint64](answer[i]))
    linear_predict(ptr32(wave), ptr32(coef), ROWS, D, ptr64(answer))
    for i in range(ROWS):
        words.append(bitcast[DType.uint64](answer[i]))
    # read or written through their addresses above
    _ = len(wave)
    _ = len(values)
    _ = len(marks)
    _ = len(sums)
    _ = len(coef)
    _ = len(answer)
    return words^


# ================================================================ a batch source


def batch_source_words() raises -> List[UInt64]:
    """Three batches of 512 records out of 4,096 on disk, shuffled and bucketed (autograd/batch_source.mojo): a task a record, 4
    million operations a batch. Each row is held to the file's own rule: step word i of the shard is ((37 i) mod 17 - 8) / 8, a row is
    its record's words and then zeros."""
    comptime RECORDS = 4096
    comptime F = 2
    comptime BATCH = 512
    var offsets = List[Int](length=RECORDS + 1, fill=0)
    for r in range(RECORDS):
        offsets[r + 1] = offsets[r] + 1 + (r * 31) % 19
    var total = offsets[RECORDS]
    var steps = List[Float32](length=total * F, fill=Float32(0.0))
    for i in range(total * F):
        steps[i] = Float32((i * 37) % 17 - 8) / Float32(8)
    var root = _dir(969)
    _put(root + "/part0.steps.npy", _npy("<f4", "(" + String(total) + ", " + String(F) + ")", Int(steps.unsafe_ptr()), total * F * 4))
    _put(root + "/part0.offsets.npy", _npy("<i8", "(" + String(RECORDS + 1) + ",)", Int(offsets.unsafe_ptr()), 8 * (RECORDS + 1)))
    _put(root + "/index.txt", _text_bytes(String("mojolearn-batch-shards v1\nshard part0\n")))
    var spec = BatchSourceSpec()
    spec.path = root
    spec.batch = BATCH
    spec.inputs = [BS_FIELD_STEPS, BS_FIELD_LENGTHS]
    spec.seed = 5
    spec.bucket = 4
    var source = batch_source_open(spec^)
    var words = List[UInt64]()
    for batch in range(3):
        source.read(0, batch)
        var length = source.held_len
        require(source.held_rows == BATCH, "a full batch")
        for r in range(BATCH):
            var record = Int(source.h_ids[r])
            var own = offsets[record + 1] - offsets[record]
            require(Int(source.h_lens[r]) == own, "row " + String(r) + "'s length")
            words.append(UInt64(record))
            for i in range(length * F):
                var held = source.h_steps[r * length * F + i]
                var want = steps[offsets[record] * F + i] if i < own * F else Float32(0.0)
                require(held == want, "batch " + String(batch) + ", row " + String(r) + ": a step of record " + String(record))
                words.append(_word(held))
    source.close()
    _ = len(steps)  # read through their addresses above
    _ = len(offsets)
    return words^


# ================================================================ the spatial stages


def spatial_words() raises -> List[UInt64]:
    """The radius graph of 6,000 points in a zigzag, one step apart (x_neighbors/spatial_host.mojo): at a radius of 1.5 a point's
    neighbours are the one before it and the one after it; and Moran's statistic of three features on it with forty permutations.
    The chunks are of a fixed work, whatever the ceiling."""
    comptime N = 6000
    comptime NNZ = 2 * N - 2
    comptime M = 3
    var coords = List[Float32](length=2 * N, fill=Float32(0.0))
    for i in range(N):
        coords[2 * i] = Float32(i)
        coords[2 * i + 1] = Float32(0.25) if i % 2 == 1 else Float32(0.0)
    var indptr = List[Int32](length=N + 1, fill=Int32(0))
    var indices = List[Int32](length=2 * N, fill=Int32(0))
    var data = List[Float32](length=2 * N, fill=Float32(0.0))
    var far_ptr = List[Int32](length=N + 1, fill=Int32(0))
    var far_idx = List[Int32](length=2 * N, fill=Int32(0))
    var far = List[Float32](length=2 * N, fill=Float32(0.0))
    var info = List[Int32](length=SP_INFO_WORDS, fill=Int32(0))
    op_spatial_graph(SpatialRequest(
        coords=Int(coords.unsafe_ptr()), n=N, source=SP_SOURCE_RADIUS, k=0, radius32=Float32(1.5), interval=False,
        lo32=Float32(0.0), hi32=Float32(0.0), percentile=-1.0, set_diag=False, transform=SP_TRANSFORM_NONE, room=2 * N,
        conn_indptr=Int(indptr.unsafe_ptr()), conn_indices=Int(indices.unsafe_ptr()), conn_data=Int(data.unsafe_ptr()),
        dist_indptr=Int(far_ptr.unsafe_ptr()), dist_indices=Int(far_idx.unsafe_ptr()), dist_data=Int(far.unsafe_ptr()),
        info=Int(info.unsafe_ptr()), dim=2, grid=False, n_rings=1, lent=False, given=0, given_starts=0,
        given_items=0))
    require(Int(info[0]) == NNZ and Int(info[1]) == NNZ, "two neighbours a point, one at each end")
    for i in range(N):
        var at = Int(indptr[i])
        require(at == max(0, 2 * i - 1), "row " + String(i) + "'s place")
        if i > 0:
            require(Int(indices[at]) == i - 1, "the point before " + String(i))
            at += 1
        if i < N - 1:
            require(Int(indices[at]) == i + 1, "the point after " + String(i))
    var words = List[UInt64]()
    _take_ids(words, indptr)
    _take_ids(words, indices)
    _take32(words, far)
    var features = _values(N * M, 105)
    var values = List[Float32](length=SA_R_COLS * M, fill=Float32(0.0))
    var order = List[Int32](length=M, fill=Int32(0))
    var seen = List[Int32](length=SA_INFO_WORDS, fill=Int32(0))
    op_spatial_autocorr(AutocorrRequest(
        indptr=Int(indptr.unsafe_ptr()), indices=Int(indices.unsafe_ptr()), data=Int(data.unsafe_ptr()),
        x=Int(features.unsafe_ptr()), cols=0, out_values=Int(values.unsafe_ptr()), out_order=Int(order.unsafe_ptr()),
        info=Int(seen.unsafe_ptr()), n=N, nnz=NNZ, mf=M, m=M, mode=SA_MORAN, transform=True, n_perms=40, seed=11,
        two_tailed=False, alternative=SA_ALT_SQUIDPY, corr=SA_CORR_NONE, has_data=True, has_cols=False))
    _take32(words, values)
    _take_ids(words, order)
    # read or written through their addresses above
    _ = len(coords)
    _ = len(indptr)
    _ = len(indices)
    _ = len(data)
    _ = len(far_ptr)
    _ = len(far_idx)
    _ = len(far)
    _ = len(info)
    _ = len(features)
    _ = len(values)
    _ = len(order)
    _ = len(seen)
    return words^


# ================================================================ a tokenizer's batch


def tokenizer_words() raises -> List[UInt64]:
    """A vocabulary of 280 tokens learned from 500 documents of 147 bytes, and the documents encoded as one batch
    (tokenizer/impl/tokenizer_host_shell_impl.mojo): 4.7 million operations, eight tasks at most."""
    comptime DOCUMENTS = 500
    comptime EACH = 147
    comptime BYTES = DOCUMENTS * EACH
    var alphabet = String("the cat sat on a mat and then the other one ran at them. ")
    var letters = alphabet.as_bytes()
    var data = List[UInt8](length=BYTES, fill=UInt8(0))
    for i in range(BYTES):
        data[i] = letters[(i * 3 + i // EACH * 11 + (i // 7) * 5) % len(letters)]
    _ = alphabet.byte_length()  # read through its bytes above
    var points: List[Int] = [0, BYTES]
    var trained = BpeTrainedHandle()
    bpe_train_corpus_fill(trained, Int(data.unsafe_ptr()), points, 0, BYTES, EACH, 280, 1)
    var ranks = render_ranks(trained.vocab.value())
    var words = List[UInt64]()
    for byte in ranks.as_bytes():
        words.append(UInt64(byte))
    var handle = BpeHandle()
    handle.tok = BpeTokenizer(parse_rank_table(ranks, "<rank text>"), builtin_unicode_classes())
    var lengths = List[Int64](length=DOCUMENTS, fill=Int64(EACH))
    var ids = List[Int32](length=BYTES, fill=Int32(-1))
    var counts = List[Int64](length=DOCUMENTS, fill=Int64(0))
    var total = bpe_encode_batch_into(handle, Int(data.unsafe_ptr()), Int(lengths.unsafe_ptr()), Int(ids.unsafe_ptr()),
                                      Int(counts.unsafe_ptr()), DOCUMENTS, BYTES, BYTES, False)
    require(total > DOCUMENTS and total < BYTES, "the documents' tokens")
    for k in range(DOCUMENTS):
        require(counts[k] > 0, "document " + String(k) + " has tokens")
        words.append(UInt64(Int(counts[k])))
    _take_ids(words, ids)
    # read or written through their addresses above
    _ = len(data)
    _ = len(lengths)
    _ = len(ids)
    _ = len(counts)
    return words^


def stage_words() raises -> List[UInt64]:
    """Every function above, at the ceiling the caller set."""
    var words = chain_words()
    words.extend(order_search_words())
    words.extend(filter_words())
    words.extend(causal_words())
    words.extend(batch_source_words())
    words.extend(spatial_words())
    words.extend(tokenizer_words())
    return words^
