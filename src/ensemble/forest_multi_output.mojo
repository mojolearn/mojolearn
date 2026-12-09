# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MULTI-OUTPUT TREE CLASSIFIER'S HOST BODIES (lane trees-multioutput, 2026-12-09). GPU-free: the forest member
(ensemble/forest_member_run.mojo), the host image (ensemble/mojolearn_rf_host_run.mojo, ensemble/host/rf_oracle.mojo)
and the GPU image's objective (ensemble/decisiontree/batched_levelalgo/multi_output_objective.mojo) import it.

A multi-output fit (scikit-learn's DecisionTreeClassifier / RandomForestClassifier on a y of shape (n_samples,
n_outputs)) grows one tree per draw over every output (the objective's module note). Its words:

  * `n_outputs` >= 2 and each output's class count `k_o` (the core's `call.class_counts`, lane labels-2d);
  * the STRIDE, the largest `k_o` (scikit-learn's `max_n_classes`): every node's leaf holds `n_outputs * stride`
    values, output o's distribution at `o * stride .. o * stride + k_o - 1` and zeros above it;
  * the per-output codes stay one int32 per row per output (rows x n_outputs, row-major); the one label word the
    builder carries through its bootstrap and partitions is the row's ORIGINAL INDEX (`multi_output_row_ids_host`
    here, `rf_multi_row_ids_kernel` on the device), by which the objective reads the row's codes (audit
    trees-multioutput, 2026-12-09: the lane's packed joint code `sum_o code_o * stride^o` grew as
    stride^n_outputs and capped a fit at 31 binary outputs; it is gone).

Predict reads the forest's vote (rows x `n_outputs * stride`, every output's block averaged over the trees as one
output's would be) and makes, per row and output, the first-max class among that output's `k_o` columns
(`multi_output_argmax`, scikit-learn's per-output `argmax` of the averaged probabilities), or the probabilities of
each output's `k_o` columns side by side (`multi_output_compact`: (n, sum k_o), every output's columns in turn, the
core's multi-output predict_proba layout, cut per output by `n_classes_per_output_`).

THE LIMIT, refused in words before any image is called (`multi_output_admit`), a capacity of the builder, never a
size picked from data: the leaf's `n_outputs * stride` planes fit the builder's leaf histogram
(`MULTI_OUTPUT_PLANES_MAX`, the leaf kernel's LEAF_SMEM_MAX_OUTPUTS, ensemble/decisiontree/batched_levelalgo/kernels/
builder_kernels_impl.mojo: the same cap a single-output fit's class count has; the host column refuses the same count
so both columns serve the same fits). Beyond it, only memory: the rows x n_outputs codes buffer's allocation.

Parallel: the row indices, the code check, the argmax and the compaction split rows over the host workers. Serial by
nature: the admission (a few words per fit).
"""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from checks.fixed_point import choose_scale

#: The most class planes a leaf holds: the leaf kernel's shared histogram (`LEAF_SMEM_MAX_OUTPUTS` = 1024,
#: ensemble/decisiontree/batched_levelalgo/kernels/builder_kernels_impl.mojo). Change both together.
comptime MULTI_OUTPUT_PLANES_MAX = 1024

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct MultiOutputShape(Copyable, Movable):
    """A multi-output fit's words: `n_outputs`, each output's class count, the stride (the largest count).
    `n_outputs` 0 is a one-output state (no multi-output words)."""
    var n_outputs: Int
    var counts: List[Int]
    var stride: Int
    #: the counts as int64 words: the words `n_classes_per_output_` and the model's per-output block answer
    var count_words: List[Int64]

    def __init__(out self):
        self.n_outputs = 0
        self.counts = List[Int]()
        self.stride = 0
        self.count_words = List[Int64]()

    def multi(self) -> Bool:
        return self.n_outputs > 1

    def planes(self) -> Int:
        """The leaf's values per node: `n_outputs * stride`."""
        return self.n_outputs * self.stride

    def proba_cols(self) -> Int:
        """predict_proba's columns: the counts' sum."""
        var total = 0
        for o in range(len(self.counts)):  # small-loop(the outputs)
            total += self.counts[o]
        return total


def multi_output_admit(n_outputs: Int, counts_addr: Int, estimator: String) raises -> MultiOutputShape:
    """The fit's shape from the core's words (`call.y.cols` outputs, `call.class_counts` their counts), with the one
    capacity refusals (module note) in words. Once per fit."""
    if counts_addr == 0:
        raise Error("ValueError: a " + estimator + " member needs each output's class count")
    var shape = MultiOutputShape()
    shape.n_outputs = n_outputs
    var given = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=counts_addr)
    for o in range(n_outputs):  # small-loop(the outputs, once per fit)
        var k = given[o]
        if k < 1:
            raise Error("ValueError: a " + estimator + " member needs each output's class count")
        shape.counts.append(k)
        shape.count_words.append(Int64(k))
        if k > shape.stride:
            shape.stride = k
    # A one-class output is kept (scikit-learn fits it; its leaf column is 1.0): the stride is at least 2 so the
    # leaf keeps the single-output layout's two-plane floor (the builder refuses fewer than one plane).
    if shape.stride < 2:
        shape.stride = 2
    if shape.planes() > MULTI_OUTPUT_PLANES_MAX:
        raise Error("ValueError: mojolearn: a multi-output " + estimator + " holds n_outputs x the largest class "
            + "count = " + String(n_outputs) + " x " + String(shape.stride) + " = " + String(shape.planes())
            + " class values per leaf; the tree builder's leaf holds at most " + String(MULTI_OUTPUT_PLANES_MAX)
            + ". Use MultiOutputClassifier(" + estimator + "(...)), one model per output")
    return shape^


def multi_output_row_ids_host(dst: Int, rows: Int):
    """The host column's label word a row, the row's original index (`dst` int32, one a row; the device's
    `rf_multi_row_ids_kernel`): split over the host workers by rows."""
    var tasks = host_predict_task_count_work(rows, rows)
    var chunk = host_predict_chunk(rows, tasks)
    var target = _I32P(unsafe_from_address=dst)

    def task(unit: Int) {imm target, imm chunk, imm rows}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            target[i] = Int32(i)

    host_parallelize(task, tasks)


def multi_output_codes_ok(src: Int, rows: Int, n_outputs: Int, stride: Int) -> Bool:
    """True when every per-output code (`src` int32 rows x n_outputs, row-major) lies in [0, stride): the host
    column's range check, the multi-output form of the single-output fit's `[0, n_classes)` check. Split over the
    host workers by rows; one flag per task, read in task order."""
    var tasks = host_predict_task_count_work(rows, rows * n_outputs)
    var chunk = host_predict_chunk(rows, tasks)
    var flags = List[Int](length=max(tasks, 1), fill=0)
    var source = _I32P(unsafe_from_address=src)
    var bad = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))

    def task(unit: Int) {imm source, imm bad, imm chunk, imm rows, imm n_outputs, imm stride}:
        var hit = 0
        for i in range(unit * chunk * n_outputs, min((unit + 1) * chunk, rows) * n_outputs):  # native data loop (one host task's codes)
            var c = Int(source[i])
            if c < 0 or c >= stride:
                hit = 1
        bad[unit] = hit

    host_parallelize(task, tasks)
    for t in range(len(flags)):  # small-loop(tasks): one flag per host task
        if flags[t] != 0:
            return False
    return True


def multi_output_codes_first_bad(src: Int, rows: Int, n_outputs: Int, stride: Int) -> Int:
    """The smallest word index (`row * n_outputs + output`) of `src` (int32 rows x n_outputs, row-major) whose code
    lies outside [0, stride), or `rows * n_outputs` when every code is in range: the multi-output ExtraTrees host
    column's admission check (audit trees-multi2 C), the device's `class_codes_check_kernel` answer. Split over the
    host workers by rows: each task its own first bad word, then the smallest over the tasks, so the index is the
    one a serial scan finds. Fit admission on the host, once per fit."""
    var words = rows * n_outputs
    var tasks = host_predict_task_count_work(rows, words)
    var chunk = host_predict_chunk(rows, tasks)
    var firsts = List[Int](length=max(tasks, 1), fill=words)
    var source = _I32P(unsafe_from_address=src)
    var first = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(firsts.unsafe_ptr()))

    def task(unit: Int) {imm source, imm first, imm chunk, imm rows, imm n_outputs, imm stride, imm words}:
        var at = words
        for i in range(unit * chunk * n_outputs, min((unit + 1) * chunk, rows) * n_outputs):  # native data loop (one host task's codes)
            var c = Int(source[i])
            if c < 0 or c >= stride:
                at = i
                break
        first[unit] = at

    host_parallelize(task, tasks)
    var bad = words
    for t in range(len(firsts)):  # small-loop(tasks): one first-bad word per host task
        if firsts[t] < bad:
            bad = firsts[t]
    return bad


def multi_output_gather_rows(src: Int, dst: Int, rows_addr: Int, kept: Int, n_outputs: Int):
    """`dst[k * n_outputs + o] = src[rows[k] * n_outputs + o]`: the kept rows' codes (int32 rows x n_outputs,
    row-major) gathered row by row, `rows` the `kept` Int row numbers at `rows_addr` (audit trees-multi2 C: the
    multi-output ExtraTrees host column's zero-weight drop, the device's `et_gather_label_rows_kernel`). Split over
    the host workers by kept rows; every word written once, so the task count moves no bit."""
    var tasks = host_predict_task_count_work(kept, kept * n_outputs)
    var chunk = host_predict_chunk(kept, tasks)
    var source = _I32P(unsafe_from_address=src)
    var target = _I32P(unsafe_from_address=dst)
    var ids = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=rows_addr)

    def task(unit: Int) {imm source, imm target, imm ids, imm chunk, imm kept, imm n_outputs}:
        for k in range(unit * chunk, min((unit + 1) * chunk, kept)):  # native data loop (one host task's kept rows)
            var r = ids[k]
            for o in range(n_outputs):  # native data loop (one row's outputs)
                target[k * n_outputs + o] = source[r * n_outputs + o]

    host_parallelize(task, tasks)


def multi_output_argmax[wide: Bool](src: Int, dst: Int, rows: Int, shape: MultiOutputShape):
    """Each row's class code per output: the first-max column among output o's `k_o` columns of the vote (`src`
    float32 rows x `n_outputs * stride`), written int32 (`wide`: int64) at `dst` rows x n_outputs, row-major (the
    single-output `_argmax_rows` rule per output block). Split over the host workers by rows."""
    var n_out = shape.n_outputs
    var stride = shape.stride
    var width = n_out * stride
    var counts = shape.counts.copy()
    var count_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var tasks = host_predict_task_count_work(rows, rows * width)
    var chunk = host_predict_chunk(rows, tasks)
    var votes = _F32P(unsafe_from_address=src)
    var codes = _I32P(unsafe_from_address=dst)
    var wide_codes = _I64P(unsafe_from_address=dst)

    def task(unit: Int) {imm votes, imm codes, imm wide_codes, imm count_words, imm chunk, imm rows, imm n_out,
                         imm stride, imm width}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            for o in range(n_out):  # native data loop (one row's outputs)
                var base = i * width + o * stride
                var best = 0
                for c in range(1, count_words[o]):  # native data loop (one output's classes)
                    if votes[base + c] > votes[base + best]:
                        best = c
                comptime if wide:
                    wide_codes[i * n_out + o] = Int64(best)
                else:
                    codes[i * n_out + o] = Int32(best)

    host_parallelize(task, tasks)
    _ = len(counts)  # read through `count_words` by the tasks above


def multi_output_compact[wide: Bool](src: Int, dst: Int, rows: Int, shape: MultiOutputShape):
    """The probabilities of each output's `k_o` columns side by side: `src` float32 rows x `n_outputs * stride` (the
    vote) into `dst` rows x (sum k_o), float32 (`wide`: float64, exact widening), row-major, output after output.
    Split over the host workers by rows."""
    var n_out = shape.n_outputs
    var stride = shape.stride
    var width = n_out * stride
    var cols = shape.proba_cols()
    var counts = shape.counts.copy()
    var count_words = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)
    var votes = _F32P(unsafe_from_address=src)
    var narrow = _F32P(unsafe_from_address=dst)
    var wide_words = _F64P(unsafe_from_address=dst)

    def task(unit: Int) {imm votes, imm narrow, imm wide_words, imm count_words, imm chunk, imm rows, imm n_out,
                         imm stride, imm width, imm cols}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var at = i * cols
            for o in range(n_out):  # native data loop (one row's outputs)
                var base = i * width + o * stride
                for c in range(count_words[o]):  # native data loop (one output's classes)
                    comptime if wide:
                        wide_words[at] = Float64(votes[base + c])
                    else:
                        narrow[at] = votes[base + c]
                    at += 1

    host_parallelize(task, tasks)
    _ = len(counts)  # read through `count_words` by the tasks above


def rf_multi_reg_scales(mag: List[Float64], n_rows: Int, weighted: Bool, weight_max: Float64) raises -> List[Float32]:
    """A multi-output regressor's fixed-point label scale per output (lane trees-multi2) from its sum of magnitudes
    over the fit's `n_rows` original rows: the single-output regressor's rule per output (`choose_scale(mag, rows)`,
    the weighted objective's `choose_scale(mag * max w, rows)`). Shared by both columns (ensemble/
    mojolearn_rf_multi_run.mojo, ensemble/mojolearn_rf_host_run.mojo, the ExtraTrees images). Once per fit, one word
    per output (serial by nature: a few words)."""
    var scales = List[Float32](capacity=len(mag))
    for o in range(len(mag)):  # small-loop(the outputs, once per fit)
        var bound = mag[o] * max(weight_max, Float64(0)) if weighted else mag[o]
        scales.append(Float32(choose_scale(bound, n_rows)))
    return scales^


def multi_output_columns_host(src: Int, dst: Int, rows: Int, n_outputs: Int):
    """The targets rows x n_outputs (float32, row-major, `src`) into n_outputs columns of `rows` (`dst`): the host
    column's `rf_multi_reg_columns_kernel` (lane trees-multi2), so each output's magnitude is one contiguous blocked
    sum. Split over the host workers by rows."""
    var tasks = host_predict_task_count_work(rows, rows * n_outputs)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(unit: Int) {imm source, imm target, imm chunk, imm rows, imm n_outputs}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            for o in range(n_outputs):  # native data loop (one row's outputs)
                target[o * rows + i] = source[i * n_outputs + o]

    host_parallelize(task, tasks)


def multi_output_subset_hits(predicted: Int, truth: Int, rows: Int, n_outputs: Int) -> Int:
    """The rows whose every output's code agrees (scikit-learn's multi-output `accuracy_score`, subset accuracy):
    per-task counts summed in task order (an integer count). `predicted` and `truth` int32 rows x n_outputs."""
    var tasks = host_predict_task_count_work(rows, rows * n_outputs)
    var chunk = host_predict_chunk(rows, tasks)
    var counts = List[Int](length=max(tasks, 1), fill=0)
    var a = _I32P(unsafe_from_address=predicted)
    var b = _I32P(unsafe_from_address=truth)
    var sums = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))

    def task(unit: Int) {imm a, imm b, imm sums, imm chunk, imm rows, imm n_outputs}:
        var hits = 0
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var same = True
            for o in range(n_outputs):  # native data loop (one row's outputs)
                if a[i * n_outputs + o] != b[i * n_outputs + o]:
                    same = False
            if same:
                hits += 1
        sums[unit] = hits

    host_parallelize(task, tasks)
    var total = 0
    for t in range(len(counts)):  # small-loop(tasks): one count per host task
        total += counts[t]
    return total
