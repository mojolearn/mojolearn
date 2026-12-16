# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""T15 RF public OOB host counterpart, one version with every GPU column.

NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
Membership uses the fit's exact logical tree draws, including weighted draws.
Prediction sums retain ascending tree order, score terms use shared exact limbs.
This is Mojo host runtime; no Python computation or GPU import is required.
"""
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count, host_predict_task_count_work, host_predict_chunk
from ensemble.host.rf_oracle import RfHostForest, RfHostParams, host_sampled_rows, host_weight_qcdf, n_sampled_rows_host
from checks.numerics import ftz
from core.rf_notices import RF_NOTICE_OOB_PARTIAL
from core.soft_f64 import SF64_ONE, SF64_ZERO, SF64_NAN, SF64_SIGN, sf64_add, sf64_div, sf64_sub, sf64_mul, sf64_from_int, sf64_from_f32, sf64_gt, sf64_is_nan
from xtrees.exact_oob_sum import E64_LIMBS, E64_MAX_ROWS, E64_FLAGS, e64_add, e64_round


def rf_host_oob[CLASSIFIER: Bool](
    mut forest: RfHostForest, p: RfHostParams,
    x: MutPointer[Float32,MutUntrackedOrigin], y_address: Int,
    weights: List[Float32], rows: Int, cols: Int,
    out_address: Int, score_address: Int,
) raises:
    if not p.bootstrap:
        raise Error("out-of-bag estimation requires bootstrap=True")
    if rows > E64_MAX_ROWS:
        raise Error("OOB score: more rows than the exact sum takes")
    var outputs = forest.num_outputs
    var outp = MutPointer[UInt64,MutUntrackedOrigin](unsafe_from_address=out_address)
    var scorep = MutPointer[UInt64,MutUntrackedOrigin](unsafe_from_address=score_address)
    var counts = List[Int32](length=rows,fill=Int32(0))
    for i in range(rows*outputs):
        outp[unsafe_offset=i] = UInt64(0)
    var cdf = List[UInt64]()
    if len(weights) > 0:
        cdf = host_weight_qcdf(weights,rows)
    var sampled = n_sampled_rows_host(p.bootstrap,p.max_samples,rows)
    for tree in range(forest.n_trees):
        var draw = host_sampled_rows(p.seed,tree,True,rows,sampled,weight_qcdf=cdf)
        var membership = List[UInt8](length=rows,fill=UInt8(0))
        for i in range(len(draw)):
            membership[Int(draw[i])] = UInt8(1)
        var base = Int(forest.offsets[tree])
        for row in range(rows):
            if membership[row] != UInt8(0):
                continue
            var node = 0
            var child = Int(forest.left_child[base])
            while child != -1:
                var col = Int(forest.colid[base+node])
                node = child if ftz(x[unsafe_offset=col*rows+row]) <= forest.quesval[base+node] else child+1
                child = Int(forest.left_child[base+node])
            for output in range(outputs):
                var cell = row*outputs+output
                outp[unsafe_offset=cell] = sf64_add(outp[unsafe_offset=cell],sf64_from_f32(forest.leaves[(base+node)*outputs+output]))
            counts[row] += 1
    var valid = 0
    var correct = 0
    for row in range(rows):
        if counts[row] <= 0:
            continue
        valid += 1
        for output in range(outputs):
            var cell = row*outputs+output
            outp[unsafe_offset=cell] = sf64_div(outp[unsafe_offset=cell],sf64_from_int(Int(counts[row])))
        comptime if CLASSIFIER:
            var labels = MutPointer[Int32,MutUntrackedOrigin](unsafe_from_address=y_address)
            var best = 0
            var bestp = outp[unsafe_offset=row*outputs]
            for output in range(1,outputs):
                var value = outp[unsafe_offset=row*outputs+output]
                if not sf64_is_nan(value) and not sf64_is_nan(bestp) and sf64_gt(value,bestp):
                    best = output
                    bestp = value
            if best == Int(labels[unsafe_offset=row]):
                correct += 1
    # The device fit's partial-OOB notice (`compute_oob_score`), recorded
    # for the binding to raise as a Python warning.
    if valid != rows:
        forest.notices |= RF_NOTICE_OOB_PARTIAL
    if valid == 0:
        raise Error("no sample was out of bag for any tree, so there is no OOB score to report")
    comptime if CLASSIFIER:
        scorep[unsafe_offset=0] = sf64_div(sf64_from_int(correct),sf64_from_int(valid))
    else:
        var labels = MutPointer[Float32,MutUntrackedOrigin](unsafe_from_address=y_address)
        var sum = List[Int64](length=E64_LIMBS,fill=Int64(0))
        var den = List[Int64](length=E64_LIMBS,fill=Int64(0))
        var num = List[Int64](length=E64_LIMBS,fill=Int64(0))
        var flags = List[Int32](length=E64_FLAGS,fill=Int32(0))
        for row in range(rows):
            if counts[row] > 0:
                e64_add(sum.unsafe_ptr(),sf64_from_f32(labels[unsafe_offset=row]),flags.unsafe_ptr())
        var mean = sf64_div(e64_round(sum.unsafe_ptr(),flags.unsafe_ptr()),sf64_from_int(valid))
        for row in range(rows):
            if counts[row] > 0:
                var label = sf64_from_f32(labels[unsafe_offset=row])
                var d = sf64_sub(label,mean)
                var residual = sf64_sub(label,outp[unsafe_offset=row])
                e64_add(den.unsafe_ptr(),sf64_mul(d,d),flags.unsafe_ptr())
                e64_add(num.unsafe_ptr(),sf64_mul(residual,residual),flags.unsafe_ptr())
        var dw = e64_round(den.unsafe_ptr(),flags.unsafe_ptr())
        var nw = e64_round(num.unsafe_ptr(),flags.unsafe_ptr())
        var score = SF64_ONE
        if flags[0] != 0 or flags[1] != 0:
            score = SF64_NAN
        elif (nw & ~SF64_SIGN) == UInt64(0):
            score = SF64_ONE
        elif (dw & ~SF64_SIGN) == UInt64(0):
            score = SF64_ZERO
        else:
            score = sf64_sub(SF64_ONE,sf64_div(nw,dw))
        scorep[unsafe_offset=0] = score


def rf_host_oob_multi[CLASSIFIER: Bool](
    mut forest: RfHostForest, p: RfHostParams,
    x: MutPointer[Float32, MutUntrackedOrigin], y_address: Int,
    weights: List[Float32], rows: Int, cols: Int,
    out_address: Int, score_address: Int,
    n_outputs: Int, stride: Int,
) raises:
    """The multi-output out-of-bag outputs on the host column (lane trees-multi2): the device's `compute_oob_score`
    over a multi-output objective (ensemble/randomforest.mojo `_oob_multi_epilogue`) restated. Each row's averaged
    leaf rows over the trees that left it out, in increasing tree order, binary64 (`rf_host_oob`'s walk). Classifier
    (`y_address` the int32 codes rows x n_outputs, `stride` class planes an output): the subset accuracy of each
    output's first-max class over the valid rows, the averaged votes then re-laid rows x classes x outputs (scikit-
    learn's oob_decision_function_ order). Regressor (`y_address` the float32 targets rows x n_outputs, row-major,
    `stride` 1): each output's R^2 over the valid rows from exact limb sums (`rf_host_oob`'s chain), then their mean
    in output order.

    PARALLEL: the trees' in-bag draws split over the host workers by tree, the walk by rows (a row's sum is its own,
    in tree order), the limb sums per task then added limb by limb (integer limbs: exact in any order), the counts
    summed per task in task order. The words equal the serial walk's at every worker count."""
    if not p.bootstrap:
        raise Error("out-of-bag estimation requires bootstrap=True")
    if rows > E64_MAX_ROWS:
        raise Error("OOB score: more rows than the exact sum takes")
    var outputs = forest.num_outputs
    if outputs != n_outputs * stride:
        raise Error("OOB score: the multi-output forest's leaf width is not its outputs times its stride")
    var outp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=out_address)
    var scorep = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=score_address)
    var n_trees = forest.n_trees
    var cdf = List[UInt64]()
    if len(weights) > 0:
        cdf = host_weight_qcdf(weights, rows)
    var sampled = n_sampled_rows_host(p.bootstrap, p.max_samples, rows)
    # the in-bag marks, tree by tree (each tree's draw is its own)
    var membership = List[UInt8](length=max(n_trees * rows, 1), fill=UInt8(0))
    var mem_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(membership.unsafe_ptr()))
    var tree_tasks = host_predict_task_count(n_trees)
    var tree_chunk = host_predict_chunk(n_trees, tree_tasks)
    var seed = p.seed

    def draw_task(task: Int) {imm mem_p, imm tree_chunk, imm n_trees, imm rows, imm sampled, imm cdf, imm seed}:
        for tree in range(task * tree_chunk, min((task + 1) * tree_chunk, n_trees)):  # native data loop (trees)
            try:
                var draw = host_sampled_rows(seed, tree, True, rows, sampled, weight_qcdf=cdf)
                for i in range(len(draw)):  # native data loop (one tree's draw)
                    mem_p[tree * rows + Int(draw[i])] = UInt8(1)
            except:
                pass  # the draw does not raise for a bootstrap of `sampled` rows (n_sampled_rows_host > 0)

    host_parallelize(draw_task, tree_tasks)
    # the walk, by rows
    var counts = List[Int32](length=max(rows, 1), fill=Int32(0))
    var cnt_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var off_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(forest.offsets.unsafe_ptr()))
    var col_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(forest.colid.unsafe_ptr()))
    var left_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(forest.left_child.unsafe_ptr()))
    var q_p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(forest.quesval.unsafe_ptr()))
    var leaf_p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(forest.leaves.unsafe_ptr()))
    var row_tasks = host_predict_task_count_work(rows, rows * n_trees)
    var row_chunk = host_predict_chunk(rows, row_tasks)
    var valid_rows = List[Int](length=max(row_tasks, 1), fill=0)
    var valid_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(valid_rows.unsafe_ptr()))

    def walk_task(task: Int) {imm mem_p, imm cnt_p, imm off_p, imm col_p, imm left_p, imm q_p, imm leaf_p, imm outp,
                               imm x, imm valid_p, imm row_chunk, imm rows, imm n_trees, imm outputs}:
        var seen = 0
        for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (one task's rows)
            for k in range(outputs):  # native data loop (one row's leaf values)
                outp[row * outputs + k] = UInt64(0)
            var cnt = 0
            for tree in range(n_trees):  # native data loop (the trees, increasing order)
                if mem_p[tree * rows + row] != UInt8(0):
                    continue
                var base = Int(off_p[tree])
                var node = 0
                var child = Int(left_p[base])
                while child != -1:
                    var col = Int(col_p[base + node])
                    node = child if ftz(x[unsafe_offset=col * rows + row]) <= q_p[base + node] else child + 1
                    child = Int(left_p[base + node])
                for k in range(outputs):  # native data loop (one leaf's values)
                    outp[row * outputs + k] = sf64_add(outp[row * outputs + k],
                                                       sf64_from_f32(leaf_p[(base + node) * outputs + k]))
                cnt += 1
            if cnt > 0:
                for k in range(outputs):  # native data loop (one row's leaf values)
                    outp[row * outputs + k] = sf64_div(outp[row * outputs + k], sf64_from_int(cnt))
                seen += 1
            cnt_p[row] = Int32(cnt)
        valid_p[task] = seen

    host_parallelize(walk_task, row_tasks)
    var valid = 0
    for t in range(row_tasks):  # small-loop(tasks): the valid rows, one count per task in task order
        valid += valid_rows[t]
    if valid != rows:
        forest.notices |= RF_NOTICE_OOB_PARTIAL
    if valid == 0:
        raise Error("no sample was out of bag for any tree, so there is no OOB score to report")
    comptime if CLASSIFIER:
        var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=y_address)
        var right = List[Int](length=max(row_tasks, 1), fill=0)
        var right_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(right.unsafe_ptr()))

        def score_task(task: Int) {imm codes, imm right_p, imm cnt_p, imm outp, imm row_chunk, imm rows,
                                   imm n_outputs, imm stride, imm outputs}:
            var hits = 0
            for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
                if cnt_p[row] <= Int32(0):
                    continue
                var all_right = True
                for o in range(n_outputs):  # native data loop (one row's outputs)
                    var base = row * outputs + o * stride
                    var best = 0
                    var bestp = outp[base]
                    for c in range(1, stride):  # native data loop (one output's classes)
                        var value = outp[base + c]
                        if not sf64_is_nan(value) and not sf64_is_nan(bestp) and sf64_gt(value, bestp):
                            best = c
                            bestp = value
                    if best != Int(codes[row * n_outputs + o]):
                        all_right = False
                if all_right:
                    hits += 1
            right_p[task] = hits

        host_parallelize(score_task, row_tasks)
        var correct = 0
        for t in range(row_tasks):  # small-loop(tasks): one count per task in task order
            correct += right[t]
        scorep[unsafe_offset=0] = sf64_div(sf64_from_int(correct), sf64_from_int(valid))
        # scikit-learn's oob_decision_function_ order: rows x classes x outputs (a copy of words, by rows)
        var held = List[UInt64](length=max(rows * outputs, 1), fill=UInt64(0))
        var held_p = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))

        def lay_task(task: Int) {imm held_p, imm outp, imm row_chunk, imm rows, imm n_outputs, imm stride,
                                 imm outputs}:
            for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
                for o in range(n_outputs):  # native data loop (one row's outputs)
                    for c in range(stride):  # native data loop (one output's classes)
                        held_p[row * outputs + c * n_outputs + o] = outp[row * outputs + o * stride + c]
            for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
                for k in range(outputs):  # native data loop (one row's words)
                    outp[row * outputs + k] = held_p[row * outputs + k]

        host_parallelize(lay_task, row_tasks)
        _ = len(right)
        _ = len(held)
    else:
        var targets = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=y_address)
        var total = SF64_ZERO
        for o in range(n_outputs):  # small-loop(the outputs: one R^2 chain each, the fixed fold order)
            var r2 = _host_multi_r2(targets, outp, cnt_p, rows, n_outputs, o, valid, row_tasks, row_chunk)
            total = sf64_add(total, r2)
        scorep[unsafe_offset=0] = sf64_div(total, sf64_from_int(n_outputs))
    _ = len(membership)
    _ = len(counts)
    _ = len(valid_rows)


def _host_multi_r2(
    targets: MutPointer[Float32, MutUntrackedOrigin],
    outp: MutPointer[UInt64, MutUntrackedOrigin],
    cnt_p: MutPointer[Int32, MutUntrackedOrigin],
    rows: Int, n_outputs: Int, o: Int, valid: Int, row_tasks: Int, row_chunk: Int,
) -> UInt64:
    """Output o's R^2 over the valid rows (`rf_host_oob`'s regressor chain, the device's per-output chain): the mean
    from the exact sum of y, then the exact sums of (y - mean)^2 and (y - pred)^2, each limb array summed per task
    and the tasks' limbs added limb by limb (integers: exact), then rounded once; scikit-learn's force_finite rules."""
    var limbs = List[Int64](length=max(row_tasks, 1) * E64_LIMBS * 3, fill=Int64(0))
    var flag_rows = List[Int32](length=max(row_tasks, 1) * E64_FLAGS, fill=Int32(0))
    var lp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(limbs.unsafe_ptr()))
    var fp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(flag_rows.unsafe_ptr()))

    def sum_task(task: Int) {imm targets, imm cnt_p, imm lp, imm fp, imm row_chunk, imm rows, imm n_outputs, imm o}:
        var mine = lp + task * E64_LIMBS * 3
        var fl = fp + task * E64_FLAGS
        for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
            if cnt_p[row] > Int32(0):
                e64_add(mine, sf64_from_f32(targets[row * n_outputs + o]), fl)

    host_parallelize(sum_task, row_tasks)
    var flags = List[Int32](length=E64_FLAGS, fill=Int32(0))
    var sums = List[Int64](length=E64_LIMBS, fill=Int64(0))
    for t in range(row_tasks):  # small-loop(tasks): the limbs added limb by limb (exact)
        for k in range(E64_LIMBS):  # small-loop(the limbs)
            sums[k] += limbs[t * E64_LIMBS * 3 + k]
        for f in range(E64_FLAGS):  # small-loop(the flags)
            if flag_rows[t * E64_FLAGS + f] != 0:
                flags[f] = 1
    var mean = sf64_div(e64_round(sums.unsafe_ptr(), flags.unsafe_ptr()), sf64_from_int(valid))

    def sq_task(task: Int) {imm targets, imm outp, imm cnt_p, imm lp, imm fp, imm row_chunk, imm rows, imm n_outputs,
                            imm o, imm mean}:
        var den = lp + task * E64_LIMBS * 3 + E64_LIMBS
        var num = lp + task * E64_LIMBS * 3 + 2 * E64_LIMBS
        var fl = fp + task * E64_FLAGS
        for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
            if cnt_p[row] > Int32(0):
                var label = sf64_from_f32(targets[row * n_outputs + o])
                var d = sf64_sub(label, mean)
                var residual = sf64_sub(label, outp[row * n_outputs + o])
                e64_add(den, sf64_mul(d, d), fl)
                e64_add(num, sf64_mul(residual, residual), fl)

    host_parallelize(sq_task, row_tasks)
    var den_sum = List[Int64](length=E64_LIMBS, fill=Int64(0))
    var num_sum = List[Int64](length=E64_LIMBS, fill=Int64(0))
    for t in range(row_tasks):  # small-loop(tasks): the limbs added limb by limb (exact)
        for k in range(E64_LIMBS):  # small-loop(the limbs)
            den_sum[k] += limbs[t * E64_LIMBS * 3 + E64_LIMBS + k]
            num_sum[k] += limbs[t * E64_LIMBS * 3 + 2 * E64_LIMBS + k]
        for f in range(E64_FLAGS):  # small-loop(the flags)
            if flag_rows[t * E64_FLAGS + f] != 0:
                flags[f] = 1
    var dw = e64_round(den_sum.unsafe_ptr(), flags.unsafe_ptr())
    var nw = e64_round(num_sum.unsafe_ptr(), flags.unsafe_ptr())
    _ = len(limbs)
    _ = len(flag_rows)
    if flags[0] != 0 or flags[1] != 0:
        return SF64_NAN
    if (nw & ~SF64_SIGN) == UInt64(0):
        return SF64_ONE
    if (dw & ~SF64_SIGN) == UInt64(0):
        return SF64_ZERO
    return sf64_sub(SF64_ONE, sf64_div(nw, dw))
