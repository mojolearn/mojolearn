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
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from ensemble.host.rf_oracle import RfHostForest, RfHostParams, host_sampled_rows, host_weight_qcdf, n_sampled_rows_host
from checks.numerics import ftz
from ensemble.missing_side import MISSING_SIDE_LEFT, missing_is, missing_side  # lane w1101b
from core.rf_notices import RF_NOTICE_OOB_PARTIAL
from core.soft_f64 import SF64_ONE, SF64_ZERO, SF64_NAN, SF64_SIGN, sf64_add, sf64_div, sf64_sub, sf64_mul, sf64_from_int, sf64_from_f32, sf64_gt, sf64_is_nan
from xtrees.exact_oob_sum import E64_LIMBS, E64_MAX_ROWS, E64_FLAGS, e64_add, e64_round


def rf_host_oob[CLASSIFIER: Bool](
    mut forest: RfHostForest, p: RfHostParams,
    x: MutPointer[Float32,MutUntrackedOrigin], y_address: Int,
    weights: List[Float32], rows: Int, cols: Int,
    out_address: Int, score_address: Int,
) raises:
    """The RF fit's out-of-bag outputs on the host column: the in-bag masks from the fit's exact draws (weighted draws
    included), then `rf_host_oob_masked`, the one body the ExtraTrees out-of-bag pass shares (lane w520-s4a).
    PARALLEL: the trees' draws split over the host workers by tree."""
    if not p.bootstrap:
        raise Error("out-of-bag estimation requires bootstrap=True")
    var cdf = List[UInt64]()
    if len(weights) > 0:
        cdf = host_weight_qcdf(weights,rows)
    var sampled = n_sampled_rows_host(p.bootstrap,p.max_samples,rows)
    var trees = forest.n_trees
    var masks = List[UInt8](length=max(trees*rows,1),fill=UInt8(0))
    var mp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(masks.unsafe_ptr()))
    var seed = p.seed
    var tree_tasks = host_predict_task_count_work(trees, 32 * trees * sampled)
    var tree_chunk = host_predict_chunk(trees, tree_tasks)

    def mark(task: Int) {imm mp, imm tree_chunk, imm trees, imm rows, imm sampled, imm cdf, imm seed}:
        for tree in range(task * tree_chunk, min((task + 1) * tree_chunk, trees)):  # native data loop (trees)
            try:
                var draw = host_sampled_rows(seed,tree,True,rows,sampled,weight_qcdf=cdf)
                for i in range(len(draw)):  # native data loop (one tree's draw)
                    mp[unsafe_offset=tree*rows+Int(draw[i])] = UInt8(1)
            except:
                pass  # the draw does not raise for a bootstrap of `sampled` rows (n_sampled_rows_host > 0)

    host_parallelize(mark, tree_tasks)
    var valid = rf_host_oob_masked[CLASSIFIER](Int(forest.offsets.unsafe_ptr()), Int(forest.colid.unsafe_ptr()),
        Int(forest.quesval.unsafe_ptr()), Int(forest.left_child.unsafe_ptr()), Int(forest.leaves.unsafe_ptr()),
        trees, forest.num_outputs, Int(masks.unsafe_ptr()), Int(x), False, y_address, rows, cols, out_address,
        score_address)
    # The device fit's partial-OOB notice (`compute_oob_score`), recorded
    # for the binding to raise as a Python warning.
    if valid != rows:
        forest.notices |= RF_NOTICE_OOB_PARTIAL
    _ = len(masks)
    _ = len(cdf)


def rf_host_oob_masked[CLASSIFIER: Bool, MISSING: Bool = False](
    offsets_address: Int, colid_address: Int, quesval_address: Int, left_address: Int, leaves_address: Int,
    trees: Int, outputs: Int, masks_address: Int, x_address: Int, row_major: Bool, y_address: Int, rows: Int,
    cols: Int, out_address: Int, score_address: Int,
) raises -> Int:
    """The out-of-bag outputs of a flat forest given its IN-BAG masks (`masks` trees x rows bytes, 1 in bag): each row's
    leaf rows summed in binary64 over the trees that left it out, in increasing tree order, divided by their count
    (the device's `rf_oob_rows_kernel`, word for word), then the score: the classifier's first-max accuracy, the
    regressor's R^2 from exact limb sums. Answers the valid rows (some tree left the row out); none raises.
    PARALLEL: the rows split over the host workers (a row's sum is its own, in tree order). MISSING (lane w1101b,
    compile time): `rf_host_oob_rows`'s."""
    if rows > E64_MAX_ROWS:
        raise Error("OOB score: more rows than the exact sum takes")
    var outp = MutPointer[UInt64,MutUntrackedOrigin](unsafe_from_address=out_address)
    var scorep = MutPointer[UInt64,MutUntrackedOrigin](unsafe_from_address=score_address)
    var counts = List[Int32](length=max(rows,1),fill=Int32(0))
    rf_host_oob_rows[MISSING](offsets_address, colid_address, quesval_address, left_address, leaves_address, trees, outputs,
                     masks_address, x_address, row_major, rows, cols, out_address, Int(counts.unsafe_ptr()))
    var valid = 0
    var correct = 0
    for row in range(rows):  # native data loop (the valid rows and the classifier's hits, integer counts)
        if counts[row] <= 0:
            continue
        valid += 1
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
    _ = len(counts)
    return valid


def rf_host_oob_rows[MISSING: Bool = False](
    offsets_address: Int, colid_address: Int, quesval_address: Int, left_address: Int, leaves_address: Int,
    trees: Int, outputs: Int, masks_address: Int, x_address: Int, row_major: Bool, rows: Int, cols: Int,
    out_address: Int, counts_address: Int,
):
    """The out-of-bag walk of `rf_host_oob_masked` (split out unchanged for the random survival forest's out-of-bag
    prediction, task T17): each row's leaf rows (`outputs` words a node) summed in binary64 over the trees whose mask
    byte is 0, in increasing tree order, divided by their count (`out` rows x outputs binary64 words, the bare zero
    for a row no tree left out), and that count into `counts` (int32, rows). The device's `rf_oob_rows_kernel`, word
    for word. PARALLEL: the rows split over the host workers (a row's sum is its own, in tree order).

    MISSING (lane w1101b, compile time; False: the statements as they were): the forest is a MISSING model
    (ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD) and the rows may hold a NaN, which goes to its node's
    side (the low bits of the node's column word, read again: one more load a NaN visit)."""
    var cntp = MutPointer[Int32,MutAnyOrigin](unsafe_from_address=counts_address)
    var off = MutPointer[Int32,MutAnyOrigin](unsafe_from_address=offsets_address)
    var col = MutPointer[Int32,MutAnyOrigin](unsafe_from_address=colid_address)
    var q = MutPointer[Float32,MutAnyOrigin](unsafe_from_address=quesval_address)
    var left = MutPointer[Int32,MutAnyOrigin](unsafe_from_address=left_address)
    var leaf = MutPointer[Float32,MutAnyOrigin](unsafe_from_address=leaves_address)
    var masks = MutPointer[UInt8,MutAnyOrigin](unsafe_from_address=masks_address)
    var x = MutPointer[Float32,MutAnyOrigin](unsafe_from_address=x_address)
    var op = MutPointer[UInt64,MutAnyOrigin](unsafe_from_address=out_address)
    var tasks = host_predict_task_count_work(rows, rows * trees)
    var chunk = host_predict_chunk(rows, tasks)

    def walk(task: Int) {imm op, imm cntp, imm off, imm col, imm q, imm left, imm leaf, imm masks, imm x, imm row_major,
                         imm rows, imm cols, imm trees, imm outputs, imm chunk}:
        for row in range(task * chunk, min((task + 1) * chunk, rows)):  # native data loop (this task's rows)
            for output in range(outputs):  # small-loop(the leaf width)
                op[unsafe_offset=row*outputs+output] = UInt64(0)
            var cnt = 0
            for tree in range(trees):  # driver-loop: over trees, in increasing order
                if masks[unsafe_offset=tree*rows+row] != UInt8(0):
                    continue
                var base = Int(off[unsafe_offset=tree])
                var node = 0
                var child = Int(left[unsafe_offset=base])
                while child != -1:
                    var c = Int(col[unsafe_offset=base+node])
                    comptime if MISSING:
                        c = c >> 2  # the column of the node's word
                    var v = x[unsafe_offset=row*cols+c] if row_major else x[unsafe_offset=c*rows+row]
                    comptime if MISSING:
                        if missing_is(v):
                            node = child if missing_side(col[unsafe_offset=base+node]) == Int32(MISSING_SIDE_LEFT) else child+1
                            child = Int(left[unsafe_offset=base+node])
                            continue
                    node = child if ftz(v) <= q[unsafe_offset=base+node] else child+1
                    child = Int(left[unsafe_offset=base+node])
                for output in range(outputs):  # small-loop(the leaf width)
                    var cell = row*outputs+output
                    op[unsafe_offset=cell] = sf64_add(op[unsafe_offset=cell],sf64_from_f32(leaf[unsafe_offset=(base+node)*outputs+output]))
                cnt += 1
            if cnt > 0:
                var d = sf64_from_int(cnt)
                for output in range(outputs):  # small-loop(the leaf width)
                    var cell = row*outputs+output
                    op[unsafe_offset=cell] = sf64_div(op[unsafe_offset=cell],d)
            cntp[unsafe_offset=row] = Int32(cnt)

    host_parallelize(walk, tasks)


def rf_host_oob_multi[CLASSIFIER: Bool](
    mut forest: RfHostForest, p: RfHostParams,
    x: MutPointer[Float32, MutUntrackedOrigin], y_address: Int,
    weights: List[Float32], rows: Int, cols: Int,
    out_address: Int, score_address: Int,
    n_outputs: Int, stride: Int,
) raises:
    """The multi-output out-of-bag outputs on the host column (lane trees-multi2): the device's `compute_oob_score`
    over a multi-output objective (ensemble/oob_device.mojo `rf_oob_multi_epilogue`) restated. Each row's averaged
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
    var n_trees = forest.n_trees
    var cdf = List[UInt64]()
    if len(weights) > 0:
        cdf = host_weight_qcdf(weights, rows)
    var sampled = n_sampled_rows_host(p.bootstrap, p.max_samples, rows)
    # the in-bag marks, tree by tree (each tree's draw is its own)
    var membership = List[UInt8](length=max(n_trees * rows, 1), fill=UInt8(0))
    var mem_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(membership.unsafe_ptr()))
    var tree_tasks = host_predict_task_count_work(n_trees, 32 * n_trees * sampled)
    var tree_chunk = host_predict_chunk(n_trees, tree_tasks)
    var seed = p.seed

    def draw_task(task: Int) {imm mem_p, imm tree_chunk, imm n_trees, imm rows, imm sampled, imm cdf, imm seed}:
        for tree in range(task * tree_chunk, min((task + 1) * tree_chunk, n_trees)):  # native data loop (trees)
            try:
                var draw = host_sampled_rows(seed, tree, True, rows, sampled, weight_qcdf=cdf)
                for i in range(len(draw)):  # native data loop (one tree's draw)
                    mem_p[unsafe_offset=tree * rows + Int(draw[i])] = UInt8(1)
            except:
                pass  # the draw does not raise for a bootstrap of `sampled` rows (n_sampled_rows_host > 0)

    host_parallelize(draw_task, tree_tasks)
    var valid = rf_host_oob_multi_masked[CLASSIFIER](Int(forest.offsets.unsafe_ptr()), Int(forest.colid.unsafe_ptr()),
        Int(forest.quesval.unsafe_ptr()), Int(forest.left_child.unsafe_ptr()), Int(forest.leaves.unsafe_ptr()),
        n_trees, Int(membership.unsafe_ptr()), Int(x), False, y_address, rows, cols, out_address, score_address,
        n_outputs, stride)
    if valid != rows:
        forest.notices |= RF_NOTICE_OOB_PARTIAL
    _ = len(membership)
    _ = len(cdf)


def rf_host_oob_multi_masked[CLASSIFIER: Bool, MISSING: Bool = False](
    offsets_address: Int, colid_address: Int, quesval_address: Int, left_address: Int, leaves_address: Int,
    n_trees: Int, masks_address: Int, x_address: Int, row_major: Bool, y_address: Int, rows: Int, cols: Int,
    out_address: Int, score_address: Int, n_outputs: Int, stride: Int,
) raises -> Int:
    """`rf_host_oob_multi` given the IN-BAG masks (trees x rows bytes, 1 in bag; lane w707a: split out unchanged, as
    `rf_host_oob_masked` is for one output, for the out-of-bag pass after a fit, ensemble/forest_auxiliary_units.mojo),
    X in either order. Answers the valid rows; none raises. MISSING (lane w1101b, compile time): `rf_host_oob_rows`'s."""
    if rows > E64_MAX_ROWS:
        raise Error("OOB score: more rows than the exact sum takes")
    var outputs = n_outputs * stride
    var outp = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=out_address)
    var scorep = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=score_address)
    var x = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=x_address)
    var mem_p = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=masks_address)
    # the walk, by rows
    var counts = List[Int32](length=max(rows, 1), fill=Int32(0))
    var cnt_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var off_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=offsets_address)
    var col_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=colid_address)
    var left_p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=left_address)
    var q_p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=quesval_address)
    var leaf_p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=leaves_address)
    var row_tasks = host_predict_task_count_work(rows, rows * n_trees)
    var row_chunk = host_predict_chunk(rows, row_tasks)
    var valid_rows = List[Int](length=max(row_tasks, 1), fill=0)
    var valid_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(valid_rows.unsafe_ptr()))

    def walk_task(task: Int) {imm mem_p, imm cnt_p, imm off_p, imm col_p, imm left_p, imm q_p, imm leaf_p, imm outp,
                               imm x, imm valid_p, imm row_chunk, imm rows, imm n_trees, imm outputs, imm row_major,
                               imm cols}:
        var seen = 0
        for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (one task's rows)
            for k in range(outputs):  # native data loop (one row's leaf values)
                outp[unsafe_offset=row * outputs + k] = UInt64(0)
            var cnt = 0
            for tree in range(n_trees):  # native data loop (the trees, increasing order)
                if mem_p[unsafe_offset=tree * rows + row] != UInt8(0):
                    continue
                var base = Int(off_p[unsafe_offset=tree])
                var node = 0
                var child = Int(left_p[unsafe_offset=base])
                while child != -1:
                    var col = Int(col_p[unsafe_offset=base + node])
                    comptime if MISSING:
                        col = col >> 2  # the column of the node's word
                    var v = x[unsafe_offset=row * cols + col] if row_major else x[unsafe_offset=col * rows + row]
                    comptime if MISSING:
                        if missing_is(v):
                            node = child if missing_side(col_p[unsafe_offset=base + node]) == Int32(MISSING_SIDE_LEFT) else child + 1
                            child = Int(left_p[unsafe_offset=base + node])
                            continue
                    node = child if ftz(v) <= q_p[unsafe_offset=base + node] else child + 1
                    child = Int(left_p[unsafe_offset=base + node])
                for k in range(outputs):  # native data loop (one leaf's values)
                    outp[unsafe_offset=row * outputs + k] = sf64_add(outp[unsafe_offset=row * outputs + k],
                                                       sf64_from_f32(leaf_p[unsafe_offset=(base + node) * outputs + k]))
                cnt += 1
            if cnt > 0:
                for k in range(outputs):  # native data loop (one row's leaf values)
                    outp[unsafe_offset=row * outputs + k] = sf64_div(outp[unsafe_offset=row * outputs + k], sf64_from_int(cnt))
                seen += 1
            cnt_p[unsafe_offset=row] = Int32(cnt)
        valid_p[unsafe_offset=task] = seen

    host_parallelize(walk_task, row_tasks)
    var valid = 0
    for t in range(row_tasks):  # small-loop(tasks): the valid rows, one count per task in task order
        valid += valid_rows[t]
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
                if cnt_p[unsafe_offset=row] <= Int32(0):
                    continue
                var all_right = True
                for o in range(n_outputs):  # native data loop (one row's outputs)
                    var base = row * outputs + o * stride
                    var best = 0
                    var bestp = outp[unsafe_offset=base]
                    for c in range(1, stride):  # native data loop (one output's classes)
                        var value = outp[unsafe_offset=base + c]
                        if not sf64_is_nan(value) and not sf64_is_nan(bestp) and sf64_gt(value, bestp):
                            best = c
                            bestp = value
                    if best != Int(codes[unsafe_offset=row * n_outputs + o]):
                        all_right = False
                if all_right:
                    hits += 1
            right_p[unsafe_offset=task] = hits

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
                        held_p[unsafe_offset=row * outputs + c * n_outputs + o] = outp[unsafe_offset=row * outputs + o * stride + c]
            for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
                for k in range(outputs):  # native data loop (one row's words)
                    outp[unsafe_offset=row * outputs + k] = held_p[unsafe_offset=row * outputs + k]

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
    _ = len(counts)
    _ = len(valid_rows)
    return valid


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
        var mine = lp.unsafe_offset(task * E64_LIMBS * 3)
        var fl = fp.unsafe_offset(task * E64_FLAGS)
        for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
            if cnt_p[unsafe_offset=row] > Int32(0):
                e64_add(mine, sf64_from_f32(targets[unsafe_offset=row * n_outputs + o]), fl)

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
        var den = lp.unsafe_offset(task * E64_LIMBS * 3).unsafe_offset(E64_LIMBS)
        var num = lp.unsafe_offset(task * E64_LIMBS * 3).unsafe_offset(2 * E64_LIMBS)
        var fl = fp.unsafe_offset(task * E64_FLAGS)
        for row in range(task * row_chunk, min((task + 1) * row_chunk, rows)):  # native data loop (rows)
            if cnt_p[unsafe_offset=row] > Int32(0):
                var label = sf64_from_f32(targets[unsafe_offset=row * n_outputs + o])
                var d = sf64_sub(label, mean)
                var residual = sf64_sub(label, outp[unsafe_offset=row * n_outputs + o])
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
