# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Native metric stage/layout preparation. No Python objects, callbacks or provider
# imports: the boundary owns input references and supplies admitted opcode words.
from std.memory import bitcast
from core.metric_route import MAP_CODES, MAP_COLUMNS, MAP_IDS, MAP_LARGEST, MAP_LOG, MAP_NUMBERS, MAP_PICK

def metric_merge_pairs(var pairs: List[Int]) -> List[Int32]:
    # `_arena_io.output_ranges`: [lo, hi, -1, 1] quads of the sorted, merged
    # non-empty pairs.
    var n = len(pairs) // 2
    for i in range(1, n):  # driver-loop: insertion sort of the program's output range pairs
        var lo = pairs[2 * i]
        var hi = pairs[2 * i + 1]
        var j = i - 1
        while j >= 0 and (pairs[2 * j] > lo or (pairs[2 * j] == lo and pairs[2 * j + 1] > hi)):  # driver-loop: insertion shift over range pairs
            pairs[2 * j + 2] = pairs[2 * j]
            pairs[2 * j + 3] = pairs[2 * j + 1]
            j -= 1
        pairs[2 * j + 2] = lo
        pairs[2 * j + 3] = hi
    var out = List[Int32]()
    for i in range(n):  # driver-loop: merge of the sorted output range pairs
        var lo = pairs[2 * i]
        var hi = pairs[2 * i + 1]
        if hi <= lo:
            continue
        var m = len(out) // 4
        if m > 0 and lo <= Int(out[4 * m - 3]):
            out[4 * m - 3] = Int32(max(Int(out[4 * m - 3]), hi))
        else:
            out.append(Int32(lo))
            out.append(Int32(hi))
            out.append(-1)
            out.append(1)
    return out^


# The fixed x_metrics op and term codes, typed (lane metric-programs-2,
# 2026-11-12). They were the Python dicts `_expansion_metrics._OPS` / `_TERM`,
# copied into a per-program Python snapshot (bindings/metrics_plan_admission_
# unpack.mojo `MetricPlanOpcodes`, deleted) and admitted name by name. The
# codes are the stage ids x_metrics/units.mojo `run_unit` dispatches on
# (x_metrics/plan.mojo, tail.mojo, cm_epi.mojo, reg_epi.mojo, ... OP_*); the
# same numbers, so every stage record keeps its words.
def metric_opcode(name: String) raises -> Int:
    """The stage id of an x_metrics op name (the former `_OPS`)."""
    if name == "group_sort":
        return 0
    if name == "group_sum64":
        return 1
    if name == "pair_key":
        return 2
    if name == "reg_term":
        return 3
    if name == "col_sort":
        return 4
    if name == "wpercentile":
        return 5
    if name == "col_max":
        return 6
    if name == "bin_curve":
        return 7
    if name == "row_metric":
        return 8
    if name == "row_centroid_dist":
        return 9
    if name == "permute":
        return 10
    if name == "fold_rows":
        return 36
    if name == "rows64":
        return 41
    if name == "strat_codes":
        return 45
    if name == "curve_fold":
        return 46
    if name == "onehot":
        return 52
    if name == "rep_rows":
        return 53
    if name == "pair_cols":
        return 54
    if name == "cls_epi":
        return 55
    if name == "off_diff":
        return 56
    if name == "flag_scan":
        return 57
    if name == "proba_rows":
        return 58
    if name == "cm_epi":
        return 59
    if name == "reg_epi":
        return 60
    if name == "rank_epi":
        return 61
    if name == "cl_epi":
        return 62
    if name == "curve_out":
        return 63
    if name == "auc_xy":
        return 67
    if name == "cont_stats":
        return 70
    if name == "approx_mode":
        return 81
    if name == "group_take":
        return 85
    if name == "take_rows64":
        return 86
    if name == "permute_drawn":
        return 87
    if name == "strat_take":
        return 88
    if name == "gather_i32":
        return 89
    if name == "value_code":
        return 108
    if name == "as_float":
        return 109
    if name == "column_code":
        return 110
    if name == "column_take":
        return 111
    if name == "rank_code":
        return 112
    if name == "largest_code":
        return 113
    if name == "log_word":
        return 114
    if name == "pair_stats":
        return 115
    if name == "size_emi":
        return 116
    raise Error("KeyError: unknown x_metrics op '" + name + "'")


#: THE CURVE FOLD'S WORDS (op "curve_fold", x_metrics/par.mojo `cf_finish`), one record a problem, read by the program's own
#: tails and by the runs that finish on the host. Every sum and count is a binary64 of two words, low first: the fold's sum,
#: the totals of false and true positives, then (a partial area) the false and true positives of the last point inside it (A, U)
#: and of the next one (B, V); K (points inside, or zero precision denominators) and C (the curve's points) are Int32 words.
comptime METRIC_FOLD_S = 0
comptime METRIC_FOLD_F = 2
comptime METRIC_FOLD_T = 4
comptime METRIC_FOLD_K = 6
comptime METRIC_FOLD_C = 7
comptime METRIC_FOLD_A = 8
comptime METRIC_FOLD_B = 10
comptime METRIC_FOLD_U = 12
comptime METRIC_FOLD_V = 14
comptime METRIC_FOLD_WORDS = 16


#: THE ANSWERS OF THE OP "pair_stats" (x_metrics/pair_list.mojo), offsets from its OUT: the pair confusion (four Int64), the
#: two entropies, the mutual information and "size_emi"'s expected one (binary64 each), and how many pairs hold a row (Int32).
comptime PAIR_P = 0
comptime PAIR_E = 8
comptime PAIR_MI = 12
comptime PAIR_EMI = 14
comptime PAIR_COUNT = 16
comptime PAIR_WORDS = 17


def metric_f64_words(value: Float64) -> Tuple[Int, Int]:
    """A binary64 as two Int32 stage parameters, low first."""
    var bits = bitcast[DType.uint64](value)
    return (Int(bitcast[DType.int32](UInt32(bits & 0xFFFFFFFF))), Int(bitcast[DType.int32](UInt32(bits >> 32))))


def metric_term(name: String) raises -> Int:
    """The reg_term kind of a term name (the former `_TERM`)."""
    if name == "sq":
        return 0
    if name == "abs":
        return 1
    if name == "sqlog":
        return 2
    if name == "ape":
        return 3
    if name == "pinball":
        return 4
    if name == "tweedie":
        return 5
    if name == "diff":
        return 6
    raise Error("KeyError: unknown x_metrics term '" + name + "'")


struct MetricProgramPlan(Movable):
    var size: Int
    var stages: List[Int32]
    var input_offsets: List[Int]
    var skip: List[Int]
    var outputs: List[Int]
    var declared_outputs: Bool
    #: the outputs that stay on the device (`keep`): the runner's slot quads (x_prep/arena_io.mojo, CNT <= -2)
    var slot_outputs: List[Int32]
    # Per input record: the index of its program-owned constant words in
    # `consts`, or -1 for a caller buffer the boundary keeps alive (lane
    # entangled-programs: scalar words were a Python array each).
    var input_consts: List[Int]
    var consts: List[List[Int32]]
    #: by input record, the words of one that is chosen columns of a wider block (`with_maps`; 0, or no list: as long as the
    #: stages read)
    var input_wide: List[Int]

    def __init__(out self):
        self.size = 0
        # The ABI always receives a valid pointer, even for zero stages.
        self.stages = List[Int32](length=1, fill=0)
        self.input_offsets = List[Int]()
        self.skip = List[Int]()
        self.outputs = List[Int]()
        self.declared_outputs = False
        self.slot_outputs = List[Int32]()
        self.input_consts = List[Int]()
        self.consts = List[List[Int32]]()
        self.input_wide = List[Int]()

    def alloc(mut self, n: Int) raises -> Int:
        var off = self.size
        self.size += max(n, 0)
        if self.size > 2147483647:
            raise Error("mojolearn metrics: the problem exceeds the Int32 arena bound")
        return off

    def input(mut self, n: Int) raises -> Int:
        var off = self.alloc(n)
        self.input_offsets.append(off)
        self.input_consts.append(-1)
        self.skip.append(off)
        self.skip.append(off + n)
        return off

    def input_words(mut self, var words: List[Int32]) raises -> Int:
        """An input of program-owned words (a scalar's float32 bits, a
        binary64 as two Int32 words, low first), copied in as their bits."""
        var off = self.input(len(words))
        self.input_consts[len(self.input_consts) - 1] = len(self.consts)
        self.consts.append(words^)
        return off

    def input_f32(mut self, value: Float64) raises -> Int:
        """`Array.from_list([_f32(value)], "<f4")` as one constant input word."""
        var words = List[Int32](length=1, fill=0)
        words[0] = bitcast[DType.int32](Float32(value))
        return self.input_words(words^)

    def input_f64(mut self, value: Float64) raises -> Int:
        """`_f64_words`: a binary64 scalar as two Int32 words, low first."""
        var bits = bitcast[DType.uint64](value)
        var words = List[Int32](length=2, fill=0)
        words[0] = bitcast[DType.int32](UInt32(bits & 0xFFFFFFFF))
        words[1] = bitcast[DType.int32](UInt32(bits >> 32))
        return self.input_words(words^)

    def buffer_inputs(self) -> Int:
        """The number of caller-buffer inputs (the boundary's owners)."""
        var count = 0
        for k in range(len(self.input_consts)):  # driver-loop: over the program's input records
            if self.input_consts[k] < 0:
                count += 1
        return count

    def const_address(self, k: Int) -> Int:
        """The address of input k's constant words (k must be a constant)."""
        return Int(self.consts[self.input_consts[k]].unsafe_ptr())

    def scratch(mut self, n: Int) raises -> Int:
        var off = self.alloc(n)
        if n > 0:
            self.skip.append(off)
            self.skip.append(off + n)
        return off

    def stage(mut self, opcode: Int, total: Int, params: List[Int]) raises:
        if len(params) > 14:
            raise Error("x_metrics: too many stage parameters")
        if len(self.stages) == 1:
            self.stages.clear()
        self.stages.append(Int32(opcode))
        self.stages.append(Int32(total))
        for word in params:  # small-loop(at most fourteen native stage parameters)
            self.stages.append(Int32(word))
        for _ in range(14 - len(params)):  # small-loop(fixed stage record padding)
            self.stages.append(0)

    def stage_op(mut self, op: String, total: Int, params: List[Int]) raises:
        """`stage` by op name, through the typed op table."""
        self.stage(metric_opcode(op), total, params)

    def input_f64s(mut self, values: List[Float64]) raises -> Int:
        """Binary64 values as program-owned Int32 word pairs, low first (was
        a Python int32 Array per call: `mc_f64_words`, `_f64_words`)."""
        var words = List[Int32](length=2 * len(values), fill=0)
        for i in range(len(values)):  # driver-loop: over a stage's binary64 parameters
            var bits = bitcast[DType.uint64](values[i])
            words[2 * i] = bitcast[DType.int32](UInt32(bits & 0xFFFFFFFF))
            words[2 * i + 1] = bitcast[DType.int32](UInt32(bits >> 32))
        return self.input_words(words^)

    def with_maps(self, ats: List[Int], ns: List[Int], tables: List[List[Int32]]) raises -> MetricProgramPlan:
        """`with_maps` of code inputs alone."""
        return self.with_maps(ats, ns, tables, List[Int](length=len(ats), fill=MAP_CODES))

    def with_maps(self, ats: List[Int], ns: List[Int], tables: List[List[Int32]],
                  forms: List[Int]) raises -> MetricProgramPlan:
        """THIS PROGRAM WITH ITS CODE INPUTS MAPPED FIRST (2026-12-17; core/arena_prog_run.mojo MetricKeptInputs): a
        copy whose first stages are one in-place `gather_i32` per mapped input (the input at offset `ats[m]`, `ns[m]`
        int32 codes, each replaced by its entry in `tables[m]`, a program-owned constant: one unit per row, each unit
        reading and writing its own row), then this program's stages unchanged. The stages after the map read exactly
        the codes the host map (metrics/metrics_fn_labels.mojo `fn_mapped`) would have handed as the input: the same
        words, the same bits. The input region is the arena's copy of the input (never the caller's buffer or a
        store slot). Once per mapped program run.
        `forms[m]` says what the input holds and its table is (core/metric_route.mojo MAP_*).
        SEVERAL MAPS OF ONE INPUT stand side by side in the lists, the first applied first: each reads what the one before it
        left. A choice of columns (MAP_PICK) and a row's class off its scores (MAP_LARGEST) read a wider block, which lies in
        a region of its own past the program's: the input's record is then that region's and as long as the block
        (`input_words_of`)."""
        var p = MetricProgramPlan()
        p.size = self.size
        p.input_offsets = self.input_offsets.copy()
        p.skip = self.skip.copy()
        p.outputs = self.outputs.copy()
        p.declared_outputs = self.declared_outputs
        p.slot_outputs = self.slot_outputs.copy()
        p.input_consts = self.input_consts.copy()
        p.consts = self.consts.copy()
        p.input_wide = self.input_wide.copy()
        p.stages = List[Int32]()
        var m = 0
        while m < len(ats):  # driver-loop: over the program's mapped inputs (one or two)
            var last = m
            while last + 1 < len(ats) and ats[last + 1] == ats[m]:  # small-loop(the maps of one input)
                last += 1
            if ns[m] <= 0:
                m = last + 1
                continue
            # the words each map reads, from the last one back: a choice of columns, or of the largest, needs its block's
            var from_at = List[Int](length=last - m + 1, fill=ats[m])
            var from_n = List[Int](length=last - m + 1, fill=ns[m])
            for s in range(last - m, -1, -1):  # small-loop(the same)
                if s < last - m:
                    from_at[s] = from_at[s + 1]
                    from_n[s] = from_n[s + 1]
                if forms[m + s] == MAP_PICK:
                    ref pick = tables[m + s]
                    from_n[s] = from_n[s] // (len(pick) - 2) * Int(pick[0])
                    from_at[s] = p.scratch(from_n[s])
                elif forms[m + s] == MAP_LARGEST:
                    from_n[s] = from_n[s] * Int(tables[m + s][0])
                    from_at[s] = p.scratch(from_n[s])
            if from_at[0] != ats[m]:
                p._widen(ats[m], from_at[0], from_n[0])
            for s in range(last - m + 1):  # small-loop(the same)
                var step = m + s
                var src = from_at[s]
                var count = from_n[s]
                if forms[step] == MAP_NUMBERS:
                    p.stage_op("as_float", count, [src, src])
                    continue
                if forms[step] == MAP_LOG:
                    p.stage_op("log_word", count, [src, src])
                    continue
                if forms[step] == MAP_LARGEST:
                    p.stage_op("largest_code", from_n[s + 1] if step < last else ns[m],
                               [src, Int(tables[step][0]), from_at[s + 1] if step < last else ats[m]])
                    continue
                var tab = p.input_words(tables[step].copy())
                if forms[step] == MAP_CODES:
                    p.stage_op("gather_i32", count, [tab, src, src])
                elif forms[step] == MAP_COLUMNS:
                    p.stage_op("column_code", count, [tab, src, src])
                elif forms[step] == MAP_PICK:
                    var to = from_at[s + 1] if step < last else ats[m]
                    var taken = from_n[s + 1] if step < last else ns[m]
                    p.stage_op("column_take", taken, [src, Int(tables[step][0]), tab + 2, len(tables[step]) - 2, to,
                                                      Int(tables[step][1])])
                else:
                    p.stage_op("value_code", count, [tab, len(tables[step]) // 2, src, src,
                                                     1 if forms[step] == MAP_IDS else 0])
            m = last + 1
        if len(self.stages) >= 16:  # (a plan with no stage holds one placeholder word)
            for w in range(len(self.stages)):  # driver-loop: over the program's stage words (fixed records)
                p.stages.append(self.stages[w])
        if len(p.stages) == 0:
            p.stages.append(0)  # the ABI always receives a valid pointer, even for zero stages
        return p^

    def _widen(mut self, at: Int, to: Int, words: Int):
        """The buffer input at offset `at` is read as `words` words at offset `to` (`with_maps`)."""
        var record = -1
        for k in range(len(self.input_offsets)):  # driver-loop: over the program's input records (an empty one before it
            #                                       shares its offset: the last is the input)
            if self.input_consts[k] < 0 and self.input_offsets[k] == at:
                record = k
        if len(self.input_wide) == 0:
            self.input_wide = List[Int](length=len(self.input_offsets), fill=0)
        self.input_offsets[record] = to
        self.input_wide[record] = words

    def input_words_of(self, k: Int, words: Int) -> Int:
        """How many words input record `k` takes: the caller's `words`, or its block's (`with_maps`)."""
        return self.input_wide[k] if k < len(self.input_wide) and self.input_wide[k] > 0 else words

    def group64(mut self, key: Int, n: Int, m: Int, values: Int, weights: Int) raises -> Tuple[Int, Int]:
        """`group64` of one column of values."""
        return self.group64(key, n, m, values, 1, weights, 1)

    def group64(mut self, key: Int, n: Int, m: Int, values: Int, vstride: Int, weights: Int,
                width: Int) raises -> Tuple[Int, Int]:
        """The stable counting sort, then each group's sums of values x weights (either -1: one) in binary64 over the
        `width` columns of a block of rows `vstride` words apart, two words a sum, a group's columns side by side:
        (OFF, OUT). With neither a value nor a weight a sum is the group's size, which OFF holds as integers: no sum is made
        and OUT is -1."""
        var off = self.alloc(m + 1)
        var order = self.scratch(n)
        self.stage_op("group_sort", 1, [key, n, m, off, order])
        if values < 0 and weights < 0:
            return (off, -1)
        var out = self.alloc(2 * m * width)
        if m * width:
            self.stage_op("group_sum64", m * width, [off, order, values, vstride, weights, out, width])
        return (off, out)

    def counts(mut self, off: Int, m: Int) raises -> Int:
        """`_counts`: the m group sizes as an Int32 slot (off_diff)."""
        var out = self.alloc(m)
        if m:
            self.stage_op("off_diff", m, [off, m, out])
        return out

    def scan_flag(mut self, src: Int, n: Int, mode: Int) raises -> Int:
        """`_scan_flag`: one flag word set by the flag_scan test over n words."""
        var flag = self.alloc(1)
        if n:
            self.stage_op("flag_scan", n, [src, n, mode, flag])
        return flag

    def want(mut self, off: Int, n: Int, count: Int, mult: Int) -> Int:
        self.declared_outputs = True
        if n > 0:
            self.outputs.append(off)
            self.outputs.append(off + n)
            self.outputs.append(count)
            self.outputs.append(mult)
        return off

    def keep(mut self, off: Int, n: Int, slot: Int):
        """The `n` >= 1 arena words at `off` go into slot `slot` of the resident store and are not brought home (lane w928):
        a run on an image with the range route only."""
        self.declared_outputs = True
        self.slot_outputs.append(Int32(off))
        self.slot_outputs.append(Int32(off + n))
        self.slot_outputs.append(Int32(-slot - 2))
        self.slot_outputs.append(1)

    def download(self, mut known: Bool) -> List[Int32]:
        known = True
        if self.declared_outputs:
            var plain = List[Int]()
            for i in range(len(self.outputs) // 4):  # driver-loop: native declared output spans
                if self.outputs[4 * i + 2] < 0:
                    plain.append(self.outputs[4 * i])
                    plain.append(self.outputs[4 * i + 1])
            var result = metric_merge_pairs(plain^)
            for i in range(len(self.outputs) // 4):  # driver-loop: counted ranges retain declaration order
                if self.outputs[4 * i + 2] >= 0:
                    for j in range(4):
                        result.append(Int32(self.outputs[4 * i + j]))
            for i in range(len(self.slot_outputs)):  # small-loop(the outputs that stay, four words each: none as a rule)
                result.append(self.slot_outputs[i])
            return result^
        if len(self.skip) == 0:
            known = False
            return List[Int32]()
        var pairs = self.skip.copy()
        var n = len(pairs) // 2
        for i in range(1, n):  # driver-loop: original insertion sort of input/scratch spans
            var lo = pairs[2 * i]
            var hi = pairs[2 * i + 1]
            var j = i - 1
            while j >= 0 and (pairs[2 * j] > lo or (pairs[2 * j] == lo and pairs[2 * j + 1] > hi)):
                pairs[2 * j + 2] = pairs[2 * j]
                pairs[2 * j + 3] = pairs[2 * j + 1]
                j -= 1
            pairs[2 * j + 2] = lo
            pairs[2 * j + 3] = hi
        var result = List[Int32]()
        var at = 0
        for i in range(n):  # driver-loop: same complement of input/scratch spans
            if pairs[2 * i] > at:
                result.append(Int32(at))
                result.append(Int32(pairs[2 * i]))
                result.append(-1)
                result.append(1)
            at = max(at, pairs[2 * i + 1])
        if at < self.size:
            result.append(Int32(at))
            result.append(Int32(self.size))
            result.append(-1)
            result.append(1)
        return result^
